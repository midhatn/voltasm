; ============================================================================
; kernels_q20_gdn_f16_sm70.asm - Experiment Q20 Part B (Tier-2 P3-4 + P3-5):
;   Lossless FP16 GDN Intermediate Buffers (buf_a/b/y/c) Across All 48 GDN Layers
;   (Proven Lossless on Live Qwen3.8-27B in Q18 Phase 2A: max|x| <= 15.65, 0 NaNs!)
;
; Zero nvcc. Zero ptxas. Zero cuBLAS. 100% hand-assembled SM70 SASS via NASM.
; Keeps proven fast BT=32 on GV100 silicon, FP32 conv_st0/1, and FP32 ssm_state!
; Enforces Phase 2B hardware safety rule: S_F2F_F16_F32 stall >= 4 everywhere!
;
; Exported Kernels (5):
;   1. k_conv4_silu_l2_f16_q38           (FP16 buf_a -> FP32 Conv4+SiLU+L2 -> FP16 buf_b; FP32 conv_st0/1)
;   2. k_gdn_wy_prep_32_f16_sm70         (FP16 buf_b -> BT=32 WY prep -> wy_va; 2x less HBM2/L2 reads)
;   3. k_gdn_wy_recur_32_v2_f16_sm70     (wy_va + FP32 ssm_state -> 48-CTA 8w HMMA.CR -> FP16 buf_y)
;   4. k_delta128_prefill_f16_sm70       (FP16 buf_b + FP32 ssm_state -> tail/small-B -> FP16 buf_y)
;   5. k_rmsnorm_swiglu_heads_4w_f16in_q38 (FP16 buf_y + FP16 buf_c -> FP32 RMSNorm*SiLU -> FP16 ACT_XF16_OFF)
; ============================================================================

%ifndef F32_ZERO
%define F32_ZERO            0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE             0x3f800000
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6         0x358637bd
%endif
%ifndef F32_INV_128
%define F32_INV_128         0x3c000000
%endif
%ifndef F32_INV_SQRT128
%define F32_INV_SQRT128     0x3db504f3
%endif
%ifndef F32_NEG_LOG2E
%define F32_NEG_LOG2E       0xbfb8aa3b
%endif
%ifndef WY_U_OFF
%define WY_U_OFF            0x000000
%define WY_W_OFF            0x300000
%define WY_QG_OFF           0x600000
%define WY_KD_OFF           0x900000
%define WY_MQK_OFF          0xC00000
%define WY_GEND_OFF         0xCC0000
%define WY_F32_NEG_150      0xc3160000
%endif

global k_conv4_silu_l2_f16_q38
global k_gdn_wy_prep_32_f16_sm70
global k_gdn_wy_recur_32_v2_f16_sm70
global k_delta128_prefill_f16_sm70
global k_rmsnorm_swiglu_heads_4w_f16in_q38

%ifndef S_HMMA_884_F32_CR_DEFINED
%define S_HMMA_884_F32_CR_DEFINED
%macro S_HMMA_884_F32_CR 6-7 PRED_PT
    dq (0x0236 | (((%7) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000000005200 | (((%1) & 3) << 15) | ((%5) & 255) | (%6))
%endmacro
%endif

; Self-contained Q20 GDN helpers (all F2F stall >= 4!)
%macro Q20_GDN_WARP_SUM_F32 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

%macro Q20_GDN_WARP_SUM4_F32 2
    %assign _qsh 16
    %rep 5
        S_SHFL_BFLY     (%2+0), (%1+0), _qsh, CTRL_WR(0, 1)
        S_SHFL_BFLY     (%2+1), (%1+1), _qsh, CTRL_WR(1, 1)
        S_SHFL_BFLY     (%2+2), (%1+2), _qsh, CTRL_WR(2, 1)
        S_SHFL_BFLY     (%2+3), (%1+3), _qsh, CTRL_WR(3, 2)
        S_FADD_R        (%1+0), (%1+0), (%2+0), CTRL_WAIT(1, 1)
        S_FADD_R        (%1+1), (%1+1), (%2+1), CTRL_WAIT(2, 1)
        S_FADD_R        (%1+2), (%1+2), (%2+2), CTRL_WAIT(4, 1)
        S_FADD_R        (%1+3), (%1+3), (%2+3), CTRL_WAIT(8, 6)
        %assign _qsh (_qsh >> 1)
    %endrep
%endmacro

; Pack 4 FP32 regs (%1..%4, clobbered) -> 2 FP16x2 regs (%5, %6).
; Uses XU bars 0..3 with stall=4 on EVERY F2F (Phase 2B safety rule!).
%macro Q20_GDN_PACK4_F16_INPLACE 6
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 4)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 4)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 4)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(12, 6)
%endmacro

; Unpack 2 packed FP16x2 regs (base, base+1) IN-PLACE -> 4 FP32 regs (base..base+3)!
; HADD2.F32 has 9-cycle latency on SM70 -> 1+1+1+9 = 12c..9c >= 9c!
%macro Q20_GDN_UNPACK4_F16_INPLACE 2
    %if (%2) == 0
        S_F16_TO_F32_H1 (%1+3), (%1+1), CTRL_ALU(1)
    %else
        S_F16_TO_F32_H1 (%1+3), (%1+1), CTRL_WAIT(%2, 1)
    %endif
    S_F16_TO_F32_H0     (%1+2), (%1+1), CTRL_ALU(1)
    S_F16_TO_F32_H1     (%1+1), (%1+0), CTRL_ALU(1)
    S_F16_TO_F32_H0     (%1+0), (%1+0), CTRL_ALU(9)
%endmacro

; Unpack 4 packed FP16x2 regs (src..src+3) -> 8 FP32 regs (dst..dst+7) (disjoint!)
%macro Q20_GDN_UNPACK8_F16 3
    %if (%3) == 0
        S_F16_TO_F32_H0 (%2+0), (%1+0), CTRL_ALU(1)
    %else
        S_F16_TO_F32_H0 (%2+0), (%1+0), CTRL_WAIT(%3, 1)
    %endif
    S_F16_TO_F32_H1     (%2+1), (%1+0), CTRL_ALU(1)
    S_F16_TO_F32_H0     (%2+2), (%1+1), CTRL_ALU(1)
    S_F16_TO_F32_H1     (%2+3), (%1+1), CTRL_ALU(1)
    S_F16_TO_F32_H0     (%2+4), (%1+2), CTRL_ALU(1)
    S_F16_TO_F32_H1     (%2+5), (%1+2), CTRL_ALU(1)
    S_F16_TO_F32_H0     (%2+6), (%1+3), CTRL_ALU(1)
    S_F16_TO_F32_H1     (%2+7), (%1+3), CTRL_ALU(9)
%endmacro

%macro Q20_WY_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro Q20_WY_HMMA_RR4 5
    S_HMMA_884_F32_RR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro Q20_WY_HMMA_CR4 5
    S_HMMA_884_F32_CR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro Q20_WY_F32x8_TO_F16x8 2
    S_F2F_F16_F32       R20, (%1+0), CTRL_WR(0, 4)
    S_F2F_F16_F32       R21, (%1+1), CTRL_WR(1, 4)
    S_F2F_F16_F32       R22, (%1+2), CTRL_WR(2, 4)
    S_F2F_F16_F32       R23, (%1+3), CTRL_WR(3, 4)
    S_PRMT_I            (%2+0), R20, 0x5410, R21, CTRL_WAIT(3, 1)
    S_PRMT_I            (%2+1), R22, 0x5410, R23, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R20, (%1+4), CTRL_WR(0, 4)
    S_F2F_F16_F32       R21, (%1+5), CTRL_WR(1, 4)
    S_F2F_F16_F32       R22, (%1+6), CTRL_WR(2, 4)
    S_F2F_F16_F32       R23, (%1+7), CTRL_WR(3, 4)
    S_PRMT_I            (%2+2), R20, 0x5410, R21, CTRL_WAIT(3, 1)
    S_PRMT_I            (%2+3), R22, 0x5410, R23, CTRL_WAIT(12, 6)
%endmacro


%macro Q20_WY_MATMUL_RC_32x128 7
    S_MOV_I             R40, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R41, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R42, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R43, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(1)

    ; Prologue c=0 -> R0..R7 (bar 0), self-addressed in R0, R4 (0 Volta async LDS.128 mutation!)
    S_SHL_I             R0, %5, 4, CTRL_ALU(1)
    S_SHL_I             R4, %6, 4, CTRL_ALU(6)
    S_IADD3_R           R0, %3, R0, RZ, CTRL_ALU(1)
    S_IADD3_R           R4, %4, R4, RZ, CTRL_ALU(6)
    S_LDS_128           R0, R0, %1, CTRL_WR(0, 1)
    S_LDS_128           R4, R4, %2, CTRL_WR(0, 2)
    S_MOV_I             R18, 0, CTRL_ALU(6)

.%7_lp:
    ; Prefetch c+1 -> R8..R15 (bar 1), self-addressed in R8, R12 (wait bar 3 = HMMA rd of R8..R15!)
    S_IADD3_I           R19, R18, 1, RZ, CTRL_WAIT(8, 6)
    S_LOP3_R            R8,  R19, %5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R12, R19, %6, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R8,  R8,  4, CTRL_ALU(1)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IADD3_R           R8,  %3, R8,  RZ, CTRL_ALU(1)
    S_IADD3_R           R12, %4, R12, RZ, CTRL_ALU(6)
    S_LDS_128           R8,  R8,  %1, CTRL_WR(1, 1)
    S_LDS_128           R12, R12, %2, CTRL_WR(1, 2)

    ; Compute c (R0..R7, wait bar 0 -> rd_bar 2)
    Q20_WY_HMMA_RC4         40, 0, 4, CTRL_WAIT(1, 2), CTRL_ALU(2)
    Q20_WY_HMMA_RC4         40, 2, 6, CTRL_ALU(2),     CTRL_RD(2, 2)

    S_IADD3_I           R18, R18, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R18, 16, CTRL_YLD(13)
    S_BRA               .%7_tail, PRED_NP0, CTRL_ALU(5)

    ; Prefetch next even c -> R0..R7 (bar 0), self-addressed in R0, R4 (wait bar 2 = HMMA rd of R0..R7!)
    S_LOP3_R            R0, R18, %5, LOP3_XOR, CTRL_WAIT(4, 1)
    S_LOP3_R            R4, R18, %6, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R0, R0, 4, CTRL_ALU(1)
    S_SHL_I             R4, R4, 4, CTRL_ALU(6)
    S_IADD3_R           R0, %3, R0, RZ, CTRL_ALU(1)
    S_IADD3_R           R4, %4, R4, RZ, CTRL_ALU(6)
    S_LDS_128           R0, R0, %1, CTRL_WR(0, 1)
    S_LDS_128           R4, R4, %2, CTRL_WR(0, 2)

    ; Compute c+1 (R8..R15, wait bar 1 -> rd_bar 3)
    Q20_WY_HMMA_RC4         40, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
    Q20_WY_HMMA_RC4         40, 10, 14, CTRL_ALU(2),     CTRL_RD(3, 2)
    S_BRA               .%7_lp, PRED_PT, CTRL_ALU(5)

.%7_tail:
    ; Compute final odd c=15 (R8..R15, wait bar 1 + rd bar 2 = mask 6 -> wr_bar 3)
    Q20_WY_HMMA_RC4         40, 8,  12, CTRL_WAIT(6, 2), CTRL_ALU(2)
    Q20_WY_HMMA_RC4         40, 10, 14, CTRL_ALU(2),     CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
%endmacro

%macro Q20_WY_MATMUL_T_SMEMX_32x128 0
    %assign _ri 40
    %rep 32
        S_MOV_I         _ri, F32_ZERO, CTRL_ALU(1)
        %assign _ri (_ri + 1)
    %endrep

    %assign _k4 0
    %rep 8
        S_LOP3_I        R12, R86, _k4, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R12, R12, 3, CTRL_ALU(6)
        S_IADD3_R       R12, R100, R12, RZ, CTRL_ALU(6)
        %if _k4 == 0
            S_LDS_64    R0, R12, 0, CTRL_WR(0, 1)
        %else
            S_LDS_64    R0, R12, 0, CTRL_WR_WAIT(0, 4, 1)
        %endif
        S_LDS_64        R2, R32, (_k4*1024), CTRL_WR(1, 1)
        S_LDS_64        R4, R33, (_k4*1024), CTRL_WR(1, 1)
        S_LDS_64        R6, R34, (_k4*1024), CTRL_WR(1, 1)
        S_LDS_64        R8, R35, (_k4*1024), CTRL_WR(1, 2)

        Q20_WY_HMMA_RR4     40, 0, 2, CTRL_WAIT(3, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
        Q20_WY_HMMA_RR4     48, 0, 4, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
        Q20_WY_HMMA_RR4     56, 0, 6, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
        %if _k4 == 7
            Q20_WY_HMMA_RR4 64, 0, 8, CTRL_ALU(2),     CTRL_WR(2, 2)
        %else
            Q20_WY_HMMA_RR4 64, 0, 8, CTRL_ALU(2),     CTRL_RD(2, 2)
        %endif
        %assign _k4 _k4+1
    %endrep
    S_NOP               CTRL_WAIT(4, 1)
%endmacro

%macro Q20_WY_STORE_4PANEL_F16 0
    %assign _p 0
    %rep 4
        %assign _ab (40 + _p*8)
        ; Row + 0: acc[0,1] -> +0, acc[4,5] -> +8
        S_F2F_F16_F32   R0, (_ab+0), CTRL_WR(0, 4)
        S_F2F_F16_F32   R1, (_ab+1), CTRL_WR(1, 4)
        S_F2F_F16_F32   R2, (_ab+4), CTRL_WR(2, 4)
        S_F2F_F16_F32   R3, (_ab+5), CTRL_WR(3, 4)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
        ; Row + 2: acc[2,3] -> +512, acc[6,7] -> +520
        S_F2F_F16_F32   R4, (_ab+2), CTRL_WR(0, 4)
        S_F2F_F16_F32   R5, (_ab+3), CTRL_WR(1, 4)
        S_F2F_F16_F32   R6, (_ab+6), CTRL_WR(2, 4)
        S_F2F_F16_F32   R7, (_ab+7), CTRL_WR(3, 4)
        S_STG_E         R28, (_p*64 + 0),   R0, CTRL_RD(4, 1)
        S_STG_E         R28, (_p*64 + 8),   R2, CTRL_RD(4, 1)
        S_PRMT_I        R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
        S_PRMT_I        R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
        S_STG_E         R28, (_p*64 + 512), R4, CTRL_RD(4, 1)
        S_STG_E         R28, (_p*64 + 520), R6, CTRL_RD(4, 2)
        S_NOP           CTRL_WAIT(16, 1)
        %assign _p _p+1
    %endrep
%endmacro

%macro Q20_WY_MATMUL_RC_32x128_V2 7
    ; args: A_off, B_off, sA_base, sB_base, sA_mod16, sB_mod16, label_prefix
    S_MOV_I             R40, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R41, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R42, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R43, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R45, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R47, F32_ZERO, CTRL_ALU(1)

    ; Prologue: c=0 -> R0..R7 (bar 0, addrs R20, R21), c=1 -> R8..R15 (bar 1, addrs R22, R23)
    S_SHL_I             R20, %5, 4, CTRL_ALU(1)
    S_SHL_I             R21, %6, 4, CTRL_ALU(1)
    S_LOP3_I            R22, %5, 1, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R23, %6, 1, LOP3_XOR, CTRL_ALU(6)
    S_IADD3_R           R20, %3, R20, RZ, CTRL_ALU(1)
    S_IADD3_R           R21, %4, R21, RZ, CTRL_ALU(1)
    S_SHL_I             R22, R22, 4, CTRL_ALU(1)
    S_SHL_I             R23, R23, 4, CTRL_ALU(6)
    S_LDS_128           R0,  R20, %1, CTRL_WR(0, 1)
    S_LDS_128           R4,  R21, %2, CTRL_WR(0, 1)
    S_IADD3_R           R22, %3, R22, RZ, CTRL_ALU(1)
    S_IADD3_R           R23, %4, R23, RZ, CTRL_ALU(6)
    S_LDS_128           R8,  R22, %1, CTRL_WR(1, 1)
    S_LDS_128           R12, R23, %2, CTRL_WR(1, 2)
    S_MOV_I             R18, 2, CTRL_ALU(6)

.%7_lp:
    ; Even compute c (R0..R7, wait bar 0 -> frees R20, R21), >=6c Volta RAW-safe, hides R19=R18+1 & R18+=2!
    S_HMMA_884_F32_RC   0, 40, 0, 4, 40, (CTRL_WAIT(1, 1) | CTRL_REUSE_AB)
    S_LOP3_R            R20, R18, %5, LOP3_XOR, CTRL_ALU(1)
    S_HMMA_884_F32_RC   1, 42, 0, 4, 42, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_R            R21, R18, %6, LOP3_XOR, CTRL_ALU(1)
    S_HMMA_884_F32_RC   2, 44, 0, 4, 44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R19, R18, 1, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_RC   3, 46, 0, 4, 46, CTRL_ALU(1)
    S_SHL_I             R20, R20, 4, CTRL_ALU(1)
    S_HMMA_884_F32_RC   0, 40, 2, 6, 40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHL_I             R21, R21, 4, CTRL_ALU(1)
    S_HMMA_884_F32_RC   1, 42, 2, 6, 42, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R18, R18, 2, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_RC   2, 44, 2, 6, 44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_R           R20, %3, R20, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_RC   3, 46, 2, 6, 46, CTRL_RD(2, 1)
    S_IADD3_R           R21, %4, R21, RZ, CTRL_ALU(5)

    ; Prefetch even c -> R0..R7 (wait HMMA rd bar 2 = mask 4 -> wr bar 0)
    S_LDS_128           R0,  R20, %1, CTRL_WR_WAIT(0, 4, 2)
    S_LDS_128           R4,  R21, %2, CTRL_WR(0, 1)

    ; Odd compute c+1 (R8..R15, wait bar 1 -> frees R22, R23), >=6c RAW-safe & hides 13c ISETP inside HMMAs+LDS!
    S_HMMA_884_F32_RC   0, 40, 8,  12, 40, (CTRL_WAIT(2, 1) | CTRL_REUSE_AB)
    S_LOP3_R            R22, R19, %5, LOP3_XOR, CTRL_ALU(1)
    S_HMMA_884_F32_RC   1, 42, 8,  12, 42, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_R            R23, R19, %6, LOP3_XOR, CTRL_ALU(1)
    S_HMMA_884_F32_RC   2, 44, 8,  12, 44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_LT, P0, R18, 16, CTRL_ALU(1)
    S_HMMA_884_F32_RC   3, 46, 8,  12, 46, CTRL_ALU(1)
    S_SHL_I             R22, R22, 4, CTRL_ALU(1)
    S_HMMA_884_F32_RC   0, 40, 10, 14, 40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHL_I             R23, R23, 4, CTRL_ALU(1)
    S_HMMA_884_F32_RC   1, 42, 10, 14, 42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, 44, 10, 14, 44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R22, %3, R22, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_RC   3, 46, 10, 14, 46, CTRL_RD(3, 1)
    S_IADD3_R           R23, %4, R23, RZ, CTRL_ALU(5)

    ; Prefetch odd c+1 -> R8..R15 (wait HMMA rd bar 3 = mask 8 -> wr bar 1)
    S_LDS_128           R8,  R22, %1, CTRL_WR_WAIT(1, 8, 2)
    S_LDS_128           R12, R23, %2, CTRL_WR(1, 1)
    S_BRA               .%7_lp, PRED_P0, CTRL_ALU(5)

    ; Epilogue: final even c=14 (bar 0) + final odd c=15 (bar 1) -> wr bar 3
    Q20_WY_HMMA_RC4         40, 0,  4,  CTRL_WAIT(1, 2), CTRL_ALU(2)
    Q20_WY_HMMA_RC4         40, 2,  6,  CTRL_ALU(2),     CTRL_ALU(2)
    Q20_WY_HMMA_RC4         40, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
    Q20_WY_HMMA_RC4         40, 10, 14, CTRL_ALU(2),     CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
%endmacro


; ============================================================================
; 1. k_conv4_silu_l2_f16_q38
;    FP16 buf_a -> Exact FP32 Conv4 (k=4) + SiLU + L2-Norm(Q/K) -> FP16 buf_b!
;    Keeps conv_st0/1 and conv_w_t strictly FP32 (0 state drift, B<=8 compatible).
;    grid = (40, ceil(B/32), 1), block = 128 (4 warps), regs = 64 (MaxR=R59), smem = 0x400
;    cbuf0 ABI (100% identical to k_conv4_silu_l2_fused_q38):
;      c0[0x160] u64 qkv_out_va    ([B, 5120] f16 = buf_b, row stride 10240 B)
;      c0[0x168] u64 qkv_in_va     ([B, 5120] f16 = buf_a, row stride 10240 B)
;      c0[0x170] u64 conv_w_t_va   ([4, 5120] f32)
;      c0[0x178] u64 conv_st0_va   ([3, 5120] f32)
;      c0[0x180] u64 conv_st1_va   ([3, 5120] f32)
;      c0[0x188] u64 state_va      ([+16] = u32 B, [+24] = u32 conv_parity)
; ============================================================================
align 256
k_conv4_silu_l2_f16_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h (0..7=Q, 8..15=K, 16..39=V)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t_blk (0..ceil(B/32)-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_out_va (FP16)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; qkv_in_va  (FP16)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    S_LDG_E             R10, R14, 16, CTRL_WR(4, 1)         ; B (bar 4)
    S_LDG_E             R13, R14, 24, CTRL_WR(4, 1)         ; conv_parity (bar 4)

    S_SHF_R_U32_I       R12, R0,  5, CTRL_WAIT(15, 6)       ; warp_id (0..3)
    S_SHL_I             R12, R12, 3, CTRL_ALU(6)            ; warp_id * 8
    S_IMAD_I            R2,  R2,  32, R12, CTRL_ALU(6)      ; t0 (multiple of 8!)

    S_ISETP_U32_R       CMP_GE, P0, R2, R10, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_I           R14, R2, 8, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R14, R14, R10, CTRL_ALU(6)          ; t_end
    S_ISETP_U32_R       CMP_EQ, P5, R14, R10, CTRL_ALU(1)   ; P5 = last active warp!
    S_ISETP_U32_I       CMP_LT, P4, R1,  16,  CTRL_ALU(1)   ; P4 = Q/K head
    S_ISETP_U32_I       CMP_LT, P1, R1,  8,   CTRL_YLD(13)  ; P1 = Q head

    S_MOV_I             R11, F32_INV_SQRT128, CTRL_ALU(1)
    S_MOV_I             R12, F32_ONE, CTRL_ALU(6)
    S_SEL_R             R11, R11, R12, P1, CTRL_ALU(1)

    ; ch0 (R15) = h*128 + lane*4 (0..5116)
    S_SHL_I             R15, R1, 7, CTRL_ALU(6)
    S_IMAD_I            R15, R3, 4, R15, CTRL_ALU(6)

    ; Load FP32 conv_w_t[0..3, ch0..+3] -> R16..R31 (bar 0)
    S_MOV_C0            R56, 0x170, CTRL_ALU(1)
    S_MOV_C0            R57, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R15, 4, R56, CTRL_ALU(6)
    S_LDG_E_128         R16, R56, 0,     CTRL_WR(0, 1)
    S_LDG_E_128         R20, R56, 20480, CTRL_WR(0, 1)
    S_LDG_E_128         R24, R56, 40960, CTRL_WR(0, 1)
    S_LDG_E_128         R28, R56, 61440, CTRL_WR(0, 1)

    ; Select FP32 conv_st_src (R58:R59) and conv_st_dst (R8:R9)
    S_MOV_C0            R52, 0x178, CTRL_ALU(1)
    S_MOV_C0            R53, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x180, CTRL_ALU(1)
    S_MOV_C0            R55, 0x184, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_SEL_R             R58, R52, R54, P2, CTRL_ALU(1)
    S_SEL_R             R59, R53, R55, P2, CTRL_ALU(1)
    S_SEL_R             R8,  R54, R52, P2, CTRL_ALU(1)
    S_SEL_R             R9,  R55, R53, P2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R15, 4, R58, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8,  CTRL_ALU(6)

    ; Load initial 3-token FP32 history h0 (R32..35), h1 (R36..39), h2 (R40..43)!
    S_ISETP_U32_I       CMP_EQ, P3, R2, 0, CTRL_YLD(13)
    S_BRA               .c3f_from_st, PRED_P3, CTRL_ALU(5)

    ; t0 >= 8: read FP16 qkv_in[t0-3..t0-1] (stride 10240 B!) via LDG.E.64 & unpack in-place -> FP32!
    S_IADD3_I           R52, R2, -3, RZ, CTRL_ALU(6)
    S_IMAD_I            R52, R52, 5120, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R52, 2, R6, CTRL_ALU(6)
    S_LDG_E_64          R32, R52, 0,     CTRL_WR(1, 1)
    S_LDG_E_64          R36, R52, 10240, CTRL_WR(1, 1)
    S_LDG_E_64          R40, R52, 20480, CTRL_WR(1, 2)
    ; Unpack h0, h1, h2 in-place (wait bar 1 = mask 2!)
    S_F16_TO_F32_H1     R35, R33, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H0     R34, R33, CTRL_ALU(1)
    S_F16_TO_F32_H1     R33, R32, CTRL_ALU(1)
    S_F16_TO_F32_H0     R32, R32, CTRL_ALU(1)
    S_F16_TO_F32_H1     R39, R37, CTRL_ALU(1)
    S_F16_TO_F32_H0     R38, R37, CTRL_ALU(1)
    S_F16_TO_F32_H1     R37, R36, CTRL_ALU(1)
    S_F16_TO_F32_H0     R36, R36, CTRL_ALU(1)
    S_F16_TO_F32_H1     R43, R41, CTRL_ALU(1)
    S_F16_TO_F32_H0     R42, R41, CTRL_ALU(1)
    S_F16_TO_F32_H1     R41, R40, CTRL_ALU(1)
    S_F16_TO_F32_H0     R40, R40, CTRL_ALU(9)
    S_BRA               .c3f_hist_ok, PRED_PT, CTRL_ALU(5)

.c3f_from_st:
    ; t0 == 0: FP32 conv_st_src (stride 20480 B)
    S_LDG_E_128         R32, R58, 0,     CTRL_WR(1, 1)
    S_LDG_E_128         R36, R58, 20480, CTRL_WR(1, 1)
    S_LDG_E_128         R40, R58, 40960, CTRL_WR(1, 2)

.c3f_hist_ok:
    ; Set FP16 out_ptr (R4:R5) and FP16 in_ptr (R6:R7) to [t0, ch0] (*2 bytes!)
    S_IMAD_I            R48, R2, 5120, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R48, 2, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R48, 2, R6, CTRL_ALU(6)
    ; Preload first token FP16 h3 (t = t0) into R44:R45 (bar 4)!
    S_LDG_E_64          R44, R6, 0, CTRL_WR(4, 2)
    ; Wait w (bar 0) + h0..h2 (bar 1) = mask 3
    S_MOV_I             R12, 1, CTRL_WAIT(3, 6)

.c3f_lp:
    ; 1. First 3 taps: y = w0*h0 + w1*h1 + w2*h2 (overlaps FP16 h3 bar 4 load!)
    S_FMUL_R            R48, R16, R32, CTRL_ALU(1)
    S_FMUL_R            R49, R17, R33, CTRL_ALU(1)
    S_FMUL_R            R50, R18, R34, CTRL_ALU(1)
    S_FMUL_R            R51, R19, R35, CTRL_ALU(6)
    S_FFMA_R            R48, R20, R36, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R21, R37, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R22, R38, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R23, R39, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R24, R40, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R25, R41, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R26, R42, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R27, R43, R51, CTRL_ALU(6)

    ; 2. Wait FP16 h3 (bar 4 = mask 16 -> frees in_ptr R6:R7!), unpack R44:45 -> R44..47 FP32!
    Q20_GDN_UNPACK4_F16_INPLACE R44, 16

    ; Tap 3: y += w3*h3
    S_FFMA_R            R48, R28, R44, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R29, R45, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R30, R46, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R31, R47, R51, CTRL_ALU(1)

    ; Advance t (R2) and FP16 in_ptr (+10240 B); prefetch next FP16 token into R56:R57 (bar 4)!
    S_IADD3_I           R2,  R2,  1,     RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R12, 10240, R6, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R2, R14, CTRL_YLD(13)
    S_LDG_E_64          R56, R6, 0, CTRL_WR(4, 1), PRED_P0

    ; Shift FP32 history window: h0=h1, h1=h2, h2=h3
    S_MOV_R             R32, R36, CTRL_ALU(1)
    S_MOV_R             R33, R37, CTRL_ALU(1)
    S_MOV_R             R34, R38, CTRL_ALU(1)
    S_MOV_R             R35, R39, CTRL_ALU(1)
    S_MOV_R             R36, R40, CTRL_ALU(1)
    S_MOV_R             R37, R41, CTRL_ALU(1)
    S_MOV_R             R38, R42, CTRL_ALU(1)
    S_MOV_R             R39, R43, CTRL_ALU(1)
    S_MOV_R             R40, R44, CTRL_ALU(1)
    S_MOV_R             R41, R45, CTRL_ALU(1)
    S_MOV_R             R42, R46, CTRL_ALU(1)
    S_MOV_R             R43, R47, CTRL_ALU(1)

    ; 3. Exact FP32 SiLU: y = y / (1 + exp(-y)) (bars 0..3)
    S_FMUL_I            R52, R48, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R53, R49, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R54, R50, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R55, R51, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R52, R52, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R53, R53, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R54, R54, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R55, R55, CTRL_WR(3, 4)
    S_FADD_I            R52, R52, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R53, R53, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R54, R54, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R55, R55, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R52, R52, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R53, R53, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R54, R54, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R55, R55, CTRL_WR(3, 4)
    S_FMUL_R            R48, R48, R52, CTRL_WAIT(1, 1)
    S_FMUL_R            R49, R49, R53, CTRL_WAIT(2, 1)
    S_FMUL_R            R50, R50, R54, CTRL_WAIT(4, 1)
    S_FMUL_R            R51, R51, R55, CTRL_WAIT(8, 6)

    ; 4. CTA-uniform FP32 L2-norm for Q (h<8) & K (8<=h<16)
    S_BRA               .c3f_store, PRED_NP4, CTRL_ALU(5)
    S_FMUL_R            R52, R48, R48, CTRL_ALU(6)
    S_FFMA_R            R52, R49, R49, R52, CTRL_ALU(6)
    S_FFMA_R            R52, R50, R50, R52, CTRL_ALU(6)
    S_FFMA_R            R52, R51, R51, R52, CTRL_ALU(6)
    Q20_GDN_WARP_SUM_F32 R52, R53
    S_FADD_I            R52, R52, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R52, R52, CTRL_WR(0, 4)
    S_FMUL_R            R52, R52, R11, CTRL_WAIT(1, 6)
    S_FMUL_R            R48, R48, R52, CTRL_ALU(1)
    S_FMUL_R            R49, R49, R52, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R52, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R52, CTRL_ALU(6)

.c3f_store:
    ; 5. Pack 4 FP32 -> 2 FP16x2 (F2F stall=4!) & store FP16 buf_b via STG.E.64!
    Q20_GDN_PACK4_F16_INPLACE R48, R49, R50, R51, R52, R53
    S_STG_E_64          R4, 0, R52, CTRL_RD(5, 2)
    S_BRA               .c3f_exit_lp, PRED_NP0, CTRL_ALU(5)

    ; Advance FP16 out_ptr (+10240 B, wait STG bar 5 = mask 32) & move prefetched FP16 next_h3 (bar 4 = mask 16) -> R44:R45
    S_IMAD_WIDE_U32_I   R4,  R12, 10240, R4, CTRL_WAIT(32, 1)
    S_MOV_R             R44, R56, CTRL_WAIT(16, 1)
    S_MOV_R             R45, R57, CTRL_ALU(4)
    S_BRA               .c3f_lp, PRED_PT, CTRL_ALU(5)

.c3f_exit_lp:
    ; 6. Save final 3-token FP32 history (R32..R43) to conv_st_dst (ONLY warp with t_end == B!)
    S_BRA               .c3f_done, PRED_NP5, CTRL_ALU(5)
    S_STG_E_128         R8, 0,     R32, CTRL_RD(5, 1)
    S_STG_E_128         R8, 20480, R36, CTRL_RD(5, 1)
    S_STG_E_128         R8, 40960, R40, CTRL_RD(5, 2)

.c3f_done:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256


; ============================================================================
align 256
k_gdn_wy_prep_32_f16_sm70:
    S_S2R               R80, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R81, SR_CTAID_X, CTRL_WR(1, 1)      ; vh  (0..23)
    S_S2R               R82, SR_CTAID_Y, CTRL_WR(2, 1)      ; ch  (0..15)
    S_S2R               R83, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R0,  0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R1,  0x184, CTRL_ALU(6)
    S_LDG_E             R2,  R0, 16, CTRL_WR(4, 4)          ; B (bar 4)

    S_ISETP_U32_I       CMP_LT, P0, R2, 32, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Wait SR bars 0..3 (mask 15) and compute persistent coords
    S_SHF_R_U32_I       R84, R80, 5, CTRL_WAIT(15, 1)       ; warp_id (0..3)
    S_LOP3_I            R85, R81, 7, LOP3_AND, CTRL_ALU(1)  ; kh = vh & 7
    S_LOP3_I            R3,  R83, 3, LOP3_AND, CTRL_ALU(1)  ; lane & 3
    S_SHF_R_U32_I       R4,  R83, 4, CTRL_ALU(1)            ; bit4
    S_LOP3_I            R5,  R83, 12, LOP3_AND, CTRL_ALU(1) ; qp * 4
    S_LOP3_I            R6,  R83, 1, LOP3_AND, CTRL_ALU(1)  ; lane & 1
    S_LOP3_I            R7,  R83, 2, LOP3_AND, CTRL_ALU(6)  ; lane & 2

    S_IMAD_I            R86, R4, 4, R3, CTRL_ALU(1)         ; row_A (0..7)
    S_IMAD_I            R88, R4, 4, R6, CTRL_ALU(1)         ; row_c0 (0,1,4,5)
    S_IMAD_I            R89, R5, 2, R7, CTRL_ALU(6)         ; col_c0 (0,2,8,10,16,18,24,26)
    S_IMAD_I            R87, R5, 2, R86, CTRL_ALU(6)        ; row_B (0..31)

    ; Precompute SMEM bases
    S_IMAD_I            R8,  R84, 8, R86, CTRL_ALU(6)       ; w*8 + row_A (0..31)
    S_SHL_I             R96, R8,  8, CTRL_ALU(1)            ; s_A_base (*256)
    S_SHL_I             R97, R87, 8, CTRL_ALU(1)            ; s_B_base (*256)
    S_LOP3_I            R98, R8,  15, LOP3_AND, CTRL_ALU(1) ; s_A_mod16
    S_LOP3_I            R99, R87, 15, LOP3_AND, CTRL_ALU(1) ; s_B_mod16
    S_SHL_I             R100, R8, 6, CTRL_ALU(6)            ; (w*8+row_A)*64
    S_IADD3_I           R100, R100, 0x4000, RZ, CTRL_ALU(1) ; s_T_base
    S_MOV_R             R102, R3, CTRL_ALU(1)               ; rr_b_row0 = lane & 3
    S_SHF_R_U32_I       R9,  R5,  1, CTRL_ALU(6)            ; qp * 2
    S_IADD3_R           R103, R9, R4, RZ, CTRL_ALU(1)       ; rr_b_col8 = qp*2 + bit4 (0..7)

    ; Precompute global bases
    S_MOV_C0            R90, 0x160, CTRL_ALU(1)             ; qkv_va
    S_MOV_C0            R91, 0x164, CTRL_ALU(1)
    S_MOV_C0            R92, 0x178, CTRL_ALU(1)             ; wy_va
    S_MOV_C0            R93, 0x17c, CTRL_ALU(6)

    S_SHL_I             R10, R82, 5, CTRL_ALU(6)            ; t0 = ch * 32
    S_IMAD_WIDE_U32_I   R90, R10, 10240, R90, CTRL_ALU(1)   ; qkv_ch_va (FP16: 5120*2B!)
    S_SHL_I             R11, R81, 17, CTRL_ALU(1)           ; vh << 17
    S_SHL_I             R12, R82, 13, CTRL_ALU(6)           ; ch << 13
    S_IADD3_R           R94, R11, R12, RZ, CTRL_ALU(6)      ; head_chunk_off_8k
    S_SHF_R_U32_I       R95, R94, 2, CTRL_ALU(6)            ; head_chunk_off_2k

    ; ========================================================================
    ; Step 1: Warp 0 loads log2_g & beta -> 0-divergence SHFL.UP Hillis-Steele
    ;         prefix sum ell2[0..31] + scales + predicated g_end store!
    ;         (100% Volta ITS safe: zero intra-warp branches!)
    ; ========================================================================
    S_ISETP_U32_I       CMP_NE, P0, R84, 0, CTRL_YLD(13)
    S_BRA               .p1_sync3, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R0, 0x168, CTRL_ALU(1)              ; sa_va
    S_MOV_C0            R1, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R2, 0x170, CTRL_ALU(1)              ; sb_va
    S_MOV_C0            R3, 0x174, CTRL_ALU(6)
    S_IADD3_R           R4, R10, R83, RZ, CTRL_ALU(6)       ; t = t0 + lane
    S_IMAD_I            R5, R4, 64, R81, CTRL_ALU(6)        ; t*64 + vh
    S_IMAD_WIDE_U32_I   R0, R5, 4, R0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R5, 4, R2, CTRL_ALU(6)
    S_LDG_E             R6, R0, 128, CTRL_WR(0, 1)          ; log2_g = sa[t, vh+32] (bar 0)
    S_LDG_E             R7, R2, 0,   CTRL_WR(1, 2)          ; beta   = sb[t, vh]    (bar 1)
    S_SHL_I             R8, R83, 2, CTRL_ALU(6)             ; lane * 4
    S_STS               R8, 0x5080, R7, CTRL_RD_WAIT(5, 2, 2)

    ; 5-step 0-divergence Sklansky-Butterfly inclusive prefix sum of R6 (log2_g):
    ;   R6 = s (inclusive prefix sum ell2[lane]), R1 = tot (block sum -> ell2[31] in ALL lanes!)
    ;   Uses ONLY verified S_SHFL_BFLY + predicated FADD (0 intra-warp divergence!).
    S_MOV_R             R1, R6, CTRL_WAIT(1, 6)             ; wait log2_g bar 0; tot = log2_g
    %assign _sd 1
    %rep 5
        S_SHFL_BFLY     R11, R1, _sd, CTRL_WR(0, 1)
        S_LOP3_I        R12, R83, _sd, LOP3_AND, CTRL_ALU(6)
        S_ISETP_U32_I   CMP_NE, P0, R12, 0, CTRL_YLD(13)
        S_FADD_R        R6, R6, R11, CTRL_WAIT(1, 1), PRED_P0
        S_FADD_R        R1, R1, R11, CTRL_ALU(6)
        %assign _sd (_sd * 2)
    %endrep

    ; Store ell2[lane] (R6) to 0x5000; R1 ALREADY holds ell2[31] in every lane!
    S_STS               R8, 0x5000, R6, CTRL_RD(5, 1)
    S_MOV_I             R3, WY_F32_NEG_150, CTRL_ALU(6)

    ; Compute q_g_scale (0x5200), k_bg_scale (0x5100), k_d_scale (0x5180), & g_end!
    S_FSUB_R            R4, R1, R6, CTRL_ALU(1)             ; ell2[31] - ell2[lane] (<= 0)
    S_FMAX_R            R5, R6, R3, CTRL_ALU(6)             ; max(ell2[lane], -150)
    S_FMAX_R            R4, R4, R3, CTRL_ALU(6)             ; max(ell2[31]-ell2[lane], -150)
    S_FMIN_R            R5, R5, RZ, CTRL_ALU(1)             ; clamp <= 0
    S_FMIN_R            R4, R4, RZ, CTRL_ALU(6)             ; clamp <= 0
    S_MUFU              MUFU_EX2, R5, R5, CTRL_WR(0, 1)     ; q_g_scale = 2^ell2[lane]
    S_MUFU              MUFU_EX2, R4, R4, CTRL_WR(1, 4)     ; k_d_scale = 2^(ell2[31]-ell2[lane])

    S_FMUL_R            R9, R7, R5, CTRL_WAIT(1, 6)         ; k_bg_scale = beta * q_g_scale
    S_STS               R8, 0x5200, R5, CTRL_RD(5, 1)
    S_STS               R8, 0x5100, R9, CTRL_RD(5, 1)
    S_STS               R8, 0x5180, R4, CTRL_RD_WAIT(5, 2, 2)

    ; Lane 31 writes g_end = q_g_scale[31] = 2^ell2[31] via PREDICATED STG (0 divergence!)
    S_ISETP_U32_I       CMP_EQ, P1, R83, 31, CTRL_ALU(1)
    S_SHL_I             R11, R81, 6, CTRL_ALU(6)            ; vh * 64
    S_IMAD_I            R11, R82, 4, R11, CTRL_ALU(6)       ; + ch * 4
    S_IADD3_I           R11, R11, WY_GEND_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R11, 1, R92, CTRL_ALU(6)
    S_STG_E             R10, 0, R5, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(48, 1)                    ; wait bar 4 (STG) + bar 5 (STS)!

.p1_sync3:
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 2: Load K[32, 128] -> smem_K (0x0000, 16B swiz),
    ;                           smem_X (= K_bg, 0x2000, 8B RR swiz),
    ;                           global K_d (wy_va + WY_KD_OFF + off8k)
    ; ========================================================================
    S_SHF_R_U32_I       R24, R80, 4, CTRL_ALU(1)            ; t_row0 (0..7)
    S_LOP3_I            R25, R80, 15, LOP3_AND, CTRL_ALU(6) ; t_c16  (0..15)

    ; k_src_ptr (R26:R27) = qkv_ch_va + 2048 + kh*256 + t_row0*10240 + t_c16*16 (FP16!)
    S_SHL_I             R0, R85, 8, CTRL_ALU(6)             ; kh * 256
    S_IADD3_I           R0, R0, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R0, R24, 10240, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R25, 16, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R0, 1, R90, CTRL_ALU(1)

    ; kd_dst_ptr (R28:R29) = wy_va + WY_KD_OFF + head_chunk_off_8k + t_row0*256 + t_c16*16
    S_IADD3_I           R1, R94, WY_KD_OFF, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R24, 256, R1, CTRL_ALU(6)
    S_IMAD_I            R1, R25, 16,  R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R1, 1, R92, CTRL_ALU(1)

    S_MOV_I             R30, 0, CTRL_ALU(1)                 ; pass r_add = 0, 8, 16, 24
    S_MOV_I             R31, 1, CTRL_ALU(6)                 ; const 1

.p2_k_lp:
    S_IADD3_R           R18, R24, R30, RZ, CTRL_ALU(6)      ; r (0..31)
    S_SHL_I             R19, R18, 2, CTRL_ALU(6)            ; r * 4
    S_LDG_E_128         R8,  R26, 0,  CTRL_WR(0, 1)         ; FP16 K[0..7] in ONE 128b load (bar 0)!
    S_LDS               R16, R19, 0x5100, CTRL_WR(2, 1)     ; k_bg_s (bar 2)
    S_LDS               R17, R19, 0x5180, CTRL_WR(2, 2)     ; k_d_s  (bar 2)

    ; 2a. Raw FP16 K -> smem_K DIRECTLY (0x0000, col_16b ^ (r&15), 0 F2F!)
    S_LOP3_I            R12, R18, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R12, R25, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(1)
    S_SHL_I             R13, R18, 8, CTRL_ALU(6)
    S_IADD3_R           R12, R13, R12, RZ, CTRL_ALU(6)
    S_STS_128           R12, 0x0000, R8, CTRL_RD_WAIT(5, 1, 2) ; wait K bar 0, store directly!

    ; Unpack FP16 K (R8..R11) -> FP32 (R0..R7) for exact FP32 K_bg & K_d scaling!
    Q20_GDN_UNPACK8_F16 R8, R0, 0

    ; 2b. K_bg = K * k_bg_s -> smem_X (0x2000, u_8b ^ mask(r&3))
    S_FMUL_R            R8,  R0, R16, CTRL_WAIT(36, 1)      ; wait LDS bar 2 + STS bar 5
    S_FMUL_R            R9,  R1, R16, CTRL_ALU(1)
    S_FMUL_R            R10, R2, R16, CTRL_ALU(1)
    S_FMUL_R            R11, R3, R16, CTRL_ALU(1)
    S_FMUL_R            R12, R4, R16, CTRL_ALU(1)
    S_FMUL_R            R13, R5, R16, CTRL_ALU(1)
    S_FMUL_R            R14, R6, R16, CTRL_ALU(1)
    S_FMUL_R            R15, R7, R16, CTRL_ALU(6)
    Q20_WY_F32x8_TO_F16x8   8, 8                                ; R8..R11 = f16x8(K_bg)

    ; Compute 8B RR swizzle mask(r) = (r & 1) | ((r & 2) << 2)
    S_LOP3_I            R12, R18, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R18, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_OR, CTRL_ALU(6) ; mask(r) in {0,1,8,9}
    S_SHL_I             R14, R25, 1, CTRL_ALU(6)            ; u0 = t_c16 * 2
    S_IADD3_I           R15, R14, 1, RZ, CTRL_ALU(6)        ; u1 = u0 + 1
    S_LOP3_R            R14, R14, R12, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R15, R15, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R14, R14, 3, CTRL_ALU(1)
    S_SHL_I             R15, R15, 3, CTRL_ALU(1)
    S_SHL_I             R13, R18, 8, CTRL_ALU(6)            ; r * 256
    S_IADD3_R           R14, R13, R14, RZ, CTRL_ALU(1)
    S_IADD3_R           R15, R13, R15, RZ, CTRL_ALU(6)
    S_STS_64            R14, 0x2000, R8,  CTRL_RD(5, 1)
    S_STS_64            R15, 0x2000, R10, CTRL_RD(5, 2)

    ; 2c. K_d = K * k_d_s -> global K_d (coalesced STG.E.128!)
    S_FMUL_R            R0, R0, R17, CTRL_ALU(1)
    S_FMUL_R            R1, R1, R17, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R17, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R17, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R17, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R17, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R17, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R17, CTRL_ALU(6)
    Q20_WY_F32x8_TO_F16x8   0, 0                                ; R0..R3 = f16x8(K_d)
    S_STG_E_128         R28, 0, R0, CTRL_RD(4, 2)

    S_IMAD_WIDE_U32_I   R26, R31, 81920,  R26, CTRL_WAIT(48, 1) ; +8*10240B (wait bar 4+5!)
    S_IMAD_WIDE_U32_I   R28, R31, 2048,   R28, CTRL_ALU(1)      ; +8*256B
    S_IADD3_I           R30, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R30, 32, CTRL_YLD(13)
    S_BRA               .p2_k_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 3: KK[32, 32] = K @ K^T (HMMA.884.RC) -> strictly lower A in 0x4000
    ; ========================================================================
    Q20_WY_MATMUL_RC_32x128 0x0000, 0x0000, R96, R97, R98, R99, q20p3_kk

    ; Compute strictly lower-triangular A[i, j] = (i > j) ? beta[i] * 2^(ell2[i]-ell2[j]) * KK[i,j] : 0
    ; 2 rows: r0 = w*8 + row_c0, r2 = r0 + 2
    ; 4 cols: c0 = col_c0, c1 = c0+1, c4 = c0+4, c5 = c0+5
    S_IMAD_I            R20, R84, 8, R88, CTRL_ALU(6)       ; r0
    S_IADD3_I           R21, R20, 2, RZ, CTRL_ALU(1)        ; r2
    S_MOV_R             R22, R89, CTRL_ALU(1)               ; c0
    S_IADD3_I           R23, R89, 1, RZ, CTRL_ALU(1)        ; c1
    S_IADD3_I           R24, R89, 4, RZ, CTRL_ALU(1)        ; c4
    S_IADD3_I           R25, R89, 5, RZ, CTRL_ALU(6)        ; c5

    ; Load ell2[r0], ell2[r2], beta[r0], beta[r2], ell2[c0,c1,c4,c5]
    S_SHL_I             R0, R20, 2, CTRL_ALU(1)
    S_SHL_I             R1, R21, 2, CTRL_ALU(1)
    S_SHL_I             R2, R22, 2, CTRL_ALU(1)
    S_SHL_I             R3, R24, 2, CTRL_ALU(6)
    S_LDS               R26, R0, 0x5000, CTRL_WR(0, 1)      ; ell2[r0]
    S_LDS               R27, R1, 0x5000, CTRL_WR(0, 1)      ; ell2[r2]
    S_LDS               R28, R0, 0x5080, CTRL_WR(0, 1)      ; beta[r0]
    S_LDS               R29, R1, 0x5080, CTRL_WR(0, 1)      ; beta[r2]
    S_LDS_64            R30, R2, 0x5000, CTRL_WR(1, 1)      ; ell2[c0], ell2[c1]
    S_LDS_64            R32, R3, 0x5000, CTRL_WR(1, 2)      ; ell2[c4], ell2[c5]

    S_MOV_I             R34, WY_F32_NEG_150, CTRL_WAIT(3, 6)

    ; Macro: apply strictly-lower decay & beta to 4 elements of one row!
    ; args: r_reg, ell_r, beta_r, a0, a1, a4, a5
    %macro Q20_WY_APPLY_STRICT_ROW 7
        S_FSUB_R        R4, %2, R30, CTRL_ALU(1)
        S_FSUB_R        R5, %2, R31, CTRL_ALU(1)
        S_FSUB_R        R6, %2, R32, CTRL_ALU(1)
        S_FSUB_R        R7, %2, R33, CTRL_ALU(6)
        S_FMAX_R        R4, R4, R34, CTRL_ALU(1)
        S_FMAX_R        R5, R5, R34, CTRL_ALU(1)
        S_FMAX_R        R6, R6, R34, CTRL_ALU(1)
        S_FMAX_R        R7, R7, R34, CTRL_ALU(6)
        S_FMIN_R        R4, R4, RZ,  CTRL_ALU(1)
        S_FMIN_R        R5, R5, RZ,  CTRL_ALU(1)
        S_FMIN_R        R6, R6, RZ,  CTRL_ALU(1)
        S_FMIN_R        R7, R7, RZ,  CTRL_ALU(6)
        S_MUFU          MUFU_EX2, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_EX2, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_EX2, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_EX2, R7, R7, CTRL_WR(3, 4)
        S_ISETP_U32_R   CMP_GT, P0, %1, R22, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GT, P1, %1, R23, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GT, P2, %1, R24, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GT, P3, %1, R25, CTRL_YLD(13)
        S_FMUL_R        R4, R4, %3, CTRL_WAIT(1, 1)
        S_FMUL_R        R5, R5, %3, CTRL_WAIT(2, 1)
        S_FMUL_R        R6, R6, %3, CTRL_WAIT(4, 1)
        S_FMUL_R        R7, R7, %3, CTRL_WAIT(8, 6)
        S_FMUL_R        %4, %4, R4, CTRL_ALU(1)
        S_FMUL_R        %5, %5, R5, CTRL_ALU(1)
        S_FMUL_R        %6, %6, R6, CTRL_ALU(1)
        S_FMUL_R        %7, %7, R7, CTRL_ALU(6)
        S_FSEL_R        %4, %4, RZ, P0, CTRL_ALU(1)
        S_FSEL_R        %5, %5, RZ, P1, CTRL_ALU(1)
        S_FSEL_R        %6, %6, RZ, P2, CTRL_ALU(1)
        S_FSEL_R        %7, %7, RZ, P3, CTRL_ALU(6)
    %endmacro

    Q20_WY_APPLY_STRICT_ROW R20, R26, R28, R40, R41, R44, R45
    Q20_WY_APPLY_STRICT_ROW R21, R27, R29, R42, R43, R46, R47

    ; Store A[32, 32] FP32 into smem_A (0x4000, stride 128B)
    S_SHL_I             R0, R20, 7, CTRL_ALU(1)             ; r0 * 128
    S_SHL_I             R1, R22, 2, CTRL_ALU(6)             ; c0 * 4
    S_IADD3_R           R0, R0, R1, RZ, CTRL_ALU(6)
    S_STS_64            R0, 0x4000, R40, CTRL_RD(5, 1)
    S_STS_64            R0, 0x4010, R44, CTRL_RD(5, 1)
    S_STS_64            R0, 0x4100, R42, CTRL_RD(5, 1)
    S_STS_64            R0, 0x4110, R46, CTRL_RD(5, 2)

    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 4: 4-Warp Parallel Block-Recursive Exact FP32 Inversion T = (I + A)^(-1)
    ;         In-place in 0x4000..0x4FFF (saves 4KB SMEM -> 3 CTAs/SM @ 0x5300!):
    ;           Level 1: 4 warps invert 4x (8x8) diag blocks in registers via SHFL_IDX!
    ;           Level 2: 4 warps merge 2x (8x8) off-diag blocks (T_10, T_32)
    ;           Level 3: 4 warps merge 1x (16x16) bottom-left block (T_bl)
    ; ========================================================================

    ; --- Level 1: Warp w (R84=0..3) inverts 8x8 diag block w in R0..R7! ---
    ; j = lane & 7 (R10), P6 = (lane < 8)
    S_LOP3_I            R10, R83, 7, LOP3_AND, CTRL_ALU(1)      ; j (0..7)
    S_ISETP_U32_I       CMP_LT, P6, R83, 8, CTRL_ALU(1)         ; P6 = (lane < 8)
    S_IMAD_I            R12, R84, 1056, RZ, CTRL_ALU(6)         ; w * (8*128 + 8*4)
    S_IMAD_I            R12, R10, 4, R12, CTRL_ALU(6)           ; block_w base + j*4
    S_MOV_I             R11, F32_ONE, CTRL_ALU(1)

    ; Row i=0: T_ww[0, j] = (j == 0) ? 1.0f : 0.0f
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_YLD(13)
    S_FSEL_R            R0, R11, RZ, P0, CTRL_ALU(6)
    S_STS               R12, 0x4000, R0, CTRL_RD(5, 2), PRED_P6

    ; Unrolled rows i = 1..7: T[i, j] = sum_{m=0..i-1} (-A[i, m]) * T[m, j] + (j==i)
    %assign _ti 1
    %rep 7
        S_LDS           R8, R12, (0x4000 + _ti*128), CTRL_WR(0, 4)
        S_FSUB_R        R8, RZ, R8, CTRL_WAIT(1, 6)             ; -A[i, j]
        ; m = 0
        S_SHFL_IDX      R9, R8, 0, CTRL_WR(0, 4)
        S_FMUL_R        _ti, R9, R0, CTRL_WAIT(1, 6)
        %assign _tm 1
        %rep (_ti - 1)
            S_SHFL_IDX  R9, R8, _tm, CTRL_WR(0, 4)
            S_FFMA_R    _ti, R9, _tm, _ti, CTRL_WAIT(1, 6)
            %assign _tm (_tm + 1)
        %endrep
        S_ISETP_U32_I   CMP_EQ, P0, R10, _ti, CTRL_YLD(13)
        S_FSEL_R        _ti, R11, _ti, P0, CTRL_ALU(6)
        S_STS           R12, (0x4000 + _ti*128), _ti, CTRL_RD(5, 2), PRED_P6
        %assign _ti (_ti + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Level 2: 2x parallel 8x8 merges: T_10 = -T_11 @ A_10 @ T_00, T_32 = -T_33 @ A_32 @ T_22 ---
    ; 128 threads = 1 elem/thread: g = w>>1 (0..1), r = (w&1)*4 + (lane>>3) (0..7), c = lane&7 (0..7)
    S_SHF_R_U32_I       R13, R84, 1, CTRL_ALU(1)                ; g (0 or 1)
    S_LOP3_I            R14, R84, 1, LOP3_AND, CTRL_ALU(1)      ; w & 1
    S_SHF_R_U32_I       R15, R83, 3, CTRL_ALU(6)                ; lane >> 3 (0..3)
    S_IMAD_I            R14, R14, 4, R15, CTRL_ALU(6)           ; r (0..7)
    ; blk_base (R16) = g * 2112 (= g * (16*128 + 16*4))
    S_IMAD_I            R16, R13, 2112, RZ, CTRL_ALU(6)
    ; r_off (R17) = blk_base + r*128, c_off (R18) = blk_base + c*4
    S_IMAD_I            R17, R14, 128, R16, CTRL_ALU(1)
    S_IMAD_I            R18, R10, 4,   R16, CTRL_ALU(6)
    S_IMAD_I            R19, R10, 4,   R17, CTRL_ALU(6)         ; dst = blk_base + r*128 + c*4

    ; Step 2a: X[r, c] = sum_{k=0..7} A_off[r, k] * T_top[k, c] (pipelined pairs!)
    ; A_off at +0x4400, T_top at +0x4000
    S_MOV_I             R0, F32_ZERO, CTRL_ALU(1)
    %assign _k2 0
    %rep 4
        S_LDS           R2, R17, (0x4400 + (_k2*2)*4),     CTRL_WR(0, 1)
        S_LDS           R3, R18, (0x4000 + (_k2*2)*128),   CTRL_WR(0, 1)
        S_LDS           R4, R17, (0x4400 + (_k2*2+1)*4),   CTRL_WR(1, 1)
        S_LDS           R5, R18, (0x4000 + (_k2*2+1)*128), CTRL_WR(1, 4)
        S_FFMA_R        R0, R2, R3, R0, CTRL_WAIT(1, 6)
        S_FFMA_R        R0, R4, R5, R0, CTRL_WAIT(2, 6)
        %assign _k2 (_k2 + 1)
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)                             ; all reads of A_off complete!
    S_STS               R19, 0x4400, R0, CTRL_RD(5, 2)          ; overwrite A_off with X!
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Step 2b: T_off[r, c] = - sum_{k=0..7} T_bot[r, k] * X[k, c]
    ; T_bot at +0x4420, X at +0x4400
    S_MOV_I             R0, F32_ZERO, CTRL_ALU(1)
    %assign _k2 0
    %rep 4
        S_LDS           R2, R17, (0x4420 + (_k2*2)*4),     CTRL_WR(0, 1)
        S_LDS           R3, R18, (0x4400 + (_k2*2)*128),   CTRL_WR(0, 1)
        S_LDS           R4, R17, (0x4420 + (_k2*2+1)*4),   CTRL_WR(1, 1)
        S_LDS           R5, R18, (0x4400 + (_k2*2+1)*128), CTRL_WR(1, 4)
        S_FFMA_R        R0, R2, R3, R0, CTRL_WAIT(1, 6)
        S_FFMA_R        R0, R4, R5, R0, CTRL_WAIT(2, 6)
        %assign _k2 (_k2 + 1)
    %endrep
    S_FSUB_R            R0, RZ, R0, CTRL_ALU(6)                 ; negate!
    S_BAR_SYNC          CTRL_ALU(6)                             ; all reads of X complete!
    S_STS               R19, 0x4400, R0, CTRL_RD(5, 2)          ; overwrite X with final T_10/T_32!
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Level 3: 16x16 merge: T_bl = -T_br @ A_bl @ T_tl (ALL 128 threads, 2 elems/thread!) ---
    ; r = w*4 + (lane>>3) (0..15), c0 = lane&7 (0..7), c1 = c0+8 (8..15)
    S_IMAD_I            R14, R84, 4, R15, CTRL_ALU(6)           ; r (0..15)
    S_SHL_I             R17, R14, 7, CTRL_ALU(1)                ; r * 128
    S_SHL_I             R18, R10, 2, CTRL_ALU(6)                ; c0 * 4
    S_IADD3_R           R19, R17, R18, RZ, CTRL_ALU(6)          ; r*128 + c0*4

    ; Step 3a: X[r, c0..c1] = sum_{k=0..15} A_bl[r, k] * T_tl[k, c0..c1]
    ; A_bl at 0x4800 + r*128 + k*4; T_tl at 0x4000 + k*128 + c0*4 (+32 for c1)
    S_MOV_I             R0, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R1, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(6)                     ; k = 0..14 step 2
.p4_l3a:
    S_SHL_I             R21, R20, 2, CTRL_ALU(1)                ; k * 4
    S_SHL_I             R22, R20, 7, CTRL_ALU(6)                ; k * 128
    S_IADD3_R           R21, R17, R21, RZ, CTRL_ALU(1)          ; r*128 + k*4
    S_IADD3_R           R22, R22, R18, RZ, CTRL_ALU(6)          ; k*128 + c0*4
    S_LDS_64            R2, R21, 0x4800, CTRL_WR(0, 1)          ; A_bl[r, k], A_bl[r, k+1]
    S_LDS               R4, R22, 0x4000, CTRL_WR(1, 1)          ; T_tl[k, c0]
    S_LDS               R5, R22, 0x4020, CTRL_WR(1, 1)          ; T_tl[k, c1]
    S_LDS               R6, R22, 0x4080, CTRL_WR(2, 1)          ; T_tl[k+1, c0]
    S_LDS               R7, R22, 0x40a0, CTRL_WR(2, 4)          ; T_tl[k+1, c1]
    S_FFMA_R            R0, R2, R4, R0, CTRL_WAIT(3, 1)
    S_FFMA_R            R1, R2, R5, R1, CTRL_ALU(6)
    S_FFMA_R            R0, R3, R6, R0, CTRL_WAIT(4, 1)
    S_FFMA_R            R1, R3, R7, R1, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R20, 16, CTRL_YLD(13)
    S_BRA               .p4_l3a, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)                             ; all reads of A_bl done!
    S_STS               R19, 0x4800, R0, CTRL_RD(5, 1)          ; overwrite A_bl with X!
    S_STS               R19, 0x4820, R1, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Step 3b: T_bl[r, c0..c1] = - sum_{k=0..15} T_br[r, k] * X[k, c0..c1]
    ; T_br at 0x4840 + r*128 + k*4; X at 0x4800 + k*128 + c0*4 (+32 for c1)
    S_MOV_I             R0, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R1, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(6)
.p4_l3b:
    S_SHL_I             R21, R20, 2, CTRL_ALU(1)
    S_SHL_I             R22, R20, 7, CTRL_ALU(6)
    S_IADD3_R           R21, R17, R21, RZ, CTRL_ALU(1)
    S_IADD3_R           R22, R22, R18, RZ, CTRL_ALU(6)
    S_LDS_64            R2, R21, 0x4840, CTRL_WR(0, 1)          ; T_br[r, k], T_br[r, k+1]
    S_LDS               R4, R22, 0x4800, CTRL_WR(1, 1)          ; X[k, c0]
    S_LDS               R5, R22, 0x4820, CTRL_WR(1, 1)          ; X[k, c1]
    S_LDS               R6, R22, 0x4880, CTRL_WR(2, 1)          ; X[k+1, c0]
    S_LDS               R7, R22, 0x48a0, CTRL_WR(2, 4)          ; X[k+1, c1]
    S_FFMA_R            R0, R2, R4, R0, CTRL_WAIT(3, 1)
    S_FFMA_R            R1, R2, R5, R1, CTRL_ALU(6)
    S_FFMA_R            R0, R3, R6, R0, CTRL_WAIT(4, 1)
    S_FFMA_R            R1, R3, R7, R1, CTRL_ALU(1)
    S_IADD3_I           R20, R20, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R20, 16, CTRL_YLD(13)
    S_BRA               .p4_l3b, PRED_P0, CTRL_ALU(5)

    S_FSUB_R            R0, RZ, R0, CTRL_ALU(1)
    S_FSUB_R            R1, RZ, R1, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                             ; all reads of X done!
    S_STS               R19, 0x4800, R0, CTRL_RD(5, 1)          ; overwrite X with final T_bl!
    S_STS               R19, 0x4820, R1, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Convert smem_T (0x4000, FP32) -> smem_T_f16 (0x4000, FP16, col_8b ^ (r&7)) IN-PLACE!
    ; 128 threads: r = tid >> 2 (0..31), c_blk = tid & 3 (0..3 -> 8 floats/thread)
    S_SHF_R_U32_I       R12, R80, 2, CTRL_ALU(1)                ; r (0..31)
    S_LOP3_I            R13, R80, 3, LOP3_AND, CTRL_ALU(6)      ; c_blk (0..3)
    S_SHL_I             R14, R12, 7, CTRL_ALU(6)                ; r * 128
    S_IMAD_I            R14, R13, 32, R14, CTRL_ALU(6)          ; r*128 + c_blk*32
    S_LDS_128           R0, R14, 0x4000, CTRL_WR(0, 1)
    S_LDS_128           R4, R14, 0x4010, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    Q20_WY_F32x8_TO_F16x8   0, 8                                    ; R8..R11 = f16x8

    S_LOP3_I            R15, R12, 7, LOP3_AND, CTRL_ALU(1)      ; r & 7
    S_SHL_I             R16, R13, 1, CTRL_ALU(6)                ; u0 = c_blk*2
    S_IADD3_I           R17, R16, 1, RZ, CTRL_ALU(6)            ; u1 = u0+1
    S_LOP3_R            R16, R16, R15, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R17, R17, R15, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R16, R16, 3, CTRL_ALU(1)
    S_SHL_I             R17, R17, 3, CTRL_ALU(1)
    S_SHL_I             R18, R12, 6, CTRL_ALU(6)                ; r * 64
    S_IADD3_R           R16, R18, R16, RZ, CTRL_ALU(1)
    S_IADD3_R           R17, R18, R17, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                             ; wait all FP32 LDS before overwrite!
    S_STS_64            R16, 0x4000, R8,  CTRL_RD(5, 1)
    S_STS_64            R17, 0x4000, R10, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 5: W[32, 128] = T[32, 32] @ K_bg[32, 128] (RR!) -> global W
    ; Precompute constant 8B RR offsets R32..R35 for panels 0..3 in smem_X (0x2000)!
    ; ========================================================================
    S_LOP3_I            R12, R102, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R102, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_OR, CTRL_ALU(6) ; mask(lane & 3)
    S_SHL_I             R14, R102, 8, CTRL_ALU(6)           ; (lane & 3) * 256
    S_IADD3_I           R14, R14, 0x2000, RZ, CTRL_ALU(6)   ; base = 0x2000 + (lane&3)*256

    %assign _p 0
    %rep 4
        S_IADD3_I       R15, R103, (_p*8), RZ, CTRL_ALU(6)
        S_LOP3_R        R15, R15, R12, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R15, R15, 3, CTRL_ALU(6)
        S_IADD3_R       (32+_p), R14, R15, RZ, CTRL_ALU(6)
        %assign _p _p+1
    %endrep

    Q20_WY_MATMUL_T_SMEMX_32x128

    ; Global W dest base R28:R29 = wy_va + WY_W_OFF + off8k + (w*8+row_c0)*256 + col_c0*2
    S_IMAD_I            R0, R84, 8, R88, CTRL_ALU(6)
    S_SHL_I             R0, R0, 8, CTRL_ALU(6)
    S_IMAD_I            R0, R89, 2, R0, CTRL_ALU(6)
    S_IADD3_R           R0, R0, R94, RZ, CTRL_ALU(6)
    S_IADD3_I           R1, R0, WY_W_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R1, 1, R92, CTRL_ALU(6)
    Q20_WY_STORE_4PANEL_F16

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 6: Load V[32, 128] * beta -> smem_X (0x2000, 8B RR swiz),
    ;         compute U[32, 128] = T @ V_b -> global U!
    ; ========================================================================
    S_SHF_R_U32_I       R24, R80, 4, CTRL_ALU(1)            ; t_row0 (0..7)
    S_LOP3_I            R25, R80, 15, LOP3_AND, CTRL_ALU(6) ; t_c16  (0..15)
    ; v_src_ptr (R26:R27) = qkv_ch_va + 4096 + vh*256 + t_row0*10240 + t_c16*16 (FP16!)
    S_SHL_I             R0, R81, 8, CTRL_ALU(6)             ; vh * 256
    S_IADD3_I           R0, R0, 4096, RZ, CTRL_ALU(6)
    S_IMAD_I            R0, R24, 10240, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R25, 16, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R0, 1, R90, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 1, CTRL_ALU(6)

.p6_v_lp:
    S_IADD3_R           R18, R24, R30, RZ, CTRL_ALU(6)      ; r (0..31)
    S_SHL_I             R19, R18, 2, CTRL_ALU(6)
    S_LDG_E_128         R8,  R26, 0,  CTRL_WR(0, 1)         ; FP16 V[0..7] in ONE 128b load!
    S_LDS               R16, R19, 0x5080, CTRL_WR(2, 2)     ; beta[r]

    Q20_GDN_UNPACK8_F16 R8, R0, 1                           ; wait bar 0, unpack FP16 V -> FP32 R0..R7!
    S_FMUL_R            R0, R0, R16, CTRL_WAIT(4, 1)        ; wait beta bar 2
    S_FMUL_R            R1, R1, R16, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R16, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R16, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R16, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R16, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R16, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R16, CTRL_ALU(6)
    Q20_WY_F32x8_TO_F16x8   0, 8

    S_LOP3_I            R12, R18, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R18, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_SHL_I             R14, R25, 1, CTRL_ALU(6)
    S_IADD3_I           R15, R14, 1, RZ, CTRL_ALU(6)
    S_LOP3_R            R14, R14, R12, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R15, R15, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R14, R14, 3, CTRL_ALU(1)
    S_SHL_I             R15, R15, 3, CTRL_ALU(1)
    S_SHL_I             R13, R18, 8, CTRL_ALU(6)
    S_IADD3_R           R14, R13, R14, RZ, CTRL_ALU(1)
    S_IADD3_R           R15, R13, R15, RZ, CTRL_ALU(6)
    S_STS_64            R14, 0x2000, R8,  CTRL_RD(5, 1)
    S_STS_64            R15, 0x2000, R10, CTRL_RD(5, 2)

    S_IMAD_WIDE_U32_I   R26, R31, 81920,  R26, CTRL_WAIT(32, 1)
    S_IADD3_I           R30, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R30, 32, CTRL_YLD(13)
    S_BRA               .p6_v_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; R32..R35 still hold constant 8B RR offsets!
    Q20_WY_MATMUL_T_SMEMX_32x128

    ; Global U dest base R28:R29 = wy_va + WY_U_OFF + off8k + (w*8+row_c0)*256 + col_c0*2
    S_IMAD_I            R0, R84, 8, R88, CTRL_ALU(6)
    S_SHL_I             R0, R0, 8, CTRL_ALU(6)
    S_IMAD_I            R0, R89, 2, R0, CTRL_ALU(6)
    S_IADD3_R           R0, R0, R94, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R0, 1, R92, CTRL_ALU(6)
    Q20_WY_STORE_4PANEL_F16

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 7: Load Q[32, 128] -> smem_X (0x2000, 16B swiz) + global Q_g,
    ;         compute QK = Q @ K^T (RC!) -> causal M_qk -> global M_qk!
    ; ========================================================================
    ; q_src_ptr (R26:R27) = qkv_ch_va + kh*256 + t_row0*10240 + t_c16*16 (FP16!)
    S_SHL_I             R0, R85, 8, CTRL_ALU(6)
    S_IMAD_I            R0, R24, 10240, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R25, 16, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R0, 1, R90, CTRL_ALU(1)
    ; qg_dst_ptr (R28:R29) = wy_va + WY_QG_OFF + off8k + t_row0*256 + t_c16*16
    S_IADD3_I           R1, R94, WY_QG_OFF, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R24, 256, R1, CTRL_ALU(6)
    S_IMAD_I            R1, R25, 16,  R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R1, 1, R92, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 1, CTRL_ALU(6)

.p7_q_lp:
    S_IADD3_R           R18, R24, R30, RZ, CTRL_ALU(6)
    S_SHL_I             R19, R18, 2, CTRL_ALU(6)
    S_LDG_E_128         R8,  R26, 0,  CTRL_WR(0, 1)         ; FP16 Q[0..7] in ONE 128b load!
    S_LDS               R16, R19, 0x5200, CTRL_WR(2, 2)     ; q_g_scale[r]

    ; Raw FP16 Q -> smem_X DIRECTLY (0x2000, col_16b ^ (r&15), 0 F2F!)
    S_LOP3_I            R12, R18, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R12, R25, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(1)
    S_SHL_I             R13, R18, 8, CTRL_ALU(6)
    S_IADD3_R           R12, R13, R12, RZ, CTRL_ALU(6)
    S_STS_128           R12, 0x2000, R8, CTRL_RD_WAIT(5, 1, 2)

    ; Unpack FP16 Q -> FP32 & compute Q_g = Q * q_g_scale -> global Q_g!
    Q20_GDN_UNPACK8_F16 R8, R0, 0
    S_FMUL_R            R0, R0, R16, CTRL_WAIT(4, 1)
    S_FMUL_R            R1, R1, R16, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R16, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R16, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R16, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R16, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R16, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R16, CTRL_ALU(6)
    Q20_WY_F32x8_TO_F16x8   0, 0
    S_STG_E_128         R28, 0, R0, CTRL_RD(4, 2)

    S_IMAD_WIDE_U32_I   R26, R31, 81920,  R26, CTRL_WAIT(48, 1)
    S_IMAD_WIDE_U32_I   R28, R31, 2048,   R28, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R30, 32, CTRL_YLD(13)
    S_BRA               .p7_q_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; QK[32, 32] = smem_X (0x2000) @ smem_K (0x0000)^T (RC!)
    Q20_WY_MATMUL_RC_32x128 0x2000, 0x0000, R96, R97, R98, R99, q20p7_qk

    ; Apply causal mask (i >= j) * 2^(ell2[i] - ell2[j]) -> store M_qk FP16!
    S_IMAD_I            R20, R84, 8, R88, CTRL_ALU(6)       ; r0
    S_IADD3_I           R21, R20, 2, RZ, CTRL_ALU(1)        ; r2
    S_MOV_R             R22, R89, CTRL_ALU(1)               ; c0
    S_IADD3_I           R23, R89, 1, RZ, CTRL_ALU(1)        ; c1
    S_IADD3_I           R24, R89, 4, RZ, CTRL_ALU(1)        ; c4
    S_IADD3_I           R25, R89, 5, RZ, CTRL_ALU(6)        ; c5

    S_SHL_I             R0, R20, 2, CTRL_ALU(1)
    S_SHL_I             R1, R21, 2, CTRL_ALU(1)
    S_SHL_I             R2, R22, 2, CTRL_ALU(1)
    S_SHL_I             R3, R24, 2, CTRL_ALU(6)
    S_LDS               R26, R0, 0x5000, CTRL_WR(0, 1)      ; ell2[r0]
    S_LDS               R27, R1, 0x5000, CTRL_WR(0, 1)      ; ell2[r2]
    S_LDS_64            R30, R2, 0x5000, CTRL_WR(1, 1)      ; ell2[c0, c1]
    S_LDS_64            R32, R3, 0x5000, CTRL_WR(1, 2)      ; ell2[c4, c5]
    S_MOV_I             R34, WY_F32_NEG_150, CTRL_WAIT(3, 6)

    %macro Q20_WY_APPLY_CAUSAL_ROW 6
        S_FSUB_R        R4, %2, R30, CTRL_ALU(1)
        S_FSUB_R        R5, %2, R31, CTRL_ALU(1)
        S_FSUB_R        R6, %2, R32, CTRL_ALU(1)
        S_FSUB_R        R7, %2, R33, CTRL_ALU(6)
        S_FMAX_R        R4, R4, R34, CTRL_ALU(1)
        S_FMAX_R        R5, R5, R34, CTRL_ALU(1)
        S_FMAX_R        R6, R6, R34, CTRL_ALU(1)
        S_FMAX_R        R7, R7, R34, CTRL_ALU(6)
        S_FMIN_R        R4, R4, RZ,  CTRL_ALU(1)
        S_FMIN_R        R5, R5, RZ,  CTRL_ALU(1)
        S_FMIN_R        R6, R6, RZ,  CTRL_ALU(1)
        S_FMIN_R        R7, R7, RZ,  CTRL_ALU(6)
        S_MUFU          MUFU_EX2, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_EX2, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_EX2, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_EX2, R7, R7, CTRL_WR(3, 4)
        S_ISETP_U32_R   CMP_GE, P0, %1, R22, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GE, P1, %1, R23, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GE, P2, %1, R24, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GE, P3, %1, R25, CTRL_YLD(13)
        S_FMUL_R        %3, %3, R4, CTRL_WAIT(1, 1)
        S_FMUL_R        %4, %4, R5, CTRL_WAIT(2, 1)
        S_FMUL_R        %5, %5, R6, CTRL_WAIT(4, 1)
        S_FMUL_R        %6, %6, R7, CTRL_WAIT(8, 6)
        S_FSEL_R        %3, %3, RZ, P0, CTRL_ALU(1)
        S_FSEL_R        %4, %4, RZ, P1, CTRL_ALU(1)
        S_FSEL_R        %5, %5, RZ, P2, CTRL_ALU(1)
        S_FSEL_R        %6, %6, RZ, P3, CTRL_ALU(6)
    %endmacro

    Q20_WY_APPLY_CAUSAL_ROW R20, R26, R40, R41, R44, R45
    Q20_WY_APPLY_CAUSAL_ROW R21, R27, R42, R43, R46, R47

    ; Pack & store M_qk FP16 to wy_va + WY_MQK_OFF + off2k + r0*64 + c0*2
    S_SHL_I             R0, R20, 6, CTRL_ALU(6)
    S_IMAD_I            R0, R22, 2, R0, CTRL_ALU(6)
    S_IADD3_R           R0, R0, R95, RZ, CTRL_ALU(6)
    S_IADD3_I           R0, R0, WY_MQK_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R0, 1, R92, CTRL_ALU(6)

    S_F2F_F16_F32       R0, R40, CTRL_WR(0, 4)
    S_F2F_F16_F32       R1, R41, CTRL_WR(1, 4)
    S_F2F_F16_F32       R2, R44, CTRL_WR(2, 4)
    S_F2F_F16_F32       R3, R45, CTRL_WR(3, 4)
    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R4, R42, CTRL_WR(0, 4)
    S_F2F_F16_F32       R5, R43, CTRL_WR(1, 4)
    S_F2F_F16_F32       R6, R46, CTRL_WR(2, 4)
    S_F2F_F16_F32       R7, R47, CTRL_WR(3, 4)
    S_STG_E             R28, 0,   R0, CTRL_RD(4, 1)
    S_STG_E             R28, 8,   R2, CTRL_RD(4, 1)
    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STG_E             R28, 128, R4, CTRL_RD(4, 1)
    S_STG_E             R28, 136, R6, CTRL_RD(4, 2)

    S_EXIT              PRED_PT, CTRL_WAIT(16, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3. k_gdn_wy_recur_32_v2_f16_sm70
;    48-CTA 8-warp HMMA.884.F32.COL.ROW WY recurrence (S in regs, 34 KiB SMEM) -> FP16 buf_y!
;    grid = (24, 2, 1), block = 256, regs = 128 (MaxR=R123), smem = 0x8800
;    cbuf0 ABI (100% identical to k_gdn_wy_recur_32_v2_sm70):
;      c0[0x160] u64 wy_va         (ACT_BUFA_OFF scratch, FP16 U/W/Qg/Kd/Mqk)
;      c0[0x168] u64 ssm_state_va  ([24, 128, 128] f32)
;      c0[0x170] u64 y_out_va      ([B, 3072] f16 = buf_y!)
;      c0[0x178] u64 state_va      ([+16] = B)
; ============================================================================


align 256
k_gdn_wy_recur_32_v2_f16_sm70:
    S_S2R               R110, SR_TID_X,   CTRL_WR(0, 1)     ; tid (0..255)
    S_S2R               R0,   SR_CTAID_X, CTRL_WR(1, 1)     ; vh  (0..23)
    S_S2R               R1,   SR_CTAID_Y, CTRL_WR(2, 1)     ; vt  (0..1)
    S_S2R               R111, SR_LANEID,  CTRL_WR(3, 1)     ; lane (0..31)

    S_MOV_C0            R2, 0x178, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R3, 0x17c, CTRL_ALU(6)
    S_LDG_E             R4, R2, 16, CTRL_WR(4, 4)           ; B (bar 4)

    S_SHF_R_U32_I       R108, R4, 5, CTRL_WAIT(16, 6)       ; n_chunks = B >> 5
    S_ISETP_U32_I       CMP_EQ, P0, R108, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Wait SR bars 0..3 (mask 15); compute persistent warp (4x2) & lane bitfields
    S_SHF_R_U32_I       R2,  R110, 5, CTRL_WAIT(15, 1)      ; warp_id (0..7)
    S_LOP3_I            R5,  R111, 3, LOP3_AND, CTRL_ALU(1) ; l01 = lane & 3
    S_SHF_R_U32_I       R6,  R111, 4, CTRL_ALU(1)           ; bit4 (0..1)
    S_LOP3_I            R7,  R111, 12, LOP3_AND, CTRL_ALU(1); qp * 4
    S_LOP3_I            R8,  R111, 1, LOP3_AND, CTRL_ALU(1) ; lane & 1
    S_LOP3_I            R9,  R111, 2, LOP3_AND, CTRL_ALU(6) ; lane & 2

    S_SHF_R_U32_I       R3,  R2,  1, CTRL_ALU(1)            ; wm = warp_id >> 1 (0..3)
    S_LOP3_I            R4,  R2,  1, LOP3_AND, CTRL_ALU(1)  ; wn = warp_id & 1  (0..1)
    S_SHF_R_U32_I       R10, R7,  2, CTRL_ALU(1)            ; qp (0..3)
    S_IMAD_I            R114, R6, 4, R5, CTRL_ALU(1)        ; row_A = bit4*4 + l01 (0..7)
    S_IMAD_I            R11,  R6, 4, R8, CTRL_ALU(1)        ; row_c0 (0,1,4,5)
    S_IMAD_I            R12,  R7, 2, R9, CTRL_ALU(6)        ; col_c0 (0,2,8,10,16,18,24,26)
    S_IMAD_I            R13,  R7, 2, R114, CTRL_ALU(6)      ; row_B = qp*8 + row_A (0..31)

    ; SMEM bases for RC matmuls (W@S^T & Q_g@S^T):
    ;   R118 = (wm*8 + row_A)*256, R120 = (wm*8 + row_A) & 15
    ;   R119 = 0x2000 + wn*0x2000 + row_B*256, R121 = row_B & 15
    S_IMAD_I            R14, R3,  8, R114, CTRL_ALU(6)      ; wm*8 + row_A
    S_SHL_I             R118, R14, 8, CTRL_ALU(1)           ; sA_base
    S_LOP3_I            R120, R14, 15, LOP3_AND, CTRL_ALU(1); sA_mod16
    S_SHL_I             R119, R13, 8, CTRL_ALU(1)           ; row_B * 256
    S_LOP3_I            R121, R13, 7, LOP3_AND, CTRL_ALU(1) ; row_B & 7
    S_SHF_R_U32_I       R15,  R13, 1, CTRL_ALU(6)           ; row_B >> 1
    S_LOP3_I            R15,  R15, 4, LOP3_AND, CTRL_ALU(6) ; (row_B & 8) >> 1
    S_LOP3_R            R121, R121, R15, LOP3_XOR, CTRL_ALU(1); 0-way smem_S swiz(row_B)
    S_SHL_I             R115, R14, 6, CTRL_ALU(6)           ; (wm*8 + row_A)*64
    S_IMAD_I            R119, R4, 0x2000, R119, CTRL_ALU(1) ; + wn*0x2000
    S_IADD3_I           R115, R115, 0x8000, RZ, CTRL_ALU(6) ; s_M_base = 0x8000 + (wm*8+row_A)*64
    S_IADD3_I           R119, R119, 0x2000, RZ, CTRL_ALU(1) ; sB_base = 0x2000 + wn*0x2000 + row_B*256

    ; Precompute constant SMEM store offsets for W_c/Q_g_c (R117), K_d_c (R122), M_qk_c (R123)
    S_SHF_R_U32_I       R15, R110, 4, CTRL_ALU(1)           ; t_row0 = tid >> 4 (0..15)
    S_LOP3_I            R16, R110, 15, LOP3_AND, CTRL_ALU(1); t_c16  = tid & 15 (0..15)
    S_SHF_R_U32_I       R17, R110, 3, CTRL_ALU(1)           ; m_r    = tid >> 3 (0..31)
    S_LOP3_I            R18, R110, 7,  LOP3_AND, CTRL_ALU(6); m_c8   = tid & 7  (0..7)

    S_LOP3_R            R19, R16, R15, LOP3_XOR, CTRL_ALU(1); t_c16 ^ t_row0
    S_LOP3_I            R20, R15, 1, LOP3_AND, CTRL_ALU(1)  ; t_row0 & 1
    S_LOP3_I            R22, R15, 2, LOP3_AND, CTRL_ALU(1)  ; t_row0 & 2
    S_LOP3_I            R21, R17, 7, LOP3_AND, CTRL_ALU(6)  ; m_r & 7
    S_SHL_I             R19, R19, 4, CTRL_ALU(1)
    S_SHL_I             R22, R22, 2, CTRL_ALU(1)            ; (t_row0 & 2) << 2
    S_SHL_I             R23, R16, 1, CTRL_ALU(1)            ; u8_lo = t_c16 * 2
    S_LOP3_R            R21, R18, R21, LOP3_XOR, CTRL_ALU(6); m_c8 ^ (m_r & 7)
    S_IMAD_I            R117, R15, 256, R19, CTRL_ALU(1)    ; sA_st0 = t_row0*256 + (t_c16^t_row0)*16
    S_LOP3_R            R20, R20, R22, LOP3_OR, CTRL_ALU(6) ; rr_mask(t_row0 & 3)
    S_LOP3_R            R20, R23, R20, LOP3_XOR, CTRL_ALU(1); u8_lo ^ rr_mask(t_row0 & 3)
    S_SHL_I             R21, R21, 3, CTRL_ALU(6)
    S_SHL_I             R20, R20, 3, CTRL_ALU(6)            ; * 8
    S_IMAD_I            R123, R17, 64, R21, CTRL_ALU(1)     ; mqk_st = m_r*64 + (m_c8^(m_r&7))*8
    S_IMAD_I            R122, R15, 256, R20, CTRL_ALU(1)    ; kd_st0 = t_row0*256 + (u8_lo^rr_mask(t_row0&3))*8 (0-way!)

    ; Precompute constant 8B RR mask(l01) = (l01 & 1) | ((l01 & 2) << 2) -> R22
    S_SHL_I             R22, R9,  2, CTRL_ALU(6)            ; (l01 & 2) << 2
    S_LOP3_R            R22, R8,  R22, LOP3_OR, CTRL_ALU(6) ; rr_mask(l01) in {0,1,8,9}

    ; R106 = u_b_off = l01*128 + ((wn*8 + qp*2 + bit4) ^ rr_mask(l01))*8  (Step B M_qk @ U_eff)
    ; R107 = u_acol_off = l01*128 + ((warp_id*2 + bit4) ^ rr_mask(l01))*8 (Step C U_eff^T @ K_d A.COL!)
    S_SHL_I             R23, R4,  3, CTRL_ALU(1)            ; wn * 8
    S_IMAD_I            R24, R10, 2, R6, CTRL_ALU(1)        ; qp*2 + bit4
    S_IMAD_I            R25, R2,  2, R6, CTRL_ALU(6)        ; warp_id*2 + bit4
    S_IADD3_R           R23, R23, R24, RZ, CTRL_ALU(6)      ; wn*8 + qp*2 + bit4
    S_LOP3_R            R23, R23, R22, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R25, R25, R22, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(6)
    S_IMAD_I            R106, R5, 128, R23, CTRL_ALU(1)     ; u_b_off
    S_IMAD_I            R107, R5, 128, R25, CTRL_ALU(1)     ; u_acol_off

    ; R112 = u_c_rd_off = (wm*8 + row_c0)*128 + (wn*32 + col_c0)*2
    ; R113 = u_eff_st0  = (wm*8 + row_c0)*128 + ((wn*8 + qp*2) ^ rr_mask(row_c0))*8 + (lane&2)*2
    ;   Note: row_c0 = bit4*4 + (lane&1), so row_c0 & 3 == lane & 1 -> rr_mask(row_c0) == lane & 1 (R8)!
    S_IMAD_I            R26, R3,  8, R11, CTRL_ALU(1)       ; r0 = wm*8 + row_c0
    S_IMAD_I            R27, R4,  32, R12, CTRL_ALU(1)      ; c0 = wn*32 + col_c0
    S_IMAD_I            R28, R4,  8, RZ, CTRL_ALU(6)        ; wn * 8
    S_IMAD_I            R28, R10, 2, R28, CTRL_ALU(6)       ; u8_0 = wn*8 + qp*2
    S_LOP3_R            R28, R28, R8, LOP3_XOR, CTRL_ALU(6) ; u8_0 ^ rr_mask(r0) (since r0&3 == lane&1!)
    S_SHL_I             R28, R28, 3, CTRL_ALU(1)            ; * 8
    S_SHL_I             R29, R9,  1, CTRL_ALU(1)            ; (lane & 2) * 2
    S_SHL_I             R27, R27, 1, CTRL_ALU(6)            ; c0 * 2
    S_IMAD_I            R112, R26, 128, R27, CTRL_ALU(1)    ; u_c_rd_off
    S_IADD3_R           R28, R28, R29, RZ, CTRL_ALU(6)
    S_IMAD_I            R113, R26, 128, R28, CTRL_ALU(1)    ; u_eff_st0

    ; R116 = kd_off0 = l01*256 + ((qp*2 + bit4) ^ rr_mask(l01))*8 (0-way LDS.64! panels 1..3 still ^64,^128,^192!)
    S_LOP3_R            R116, R24, R22, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R116, R116, 3, CTRL_ALU(6)
    S_IMAD_I            R116, R5,  256, R116, CTRL_ALU(1)

    ; Load cbuf0 base pointers
    S_MOV_C0            R96,  0x160, CTRL_ALU(1)            ; wy_va
    S_MOV_C0            R97,  0x164, CTRL_ALU(1)
    S_MOV_C0            R104, 0x168, CTRL_ALU(1)            ; ssm_state_va
    S_MOV_C0            R105, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R102, 0x170, CTRL_ALU(1)            ; y_out_va
    S_MOV_C0            R103, 0x174, CTRL_ALU(1)
    S_MOV_I             R63,  1,     CTRL_ALU(6)            ; const 1

    ; mqk_ptr (R98:R99) = wy_va + WY_MQK_OFF + (vh << 15) + tid * 8
    S_SHL_I             R30, R0, 15, CTRL_ALU(1)            ; vh << 15
    S_SHL_I             R31, R110, 3, CTRL_ALU(6)           ; tid * 8
    S_IADD3_R           R30, R30, R31, RZ, CTRL_ALU(6)
    S_IADD3_I           R30, R30, WY_MQK_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R30, 1, R96, CTRL_ALU(1)

    ; gend_ptr (R100:R101) = wy_va + WY_GEND_OFF + (vh << 6)
    S_SHL_I             R32, R0, 6, CTRL_ALU(6)
    S_IADD3_I           R32, R32, WY_GEND_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R100, R32, 1, R96, CTRL_ALU(1)

    ; wy_vh_t16_va (R96:R97) = wy_va + (vh << 17) + tid * 16
    S_SHL_I             R33, R0, 17, CTRL_ALU(1)
    S_SHL_I             R34, R110, 4, CTRL_ALU(6)
    S_IADD3_R           R33, R33, R34, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R33, 1, R96, CTRL_ALU(1)

    ; y_ptr (R102:R103) = y_out_va + ((wm*8 + row_c0)*3072 + vh*128 + vt*64 + wn*32 + col_c0)*4
    S_IMAD_I            R35, R0,  128, R12, CTRL_ALU(6)     ; vh*128 + col_c0
    S_IMAD_I            R35, R1,  64,  R35, CTRL_ALU(6)     ; + vt*64
    S_IMAD_I            R35, R4,  32,  R35, CTRL_ALU(6)     ; + wn*32
    S_IMAD_I            R35, R26, 3072, R35, CTRL_ALU(6)    ; + r0*3072
    S_IMAD_WIDE_U32_I   R102, R35, 2, R102, CTRL_ALU(1)     ; FP16 buf_y (*2B!)

    ; ssm_ptr (R104:R105) = ssm_state_va + ((vh*128 + vt*64 + warp_id*8 + row_c0)*128 + col_c0)*4
    S_IMAD_I            R36, R2,  8, R11, CTRL_ALU(6)       ; warp_id*8 + row_c0
    S_IMAD_I            R37, R0,  128, R36, CTRL_ALU(6)     ; vh*128 + warp_id*8 + row_c0
    S_IMAD_I            R37, R1,  64,  R37, CTRL_ALU(6)     ; + vt*64
    S_IMAD_I            R37, R37, 128, R12, CTRL_ALU(6)     ; *128 + col_c0
    S_IMAD_WIDE_U32_I   R104, R37, 4, R104, CTRL_ALU(6)

    ; Pack vt (R1) into bit 8 of R110: R110 = tid | (vt << 8)
    S_SHL_I             R38, R1, 8, CTRL_ALU(6)
    S_LOP3_R            R110, R110, R38, LOP3_OR, CTRL_ALU(1)

    ; Load initial S_tile[64, 128] FP32 from ssm_state into R64..R95 (4 panels x 4 LDG.E.64!)
    %assign _p 0
    %rep 4
        %assign _sb (64 + _p*8)
        S_LDG_E_64      (_sb+0), R104, (_p*128 + 0),    CTRL_WR(0, 1)
        S_LDG_E_64      (_sb+4), R104, (_p*128 + 16),   CTRL_WR(0, 1)
        S_LDG_E_64      (_sb+2), R104, (_p*128 + 1024), CTRL_WR(1, 1)
        S_LDG_E_64      (_sb+6), R104, (_p*128 + 1040), CTRL_WR(1, 2)
        %assign _p (_p + 1)
    %endrep
    S_MOV_I             R109, 0, CTRL_WAIT(3, 6)            ; ch = 0, wait S bars 0+1!

    ; ========================================================================
    ; Chunk Recurrence Loop: ch = 0 .. n_chunks - 1  (Body < 10 KB << 12 KB L0 I-cache!)
    ; ========================================================================
.rec2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R109, R108, CTRL_YLD(13)
    S_BRA               .rec2_done, PRED_P0, CTRL_ALU(5)

    ; --- 0+1. Issue W_c (2x LDG.128 -> R40..R47), U_c (1x LDG.128 -> R48..R51),
    ;          M_qk_c (1x LDG.64 -> R52..R53), g_end (1x LDG -> R62) on bar 4 BEFORE packing S! ---
    S_IMAD_WIDE_U32_I   R34, R63, WY_W_OFF, R96, CTRL_ALU(1)    ; w_src = wy_vh_t16 + WY_W_OFF
    ; u_delta = ((R110 & 0xf8) << 4) + ((R110 >> 8) << 7)
    S_LOP3_I            R36, R110, 0xf8, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R110, 8,    CTRL_ALU(6)
    S_SHL_I             R36, R36,  4,    CTRL_ALU(1)
    S_SHL_I             R37, R37,  7,    CTRL_ALU(6)
    S_IADD3_R           R36, R36,  R37,  RZ, CTRL_ALU(6)        ; u_delta
    S_IMAD_WIDE_U32_I   R36, R36,  1,    R96, CTRL_ALU(6)       ; u_src = wy_vh_t16 + u_delta

    S_LDG_E_128         R40, R34,  0,    CTRL_WR(4, 1)          ; W_c row0..15
    S_LDG_E_128         R44, R34,  4096, CTRL_WR(4, 1)          ; W_c row16..31
    S_LDG_E_128         R48, R36,  0,    CTRL_WR(4, 1)          ; U_c [32, 64]
    S_LDG_E_64          R52, R98,  0,    CTRL_WR(4, 1)          ; M_qk_c [32, 32]
    S_LDG_E             R62, R100, 0,    CTRL_WR(4, 1)          ; g_end

    ; Pack S_tile[64, 128] (R64..R95) -> smem_S (0x2000..0x5FFF, u16^(row&15)) while bar 4 loads!
    S_LOP3_I            R20, R110, 255, LOP3_AND, CTRL_ALU(1)   ; tid
    S_SHF_R_U32_I       R21, R111, 4,   CTRL_ALU(1)             ; bit4
    S_LOP3_I            R22, R111, 1,   LOP3_AND, CTRL_ALU(1)   ; lane & 1
    S_SHF_R_U32_I       R26, R111, 2,   CTRL_ALU(1)
    S_LOP3_I            R27, R111, 2,   LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R20,  5,   CTRL_ALU(1)             ; warp_id (0..7)
    S_IMAD_I            R21, R21,  4,   R22, CTRL_ALU(1)        ; row_c0
    S_LOP3_I            R26, R26,  3,   LOP3_AND, CTRL_ALU(1)   ; qp (0..3)
    S_SHL_I             R27, R27,  1,   CTRL_ALU(6)             ; (lane & 2)*2
    S_IMAD_I            R24, R20,  8,   R21, CTRL_ALU(6)        ; row0 = warp_id*8 + row_c0 (0..61)
    S_IADD3_I           R25, R24,  2,   RZ,  CTRL_ALU(6)        ; row2 = row0 + 2
    S_LOP3_I            R28, R24,  7,   LOP3_AND, CTRL_ALU(1)   ; row0 & 7
    S_LOP3_I            R29, R25,  7,   LOP3_AND, CTRL_ALU(1)   ; row2 & 7
    S_SHF_R_U32_I       R20, R24,  1,   CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R25,  1,   CTRL_ALU(6)
    S_LOP3_I            R20, R20,  4,   LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R21,  4,   LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R28, R28,  R20, LOP3_XOR, CTRL_ALU(1)   ; 0-way smem_S swiz(row0)
    S_LOP3_R            R29, R29,  R21, LOP3_XOR, CTRL_ALU(1)   ; 0-way smem_S swiz(row2)
    S_SHL_I             R30, R24,  8,   CTRL_ALU(1)             ; row0 * 256
    S_SHL_I             R31, R25,  8,   CTRL_ALU(6)             ; row2 * 256
    S_IADD3_R           R30, R30,  R27, RZ, CTRL_ALU(1)
    S_IADD3_R           R31, R31,  R27, RZ, CTRL_ALU(6)

    %assign _p 0
    %rep 4
        %assign _sb (64 + _p*8)
        S_F2F_F16_F32   R0, (_sb+0), CTRL_WR(0, 4)
        S_F2F_F16_F32   R1, (_sb+1), CTRL_WR(1, 4)
        S_F2F_F16_F32   R2, (_sb+4), CTRL_WR(2, 4)
        S_F2F_F16_F32   R3, (_sb+5), CTRL_WR(3, 4)
        S_IADD3_I       R12, R26, (_p*4), RZ, CTRL_ALU(6)
        S_LOP3_R        R13, R12, R28, LOP3_XOR, CTRL_ALU(1)
        S_LOP3_R        R14, R12, R29, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R13, R13, 4, CTRL_ALU(1)
        S_SHL_I         R14, R14, 4, CTRL_ALU(6)
        S_IADD3_R       R13, R30, R13, RZ, CTRL_ALU(1)
        S_IADD3_R       R14, R31, R14, RZ, CTRL_ALU(6)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
        S_F2F_F16_F32   R4, (_sb+2), CTRL_WR(0, 4)
        S_F2F_F16_F32   R5, (_sb+3), CTRL_WR(1, 4)
        S_F2F_F16_F32   R6, (_sb+6), CTRL_WR(2, 4)
        S_F2F_F16_F32   R7, (_sb+7), CTRL_WR(3, 4)
        S_STS           R13, 0x2000, R0, CTRL_RD(5, 1)
        S_STS           R13, 0x2008, R2, CTRL_RD(5, 1)
        S_PRMT_I        R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
        S_PRMT_I        R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
        S_STS           R14, 0x2000, R4, CTRL_RD(5, 1)
        S_STS           R14, 0x2008, R6, CTRL_RD(5, 2)
        S_NOP           CTRL_WAIT(32, 1)
        %assign _p (_p + 1)
    %endrep

    ; Store pre-loaded W_c -> 0x0000, U_c -> 0x6000 (tid*16), M_qk_c -> 0x8000 (wait bar 4 = mask 16!)
    S_LOP3_I            R12, R110, 255, LOP3_AND, CTRL_ALU(6)   ; tid
    S_SHL_I             R12, R12,  4, CTRL_ALU(6)               ; tid * 16 (smem_Uc offset)
    S_STS_128           R117, 0x0000, R40, CTRL_RD_WAIT(5, 16, 1)
    S_STS_128           R117, 0x1000, R44, CTRL_RD(5, 1)
    S_STS_128           R12,  0x6000, R48, CTRL_RD(5, 1)
    S_STS_64            R123, 0x8000, R52, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)                             ; smem_S, smem_A(W_c), smem_Uc, smem_M ready!

    ; --- 2. Prefetch Q_g_c (2x LDG.128 -> R48..R55, bar 4) overlapped with ENTIRE W_c @ S^T + U_eff! ---
    S_IMAD_WIDE_U32_I   R56, R63, WY_QG_OFF, R96, CTRL_ALU(6)
    S_LDG_E_128         R48, R56, 0,    CTRL_WR(4, 1)
    S_LDG_E_128         R52, R56, 4096, CTRL_WR(4, 1)

    ; --- 3. Step A: W_c @ S_f16^T (interleaved RC, 4x2 warp tiling) -> R40..R47 ---
    Q20_WY_MATMUL_RC_32x128_V2 0x0000, 0x0000, R118, R119, R120, R121, q20rec2_ws

    ; Read U_c[32, 64] from smem_Uc (0x6000 + R112), compute U_eff = U_c - W@S^T,
    ; store U_eff DIRECTLY into smem_Ueff (0x7000, 8B RR swizzled) -> 0 bank conflicts, NO smem_UT!
    S_LDS               R0, R112, 0x6000, CTRL_WR(0, 1)
    S_LDS               R1, R112, 0x6008, CTRL_WR(0, 1)
    S_LDS               R2, R112, 0x6100, CTRL_WR(1, 1)
    S_LDS               R3, R112, 0x6108, CTRL_WR(1, 2)

    S_F16_TO_F32_H0     R4,  R0, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R5,  R0, CTRL_ALU(1)
    S_F16_TO_F32_H0     R8,  R1, CTRL_ALU(1)
    S_F16_TO_F32_H1     R9,  R1, CTRL_ALU(1)
    S_F16_TO_F32_H0     R6,  R2, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R7,  R2, CTRL_ALU(1)
    S_F16_TO_F32_H0     R10, R3, CTRL_ALU(1)
    S_F16_TO_F32_H1     R11, R3, CTRL_ALU(10)

    S_FSUB_R            R40, R4,  R40, CTRL_ALU(1)
    S_FSUB_R            R41, R5,  R41, CTRL_ALU(1)
    S_FSUB_R            R42, R6,  R42, CTRL_ALU(1)
    S_FSUB_R            R43, R7,  R43, CTRL_ALU(1)
    S_FSUB_R            R44, R8,  R44, CTRL_ALU(1)
    S_FSUB_R            R45, R9,  R45, CTRL_ALU(1)
    S_FSUB_R            R46, R10, R46, CTRL_ALU(1)
    S_FSUB_R            R47, R11, R47, CTRL_ALU(6)

    S_F2F_F16_F32       R0, R40, CTRL_WR(0, 4)
    S_F2F_F16_F32       R1, R41, CTRL_WR(1, 4)
    S_F2F_F16_F32       R2, R44, CTRL_WR(2, 4)
    S_F2F_F16_F32       R3, R45, CTRL_WR(3, 4)

    ; Compute 4 swizzled store offsets in smem_Ueff (0x7000):
    ;   addr0 = R113, addr1 = R113^8, addr2 = (R113^64)+256, addr3 = (addr1^64)+256
    S_LOP3_I            R12, R113, 8,  LOP3_XOR, CTRL_ALU(1)    ; addr1
    S_LOP3_I            R13, R113, 64, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R14, R12,  64, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R13, R13,  256, RZ, CTRL_ALU(1)         ; addr2
    S_PRMT_I            R8,  R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R9,  R2, 0x5410, R3, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R4, R42, CTRL_WR(0, 4)
    S_F2F_F16_F32       R5, R43, CTRL_WR(1, 4)
    S_F2F_F16_F32       R6, R46, CTRL_WR(2, 4)
    S_F2F_F16_F32       R7, R47, CTRL_WR(3, 4)
    S_IADD3_I           R14, R14,  256, RZ, CTRL_ALU(1)         ; addr3
    S_STS               R113, 0x7000, R8, CTRL_RD(5, 1)
    S_STS               R12,  0x7000, R9, CTRL_RD(5, 1)
    S_PRMT_I            R10, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R11, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STS               R13,  0x7000, R10, CTRL_RD(5, 1)
    S_STS               R14,  0x7000, R11, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)                             ; smem_Ueff ready & smem_A(W_c) dead!

    ; --- 4. Store pre-loaded Q_g_c (R48..R55, wait bar 4 = mask 16) -> smem_A (0x0000) ---
    S_STS_128           R117, 0x0000, R48, CTRL_RD_WAIT(5, 16, 1)
    S_STS_128           R117, 0x1000, R52, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)                             ; smem_A(Q_g_c) ready!

    ; --- 5a. Prefetch K_d_c (2x LDG.128 -> R48..R55, bar 4) overlapped with Q_g_c @ S^T! ---
    S_IMAD_WIDE_U32_I   R56, R63, WY_KD_OFF, R96, CTRL_ALU(6)
    S_LDG_E_128         R48, R56, 0,    CTRL_WR(4, 1)
    S_LDG_E_128         R52, R56, 4096, CTRL_WR(4, 1)

    ; Step B part 1: Q_g_c @ S_f16^T (interleaved RC) -> R40..R47
    Q20_WY_MATMUL_RC_32x128_V2 0x0000, 0x0000, R118, R119, R120, R121, q20rec2_qs
    S_BAR_SYNC          CTRL_ALU(6)                             ; smem_A(Q_g_c) dead!

    ; Stage K_d_c (R48..R55, wait bar 4 = mask 16) -> dead smem_A (0x0000, 16B swiz R122)
    ; Overlaps with Step B part 2 (M_qk_c @ U_eff)!
    S_LOP3_I            R58,  R122, 8, LOP3_XOR, CTRL_ALU(6)    ; kd_st1 (R58 dead until bar 5 wait!)
    S_STS_64            R122, 0x0000, R48, CTRL_RD_WAIT(5, 16, 1)
    S_STS_64            R58,  0x0000, R50, CTRL_RD(5, 1)
    S_STS_64            R122, 0x1000, R52, CTRL_RD(5, 1)
    S_STS_64            R58,  0x1000, R54, CTRL_RD(5, 2)

    ; --- 5b. Step B part 2: Y_c (R40..R47) += M_qk_c (0x8000) @ U_eff (0x7000) (Compact 2-step RR loop!) ---
    ; Prologue: k4=0 -> R0..R3 (bar 0, addrs R16, R18), k4=1 -> R4..R7 (bar 1, addrs R17, R19)
    S_SHL_I             R16, R114, 3, CTRL_ALU(1)
    S_LOP3_I            R17, R114, 1, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R18, R106, 0x7000, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R106, 0x7200, RZ, CTRL_ALU(6)      ; + 512
    S_IADD3_R           R16, R115, R16, RZ, CTRL_ALU(1)
    S_SHL_I             R17, R17,  3, CTRL_ALU(6)
    S_LDS_64            R0,  R16, 0, CTRL_WR(0, 1)
    S_LDS_64            R2,  R18, 0, CTRL_WR(0, 1)
    S_IADD3_R           R17, R115, R17, RZ, CTRL_ALU(6)
    S_LDS_64            R4,  R17, 0, CTRL_WR(1, 1)
    S_LDS_64            R6,  R19, 0, CTRL_WR(1, 2)
    S_MOV_I             R20, 2, CTRL_ALU(6)

.rec2_mqk_lp:
    ; Even k4 (R0..R3, wait bar 0 -> frees R16, R18), >=6c RAW-safe, hides R21=R20+1 & R20+=2!
    S_HMMA_884_F32_RR   0, 40, 0, 2, 40, (CTRL_WAIT(1, 1) | CTRL_REUSE_AB)
    S_LOP3_R            R16, R114, R20, LOP3_XOR, CTRL_ALU(1)
    S_HMMA_884_F32_RR   1, 42, 0, 2, 42, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R18, R18, 1024, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_RR   2, 44, 0, 2, 44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R21, R20, 1, RZ, CTRL_ALU(2)
    S_SHL_I             R16, R16, 3, CTRL_ALU(1)
    S_HMMA_884_F32_RR   3, 46, 0, 2, 46, CTRL_RD(2, 1)
    S_IADD3_I           R20, R20, 2, RZ, CTRL_ALU(4)
    S_IADD3_R           R16, R115, R16, RZ, CTRL_ALU(6)
    S_LDS_64            R0,  R16, 0, CTRL_WR_WAIT(0, 4, 1)
    S_LDS_64            R2,  R18, 0, CTRL_WR(0, 1)

    ; Odd k4+1 (R4..R7, wait bar 1 -> frees R17, R19), >=6c RAW-safe & hides 13c ISETP inside HMMAs+LDS!
    S_HMMA_884_F32_RR   0, 40, 4, 6, 40, (CTRL_WAIT(2, 1) | CTRL_REUSE_AB)
    S_LOP3_R            R17, R114, R21, LOP3_XOR, CTRL_ALU(1)
    S_HMMA_884_F32_RR   1, 42, 4, 6, 42, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_RR   2, 44, 4, 6, 44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_LT, P0, R20, 8, CTRL_ALU(2)
    S_SHL_I             R17, R17, 3, CTRL_ALU(1)
    S_HMMA_884_F32_RR   3, 46, 4, 6, 46, CTRL_RD(3, 5)
    S_IADD3_R           R17, R115, R17, RZ, CTRL_ALU(6)
    S_LDS_64            R4,  R17, 0, CTRL_WR_WAIT(1, 8, 1)
    S_LDS_64            R6,  R19, 0, CTRL_WR(1, 2)
    S_BRA               .rec2_mqk_lp, PRED_P0, CTRL_ALU(5)

    ; Epilogue: final k4=6 (bar 0) + k4=7 (bar 1) -> wr bar 4
    Q20_WY_HMMA_RR4         40, 0, 2, CTRL_WAIT(1, 2), CTRL_ALU(2)
    Q20_WY_HMMA_RR4         40, 4, 6, CTRL_WAIT(2, 2), CTRL_WR(4, 2)

    ; Wait HMMA wr bar 4 (mask 16) + K_d STS bar 5 (mask 32) -> mask 48 + >=24c tensor latency!
    S_NOP               CTRL_WAIT_YLD(48, 12)
    S_NOP               CTRL_YLD(12)
    ; Pack Y_c[32, 64] FP32 (R40..R47) -> 4 FP16x2 regs (R40..R43, untouched across Step C!)
    ; Row r0: (R40,R41)->R40 (+0B), (R44,R45)->R41 (+8B); Row r0+2: (R42,R43)->R42 (+12288B), (R46,R47)->R43 (+12296B)
    S_F2F_F16_F32       R4, R40, CTRL_WR(0, 4)
    S_F2F_F16_F32       R5, R41, CTRL_WR(1, 4)
    S_F2F_F16_F32       R6, R44, CTRL_WR(2, 4)
    S_F2F_F16_F32       R7, R45, CTRL_WR(3, 4)
    S_PRMT_I            R40, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R41, R6, 0x5410, R7, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R4, R42, CTRL_WR(0, 4)
    S_F2F_F16_F32       R5, R43, CTRL_WR(1, 4)
    S_F2F_F16_F32       R6, R46, CTRL_WR(2, 4)
    S_F2F_F16_F32       R7, R47, CTRL_WR(3, 4)
    S_STG_E             R102, 0,     R40, CTRL_RD(5, 1)
    S_STG_E             R102, 8,     R41, CTRL_RD(5, 1)
    S_PRMT_I            R42, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R43, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STG_E             R102, 12288, R42, CTRL_RD(5, 1)
    S_STG_E             R102, 12296, R43, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_ALU(6)                             ; smem_A(K_d_c) ready across all 8 warps!

    ; --- 6. Step C: S_tile = g_end * S_tile + U_eff^T (A.COL, 0x7000) @ K_d_c (B.ROW, 0x0000) ---
    ; Prologue: prefetch k4=0 (bar 0 -> R0..R9) & k4=1 (bar 1 -> R10..R19) BEFORE 32x FMUL!
    S_IADD3_I           R20, R107, 0x7000, RZ, CTRL_ALU(1)      ; even U_eff A.COL ptr (k4=0)
    S_IADD3_I           R21, R107, 0x7200, RZ, CTRL_ALU(1)      ; odd  U_eff A.COL ptr (k4=1)
    S_MOV_R             R24, R116, CTRL_ALU(1)                  ; even K_d panel 0 (k4=0)
    S_LOP3_I            R25, R116, 64,  LOP3_XOR, CTRL_ALU(1)   ; even K_d panel 1
    S_LOP3_I            R26, R116, 128, LOP3_XOR, CTRL_ALU(1)   ; even K_d panel 2
    S_LOP3_I            R27, R116, 192, LOP3_XOR, CTRL_ALU(6)   ; even K_d panel 3

    S_LDS_64            R0,  R20, 0, CTRL_WR(0, 1)              ; U_eff^T k4=0 (A.COL, 0 bank conf!)
    S_LDS_64            R2,  R24, 0, CTRL_WR(0, 1)              ; K_d p0 k4=0
    S_LDS_64            R4,  R25, 0, CTRL_WR(0, 1)              ; K_d p1 k4=0
    S_LDS_64            R6,  R26, 0, CTRL_WR(0, 1)              ; K_d p2 k4=0
    S_LDS_64            R8,  R27, 0, CTRL_WR(0, 1)              ; K_d p3 k4=0

    S_IADD3_I           R28, R24, 1024, RZ, CTRL_ALU(1)         ; odd K_d p0 (k4=1)
    S_IADD3_I           R29, R25, 1024, RZ, CTRL_ALU(1)         ; odd K_d p1
    S_IADD3_I           R30, R26, 1024, RZ, CTRL_ALU(1)         ; odd K_d p2
    S_IADD3_I           R31, R27, 1024, RZ, CTRL_ALU(6)         ; odd K_d p3

    S_LDS_64            R10, R21, 0, CTRL_WR(1, 1)              ; U_eff^T k4=1
    S_LDS_64            R12, R28, 0, CTRL_WR(1, 1)              ; K_d p0 k4=1
    S_LDS_64            R14, R29, 0, CTRL_WR(1, 1)              ; K_d p1 k4=1
    S_LDS_64            R16, R30, 0, CTRL_WR(1, 1)              ; K_d p2 k4=1
    S_LDS_64            R18, R31, 0, CTRL_WR(1, 2)              ; K_d p3 k4=1

    ; Scale S_tile (R64..R95) *= g_end (R62) while k4=0 & k4=1 LDS.64 complete!
    %assign _si 64
    %rep 32
        S_FMUL_R        _si, _si, R62, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep
    S_MOV_I             R22, 2, CTRL_ALU(6)

    ; Compact 2-step double-buffered HMMA.884.CR loop (R22 = 2, 4, 6 -> 3 iters + epilogue k4=6,7)
.rec2_utk_lp:
    ; Even compute k4 (R0..R9, wait bar 0 -> frees R20, R24..R27), hide 5 ptr += inside 16 HMMAs!
    S_HMMA_884_F32_CR   0, 64, 0, 2, 64, (CTRL_WAIT(1, 1) | CTRL_REUSE_AB)
    S_IADD3_I           R20, R20, 1024, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   1, 66, 0, 2, 66, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R24, R24, 2048, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   2, 68, 0, 2, 68, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R25, R25, 2048, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   3, 70, 0, 2, 70, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_IADD3_I           R26, R26, 2048, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   0, 72, 0, 4, 72, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R27, R27, 2048, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   1, 74, 0, 4, 74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR   2, 76, 0, 4, 76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR   3, 78, 0, 4, 78, (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         80, 0, 6, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         88, 0, 8, CTRL_ALU(2), CTRL_RD(2, 2)

    ; Prefetch even k4+2 -> R0..R9 (wait HMMA rd bar 2 = mask 4 -> wr bar 0)
    S_LDS_64            R0, R20, 0, CTRL_WR_WAIT(0, 4, 1)
    S_LDS_64            R2, R24, 0, CTRL_WR(0, 1)
    S_LDS_64            R4, R25, 0, CTRL_WR(0, 1)
    S_LDS_64            R6, R26, 0, CTRL_WR(0, 1)
    S_LDS_64            R8, R27, 0, CTRL_WR(0, 2)

    ; Odd compute k4+1 (R10..R19, wait bar 1 -> frees R21, R28..R31), hide 6 ptr/ctr += inside 16 HMMAs!
    S_HMMA_884_F32_CR   0, 64, 10, 12, 64, (CTRL_WAIT(2, 1) | CTRL_REUSE_AB)
    S_IADD3_I           R21, R21, 1024, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   1, 66, 10, 12, 66, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R28, R28, 2048, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   2, 68, 10, 12, 68, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R29, R29, 2048, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   3, 70, 10, 12, 70, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_IADD3_I           R30, R30, 2048, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   0, 72, 10, 14, 72, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R31, R31, 2048, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   1, 74, 10, 14, 74, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R22, R22, 2, RZ, CTRL_ALU(1)
    S_HMMA_884_F32_CR   2, 76, 10, 14, 76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR   3, 78, 10, 14, 78, (CTRL_ALU(3) | CTRL_REUSE_A)
    S_ISETP_U32_I       CMP_LT, P0, R22, 8, CTRL_ALU(1)
    Q20_WY_HMMA_CR4         80, 10, 16, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         88, 10, 18, CTRL_ALU(2), CTRL_RD(3, 2)

    ; Prefetch odd k4+3 -> R10..R19 (wait HMMA rd bar 3 = mask 8 -> wr bar 1)
    S_LDS_64            R10, R21, 0, CTRL_WR_WAIT(1, 8, 1)
    S_LDS_64            R12, R28, 0, CTRL_WR(1, 1)
    S_LDS_64            R14, R29, 0, CTRL_WR(1, 1)
    S_LDS_64            R16, R30, 0, CTRL_WR(1, 1)
    S_LDS_64            R18, R31, 0, CTRL_WR(1, 2)
    S_BRA               .rec2_utk_lp, PRED_P0, CTRL_ALU(5)

    ; Epilogue: final k4=6 (bar 0) + k4=7 (bar 1) -> wr bar 4!
    Q20_WY_HMMA_CR4         64, 0,  2,  CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         72, 0,  4,  CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         80, 0,  6,  CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         88, 0,  8,  CTRL_ALU(2),     CTRL_ALU(2)
    Q20_WY_HMMA_CR4         64, 10, 12, CTRL_WAIT(2, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         72, 10, 14, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         80, 10, 16, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    Q20_WY_HMMA_CR4         88, 10, 18, CTRL_ALU(2),     CTRL_WR(4, 2)

    ; Advance pointers (wait HMMA wr bar 4 + Y_c STG bar 5 = mask 48 + >=24c tensor latency!)
    S_NOP               CTRL_WAIT_YLD(48, 12)
    S_IMAD_WIDE_U32_I   R96,  R63, 0x2000, R96,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R98,  R63, 0x800,  R98,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R63, 4,      R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R63, 196608, R102, CTRL_ALU(1)    ; 32 * 6144B (FP16!)
    S_IADD3_I           R109, R109, 1, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .rec2_lp, PRED_PT, CTRL_ALU(5)

.rec2_done:
    ; Store final updated S_tile[64, 128] (R64..R95) back to ssm_state_va!
    %assign _p 0
    %rep 4
        %assign _sb (64 + _p*8)
        S_STG_E_64      R104, (_p*128 + 0),    (_sb+0), CTRL_RD(5, 1)
        S_STG_E_64      R104, (_p*128 + 16),   (_sb+4), CTRL_RD(5, 1)
        S_STG_E_64      R104, (_p*128 + 1024), (_sb+2), CTRL_RD(5, 1)
        S_STG_E_64      R104, (_p*128 + 1040), (_sb+6), CTRL_RD(5, 2)
        %assign _p (_p + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 4. k_delta128_prefill_f16_sm70
;    Tail (B % 32 != 0) & Small-Batch (B < 32) Delta-Rule GDN Kernel (FP16 buf_b -> FP16 buf_y!)
;    Keeps ssm_state strictly FP32; fast-exits when B % 32 == 0!
;    grid = (192, 1, 1), block = 128 (4 warps), regs = 64 (MaxR=R60), smem = 0x400
;    cbuf0 ABI (100% identical to k_delta128_prefill_sm70):
;      c0[0x160] u64 qkv_va        ([B, 5120] f16 = buf_b!)
;      c0[0x168] u64 g_va          ([B, 64] f32 = sa)
;      c0[0x170] u64 beta_va       ([B, 64] f32 = sb)
;      c0[0x178] u64 ssm_state_va  ([24, 128, 128] f32)
;      c0[0x180] u64 y_out_va      ([B, 3072] f16 = buf_y!)
;      c0[0x188] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_delta128_prefill_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; g_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; beta_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; ssm_state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; y_out_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    S_LDG_E             R54, R14, 16, CTRL_WR(3, 2)         ; B (bar 3; >=2c before WAIT!)
    S_LOP3_I            R55, R54, 0xffffffe0, LOP3_AND, CTRL_WAIT(8, 6) ; t0 = B & ~31
    S_ISETP_U32_R       CMP_GE, P0, R55, R54, CTRL_YLD(13)  ; if B%32==0 -> WY handled all!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; v_col_base (R16) = ctaid.x * 16 + (tid >> 5) * 4  (0..3068)
    S_SHF_R_U32_I       R3,  R0, 5, CTRL_WAIT(7, 6)         ; warp_id (0..3)
    S_SHL_I             R3,  R3, 2, CTRL_ALU(6)             ; warp_id * 4
    S_IMAD_I            R16, R1, 16, R3, CTRL_ALU(6)        ; v_col_base
    S_SHF_R_U32_I       R17, R16, 7, CTRL_ALU(6)            ; vh = v_col_base >> 7 (0..23)
    S_LOP3_I            R18, R17, 7, LOP3_AND, CTRL_ALU(6)  ; kh = vh & 7 (0..7!)

    ; ssm_state ptr (R10:R11) = ssm_state_va + (v_col_base * 128 + lane * 4) * 4
    ; (Since v_col_base = vh*128 + vc0, v_col_base*128 is EXACT [vh, vc0, 0]!)
    S_SHL_I             R19, R16, 7, CTRL_ALU(6)            ; v_col_base * 128
    S_IMAD_I            R19, R2, 4, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R19, 4, R10, CTRL_ALU(6)

    ; Load 4 rows of S[vc0..vc0+3, lane*4..+3] into R32..R47 (stride 512B/row!)
    S_LDG_E_128         R32, R10, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R10, 512,  CTRL_WR(0, 1)
    S_LDG_E_128         R40, R10, 1024, CTRL_WR(1, 1)
    S_LDG_E_128         R44, R10, 1536, CTRL_WR(1, 2)

    ; Pre-offset pointers for t = 0:
    ;   q_ptr (R4:R5)   = qkv_va + kh*256 + lane*8    (k_ptr = q_ptr + 2048B!)
    ;   v_ptr (R14:R15) = qkv_va + 4096 + v_col_base*2
    ;   g_ptr (R6:R7)   = g_va + vh*4
    ;   b_ptr (R8:R9)   = beta_va + vh*4
    ;   y_ptr (R12:R13) = y_out_va + v_col_base*2
    S_SHL_I             R19, R18, 7, CTRL_ALU(6)            ; kh * 128
    S_IMAD_I            R19, R2, 4, R19, CTRL_ALU(6)        ; kh * 128 + lane * 4
    S_IADD3_I           R20, R16, 2048, RZ, CTRL_ALU(6)      ; 2048 + v_col_base (in FP16 elems!)
    S_IMAD_WIDE_U32_I   R14, R20, 2, R4, CTRL_ALU(1)        ; FP16 v_ptr (uses original R4:R5!)
    S_IMAD_WIDE_U32_I   R4,  R19, 2, R4, CTRL_ALU(1)        ; FP16 q_ptr (k is +2048B!)
    S_IMAD_WIDE_U32_I   R6,  R17, 4, R6, CTRL_ALU(1)        ; FP32 g_ptr
    S_IMAD_WIDE_U32_I   R8,  R17, 4, R8, CTRL_ALU(1)        ; FP32 b_ptr
    S_IMAD_WIDE_U32_I   R12, R16, 2, R12, CTRL_ALU(6)       ; FP16 y_ptr

    ; Advance pointers to t0 = B & ~31 (0 when B < 32!)
    S_IMAD_WIDE_U32_I   R4,  R55, 10240, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R55, 10240, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R55, 256,   R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R55, 256,   R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R55, 6144,  R12, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_ALU(1)      ; P2 = (lane == 0)
    S_MOV_I             R56, 1, CTRL_WAIT(3, 6)             ; wait S bars 0+1 (B bar 3 already waited!)

.gd_lp:
    S_ISETP_U32_R       CMP_GE, P0, R55, R54, CTRL_YLD(13)
    S_BRA               .gd_done, PRED_P0, CTRL_ALU(5)

    ; Load FP16 q (R20:21), k (R24:25), v (R28:29), FP32 g (R52), beta (R53)
    S_LDG_E_64          R20, R4,  0,    CTRL_WR(0, 1)       ; FP16 q[0..3]
    S_LDG_E_64          R24, R4,  2048, CTRL_WR(1, 1)       ; FP16 k[0..3]
    S_LDG_E_64          R28, R14, 0,    CTRL_WR(2, 1)       ; FP16 v[0..3]
    S_LDG_E             R52, R6,  0,    CTRL_WR(3, 1)       ; FP32 g
    S_LDG_E             R53, R8,  0,    CTRL_WR(4, 2)       ; FP32 beta

    ; Decay S[0..3][0..3] *= g (wait g bar 3!)
    S_FMUL_R            R32, R32, R52, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R33, R52, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R52, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R52, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R52, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R52, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R52, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R52, CTRL_ALU(1)
    S_FMUL_R            R40, R40, R52, CTRL_ALU(1)
    S_FMUL_R            R41, R41, R52, CTRL_ALU(1)
    S_FMUL_R            R42, R42, R52, CTRL_ALU(1)
    S_FMUL_R            R43, R43, R52, CTRL_ALU(1)
    S_FMUL_R            R44, R44, R52, CTRL_ALU(1)
    S_FMUL_R            R45, R45, R52, CTRL_ALU(1)
    S_FMUL_R            R46, R46, R52, CTRL_ALU(1)
    S_FMUL_R            R47, R47, R52, CTRL_ALU(6)

    ; Wait FP16 k (bar 1 = mask 2) & unpack in-place R24:25 -> R24..R27 FP32!
    Q20_GDN_UNPACK4_F16_INPLACE R24, 2
    ; sk[0..3] (R48..R51) = dot(S[c], k)
    S_FMUL_R            R48, R32, R24, CTRL_ALU(1)
    S_FMUL_R            R49, R36, R24, CTRL_ALU(1)
    S_FMUL_R            R50, R40, R24, CTRL_ALU(1)
    S_FMUL_R            R51, R44, R24, CTRL_ALU(6)
    S_FFMA_R            R48, R33, R25, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R37, R25, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R41, R25, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R45, R25, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R34, R26, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R38, R26, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R42, R26, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R46, R26, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R35, R27, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R39, R27, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R43, R27, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R47, R27, R51, CTRL_ALU(6)

    ; Wait FP16 q(bar 0), v(bar 2), beta(bar 4) = mask 21 & unpack q, v -> FP32 BEFORE WARP_SUM4!
    S_F16_TO_F32_H1     R23, R21, CTRL_WAIT(21, 1)
    S_F16_TO_F32_H0     R22, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R21, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R29, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R29, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R28, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R28, CTRL_ALU(9)
    Q20_GDN_WARP_SUM4_F32       R48, R57

    ; delta[c] = beta * (v[c] - sk[c]) -> R48..R51
    S_FSUB_R            R48, R28, R48, CTRL_ALU(1)
    S_FSUB_R            R49, R29, R49, CTRL_ALU(1)
    S_FSUB_R            R50, R30, R50, CTRL_ALU(1)
    S_FSUB_R            R51, R31, R51, CTRL_ALU(6)
    S_FMUL_R            R48, R48, R53, CTRL_ALU(1)
    S_FMUL_R            R49, R49, R53, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R53, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R53, CTRL_ALU(6)

    ; Rank-1 state update: S[c, k] += delta[c] * k
    S_FFMA_R            R32, R48, R24, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R48, R25, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R48, R26, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R48, R27, R35, CTRL_ALU(1)
    S_FFMA_R            R36, R49, R24, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R49, R25, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R49, R26, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R49, R27, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R50, R24, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R50, R25, R41, CTRL_ALU(1)
    S_FFMA_R            R42, R50, R26, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R50, R27, R43, CTRL_ALU(1)
    S_FFMA_R            R44, R51, R24, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R51, R25, R45, CTRL_ALU(1)
    S_FFMA_R            R46, R51, R26, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R51, R27, R47, CTRL_ALU(6)

    ; Output y[0..3] (R48..R51) = dot(S[c], q) (q already scaled by 1/sqrt(128)!)
    S_FMUL_R            R48, R32, R20, CTRL_ALU(1)
    S_FMUL_R            R49, R36, R20, CTRL_ALU(1)
    S_FMUL_R            R50, R40, R20, CTRL_ALU(1)
    S_FMUL_R            R51, R44, R20, CTRL_ALU(6)
    S_FFMA_R            R48, R33, R21, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R37, R21, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R41, R21, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R45, R21, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R34, R22, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R38, R22, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R42, R22, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R46, R22, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R35, R23, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R39, R23, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R43, R23, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R47, R23, R51, CTRL_ALU(6)

    Q20_GDN_WARP_SUM4_F32       R48, R57

    ; Pack y[0..3] (R48..R51) -> FP16x2 (R58:R59, even-aligned! F2F stall=4!) & lane 0 stores FP16 buf_y via STG.E.64!
    Q20_GDN_PACK4_F16_INPLACE R48, R49, R50, R51, R58, R59
    S_STG_E_64          R12, 0, R58, CTRL_RD(5, 2), PRED_P2

    ; Advance pointers for next token:
    ;   q_ptr, v_ptr += 10240B (5120*2)
    ;   g_ptr, b_ptr += 256B   (64*4)
    ;   y_ptr        += 6144B  (3072*2)
    S_IMAD_WIDE_U32_I   R4,  R56, 10240, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R56, 10240, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R56, 256,   R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R56, 256,   R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R56, 6144,  R12, CTRL_WAIT(32, 1)
    S_IADD3_I           R55, R55, 1, RZ, CTRL_ALU(6)
    S_BRA               .gd_lp, PRED_PT, CTRL_ALU(5)

.gd_done:
    ; Store updated S[0..3][0..3] back to ssm_state_va!
    S_STG_E_128         R10, 0,    R32, CTRL_RD(5, 1)
    S_STG_E_128         R10, 512,  R36, CTRL_RD(5, 1)
    S_STG_E_128         R10, 1024, R40, CTRL_RD(5, 1)
    S_STG_E_128         R10, 1536, R44, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256



; ============================================================================
; 5. k_rmsnorm_swiglu_heads_4w_f16in_q38
;    Reads FP16 buf_y ([B, 3072] f16) AND FP16 buf_c ([B, 3072] f16) ->
;    Exact FP32 RMSNorm(y, ssm_norm, eps=1e-6, dim=128) * SiLU(z) -> FP16 out_f16 (ACT_XF16_OFF)!
;    grid = (6, B, 1), block = 128 (4 warps), regs = 32 (MaxR=R27 = 100% occ!), smem = 0x400
;    cbuf0 ABI (100% identical to k_rmsnorm_swiglu_heads_4w_f16_q38):
;      c0[0x160] u64 out_f16_va    ([B, 3072] f16)
;      c0[0x168] u64 y_f16_va      ([B, 3072] f16 = buf_y)
;      c0[0x170] u64 z_f16_va      ([B, 3072] f16 = buf_c)
;      c0[0x178] u64 ssm_norm_va   ([128] f32)
;      c0[0x180] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_rmsnorm_swiglu_heads_4w_f16in_q38:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h_blk (0..5)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t     (0..B-1)
    S_S2R               R3, SR_TID_X,   CTRL_WR(4, 1)       ; tid   (0..127)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; y_f16_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; z_f16_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; ssm_norm_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    S_LDG_E             R14, R12, 16, CTRL_WR(3, 2)         ; B (bar 3)
    S_ISETP_U32_R       CMP_GE, P0, R2, R14, CTRL_WAIT_YLD(12, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R3,  R3, 5, CTRL_WAIT(16, 6)        ; warp_id (0..3)
    S_IMAD_I            R1,  R1, 4, R3, CTRL_WAIT(2, 6)     ; vh (0..23)

    ; idx = t*3072 + vh*128 + lane*4
    S_IMAD_I            R15, R2, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 128, R15, CTRL_ALU(6)
    S_IMAD_I            R15, R0, 4,   R15, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R4,  R15, 2,  R4,  CTRL_ALU(1)      ; out_f16 ptr
    S_IMAD_WIDE_U32_I   R6,  R15, 2,  R6,  CTRL_ALU(1)      ; FP16 y ptr (*2B!)
    S_IMAD_WIDE_U32_I   R8,  R15, 2,  R8,  CTRL_ALU(1)      ; FP16 z ptr (*2B!)
    S_IMAD_WIDE_U32_I   R10, R0,  16, R10, CTRL_ALU(6)      ; FP32 ssm_norm[lane*4..+3]

    S_LDG_E_64          R16, R6,  0, CTRL_WR(0, 1)          ; FP16 y[0..3] (bar 0)
    S_LDG_E_64          R20, R8,  0, CTRL_WR(1, 1)          ; FP16 z[0..3] (bar 1)
    S_LDG_E_128_NC      R24, R10, 0, CTRL_WR(2, 4)          ; FP32 w[0..3] (bar 2)

    ; Unpack FP16 y -> FP32 R16..R19 in-place (wait bar 0 = mask 1!)
    Q20_GDN_UNPACK4_F16_INPLACE R16, 1

    ; Exact FP32 RMSNorm(y, eps=1e-6, dim=128) â€” reuses dead R0..R3 (MaxR=R27!)
    S_FMUL_R            R0, R16, R16, CTRL_ALU(6)
    S_FFMA_R            R0, R17, R17, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R18, R18, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R19, R19, R0, CTRL_ALU(6)
    Q20_GDN_WARP_SUM_F32 R0, R1
    S_FMUL_I            R0, R0, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R0, R0, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)

    ; y_norm = y * rms * w
    S_FMUL_R            R16, R16, R0, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R0, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R0, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R0, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R24, CTRL_WAIT(4, 1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(6)

    ; Unpack FP16 z -> FP32 R20..R23 in-place (wait bar 1 = mask 2!)
    Q20_GDN_UNPACK4_F16_INPLACE R20, 2

    ; Exact FP32 SiLU(z) = z / (1 + exp(-z))
    S_FMUL_I            R0, R20, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R1, R21, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R2, R22, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R3, R23, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R0, R0, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R1, R1, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R2, R2, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R3, R3, CTRL_WR(3, 4)

    S_FADD_I            R0, R0, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R1, R1, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R2, R2, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R3, R3, F32_ONE, CTRL_WAIT(8, 6)

    S_MUFU              MUFU_RCP, R0, R0, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R1, R1, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R2, R2, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R3, R3, CTRL_WR(3, 4)

    S_FMUL_R            R20, R20, R0, CTRL_WAIT(1, 1)
    S_FMUL_R            R21, R21, R1, CTRL_WAIT(2, 1)
    S_FMUL_R            R22, R22, R2, CTRL_WAIT(4, 1)
    S_FMUL_R            R23, R23, R3, CTRL_WAIT(8, 6)

    S_FMUL_R            R16, R16, R20, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    ; Pack -> FP16x2 (F2F stall=4!) & store out_f16
    Q20_GDN_PACK4_F16_INPLACE R16, R17, R18, R19, R0, R1
    S_STG_E_64          R4, 0, R0, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

