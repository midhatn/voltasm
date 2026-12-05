; ============================================================================
; kernels_q8_fa2_256_sm70.asm - Q8: Volta SM70 (GV100) HMMA.884.F32.F32
;                               D=256 Causal Gated FlashAttention-2!
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; Architecture (4-Warp Split-D, Br=16, Bc=32, D=256, 0-way SMEM swizzle):
;   - Grid:  (12, ceil(B/16), 1)   [384 CTAs @ B=512 -> smooth causal balance]
;   - Block: 128 threads = 4 warps (warp w owns d = w*64 .. w*64+63)
;   - Regs:  128 (max GP reg = R93, safely below 128 - 3 = 125 Volta ITS limit)
;   - SMEM:  24 KB (0x6000 -> 2 CTAs/SM = 8 warps/SM @ 64KB Volta carveout)
;   - cbuf0 ABI: 100% identical to k_attn_gate_256_batch_f16_q38!
; ============================================================================

%ifndef F32_NEG_1E20
%define F32_NEG_1E20    0xe0ad78ec  ; -1.0e20f
%endif
%ifndef F32_NEG_150
%define F32_NEG_150     0xc3160000  ; -150.0f
%endif

global k_attn_gate_256_hmma_sm70

%macro FA2_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro FA2_HMMA_RR4 5
    S_HMMA_884_F32_RR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro FA2_MASK4 5
    S_ISETP_U32_R       CMP_GT, P0, R6, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P1, R7, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R8, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R9, %1, CTRL_YLD(13)
    S_FSEL_R            %2, R10, %2, P0, CTRL_ALU(1)
    S_FSEL_R            %3, R10, %3, P1, CTRL_ALU(1)
    S_FSEL_R            %4, R10, %4, P2, CTRL_ALU(1)
    S_FSEL_R            %5, R10, %5, P3, CTRL_ALU(6)
%endmacro

%macro FA2_SOFTMAX_ROW 7
    S_FMAX_R            R0, %1, %2, CTRL_ALU(1)
    S_FMAX_R            R1, %3, %4, CTRL_ALU(6)
    S_FMAX_R            R0, R0, R1, CTRL_ALU(6)
    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 4, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 8, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_FMAX_R            R0, R0, %5, CTRL_ALU(6)
    S_FSUB_R            R2, %5, R0, CTRL_ALU(1)
    S_FSUB_R            %1, %1, R0, CTRL_ALU(1)
    S_FSUB_R            %2, %2, R0, CTRL_ALU(1)
    S_FSUB_R            %3, %3, R0, CTRL_ALU(1)
    S_FSUB_R            %4, %4, R0, CTRL_ALU(3)
    S_MOV_I             R3, F32_NEG_150, CTRL_ALU(1)
    S_FMUL_I            R2, R2, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %1, %1, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %2, %2, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, F32_LOG2E, CTRL_ALU(3)
    S_FMAX_R            R2, R2, R3, CTRL_ALU(1)
    S_FMAX_R            %1, %1, R3, CTRL_ALU(1)
    S_FMAX_R            %2, %2, R3, CTRL_ALU(1)
    S_FMAX_R            %3, %3, R3, CTRL_ALU(1)
    S_FMAX_R            %4, %4, R3, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R2, R2, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, %1, %1, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, %2, %2, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, %3, %3, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(4, 2)
    S_MOV_R             %5, R0, CTRL_WAIT(1, 1)
    S_FMUL_R            %6, %6, R2, CTRL_ALU(1)
    %assign _dp 0
    %rep 2
        %assign _ob (60 + _dp*16 + (%7))
        S_FMUL_R        (_ob+0), (_ob+0), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+1), (_ob+1), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+4), (_ob+4), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+5), (_ob+5), R2, CTRL_ALU(1)
        %assign _dp (_dp + 1)
    %endrep
    S_FADD_R            R4, %1, %2, CTRL_WAIT(6, 1)
    S_FADD_R            R5, %3, %4, CTRL_WAIT(24, 6)
    S_FADD_R            R4, R4, R5, CTRL_ALU(6)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R5, R4, 4, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R5, R4, 8, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_FADD_R            %6, %6, R4, CTRL_ALU(6)
%endmacro

%macro FA2_STORE_P_PANEL 4
    S_F2F_F16_F32       R0, (%1+0), CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, (%1+1), CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, (%1+4), CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, (%1+5), CTRL_WR(3, 1)
    S_IADD3_I           R8, %3, %2, RZ, CTRL_ALU(6)
    S_SHL_I             R8, R8, 6, CTRL_ALU(6)
    S_IADD3_I           R8, R8, 0x2000, RZ, CTRL_ALU(1)
    S_LOP3_I            R9, %4, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R9, R9, 1, CTRL_ALU(6)
    S_IADD3_R           R8, R8, R9, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, %4, 2, CTRL_ALU(6)
    S_IADD3_I           R11, R10, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R12, %3, 2, RZ, CTRL_ALU(6)
    S_LOP3_R            R13, R10, %3, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R14, R11, %3, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R15, R10, R12, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R16, R11, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R13, R13, 3, CTRL_ALU(1)
    S_SHL_I             R14, R14, 3, CTRL_ALU(1)
    S_SHL_I             R15, R15, 3, CTRL_ALU(1)
    S_SHL_I             R16, R16, 3, CTRL_ALU(6)
    S_IADD3_R           R13, R8, R13, RZ, CTRL_ALU(1)
    S_IADD3_R           R14, R8, R14, RZ, CTRL_ALU(1)
    S_IADD3_I           R9,  R8, 128, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R9, R15, RZ, CTRL_ALU(1)
    S_IADD3_R           R16, R9, R16, RZ, CTRL_ALU(2)
    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R4, (%1+2), CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, (%1+3), CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, (%1+6), CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, (%1+7), CTRL_WR(3, 4)
    S_STS               R13, 0, R0, CTRL_RD(5, 1)
    S_STS               R14, 0, R2, CTRL_RD(5, 1)
    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STS               R15, 0, R4, CTRL_RD(5, 1)
    S_STS               R16, 0, R6, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

%macro FA2_PV_PREFETCH 8
    S_IADD3_I           R18, R21, (%1 * 4), RZ, CTRL_ALU(1)
    S_LOP3_I            %8,  R22, %1, LOP3_XOR, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, %6, R18, R27, CTRL_ALU(1)
    S_SHL_I             %8,  %8,  3, CTRL_ALU(6)
    S_IADD3_R           %8,  R20, %8, RZ, CTRL_YLD(13)
    %if %5 == 0
        S_LDS_64        (%2+0), %8, 0,   CTRL_WR(%4, 1)
    %else
        S_LDS_64        (%2+0), %8, 0,   CTRL_WR_WAIT(%4, %5, 1)
    %endif
    S_LDS_64            (%2+2), %8, 512, CTRL_WR(%4, 1)
    S_LDG_E_64          (%3+0), R34, (%1 * 4096 + 0),  CTRL_WR(%4, 1), %7
    S_LDG_E_64          (%3+2), R34, (%1 * 4096 + 64), CTRL_WR(%4, 2), %7
%endmacro

%macro FA2_EP_ROW 4
    S_IADD3_I           R14, R18, %2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R14, R19, CTRL_YLD(13)
    S_BRA               .%1_skip, PRED_NP0, CTRL_ALU(5)
    S_IMAD_I            R15, R14, 3072, R21, CTRL_ALU(1)
    S_IMAD_I            R29, R14, 6144, R21, CTRL_ALU(6)
    S_IMAD_I            R15, R28, 256,  R15, CTRL_ALU(1)
    S_IMAD_I            R29, R28, 512,  R29, CTRL_ALU(6)
    S_IADD3_I           R29, R29, 256,  RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R15, 2, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R29, 4, R26, CTRL_ALU(6)
    %assign _dp 0
    %rep 2
        %assign _ob (60 + _dp*16 + (%3))
        S_LDG_E_64      R4, R30, (_dp*128 + 0),  CTRL_WR(5, 1)
        S_LDG_E_64      R6, R30, (_dp*128 + 16), CTRL_WR(5, 2)
        %if _dp == 0
            S_FMUL_R    R0, (_ob+0), %4, CTRL_ALU(1)
        %else
            S_FMUL_R    R0, (_ob+0), %4, CTRL_WAIT(16, 1)
        %endif
        S_FMUL_R        R1, (_ob+1), %4, CTRL_ALU(1)
        S_FMUL_R        R2, (_ob+4), %4, CTRL_ALU(1)
        S_FMUL_R        R3, (_ob+5), %4, CTRL_ALU(6)
        S_FMUL_I        R4, R4, F32_NEG_LOG2E, CTRL_WAIT(32, 1)
        S_FMUL_I        R5, R5, F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R6, R6, F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R7, R7, F32_NEG_LOG2E, CTRL_ALU(6)
        S_MUFU          MUFU_EX2, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_EX2, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_EX2, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_EX2, R7, R7, CTRL_WR(3, 4)
        S_FADD_I        R4, R4, F32_ONE, CTRL_WAIT(1, 1)
        S_FADD_I        R5, R5, F32_ONE, CTRL_WAIT(2, 1)
        S_FADD_I        R6, R6, F32_ONE, CTRL_WAIT(4, 1)
        S_FADD_I        R7, R7, F32_ONE, CTRL_WAIT(8, 6)
        S_MUFU          MUFU_RCP, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_RCP, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_RCP, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_RCP, R7, R7, CTRL_WR(3, 4)
        S_FMUL_R        R0, R0, R4, CTRL_WAIT(1, 1)
        S_FMUL_R        R1, R1, R5, CTRL_WAIT(2, 1)
        S_FMUL_R        R2, R2, R6, CTRL_WAIT(4, 1)
        S_FMUL_R        R3, R3, R7, CTRL_WAIT(8, 6)
        S_F2F_F16_F32   R0, R0, CTRL_WR(0, 1)
        S_F2F_F16_F32   R1, R1, CTRL_WR(1, 1)
        S_F2F_F16_F32   R2, R2, CTRL_WR(2, 1)
        S_F2F_F16_F32   R3, R3, CTRL_WR(3, 4)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R2, R2, 0x5410, R3, CTRL_WAIT(12, 6)
        S_STG_E         R16, (_dp*64 + 0), R0, CTRL_RD(4, 1)
        S_STG_E         R16, (_dp*64 + 8), R2, CTRL_RD(4, 2)
        %assign _dp (_dp + 1)
    %endrep
    S_NOP               CTRL_WAIT(16, 1)
.%1_skip:
%endmacro

; ============================================================================
; k_attn_gate_256_hmma_sm70
; ============================================================================
align 256
k_attn_gate_256_hmma_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R24, SR_LANEID,  CTRL_WR(3, 1)

    %assign _oi 60
    %rep 32
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)
    S_LDG_E             R19, R16, 0,  CTRL_WR(4, 1)         ; start_pos
    S_LDG_E             R18, R16, 16, CTRL_WR(4, 4)         ; B

    S_MOV_I             R52, F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R53, F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R54, F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R55, F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R56, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R57, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R58, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R59, F32_ZERO, CTRL_ALU(1)

    S_SHF_R_U32_I       R25, R0, 5, CTRL_WAIT(31, 1)        ; warp_id (0..3)
    S_IADD3_I           R16, R18, -1, RZ, CTRL_ALU(6)       ; B - 1
    S_SHF_R_U32_I       R3,  R16, 4, CTRL_ALU(6)            ; max_qb = (B - 1) >> 4
    S_ISUB_R            R2,  R3,  R2, CTRL_ALU(6)           ; rev_qb = max_qb - ctaid.y
    S_SHL_I             R22, R2, 4, CTRL_ALU(6)             ; qb * 16
    S_IADD3_R           R28, R19, R22, RZ, CTRL_ALU(1)      ; q_pos_base
    S_IADD3_I           R23, R22, 15, RZ, CTRL_ALU(6)       ; qb*16 + 15
    S_ISETP_U32_R       CMP_LT, P0, R23, R16, CTRL_YLD(13)
    S_SEL_R             R23, R23, R16, P0, CTRL_ALU(6)
    S_IADD3_R           R27, R19, R23, RZ, CTRL_ALU(1)      ; max_kv_cta

    ; --- Phase 1: Load Q[16, 256] FP32 * 0.0625f -> FP16 smem_Q (0x0000..0x1FFF) ---
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)
    S_MOV_C0            R15, 0x16c, CTRL_ALU(1)
    S_MOV_I             R17, F32_INV_SQRT256, CTRL_ALU(1)
    S_MOV_I             R16, 49152, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R24, 3, CTRL_ALU(1)
    S_LOP3_I            R21, R24, 7, LOP3_AND, CTRL_ALU(1)
    S_IADD3_R           R23, R22, R25, RZ, CTRL_ALU(6)
    S_SHL_I             R20, R20, 11, CTRL_ALU(1)
    S_IMAD_I            R3,  R23, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R3,  R1,  256, R3, CTRL_ALU(6)
    S_IMAD_I            R3,  R24, 8,   R3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R3,  4,   R14, CTRL_ALU(1)
    S_MOV_I             R12, 0, CTRL_ALU(6)

.fa2_q_lp:
    S_IADD3_R           R3, R23, R12, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R3, R18, CTRL_YLD(13)
    S_LDG_E_128         R4, R14, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R8, R14, 16, CTRL_WR(1, 2), PRED_P0

    S_IADD3_R           R3, R12, R25, RZ, CTRL_ALU(6)
    S_LOP3_I            R2, R3,  7, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R3, R3,  7, CTRL_ALU(6)
    S_LOP3_R            R2, R21, R2, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R2, R2,  4, CTRL_ALU(1)
    S_IADD3_R           R3, R20, R3, RZ, CTRL_ALU(6)
    S_IADD3_R           R13, R3, R2, RZ, CTRL_ALU(2)

    S_FMUL_R            R4,  R4,  R17, CTRL_WAIT(1, 1), PRED_P0
    S_FMUL_R            R5,  R5,  R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R6,  R6,  R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R7,  R7,  R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R8,  R8,  R17, CTRL_WAIT(2, 1), PRED_P0
    S_FMUL_R            R9,  R9,  R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R10, R10, R17, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R11, R11, R17, CTRL_ALU(4), PRED_P0

    S_F2F_F16_F32       R4,  R4,  CTRL_WR(0, 1), PRED_P0
    S_F2F_F16_F32       R5,  R5,  CTRL_WR(1, 1), PRED_P0
    S_F2F_F16_F32       R6,  R6,  CTRL_WR(2, 1), PRED_P0
    S_F2F_F16_F32       R7,  R7,  CTRL_WR(3, 4), PRED_P0

    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1), PRED_P0
    S_PRMT_I            R5, R6, 0x5410, R7, CTRL_WAIT(12, 1), PRED_P0

    S_F2F_F16_F32       R8,  R8,  CTRL_WR(0, 1), PRED_P0
    S_F2F_F16_F32       R9,  R9,  CTRL_WR(1, 1), PRED_P0
    S_F2F_F16_F32       R10, R10, CTRL_WR(2, 1), PRED_P0
    S_F2F_F16_F32       R11, R11, CTRL_WR(3, 4), PRED_P0

    S_PRMT_I            R6, R8,  0x5410, R9,  CTRL_WAIT(3, 1), PRED_P0
    S_PRMT_I            R7, R10, 0x5410, R11, CTRL_WAIT(12, 2), PRED_P0

    S_MOV_I             R4, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R5, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R6, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R7, 0, CTRL_ALU(6), PRED_NP0

    S_STS_128           R13, 0, R4, CTRL_RD(5, 2)
    S_MOV_I             R3, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R16, R3, R14, CTRL_WAIT(32, 1)
    S_IADD3_I           R12, R12, 4, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R12, 16, CTRL_YLD(13)
    S_BRA               .fa2_q_lp, PRED_P1, CTRL_ALU(5)

    ; --- Phase 2: Precompute persistent HMMA SMEM bases & KV pointers ---
    S_ISETP_U32_I       CMP_GE, P1, R1, 6, CTRL_YLD(13)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 1, CTRL_ALU(6)
    S_SEL_R             R20, R19, R18, P1, CTRL_ALU(1)      ; kh

    S_LOP3_I            R3,  R24, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2,  R24, 4, CTRL_ALU(1)
    S_LOP3_I            R4,  R24, 12, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R3,  R2,  4, R3, CTRL_ALU(6)        ; row_A
    S_SHL_I             R29, R3,  7, CTRL_ALU(6)
    S_IMAD_I            R29, R25, 0x800, R29, CTRL_ALU(1)   ; s_q_base
    S_IMAD_I            R5,  R4,  2, R3, CTRL_ALU(6)        ; row_K
    S_SHL_I             R30, R5,  7, CTRL_ALU(6)
    S_IMAD_I            R30, R25, 0x1000, R30, CTRL_ALU(6)
    S_IADD3_I           R30, R30, 0x2000, RZ, CTRL_ALU(1)   ; s_k_base

    S_MOV_C0            R32, 0x178, CTRL_ALU(1)
    S_MOV_C0            R33, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x180, CTRL_ALU(1)
    S_MOV_C0            R35, 0x184, CTRL_ALU(6)
    S_SHL_I             R6,  R20, 9, CTRL_ALU(6)
    S_IMAD_I            R7,  R25, 1024, R6, CTRL_ALU(6)
    S_IMAD_I            R7,  R24, 16,   R7, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R7,  1,   R32, CTRL_ALU(1)     ; k_ptr

    S_LOP3_I            R8,  R24, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R9,  R2,  4, RZ, CTRL_ALU(6)
    S_IMAD_I            R9,  R4,  2, R9, CTRL_ALU(6)
    S_IMAD_I            R9,  R25, 64, R9, CTRL_ALU(6)
    S_IMAD_I            R10, R8,  1024, R6, CTRL_ALU(6)
    S_IMAD_I            R10, R9,  2,   R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R10, 1,   R34, CTRL_ALU(1)     ; v_ptr

    S_MOV_I             R26, 0, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.fa2_kv_lp:
    ; --- 3a. Cooperatively load K[32, 256] FP16 -> smem_K ---
    S_SHF_R_U32_I       R12, R24, 3, CTRL_ALU(1)
    S_LOP3_I            R13, R24, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 12, CTRL_ALU(1)
    S_LOP3_R            R14, R13, R25, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R15, R25, 7, CTRL_ALU(6)
    S_LOP3_I            R18, R14, 4, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_R           R12, R12, R15, RZ, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 0x2000, RZ, CTRL_ALU(1)
    S_SHL_I             R14, R14, 4, CTRL_ALU(1)
    S_SHL_I             R18, R18, 4, CTRL_ALU(6)
    S_IADD3_R           R16, R12, R14, RZ, CTRL_ALU(1)      ; s_k_st0
    S_IADD3_R           R17, R12, R18, RZ, CTRL_ALU(1)      ; s_k_st2
    S_IADD3_R           R19, R26, R25, RZ, CTRL_ALU(6)

    %assign _kp 0
    %rep 4
        %assign _k0 (_kp * 2)
        %assign _k1 (_k0 + 1)
        S_IADD3_I       R14, R19, (_k0 * 4), RZ, CTRL_ALU(1)
        S_IADD3_I       R15, R19, (_k1 * 4), RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LE, P0, R14, R27, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LE, P1, R15, R27, CTRL_YLD(13)
        %if _kp == 0
            S_LDG_E_128 R4, R32, (_k0 * 4096), CTRL_WR(0, 1), PRED_P0
            S_LDG_E_128 R8, R32, (_k1 * 4096), CTRL_WR(1, 2), PRED_P1
        %else
            S_LDG_E_128 R4, R32, (_k0 * 4096), CTRL_WR_WAIT(0, 16, 1), PRED_P0
            S_LDG_E_128 R8, R32, (_k1 * 4096), CTRL_WR_WAIT(1, 32, 2), PRED_P1
        %endif
        S_MOV_I         R4,  0, CTRL_WAIT(1, 1), PRED_NP0
        S_MOV_I         R5,  0, CTRL_ALU(1), PRED_NP0
        S_MOV_I         R6,  0, CTRL_ALU(1), PRED_NP0
        S_MOV_I         R7,  0, CTRL_ALU(4), PRED_NP0
        %if (_k0 & 2) == 0
            S_STS_128   R16, (_k0 * 512), R4, CTRL_RD_WAIT(4, 1, 1)
        %else
            S_STS_128   R17, (_k0 * 512), R4, CTRL_RD_WAIT(4, 1, 1)
        %endif
        S_MOV_I         R8,  0, CTRL_WAIT(2, 1), PRED_NP1
        S_MOV_I         R9,  0, CTRL_ALU(1), PRED_NP1
        S_MOV_I         R10, 0, CTRL_ALU(1), PRED_NP1
        S_MOV_I         R11, 0, CTRL_ALU(4), PRED_NP1
        %if (_k1 & 2) == 0
            S_STS_128   R16, (_k1 * 512), R8, CTRL_RD_WAIT(5, 2, 2)
        %else
            S_STS_128   R17, (_k1 * 512), R8, CTRL_RD_WAIT(5, 2, 2)
        %endif
        %assign _kp (_kp + 1)
    %endrep
    S_BAR_SYNC          CTRL_WAIT(48, 6)

    ; --- 3b. S_w[16, 32] = Q_w[16, 64] @ K_w[32, 64]^T ---
    %assign _si 36
    %rep 16
        S_MOV_I         _si, F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep

    S_SHF_R_U32_I       R92, R29, 7, CTRL_ALU(1)
    S_LOP3_I            R8, R24, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R92, R92, 7, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R8, R8,  4, CTRL_ALU(6)
    S_SHL_I             R92, R92, 4, CTRL_ALU(1)
    S_IADD3_R           R8, R30, R8, RZ, CTRL_ALU(6)
    S_IADD3_R           R92, R29, R92, RZ, CTRL_ALU(6)
    S_LDS_128           R4, R92, 0x400, CTRL_WR(0, 1)
    S_LDS_128           R0, R92, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R8, R8,  0x000, CTRL_WR(0, 2)

    S_MOV_I             R31, 0, CTRL_ALU(6)
.fa2_qk_lp:
    S_IADD3_I           R13, R31, 1, RZ, CTRL_WAIT(8, 1)
    S_SHF_R_U32_I       R93, R29, 7, CTRL_ALU(1)
    S_LOP3_I            R20, R24, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R93, R93, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R20, R13, R20, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R93, R13, R93, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_SHL_I             R93, R93, 4, CTRL_ALU(1)
    S_IADD3_R           R20, R30, R20, RZ, CTRL_ALU(6)
    S_IADD3_R           R93, R29, R93, RZ, CTRL_ALU(6)
    S_LDS_128           R16, R93, 0x400, CTRL_WR(1, 1)
    S_LDS_128           R12, R93, 0x000, CTRL_WR(1, 1)
    S_LDS_128           R20, R20, 0x000, CTRL_WR(1, 2)

    FA2_HMMA_RC4        36, 0, 8,  CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    FA2_HMMA_RC4        44, 4, 8,  CTRL_ALU(2),     CTRL_ALU(2)
    FA2_HMMA_RC4        36, 2, 10, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    FA2_HMMA_RC4        44, 6, 10, CTRL_ALU(2),     CTRL_RD(2, 2)

    S_IADD3_I           R31, R31, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R31, 8, CTRL_YLD(13)
    S_BRA               .fa2_qk_tail, PRED_NP1, CTRL_ALU(5)

    S_SHF_R_U32_I       R92, R29, 7, CTRL_WAIT(4, 1)
    S_LOP3_I            R8, R24, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R92, R92, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R8, R31, R8, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R92, R31, R92, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R8, R8,  4, CTRL_ALU(6)
    S_SHL_I             R92, R92, 4, CTRL_ALU(1)
    S_IADD3_R           R8, R30, R8, RZ, CTRL_ALU(6)
    S_IADD3_R           R92, R29, R92, RZ, CTRL_ALU(6)
    S_LDS_128           R4, R92, 0x400, CTRL_WR(0, 1)
    S_LDS_128           R0, R92, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R8, R8,  0x000, CTRL_WR(0, 2)

    FA2_HMMA_RC4        36, 12, 20, CTRL_WAIT(2, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    FA2_HMMA_RC4        44, 16, 20, CTRL_ALU(2),     CTRL_ALU(2)
    FA2_HMMA_RC4        36, 14, 22, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    FA2_HMMA_RC4        44, 18, 22, CTRL_ALU(2),     CTRL_RD(3, 2)
    S_BRA               .fa2_qk_lp, PRED_PT, CTRL_ALU(5)

.fa2_qk_tail:
    FA2_HMMA_RC4        36, 12, 20, CTRL_WAIT(6, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    FA2_HMMA_RC4        44, 16, 20, CTRL_ALU(2),     CTRL_ALU(2)
    FA2_HMMA_RC4        36, 14, 22, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    FA2_HMMA_RC4        44, 18, 22, CTRL_ALU(2),     CTRL_WR(3, 2)

    ; --- 3b2. 4-Warp Fixed-Order Reduction S = ((S0 + S1) + S2) + S3 via SMEM ---
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_SHL_I             R0, R24, 4, CTRL_ALU(1)
    S_SHL_I             R1, R25, 11, CTRL_ALU(6)
    S_IADD3_I           R0, R0, 0x2000, RZ, CTRL_ALU(6)
    S_IADD3_R           R1, R0, R1, RZ, CTRL_ALU(6)
    S_STS_128           R1, 0x000, R36, CTRL_RD(0, 1)
    S_STS_128           R1, 0x200, R40, CTRL_RD(0, 1)
    S_STS_128           R1, 0x400, R44, CTRL_RD(0, 1)
    S_STS_128           R1, 0x600, R48, CTRL_RD(0, 2)
    S_BAR_SYNC          CTRL_WAIT(1, 6)

    S_LDS_128           R36, R0, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R40, R0, 0x200, CTRL_WR(0, 1)
    S_LDS_128           R44, R0, 0x400, CTRL_WR(0, 1)
    S_LDS_128           R48, R0, 0x600, CTRL_WR(0, 1)
    S_LDS_128           R4,  R0, 0x800, CTRL_WR(1, 1)
    S_LDS_128           R8,  R0, 0xa00, CTRL_WR(1, 1)
    S_LDS_128           R12, R0, 0xc00, CTRL_WR(1, 1)
    S_LDS_128           R16, R0, 0xe00, CTRL_WR(1, 2)

    %assign _ri 0
    %rep 16
        %if _ri == 0
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_WAIT(3, 1)
        %elif _ri == 15
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_ALU(6)
        %else
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_ALU(1)
        %endif
        %assign _ri (_ri + 1)
    %endrep

    S_LDS_128           R4,  R0, 0x1000, CTRL_WR(0, 1)
    S_LDS_128           R8,  R0, 0x1200, CTRL_WR(0, 1)
    S_LDS_128           R12, R0, 0x1400, CTRL_WR(0, 1)
    S_LDS_128           R16, R0, 0x1600, CTRL_WR(0, 2)

    %assign _ri 0
    %rep 16
        %if _ri == 0
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_WAIT(1, 1)
        %elif _ri == 15
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_ALU(6)
        %else
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_ALU(1)
        %endif
        %assign _ri (_ri + 1)
    %endrep

    S_LDS_128           R4,  R0, 0x1800, CTRL_WR(1, 1)
    S_LDS_128           R8,  R0, 0x1a00, CTRL_WR(1, 1)
    S_LDS_128           R12, R0, 0x1c00, CTRL_WR(1, 1)
    S_LDS_128           R16, R0, 0x1e00, CTRL_WR(1, 2)

    %assign _ri 0
    %rep 16
        %if _ri == 0
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_WAIT(2, 1)
        %elif _ri == 15
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_ALU(6)
        %else
            S_FADD_R    (36+_ri), (36+_ri), (4+_ri), CTRL_ALU(1)
        %endif
        %assign _ri (_ri + 1)
    %endrep

    ; --- 3c. Causal mask ---
    S_IADD3_I           R0, R26, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P1, R0, R28, CTRL_YLD(13)
    S_BRA               .fa2_no_mask, PRED_P1, CTRL_ALU(5)

    S_LOP3_I            R0, R24, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R24, 4,  CTRL_ALU(1)
    S_LOP3_I            R3, R24, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R4, R24, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R0, R2,  4,  R0, CTRL_ALU(1)
    S_IMAD_I            R1, R3,  2,  R4, CTRL_ALU(6)

    S_IADD3_R           R2, R28, R0, RZ, CTRL_ALU(1)
    S_IADD3_R           R6, R26, R1, RZ, CTRL_ALU(6)
    S_IADD3_I           R3, R2, 2,  RZ, CTRL_ALU(1)
    S_IADD3_I           R4, R2, 8,  RZ, CTRL_ALU(1)
    S_IADD3_I           R5, R2, 10, RZ, CTRL_ALU(1)
    S_IADD3_I           R7, R6, 1,  RZ, CTRL_ALU(1)
    S_IADD3_I           R8, R6, 4,  RZ, CTRL_ALU(1)
    S_IADD3_I           R9, R6, 5,  RZ, CTRL_ALU(1)
    S_MOV_I             R10, F32_NEG_1E20, CTRL_ALU(6)

    FA2_MASK4           R2, R36, R37, R40, R41
    FA2_MASK4           R3, R38, R39, R42, R43
    FA2_MASK4           R4, R44, R45, R48, R49
    FA2_MASK4           R5, R46, R47, R50, R51

.fa2_no_mask:
    ; --- 3d. Online softmax ---
    FA2_SOFTMAX_ROW     R36, R37, R40, R41, R52, R56, 0
    FA2_SOFTMAX_ROW     R38, R39, R42, R43, R53, R57, 2
    FA2_SOFTMAX_ROW     R44, R45, R48, R49, R54, R58, 8
    FA2_SOFTMAX_ROW     R46, R47, R50, R51, R55, R59, 10

    ; --- 3e. Pack P[16, 32] -> FP16 smem_P (warp 0 only!) ---
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R25, 0, CTRL_YLD(13)
    S_BRA               .fa2_skip_p, PRED_NP0, CTRL_ALU(5)

    S_LOP3_I            R22, R24, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R24, 4,  CTRL_ALU(1)
    S_LOP3_I            R19, R24, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R20, R24, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R22, R18, 4,  R22, CTRL_ALU(1)
    S_IMAD_I            R23, R19, 2,  R20, CTRL_ALU(6)
    FA2_STORE_P_PANEL   36, 0, R22, R23
    FA2_STORE_P_PANEL   44, 8, R22, R23

.fa2_skip_p:
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- 3f. O_w[16, 64] += P[16, 32] @ V_w[32, 64] ---
    S_SHF_R_U32_I       R22, R29, 7, CTRL_ALU(6)
    S_LOP3_I            R22, R22, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R20, R22, 6, CTRL_ALU(1)
    S_LOP3_I            R21, R24, 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R20, R20, 0x2000, RZ, CTRL_ALU(1)
    S_IADD3_R           R21, R26, R21, RZ, CTRL_ALU(6)

    FA2_PV_PREFETCH     0, 0, 4, 0, 0, P2, PRED_P2, R19

    %assign _k4 0
    %rep 8
        %if _k4 < 7
            %if (_k4 & 1) == 0
                %if _k4 == 0
                    FA2_PV_PREFETCH (_k4+1), 8, 12, 1, 0, P3, PRED_P3, R23
                %else
                    FA2_PV_PREFETCH (_k4+1), 8, 12, 1, 8, P3, PRED_P3, R23
                %endif
            %else
                FA2_PV_PREFETCH     (_k4+1), 0, 4,  0, 4, P2, PRED_P2, R19
            %endif
        %endif

        %if (_k4 & 1) == 0
            S_MOV_I     R4, 0, CTRL_WAIT(1, 1), PRED_NP2
            S_MOV_I     R5, 0, CTRL_ALU(1), PRED_NP2
            S_MOV_I     R6, 0, CTRL_ALU(1), PRED_NP2
            S_MOV_I     R7, 0, CTRL_ALU(4), PRED_NP2

            FA2_HMMA_RR4 60, 0, 4, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
            FA2_HMMA_RR4 68, 2, 4, CTRL_ALU(2),     CTRL_ALU(2)
            FA2_HMMA_RR4 76, 0, 6, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
            %if _k4 < 6
                FA2_HMMA_RR4 84, 2, 6, CTRL_ALU(2), CTRL_RD(2, 2)
            %else
                FA2_HMMA_RR4 84, 2, 6, CTRL_ALU(2), CTRL_ALU(2)
            %endif
        %else
            S_MOV_I     R12, 0, CTRL_WAIT(2, 1), PRED_NP3
            S_MOV_I     R13, 0, CTRL_ALU(1), PRED_NP3
            S_MOV_I     R14, 0, CTRL_ALU(1), PRED_NP3
            S_MOV_I     R15, 0, CTRL_ALU(4), PRED_NP3

            FA2_HMMA_RR4 60, 8,  12, CTRL_WAIT(2, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
            FA2_HMMA_RR4 68, 10, 12, CTRL_ALU(2),     CTRL_ALU(2)
            FA2_HMMA_RR4 76, 8,  14, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
            %if _k4 == 7
                FA2_HMMA_RR4 84, 10, 14, CTRL_ALU(2), CTRL_WR(3, 2)
            %else
                FA2_HMMA_RR4 84, 10, 14, CTRL_ALU(2), CTRL_RD(3, 2)
            %endif
        %endif
        %assign _k4 (_k4 + 1)
    %endrep

    S_MOV_I             R18, 1, CTRL_WAIT(12, 6)
    S_IADD3_I           R26, R26, 32, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R18, 32768, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R18, 32768, R34, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, R26, R27, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .fa2_kv_lp, PRED_P4, CTRL_ALU(5)

    ; --- Phase 4: Epilogue ---
    S_MUFU              MUFU_RCP, R56, R56, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R57, R57, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R58, R58, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R59, R59, CTRL_WR(3, 1)

    S_S2R               R28, SR_CTAID_X, CTRL_WR(4, 1)
    S_S2R               R11, SR_CTAID_Y, CTRL_WR(4, 2)
    S_MOV_C0            R22, 0x160, CTRL_ALU(1)
    S_MOV_C0            R23, 0x164, CTRL_ALU(1)
    S_MOV_C0            R26, 0x170, CTRL_ALU(1)
    S_MOV_C0            R27, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)
    S_LDG_E             R19, R16, 16, CTRL_WR(5, 4)

    S_LOP3_I            R12, R24, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R4,  R24, 4,  CTRL_ALU(1)
    S_LOP3_I            R5,  R24, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6,  R24, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R12, R4,  4,  R12, CTRL_ALU(1)
    S_IMAD_I            R13, R5,  2,  R6,  CTRL_ALU(6)
    S_IMAD_I            R21, R25, 64, R13, CTRL_ALU(1)
    S_IADD3_I           R3,  R19, -1, RZ, CTRL_WAIT(63, 6)
    S_SHF_R_U32_I       R3,  R3,  4, CTRL_ALU(6)
    S_ISUB_R            R11, R3,  R11, CTRL_ALU(6)
    S_IMAD_I            R18, R11, 16, R12, CTRL_ALU(6)

    FA2_EP_ROW          ep0t, 0,  0,  R56
    FA2_EP_ROW          ep1t, 2,  2,  R57
    FA2_EP_ROW          ep0b, 8,  8,  R58
    FA2_EP_ROW          ep1b, 10, 10, R59

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
