
; ============================================================================
; SHARED MACRO: EMIT_VOLTA_HMMA_64x64_BK32 stage_off
; Loads 32x32 FP16 tiles from Stage (stage_off) via 16x LDS.128 (2 halves of k=16)
; and executes 128x HMMA.884.F32.F32.STEP0..3 into R64..R95:
;   R64..R71 = X0 * W0^T, R72..R79 = X0 * W1^T
;   R80..R87 = X1 * W0^T, R88..R95 = X1 * W1^T
; Uses R0..R31 (fragments) and barriers 2 (LDS) & 3 (HMMA rd/wr).
; Preserves R32..R63 and R96..R125 completely!
; ============================================================================
%macro EMIT_VOLTA_HMMA_4STEP 5
    ; args: acc_base, ax, bw, first_ctrl, last_reuse_ctrl
    ; Executes STEP0..3 for one 16x16 accumulator subtile with ptxas SM70 .reuse & stall=2!
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro EMIT_VOLTA_HMMA_K8 4
    ; args: ks_base (0 or 2), wait_mask (4 or 8), end_bar_mode (0=rd_bar, 1=wr_bar), end_bar (2 or 3)
    ; Gray-code order: (64: ax0,bw0) -> (72: ax0,bw1) -> (88: ax1,bw1) -> (80: ax1,bw0)
    %assign _ki 0
    %rep 2
        %assign _ks (%1 + _ki)
        %assign _ax0 (0  + 2*_ks)
        %assign _ax1 (8  + 2*_ks)
        %assign _bw0 (16 + 2*_ks)
        %assign _bw1 (24 + 2*_ks)
        %if _ki == 0
            EMIT_VOLTA_HMMA_4STEP 64, _ax0, _bw0, CTRL_WAIT(%2, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %else
            EMIT_VOLTA_HMMA_4STEP 64, _ax0, _bw0, CTRL_ALU(2),      (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif
        EMIT_VOLTA_HMMA_4STEP 72, _ax0, _bw1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        EMIT_VOLTA_HMMA_4STEP 88, _ax1, _bw1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %if _ki == 1
            %if %3 == 0
                EMIT_VOLTA_HMMA_4STEP 80, _ax1, _bw0, CTRL_ALU(2), CTRL_RD(%4, 2)
            %else
                EMIT_VOLTA_HMMA_4STEP 80, _ax1, _bw0, CTRL_ALU(2), CTRL_WR(%4, 2)
            %endif
        %else
            EMIT_VOLTA_HMMA_4STEP 80, _ax1, _bw0, CTRL_ALU(2), CTRL_ALU(2)
        %endif
        %assign _ki _ki+1
    %endrep
%endmacro

%macro EMIT_VOLTA_HMMA_64x64_BK32 1
    ; 4-slice K8 double-buffered LDS.128 pipeline:
    ;   Even slices (k=0..7, 16..23) -> R0,R8,R16,R24  (bar 2, mask 4)
    ;   Odd  slices (k=8..15,24..31) -> R4,R12,R20,R28 (bar 3, mask 8)
    ; Slices 1, 2, 3 LDS.128 execute 100% overlapped with 32 HMMA.884 of previous slice!
    S_LDS_128 R0,  R96,  (%1 + 0x000), CTRL_WR(2, 1)          ; Slice 0: X0[k=0..7]
    S_LDS_128 R8,  R96,  (%1 + 0x400), CTRL_WR(2, 1)          ;          X1[k=0..7]
    S_LDS_128 R16, R98,  (%1 + 0x000), CTRL_WR(2, 1)          ;          W0[k=0..7]
    S_LDS_128 R24, R98,  (%1 + 0x400), CTRL_WR(2, 1)          ;          W1[k=0..7]

    S_LDS_128 R4,  R97,  (%1 + 0x000), CTRL_WR(3, 1)          ; Slice 1: X0[k=8..15]
    S_LDS_128 R12, R97,  (%1 + 0x400), CTRL_WR(3, 1)          ;          X1[k=8..15]
    S_LDS_128 R20, R99,  (%1 + 0x000), CTRL_WR(3, 1)          ;          W0[k=8..15]
    S_LDS_128 R28, R99,  (%1 + 0x400), CTRL_WR(3, 2)          ;          W1[k=8..15]

    EMIT_VOLTA_HMMA_K8 0, 4, 0, 2                             ; Compute Slice 0 -> rd_bar 2

    S_LDS_128 R0,  R121, (%1 + 0x000), CTRL_WR_WAIT(2, 4, 1)  ; Slice 2: X0[k=16..23]
    S_LDS_128 R8,  R121, (%1 + 0x400), CTRL_WR(2, 1)          ;          X1[k=16..23]
    S_LDS_128 R16, R123, (%1 + 0x000), CTRL_WR(2, 1)          ;          W0[k=16..23]
    S_LDS_128 R24, R123, (%1 + 0x400), CTRL_WR(2, 2)          ;          W1[k=16..23]

    EMIT_VOLTA_HMMA_K8 2, 8, 0, 3                             ; Compute Slice 1 -> rd_bar 3

    S_LDS_128 R4,  R122, (%1 + 0x000), CTRL_WR_WAIT(3, 8, 1)  ; Slice 3: X0[k=24..31]
    S_LDS_128 R12, R122, (%1 + 0x400), CTRL_WR(3, 1)          ;          X1[k=24..31]
    S_LDS_128 R20, R124, (%1 + 0x000), CTRL_WR(3, 1)          ;          W0[k=24..31]
    S_LDS_128 R28, R124, (%1 + 0x400), CTRL_WR(3, 2)          ;          W1[k=24..31]

    EMIT_VOLTA_HMMA_K8 0, 4, 0, 2                             ; Compute Slice 2 -> rd_bar 2
    EMIT_VOLTA_HMMA_K8 2, 8, 1, 3                             ; Compute Slice 3 -> wr_bar 3
    S_NOP     CTRL_WAIT(12, 1)                                ; Wait bar 2 + bar 3
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_VOLTA_LOAD_X16 & EMIT_VOLTA_STORE_X16
; Loads 16 row-major FP16 activations into R32..R39 (bar 4) and writes to
; smem_X at [R102 + stage_off] & [R103 + stage_off] via 2x STS.128 (rd_bar=5).
; ============================================================================
%macro EMIT_VOLTA_LOAD_X16 0
    S_LDG_E_128 R32, R104, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128 R36, R104, 16, CTRL_WR(4, 2), PRED_P0
%endmacro

%macro EMIT_VOLTA_STORE_X16 2
    S_NOP       CTRL_WAIT((%1) | 32, 1)
    S_MOV_I     R32, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R33, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R34, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R35, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R36, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R37, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R38, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I     R39, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128   R102, %2, R32, CTRL_RD(5, 1)
    S_STS_128   R103, %2, R36, CTRL_RD(5, 2)
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_VOLTA_GEMM_64x64_SETUP
; ============================================================================
%macro EMIT_VOLTA_GEMM_64x64_SETUP 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)

    %assign _acc_i 64
    %rep 32
        S_MOV_I         _acc_i, F32_ZERO, CTRL_ALU(1)
        %assign _acc_i (_acc_i + 1)
    %endrep

    S_MOV_C0            R4,  0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; W_row_stride
    S_MOV_C0            R12, 0x194, CTRL_ALU(6)             ; swizzle_xy
    S_LDG_E             R6,  R4, 16, CTRL_WR(4, 1)          ; batch_B (bar 4)
    S_MOV_I             R112, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R12, 0, CTRL_YLD(13)

    S_MOV_R             R12, R1, CTRL_WAIT(15, 6)
    S_SEL_R             R1, R2, R12, P1, CTRL_ALU(1)        ; bm_idx
    S_SEL_R             R2, R12, R2, P1, CTRL_ALU(6)        ; bn_idx

    S_SHF_R_U32_I       R13, R0, 1, CTRL_ALU(1)             ; row_ld (0..63)
    S_LOP3_I            R14, R0, 1, LOP3_AND, CTRL_ALU(6)   ; half (0..1)

    S_IMAD_I            R17, R1, 64, R13, CTRL_ALU(1)       ; m_row
    S_IMAD_I            R18, R2, 64, R13, CTRL_ALU(6)       ; b_row

    S_ISETP_U32_R       CMP_LT, P0, R18, R6, CTRL_WAIT(16, 2)

    S_MOV_C0            R106, 0x168, CTRL_ALU(1)
    S_MOV_C0            R107, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R106, R17, R16, R106, CTRL_ALU(2)

    S_MOV_C0            R104, 0x170, CTRL_ALU(1)
    S_MOV_C0            R105, 0x174, CTRL_ALU(1)
    S_SHL_I             R19,  R14, 4, CTRL_ALU(6)           ; half * 16
    S_IMAD_R            R19,  R18, R15, R19, CTRL_ALU(6)    ; b_row * K + half * 16
    S_IMAD_WIDE_U32_I   R104, R19, 2, R104, CTRL_ALU(2)

    ; XOR-swizzled SMEM store offsets (Stage 0)
    S_SHF_R_U32_I       R20, R13, 1, CTRL_ALU(1)
    S_SHL_I             R21, R14, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R21, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R100, R13, 64, R20, CTRL_ALU(6)
    S_LOP3_I            R101, R100, 16, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R102, R100, 0x1000, RZ, CTRL_ALU(6)
    S_IADD3_I           R103, R101, 0x1000, RZ, CTRL_ALU(6)

    ; Warp coords: warp_m = warp >> 1, warp_n = warp & 1
    S_SHF_R_U32_I       R22, R0, 5, CTRL_ALU(6)
    S_SHF_R_U32_I       R23, R22, 1, CTRL_ALU(1)            ; warp_m
    S_LOP3_I            R24, R22, 1, LOP3_AND, CTRL_ALU(6)  ; warp_n

    ; Volta HMMA.884 lane bitfields
    S_LOP3_I            R25, R3, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R3, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R3, 4, CTRL_ALU(4)
    S_LOP3_I            R26, R26, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(6)

    ; row_X (Ra) = (lane&3) + bit4*4 + bit2*8, row_W (Rb) = (lane&3) + bit4*4 + bit3*8
    S_IMAD_I            R29, R28, 4, R25, CTRL_ALU(1)
    S_IMAD_I            R30, R28, 4, R25, CTRL_ALU(6)
    S_IMAD_I            R29, R26, 8, R29, CTRL_ALU(2)
    S_IMAD_I            R30, R27, 8, R30, CTRL_ALU(4)

    ; smem_X LDS offsets (R96, R97, R121, R122)
    S_SHF_R_U32_I       R31, R29, 1, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I            R31, R29, 64, R31, CTRL_ALU(6)
    S_IMAD_I            R96, R24, 0x800, R31, CTRL_ALU(6)
    S_IADD3_I           R96, R96, 0x1000, RZ, CTRL_ALU(6)
    S_LOP3_I            R97,  R96, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R121, R96, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R122, R96, 48, LOP3_XOR, CTRL_ALU(2)

    ; smem_W LDS offsets (R98, R99, R123, R124)
    S_SHF_R_U32_I       R31, R30, 1, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I            R31, R30, 64, R31, CTRL_ALU(6)
    S_IMAD_I            R98, R23, 0x800, R31, CTRL_ALU(6)
    S_LOP3_I            R99,  R98, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R123, R98, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R124, R98, 48, LOP3_XOR, CTRL_ALU(2)
%endmacro

; ============================================================================
; SHARED MACRO: EMIT_VOLTA_64x64_EPILOGUE label_prefix
; Direct coalesced STG.E.64 of 32x32 warp accumulators R64..R95 to Y[b, m]!
; ============================================================================
%macro EMIT_VOLTA_EP_ROW 4
    S_IADD3_I           R26, R22, %2, RZ, CTRL_ALU(6)       ; b_glob
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)
    S_BRA               .%1_skip, PRED_NP0, CTRL_ALU(5)

    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; b_glob * ldY
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_WAIT(32, 6)  ; wait prev STG rd_bar 5 before overwriting R28:R29!
    S_BRA               .%1_st, PRED_NP5, CTRL_ALU(5)

    S_LDG_E_64          R32, R28, 0,  CTRL_WR(0, 1)
    S_LDG_E_64          R34, R28, 16, CTRL_WR(0, 1)
    S_LDG_E_64          R36, R28, 64, CTRL_WR(1, 1)
    S_LDG_E_64          R38, R28, 80, CTRL_WR(1, 4)
    S_FADD_R            (%3+0), (%3+0), R32, CTRL_WAIT(1, 1)
    S_FADD_R            (%3+1), (%3+1), R33, CTRL_ALU(1)
    S_FADD_R            (%3+4), (%3+4), R34, CTRL_ALU(1)
    S_FADD_R            (%3+5), (%3+5), R35, CTRL_ALU(1)
    S_FADD_R            (%4+0), (%4+0), R36, CTRL_WAIT(2, 1)
    S_FADD_R            (%4+1), (%4+1), R37, CTRL_ALU(1)
    S_FADD_R            (%4+4), (%4+4), R38, CTRL_ALU(1)
    S_FADD_R            (%4+5), (%4+5), R39, CTRL_ALU(6)
.%1_st:
    S_STG_E_64          R28, 0,  (%3+0), CTRL_RD(5, 1)
    S_STG_E_64          R28, 16, (%3+4), CTRL_RD(5, 1)
    S_STG_E_64          R28, 64, (%4+0), CTRL_RD(5, 1)
    S_STG_E_64          R28, 80, (%4+4), CTRL_RD(5, 4)
.%1_skip:
%endmacro

%macro EMIT_VOLTA_64x64_EPILOGUE 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)
    S_MOV_C0            R24, 0x194, CTRL_ALU(6)
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 1)         ; batch_B (bar 4)

    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R24, 0, CTRL_YLD(13)
    S_SEL_R             R16, R23, R16, P4, CTRL_ALU(2)

    S_MOV_R             R25, R1, CTRL_WAIT(15, 6)
    S_SEL_R             R1, R2, R25, P1, CTRL_ALU(1)        ; bm_idx
    S_SEL_R             R2, R25, R2, P1, CTRL_ALU(6)        ; bn_idx

    S_SHF_R_U32_I       R4, R0, 6, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R0, 5, CTRL_ALU(4)
    S_LOP3_I            R4, R4, 1, LOP3_AND, CTRL_ALU(1)    ; warp_m
    S_LOP3_I            R5, R5, 1, LOP3_AND, CTRL_ALU(4)    ; warp_n

    S_LOP3_I            R6,  R3, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7,  R3, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R8,  R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R9,  R3, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R3, 4, CTRL_ALU(4)
    S_LOP3_I            R8,  R8,  1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R9,  1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R6, R10, 4, R6, CTRL_ALU(1)
    S_IMAD_I            R7, R9,  8, R7, CTRL_ALU(4)         ; col_D
    S_IMAD_I            R6, R8,  8, R6, CTRL_ALU(4)         ; row_D

    S_IMAD_I            R22, R2, 64, R6, CTRL_ALU(1)
    S_IMAD_I            R21, R1, 64, R7, CTRL_ALU(4)
    S_IMAD_I            R22, R5, 32, R22, CTRL_ALU(1)
    S_IMAD_I            R21, R4, 32, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_WAIT(16, 6)

    EMIT_VOLTA_EP_ROW %1_r0, 0,  64, 72
    EMIT_VOLTA_EP_ROW %1_r1, 2,  66, 74
    EMIT_VOLTA_EP_ROW %1_r2, 16, 80, 88
    EMIT_VOLTA_EP_ROW %1_r3, 18, 82, 90

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

