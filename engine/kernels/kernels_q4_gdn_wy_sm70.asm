; ============================================================================
; kernels_q4_gdn_wy_sm70.asm - Experiment Q4:
;   Chunkwise WY / UT Volta SM70 Tensor Core (HMMA.884) Gated DeltaNet (BT=32)
;   Grounded in Yang et al., "Gated Delta Networks" (arXiv:2412.06464, ICLR 2025)
;   and fla-org/flash-linear-attention PR #1932.
;
;   Two-stage pure-SASS pipeline (zero nvcc, zero ptxas, zero cuBLAS):
;     1. k_gdn_wy_prep_32_sm70   grid=(24, max(1, B>>5), 1) [384 CTAs @ B=512]
;        Computes per-(vh, chunk c) in parallel:
;          - Exact log2-space cumulative decay ell2[0..31] <= 0 (0 overflow/NaN!)
;          - KK = K @ K^T via HMMA.884.RC (8x32 panels) -> strictly lower A
;          - Exact unit lower-triangular T = (I + A)^(-1) in FP32 SMEM
;          - W = T @ (beta*2^ell2*K) and U = T @ (beta*V) via HMMA.884.RR
;          - M_qk = causal(Q @ K^T * 2^(ell2_i - ell2_j)) via HMMA.884.RC
;          - Q_g = 2^ell2 * Q, K_d = 2^(ell2_31 - ell2) * K, g_end = 2^ell2_31
;     2. k_gdn_wy_recur_32_sm70  grid=(24, 4, 1)            [96 CTAs, 1 wave!]
;        Keeps S_tile[32, 128] FP32 permanently in HMMA accumulator registers
;        (R64..R95 per warp across 4 warps = 0 HBM S traffic inside loop!).
;        Per chunk c = 0 .. (B>>5)-1:
;          - U_eff = U - W @ S^T                          (HMMA.884.RC)
;          - Y     = Q_g @ S^T + M_qk @ U_eff             (HMMA.884.RC + RR)
;          - S     = g_end * S + U_eff^T @ K_d            (HMMA.884.RR, direct LDG.E.64 K_d!)
;
;   Scratch layout inside wy_va (= ACT_BUFA_OFF, 17.8 MB free during GDN):
;     +0x000000: U     [24, 512, 128] f16 (stride_vh=0x20000, stride_ch=0x2000)
;     +0x300000: W     [24, 512, 128] f16
;     +0x600000: Q_g   [24, 512, 128] f16
;     +0x900000: K_d   [24, 512, 128] f16
;     +0xC00000: M_qk  [24, 16, 32, 32] f16 (stride_vh=0x8000, stride_ch=0x800)
;     +0xCC0000: g_end [24, 16] f32         (stride_vh=0x40,   stride_ch=4)
; ============================================================================

%define WY_U_OFF        0x000000
%define WY_W_OFF        0x300000
%define WY_QG_OFF       0x600000
%define WY_KD_OFF       0x900000
%define WY_MQK_OFF      0xC00000
%define WY_GEND_OFF     0xCC0000

%define WY_F32_NEG_150  0xc3160000

global k_gdn_wy_prep_32_sm70

; ----------------------------------------------------------------------------
; Shared HMMA.884 4-step macros (8x32 quadpair panel)
; ----------------------------------------------------------------------------
%macro WY_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro WY_HMMA_RR4 5
    S_HMMA_884_F32_RR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; ----------------------------------------------------------------------------
; Helper: Convert 8 FP32 regs (%1..%1+7) -> 4 packed f16x2 regs (%2..%2+3)
; Uses distinct XU barriers 0..3; clobbers R20..R23!
; ----------------------------------------------------------------------------
%macro WY_F32x8_TO_F16x8 2
    S_F2F_F16_F32       R20, (%1+0), CTRL_WR(0, 1)
    S_F2F_F16_F32       R21, (%1+1), CTRL_WR(1, 1)
    S_F2F_F16_F32       R22, (%1+2), CTRL_WR(2, 1)
    S_F2F_F16_F32       R23, (%1+3), CTRL_WR(3, 4)
    S_PRMT_I            (%2+0), R20, 0x5410, R21, CTRL_WAIT(3, 1)
    S_PRMT_I            (%2+1), R22, 0x5410, R23, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R20, (%1+4), CTRL_WR(0, 1)
    S_F2F_F16_F32       R21, (%1+5), CTRL_WR(1, 1)
    S_F2F_F16_F32       R22, (%1+6), CTRL_WR(2, 1)
    S_F2F_F16_F32       R23, (%1+7), CTRL_WR(3, 4)
    S_PRMT_I            (%2+2), R20, 0x5410, R21, CTRL_WAIT(3, 1)
    S_PRMT_I            (%2+3), R22, 0x5410, R23, CTRL_WAIT(12, 6)
%endmacro

; ----------------------------------------------------------------------------
; Helper: RC matmul C[8, 32] (R40..R47) = smem_A[A_off] @ smem_B[B_off]^T
;   Both smem_A and smem_B are [32, 128] f16, 16B XOR-swizzled c16 ^ (row&15).
;   Inputs: A_off_imm (%1), B_off_imm (%2), sA_base (%3), sB_base (%4),
;           sA_mod16 (%5), sB_mod16 (%6), label_prefix (%7)
;   Clobbers R0..R19, R40..R47, P0. Uses bars 0..3.
; ----------------------------------------------------------------------------
%macro WY_MATMUL_RC_32x128 7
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
    WY_HMMA_RC4         40, 0, 4, CTRL_WAIT(1, 2), CTRL_ALU(2)
    WY_HMMA_RC4         40, 2, 6, CTRL_ALU(2),     CTRL_RD(2, 2)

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
    WY_HMMA_RC4         40, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
    WY_HMMA_RC4         40, 10, 14, CTRL_ALU(2),     CTRL_RD(3, 2)
    S_BRA               .%7_lp, PRED_PT, CTRL_ALU(5)

.%7_tail:
    ; Compute final odd c=15 (R8..R15, wait bar 1 + rd bar 2 = mask 6 -> wr_bar 3)
    WY_HMMA_RC4         40, 8,  12, CTRL_WAIT(6, 2), CTRL_ALU(2)
    WY_HMMA_RC4         40, 10, 14, CTRL_ALU(2),     CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
%endmacro

; ----------------------------------------------------------------------------
; Helper: RR matmul C[8, 128] (R40..R71) = smem_T_f16 (0x4000, col_8b ^ (r&7))
;                                        @ smem_X (0x2000, u_8b ^ mask(r&3))
;   Inputs: sT_base (R100), row_A (R86), rr_b_off[0..3] in R32..R35.
;   Clobbers R0..R15, R40..R71. Uses bars 0..3.
; ----------------------------------------------------------------------------
%macro WY_MATMUL_T_SMEMX_32x128 0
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

        WY_HMMA_RR4     40, 0, 2, CTRL_WAIT(3, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
        WY_HMMA_RR4     48, 0, 4, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
        WY_HMMA_RR4     56, 0, 6, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
        %if _k4 == 7
            WY_HMMA_RR4 64, 0, 8, CTRL_ALU(2),     CTRL_WR(2, 2)
        %else
            WY_HMMA_RR4 64, 0, 8, CTRL_ALU(2),     CTRL_RD(2, 2)
        %endif
        %assign _k4 _k4+1
    %endrep
    S_NOP               CTRL_WAIT(4, 1)
%endmacro

; ----------------------------------------------------------------------------
; Helper: Store 4 panels of 8x32 FP32 accs (R40..R71) as FP16 to [dst_va]
;   Layout: [32, 128] f16, row stride 256B.
;   dst_base (R28:R29) = base_32x128 + (warp_id*8 + row_c0)*256 + col_c0*2.
;   Row+0 at +0, Row+2 at +512. Panels p=0..3 at +p*64 (+0 and +8 for col+0..1, +4..5).
;   Clobbers R0..R7, R20..R23. Uses bars 0..4.
; ----------------------------------------------------------------------------
%macro WY_STORE_4PANEL_F16 0
    %assign _p 0
    %rep 4
        %assign _ab (40 + _p*8)
        ; Row + 0: acc[0,1] -> +0, acc[4,5] -> +8
        S_F2F_F16_F32   R0, (_ab+0), CTRL_WR(0, 1)
        S_F2F_F16_F32   R1, (_ab+1), CTRL_WR(1, 1)
        S_F2F_F16_F32   R2, (_ab+4), CTRL_WR(2, 1)
        S_F2F_F16_F32   R3, (_ab+5), CTRL_WR(3, 4)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
        ; Row + 2: acc[2,3] -> +512, acc[6,7] -> +520
        S_F2F_F16_F32   R4, (_ab+2), CTRL_WR(0, 1)
        S_F2F_F16_F32   R5, (_ab+3), CTRL_WR(1, 1)
        S_F2F_F16_F32   R6, (_ab+6), CTRL_WR(2, 1)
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

; ============================================================================
; 1. k_gdn_wy_prep_32_sm70
;    grid = (24, max(1, B>>5), 1), block = 128, regs = 112, smem = 0x6400
;    c0[0x160] u64 qkv_va    ([B, 5120] f32)
;    c0[0x168] u64 sa_va     ([B, 64] f32; +128 = log2_g)
;    c0[0x170] u64 sb_va     ([B, 64] f32; +0   = beta)
;    c0[0x178] u64 wy_va     (ACT_BUFA_OFF scratch)
;    c0[0x180] u64 state_va  ([+16] = B)
; ============================================================================
align 256
k_gdn_wy_prep_32_sm70:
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
    S_IMAD_WIDE_U32_I   R90, R10, 20480, R90, CTRL_ALU(1)   ; qkv_ch_va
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

    ; k_src_ptr (R26:R27) = qkv_ch_va + 4096 + kh*512 + t_row0*20480 + t_c16*32
    S_SHL_I             R0, R85, 9, CTRL_ALU(6)             ; kh * 512
    S_IADD3_I           R0, R0, 4096, RZ, CTRL_ALU(6)
    S_IMAD_I            R0, R24, 20480, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R25, 32, R0, CTRL_ALU(6)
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
    S_LDG_E_128         R0,  R26, 0,  CTRL_WR(0, 1)         ; K[0..3] (bar 0)
    S_LDG_E_128         R4,  R26, 16, CTRL_WR(1, 1)         ; K[4..7] (bar 1)
    S_LDS               R16, R19, 0x5100, CTRL_WR(2, 1)     ; k_bg_s (bar 2)
    S_LDS               R17, R19, 0x5180, CTRL_WR(2, 2)     ; k_d_s  (bar 2)

    ; 2a. Raw K -> smem_K (0x0000, col_16b ^ (r&15))
    S_NOP               CTRL_WAIT(7, 1)                     ; wait K bars 0+1 AND LDS bar 2 before WY_F32x8 reuses bar 2!
    WY_F32x8_TO_F16x8   0, 8                                ; R8..R11 = f16x8(K)
    S_LOP3_I            R12, R18, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R12, R25, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(1)
    S_SHL_I             R13, R18, 8, CTRL_ALU(6)
    S_IADD3_R           R12, R13, R12, RZ, CTRL_ALU(6)
    S_STS_128           R12, 0x0000, R8, CTRL_RD(5, 2)

    ; 2b. K_bg = K * k_bg_s -> smem_X (0x2000, u_8b ^ mask(r&3))
    S_FMUL_R            R8,  R0, R16, CTRL_WAIT(36, 1)      ; wait bar 2 + STS bar 5
    S_FMUL_R            R9,  R1, R16, CTRL_ALU(1)
    S_FMUL_R            R10, R2, R16, CTRL_ALU(1)
    S_FMUL_R            R11, R3, R16, CTRL_ALU(1)
    S_FMUL_R            R12, R4, R16, CTRL_ALU(1)
    S_FMUL_R            R13, R5, R16, CTRL_ALU(1)
    S_FMUL_R            R14, R6, R16, CTRL_ALU(1)
    S_FMUL_R            R15, R7, R16, CTRL_ALU(6)
    WY_F32x8_TO_F16x8   8, 8                                ; R8..R11 = f16x8(K_bg)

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
    WY_F32x8_TO_F16x8   0, 0                                ; R0..R3 = f16x8(K_d)
    S_STG_E_128         R28, 0, R0, CTRL_RD(4, 2)

    S_IMAD_WIDE_U32_I   R26, R31, 163840, R26, CTRL_WAIT(48, 1) ; +8*20480B (wait bar 4+5!)
    S_IMAD_WIDE_U32_I   R28, R31, 2048,   R28, CTRL_ALU(1)      ; +8*256B
    S_IADD3_I           R30, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R30, 32, CTRL_YLD(13)
    S_BRA               .p2_k_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 3: KK[32, 32] = K @ K^T (HMMA.884.RC) -> strictly lower A in 0x4000
    ; ========================================================================
    WY_MATMUL_RC_32x128 0x0000, 0x0000, R96, R97, R98, R99, p3_kk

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
    %macro WY_APPLY_STRICT_ROW 7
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

    WY_APPLY_STRICT_ROW R20, R26, R28, R40, R41, R44, R45
    WY_APPLY_STRICT_ROW R21, R27, R29, R42, R43, R46, R47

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
    WY_F32x8_TO_F16x8   0, 8                                    ; R8..R11 = f16x8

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

    WY_MATMUL_T_SMEMX_32x128

    ; Global W dest base R28:R29 = wy_va + WY_W_OFF + off8k + (w*8+row_c0)*256 + col_c0*2
    S_IMAD_I            R0, R84, 8, R88, CTRL_ALU(6)
    S_SHL_I             R0, R0, 8, CTRL_ALU(6)
    S_IMAD_I            R0, R89, 2, R0, CTRL_ALU(6)
    S_IADD3_R           R0, R0, R94, RZ, CTRL_ALU(6)
    S_IADD3_I           R1, R0, WY_W_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R1, 1, R92, CTRL_ALU(6)
    WY_STORE_4PANEL_F16

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 6: Load V[32, 128] * beta -> smem_X (0x2000, 8B RR swiz),
    ;         compute U[32, 128] = T @ V_b -> global U!
    ; ========================================================================
    S_SHF_R_U32_I       R24, R80, 4, CTRL_ALU(1)            ; t_row0 (0..7)
    S_LOP3_I            R25, R80, 15, LOP3_AND, CTRL_ALU(6) ; t_c16  (0..15)
    ; v_src_ptr (R26:R27) = qkv_ch_va + 8192 + vh*512 + t_row0*20480 + t_c16*32
    S_SHL_I             R0, R81, 9, CTRL_ALU(6)             ; vh * 512
    S_IADD3_I           R0, R0, 8192, RZ, CTRL_ALU(6)
    S_IMAD_I            R0, R24, 20480, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R25, 32, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R0, 1, R90, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 1, CTRL_ALU(6)

.p6_v_lp:
    S_IADD3_R           R18, R24, R30, RZ, CTRL_ALU(6)      ; r (0..31)
    S_SHL_I             R19, R18, 2, CTRL_ALU(6)
    S_LDG_E_128         R0,  R26, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R4,  R26, 16, CTRL_WR(1, 1)
    S_LDS               R16, R19, 0x5080, CTRL_WR(2, 2)     ; beta[r]

    S_FMUL_R            R0, R0, R16, CTRL_WAIT(5, 1)        ; wait bar 0+2
    S_FMUL_R            R1, R1, R16, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R16, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R16, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R16, CTRL_WAIT(2, 1)        ; wait bar 1
    S_FMUL_R            R5, R5, R16, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R16, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R16, CTRL_ALU(6)
    WY_F32x8_TO_F16x8   0, 8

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

    S_IMAD_WIDE_U32_I   R26, R31, 163840, R26, CTRL_WAIT(32, 1)
    S_IADD3_I           R30, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R30, 32, CTRL_YLD(13)
    S_BRA               .p6_v_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; R32..R35 still hold constant 8B RR offsets!
    WY_MATMUL_T_SMEMX_32x128

    ; Global U dest base R28:R29 = wy_va + WY_U_OFF + off8k + (w*8+row_c0)*256 + col_c0*2
    S_IMAD_I            R0, R84, 8, R88, CTRL_ALU(6)
    S_SHL_I             R0, R0, 8, CTRL_ALU(6)
    S_IMAD_I            R0, R89, 2, R0, CTRL_ALU(6)
    S_IADD3_R           R0, R0, R94, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R0, 1, R92, CTRL_ALU(6)
    WY_STORE_4PANEL_F16

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 7: Load Q[32, 128] -> smem_X (0x2000, 16B swiz) + global Q_g,
    ;         compute QK = Q @ K^T (RC!) -> causal M_qk -> global M_qk!
    ; ========================================================================
    ; q_src_ptr (R26:R27) = qkv_ch_va + kh*512 + t_row0*20480 + t_c16*32
    S_SHL_I             R0, R85, 9, CTRL_ALU(6)
    S_IMAD_I            R0, R24, 20480, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R25, 32, R0, CTRL_ALU(6)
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
    S_LDG_E_128         R0,  R26, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R4,  R26, 16, CTRL_WR(1, 1)
    S_LDS               R16, R19, 0x5200, CTRL_WR(2, 2)     ; q_g_scale[r]

    ; Raw Q -> smem_X (0x2000, col_16b ^ (r&15))
    S_NOP               CTRL_WAIT(7, 1)                     ; wait Q bars 0+1 AND LDS bar 2 before WY_F32x8 reuses bar 2!
    WY_F32x8_TO_F16x8   0, 8
    S_LOP3_I            R12, R18, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R12, R25, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(1)
    S_SHL_I             R13, R18, 8, CTRL_ALU(6)
    S_IADD3_R           R12, R13, R12, RZ, CTRL_ALU(6)
    S_STS_128           R12, 0x2000, R8, CTRL_RD(5, 2)

    ; Q_g = Q * q_g_scale -> global Q_g
    S_FMUL_R            R0, R0, R16, CTRL_WAIT(4, 1)
    S_FMUL_R            R1, R1, R16, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R16, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R16, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R16, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R16, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R16, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R16, CTRL_ALU(6)
    WY_F32x8_TO_F16x8   0, 0
    S_STG_E_128         R28, 0, R0, CTRL_RD(4, 2)

    S_IMAD_WIDE_U32_I   R26, R31, 163840, R26, CTRL_WAIT(48, 1)
    S_IMAD_WIDE_U32_I   R28, R31, 2048,   R28, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R30, 32, CTRL_YLD(13)
    S_BRA               .p7_q_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; QK[32, 32] = smem_X (0x2000) @ smem_K (0x0000)^T (RC!)
    WY_MATMUL_RC_32x128 0x2000, 0x0000, R96, R97, R98, R99, p7_qk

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

    %macro WY_APPLY_CAUSAL_ROW 6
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

    WY_APPLY_CAUSAL_ROW R20, R26, R40, R41, R44, R45
    WY_APPLY_CAUSAL_ROW R21, R27, R42, R43, R46, R47

    ; Pack & store M_qk FP16 to wy_va + WY_MQK_OFF + off2k + r0*64 + c0*2
    S_SHL_I             R0, R20, 6, CTRL_ALU(6)
    S_IMAD_I            R0, R22, 2, R0, CTRL_ALU(6)
    S_IADD3_R           R0, R0, R95, RZ, CTRL_ALU(6)
    S_IADD3_I           R0, R0, WY_MQK_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R0, 1, R92, CTRL_ALU(6)

    S_F2F_F16_F32       R0, R40, CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, R41, CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, R44, CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, R45, CTRL_WR(3, 4)
    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R4, R42, CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, R43, CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, R46, CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, R47, CTRL_WR(3, 4)
    S_STG_E             R28, 0,   R0, CTRL_RD(4, 1)
    S_STG_E             R28, 8,   R2, CTRL_RD(4, 1)
    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STG_E             R28, 128, R4, CTRL_RD(4, 1)
    S_STG_E             R28, 136, R6, CTRL_RD(4, 2)

    S_EXIT              PRED_PT, CTRL_WAIT(16, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
