; ============================================================================
; kernels_q22_decode_bw_sm70.asm - Experiment Q22 (Zero-W-SMEM RD32 Decode Rocket)
;   Volta SM70 (Dual Tesla V100-SXM2-16GB) Pure NASM -> Native SM70 SASS.
;   Zero nvcc. Zero ptxas. Zero libcuda.so.
;
; Breakthrough Architecture: Register-Direct HMMA.884 (RD32) — ZERO W-SMEM!
;   In Volta HMMA.884.F32.F32.ROW.COL, lane l (0..31) owns unique weight row
;     w_row(l) = (l & 12)*2 + (l >> 4)*4 + (l & 3)  (exact bijection 0..31!)
;   and warp w (0..7) owns sub-block sub = w (k = w*32 .. w*32+31)!
;   Repacking weights into [M/32, K/256, 8 sub-blocks] with lanes in w_row(l)
;   order allows EVERY warp to:
;     1. Stream 100% coalesced LDG.E.128 (+ LDG.E.64/32/U16) directly into regs
;     2. Unpack FP16x2 directly into HMMA.884 B-operand registers (R32..R35)
;     3. Eliminate ALL W STS.128, ALL W LDS.128, and cut BAR.SYNC to 1/SB!
;     4. Shrink SMEM from 20 KiB (0x5000) -> 9 KiB (0x2400) double-buffered X,
;        keeping 4 CTAs/SM = 32 warps/SM under 64 KiB L1 / 64 KiB SMEM!
;     5. Double-buffer 1 full SB ahead (~450c HBM2 latency hiding)!
; ============================================================================

%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_MAGIC_U32
%define F32_MAGIC_U32           0x4b000000
%endif
%ifndef F32_NEG_MAGIC_U32
%define F32_NEG_MAGIC_U32       0xcb000000
%endif
%ifndef LOP3_AB_OR_C
%define LOP3_AB_OR_C            0xea
%endif

%ifndef F32_NEG_MAGIC_P128
%define F32_NEG_MAGIC_P128      0xcb000080
%endif

; Shared compact-planar / RD32 helper constants & macros (hoisted from retired compact-planar module)
%define Q21_F32_8               0x41000000  ; 8.0f
%define Q21_F32_16              0x41800000  ; 16.0f
%define Q21_F32_32              0x42000000  ; 32.0f
%define Q21_F32_64              0x42800000  ; 64.0f
%define Q21_F16X2_ONE           0x3c003c00  ; {1.0h, 1.0h}
%define Q21_F16X2_NEG_1P5       0xbe00be00  ; {-1.5h, -1.5h}

; 4-step Volta HMMA.884.F32.F32.ROW.COL macro
%macro Q21_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; 8-warp K-reduction & output epilogue (256 threads = exact 8x32 outputs, 0 loop, bounds-guarded!)
%macro Q21_BN8_8W_KRED_EPILOGUE 1
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_SHF_R_U32_I       R10, R57, 5,  CTRL_ALU(1)           ; warp_id (0..7)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    ; 144B/tok (36 floats = +4 banks/tok) & 1152B/warp (9216B total <= 0x5000) -> 0-way STS.64 AND 0-way LDS!
    S_IMAD_I            R15, R10, 1152, RZ, CTRL_ALU(1)     ; warp_id * 1152 (0..8064)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)     ; tok_base * 144
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)           ; m_base * 4
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)             ; out_va lo
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)             ; out_va hi
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)             ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)             ; out_flag
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2

    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(6)      ; out_stride = (out_stride!=0) ? out_stride : M
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)        ; clamp B <= 8

    ; tok = R10 (0..7), m_l = R58 (0..31); if tok >= B or m >= M exit!
    S_ISETP_U32_R       CMP_GE, P2, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(6)       ; global m = bm*32 + m_l
    S_ISETP_U32_R       CMP_GE, P2, R26, R20, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_SHL_I             R27, R58, 2, CTRL_ALU(6)            ; m_l * 4
    S_IMAD_I            R27, R10, 144, R27, CTRL_ALU(6)     ; tok * 144 + m_l * 4 (0-way LDS!)
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x0480, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x0900, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x0d80, CTRL_WR(0, 1)
    S_LDS               R34, R27, 0x1200, CTRL_WR(1, 1)
    S_LDS               R35, R27, 0x1680, CTRL_WR(1, 1)
    S_LDS               R38, R27, 0x1b00, CTRL_WR(1, 1)
    S_LDS               R39, R27, 0x1f80, CTRL_WR(1, 2)
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_WAIT(2, 1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R30, R30, R32, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(6)
    S_FADD_R            R30, R30, R34, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GT, P4, R23, 1, CTRL_YLD(13)
    S_BRA               .%1_p_dir, PRED_NP4, CTRL_ALU(5)
    S_IMAD_R            R31, R24, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R31, R9,  R31, R26, CTRL_ALU(6)
    S_IMAD_R            R31, R10, R21, R31, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.%1_p_dir:
    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .%1_p_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.%1_p_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

; Shared Q4_K / Q5_K raw header unpack helper -> R24 = {fp16(mult*dsc), fp16((mult/2)*dsc - dm)}
; Inputs: R16={d, dmin}, R17=sc[0..3], R18=sc[4..7], R19=sc[8..11], R3=sub (0..7)
; args: %1=mult_f32_imm (Q21_F32_32 or Q21_F32_16), %2=half_f32_imm (Q21_F32_16 or Q21_F32_8)
; Clobbers R28..R37, P2. Writes R24! Uses XU bars 2, 3 (waited before returning!).
%macro Q21_REPACK_Q45K_HDR_TO_R24 2
    S_LOP3_I            R28, R3, 3, LOP3_AND, CTRL_ALU(1)   ; j2 = sub & 3 (0..3)
    S_ISETP_U32_I       CMP_GE, P2, R3, 4, CTRL_ALU(1)      ; P2 = (sub >= 4)
    S_MOV_I             R29, 3, CTRL_ALU(6)
    S_ISUB_R            R28, R29, R28, CTRL_ALU(4)          ; 3 - j2
    S_SHF_R_U32_2R      R28, RZ, 29, R28, CTRL_ALU(4)       ; sh = (3 - j2) * 8 (24, 16, 8, 0)

    ; Extract byte j2 from R17 (b0), R18 (b4), R19 (b8)
    S_SHF_L_U32_R       R29, R17, R28, RZ, CTRL_ALU(1)
    S_SHF_L_U32_R       R30, R18, R28, RZ, CTRL_ALU(1)
    S_SHF_L_U32_R       R31, R19, R28, RZ, CTRL_ALU(4)
    S_SHF_R_U32_I       R29, R29, 24, CTRL_ALU(1)           ; b0 = sc[j2]
    S_SHF_R_U32_I       R30, R30, 24, CTRL_ALU(1)           ; b4 = sc[j2+4]
    S_SHF_R_U32_I       R31, R31, 24, CTRL_ALU(4)           ; b8 = sc[j2+8]

    ; Compute sub<4 (R32=sc, R33=m) and sub>=4 (R34=sc, R35=m)
    S_LOP3_I            R32, R29, 63, LOP3_AND, CTRL_ALU(1) ; b0 & 63
    S_LOP3_I            R33, R30, 63, LOP3_AND, CTRL_ALU(1) ; b4 & 63
    S_SHF_R_U32_I       R34, R29, 2,  CTRL_ALU(1)           ; (b0 >> 6) << 4 at bits 4..5
    S_SHF_R_U32_I       R35, R30, 2,  CTRL_ALU(1)           ; (b4 >> 6) << 4 at bits 4..5
    S_LOP3_I            R36, R31, 15, LOP3_AND, CTRL_ALU(1) ; b8 & 15
    S_SHF_R_U32_I       R37, R31, 4,  CTRL_ALU(4)           ; b8 >> 4
    S_LOP3_3I           R34, R34, 48, R36, LOP3_AB_OR_C, CTRL_ALU(1) ; hi sc_u
    S_LOP3_3I           R35, R35, 48, R37, LOP3_AB_OR_C, CTRL_ALU(4) ; hi m_u
    S_SEL_R             R32, R34, R32, P2, CTRL_ALU(1)      ; sc_u (0..63)
    S_SEL_R             R33, R35, R33, P2, CTRL_ALU(4)      ; m_u  (0..63)

    ; Exact FP32 d, dmin, sc, m -> scM = mult*dsc, cb = (mult/2)*dsc - dm
    S_F16_TO_F32_H0     R34, R16, CTRL_ALU(1)               ; d_f32 (9c HADD2.F32)
    S_F16_TO_F32_H1     R35, R16, CTRL_ALU(1)               ; dmin_f32 (9c HADD2.F32)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6) ; >=6c INT->FP32!
    S_FADD_I            R32, R32, F32_NEG_MAGIC_U32, CTRL_ALU(1) ; sc_f32
    S_FADD_I            R33, R33, F32_NEG_MAGIC_U32, CTRL_ALU(6) ; m_f32 (d/dmin >=14c!)
    S_FMUL_R            R32, R34, R32, CTRL_ALU(1)          ; dsc = d * sc
    S_FMUL_R            R33, R35, R33, CTRL_ALU(6)          ; dm  = dmin * m
    S_MOV_I             R36, %2, CTRL_ALU(1)                ; half_mult (16.0f or 8.0f)
    S_FMUL_I            R34, R32, %1, CTRL_ALU(5)           ; scM = mult * dsc (R36>=6c!)
    S_FFMA_NEGC_R       R35, R32, R36, R33, CTRL_ALU(6)     ; cb  = (mult/2)*dsc - dm
    S_F2F_F16_F32       R34, R34, CTRL_WR(2, 1)             ; scM_f16 (bar 2)
    S_F2F_F16_F32       R35, R35, CTRL_WR(3, 4)             ; cb_f16  (bar 3)
    S_PRMT_I            R24, R34, 0x5410, R35, CTRL_WAIT(12, 6) ; hdr = {scM, cb}
%endmacro

%define Q22_F32_256             0x43800000  ; 256.0f
%define Q22_F32_NEG_MAGIC_P32   0xcb000020  ; -(2^23 + 32) -> exact (ls - 32)
%define Q22_F16X2_POS4          0x44004400  ; {+4.0h, +4.0h} (1 ULP = 1/256!)
%define Q22_F16X2_NEG4P5        0xc480c480  ; {-4.5h, -4.5h} (4.0 + (kv+128)/256 - 4.5 = kv/256!)
%define Q22_IQ4_LN0             0x4153687f  ; {127, 104, 83, 65} (-kvalues[0..3], bit7=0)
%define Q22_IQ4_LN1             0x0a162331  ; { 49,  35, 22, 10} (-kvalues[4..7], bit7=0)
%define Q22_IQ4_LP0             0x26190d01  ; {  1,  13, 25, 38} (+kvalues[8..11], bit7=0)
%define Q22_REUSE_C             (1 << 60)
%define Q22_REUSE_BC            (CTRL_REUSE_B | Q22_REUSE_C)
%define Q22_IQ4_LP1             0x71594535  ; { 53,  69, 89,113} (+kvalues[12..15], bit7=0)

; Volta SM70 register-selector PRMT Rd, Ra, Rb(sel), Rc (verified 1:1 vs nvdisasm!)
%macro S_PRMT_R 5-6 PRED_PT
    dq (0x0216 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

; Volta SM70 IADD3 Rd, Ra, imm32, -Rc (verified 1:1 vs nvdisasm!)
%macro S_IADD3_I_NEGC 5-6 PRED_PT
    dq (0x0810 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | ((((%3) & 0xffffffff)) << 32))
    dq (0x07ffe800 | ((%4) & 255) | (%5))
%endmacro

; Volta SM70 ISETP.LT.U32.AND Pd, PT, Ra, Rb, Pq (verified 1:1 vs nvdisasm!)
%macro S_ISETP_LT_U32_R_AND 5-6 PRED_PT
    dq (0x020c | (((%6) & 15) << 12) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00701070 | (((%1) & 7) << 17) | (((%4) & 7) << 23) | (%5))
%endmacro

global k_repack_iq4_xs_rd32_sm70
global k_repack_iq4_nl_rd32_sm70
global k_gemv_bn8_hmma_iq4_rd32_sm70
global k_dq_iq4_rd32_f16_sm70
global k_repack_q5k_rd32_sm70
global k_repack_q6k_rd32_sm70
global k_repack_q4k_rd32_sm70
global k_gemv_bn8_hmma_q5k_rd32_sm70
global k_gemv_bn8_hmma_q6k_rd32_sm70
global k_gemv_bn8_hmma_q4k_rd32_sm70
global k_dq_q5k_rd32_f16_sm70
global k_dq_q6k_rd32_f16_sm70
global k_dq_q4k_rd32_f16_sm70
global k_lmhead_b8_hmma_q6k_rd32_sm70
global k_gemv_bn8_hmma_ffn_swiglu_q5k_rd32_sm70
global k_gemv_bn8_hmma_ffn_swiglu_q6k_rd32_sm70
global k_gemv_bn8_hmma_ffn_swiglu_iq4_rd32_sm70
global k_gemv_bn8_hmma_ffn_swiglu_q5k_q6k_rd32_sm70
global k_gemv_bn8_hmma_ffn_swiglu_iq4_q5k_rd32_sm70
global k_repack_q8_0_rd32_sm70
global k_gemv_bn8_hmma_q8_0_rd32_sm70
global k_dq_q8_0_rd32_f16_sm70

; ============================================================================
; SHARED Q22 RD32 SETUP & EPILOGUE MACROS (ZERO W-SMEM, 8 KiB DB-X + 9 KiB EP!)
; ============================================================================

; Compute w_row(lane) = (lane & 12)*2 + (lane >> 4)*4 + (lane & 3) into %1
; Args: %1=dst, %2=lane_reg, %3=tmp1, %4=tmp2, %5=tmp3
%macro Q22_CALC_WROW 5
    ; Zero-hole bit-3/4 swapped w_row_slot(s) = (s&19) + (s&4)*2 + ((s&8)>>1)
    ; Guarantees s=0..15 -> rows 0..15 (contiguous!) and s=16..31 -> rows 16..31!
    S_LOP3_I            %3, %2, 19, LOP3_AND, CTRL_ALU(1)   ; (s & 16) | (s & 3)
    S_LOP3_I            %4, %2, 4,  LOP3_AND, CTRL_ALU(1)   ; s & 4
    S_LOP3_I            %5, %2, 8,  LOP3_AND, CTRL_ALU(4)   ; s & 8
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(1)             ; (s & 8) >> 1
    S_IMAD_I            %1, %4, 2,  %3, CTRL_ALU(6)         ; (s&19) + (s&4)*2
    S_IADD3_R           %1, %1, %5, RZ, CTRL_ALU(6)         ; w_row_slot(s)!
%endmacro

%macro Q22_CALC_SLOT 5
    ; slot(l) = ((l & 8) << 1) | ((l & 16) >> 1) | (l & 7) (self-inverse involution!)
    S_LOP3_I            %3, %2, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 16, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      %4, RZ, 31, %4, CTRL_ALU(1)         ; (l & 8) << 1
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(4)             ; (l & 16) >> 1
    S_LOP3_R            %1, %3, %4, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6)
%endmacro

; 8-warp RD32 BN=8 Setup (4 CTAs/SM = 32 warps/SM @ 64KB carveout, regs = 64, smem = 0x2400)
; args: %1=label_prefix, %2=sub_bytes (576 / 640 / 768 / 896)
; Sets: R0..R7=0, R40:41=w_sub_ptr (at (bm*n_sb+sb_start)*8 + warp_id), R42:43=x_ptr,
;       R48=s_x_st (buf 0), R49=pre-swizzled X LDS base (buf 0, c=0),
;       R53=sb_start, R54=sb_end, R55=1, R57=tid, R58=lane, P0=(tok < B).
; Leaves R44..R47, R50..R52, R56, R59..R61 FREE!
%macro Q22_BN8_RD32_SETUP_8W 2
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)
    %assign _q22z 0
    %rep 8
        S_MOV_I         _q22z, F32_ZERO, CTRL_ALU(1)
        %assign _q22z (_q22z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(31, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)
    S_SHF_R_U32_I       R55, R12, 8, CTRL_ALU(1)            ; n_sb = K / 256
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .%1_nosk, PRED_P2, CTRL_ALU(5)
    S_IADD3_R           R16, R55, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, -1, RZ, CTRL_ALU(6)
    S_IADD3_I           R17, R16, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R17, R17, 0xcb400000, CTRL_ALU(6)
    S_IADD3_I           R18, R13, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R18, R18, 0xcb400000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(0, 4)
    S_FMUL_R            R17, R17, R18, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        R19, R17, CTRL_WR(1, 4)
    S_IMAD_R            R20, R19, R13, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GT, P3, R20, R16, CTRL_YLD(13)
    S_IADD3_I           R19, R19, -1, RZ, CTRL_ALU(6), PRED_P3
    S_IADD3_I           R21, R19, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            R20, R21, R13, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P3, R20, R16, CTRL_YLD(13)
    S_SEL_R             R19, R21, R19, P3, CTRL_ALU(6)
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)
.%1_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)
.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; X loader: tok = tid>>5 == warp_id (0..7), c32 = tid&31 (0..31)
    S_SHF_R_U32_I       R17, R57, 5,  CTRL_ALU(1)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 3,  CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7,  LOP3_AND, CTRL_ALU(6)
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)       ; x_ptr
    ; s_x_st (R48) = chunk64_x*1024 + tok*128 + ((c8_x ^ tok) << 4)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)
    ; RD32 W sub-block ptr (R40:R41): sub_idx = (bm*n_sb + sb_start)*8 + warp_id
    S_IMAD_R            R16, R8, R55, R53, CTRL_ALU(6)      ; bm*n_sb + sb_start (0 bank conflict!)
    S_IMAD_I            R16, R16, 8, R17, CTRL_ALU(6)       ; * 8 + warp_id
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, %2, R40, CTRL_ALU(6)      ; w_sub_ptr
    ; Pre-swizzled 0-way X LDS base R49 (c=0, buf=0)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1,  CTRL_ALU(1)           ; chunk64 (0..3)
    S_LOP3_I            R24, R17, 1,  LOP3_AND, CTRL_ALU(6) ; half32 (0..1)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(1)      ; x_row (0..7)
    S_SHL_I             R24, R24, 2,  CTRL_ALU(6)           ; h4 (0 or 4)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)           ; chunk64 * 1024
    S_LOP3_I            R26, R21, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4) ; swz_x (0..7)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)       ; swz_x << 4
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1) ; final pre-swizzled X LDS base!
    S_MOV_I             R55, 1, CTRL_ALU(1)                 ; const 1 in ODD R55!
%endmacro

; ============================================================================
; DUAL-ZERO PRMT IQ4 UNPACK MACRO (0 SHFL, 0 SMEM, 0 SUBNORMALS, 0 BANK NOTES!)
;   Args: %1=q_reg (8 nibbles), %2=sc256_h2_reg (R14), %3=wait_r32_mask (0 or 2),
;         %4=p1_reg (R46=0x3c003c00), %5=n1_reg (R47=0xbc00bc00),
;         %6=ln0 (R50), %7=ln1 (R51), %8=lp0 (R52), %9=lp1 (R59)
;   Outputs: R32..R35 = {w0..w7} FP16x2 (R32:33 >= 9c for HMMA 1, R34:35 >= 15c for HMMA 2!)
;   Clobbers: R15, R25..R35. Preserves %1, %2, %4..%9, R16..R24.
; ============================================================================
%macro Q22_IQ4_PRMT_UNPACK_TO_R32 9
    ; 25-inst bit-exact algebraic PRMT unpack (verified 262,144/262,144 nibbles!):
    ; U = (pos | 0x80808080) - neg = kv + 128 in [1..241] (0 borrow!), then
    ; HMUL2(HADD2((u_byte | 0x44004400), -4.5h), sc256_h2) == fp16(kv/256) * sc256_h2!
    S_SHF_R_U32_I       R15, %1, 16, CTRL_ALU(1)
    S_LOP3_I            R25, %1, 0x8888, LOP3_XOR, CTRL_ALU(1)
    S_PRMT_R            R26, %6, %1,  %7, CTRL_ALU(2)
    S_LOP3_I            R27, R15, 0x8888, LOP3_XOR, CTRL_ALU(1)
    S_PRMT_R            R28, %8, R25, %9, CTRL_ALU(1)
    S_PRMT_R            R29, %6, R15, %7, CTRL_ALU(2)
    S_PRMT_R            R30, %8, R27, %9, CTRL_ALU(4)
    S_IADD3_I_NEGC      R28, R28, 0x80808080, R26, CTRL_ALU(1)
    S_IADD3_I_NEGC      R30, R30, 0x80808080, R29, CTRL_ALU(4)
    S_PRMT_I            R32, R28, 0x4140, RZ, CTRL_WAIT(%3, 1)
    S_PRMT_I            R33, R28, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R30, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R30, 0x4342, RZ, CTRL_ALU(1)
    S_LOP3_R            R32, R32, %4, LOP3_OR, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R33, R33, %4, LOP3_OR, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R34, R34, %4, LOP3_OR, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R35, R35, %4, LOP3_OR, CTRL_ALU(3)
    S_HADD2_R           R32, R32, %5, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, %5, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, %5, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, %5, CTRL_ALU(6)
    S_HMUL2_R           R32, R32, %2, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %2, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %2, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %2, CTRL_ALU(9)
%endmacro

; ============================================================================
; 1. k_repack_iq4_xs_rd32_sm70 (Raw IQ4_XS 136 B/SB -> IQ4_RD32 576 B/sub)
;    grid = (M_local / 32, n_sb, 1), block = 256, regs = 64, smem = 0x2000
; ============================================================================
%macro Q22_RP_IQ4XS_SMEM_ROW 2
    ; %1 = iter (0..3), %2 = advance (1 or 0)
    S_IMAD_WIDE_U32_I   R16, R39, 1, R6, CTRL_ALU(6)
    S_LDG_E_64_EF       R10, R6,  0, CTRL_WR(0, 1)
    S_LDG_E_64_EF       R12, R16, 0, CTRL_WR(1, 2)
    S_SHF_R_U32_I       R18, R12, 4, CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R19, R13, 4, CTRL_ALU(4)
    S_SEL_R             R12, R18, R12, P1, CTRL_ALU(1)
    S_SEL_R             R13, R19, R13, P1, CTRL_ALU(4)
    S_LOP3_I            R12, R12, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R18, R12, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R13, 4, CTRL_ALU(4)
    S_LOP3_I            R12, R12, 0x000f000f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x000f000f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 0x00f000f0, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 0x00f000f0, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R12, R12, R18, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R13, R13, R19, LOP3_OR, CTRL_ALU(4)
    S_PRMT_I            R24, R12, 0x6420, R13, CTRL_WAIT(32, 6)
    S_STS               R44, (%1 * 1024), R24, CTRL_RD(5, 1)
    S_F16_TO_F32_H0     R20, R10, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R21, R10, 16, CTRL_ALU(4)
    S_SHF_R_U32_I       R18, R11, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R21, 2,  CTRL_ALU(4)
    S_SEL_R             R11, R18, R11, P3, CTRL_ALU(1)
    S_SEL_R             R21, R19, R21, P3, CTRL_ALU(4)
    S_SHF_R_U32_I       R18, R11, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R21, 4,  CTRL_ALU(4)
    S_SEL_R             R11, R18, R11, P4, CTRL_ALU(1)
    S_SEL_R             R21, R19, R21, P4, CTRL_ALU(4)
    S_SHF_R_U32_I       R18, R11, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R21, 8,  CTRL_ALU(4)
    S_SEL_R             R11, R18, R11, P5, CTRL_ALU(1)
    S_SEL_R             R21, R19, R21, P5, CTRL_ALU(4)
    S_LOP3_I            R11, R11, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R21, RZ,  28, R21, CTRL_ALU(4)
    S_LOP3_3I           R11, R21, 48, R11, LOP3_AB_OR_C, CTRL_ALU(4)
    S_LOP3_I            R11, R11, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R11, R11, Q22_F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R11, CTRL_ALU(6)
    S_FMUL_I            R20, R20, Q22_F32_256, CTRL_ALU(6)
    S_F2F_F16_F32       R25, R20, CTRL_WR(2, 4)
    S_STS_U16           R45, (0x1000 + %1 * 128), R25, CTRL_RD_WAIT(5, 4, 2), PRED_P0
    %if %2 == 1
        S_IMAD_WIDE_U32_R R6, R40, R38, R6, CTRL_WAIT(32, 6)
    %endif
%endmacro

align 256
k_repack_iq4_xs_rd32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm (0..M/32-1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)       ; sb (0..n_sb-1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_rd32_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_raw_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; n_sb
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)              ; M / 32
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(6)             ; warp_id (0..7)
    ; src_r0 = src_raw_va + ((bm*32 + warp_id)*n_sb + sb)*136; row8_stride = 8*n_sb*136
    S_IMAD_I            R14, R1, 32, R42, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R8, R3, CTRL_ALU(1)
    S_IMAD_I            R38, R8, 1088, RZ, CTRL_ALU(1)      ; 8 * 136 = 1088!
    S_MOV_I             R40, 1, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6,  R14, 136, R6, CTRL_ALU(1)
    ; SMEM Phase-1 bases: R44 = warp_id*128 + lane*4, R45 = warp_id*16 + sub*2
    S_SHF_R_U32_I       R36, R2, 2, CTRL_ALU(1)             ; sub = lane >> 2
    S_LOP3_I            R37, R2, 3, LOP3_AND, CTRL_ALU(1)   ; gl = lane & 3
    S_SHF_R_U32_2R      R44, RZ, 30, R2, CTRL_ALU(6)        ; lane * 4
    S_IMAD_I            R44, R42, 128, R44, CTRL_ALU(1)
    S_SHF_R_U32_2R      R45, RZ, 31, R36, CTRL_ALU(6)       ; sub * 2
    S_IMAD_I            R45, R42, 16, R45, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R37, 0, CTRL_ALU(1)
    S_LOP3_I            R18, R37, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R19, R37, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R20, R36, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R36, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R36, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R18, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R21, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R19, RZ, 29, R19, CTRL_ALU(6)
    S_IMAD_I            R39, R36, 16, R19, CTRL_ALU(6)
    S_IADD3_I           R39, R39, 8, RZ, CTRL_YLD(13)

    Q22_RP_IQ4XS_SMEM_ROW 0, 1
    Q22_RP_IQ4XS_SMEM_ROW 1, 1
    Q22_RP_IQ4XS_SMEM_ROW 2, 1
    Q22_RP_IQ4XS_SMEM_ROW 3, 0

    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Phase 2: warp_id = sub (0..7), lane = row_loc = w_row(lane) -> coalesced STG.128 + STG.U16!
    Q22_CALC_WROW       R14, R2, R18, R19, R20
    S_SHF_R_U32_2R      R15, RZ, 28, R42, CTRL_ALU(1)       ; sub * 16
    S_SHF_R_U32_2R      R16, RZ, 31, R42, CTRL_ALU(6)       ; sub * 2
    S_IMAD_I            R15, R14, 128, R15, CTRL_ALU(1)     ; row_loc*128 + sub*16
    S_IMAD_I            R16, R14, 16,  R16, CTRL_ALU(6)     ; row_loc*16  + sub*2
    S_LDS_128           R24, R15, 0,      CTRL_WR(0, 1)
    S_LDS_U16           R28, R16, 0x1000, CTRL_WR(0, 1)
    S_IMAD_R            R17, R1,  R8, R3, CTRL_ALU(6)       ; bm*n_sb + sb
    S_IMAD_I            R17, R17, 8,  R42, CTRL_ALU(6)      ; (bm*n_sb + sb)*8 + sub
    S_IMAD_WIDE_U32_I   R4,  R17, 576, R4, CTRL_ALU(6)      ; dst_sub
    S_IMAD_WIDE_U32_I   R10, R2,  16, R4, CTRL_ALU(1)       ; dst_sub + lane*16
    S_IMAD_WIDE_U32_I   R12, R2,  2,  R4, CTRL_ALU(6)       ; dst_sub + lane*2
    S_STG_E_128         R10, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R12, 512, R28, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 2. k_repack_iq4_nl_rd32_sm70 (Raw IQ4_NL 144 B/SB -> IQ4_RD32 576 B/sub)
;    grid = (M_local / 32, n_sb, 1), block = 256, regs = 64, smem = 0x2000
; ============================================================================
%macro Q22_RP_IQ4NL_SMEM_ROW 2
    S_IMAD_WIDE_U32_I   R16, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R41, 1, R6, CTRL_ALU(6)
    S_LDG_E_U16_EF      R10, R16, 0, CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R12, R18, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R13, R18, 2, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R14, R18, 4, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R15, R18, 6, CTRL_WR(1, 2)
    S_PRMT_I            R12, R12, 0x5410, R13, CTRL_WAIT(2, 1)
    S_PRMT_I            R13, R14, 0x5410, R15, CTRL_ALU(4)
    S_SHF_R_U32_I       R20, R12, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R13, 4, CTRL_ALU(4)
    S_SEL_R             R12, R20, R12, P1, CTRL_ALU(1)
    S_SEL_R             R13, R21, R13, P1, CTRL_ALU(4)
    S_LOP3_I            R12, R12, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R20, R12, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R13, 4, CTRL_ALU(4)
    S_LOP3_I            R12, R12, 0x000f000f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x000f000f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R20, R20, 0x00f000f0, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R21, 0x00f000f0, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R12, R12, R20, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R13, R13, R21, LOP3_OR, CTRL_ALU(4)
    S_PRMT_I            R24, R12, 0x6420, R13, CTRL_WAIT(32, 6)
    S_STS               R44, (%1 * 1024), R24, CTRL_RD(5, 1)
    S_F16_TO_F32_H0     R22, R10, CTRL_WAIT(1, 9)
    S_FMUL_I            R22, R22, Q22_F32_256, CTRL_ALU(6)
    S_F2F_F16_F32       R25, R22, CTRL_WR(2, 4)
    S_STS_U16           R45, (0x1000 + %1 * 128), R25, CTRL_RD_WAIT(5, 4, 2), PRED_P0
    %if %2 == 1
        S_IMAD_WIDE_U32_R R6, R40, R38, R6, CTRL_WAIT(32, 6)
    %endif
%endmacro

align 256
k_repack_iq4_nl_rd32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 32, R42, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R8, R3, CTRL_ALU(1)
    S_IMAD_I            R38, R8, 1152, RZ, CTRL_ALU(1)      ; 8 * 144 = 1152!
    S_MOV_I             R40, 1, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6,  R14, 144, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R2, 2, CTRL_ALU(1)
    S_LOP3_I            R37, R2, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R44, RZ, 30, R2, CTRL_ALU(6)
    S_IMAD_I            R44, R42, 128, R44, CTRL_ALU(1)
    S_SHF_R_U32_2R      R45, RZ, 31, R36, CTRL_ALU(6)
    S_IMAD_I            R45, R42, 16, R45, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R37, 0, CTRL_ALU(1)
    S_LOP3_I            R18, R37, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R19, R37, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R18, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R19, RZ, 29, R19, CTRL_ALU(4)
    S_IMAD_I            R39, R36, 18, RZ, CTRL_ALU(6)
    S_IADD3_R           R41, R39, R19, RZ, CTRL_ALU(4)
    S_IADD3_I           R41, R41, 2, RZ, CTRL_YLD(13)

    Q22_RP_IQ4NL_SMEM_ROW 0, 1
    Q22_RP_IQ4NL_SMEM_ROW 1, 1
    Q22_RP_IQ4NL_SMEM_ROW 2, 1
    Q22_RP_IQ4NL_SMEM_ROW 3, 0

    S_BAR_SYNC          CTRL_WAIT(32, 6)

    Q22_CALC_WROW       R14, R2, R18, R19, R20
    S_SHF_R_U32_2R      R15, RZ, 28, R42, CTRL_ALU(1)
    S_SHF_R_U32_2R      R16, RZ, 31, R42, CTRL_ALU(6)
    S_IMAD_I            R15, R14, 128, R15, CTRL_ALU(1)
    S_IMAD_I            R16, R14, 16,  R16, CTRL_ALU(6)
    S_LDS_128           R24, R15, 0,      CTRL_WR(0, 1)
    S_LDS_U16           R28, R16, 0x1000, CTRL_WR(0, 1)
    S_IMAD_R            R17, R1,  R8, R3, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R17, 576, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  2,  R4, CTRL_ALU(6)
    S_STG_E_128         R10, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R12, 512, R28, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3. k_gemv_bn8_hmma_iq4_rd32_sm70 (ZERO W-SMEM, Dual-Zero PRMT LUT, 1 BAR/SB!)
;    grid = (M/32, split_k, 1), block = 256, regs = 64 (max<=R59), smem = 0x2400
; ============================================================================
align 256
k_gemv_bn8_hmma_iq4_rd32_sm70:
    Q22_BN8_RD32_SETUP_8W iq4r, 576
    S_MOV_I             R46, Q22_F16X2_POS4, CTRL_ALU(1)
    S_MOV_I             R47, Q22_F16X2_NEG4P5, CTRL_ALU(1)
    S_MOV_I             R50, Q22_IQ4_LN0, CTRL_ALU(1)
    S_MOV_I             R51, Q22_IQ4_LN1, CTRL_ALU(1)
    S_MOV_I             R52, Q22_IQ4_LP0, CTRL_ALU(1)
    S_MOV_I             R59, Q22_IQ4_LP1, CTRL_ALU(1)
    ; Rolling ptrs: R40:41 = w_sub + lane*16 (qs), R44:45 = w_sub + 512 + lane*2 (sc)
    Q22_CALC_SLOT       R28, R58, R25, R26, R27
    S_SHF_R_U32_2R      R26, RZ, 31, R28, CTRL_ALU(4)       ; slot * 2
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(6)      ; 512 + slot*2
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)      ; w_sc_ptr
    S_IMAD_WIDE_U32_I   R40, R28, 16, R40, CTRL_ALU(6)      ; w_qs_ptr

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .iq4r_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (R8..R11 qs, R12 sc, bar 3) + X (R16..R19, bar 4)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.iq4r_klp:
    ; 1. Store X -> double-buffered SMEM[R48] & ONE BAR.SYNC per SB!
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1) ; flip X store buf (after B5 wait!)
    S_LOP3_I            R13, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R24, R49, 32, LOP3_XOR, CTRL_ALU(1)

    ; 2. Wait W (bar 3 = 8), snapshot R8..R12 -> R36..R39 + R14(sc256_h2), issue NEXT SB W!
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)          ; X chunk 0 (bar 0)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)   ; sc256_h2 (shared across all 4 chunks!)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 4608, R40, CTRL_ALU(1)    ; 8 * 576 = 4608!
    S_IMAD_WIDE_U32_I   R44, R55, 4608, R44, CTRL_YLD(12)   ; P6 >= 13c!
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R12, R44, 0, CTRL_WR(3, 1), PRED_P6

    ; --- Chunk 0 (X in R16..19 bar 0; prefetch X chunk 1 -> R20..23 bar 2) ---
    S_LDS_128           R20, R13, 0, CTRL_WR(2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R36, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 1 (X in R20..23 bar 2; prefetch X chunk 2 -> R16..19 bar 0) ---
    S_LDS_128           R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R37, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R13, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 2 (X in R16..19 bar 0; prefetch X chunk 3 -> R20..23 bar 2) ---
    S_LDS_128           R20, R13, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R38, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 3 (X in R20..23 bar 2; flip X load buf R49 ^= 0x1000!) ---
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R39, R14, 2, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .iq4r_klp, PRED_P6, CTRL_WAIT(2, 5)

.iq4r_ep:
    S_BAR_SYNC          CTRL_WAIT(26, 6)                    ; sync before reusing SMEM[0..0x23FF]!
    Q21_BN8_8W_KRED_EPILOGUE iq4r

; ============================================================================
%macro Q22_DQ_CALC_SWZ_ST_BASES 0
    ; Zero-bank-conflict XOR swizzle: swz3(w_row_slot(lane)) == (r&3)|((r&8)>>1) == lane&7!
    ; All four 8-lane STS.128 groups hit all 8 SMEM bank-quads (0..7) -> 0 extra conflicts!
    Q22_CALC_WROW       R20, R2, R21, R22, R23
    S_LOP3_I            R22, R2, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R21, RZ, 26, R42, CTRL_ALU(3)       ; sub * 64 (R22 gap = 4c!)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(6)       ; (lane & 7) * 16
    S_LOP3_R            R21, R21, R22, LOP3_XOR, CTRL_ALU(6); ((sub*4) ^ (lane&7)) * 16
    S_IMAD_I            R44, R20, 512, R21, CTRL_ALU(6)     ; chunk 0 base
    S_LOP3_I            R45, R44, 16, LOP3_XOR, CTRL_ALU(1) ; chunk 1 base
    S_LOP3_I            R48, R44, 32, LOP3_XOR, CTRL_ALU(1) ; chunk 2 base
    S_LOP3_I            R49, R44, 48, LOP3_XOR, CTRL_ALU(4) ; chunk 3 base
%endmacro

%macro Q22_DQ_RD32_PHASE2_STG 0
    ; Zero-bank-conflict XOR-deswizzled + 2-way pipelined LDS.128 / STG.E.128!
    ; swz3(w + r*8) == (w & 3) | ((r & 1) << 2) -> R45 (r=0,2), R46 = R45 ^ 64 (r=1,3)!
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R20, R42, 3, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R20, R2, R20, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R45, RZ, 28, R20, CTRL_ALU(6)
    S_IMAD_I            R45, R42, 512, R45, CTRL_ALU(6)
    S_LOP3_I            R46, R45, 64, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R16, R1, 32, R42, CTRL_ALU(6)
    S_IMAD_R            R16, R16, R8, R3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R43, RZ, 20, R8,  CTRL_ALU(1)
    S_MOV_I             R48, 1, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R4,  R16, 512, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R2,  16,  R4, CTRL_ALU(6)
    S_LDS_128           R32, R45, 0,    CTRL_WR(0, 1)
    S_LDS_128           R36, R46, 4096, CTRL_WR(1, 1)
    S_IMAD_WIDE_U32_R   R20, R48, R43, R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R22, R48, R43, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R24, R48, R43, R22, CTRL_ALU(6)
    S_STG_E_128         R4,  0, R32, CTRL_RD_WAIT(4, 1, 1)
    S_STG_E_128         R20, 0, R36, CTRL_RD_WAIT(5, 2, 1)
    S_LDS_128           R32, R45, 8192,  CTRL_WR_WAIT(0, 16, 1)
    S_LDS_128           R36, R46, 12288, CTRL_WR_WAIT(1, 32, 1)
    S_STG_E_128         R22, 0, R32, CTRL_RD_WAIT(4, 1, 1)
    S_STG_E_128         R24, 0, R36, CTRL_RD_WAIT(5, 2, 2)
    S_NOP               CTRL_WAIT(48, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

; 4. k_dq_iq4_rd32_f16_sm70 (Prefill DQ Fallback: IQ4_RD32 -> coalesced STG.128)
;    grid = (M_local / 32, n_sb, 1), block = 256, regs = 64, smem = 0x4000
; ============================================================================
align 256
k_dq_iq4_rd32_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)       ; bm
    S_S2R               R3, SR_CTAID_X, CTRL_WR(2, 1)       ; sb
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)       ; lane
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_rd32_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; n_sb
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)              ; M / 32
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(1)             ; warp_id = sub (0..7)
    S_MOV_I             R46, Q22_F16X2_POS4, CTRL_ALU(1)
    S_MOV_I             R47, Q22_F16X2_NEG4P5, CTRL_ALU(1)
    S_MOV_I             R50, Q22_IQ4_LN0, CTRL_ALU(1)
    S_MOV_I             R51, Q22_IQ4_LN1, CTRL_ALU(1)
    S_MOV_I             R52, Q22_IQ4_LP0, CTRL_ALU(1)
    S_MOV_I             R59, Q22_IQ4_LP1, CTRL_ALU(4)
    ; src_sub = src_rd32_va + ((bm*n_sb + sb)*8 + sub)*576
    S_IMAD_R            R10, R1,  R8, R3, CTRL_ALU(6)
    S_IMAD_I            R10, R10, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R10, 576, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R6, CTRL_ALU(1)       ; qs_ptr
    S_IMAD_WIDE_U32_I   R12, R2,  2,  R6, CTRL_ALU(6)       ; sc_ptr
    S_LDG_E_128_EF      R36, R10, 0,   CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R14, R12, 512, CTRL_WR(0, 1)

    Q22_DQ_CALC_SWZ_ST_BASES
    S_PRMT_I            R14, R14, 0x1010, RZ, CTRL_WAIT(1, 6) ; sc256_h2

    Q22_IQ4_PRMT_UNPACK_TO_R32 R36, R14, 0,  R46, R47, R50, R51, R52, R59
    S_STS_128           R44, 0, R32, CTRL_RD(5, 2)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R37, R14, 32, R46, R47, R50, R51, R52, R59
    S_STS_128           R45, 0, R32, CTRL_RD(5, 2)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R38, R14, 32, R46, R47, R50, R51, R52, R59
    S_STS_128           R48, 0, R32, CTRL_RD(5, 2)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R39, R14, 32, R46, R47, R50, R51, R52, R59
    S_STS_128           R49, 0, R32, CTRL_RD(5, 2)
    Q22_DQ_RD32_PHASE2_STG

; ============================================================================
; Q22d CORE: ZERO-W-SMEM RD32 FOR Q5_K / Q6_K / Q4_K (0 EXTRA VRAM!)
; ============================================================================
%macro Q22_Q5K_RD32_UNPACK_TO_R32 6
    %if %5 == 0
        S_SHF_R_U32_2R  R28, RZ, 27, %4, CTRL_ALU(1)
    %elif %5 == 1
        S_SHF_R_U32_2R  R28, RZ, 31, %4, CTRL_ALU(1)
    %elif %5 == 2
        S_SHF_R_U32_I   R28, %4, 3,  CTRL_ALU(1)
    %else
        S_SHF_R_U32_I   R28, %4, 7,  CTRL_ALU(1)
    %endif
    S_LOP3_3I           R32, %1, 0x03e003e0, R56, LOP3_AB_OR_C, CTRL_WAIT(%6, 1)
    S_SHF_R_U32_2R      R33, RZ, 27, %1, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, %1, 5,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, %1, 6,  CTRL_ALU(1)
    S_LOP3_3I           R28, R28, 0x01e001e0, R56, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x03e003e0, R56, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x03e003e0, R56, LOP3_AB_OR_C, CTRL_ALU(2)
    S_LOP3_3I           R35, R35, 0x02000200, R28, LOP3_AB_OR_C, CTRL_ALU(3)
    S_HADD2_R           R32, R32, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, R60, CTRL_ALU(6)
    S_HFMA2_R           R32, R32, %2, %3, (CTRL_ALU(1) | Q22_REUSE_BC)
    S_HFMA2_R           R33, R33, %2, %3, (CTRL_ALU(1) | Q22_REUSE_BC)
    S_HFMA2_R           R34, R34, %2, %3, (CTRL_ALU(1) | Q22_REUSE_BC)
    S_HFMA2_R           R35, R35, %2, %3, CTRL_ALU(9)
%endmacro

%macro Q22_Q6K_RD32_UNPACK_TO_R32 5
    %if %3 == 1
        S_SHF_R_U32_I   R30, %2, 16, CTRL_ALU(1)
        %define _q22_q6s R30
    %else
        %define _q22_q6s %2
    %endif
    S_LOP3_3I           R32, %1, 0x03f003f0, R56, LOP3_AB_OR_C, CTRL_WAIT(%5, 1)
    S_SHF_R_U32_I       R33, %1, 6,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R34, RZ, 28, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R28, RZ, 24, _q22_q6s, CTRL_ALU(1)
    S_SHF_R_U32_2R      R29, RZ, 10, _q22_q6s, CTRL_ALU(1)
    S_SHF_R_U32_2R      R35, RZ, 22, _q22_q6s, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x03f003f0, R56, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x00f000f0, R56, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R30, _q22_q6s, 0x000003f0, R56, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R34, R28, 0x00000300, R34, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R35, 0x03f00000, R30, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R34, R29, 0x03000000, R34, LOP3_AB_OR_C, CTRL_ALU(4)
    S_HADD2_R           R32, R32, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, R60, CTRL_ALU(6)
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(9)
    %undef _q22_q6s
%endmacro

%macro Q22_Q4K_RD32_UNPACK_TO_R32 4
    S_SHF_R_U32_2R      R32, RZ, 26, %1, CTRL_WAIT(%4, 1)
    S_SHF_R_U32_2R      R33, RZ, 30, %1, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, %1, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, %1, 6,  CTRL_ALU(1)
    S_LOP3_3I           R32, R32, 0x03c003c0, R56, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x03c003c0, R56, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x03c003c0, R56, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R35, 0x03c003c0, R56, LOP3_AB_OR_C, CTRL_ALU(3)
    S_HADD2_R           R32, R32, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, R60, CTRL_ALU(6)
    S_HFMA2_R           R32, R32, %2, %3, (CTRL_ALU(1) | Q22_REUSE_BC)
    S_HFMA2_R           R33, R33, %2, %3, (CTRL_ALU(1) | Q22_REUSE_BC)
    S_HFMA2_R           R34, R34, %2, %3, (CTRL_ALU(1) | Q22_REUSE_BC)
    S_HFMA2_R           R35, R35, %2, %3, CTRL_ALU(9)
%endmacro



; 5. k_repack_q5k_rd32_sm70
%macro Q22_RP_Q5K_SMEM_ROW 2
    S_IMAD_WIDE_U32_I   R14, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R41, 1, R6, CTRL_ALU(6)
    S_LDG_E_64_EF       R10, R14, 0, CTRL_WR(0, 1)
    S_LDG_E_64_EF       R12, R20, 0, CTRL_WR(0, 1)
    S_LDG_E_128_EF      R16, R6,  0, CTRL_WR(1, 2)
    S_SHF_R_U32_I       R29, R10, 4, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R30, R11, 4, CTRL_ALU(1)
    S_SHF_L_U32_R       R12, R12, R48, RZ, CTRL_ALU(1)
    S_SHF_L_U32_R       R13, R13, R48, RZ, CTRL_ALU(4)
    S_SEL_R             R10, R29, R10, P1, CTRL_ALU(1)
    S_SEL_R             R11, R30, R11, P1, CTRL_ALU(1)
    S_LOP3_I            R12, R12, 0x80808080, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x80808080, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R10, R10, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R12, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R13, R13, 3, CTRL_ALU(4)
    S_LOP3_R            R10, R10, R12, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R11, R11, R13, LOP3_OR, CTRL_ALU(4)
    S_PRMT_I            R20, R10, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R10, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R11, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R11, 0x4342, RZ, CTRL_ALU(4)
    S_SHF_R_U32_2R      R20, RZ, 27, R20, CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 22, R22, CTRL_ALU(1)
    S_LOP3_I            R28, R23, 0x00100010, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R23, 0x000f000f, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R24, R20, R21, LOP3_OR, CTRL_WAIT(32, 1)
    S_SHF_R_U32_2R      R28, RZ, 21, R28, CTRL_ALU(1)
    S_SHF_L_U32_R       R25, R25, R49, RZ, CTRL_ALU(4)
    S_LOP3_R            R24, R24, R22, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R24, R24, R28, LOP3_OR, CTRL_ALU(6)
    S_STS               R44, (%1 * 1024), R24, CTRL_RD(5, 2)
    S_SHFL_BFLY         R28, R25, 1, CTRL_WR(0, 4)
    S_LOP3_R            R25, R25, R28, LOP3_OR, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R28, R25, 2, CTRL_WR(0, 4)
    S_LOP3_R            R25, R25, R28, LOP3_OR, CTRL_WAIT(1, 4)
    S_NOP               CTRL_WAIT(34, 1)
    Q21_REPACK_Q45K_HDR_TO_R24 Q21_F32_32, Q21_F32_16
    S_STS_64            R45, (0x1000 + %1 * 512), R24, CTRL_RD(5, 2), PRED_P0
    %if %2 == 1
        S_IMAD_WIDE_U32_R R6, R40, R38, R6, CTRL_WAIT(32, 6)
    %endif
%endmacro

align 256
k_repack_q5k_rd32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R43, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 32, R42, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R8, R43, CTRL_ALU(1)
    S_IMAD_I            R38, R8, 1408, RZ, CTRL_ALU(1)
    S_MOV_I             R40, 1, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6,  R14, 176, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R3,  R2, 2, CTRL_ALU(1)
    S_LOP3_I            R46, R2, 3, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      R44, RZ, 30, R2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R45, RZ, 29, R3, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R3, 1, CTRL_ALU(1)
    S_LOP3_I            R28, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R46, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R49, RZ, 30, R46, CTRL_ALU(1)
    S_SHF_R_U32_2R      R29, RZ, 29, R46, CTRL_ALU(1)
    S_MOV_I             R30, 7, CTRL_ALU(2)
    S_IMAD_I            R44, R42, 128, R44, CTRL_ALU(1)
    S_IMAD_I            R45, R42, 64,  R45, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R31, RZ, 27, R47, CTRL_ALU(1)
    S_ISUB_R            R48, R30, R3, CTRL_ALU(4)
    S_IADD3_R           R39, R31, R29, RZ, CTRL_ALU(1)
    S_IADD3_I           R41, R29, 16, RZ, CTRL_ALU(4)
    S_IADD3_I           R39, R39, 48, RZ, CTRL_YLD(13)
    Q22_RP_Q5K_SMEM_ROW 0, 1
    Q22_RP_Q5K_SMEM_ROW 1, 1
    Q22_RP_Q5K_SMEM_ROW 2, 1
    Q22_RP_Q5K_SMEM_ROW 3, 0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q22_CALC_WROW       R14, R2, R18, R19, R20
    S_SHF_R_U32_2R      R15, RZ, 28, R42, CTRL_ALU(1)
    S_SHF_R_U32_2R      R16, RZ, 29, R42, CTRL_ALU(6)
    S_IMAD_I            R15, R14, 128, R15, CTRL_ALU(1)
    S_IMAD_I            R16, R14, 64,  R16, CTRL_ALU(6)
    S_LDS_128           R24, R15, 0,      CTRL_WR(0, 1)
    S_LDS_64            R28, R16, 0x1000, CTRL_WR(0, 1)
    S_IMAD_R            R17, R1,  R8, R43, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R17, 768, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  8,  R4, CTRL_ALU(6)
    S_STG_E_128         R10, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_64          R12, 512, R28, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; 6. k_repack_q6k_rd32_sm70 (Raw Q6_K 210 B/SB -> Q6K_RD32 896 B/sub)
%macro Q22_RP_Q6K_SMEM_ROW 2
    S_IMAD_WIDE_U32_I   R30, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R41, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R47, 1, R6, CTRL_ALU(6)
    S_LDG_E_U16_EF      R10, R30, 0, CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R11, R30, 2, CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R12, R30, 4, CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R13, R30, 6, CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R14, R32, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R15, R32, 2, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R16, R32, 4, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R17, R32, 6, CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R18, R34, 0, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R19, R6, 208, CTRL_WR(2, 2)
    S_PRMT_I            R10, R10, 0x5410, R11, CTRL_WAIT(1, 1)
    S_PRMT_I            R11, R12, 0x5410, R13, CTRL_ALU(1)
    S_PRMT_I            R12, R14, 0x5410, R15, CTRL_WAIT(2, 1)
    S_PRMT_I            R13, R16, 0x5410, R17, CTRL_ALU(4)
    S_SHF_R_U32_I       R29, R10, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R11, 4, CTRL_ALU(1)
    S_SHF_L_U32_R       R12, R12, R48, RZ, CTRL_ALU(1)
    S_SHF_L_U32_R       R13, R13, R48, RZ, CTRL_ALU(4)
    S_SEL_R             R10, R29, R10, P1, CTRL_ALU(1)
    S_SEL_R             R11, R36, R11, P1, CTRL_ALU(1)
    S_LOP3_I            R12, R12, 0xc0c0c0c0, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0xc0c0c0c0, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R10, R10, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R12, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R13, R13, 2, CTRL_ALU(4)
    S_LOP3_R            R10, R10, R12, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R11, R11, R13, LOP3_OR, CTRL_ALU(4)
    S_PRMT_I            R20, R10, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R10, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R11, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R11, 0x4342, RZ, CTRL_ALU(4)
    S_SHF_R_U32_2R      R20, RZ, 28, R20, CTRL_ALU(1)
    S_SHF_R_U32_2R      R21, RZ, 22, R21, CTRL_ALU(1)
    S_LOP3_I            R28, R22, 0x000f000f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R22, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R22, 18, CTRL_ALU(1)
    S_SHF_R_U32_2R      R37, RZ, 28, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R23, 6,  CTRL_ALU(1)
    S_LOP3_R            R24, R20, R21, LOP3_OR, CTRL_WAIT(32, 1)
    S_LOP3_I            R29, R29, 3,      LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 12,     LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 0x03f0, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 0xfc00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R24, R24, R28, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R25, R29, R36, LOP3_OR, CTRL_ALU(2)
    S_LOP3_R            R37, R37, R23, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R25, R25, R37, LOP3_OR, CTRL_ALU(6)
    S_STS               R44, (%1 * 1024), R24, CTRL_RD(5, 1)
    S_STS_U16           R45, (0x1000 + %1 * 512), R25, CTRL_RD(5, 1)
    S_F16_TO_F32_H0     R20, R19, CTRL_WAIT(4, 1)
    S_LOP3_I            R21, R18, 0xff, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R21, R21, 0x80, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_I            R21, R21, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R21, R21, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R21, CTRL_ALU(6)
    S_FMUL_I            R20, R20, Q21_F32_64, CTRL_ALU(6)
    S_F2F_F16_F32       R20, R20, CTRL_WR(3, 4)
    S_STS_U16           R46, (0x1800 + %1 * 256), R20, CTRL_RD_WAIT(5, 8, 2), PRED_P0
    %if %2 == 1
        S_IMAD_WIDE_U32_R R6, R40, R38, R6, CTRL_WAIT(32, 6)
    %endif
%endmacro

align 256
k_repack_q6k_rd32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R43, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 32, R42, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R8, R43, CTRL_ALU(1)
    S_IMAD_I            R38, R8, 1680, RZ, CTRL_ALU(1)
    S_MOV_I             R40, 1, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6,  R14, 210, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R2, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R2, 2, CTRL_ALU(1)
    S_LOP3_I            R28, R2, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R3,  R2, 1, CTRL_ALU(1)
    S_LOP3_I            R29, R2, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R44, RZ, 30, R2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R45, RZ, 31, R2, CTRL_ALU(4)
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R28, RZ, 29, R28, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R29, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R46, RZ, 31, R3, CTRL_ALU(1)
    S_IMAD_I            R44, R42, 128, R44, CTRL_ALU(1)
    S_IMAD_I            R45, R42, 64,  R45, CTRL_ALU(4)
    S_IMAD_I            R46, R42, 32,  R46, CTRL_ALU(1)
    S_LOP3_I            R30, R27, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R27, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R32, RZ, 26, R26, CTRL_ALU(1)
    S_SHF_R_U32_2R      R33, RZ, 27, R26, CTRL_ALU(1)
    S_SHF_R_U32_2R      R48, RZ, 31, R27, CTRL_ALU(1)
    S_MOV_I             R29, 6, CTRL_ALU(4)
    S_SHF_R_U32_2R      R30, RZ, 27, R30, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R31, 0, CTRL_ALU(1)
    S_ISUB_R            R48, R29, R48, CTRL_ALU(4)
    S_IADD3_R           R39, R32, R30, RZ, CTRL_ALU(1)
    S_IADD3_R           R41, R33, R28, RZ, CTRL_ALU(1)
    S_IADD3_I           R47, R3,  192, RZ, CTRL_ALU(4)
    S_IADD3_R           R39, R39, R28, RZ, CTRL_ALU(1)
    S_IADD3_I           R41, R41, 128, RZ, CTRL_YLD(13)
    Q22_RP_Q6K_SMEM_ROW 0, 1
    Q22_RP_Q6K_SMEM_ROW 1, 1
    Q22_RP_Q6K_SMEM_ROW 2, 1
    Q22_RP_Q6K_SMEM_ROW 3, 0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q22_CALC_WROW       R14, R2, R18, R19, R20
    S_SHF_R_U32_2R      R15, RZ, 28, R42, CTRL_ALU(1)
    S_SHF_R_U32_2R      R16, RZ, 29, R42, CTRL_ALU(1)
    S_SHF_R_U32_2R      R17, RZ, 30, R42, CTRL_ALU(6)
    S_IMAD_I            R15, R14, 128, R15, CTRL_ALU(1)
    S_IMAD_I            R16, R14, 64,  R16, CTRL_ALU(1)
    S_IMAD_I            R17, R14, 32,  R17, CTRL_ALU(6)
    S_LDS_128           R24, R15, 0,      CTRL_WR(0, 1)
    S_LDS_64            R28, R16, 0x1000, CTRL_WR(0, 1)
    S_LDS               R30, R17, 0x1800, CTRL_WR(0, 1)
    S_IMAD_R            R21, R1,  R8, R43, CTRL_ALU(6)
    S_IMAD_I            R21, R21, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R21, 896, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  8,  R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R2,  4,  R4, CTRL_ALU(6)
    S_STG_E_128         R10, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_64          R12, 512, R28, CTRL_RD(5, 1)
    S_STG_E             R18, 768, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; 7. k_repack_q4k_rd32_sm70 (Raw Q4_K 144 B/SB -> Q4K_RD32 640 B/sub)
%macro Q22_RP_Q4K_SMEM_ROW 2
    S_IMAD_WIDE_U32_I   R14, R39, 1, R6, CTRL_ALU(6)
    S_LDG_E_64_EF       R10, R14, 0, CTRL_WR(0, 1)
    S_LDG_E_128_EF      R16, R6,  0, CTRL_WR(1, 2)
    S_SHF_R_U32_I       R29, R10, 4, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R30, R11, 4, CTRL_ALU(4)
    S_SEL_R             R10, R29, R10, P1, CTRL_ALU(1)
    S_SEL_R             R11, R30, R11, P1, CTRL_ALU(4)
    S_LOP3_I            R10, R10, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(4)
    S_PRMT_I            R20, R10, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R21, R10, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R22, R11, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R23, R11, 0x4342, RZ, CTRL_ALU(4)
    S_SHF_R_U32_2R      R21, RZ, 28, R21, CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 24, R22, CTRL_ALU(1)
    S_SHF_R_U32_2R      R23, RZ, 20, R23, CTRL_ALU(4)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R22, R22, R23, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R24, R20, R22, LOP3_OR, CTRL_WAIT(32, 6)
    S_STS               R44, (%1 * 1024), R24, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(34, 1)
    Q21_REPACK_Q45K_HDR_TO_R24 Q21_F32_16, Q21_F32_8
    S_STS               R45, (0x1000 + %1 * 256), R24, CTRL_RD(5, 2), PRED_P0
    %if %2 == 1
        S_IMAD_WIDE_U32_R R6, R40, R38, R6, CTRL_WAIT(32, 6)
    %endif
%endmacro

align 256
k_repack_q4k_rd32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R43, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 32, R42, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R8, R43, CTRL_ALU(1)
    S_IMAD_I            R38, R8, 1152, RZ, CTRL_ALU(1)
    S_MOV_I             R40, 1, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6,  R14, 144, R6, CTRL_ALU(1)
    S_SHF_R_U32_I       R3,  R2, 2, CTRL_ALU(1)
    S_LOP3_I            R46, R2, 3, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      R44, RZ, 30, R2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R45, RZ, 30, R3, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R3, 1, CTRL_ALU(1)
    S_LOP3_I            R28, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R46, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R29, RZ, 29, R46, CTRL_ALU(4)
    S_IMAD_I            R44, R42, 128, R44, CTRL_ALU(1)
    S_IMAD_I            R45, R42, 32,  R45, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R31, RZ, 27, R47, CTRL_ALU(4)
    S_IADD3_R           R39, R31, R29, RZ, CTRL_ALU(4)
    S_IADD3_I           R39, R39, 16, RZ, CTRL_YLD(13)
    Q22_RP_Q4K_SMEM_ROW 0, 1
    Q22_RP_Q4K_SMEM_ROW 1, 1
    Q22_RP_Q4K_SMEM_ROW 2, 1
    Q22_RP_Q4K_SMEM_ROW 3, 0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q22_CALC_WROW       R14, R2, R18, R19, R20
    S_SHF_R_U32_2R      R15, RZ, 28, R42, CTRL_ALU(1)
    S_SHF_R_U32_2R      R16, RZ, 30, R42, CTRL_ALU(6)
    S_IMAD_I            R15, R14, 128, R15, CTRL_ALU(1)
    S_IMAD_I            R16, R14, 32,  R16, CTRL_ALU(6)
    S_LDS_128           R24, R15, 0,      CTRL_WR(0, 1)
    S_LDS               R28, R16, 0x1000, CTRL_WR(0, 1)
    S_IMAD_R            R17, R1,  R8, R43, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R17, 640, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  4,  R4, CTRL_ALU(6)
    S_STG_E_128         R10, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E             R12, 512, R28, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; 8. k_gemv_bn8_hmma_q5k_rd32_sm70 (ZERO W-SMEM, 1 BAR/SB, 17 inst/chunk!)
align 256
k_gemv_bn8_hmma_q5k_rd32_sm70:
    Q22_BN8_RD32_SETUP_8W q5r, 768
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)
    Q22_CALC_SLOT       R28, R58, R25, R26, R27
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(4)
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R28, 16, R40, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q5r_ep, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.q5r_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R12, 0x3232, RZ, CTRL_ALU(1)
    S_MOV_R             R59, R13, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 6144, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 6144, R44, CTRL_YLD(12)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R36, R14, R15, R59, 0, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R37, R14, R15, R59, 1, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R38, R14, R15, R59, 2, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R39, R14, R15, R59, 3, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .q5r_klp, PRED_P6, CTRL_WAIT(2, 5)
.q5r_ep:
    S_BAR_SYNC          CTRL_WAIT(26, 6)
    Q21_BN8_8W_KRED_EPILOGUE q5r

; 9. k_gemv_bn8_hmma_q6k_rd32_sm70 (ZERO W-SMEM, 1 BAR/SB, 20 inst/chunk!)
align 256
k_gemv_bn8_hmma_q6k_rd32_sm70:
    Q22_BN8_RD32_SETUP_8W q6r, 896
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)
    Q22_CALC_SLOT       R28, R58, R25, R26, R27
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 30, R28, CTRL_ALU(4)
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 768, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R27, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R28, 16, R40, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q6r_ep, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_EF          R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.q6r_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R59, R12, CTRL_ALU(1)
    S_MOV_R             R61, R13, CTRL_ALU(1)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R50, 0x3232, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 7168, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 7168, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 7168, R46, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R50, R46, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R36, R59, 0, R14, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R37, R59, 1, R14, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R38, R61, 0, R15, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R39, R61, 1, R15, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .q6r_klp, PRED_P6, CTRL_WAIT(2, 5)
.q6r_ep:
    S_BAR_SYNC          CTRL_WAIT(26, 6)
    Q21_BN8_8W_KRED_EPILOGUE q6r

; 10. k_gemv_bn8_hmma_q4k_rd32_sm70 (ZERO W-SMEM, 1 BAR/SB, 16 inst/chunk!)
align 256
k_gemv_bn8_hmma_q4k_rd32_sm70:
    Q22_BN8_RD32_SETUP_8W q4r, 640
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)
    Q22_CALC_SLOT       R28, R58, R25, R26, R27
    S_SHF_R_U32_2R      R26, RZ, 30, R28, CTRL_ALU(4)
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R28, 16, R40, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q4r_ep, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_EF          R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.q4r_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R12, 0x3232, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 5120, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 5120, R44, CTRL_YLD(12)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q4K_RD32_UNPACK_TO_R32 R36, R14, R15, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q4K_RD32_UNPACK_TO_R32 R37, R14, R15, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q4K_RD32_UNPACK_TO_R32 R38, R14, R15, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_Q4K_RD32_UNPACK_TO_R32 R39, R14, R15, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .q4r_klp, PRED_P6, CTRL_WAIT(2, 5)
.q4r_ep:
    S_BAR_SYNC          CTRL_WAIT(26, 6)
    Q21_BN8_8W_KRED_EPILOGUE q4r

; 11-13. Prefill DQ Fallbacks for Q5K/Q6K/Q4K RD32
align 256
k_dq_q5k_rd32_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_X, CTRL_WR(2, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(1)
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(4)
    S_IMAD_R            R10, R1,  R8, R3, CTRL_ALU(6)
    S_IMAD_I            R10, R10, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R10, 768, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  8,  R6, CTRL_ALU(6)
    S_LDG_E_128_EF      R36, R10, 0,   CTRL_WR(0, 1)
    S_LDG_E_64_EF       R14, R12, 512, CTRL_WR(0, 1)
    Q22_DQ_CALC_SWZ_ST_BASES
    S_PRMT_I            R16, R14, 0x1010, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R17, R14, 0x3232, RZ, CTRL_ALU(6)
    Q22_Q5K_RD32_UNPACK_TO_R32 R36, R16, R17, R15, 0, 0
    S_STS_128           R44, 0,  R32, CTRL_RD(5, 2)
    Q22_Q5K_RD32_UNPACK_TO_R32 R37, R16, R17, R15, 1, 32
    S_STS_128           R45, 0,  R32, CTRL_RD(5, 2)
    Q22_Q5K_RD32_UNPACK_TO_R32 R38, R16, R17, R15, 2, 32
    S_STS_128           R48, 0,  R32, CTRL_RD(5, 2)
    Q22_Q5K_RD32_UNPACK_TO_R32 R39, R16, R17, R15, 3, 32
    S_STS_128           R49, 0,  R32, CTRL_RD(5, 2)
    Q22_DQ_RD32_PHASE2_STG

align 256
k_dq_q6k_rd32_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_X, CTRL_WR(2, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(1)
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(4)
    S_IMAD_R            R10, R1,  R8, R3, CTRL_ALU(6)
    S_IMAD_I            R10, R10, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R10, 896, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  8,  R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R2,  4,  R6, CTRL_ALU(6)
    S_LDG_E_128_EF      R36, R10, 0,   CTRL_WR(0, 1)
    S_LDG_E_64_EF       R14, R12, 512, CTRL_WR(0, 1)
    S_LDG_E_EF          R50, R18, 768, CTRL_WR(0, 1)
    Q22_DQ_CALC_SWZ_ST_BASES
    S_PRMT_I            R16, R50, 0x1010, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R17, R50, 0x3232, RZ, CTRL_ALU(6)
    Q22_Q6K_RD32_UNPACK_TO_R32 R36, R14, 0, R16, 0
    S_STS_128           R44, 0,  R32, CTRL_RD(5, 2)
    Q22_Q6K_RD32_UNPACK_TO_R32 R37, R14, 1, R16, 32
    S_STS_128           R45, 0,  R32, CTRL_RD(5, 2)
    Q22_Q6K_RD32_UNPACK_TO_R32 R38, R15, 0, R17, 32
    S_STS_128           R48, 0,  R32, CTRL_RD(5, 2)
    Q22_Q6K_RD32_UNPACK_TO_R32 R39, R15, 1, R17, 32
    S_STS_128           R49, 0,  R32, CTRL_RD(5, 2)
    Q22_DQ_RD32_PHASE2_STG

align 256
k_dq_q4k_rd32_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_X, CTRL_WR(2, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(1)
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(4)
    S_IMAD_R            R10, R1,  R8, R3, CTRL_ALU(6)
    S_IMAD_I            R10, R10, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R10, 640, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  4,  R6, CTRL_ALU(6)
    S_LDG_E_128_EF      R36, R10, 0,   CTRL_WR(0, 1)
    S_LDG_E_EF          R14, R12, 512, CTRL_WR(0, 1)
    Q22_DQ_CALC_SWZ_ST_BASES
    S_PRMT_I            R16, R14, 0x1010, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R17, R14, 0x3232, RZ, CTRL_ALU(6)
    Q22_Q4K_RD32_UNPACK_TO_R32 R36, R16, R17, 0
    S_STS_128           R44, 0,  R32, CTRL_RD(5, 2)
    Q22_Q4K_RD32_UNPACK_TO_R32 R37, R16, R17, 32
    S_STS_128           R45, 0,  R32, CTRL_RD(5, 2)
    Q22_Q4K_RD32_UNPACK_TO_R32 R38, R16, R17, 32
    S_STS_128           R48, 0,  R32, CTRL_RD(5, 2)
    Q22_Q4K_RD32_UNPACK_TO_R32 R39, R16, R17, 32
    S_STS_128           R49, 0,  R32, CTRL_RD(5, 2)
    Q22_DQ_RD32_PHASE2_STG

; ============================================================================
; 14. k_lmhead_b8_hmma_q6k_rd32_sm70 (Q22b: 8-Warp Zero-W-SMEM Q6K_RD32 LM-Head!)
;     Drop-in cbuf0 ABI to k_lmhead_b8_hmma_planar_q6k_sm70 (x_is_f16 = 1).
;     grid = (grid_x, 1, 1) [320 verify/prefill, 240 draft], block = 256 (8w),
;     regs = 64 (max <= R61), smem = 0x2a00 (4 CTAs/SM @ 64 KB carveout!).
; ============================================================================
align 256
k_lmhead_b8_hmma_q6k_rd32_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; cta_id
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    ; Load B from state_va[+16] (c0[0x180]) or B_imm (c0[0x1a0])
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; M
    S_MOV_C0            R13, 0x198, CTRL_ALU(6)             ; grid_x
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(23, 13) ; wait S2R(0..2) + B(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)        ; B clamped to 1..8

    ; Init persistent SMEM[0x2400..0x28AF]: top16 (-inf/0), best (-inf/0), scalars
    S_ISETP_U32_I       CMP_LT, P1, R57, 128, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R57, 8,   CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R57, 0,   CTRL_ALU(1)
    S_SHF_R_U32_2R      R16, RZ, 30, R57, CTRL_ALU(1)       ; tid * 4
    S_MOV_I             R18, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R20, RZ, 27, R8,  CTRL_ALU(1)       ; row_tile0 = cta_id * 32
    S_SHF_R_U32_2R      R21, RZ, 27, R13, CTRL_ALU(6)       ; row_stride = grid_x * 32
    S_STS               R16, 0x2400, R18, CTRL_RD(5, 1), PRED_P1
    S_STS               R16, 0x2600, R19, CTRL_RD(5, 1), PRED_P1
    S_STS               R16, 0x2860, R18, CTRL_RD(5, 1), PRED_P2
    S_STS               R16, 0x2880, R19, CTRL_RD(5, 1), PRED_P2
    S_STS               RZ,  0x28a0, R20, CTRL_RD(5, 1), PRED_P3 ; row_tile
    S_STS               RZ,  0x28a4, R21, CTRL_RD(5, 1), PRED_P3 ; row_stride
    S_STS               RZ,  0x28a8, R14, CTRL_RD(5, 1), PRED_P3 ; B
    S_STS               RZ,  0x28ac, R12, CTRL_RD(5, 2), PRED_P3 ; M

    ; Precompute R48 (s_x_st buf 0), R49 (pre-swizzled X LDS base buf 0), R55=1, R56=1.0h
    S_SHF_R_U32_I       R17, R57, 5, CTRL_WAIT(32, 1)       ; wait prologue STS bar 5 before reusing R18..21!
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6) ; c32 (0..31)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)            ; chunk64_x
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)  ; c8_x
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(1)

    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1,  CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2,  CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; ========================================================================
    ; Persistent Row-Tile Loop (32 rows per tile, K = 5120 = 20 SBs!)
    ; ========================================================================
.lmr_rowlp:
    S_LDS               R10, RZ, 0x28a0, CTRL_WR(0, 1)      ; row_tile
    S_LDS               R11, RZ, 0x28ac, CTRL_WR(0, 1)      ; M
    S_LDS               R14, RZ, 0x28a8, CTRL_WR(0, 2)      ; B
    S_ISETP_U32_R       CMP_GE, P2, R10, R11, CTRL_WAIT_YLD(1, 13)
    S_BRA               .lmr_final, PRED_P2, CTRL_ALU(5)

    %assign _lmz 0
    %rep 8
        S_MOV_I         _lmz, F32_ZERO, CTRL_ALU(1)
        %assign _lmz (_lmz + 1)
    %endrep
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)
    S_MOV_I             R53, 0,  CTRL_ALU(1)
    S_MOV_I             R54, 20, CTRL_ALU(1)

    ; Recompute P0 = (warp_id < B), x_ptr (R42:43), w_ptrs (R40:41, R44:45, R46:47)
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(1) ; c32 (0..31)
    S_SHF_R_U32_I       R19, R10, 5, CTRL_ALU(4)            ; bm = row_tile >> 5
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)   ; P0 = (tok < B)
    S_SHL_I             R22, R18, 3, CTRL_ALU(1)            ; c32 * 8
    S_IMAD_I            R19, R19, 160, R17, CTRL_ALU(1)     ; bm * 20 * 8 + warp_id
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)             ; w_rd32_va
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(4)
    S_IMAD_I            R21, R17, 5120, R22, CTRL_ALU(1)    ; warp_id*5120 + c32*8
    S_IMAD_WIDE_U32_I   R40, R19, 896, R40, CTRL_ALU(4)     ; w_sub
    S_IMAD_WIDE_U32_I   R42, R21, 2,   R42, CTRL_ALU(1)     ; x_ptr
    Q22_CALC_SLOT       R28, R58, R25, R26, R27
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)       ; slot * 8
    S_SHF_R_U32_2R      R27, RZ, 30, R28, CTRL_ALU(4)       ; slot * 4
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 768, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R27, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R28, 16, R40, CTRL_YLD(12)     ; P0 >= 12c!

    ; Prefetch SB 0 W + X
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_EF          R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.lmr_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R59, R12, CTRL_ALU(1)
    S_MOV_R             R61, R13, CTRL_ALU(1)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R50, 0x3232, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 7168, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 7168, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 7168, R46, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R50, R46, 0, CTRL_WR(3, 1), PRED_P6

    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R36, R59, 0, R14, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R37, R59, 1, R14, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R38, R61, 0, R15, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R39, R61, 1, R15, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .lmr_klp, PRED_P6, CTRL_WAIT(2, 5)

    ; ========================================================================
    ; 8-Warp Single-Pass K-Reduction + Logits / Argmax / Top-16 Update
    ; Preserves R48, R49, R55, R56, R57, R58!
    ; ========================================================================
.lmr_ep:
    S_BAR_SYNC          CTRL_WAIT(26, 6)
    S_SHF_R_U32_I       R34, R57, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(1)
    S_IMAD_I            R15, R34, 1152, RZ, CTRL_ALU(6)
    S_SHL_I             R11, R11, 7, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 256, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 272, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Single-pass: warp w handles b = w (0..7)!
    S_LDS               R59, RZ, 0x28a0, CTRL_WR(0, 1)      ; row_tile
    S_LDS               R60, RZ, 0x28a8, CTRL_WR(0, 1)      ; B
    S_LDS               R54, RZ, 0x28ac, CTRL_WR(0, 2)      ; M
    S_ISETP_U32_R       CMP_GE, P0, R34, R60, CTRL_WAIT_YLD(1, 13)
    S_BRA               .lmr_rownxt, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R27, R34, 7, CTRL_ALU(1)            ; b * 128
    S_SHL_I             R28, R58, 2, CTRL_ALU(6)            ; lane * 4
    S_IADD3_R           R27, R27, R28, RZ, CTRL_ALU(6)
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x0480, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x0900, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x0d80, CTRL_WR(0, 1)
    S_LDS               R35, R27, 0x1200, CTRL_WR(1, 1)
    S_LDS               R36, R27, 0x1680, CTRL_WR(1, 1)
    S_LDS               R37, R27, 0x1b00, CTRL_WR(1, 1)
    S_LDS               R38, R27, 0x1f80, CTRL_WR(1, 2)
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R35, R35, R36, CTRL_WAIT(2, 1)
    S_FADD_R            R37, R37, R38, CTRL_ALU(6)
    S_FADD_R            R30, R30, R32, CTRL_ALU(1)
    S_FADD_R            R35, R35, R37, CTRL_ALU(6)
    S_FADD_R            R30, R30, R35, CTRL_ALU(6)          ; final logit R30!

    S_MOV_C0            R10, 0x188, CTRL_ALU(1)             ; logits_out_va
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; out_pair_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a8, CTRL_ALU(1)             ; top16_val_va
    S_MOV_C0            R15, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R37, 0x194, CTRL_ALU(6)             ; vocab_off
    S_LOP3_R            R40, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R41, R12, R13, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R39, R14, R15, LOP3_OR, CTRL_ALU(1)
    S_IADD3_R           R38, R59, R58, RZ, CTRL_ALU(6)      ; r_glob = row_tile + lane
    S_IADD3_R           R36, R38, R37, RZ, CTRL_ALU(1)      ; global_id
    S_ISETP_U32_R       CMP_LT, P1, R38, R54, CTRL_YLD(13)
    S_SEL_I             R30, R30, F32_NEG_INF, P1, CTRL_ALU(6)

    ; Output A: Optional [B, M] FP32 logits
    S_ISETP_U32_I       CMP_EQ, P0, R40, 0, CTRL_YLD(13)
    S_BRA               .lmr_ep_am, PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R12, R34, R54, R38, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 4, R10, CTRL_ALU(6)
    S_STG_E             R10, 0, R30, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(32, 1)

.lmr_ep_am:
    ; Output B: Optional Verify Argmax update
    S_ISETP_U32_I       CMP_EQ, P0, R41, 0, CTRL_YLD(13)
    S_BRA               .lmr_ep_t16, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R16, R30, CTRL_ALU(1)
    S_MOV_R             R17, R36, CTRL_ALU(6)
    Q19_WARP_ARGMAX     R16, R17, R18, R19, 5
    S_ISETP_U32_I       CMP_NE, P2, R58, 0, CTRL_YLD(13)
    S_BRA               .lmr_ep_t16, PRED_P2, CTRL_ALU(5)
    S_SHL_I             R20, R34, 2, CTRL_ALU(6)
    S_LDS               R21, R20, 0x2860, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P3, R16, R21, CTRL_WAIT_YLD(1, 13)
    S_STS               R20, 0x2860, R16, CTRL_RD(5, 1), PRED_P3
    S_STS               R20, 0x2880, R17, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)

.lmr_ep_t16:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Output C: Optional Draft Top-16 merge
    S_ISETP_U32_I       CMP_EQ, P0, R39, 0, CTRL_YLD(13)
    S_BRA               .lmr_rownxt, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P4, R58, 16, CTRL_YLD(13)
    S_SHL_I             R22, R34, 6, CTRL_ALU(1)
    S_SHL_I             R23, R58, 2, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R23, RZ, CTRL_ALU(6)
    S_MOV_I             R20, Q19_F32_POS_INF, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(6)
    S_LDS               R20, R22, 0x2400, CTRL_WR(0, 1), PRED_P4
    S_LDS               R21, R22, 0x2600, CTRL_WR(1, 4), PRED_P4
    S_NOP               CTRL_WAIT(3, 1)

.lmr_t16_lp:
    S_MOV_R             R24, R20, CTRL_ALU(1)
    S_MOV_R             R25, R58, CTRL_ALU(6)
    Q19_WARP_ARGMIN     R24, R25, R16, R17, 5
    S_SHFL_IDX          R24, R24, 0, CTRL_WR(0, 1)
    S_SHFL_IDX          R25, R25, 0, CTRL_WR(1, 2)
    S_MOV_R             R26, R30, CTRL_WAIT(3, 1)
    S_MOV_R             R27, R58, CTRL_ALU(6)
    Q19_WARP_ARGMAX     R26, R27, R16, R17, 5
    S_SHFL_IDX          R26, R26, 0, CTRL_WR(0, 1)
    S_SHFL_IDX          R27, R27, 0, CTRL_WR(1, 2)
    S_FSETP_R           CMP_GT, P0, R26, R24, CTRL_WAIT_YLD(3, 13)
    S_BRA               .lmr_t16_wb, PRED_NP0, CTRL_ALU(5)
    S_IADD3_R           R28, R59, R27, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P1, R58, R25, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_NE, P2, R58, R27, CTRL_ALU(6)
    S_IADD3_R           R28, R28, R37, RZ, CTRL_ALU(6)
    S_SEL_R             R20, R26, R20, P1, CTRL_ALU(1)
    S_SEL_R             R21, R28, R21, P1, CTRL_ALU(1)
    S_SEL_I             R30, R30, F32_NEG_INF, P2, CTRL_ALU(6)
    S_BRA               .lmr_t16_lp, PRED_PT, CTRL_ALU(5)

.lmr_t16_wb:
    S_STS               R22, 0x2400, R20, CTRL_RD(5, 1), PRED_P4
    S_STS               R22, 0x2600, R21, CTRL_RD(5, 2), PRED_P4
    S_NOP               CTRL_WAIT(32, 1)

.lmr_rownxt:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R57, 0, CTRL_YLD(13)
    S_LDS               R10, RZ, 0x28a0, CTRL_WR(0, 1), PRED_P3
    S_LDS               R11, RZ, 0x28a4, CTRL_WR(0, 2), PRED_P3
    S_IADD3_R           R10, R10, R11, RZ, CTRL_WAIT(1, 6), PRED_P3
    S_STS               RZ, 0x28a0, R10, CTRL_RD(5, 2), PRED_P3
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .lmr_rowlp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Final CTA Writeout: Verify out_pair_va AND/OR Draft top16_val/id_va!
    ; ========================================================================
.lmr_final:
    S_BAR_SYNC          CTRL_ALU(6)
    S_S2R               R59, SR_CTAID_X, CTRL_WR(0, 1)
    S_LDS               R60, RZ, 0x28a8, CTRL_WR(1, 1)      ; B
    S_MOV_C0            R54, 0x198, CTRL_ALU(1)             ; grid_x
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)             ; out_pair_va
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(1)             ; top16_val_va
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1b0, CTRL_ALU(1)             ; top16_id_va
    S_MOV_C0            R15, 0x1b4, CTRL_ALU(6)

    S_LOP3_R            R16, R10, R11, LOP3_OR, CTRL_WAIT(3, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_BRA               .lmr_fin_t16, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P1, R57, R60, CTRL_YLD(13)
    S_BRA               .lmr_fin_t16, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R18, R57, 2, CTRL_ALU(6)
    S_LDS               R20, R18, 0x2860, CTRL_WR(0, 1)
    S_LDS               R21, R18, 0x2880, CTRL_WR(0, 2)
    S_IMAD_R            R19, R57, R54, R59, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R19, 8, R10, CTRL_ALU(6)
    S_STG_E_64          R10, 0, R20, CTRL_RD_WAIT(5, 1, 2)

.lmr_fin_t16:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_LOP3_R            R16, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R17, R57, 4, CTRL_ALU(1)            ; b = tid >> 4 (0..15)
    S_LOP3_I            R18, R57, 15, LOP3_AND, CTRL_ALU(6) ; k = tid & 15
    S_ISETP_U32_R       CMP_GE, P1, R17, R60, CTRL_YLD(13)  ; tid >= B*16 (<=128) exits!
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_LOP3_R            R16, R14, R15, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R16, 0, CTRL_YLD(13)
    S_SHL_I             R19, R57, 2, CTRL_ALU(6)
    S_LDS               R20, R19, 0x2400, CTRL_WR(0, 1)
    S_LDS               R21, R19, 0x2600, CTRL_WR(1, 2)
    S_IMAD_R            R22, R17, R54, R59, CTRL_ALU(6)
    S_IMAD_I            R22, R22, 16,  R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R22, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R22, 4, R14, CTRL_ALU(6)
    S_STG_E             R12, 0, R20, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E             R14, 0, R21, CTRL_RD_WAIT(5, 2, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; Q22c: FUSED FFN_GATE + FFN_UP + SWIGLU SPLIT-LANE BM=16 RD32 KERNELS!
;   grid = (M/16, 1, 1) [544 CTAs = 97.1% wave balance on 80 SMs!], blk = 256,
;   regs = 64 (max <= R61), smem = 0x2400 (64 KB carveout, 4 CTAs/SM!).
;   Lanes (lane & 8) == 0 compute 16 rows of w0; lanes (lane & 8) == 8 compute
;   16 rows of w1 -> exact HMMA.884 bijection r=0..15 (w0), r=16..31 (w1)!
;   Writes FP16(SiLU(gate)*up) directly to out_f16_va (ACT_BUFA_OFF)!
;   ZERO repack change, ZERO intermediate HBM2 traffic, ZERO SwiGLU QMDs!
; ============================================================================

; Shared Split-Lane BM=16 Setup (sets R0..R7=0, R42:43=x_ptr, R48=s_x_st, R49=s_x_ld,
; R53=0, R54=n_sb, R55=1, R57=tid, R58=lane, P0=(tok<B), P5=((lane&8)==0),
; R10=src_lane=((lane&~8)|(half<<3)), R16=(bm*n_sb)*8+warp_id).
%macro Q22_FFN_SWIGLU_SETUP_BASE 1
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; tile_id (0..543)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    %assign _fsz 0
    %rep 8
        S_MOV_I         _fsz, F32_ZERO, CTRL_ALU(1)
        %assign _fsz (_fsz + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)             ; K (5120)
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(23, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)

    S_SHF_R_U32_I       R54, R12, 8, CTRL_ALU(1)            ; n_sb = K / 256
    S_MOV_I             R53, 0, CTRL_ALU(1)                 ; sb = 0
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6) ; c32 (0..31)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)   ; P0 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)            ; chunk64_x
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)  ; c8_x
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)            ; c32 * 8
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)     ; tok*K + c32*8
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(1)       ; x_ptr
    ; s_x_st (R48)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(1)
    ; Pre-swizzled X LDS base (R49)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1,  CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2,  CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)
    ; Zero-hole Split-Lane mapping: P5 = ((lane & 8) == 0),
    ; R10 = src_slot = (half << 4) | ((lane & 16) >> 1) | (lane & 7) -> 100% CONTIGUOUS 0..15 / 16..31!
    S_LOP3_I            R20, R58, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R58, 7,  LOP3_AND, CTRL_ALU(1) ; lane & 7
    S_LOP3_I            R24, R58, 16, LOP3_AND, CTRL_ALU(1) ; lane & 16
    S_LOP3_I            R22, R8,  1,  LOP3_AND, CTRL_ALU(1) ; half (0..1)
    S_SHF_R_U32_I       R23, R8,  1,  CTRL_ALU(4)           ; bm = tile_id >> 1
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)     ; P5 = (lane & 8) == 0 -> w0!
    S_SHF_R_U32_I       R24, R24, 1,  CTRL_ALU(1)           ; (lane & 16) >> 1 (0 or 8)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(1)       ; half << 4 (0 or 16)
    S_IMAD_R            R16, R23, R54, RZ, CTRL_ALU(4)      ; bm * n_sb
    S_LOP3_R            R10, R21, R24, LOP3_OR, CTRL_ALU(4) ; (lane&7) | ((lane&16)>>1) (0..15!)
    S_LOP3_R            R10, R10, R22, LOP3_OR, CTRL_ALU(1) ; src_slot (0..15 or 16..31!)
    S_IMAD_I            R16, R16, 8, R17, CTRL_ALU(6)       ; (bm * n_sb) * 8 + warp_id
%endmacro

; Shared Homogeneous w0/w1 select -> R40:41 = (P5 ? w0_va : w1_va) + R16 * %1
%macro Q22_FFN_SELECT_HOMOG_WPTR 1
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)             ; w0_va
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)             ; w1_va
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(6)
    S_SEL_R             R40, R20, R22, P5, CTRL_ALU(1)
    S_SEL_R             R41, R21, R23, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, %1, R40, CTRL_ALU(6)      ; w_sub_ptr
%endmacro

; Shared 8-Warp K-Reduction + SHFL.BFLY(16) + exact SiLU(gate)*up -> FP16 STG.U16!
%macro Q22_BN8_8W_SWIGLU_EPILOGUE 1
    S_BAR_SYNC          CTRL_WAIT(26, 6)
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(1)
    S_IMAD_I            R15, R17, 1152, RZ, CTRL_ALU(6)
    S_SHL_I             R11, R11, 7, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 256, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 272, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Reload B, M, out_f16_va, swap_gu, tile_id
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)      ; tile_id
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R21, 0x180, CTRL_ALU(1)             ; M (8704)
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)             ; swap_gu
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R20, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R20, 0, CTRL_YLD(13)
    S_LDG_E             R24, R18, 16, CTRL_WR(1, 2), PRED_P1
    S_SHF_R_U32_I       R10, R57, 5, CTRL_WAIT(3, 6)        ; b = warp_id (0..7)
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Sum 8 warp partials -> R30 (lanes 0..15 = w0, lanes 16..31 = w1!)
    S_SHL_I             R27, R10, 7, CTRL_ALU(1)
    S_SHL_I             R28, R58, 2, CTRL_ALU(6)
    S_IADD3_R           R27, R27, R28, RZ, CTRL_ALU(6)
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x0480, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x0900, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x0d80, CTRL_WR(0, 1)
    S_LDS               R34, R27, 0x1200, CTRL_WR(1, 1)
    S_LDS               R35, R27, 0x1680, CTRL_WR(1, 1)
    S_LDS               R38, R27, 0x1b00, CTRL_WR(1, 1)
    S_LDS               R39, R27, 0x1f80, CTRL_WR(1, 2)
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_WAIT(2, 1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R30, R30, R32, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(6)
    S_FADD_R            R30, R30, R34, CTRL_ALU(6)

    ; Exchange w1 (lanes 16..31) -> R32 of lanes 0..15 via SHFL.BFLY 16!
    S_SHFL_BFLY         R32, R30, 16, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P4, R22, 0, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R33, R32, R30, P4, CTRL_ALU(1)      ; gate
    S_SEL_R             R34, R30, R32, P4, CTRL_ALU(6)      ; up

    ; Exact SwiGLU: SiLU(gate) * up -> FP16 (bit-identical to k_swiglu_batch_f16_q38!)
    S_FMUL_I            R31, R33, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(0, 4)
    S_FADD_I            R31, R31, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(0, 4)
    S_FMUL_R            R33, R33, R31, CTRL_WAIT(1, 6)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R33, CTRL_WR(3, 4)

    ; Coalesced 32B store by lanes 0..15 to out_f16_va[b*M + tile_id*16 + lane] (OOB-safe!)
    S_IMAD_I            R26, R8, 16, R58, CTRL_ALU(1)       ; out_row
    S_ISETP_U32_I       CMP_GE, P2, R58, 16, CTRL_ALU(6)    ; P2 = (lane >= 16)
    S_ISETP_U32_R       CMP_LT, P3, R26, R21, CTRL_ALU(1)   ; P3 = (out_row < M)
    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)     ; b*M + out_row
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)       ; out_ptr
    S_EXIT              PRED_P2, CTRL_ALU(4)                ; lanes 16..31 exit (P2 gap=13c)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2), PRED_P3 ; P3 gap=16c!
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

; 15. k_gemv_bn8_hmma_ffn_swiglu_q5k_rd32_sm70 (33 layers!)
align 256
k_gemv_bn8_hmma_ffn_swiglu_q5k_rd32_sm70:
    Q22_FFN_SWIGLU_SETUP_BASE fsq5
    Q22_FFN_SELECT_HOMOG_WPTR 768
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 29, R10, CTRL_ALU(4)       ; src_lane * 8
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R10, 16, R40, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .fsq5_ep, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.fsq5_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R12, 0x3232, RZ, CTRL_ALU(1)
    S_MOV_R             R59, R13, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 6144, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 6144, R44, CTRL_YLD(12)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R36, R14, R15, R59, 0, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R37, R14, R15, R59, 1, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R38, R14, R15, R59, 2, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R39, R14, R15, R59, 3, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .fsq5_klp, PRED_P6, CTRL_WAIT(2, 5)
.fsq5_ep:
    Q22_BN8_8W_SWIGLU_EPILOGUE fsq5

; 16. k_gemv_bn8_hmma_ffn_swiglu_q6k_rd32_sm70 (7 layers!)
align 256
k_gemv_bn8_hmma_ffn_swiglu_q6k_rd32_sm70:
    Q22_FFN_SWIGLU_SETUP_BASE fsq6
    Q22_FFN_SELECT_HOMOG_WPTR 896
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 29, R10, CTRL_ALU(1)       ; src_lane * 8
    S_SHF_R_U32_2R      R27, RZ, 30, R10, CTRL_ALU(4)       ; src_lane * 4
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 768, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R27, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R10, 16, R40, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .fsq6_ep, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_EF          R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.fsq6_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R59, R12, CTRL_ALU(1)
    S_MOV_R             R61, R13, CTRL_ALU(1)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R50, 0x3232, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 7168, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 7168, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 7168, R46, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R50, R46, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R36, R59, 0, R14, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R37, R59, 1, R14, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R38, R61, 0, R15, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R39, R61, 1, R15, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .fsq6_klp, PRED_P6, CTRL_WAIT(2, 5)
.fsq6_ep:
    Q22_BN8_8W_SWIGLU_EPILOGUE fsq6

; 17. k_gemv_bn8_hmma_ffn_swiglu_iq4_rd32_sm70 (4 layers!)
align 256
k_gemv_bn8_hmma_ffn_swiglu_iq4_rd32_sm70:
    Q22_FFN_SWIGLU_SETUP_BASE fsi4
    Q22_FFN_SELECT_HOMOG_WPTR 576
    S_MOV_I             R46, Q22_F16X2_POS4, CTRL_ALU(1)
    S_MOV_I             R47, Q22_F16X2_NEG4P5, CTRL_ALU(1)
    S_MOV_I             R50, Q22_IQ4_LN0, CTRL_ALU(1)
    S_MOV_I             R51, Q22_IQ4_LN1, CTRL_ALU(1)
    S_MOV_I             R52, Q22_IQ4_LP0, CTRL_ALU(1)
    S_MOV_I             R59, Q22_IQ4_LP1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 31, R10, CTRL_ALU(4)       ; src_lane * 2
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R10, 16, R40, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .fsi4_ep, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.fsi4_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R13, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R24, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 4608, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 4608, R44, CTRL_YLD(12)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R13, 0, CTRL_WR(2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R36, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R37, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R13, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R13, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R38, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R39, R14, 2, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .fsi4_klp, PRED_P6, CTRL_WAIT(2, 5)
.fsi4_ep:
    Q22_BN8_8W_SWIGLU_EPILOGUE fsi4

; ============================================================================
; Q22d+: ZERO-W-SMEM Q8_0_RD32 (47 GEMMs = 523.63 MB/GPU, 0 EXTRA VRAM, 0 F2F!)
;   Layout: [M/32, n_sb, 8 sub-blocks] x 1088 B/sub (64B-aligned, 8*1088 = 8704 B):
;     +0..511   (512 B): 32 slots x 16B qs[0..15]  (LDG.E.128_EF)
;     +512..1023(512 B): 32 slots x 16B qs[16..31] (LDG.E.128_EF)
;     +1024..1087(64 B): 32 slots x 2B  d_f16      (LDG.E.U16_EF)
;   Exact zero-F2F FP16 unpack: f16(0x6400 | (q ^ 0x80)) - 1152.0h == float16(int8(q))!
; ============================================================================

%define Q22_Q8_FP16_1024        0x64006400  ; {+1024.0h, +1024.0h}
%define Q22_Q8_FP16_NEG_1152    0xe480e480  ; {-1152.0h, -1152.0h}

%macro Q22_Q8_0_RD32_UNPACK_TO_R32 4
    ; args: %1=q0 (4 int8s), %2=q1 (4 int8s), %3=d_h2, %4=wait_mask
    ; Invariants: R56=0x64006400, R60=0xe480e480. Clobbers: R28, R29, R32..R35.
    S_LOP3_I            R28, %1, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R29, %2, 0x80808080, LOP3_XOR, CTRL_ALU(4)
    S_PRMT_I            R32, R28, 0x4140, RZ, CTRL_WAIT(%4, 1)
    S_PRMT_I            R33, R28, 0x4342, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R29, 0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R29, 0x4342, RZ, CTRL_ALU(1)
    S_LOP3_R            R32, R32, R56, LOP3_OR, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R33, R33, R56, LOP3_OR, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R34, R34, R56, LOP3_OR, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R35, R35, R56, LOP3_OR, CTRL_ALU(3)
    S_HADD2_R           R32, R32, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, R60, CTRL_ALU(6)
    S_HMUL2_R           R32, R32, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %3,  CTRL_ALU(9)
%endmacro

; 18. k_repack_q8_0_rd32_sm70 (Raw Q8_0 272 B/SB -> Q8_0_RD32 1088 B/sub)
;     grid = (M/32, n_sb, 1), block = 256, regs = 64, smem = 0x2400
%macro Q22_RP_Q8_SMEM_ROW 2
    S_IMAD_WIDE_U32_I   R16, R39, 1, R6, CTRL_ALU(1)        ; d_ptr = row + sub*34
    S_IMAD_WIDE_U32_I   R18, R41, 1, R6, CTRL_ALU(6)        ; qs_ptr = row + sub*34 + 2 + g*8
    S_LDG_E_U16_EF      R10, R16, 0, CTRL_WR(0, 1), PRED_P0 ; d_f16
    S_LDG_E_U16_EF      R12, R18, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R13, R18, 2, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R14, R18, 4, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R15, R18, 6, CTRL_WR(1, 2)
    S_PRMT_I            R24, R12, 0x5410, R13, CTRL_WAIT(34, 1) ; wait B1(2) + B5(32)
    S_PRMT_I            R25, R14, 0x5410, R15, CTRL_ALU(6)
    S_STS_64            R44, (%1 * 2048), R24, CTRL_RD(5, 1)
    S_STS_U16           R45, (0x2000 + %1 * 128), R10, CTRL_RD_WAIT(5, 1, 2), PRED_P0
    %if %2 == 1
        S_IMAD_WIDE_U32_R R6, R40, R38, R6, CTRL_WAIT(32, 6)
    %endif
%endmacro

align 256
k_repack_q8_0_rd32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)       ; sb
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)       ; lane
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; n_sb
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)              ; M / 32
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(6)             ; warp_id (0..7)
    S_IMAD_I            R14, R1, 32, R42, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R8, R3, CTRL_ALU(1)
    S_IMAD_I            R38, R8, 2176, RZ, CTRL_ALU(1)      ; 8 * 272 = 2176!
    S_MOV_I             R40, 1, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6,  R14, 272, R6, CTRL_ALU(1)

    S_SHF_R_U32_I       R36, R2, 2, CTRL_ALU(1)             ; sub (0..7)
    S_LOP3_I            R37, R2, 3, LOP3_AND, CTRL_ALU(1)   ; g (0..3)
    S_SHF_R_U32_2R      R44, RZ, 29, R2, CTRL_ALU(6)        ; lane * 8
    S_IMAD_I            R44, R42, 256, R44, CTRL_ALU(1)     ; warp*256 + lane*8
    S_SHF_R_U32_2R      R45, RZ, 31, R36, CTRL_ALU(6)       ; sub * 2
    S_IMAD_I            R45, R42, 16,  R45, CTRL_ALU(1)     ; warp*16 + sub*2
    S_ISETP_U32_I       CMP_EQ, P0, R37, 0, CTRL_ALU(1)     ; P0 = (g == 0)
    S_IMAD_I            R39, R36, 34, RZ, CTRL_ALU(1)       ; sub * 34
    S_SHF_R_U32_2R      R41, RZ, 29, R37, CTRL_ALU(6)       ; g * 8
    S_IADD3_R           R41, R39, R41, RZ, CTRL_ALU(4)
    S_IADD3_I           R41, R41, 2, RZ, CTRL_YLD(13)       ; sub*34 + 2 + g*8

    Q22_RP_Q8_SMEM_ROW  0, 1
    Q22_RP_Q8_SMEM_ROW  1, 1
    Q22_RP_Q8_SMEM_ROW  2, 1
    Q22_RP_Q8_SMEM_ROW  3, 0

    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Phase 2: warp = sub (0..7), lane = s (0..31) -> row w_row_slot(s)
    Q22_CALC_WROW       R14, R2, R18, R19, R20
    S_SHF_R_U32_2R      R15, RZ, 27, R42, CTRL_ALU(1)       ; sub * 32
    S_SHF_R_U32_2R      R16, RZ, 31, R42, CTRL_ALU(6)       ; sub * 2
    S_IMAD_I            R15, R14, 256, R15, CTRL_ALU(1)
    S_IMAD_I            R16, R14, 16,  R16, CTRL_ALU(6)
    S_LDS_128           R24, R15, 0,      CTRL_WR(0, 1)
    S_LDS_128           R28, R15, 16,     CTRL_WR(0, 1)
    S_LDS_U16           R22, R16, 0x2000, CTRL_WR(0, 1)
    S_IMAD_R            R17, R1,  R8, R3, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R17, 1088, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  2,  R4, CTRL_ALU(6)
    S_STG_E_128         R10, 0,    R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_128         R10, 512,  R28, CTRL_RD(5, 1)
    S_STG_E_U16         R12, 1024, R22, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; 19. k_gemv_bn8_hmma_q8_0_rd32_sm70 (ZERO W-SMEM, 0 F2F, 1 BAR/SB, Half-SB LDG.128 ping-pong!)
;     grid = (M/32, split_k, 1), block = 256, regs = 64 (max<=R60), smem = 0x2400
align 256
k_gemv_bn8_hmma_q8_0_rd32_sm70:
    Q22_BN8_RD32_SETUP_8W q8r, 1088
    S_MOV_I             R56, Q22_Q8_FP16_1024, CTRL_ALU(1)
    S_MOV_I             R60, Q22_Q8_FP16_NEG_1152, CTRL_ALU(1)
    Q22_CALC_SLOT       R28, R58, R25, R26, R27
    S_SHF_R_U32_2R      R26, RZ, 28, R28, CTRL_ALU(1)       ; slot * 16
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(4)       ; slot * 2
    S_IADD3_I           R26, R26, 512,  RZ, CTRL_ALU(1)     ; 512 + slot*16
    S_IADD3_I           R27, R27, 1024, RZ, CTRL_ALU(6)     ; 1024 + slot*2
    S_IMAD_WIDE_U32_I   R44, R26, 1,  R40, CTRL_ALU(1)      ; Plane 1: qs[16..31]
    S_IMAD_WIDE_U32_I   R46, R27, 1,  R40, CTRL_ALU(1)      ; Plane 2: d_f16
    S_IMAD_WIDE_U32_I   R40, R28, 16, R40, CTRL_ALU(6)      ; Plane 0: qs[0..15]

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q8r_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.q8r_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)

    ; Snapshot qs[0..15] + d_h2 -> IMMEDIATELY prefetch qs[16..31] into R8..11 (bar 3)!
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)   ; d_h2
    S_LDG_E_128_EF      R8,  R44, 0, CTRL_WR(3, 1)          ; prefetch qs[16..31]!

    ; Chunk 0 (qs[0..7] in R36, R37)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q8_0_RD32_UNPACK_TO_R32 R36, R37, R14, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Chunk 1 (qs[8..15] in R38, R39)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q8_0_RD32_UNPACK_TO_R32 R38, R39, R14, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Wait qs[16..31] (bar 3), snapshot -> R36..39, advance ptrs +8704, prefetch NEXT SB!
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 8704, R40, CTRL_ALU(1)    ; 8 * 1088 = 8704!
    S_IMAD_WIDE_U32_I   R44, R55, 8704, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 8704, R46, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R12, R46, 0, CTRL_WR(3, 1), PRED_P6

    ; Chunk 2 (qs[16..23] in R36, R37)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q8_0_RD32_UNPACK_TO_R32 R36, R37, R14, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Chunk 3 (qs[24..31] in R38, R39)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    Q22_Q8_0_RD32_UNPACK_TO_R32 R38, R39, R14, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .q8r_klp, PRED_P6, CTRL_WAIT(2, 5)

.q8r_ep:
    S_BAR_SYNC          CTRL_WAIT(26, 6)
    Q21_BN8_8W_KRED_EPILOGUE q8r

; 20. k_dq_q8_0_rd32_f16_sm70 (Prefill DQ Fallback for Q8_0_RD32)
align 256
k_dq_q8_0_rd32_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_X, CTRL_WR(2, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(1)
    S_MOV_I             R56, Q22_Q8_FP16_1024, CTRL_ALU(1)
    S_MOV_I             R60, Q22_Q8_FP16_NEG_1152, CTRL_ALU(4)
    S_IMAD_R            R10, R1,  R8, R3, CTRL_ALU(6)
    S_IMAD_I            R10, R10, 8,  R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R10, 1088, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2,  16, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  2,  R6, CTRL_ALU(6)
    S_LDG_E_128_EF      R36, R10, 0,    CTRL_WR(0, 1)
    S_LDG_E_128_EF      R24, R10, 512,  CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R14, R12, 1024, CTRL_WR(0, 1)
    Q22_DQ_CALC_SWZ_ST_BASES
    S_PRMT_I            R14, R14, 0x1010, RZ, CTRL_WAIT(1, 6)
    Q22_Q8_0_RD32_UNPACK_TO_R32 R36, R37, R14, 0
    S_STS_128           R44, 0,  R32, CTRL_RD(5, 2)
    Q22_Q8_0_RD32_UNPACK_TO_R32 R38, R39, R14, 32
    S_STS_128           R45, 0,  R32, CTRL_RD(5, 2)
    Q22_Q8_0_RD32_UNPACK_TO_R32 R24, R25, R14, 32
    S_STS_128           R48, 0,  R32, CTRL_RD(5, 2)
    Q22_Q8_0_RD32_UNPACK_TO_R32 R26, R27, R14, 32
    S_STS_128           R49, 0,  R32, CTRL_RD(5, 2)
    Q22_DQ_RD32_PHASE2_STG

; ============================================================================
; Q22c-MIXED: ZERO-DIVERGENCE SPLIT-WARP BM=32 FUSED FFN SWIGLU RD32 KERNELS!
;   Covers 17 mixed layers: (Q5K,Q6K)=10 + (IQ4,Q5K)=7 -> 61/64 (95.3%) FUSED!
;   grid = (M/32, 1, 1) [272 CTAs], block = 256 (8w), regs = 64, smem = 0x2400.
;   Warps 0..3 compute w0 (sub = w, w+4); Warps 4..7 compute w1 (sub = w-4, w).
;   ZERO intra-warp divergence! 1x cooperative X load! 0 intermediate HBM2!
; ============================================================================
%macro Q22_FFN_SW_SETUP_BASE 1
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; bm (0..271)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    %assign _swz 0
    %rep 8
        S_MOV_I         _swz, F32_ZERO, CTRL_ALU(1)
        %assign _swz (_swz + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)             ; K (5120)
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(23, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)

    S_SHF_R_U32_I       R54, R12, 8, CTRL_ALU(1)            ; n_sb = K / 256
    S_MOV_I             R53, 0, CTRL_ALU(1)                 ; sb = 0
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6) ; c32 (0..31)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)   ; P0 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)            ; chunk64_x
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)  ; c8_x
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)            ; c32 * 8
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)     ; tok*K + c32*8
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(1)       ; x_ptr
    ; s_x_st (R48)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(1)
    ; Split-Warp: sub0 = warp_id & 3 (0..3), P5 = (warp_id < 4) -> w0 else w1!
    S_LOP3_I            R25, R17, 3, LOP3_AND, CTRL_ALU(1)  ; sub0 (0..3)
    S_ISETP_U32_I       CMP_LT, P5, R17, 4, CTRL_ALU(1)     ; P5 = warps 0..3!
    ; Pre-swizzled X LDS base (R49) for sub0 (0..3); sub1 = R49 ^ 0x800!
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R25, 1,  CTRL_ALU(1)           ; chunk64 (0..1)
    S_LOP3_I            R24, R25, 1,  LOP3_AND, CTRL_ALU(6) ; half32 (0..1)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(1)      ; x_row (0..7)
    S_SHL_I             R24, R24, 2,  CTRL_ALU(6)           ; h4 (0 or 4)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)           ; chunk64 * 1024
    S_LOP3_I            R26, R21, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)
    S_IMAD_R            R16, R8, R54, RZ, CTRL_ALU(6)       ; bm * n_sb
    S_IMAD_I            R16, R16, 8, R25, CTRL_ALU(1)       ; (bm * n_sb) * 8 + sub0
    Q22_CALC_SLOT       R28, R58, R20, R21, R22             ; slot(lane)
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)  ; K == 0 guard!
    S_BRA               .%1_ep, PRED_P2, CTRL_ALU(5)
    S_BRA               .%1_w1, PRED_NP5, CTRL_ALU(5)       ; warps 4..7 -> w1!
%endmacro

%macro Q22_SW_Q5K_HALF 3
    ; %1=lbl, %2=w_va_cbuf_off, %3=ep_lbl (or empty if falls through!)
    S_MOV_C0            R40, %2,       CTRL_ALU(1)
    S_MOV_C0            R41, (%2 + 4), CTRL_ALU(1)
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(4)       ; slot * 8
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R16, 768, R40, CTRL_ALU(6)     ; w_sub0
    S_IMAD_WIDE_U32_I   R44, R26, 1,   R40, CTRL_ALU(1)     ; sc/hbits ptr
    S_IMAD_WIDE_U32_I   R40, R28, 16,  R40, CTRL_ALU(6)     ; qs ptr
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.%1_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    ; --- Sub-block 0 (sub0 = warp_id & 3) ---
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R12, 0x3232, RZ, CTRL_ALU(1)
    S_MOV_R             R59, R13, CTRL_ALU(4)
    ; Prefetch sub1 = sub0 + 4 (+3072 B)!
    S_LDG_E_128_EF      R8,  R40, 3072, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 3072, CTRL_WR(3, 1)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R36, R14, R15, R59, 0, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R37, R14, R15, R59, 1, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R38, R14, R15, R59, 2, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LOP3_I            R49, R49, 0x0800, LOP3_XOR, CTRL_ALU(1) ; switch X -> sub1!
    Q22_Q5K_RD32_UNPACK_TO_R32 R39, R14, R15, R59, 3, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    ; --- Sub-block 1 (sub1 = sub0 + 4) ---
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR_WAIT(0, 2, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R12, 0x3232, RZ, CTRL_ALU(1)
    S_MOV_R             R59, R13, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 6144, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 6144, R44, CTRL_YLD(12)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R36, R14, R15, R59, 0, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R37, R14, R15, R59, 1, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q5K_RD32_UNPACK_TO_R32 R38, R14, R15, R59, 2, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1800, LOP3_XOR, CTRL_ALU(1) ; flip sub1->sub0 & X buf!
    Q22_Q5K_RD32_UNPACK_TO_R32 R39, R14, R15, R59, 3, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .%1_klp, PRED_P6, CTRL_WAIT(2, 5)
    %ifnidn %3, NONE
        S_BRA           .%3, PRED_PT, CTRL_ALU(5)
    %endif
%endmacro

%macro Q22_SW_Q6K_HALF 3
    S_MOV_C0            R40, %2,       CTRL_ALU(1)
    S_MOV_C0            R41, (%2 + 4), CTRL_ALU(1)
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)       ; slot * 8
    S_SHF_R_U32_2R      R27, RZ, 30, R28, CTRL_ALU(4)       ; slot * 4
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 768, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R16, 896, R40, CTRL_ALU(6)     ; w_sub0
    S_IMAD_WIDE_U32_I   R44, R26, 1,   R40, CTRL_ALU(1)     ; q3 ptr
    S_IMAD_WIDE_U32_I   R46, R27, 1,   R40, CTRL_ALU(1)     ; sc ptr
    S_IMAD_WIDE_U32_I   R40, R28, 16,  R40, CTRL_ALU(6)     ; q012 ptr
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_EF          R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.%1_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    ; --- Sub-block 0 ---
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R59, R12, CTRL_ALU(1)
    S_MOV_R             R61, R13, CTRL_ALU(1)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R50, 0x3232, RZ, CTRL_ALU(4)
    ; Prefetch sub1 = sub0 + 4 (+3584 B)!
    S_LDG_E_128_EF      R8,  R40, 3584, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 3584, CTRL_WR(3, 1)
    S_LDG_E_EF          R50, R46, 3584, CTRL_WR(3, 1)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R36, R59, 0, R14, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R37, R59, 1, R14, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R38, R61, 0, R15, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LOP3_I            R49, R49, 0x0800, LOP3_XOR, CTRL_ALU(1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R39, R61, 1, R15, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    ; --- Sub-block 1 ---
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR_WAIT(0, 2, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R59, R12, CTRL_ALU(1)
    S_MOV_R             R61, R13, CTRL_ALU(1)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R15, R50, 0x3232, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 7168, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 7168, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 7168, R46, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R50, R46, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R36, R59, 0, R14, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R37, R59, 1, R14, 0
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R38, R61, 0, R15, 0
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1800, LOP3_XOR, CTRL_ALU(1)
    Q22_Q6K_RD32_UNPACK_TO_R32 R39, R61, 1, R15, 2
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .%1_klp, PRED_P6, CTRL_WAIT(2, 5)
    %ifnidn %3, NONE
        S_BRA           .%3, PRED_PT, CTRL_ALU(5)
    %endif
%endmacro

%macro Q22_SW_IQ4_HALF 3
    S_MOV_C0            R40, %2,       CTRL_ALU(1)
    S_MOV_C0            R41, (%2 + 4), CTRL_ALU(1)
    S_MOV_I             R46, Q22_F16X2_POS4, CTRL_ALU(1)
    S_MOV_I             R47, Q22_F16X2_NEG4P5, CTRL_ALU(1)
    S_MOV_I             R50, Q22_IQ4_LN0, CTRL_ALU(1)
    S_MOV_I             R51, Q22_IQ4_LN1, CTRL_ALU(1)
    S_MOV_I             R52, Q22_IQ4_LP0, CTRL_ALU(1)
    S_MOV_I             R59, Q22_IQ4_LP1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 31, R28, CTRL_ALU(4)       ; slot * 2
    S_IADD3_I           R26, R26, 512, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R16, 576, R40, CTRL_ALU(6)     ; w_sub0
    S_IMAD_WIDE_U32_I   R44, R26, 1,   R40, CTRL_ALU(1)     ; sc ptr
    S_IMAD_WIDE_U32_I   R40, R28, 16,  R40, CTRL_ALU(6)     ; qs ptr
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
.%1_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R13, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R24, R49, 32, LOP3_XOR, CTRL_ALU(1)
    ; --- Sub-block 0 ---
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(4)
    ; Prefetch sub1 = sub0 + 4 (+2304 B)!
    S_LDG_E_128_EF      R8,  R40, 2304, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R44, 2304, CTRL_WR(3, 1)
    S_LDS_128           R20, R13, 0, CTRL_WR(2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R36, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R37, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R13, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R13, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R38, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LOP3_I            R49, R49, 0x0800, LOP3_XOR, CTRL_ALU(1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R39, R14, 2, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    ; --- Sub-block 1 ---
    S_LOP3_I            R13, R49, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R24, R49, 32, LOP3_XOR, CTRL_ALU(1)
    S_LDS_128           R16, R49, 0, CTRL_WR_WAIT(0, 2, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_PRMT_I            R14, R12, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_LT_U32_R_AND P1, R53, R54, P0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 4608, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 4608, R44, CTRL_YLD(12)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDS_128           R20, R13, 0, CTRL_WR(2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R36, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R37, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    S_LOP3_I            R13, R49, 48, LOP3_XOR, CTRL_ALU(1)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDS_128           R20, R13, 0, CTRL_WR_WAIT(2, 2, 1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R38, R14, 0, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_LDG_E_128         R16, R42, 0, CTRL_WR_WAIT(4, 2, 1), PRED_P1
    S_LOP3_I            R49, R49, 0x1800, LOP3_XOR, CTRL_ALU(1)
    Q22_IQ4_PRMT_UNPACK_TO_R32 R39, R14, 2, R46, R47, R50, R51, R52, R59
    Q21_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q21_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    S_BRA               .%1_klp, PRED_P6, CTRL_WAIT(2, 5)
    %ifnidn %3, NONE
        S_BRA           .%3, PRED_PT, CTRL_ALU(5)
    %endif
%endmacro

%macro Q22_BN8_8W_SWIGLU_SW_EPILOGUE 1
    S_BAR_SYNC          CTRL_WAIT(26, 6)
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(1)
    S_IMAD_I            R15, R17, 1152, RZ, CTRL_ALU(6)
    S_SHL_I             R11, R11, 7, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 256, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 272, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)      ; bm
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R21, 0x180, CTRL_ALU(1)             ; M (8704)
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)             ; swap_gu
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R20, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R20, 0, CTRL_YLD(13)
    S_LDG_E             R24, R18, 16, CTRL_WR(1, 2), PRED_P1
    S_SHF_R_U32_I       R10, R57, 5, CTRL_WAIT(3, 6)        ; b = warp_id (0..7)
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Sum w0 (warps 0..3 -> R30) and w1 (warps 4..7 -> R32) across all 32 lanes!
    S_SHL_I             R27, R10, 7, CTRL_ALU(1)
    S_SHL_I             R28, R58, 2, CTRL_ALU(6)
    S_IADD3_R           R27, R27, R28, RZ, CTRL_ALU(6)
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x0480, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x0900, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x0d80, CTRL_WR(0, 1)
    S_LDS               R34, R27, 0x1200, CTRL_WR(1, 1)
    S_LDS               R35, R27, 0x1680, CTRL_WR(1, 1)
    S_LDS               R38, R27, 0x1b00, CTRL_WR(1, 1)
    S_LDS               R39, R27, 0x1f80, CTRL_WR(1, 2)
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_WAIT(2, 1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R30, R30, R32, CTRL_ALU(1)          ; w0!
    S_FADD_R            R32, R34, R38, CTRL_ALU(1)          ; w1!
    S_ISETP_U32_I       CMP_NE, P4, R22, 0, CTRL_YLD(13)
    S_SEL_R             R33, R32, R30, P4, CTRL_ALU(1)      ; gate
    S_SEL_R             R34, R30, R32, P4, CTRL_ALU(6)      ; up

    ; Exact SwiGLU: SiLU(gate) * up -> FP16
    S_FMUL_I            R31, R33, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(0, 4)
    S_FADD_I            R31, R31, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(0, 4)
    S_FMUL_R            R33, R33, R31, CTRL_WAIT(1, 6)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R33, CTRL_WR(3, 4)

    ; Full 32-lane (64B) coalesced store to out_f16_va[b*M + bm*32 + lane] (OOB-safe!)
    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(6)       ; out_row
    S_ISETP_U32_R       CMP_LT, P3, R26, R21, CTRL_ALU(1)   ; P3 = (out_row < M)
    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)     ; b*M + out_row
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)       ; out_ptr (P3 gap = 13c!)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

; 21. k_gemv_bn8_hmma_ffn_swiglu_q5k_q6k_rd32_sm70 (10 mixed layers: 9 Q5K+Q6K, 1 Q6K+Q5K!)
align 256
k_gemv_bn8_hmma_ffn_swiglu_q5k_q6k_rd32_sm70:
    Q22_FFN_SW_SETUP_BASE sw56
    Q22_SW_Q5K_HALF sw56_w0, 0x168, sw56_ep
.sw56_w1:
    Q22_SW_Q6K_HALF sw56_w1, 0x1a0, NONE
.sw56_ep:
    Q22_BN8_8W_SWIGLU_SW_EPILOGUE sw56

; 22. k_gemv_bn8_hmma_ffn_swiglu_iq4_q5k_rd32_sm70 (7 mixed layers: 5 IQ4+Q5K incl. L0, 2 Q5K+IQ4!)
align 256
k_gemv_bn8_hmma_ffn_swiglu_iq4_q5k_rd32_sm70:
    Q22_FFN_SW_SETUP_BASE swi5
    Q22_SW_IQ4_HALF swi5_w0, 0x168, swi5_ep
.swi5_w1:
    Q22_SW_Q5K_HALF swi5_w1, 0x1a0, NONE
.swi5_ep:
    Q22_BN8_8W_SWIGLU_SW_EPILOGUE swi5
