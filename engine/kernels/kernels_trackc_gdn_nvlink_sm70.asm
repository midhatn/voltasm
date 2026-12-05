; ============================================================================
; kernels_trackc_gdn_nvlink_sm70.asm - Track C SM70 SASS GDN + NVLink AllReduce
;   Pure NASM -> Native Volta SM70 (GV100 / Tesla V100) Machine Code.
;   Zero nvcc. Zero ptxas. Zero libcuda.so. Zero C/C++. Zero changes to dense/.
;
;   Cleanly separable kernels for strict 1-variable A/B testing:
;     1. C4-v2: k_gdn_wy_recur_32_v2_sm70
;        - grid=(24, 2, 1) [48 CTAs], block=256 (8 warps), regs=128, smem=0x8800 (34KB)
;        - 4x2 warp tiling over [32, 64] (V_tile=64), S_tile[64, 128] in R64..R95
;        - Native Volta HMMA.884.F32.F32.COL.ROW (hi=0x5200) -> eliminates smem_UT & STS.U16!
;        - Coalesced LDG.E.128 -> STS.128 staging of U_c (into smem_Uc) & K_d (into dead smem_A)
;        - Interleaved XOR address math inside RC HMMAs; compact loop body (< 10 KB L0 I-cache)
;
;     2. C3: k_conv4_silu_l2_fused_q38
;        - grid=(40, ceil(B/32), 1) [640 CTAs @ B=512], block=128, regs=64, smem=0x400
;        - 3-in-1 fused Conv4 + SiLU + L2-norm(Q/K) + race-free 2-buf conv_st save
;        - 1 warp = 1 full 128-dim head (4 contiguous floats/lane, 100% LDG/STG.E.128)
;        - Uses transposed conv_w [4, 5120] f32, bit-exact FP32 output, arbitrary B >= 1
;
;     3. C6: Fused Barrier-in-AR across ALL 128 slots (incl. Layer 63!):
;        - k_nvlink_ar_f16_res_rmsnorm_f16_v2      (grid=(B,1,1), block=128, regs=96 [max R91], 5 CTAs/SM)
;        - k_nvlink_ar_f16_res_rmsnorm_f16_v2_640  (grid=(B,1,1), block=640, regs=48 [max R43], 40w/SM=62.5%)
;        - k_nvlink_allreduce_batch_add_v2         (grid=(64,1,1), block=256, regs=40 [max R35], Layer 63)
;        - Monotonic expected_step = state_va[+20]*128 + c0[0x1a8] (0x198 for batch_add)
;        - Local X + self_part prefetched BEFORE barrier spin; local-flag 60c backoff; no Step-6 CCTL
;        - Default LDG.E.EF.128.SYS (0x000eed00); define -DAR_STRONG_PEER for instant STRONG.SYS fallback
;        - 2-accumulator sum_sq for 2x lower serial FFMA latency
;
;     4. C7: k_rmsnorm_swiglu_heads_4w_f16_q38
;        - grid=(6, B, 1) [3,072 CTAs @ B=512], block=128, regs=32 (max GP=R27), smem=0x400 (100% occupancy)
;        - Bit-exact FP32 input, 4 heads/CTA (1 warp/head)
; ============================================================================

global k_gdn_wy_recur_32_v2_sm70
global k_conv4_silu_l2_fused_q38
global k_nvlink_ar_f16_res_rmsnorm_f16_v2
global k_nvlink_ar_f16_res_rmsnorm_f16_v2_640
global k_nvlink_allreduce_batch_add_v2
global k_rmsnorm_swiglu_heads_4w_f16_q38

; ----------------------------------------------------------------------------
; Volta SM70 Native HMMA.884.F32.F32.COL.ROW (A.COL x B.ROW)
; Verified via CUDA 12.9.2 ptxas -arch=sm_70 + nvdisasm -hex:
;   STEP0: hi=0x5200|Rc, STEP1: 0xd200|Rc, STEP2: 0x15200|Rc, STEP3: 0x1d200|Rc
; ----------------------------------------------------------------------------
%ifndef S_HMMA_884_F32_CR_DEFINED
%define S_HMMA_884_F32_CR_DEFINED
%macro S_HMMA_884_F32_CR 6-7 PRED_PT
    ; args: step(0..3), Rd2, Ra2, Rb2, Rc2, ctrl [, pred]
    dq (0x0236 | (((%7) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000000005200 | (((%1) & 3) << 15) | ((%5) & 255) | (%6))
%endmacro
%endif

%macro WY_HMMA_CR4 5
    S_HMMA_884_F32_CR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Optional compile-time switch for C6 peer NVLink load cache/ordering mode
%macro S_AR_PEER_LDG128 4
%ifdef AR_STRONG_PEER
    S_LDG_E_128_STRONG_SYS %1, %2, %3, %4
%else
    S_LDG_E_128_EF         %1, %2, %3, %4
%endif
%endmacro

; ============================================================================
; 1. C4-v2: k_gdn_wy_recur_32_v2_sm70
;    grid = (24, 2, 1), block = 256 (8 warps), regs = 128 (max GP=R123), smem = 0x8800 (34KB)
;    SMEM layout (34 KB = 0x8800):
;      0x0000..0x1FFF ( 8 KB): smem_A    (W_c / Q_g_c [32,128] 16B swiz; K_d_c [32,128] 16B swiz)
;      0x2000..0x5FFF (16 KB): smem_S    (S_f16 [64,128] 16B swiz u16^(r&15))
;      0x6000..0x6FFF ( 4 KB): smem_Uc   (U_c [32,64] row-major FP16, staged via LDG/STS.128)
;      0x7000..0x7FFF ( 4 KB): smem_Ueff (U_eff [32,64] 8B RR swiz u8^mask(r&3) -> 0 bank conflicts!)
;      0x8000..0x87FF ( 2 KB): smem_M    (M_qk_c [32,32] 8B swiz u8^(r&7))
;
;    cbuf0 ABI (100% drop-in compatible with k_gdn_wy_recur_32_sm70):
;      c0[0x160] u64 wy_va        (ACT_BUFA_OFF scratch)
;      c0[0x168] u64 ssm_state_va ([24, 128, 128] f32)
;      c0[0x170] u64 y_out_va     ([B, 3072] f32)
;      c0[0x178] u64 state_va     ([+16] = B)
; ============================================================================

; Interleaved RC matmul C[8, 32] (R40..R47) = smem_A[A_off] @ smem_S[B_off]^T
; Hides 100% of XOR address arithmetic inside the 8x HMMA.884.RC instructions!
; Clobbers R0..R23, R40..R47, P0. Uses bars 0..3 ONLY (preserves R48..R63 & bar 4/5!).
%macro WY_MATMUL_RC_32x128_V2 7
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
    WY_HMMA_RC4         40, 0,  4,  CTRL_WAIT(1, 2), CTRL_ALU(2)
    WY_HMMA_RC4         40, 2,  6,  CTRL_ALU(2),     CTRL_ALU(2)
    WY_HMMA_RC4         40, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
    WY_HMMA_RC4         40, 10, 14, CTRL_ALU(2),     CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
%endmacro

align 256
k_gdn_wy_recur_32_v2_sm70:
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
    S_IMAD_WIDE_U32_I   R102, R35, 4, R102, CTRL_ALU(1)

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
        S_F2F_F16_F32   R0, (_sb+0), CTRL_WR(0, 1)
        S_F2F_F16_F32   R1, (_sb+1), CTRL_WR(1, 1)
        S_F2F_F16_F32   R2, (_sb+4), CTRL_WR(2, 1)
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
        S_F2F_F16_F32   R4, (_sb+2), CTRL_WR(0, 1)
        S_F2F_F16_F32   R5, (_sb+3), CTRL_WR(1, 1)
        S_F2F_F16_F32   R6, (_sb+6), CTRL_WR(2, 1)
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
    WY_MATMUL_RC_32x128_V2 0x0000, 0x0000, R118, R119, R120, R121, rec2_ws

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

    S_F2F_F16_F32       R0, R40, CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, R41, CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, R44, CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, R45, CTRL_WR(3, 4)

    ; Compute 4 swizzled store offsets in smem_Ueff (0x7000):
    ;   addr0 = R113, addr1 = R113^8, addr2 = (R113^64)+256, addr3 = (addr1^64)+256
    S_LOP3_I            R12, R113, 8,  LOP3_XOR, CTRL_ALU(1)    ; addr1
    S_LOP3_I            R13, R113, 64, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R14, R12,  64, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R13, R13,  256, RZ, CTRL_ALU(1)         ; addr2
    S_PRMT_I            R8,  R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R9,  R2, 0x5410, R3, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R4, R42, CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, R43, CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, R46, CTRL_WR(2, 1)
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
    WY_MATMUL_RC_32x128_V2 0x0000, 0x0000, R118, R119, R120, R121, rec2_qs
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
    WY_HMMA_RR4         40, 0, 2, CTRL_WAIT(1, 2), CTRL_ALU(2)
    WY_HMMA_RR4         40, 4, 6, CTRL_WAIT(2, 2), CTRL_WR(4, 2)

    ; Wait HMMA wr bar 4 (mask 16) + K_d STS bar 5 (mask 32) -> mask 48 + >=24c tensor latency!
    S_NOP               CTRL_WAIT_YLD(48, 12)
    S_NOP               CTRL_YLD(12)
    ; Store Y_c[32, 64] FP32 (R40..R47) to y_ptr (R102:R103)!
    S_STG_E_64          R102, 0,     R40, CTRL_RD(5, 1)
    S_STG_E_64          R102, 16,    R44, CTRL_RD(5, 1)
    S_STG_E_64          R102, 24576, R42, CTRL_RD(5, 1)
    S_STG_E_64          R102, 24592, R46, CTRL_RD(5, 2)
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
    WY_HMMA_CR4         80, 0, 6, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
    WY_HMMA_CR4         88, 0, 8, CTRL_ALU(2), CTRL_RD(2, 2)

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
    WY_HMMA_CR4         80, 10, 16, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
    WY_HMMA_CR4         88, 10, 18, CTRL_ALU(2), CTRL_RD(3, 2)

    ; Prefetch odd k4+3 -> R10..R19 (wait HMMA rd bar 3 = mask 8 -> wr bar 1)
    S_LDS_64            R10, R21, 0, CTRL_WR_WAIT(1, 8, 1)
    S_LDS_64            R12, R28, 0, CTRL_WR(1, 1)
    S_LDS_64            R14, R29, 0, CTRL_WR(1, 1)
    S_LDS_64            R16, R30, 0, CTRL_WR(1, 1)
    S_LDS_64            R18, R31, 0, CTRL_WR(1, 2)
    S_BRA               .rec2_utk_lp, PRED_P0, CTRL_ALU(5)

    ; Epilogue: final k4=6 (bar 0) + k4=7 (bar 1) -> wr bar 4!
    WY_HMMA_CR4         64, 0,  2,  CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    WY_HMMA_CR4         72, 0,  4,  CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    WY_HMMA_CR4         80, 0,  6,  CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    WY_HMMA_CR4         88, 0,  8,  CTRL_ALU(2),     CTRL_ALU(2)
    WY_HMMA_CR4         64, 10, 12, CTRL_WAIT(2, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    WY_HMMA_CR4         72, 10, 14, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    WY_HMMA_CR4         80, 10, 16, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    WY_HMMA_CR4         88, 10, 18, CTRL_ALU(2),     CTRL_WR(4, 2)

    ; Advance pointers (wait HMMA wr bar 4 + Y_c STG bar 5 = mask 48 + >=24c tensor latency!)
    S_NOP               CTRL_WAIT_YLD(48, 12)
    S_IMAD_WIDE_U32_I   R96,  R63, 0x2000, R96,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R98,  R63, 0x800,  R98,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R63, 4,      R100, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R102, R63, 393216, R102, CTRL_ALU(1)    ; 32 * 12288B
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
    S_Q4K_PAD_256

; ============================================================================
; 2. C3: k_conv4_silu_l2_fused_q38
;    3-in-1 Fused Conv4 (k=4) + SiLU + L2-Norm(Q/K) + Race-Free 2-Buf conv_st Save!
;    grid = (40, ceil(B/32), 1) [640 CTAs @ B=512 = 8.00 CTAs/SM!], block = 128 (4 warps)
;    regs = 64 (max GP=R59 <= R61, 8 CTAs/SM = 32 warps/SM), smem = 0x400
;    1 warp = 1 full 128-dim head (lane owns 4 contiguous floats -> 100% LDG/STG.E.128!).
;    Uses transposed conv_w_t [4, 5120] f32. Bit-exact FP32 output. Arbitrary B >= 1.
;    c0[0x160] u64 qkv_out_va    ([B, 5120] f32 = buf_b)
;    c0[0x168] u64 qkv_in_va     ([B, 5120] f32 = buf_a)
;    c0[0x170] u64 conv_w_t_va   ([4, 5120] f32, transposed at upload!)
;    c0[0x178] u64 conv_st0_va   ([3, 5120] f32, parity 0 buffer)
;    c0[0x180] u64 conv_st1_va   ([3, 5120] f32, parity 1 buffer @ G_ST_VA + 0x4B00000)
;    c0[0x188] u64 state_va      ([+16] = u32 B, [+24] = u32 conv_parity)
; ============================================================================
align 256
k_conv4_silu_l2_fused_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h (0..7=Q, 8..15=K, 16..39=V)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t_blk (0..ceil(B/32)-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; qkv_in_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    ; Load B (R10) and conv_parity (R13) from state_va
    S_LDG_E             R10, R14, 16, CTRL_WR(4, 1)         ; B (bar 4)
    S_LDG_E             R13, R14, 24, CTRL_WR(4, 1)         ; conv_parity (bar 4)

    ; Wait SR bars 0..3 (mask 15); compute t0 = t_blk*32 + warp_id*8, ch0 = h*128 + lane*4
    S_SHF_R_U32_I       R12, R0,  5, CTRL_WAIT(15, 6)       ; warp_id (0..3)
    S_SHL_I             R12, R12, 3, CTRL_ALU(6)            ; warp_id * 8
    S_IMAD_I            R2,  R2,  32, R12, CTRL_ALU(6)      ; t0 (multiple of 8!)

    ; Warp-uniform exit if t0 >= B (wait B/parity bar 4 = mask 16!)
    S_ISETP_U32_R       CMP_GE, P0, R2, R10, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; t_end (R14) = min(t0 + 8, B); P5 = (t_end == B) -> saves conv_st at exit!
    S_IADD3_I           R14, R2, 8, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R14, R14, R10, CTRL_ALU(6)          ; t_end
    S_ISETP_U32_R       CMP_EQ, P5, R14, R10, CTRL_ALU(1)   ; P5 = last active warp!
    S_ISETP_U32_I       CMP_LT, P4, R1,  16,  CTRL_ALU(1)   ; P4 = CTA-uniform Q/K head!
    S_ISETP_U32_I       CMP_LT, P1, R1,  8,   CTRL_YLD(13)  ; P1 = Q head (scale 1/sqrt(128))

    ; Precompute L2 scale in R11: 1/sqrt(128) for Q, 1.0 for K
    S_MOV_I             R11, F32_INV_SQRT128, CTRL_ALU(1)
    S_MOV_I             R12, F32_ONE, CTRL_ALU(6)
    S_SEL_R             R11, R11, R12, P1, CTRL_ALU(1)

    ; ch0 (R15) = h*128 + lane*4 (0..5116, step 4)
    S_SHL_I             R15, R1, 7, CTRL_ALU(6)             ; h * 128
    S_IMAD_I            R15, R3, 4, R15, CTRL_ALU(6)        ; ch0

    ; Load transposed conv_w_t[0..3, ch0..+3] via 4x coalesced LDG.E.128 -> R16..R31 (bar 0)!
    S_MOV_C0            R56, 0x170, CTRL_ALU(1)             ; conv_w_t_va
    S_MOV_C0            R57, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R15, 4, R56, CTRL_ALU(6)
    S_LDG_E_128         R16, R56, 0,     CTRL_WR(0, 1)      ; w0[0..3]
    S_LDG_E_128         R20, R56, 20480, CTRL_WR(0, 1)      ; w1[0..3]
    S_LDG_E_128         R24, R56, 40960, CTRL_WR(0, 1)      ; w2[0..3]
    S_LDG_E_128         R28, R56, 61440, CTRL_WR(0, 1)      ; w3[0..3]

    ; Select conv_st_src (R58:R59) and conv_st_dst (R8:R9) based on conv_parity (R13 & 1)!
    S_MOV_C0            R52, 0x178, CTRL_ALU(1)             ; conv_st0_va
    S_MOV_C0            R53, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x180, CTRL_ALU(1)             ; conv_st1_va
    S_MOV_C0            R55, 0x184, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    ; If parity==0: src=st0, dst=st1; else src=st1, dst=st0
    S_SEL_R             R58, R52, R54, P2, CTRL_ALU(1)
    S_SEL_R             R59, R53, R55, P2, CTRL_ALU(1)
    S_SEL_R             R8,  R54, R52, P2, CTRL_ALU(1)
    S_SEL_R             R9,  R55, R53, P2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R15, 4, R58, CTRL_ALU(1)       ; conv_st_src + ch0*4
    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8,  CTRL_ALU(6)       ; conv_st_dst + ch0*4

    ; Load initial 3-token history h0 (R32..35), h1 (R36..39), h2 (R40..43) on bar 1!
    ; Warp-uniform: t0 is a multiple of 8, so either t0==0 (conv_st_src) or t0>=8 (qkv_in[t0-3..t0-1])!
    S_ISETP_U32_I       CMP_EQ, P3, R2, 0, CTRL_YLD(13)
    S_BRA               .c3_from_st, PRED_P3, CTRL_ALU(5)

    ; t0 >= 8: h_ptr = qkv_in + ((t0 - 3)*5120 + ch0)*4
    S_IADD3_I           R52, R2, -3, RZ, CTRL_ALU(6)
    S_IMAD_I            R52, R52, 5120, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R52, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R32, R52, 0,     CTRL_WR(1, 1)      ; h0 = in[t0-3]
    S_LDG_E_128         R36, R52, 20480, CTRL_WR(1, 1)      ; h1 = in[t0-2]
    S_LDG_E_128         R40, R52, 40960, CTRL_WR(1, 2)      ; h2 = in[t0-1]
    S_BRA               .c3_hist_ok, PRED_PT, CTRL_ALU(5)

.c3_from_st:
    S_LDG_E_128         R32, R58, 0,     CTRL_WR(1, 1)      ; h0 = st_src[0]
    S_LDG_E_128         R36, R58, 20480, CTRL_WR(1, 1)      ; h1 = st_src[1]
    S_LDG_E_128         R40, R58, 40960, CTRL_WR(1, 2)      ; h2 = st_src[2]

.c3_hist_ok:
    ; Set out_ptr (R4:R5) and in_ptr (R6:R7) to [t0, ch0] (use R48 so R52:R53 live on bar 1 is untouched!)
    S_IMAD_I            R48, R2, 5120, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R48, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R48, 4, R6, CTRL_ALU(6)
    ; Preload first token h3 (t = t0) into R44..R47 (bar 4)!
    S_LDG_E_128         R44, R6, 0, CTRL_WR(4, 2)
    ; Wait w (bar 0) + h0..h2 (bar 1) = mask 3 before entering loop!
    S_MOV_I             R12, 1, CTRL_WAIT(3, 6)             ; const 1

    ; ========================================================================
    ; Pipelined Token Loop: t (R2) = t0 .. t_end (R14) - 1  (1..8 iterations)
    ; ========================================================================
.c3_lp:
    ; 1. First 3 taps: y = w0*h0 + w1*h1 + w2*h2 (overlaps h3 bar 4 load!)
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

    ; 2. Wait h3 (bar 4 = mask 16 -> also frees in_ptr R6:R7!), tap 3: y += w3*h3
    S_FFMA_R            R48, R28, R44, R48, CTRL_WAIT(16, 1)
    S_FFMA_R            R49, R29, R45, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R30, R46, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R31, R47, R51, CTRL_ALU(1)

    ; Advance t (R2) and in_ptr (R6:R7); prefetch next token into R56..R59 (bar 4) if t < t_end!
    S_IADD3_I           R2,  R2,  1,     RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R12, 20480, R6, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R2, R14, CTRL_YLD(13)   ; P0 = has_next (warp-uniform!)
    S_LDG_E_128         R56, R6, 0, CTRL_WR(4, 1), PRED_P0

    ; Shift history window: h0=h1, h1=h2, h2=h3 (R44..R47 already waited!)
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

    ; 3. 4-wide SiLU: y = y / (1 + exp(-y)) (uses bars 0..3 ONLY, overlaps next_h3 bar 4!)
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

    ; 4. Zero-divergence CTA-uniform L2-norm for Q (h<8) & K (8<=h<16) (0 SMEM, 0 BAR!)
    S_BRA               .c3_store, PRED_NP4, CTRL_ALU(5)
    S_FMUL_R            R52, R48, R48, CTRL_ALU(6)
    S_FFMA_R            R52, R49, R49, R52, CTRL_ALU(6)
    S_FFMA_R            R52, R50, R50, R52, CTRL_ALU(6)
    S_FFMA_R            R52, R51, R51, R52, CTRL_ALU(6)
    WARP_SUM_F32        R52, R53
    S_FADD_I            R52, R52, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R52, R52, CTRL_WR(0, 4)
    S_FMUL_R            R52, R52, R11, CTRL_WAIT(1, 6)      ; rsqrt(sum+eps) * scale
    S_FMUL_R            R48, R48, R52, CTRL_ALU(1)
    S_FMUL_R            R49, R49, R52, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R52, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R52, CTRL_ALU(6)

.c3_store:
    ; 5. Store bit-exact FP32 output via 128-bit STG.E.128!
    S_STG_E_128         R4, 0, R48, CTRL_RD(5, 2)
    S_BRA               .c3_exit_lp, PRED_NP0, CTRL_ALU(5)

    ; Advance out_ptr (wait STG bar 5 = mask 32) & move prefetched next_h3 (wait bar 4 = mask 16) -> R44..47
    S_IMAD_WIDE_U32_I   R4,  R12, 20480, R4, CTRL_WAIT(32, 1)
    S_MOV_R             R44, R56, CTRL_WAIT(16, 1)
    S_MOV_R             R45, R57, CTRL_ALU(1)
    S_MOV_R             R46, R58, CTRL_ALU(1)
    S_MOV_R             R47, R59, CTRL_ALU(2)
    S_BRA               .c3_lp, PRED_PT, CTRL_ALU(5)

.c3_exit_lp:
    ; 6. Race-free double-buffered conv_st save: ONLY the unique warp with t_end == B (P5)
    ;    writes its final shifted (h0, h1, h2) into conv_st_dst (disjoint from conv_st_src!).
    ;    Works identically for ANY B >= 1 (B=1, 2, 3, 5, 70, 512)!
    S_BRA               .c3_done, PRED_NP5, CTRL_ALU(5)
    S_STG_E_128         R8, 0,     R32, CTRL_RD(5, 1)
    S_STG_E_128         R8, 20480, R36, CTRL_RD(5, 1)
    S_STG_E_128         R8, 40960, R40, CTRL_RD(5, 2)

.c3_done:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3a. C6: k_nvlink_ar_f16_res_rmsnorm_f16_v2
;     Fused Barrier-in-AR + Local-Flag Push + Skew-Hiding Local Prefetch +
;     LDG.E.EF.128.SYS (or STRONG.SYS via -DAR_STRONG_PEER) + 2-Accum sum_sq!
;     grid = (B, 1, 1), block = 128 (4 warps), regs = 96 (max GP=R91 <= R93, 5 CTAs/SM!), smem = 0x400
;
;     c0[0x160] u64 out_f16_va    ([B, 5120] f16)
;     c0[0x168] u64 x_va          ([B, 5120] f32, updated in-place!)
;     c0[0x170] u64 self_part_va  ([B, 5120] f16)
;     c0[0x178] u64 peer_part_va  ([B, 5120] f16, remote GPU via NVLink 2.0)
;     c0[0x180] u64 norm_w_va     ([5120] f32)
;     c0[0x188] u64 state_va      ([+16] = u32 B, [+20] = u32 monotonic call_seq)
;     c0[0x190] u64 my_flag_va    (local G_PEER_VA + PEER_SYNC_OFF)
;     c0[0x198] u64 peer_flag_va  (remote peer.G_PEER_VA + PEER_SYNC_OFF)
;     c0[0x1a0] u64 reserved      (unused; ABI slot preserved)
;     c0[0x1a8] u32 ar_slot_id    (1..128; expected_step = call_seq*128 + ar_slot_id)
; ============================================================================
%macro AR16_CHUNK_V2 7
    ; args: ck(0..4), x_base, peer_base, self_base, wait_mask, next_self_base(or -1), next_self_bar(or -1)
    ; Unpack self (R68..R75) + peer (R76..R83) -> 16x HADD2.F32 at st=1 (last st=9) guarantees >=10c gap!
    S_F16_TO_F32_H0     R68, (%4+0), CTRL_WAIT(%5, 1)
    S_F16_TO_F32_H1     R69, (%4+0), CTRL_ALU(1)
    S_F16_TO_F32_H0     R70, (%4+1), CTRL_ALU(1)
    S_F16_TO_F32_H1     R71, (%4+1), CTRL_ALU(1)
    S_F16_TO_F32_H0     R72, (%4+2), CTRL_ALU(1)
    S_F16_TO_F32_H1     R73, (%4+2), CTRL_ALU(1)
    S_F16_TO_F32_H0     R74, (%4+3), CTRL_ALU(1)
    S_F16_TO_F32_H1     R75, (%4+3), CTRL_ALU(1)
    S_F16_TO_F32_H0     R76, (%3+0), CTRL_ALU(1)
    S_F16_TO_F32_H1     R77, (%3+0), CTRL_ALU(1)
    S_F16_TO_F32_H0     R78, (%3+1), CTRL_ALU(1)
    S_F16_TO_F32_H1     R79, (%3+1), CTRL_ALU(1)
    S_F16_TO_F32_H0     R80, (%3+2), CTRL_ALU(1)
    S_F16_TO_F32_H1     R81, (%3+2), CTRL_ALU(1)
    S_F16_TO_F32_H0     R82, (%3+3), CTRL_ALU(1)
    S_F16_TO_F32_H1     R83, (%3+3), CTRL_ALU(9)

%if %6 >= 0
    ; Prefetch self chunk (ck+2) into now-dead self_base!
    S_LDG_E_128         %6, R90, ((%1 + 2) * 2048), CTRL_WR(%7, 1)
%endif

    ; Exact FP32 sum: x_new = x + (self + peer)
    S_FADD_R            R68, R68, R76, CTRL_ALU(1)
    S_FADD_R            R69, R69, R77, CTRL_ALU(1)
    S_FADD_R            R70, R70, R78, CTRL_ALU(1)
    S_FADD_R            R71, R71, R79, CTRL_ALU(1)
    S_FADD_R            R72, R72, R80, CTRL_ALU(1)
    S_FADD_R            R73, R73, R81, CTRL_ALU(1)
    S_FADD_R            R74, R74, R82, CTRL_ALU(1)
    S_FADD_R            R75, R75, R83, CTRL_ALU(6)

    S_FADD_R            (%2+0), (%2+0), R68, CTRL_ALU(1)
    S_FADD_R            (%2+1), (%2+1), R69, CTRL_ALU(1)
    S_FADD_R            (%2+2), (%2+2), R70, CTRL_ALU(1)
    S_FADD_R            (%2+3), (%2+3), R71, CTRL_ALU(1)
    S_FADD_R            (%2+4), (%2+4), R72, CTRL_ALU(1)
    S_FADD_R            (%2+5), (%2+5), R73, CTRL_ALU(1)
    S_FADD_R            (%2+6), (%2+6), R74, CTRL_ALU(1)
    S_FADD_R            (%2+7), (%2+7), R75, CTRL_ALU(6)

    S_STG_E_128         R88, (%1 * 4096 + 0),  (%2+0), CTRL_RD(5, 1)
    S_STG_E_128         R88, (%1 * 4096 + 16), (%2+4), CTRL_RD(5, 1)

    ; 2-accumulator sum_sq (R86, R87) -> cuts serial FFMA dependency chain 2x!
%if %1 == 0
    S_FMUL_R            R86, (%2+0), (%2+0), CTRL_ALU(1)
    S_FMUL_R            R87, (%2+1), (%2+1), CTRL_ALU(6)
%else
    S_FFMA_R            R86, (%2+0), (%2+0), R86, CTRL_ALU(1)
    S_FFMA_R            R87, (%2+1), (%2+1), R87, CTRL_ALU(6)
%endif
    S_FFMA_R            R86, (%2+2), (%2+2), R86, CTRL_ALU(1)
    S_FFMA_R            R87, (%2+3), (%2+3), R87, CTRL_ALU(6)
    S_FFMA_R            R86, (%2+4), (%2+4), R86, CTRL_ALU(1)
    S_FFMA_R            R87, (%2+5), (%2+5), R87, CTRL_ALU(6)
    S_FFMA_R            R86, (%2+6), (%2+6), R86, CTRL_ALU(1)
    S_FFMA_R            R87, (%2+7), (%2+7), R87, CTRL_ALU(6)
%endmacro

align 256
k_nvlink_ar_f16_res_rmsnorm_f16_v2:
    S_S2R               R68, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R69, SR_CTAID_X, CTRL_WR(1, 1)      ; b   (0..B-1)

    S_MOV_C0            R88, 0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R89, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R90, 0x170, CTRL_ALU(1)             ; self_part_va (f16)
    S_MOV_C0            R91, 0x174, CTRL_ALU(1)
    S_MOV_C0            R84, 0x178, CTRL_ALU(1)             ; peer_part_va (f16)
    S_MOV_C0            R85, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R70, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R71, 0x18c, CTRL_ALU(6)

    ; Load B (R72) + monotonic call_seq (R73) in ONE 64-bit load!
    S_LDG_E_64          R72, R70, 16, CTRL_WR(2, 2)         ; R72=B, R73=call_seq (bar 2)
    S_NOP               CTRL_WAIT(7, 1)                     ; wait tid(0)+b(1)+B/seq(2)
    S_ISETP_U32_R       CMP_GE, P0, R69, R72, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; 0. CTA 0 tid 0: fire posted NVLink signal to PEER's local sync flag IMMEDIATELY!
    ;    (Runs BEFORE local HBM2 loads so MEMBAR_ALL_SYS has 0 pending LDGs & 0 HBM2 RTT delay!)
    S_IADD3_R           R74, R68, R69, RZ, CTRL_ALU(6)      ; tid + ctaid.x == 0 iff (cta==0 && tid==0)
    S_ISETP_U32_I       CMP_NE, P0, R74, 0, CTRL_YLD(13)
    S_BRA               .ar128_pref, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R74, 0x1a8, CTRL_ALU(1)             ; ar_slot_id (1..128)
    S_MOV_C0            R78, 0x198, CTRL_ALU(1)             ; peer_flag_va (remote HBM2)
    S_MOV_C0            R79, 0x19c, CTRL_ALU(6)
    S_IMAD_I            R75, R73, 128, R74, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R78, R75, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 inside branch!

.ar128_pref:
    S_WARPSYNC_ALL      CTRL_ALU(6)                         ; reconverge CTA 0 warp 0 cleanly!

    ; Compute elem_off (R74) = b*5120 + tid*8 & local/peer pointers
    S_IMAD_I            R75, R69, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R74, R68, 8, R75, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R88, R74, 4, R88, CTRL_ALU(1)       ; x_ptr (f32)
    S_IMAD_WIDE_U32_I   R90, R74, 2, R90, CTRL_ALU(1)       ; self_ptr (f16)
    S_IMAD_WIDE_U32_I   R84, R74, 2, R84, CTRL_ALU(6)       ; peer_ptr (f16, live through chunk 2!)

    ; 1. IMMEDIATELY issue ALL local HBM2 loads BEFORE barrier spin (hides cross-GPU GEMM skew!)
    S_LDG_E_128         R0,  R88, 0,     CTRL_WR(2, 1)
    S_LDG_E_128         R4,  R88, 16,    CTRL_WR(2, 1)
    S_LDG_E_128         R8,  R88, 4096,  CTRL_WR(2, 1)
    S_LDG_E_128         R12, R88, 4112,  CTRL_WR(2, 1)
    S_LDG_E_128         R16, R88, 8192,  CTRL_WR(2, 1)
    S_LDG_E_128         R20, R88, 8208,  CTRL_WR(2, 1)
    S_LDG_E_128         R24, R88, 12288, CTRL_WR(2, 1)
    S_LDG_E_128         R28, R88, 12304, CTRL_WR(2, 1)
    S_LDG_E_128         R32, R88, 16384, CTRL_WR(2, 1)
    S_LDG_E_128         R36, R88, 16400, CTRL_WR(2, 1)
    S_LDG_E_128         R60, R90, 0,     CTRL_WR(3, 1)      ; self_part[0] (ping bar 3)
    S_LDG_E_128         R64, R90, 2048,  CTRL_WR(4, 1)      ; self_part[1] (pong bar 4)

    ; 2. Fused Barrier Spin: ONLY tid==0 polls LOCAL my_flag_va (0 NVLink poll traffic!)
    S_ISETP_U32_I       CMP_NE, P0, R68, 0, CTRL_YLD(13)
    S_BRA               .ar128_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R74, 0x1a8, CTRL_ALU(1)             ; ar_slot_id (1..128)
    S_MOV_C0            R76, 0x190, CTRL_ALU(1)             ; my_flag_va (local HBM2/L2)
    S_MOV_C0            R77, 0x194, CTRL_ALU(6)
    S_IMAD_I            R75, R73, 128, R74, CTRL_ALU(6)     ; expected_step

.ar128_spin:
    S_LDG_E_STRONG_SYS  R80, R76, CTRL_WR(0, 4)             ; poll LOCAL L2 my_flag!
    S_ISETP_U32_R       CMP_LT, P1, R80, R75, CTRL_WAIT_YLD(1, 13)
    S_BRA               .ar128_bar, PRED_NP1, CTRL_ALU(5)   ; 0-backoff fast path if ready!
    S_NOP               CTRL_YLD(15)                        ; 60c backoff to avoid L2 thrashing
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .ar128_spin, PRED_PT, CTRL_ALU(5)

.ar128_bar:
    ; Reconverge warp 0 BEFORE BAR.SYNC under Volta ITS (prevents divergent BAR.SYNC race!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; 3. Issue ALL 5 peer_part FP16 loads (default LDG.E.EF.128.SYS; -DAR_STRONG_PEER for STRONG.SYS)
    S_AR_PEER_LDG128    R40, R84, 0,    CTRL_WR(0, 1)
    S_AR_PEER_LDG128    R44, R84, 2048, CTRL_WR(0, 1)
    S_AR_PEER_LDG128    R48, R84, 4096, CTRL_WR(1, 1)
    S_AR_PEER_LDG128    R52, R84, 6144, CTRL_WR(1, 1)
    S_AR_PEER_LDG128    R56, R84, 8192, CTRL_WR(1, 2)

    ; 4. Process all 5 chunks of 8 elements (40 elements/thread)
    AR16_CHUNK_V2 0, 0,  40, 60, 13, 60, 3
    AR16_CHUNK_V2 1, 8,  44, 64, 16, 64, 4
    AR16_CHUNK_V2 2, 16, 48, 60, 10, 60, 3
    AR16_CHUNK_V2 3, 24, 52, 64, 16, -1, -1
    AR16_CHUNK_V2 4, 32, 56, 60, 8,  -1, -1

    ; 5. Combine 2 accumulators + 4-Warp CTA Sum Reduction (bars 0..4 all dead -> reload tid/b!)
    S_FADD_R            R86, R86, R87, CTRL_ALU(6)
    S_S2R               R84, SR_TID_X,   CTRL_WR(1, 1)      ; tid (bar 1; WARP_SUM uses bar 0!)
    S_S2R               R85, SR_CTAID_X, CTRL_WR(2, 1)      ; b   (bar 2)
    WARP_SUM_F32        R86, R68
    S_SHF_R_U32_I       R69, R84, 5, CTRL_WAIT(2, 1)        ; warp_id (0..3)
    S_LOP3_I            R70, R84, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHL_I             R69, R69, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R70, 0, CTRL_YLD(13)
    S_STS               R69, 0, R86, CTRL_RD(5, 2), PRED_P1

    ; Precompute w_ptr (R90:R91) & elem_off (R85); wait bar 5 BEFORE overwriting R88:R89 (X STG addr!)
    S_MOV_C0            R90, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R91, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R90, R84, 32, R90, CTRL_ALU(1)      ; w_ptr = norm_w_va + tid*32
    S_IMAD_I            R85, R85, 5120, RZ, CTRL_WAIT(4, 6) ; b * 5120
    S_IMAD_I            R85, R84, 8, R85, CTRL_ALU(1)       ; elem_off = b*5120 + tid*8
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X STGs + STS bar 5!

    S_MOV_C0            R88, 0x160, CTRL_ALU(1)             ; out_f16_va (safe after bar 5!)
    S_MOV_C0            R89, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R88, R85, 2, R88, CTRL_ALU(1)       ; out_ptr = out_f16_va + elem_off*2

    ; Load 4 warp sums + preload chunk 0 norm_w (bar 4) in parallel with rsqrt!
    S_LDS_128           R68, RZ, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R60, R90, 0,  CTRL_WR(4, 1)
    S_LDG_E_128         R64, R90, 16, CTRL_WR(4, 2)
    S_FADD_R            R68, R68, R69, CTRL_WAIT(1, 1)
    S_FADD_R            R70, R70, R71, CTRL_ALU(6)
    S_FADD_R            R86, R68, R70, CTRL_ALU(6)
    S_FMUL_I            R86, R86, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R86, R86, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R86, R86, CTRL_WR(0, 4)   ; rms_scale (bar 0)

    ; 6. Pass 2: Scale x[0..39] * rms_scale * w[0..39] -> 5x STG.E.128 to out_f16!
    S_NOP               CTRL_WAIT(1, 1)
    %assign _ck 0
    %rep 5
        %assign _xb (_ck * 8)
        S_FMUL_R        (_xb+0), (_xb+0), R86, CTRL_ALU(1)
        S_FMUL_R        (_xb+1), (_xb+1), R86, CTRL_ALU(1)
        S_FMUL_R        (_xb+2), (_xb+2), R86, CTRL_ALU(1)
        S_FMUL_R        (_xb+3), (_xb+3), R86, CTRL_ALU(1)
        S_FMUL_R        (_xb+4), (_xb+4), R86, CTRL_ALU(1)
        S_FMUL_R        (_xb+5), (_xb+5), R86, CTRL_ALU(1)
        S_FMUL_R        (_xb+6), (_xb+6), R86, CTRL_ALU(1)
        S_FMUL_R        (_xb+7), (_xb+7), R86, CTRL_ALU(6)

        S_FMUL_R        (_xb+0), (_xb+0), R60, CTRL_WAIT(16, 1)
        S_FMUL_R        (_xb+1), (_xb+1), R61, CTRL_ALU(1)
        S_FMUL_R        (_xb+2), (_xb+2), R62, CTRL_ALU(1)
        S_FMUL_R        (_xb+3), (_xb+3), R63, CTRL_ALU(1)
        S_FMUL_R        (_xb+4), (_xb+4), R64, CTRL_ALU(1)
        S_FMUL_R        (_xb+5), (_xb+5), R65, CTRL_ALU(1)
        S_FMUL_R        (_xb+6), (_xb+6), R66, CTRL_ALU(1)
        S_FMUL_R        (_xb+7), (_xb+7), R67, CTRL_ALU(6)

        %if _ck < 4
            S_LDG_E_128 R60, R90, ((_ck + 1) * 4096 + 0),  CTRL_WR(4, 1)
            S_LDG_E_128 R64, R90, ((_ck + 1) * 4096 + 16), CTRL_WR(4, 2)
        %endif

        %if (_ck & 1) == 0
            S_NOP       CTRL_WAIT(32, 1)
            DQ_PACK4_F16 (_xb+0), (_xb+1), (_xb+2), (_xb+3), R76, R77
            DQ_PACK4_F16 (_xb+4), (_xb+5), (_xb+6), (_xb+7), R78, R79
            S_STG_E_128 R88, (_ck * 2048), R76, CTRL_RD(5, 2)
        %else
            DQ_PACK4_F16 (_xb+0), (_xb+1), (_xb+2), (_xb+3), R80, R81
            DQ_PACK4_F16 (_xb+4), (_xb+5), (_xb+6), (_xb+7), R82, R83
            S_STG_E_128 R88, (_ck * 2048), R80, CTRL_RD(5, 2)
        %endif
        %assign _ck (_ck + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3b. C6 High-Occupancy Variant: k_nvlink_ar_f16_res_rmsnorm_f16_v2_640
;     Exact same cbuf0 ABI as k_nvlink_ar_f16_res_rmsnorm_f16_v2!
;     grid = (B, 1, 1), block = 640 (20 warps, 8 elems/thread exact: 640*8=5120!)
;     regs = 48 (max GP=R43 <= R45 -> 2 CTAs/SM = 40 warps/SM = 62.5% occupancy!), smem = 0x400
; ============================================================================
align 256
k_nvlink_ar_f16_res_rmsnorm_f16_v2_640:
    S_S2R               R38, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..639)
    S_S2R               R39, SR_CTAID_X, CTRL_WR(1, 1)      ; b   (0..B-1)

    S_MOV_C0            R32, 0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R33, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x170, CTRL_ALU(1)             ; self_part_va (f16)
    S_MOV_C0            R35, 0x174, CTRL_ALU(1)
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)             ; peer_part_va (f16)
    S_MOV_C0            R37, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)

    S_LDG_E_64          R18, R16, 16, CTRL_WR(2, 2)         ; R18=B, R19=call_seq (bar 2)
    S_NOP               CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P0, R39, R18, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; 0. CTA 0 tid 0: fire posted NVLink signal to PEER's local sync flag IMMEDIATELY!
    S_IADD3_R           R20, R38, R39, RZ, CTRL_ALU(6)      ; tid + ctaid.x == 0 iff (cta==0 && tid==0)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(13)
    S_BRA               .ar640_pref, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R20, 0x1a8, CTRL_ALU(1)             ; ar_slot_id
    S_MOV_C0            R24, 0x198, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R25, 0x19c, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 128, R20, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R24, R21, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 inside branch!

.ar640_pref:
    S_WARPSYNC_ALL      CTRL_ALU(6)                         ; reconverge CTA 0 warp 0 cleanly!

    ; elem_off (R42) = b*5120 + tid*8
    S_IMAD_I            R20, R39, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R42, R38, 8, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 4, R32, CTRL_ALU(1)       ; x_ptr (f32)
    S_IMAD_WIDE_U32_I   R34, R42, 2, R34, CTRL_ALU(1)       ; self_ptr (f16)
    S_IMAD_WIDE_U32_I   R36, R42, 2, R36, CTRL_ALU(6)       ; peer_ptr (f16)

    ; 1. Issue ALL local HBM2 loads BEFORE barrier spin (hides cross-GPU skew!)
    S_LDG_E_128         R0, R32, 0,  CTRL_WR(2, 1)          ; X[0..3] (bar 2)
    S_LDG_E_128         R4, R32, 16, CTRL_WR(2, 1)          ; X[4..7] (bar 2)
    S_LDG_E_128         R8, R34, 0,  CTRL_WR(3, 1)          ; self_part[0..7] f16 (bar 3)

    ; 2. Fused Barrier Spin: ONLY tid==0 polls LOCAL my_flag_va!
    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_BRA               .ar640_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R20, 0x1a8, CTRL_ALU(1)             ; ar_slot_id
    S_MOV_C0            R22, 0x190, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R23, 0x194, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 128, R20, CTRL_ALU(6)     ; expected_step

.ar640_spin:
    S_LDG_E_STRONG_SYS  R26, R22, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R26, R21, CTRL_WAIT_YLD(1, 13)
    S_BRA               .ar640_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .ar640_spin, PRED_PT, CTRL_ALU(5)

.ar640_bar:
    ; Reconverge warp 0 BEFORE BAR.SYNC under Volta ITS (prevents divergent BAR.SYNC race!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; 3. Issue peer_part FP16 load (bar 0) + preload norm_w pointers!
    S_AR_PEER_LDG128    R12, R36, 0, CTRL_WR(0, 2)          ; peer_part[0..7] f16 (bar 0)

    ; Wait peer(0) + X(2) + self(3) = mask 13 -> unpack 16x HADD2.F32 (>=10c gap!)
    S_F16_TO_F32_H0     R16, R8,  CTRL_WAIT(13, 1)
    S_F16_TO_F32_H1     R17, R8,  CTRL_ALU(1)
    S_F16_TO_F32_H0     R18, R9,  CTRL_ALU(1)
    S_F16_TO_F32_H1     R19, R9,  CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R10, CTRL_ALU(1)
    S_F16_TO_F32_H1     R21, R10, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R11, CTRL_ALU(1)
    S_F16_TO_F32_H0     R24, R12, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R12, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R13, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R13, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R14, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R14, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R15, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R15, CTRL_ALU(9)

    ; Exact FP32 sum: x_new = x + (self + peer)
    S_FADD_R            R16, R16, R24, CTRL_ALU(1)
    S_FADD_R            R17, R17, R25, CTRL_ALU(1)
    S_FADD_R            R18, R18, R26, CTRL_ALU(1)
    S_FADD_R            R19, R19, R27, CTRL_ALU(1)
    S_FADD_R            R20, R20, R28, CTRL_ALU(1)
    S_FADD_R            R21, R21, R29, CTRL_ALU(1)
    S_FADD_R            R22, R22, R30, CTRL_ALU(1)
    S_FADD_R            R23, R23, R31, CTRL_ALU(6)

    S_FADD_R            R0, R0, R16, CTRL_ALU(1)
    S_FADD_R            R1, R1, R17, CTRL_ALU(1)
    S_FADD_R            R2, R2, R18, CTRL_ALU(1)
    S_FADD_R            R3, R3, R19, CTRL_ALU(1)
    S_FADD_R            R4, R4, R20, CTRL_ALU(1)
    S_FADD_R            R5, R5, R21, CTRL_ALU(1)
    S_FADD_R            R6, R6, R22, CTRL_ALU(1)
    S_FADD_R            R7, R7, R23, CTRL_ALU(6)

    S_STG_E_128         R32, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R32, 16, R4, CTRL_RD(5, 1)

    ; 2-accumulator sum_sq (R40, R41)
    S_FMUL_R            R40, R0, R0, CTRL_ALU(1)
    S_FMUL_R            R41, R1, R1, CTRL_ALU(6)
    S_FFMA_R            R40, R2, R2, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R3, R3, R41, CTRL_ALU(6)
    S_FFMA_R            R40, R4, R4, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R5, R5, R41, CTRL_ALU(6)
    S_FFMA_R            R40, R6, R6, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R7, R7, R41, CTRL_ALU(6)
    S_FADD_R            R40, R40, R41, CTRL_ALU(6)

    ; 20-Warp CTA Sum Reduction -> SMEM[0..76] (80 bytes << 0x400!)
    WARP_SUM_F32        R40, R16
    S_SHF_R_U32_I       R43, R38, 5, CTRL_ALU(1)            ; warp_id (0..19)
    S_LOP3_I            R17, R38, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHL_I             R43, R43, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R17, 0, CTRL_YLD(13)
    S_STS               R43, 0, R40, CTRL_RD(5, 2), PRED_P1

    ; Preload norm_w_va (R34:R35) before BAR.SYNC; wait bar 5 BEFORE reusing R32:R33 (X STG addr!)
    S_MOV_C0            R34, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R35, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R38, 32, R34, CTRL_ALU(1)      ; w_ptr = norm_w_va + tid*32
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X STGs + STS bar 5!

    S_MOV_C0            R32, 0x160, CTRL_ALU(1)             ; out_f16_va (safe after bar 5!)
    S_MOV_C0            R33, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 2, R32, CTRL_ALU(1)       ; out_ptr = out_f16_va + elem_off*2

    ; Load all 20 warp sums (SMEM[0..76], bar 0) + 8 norm_w floats (R8..R15, bar 4) in parallel!
    S_LDG_E_128         R8,  R34, 0,  CTRL_WR(4, 1)
    S_LDG_E_128         R12, R34, 16, CTRL_WR(4, 1)
    S_LDS_128           R16, RZ, 0,   CTRL_WR(0, 1)         ; warps 0..3
    S_LDS_128           R20, RZ, 16,  CTRL_WR(0, 1)         ; warps 4..7
    S_LDS_128           R24, RZ, 32,  CTRL_WR(0, 1)         ; warps 8..11
    S_LDS_128           R28, RZ, 48,  CTRL_WR(0, 1)         ; warps 12..15
    S_LDS_128           R36, RZ, 64,  CTRL_WR(0, 2)         ; warps 16..19 (R36..R39 now free!)

    ; Binary tree reduction of 20 floats -> R40
    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_ALU(1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(1)
    S_FADD_R            R36, R36, R37, CTRL_ALU(1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)

    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(1)
    S_FADD_R            R24, R24, R26, CTRL_ALU(1)
    S_FADD_R            R28, R28, R30, CTRL_ALU(1)
    S_FADD_R            R36, R36, R38, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_ALU(1)
    S_FADD_R            R24, R24, R28, CTRL_ALU(6)
    S_FADD_R            R16, R16, R24, CTRL_ALU(6)
    S_FADD_R            R40, R16, R36, CTRL_ALU(6)

    S_FMUL_I            R40, R40, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R40, R40, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R40, R40, CTRL_WR(0, 4)   ; rms_scale (bar 0)

    ; Pass 2: Scale x[0..7] * rms_scale * w[0..7] -> 1x STG.E.128 to out_f16!
    S_FMUL_R            R0, R0, R40, CTRL_WAIT(1, 1)        ; wait rms_scale bar 0
    S_FMUL_R            R1, R1, R40, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R40, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R40, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R40, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R40, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R40, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R40, CTRL_ALU(6)

    S_FMUL_R            R0, R0, R8,  CTRL_WAIT(16, 1)       ; wait norm_w bar 4
    S_FMUL_R            R1, R1, R9,  CTRL_ALU(1)
    S_FMUL_R            R2, R2, R10, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R11, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R12, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R13, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R14, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R15, CTRL_ALU(6)

    DQ_PACK4_F16        R0, R1, R2, R3, R16, R17
    DQ_PACK4_F16        R4, R5, R6, R7, R18, R19
    S_STG_E_128         R32, 0, R16, CTRL_RD(5, 2)

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3c. C6 Layer-63 Final AR: k_nvlink_allreduce_batch_add_v2
;     Fused Barrier-in-AR for Layer 63 AR #2 (FP32 partials -> X += self + peer).
;     Eliminates the 128th k_nvlink_barrier_only QMD & keeps call_seq monotonic!
;     grid = (64, 1, 1), block = 256, regs = 40 (max GP=R35 <= R37), smem = 0x400
;
;     c0[0x160] u64 x_va          ([B, dim] f32, updated in-place)
;     c0[0x168] u64 self_part_va  ([B, dim] f32)
;     c0[0x170] u64 peer_part_va  ([B, dim] f32, remote GPU via NVLink 2.0)
;     c0[0x178] u64 state_va      ([+16] = u32 B, [+20] = u32 monotonic call_seq)
;     c0[0x180] u32 dim           (5120)
;     c0[0x188] u64 my_flag_va    (local G_PEER_VA + PEER_SYNC_OFF)
;     c0[0x190] u64 peer_flag_va  (remote peer.G_PEER_VA + PEER_SYNC_OFF)
;     c0[0x198] u32 ar_slot_id    (128; expected_step = call_seq*128 + ar_slot_id)
; ============================================================================
align 256
k_nvlink_allreduce_batch_add_v2:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; cta (0..63)

    S_MOV_C0            R2,  0x160, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)             ; self_part_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; peer_part_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R30, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(6)             ; dim (5120)

    S_LDG_E_64          R28, R30, 16, CTRL_WR(2, 2)         ; R28=B, R29=call_seq (bar 2)
    S_IMAD_I            R9,  R1, 256, R0, CTRL_WAIT(3, 6)   ; cta*256 + tid
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)             ; i = (cta*256 + tid)*4
    S_IMAD_R            R8,  R28, R8, RZ, CTRL_WAIT(4, 6)   ; total = B * dim

    ; 0. CTA 0 tid 0: fire posted NVLink signal to PEER's local sync flag IMMEDIATELY!
    S_IADD3_R           R30, R0, R1, RZ, CTRL_ALU(6)        ; tid + cta == 0 iff (cta==0 && tid==0)
    S_ISETP_U32_I       CMP_NE, P0, R30, 0, CTRL_YLD(13)
    S_BRA               .arb2_pref, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R30, 0x198, CTRL_ALU(1)             ; ar_slot_id (128)
    S_MOV_C0            R34, 0x190, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R35, 0x194, CTRL_ALU(6)
    S_IMAD_I            R31, R29, 128, R30, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R34, R31, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 inside branch!

.arb2_pref:
    S_WARPSYNC_ALL      CTRL_ALU(6)                         ; reconverge CTA 0 warp 0 cleanly!

    ; Precompute iter-0 pointers (R10:11=x, R12:13=self, R14:15=peer) & prefetch local X + self BEFORE barrier!
    S_ISETP_U32_R       CMP_LT, P2, R9, R8, CTRL_ALU(1)     ; P2 = (i < total) for iter 0
    S_IMAD_WIDE_U32_I   R10, R9, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R9, 4, R6, CTRL_ALU(10)        ; >=13c P2 predicate RAW margin before @P2 LDG!
    S_LDG_E_128         R16, R10, 0, CTRL_WR(3, 1), PRED_P2 ; prefetch iter-0 X (bar 3)
    S_LDG_E_128         R20, R12, 0, CTRL_WR(4, 1), PRED_P2 ; prefetch iter-0 self (bar 4)

    ; Fused Barrier Spin: ONLY tid==0 polls LOCAL my_flag_va!
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .arb2_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R30, 0x198, CTRL_ALU(1)             ; ar_slot_id (128)
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R33, 0x18c, CTRL_ALU(6)
    S_IMAD_I            R31, R29, 128, R30, CTRL_ALU(6)     ; expected_step

.arb2_spin:
    S_LDG_E_STRONG_SYS  R28, R32, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R28, R31, CTRL_WAIT_YLD(1, 13)
    S_BRA               .arb2_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .arb2_spin, PRED_PT, CTRL_ALU(5)

.arb2_bar:
    ; Reconverge warp 0 BEFORE BAR.SYNC under Volta ITS (prevents divergent BAR.SYNC race!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Finish iter 0 (uses already-prefetched X in R16..19 [bar 3] & self in R20..23 [bar 4]!)
    S_BRA               .arb2_done, PRED_NP2, CTRL_ALU(5)
    S_AR_PEER_LDG128    R24, R14, 0, CTRL_WR(2, 4)          ; iter-0 peer (bar 2)

    S_FADD_R            R20, R20, R24, CTRL_WAIT(20, 1)     ; wait peer(2) + self(4) = mask 20
    S_FADD_R            R21, R21, R25, CTRL_ALU(1)
    S_FADD_R            R22, R22, R26, CTRL_ALU(1)
    S_FADD_R            R23, R23, R27, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_WAIT(8, 1)      ; wait X(3) = mask 8
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    S_STG_E_128         R10, 0, R16, CTRL_RD(5, 2)
    S_IADD3_I           R9, R9, 65536, RZ, CTRL_ALU(6)

    ; Remaining grid-stride iterations (i = i0 + 65536, ...)
.arb2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_BRA               .arb2_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R10, R9, 4, R2, CTRL_WAIT(32, 1)    ; wait prev STG bar 5
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R9, 4, R6, CTRL_ALU(6)

    S_LDG_E_128         R16, R10, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R12, 0, CTRL_WR(1, 1)
    S_AR_PEER_LDG128    R24, R14, 0, CTRL_WR(2, 4)

    S_FADD_R            R20, R20, R24, CTRL_WAIT(6, 1)      ; wait self(1) + peer(2)
    S_FADD_R            R21, R21, R25, CTRL_ALU(1)
    S_FADD_R            R22, R22, R26, CTRL_ALU(1)
    S_FADD_R            R23, R23, R27, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_WAIT(1, 1)      ; wait X(0)
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    S_STG_E_128         R10, 0, R16, CTRL_RD(5, 2)
    S_IADD3_I           R9, R9, 65536, RZ, CTRL_ALU(6)
    S_BRA               .arb2_lp, PRED_PT, CTRL_ALU(5)

.arb2_done:
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 4. C7: k_rmsnorm_swiglu_heads_4w_f16_q38
;    4-Warp Vectorized Per-128-Head RMSNorm(y, ssm_norm, eps=1e-6) * SiLU(z) -> FP16!
;    4x fewer CTAs dispatched (3,072 vs 12,288 @ B=512), 100% occupancy (64 warps/SM),
;    bit-exact FP32 input & identical arithmetic order to k_rmsnorm_swiglu_heads_f16_q38!
;
;    grid = (6, B, 1), block = 128 (4 warps = 4 heads/CTA -> 6*4 = 24 V-heads!)
;    regs = 32 (max GP=R27 <= R29 -> 16 CTAs/SM = 64 warps/SM = true 100% occupancy!), smem = 0x400
;    c0[0x160] u64 out_f16_va    ([B, 3072] f16)
;    c0[0x168] u64 y_f32_va      ([B, 3072] f32)
;    c0[0x170] u64 z_f32_va      ([B, 3072] f32)
;    c0[0x178] u64 ssm_norm_va   ([128] f32)
;    c0[0x180] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_rmsnorm_swiglu_heads_4w_f16_q38:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h_blk (0..5)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t     (0..B-1)
    S_S2R               R3, SR_TID_X,   CTRL_WR(4, 1)       ; tid   (0..127)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; y_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; z_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; ssm_norm_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    S_LDG_E             R14, R12, 16, CTRL_WR(3, 2)         ; B (bar 3)
    S_ISETP_U32_R       CMP_GE, P0, R2, R14, CTRL_WAIT_YLD(12, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; vh (R1) = h_blk*4 + (tid >> 5)  (0..23)
    S_SHF_R_U32_I       R3,  R3, 5, CTRL_WAIT(16, 6)        ; warp_id (0..3)
    S_IMAD_I            R1,  R1, 4, R3, CTRL_WAIT(2, 6)     ; vh (0..23)

    ; idx = t*3072 + vh*128 + lane*4
    S_IMAD_I            R15, R2, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 128, R15, CTRL_ALU(6)
    S_IMAD_I            R15, R0, 4,   R15, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R4,  R15, 2,  R4,  CTRL_ALU(1)      ; out_f16 ptr
    S_IMAD_WIDE_U32_I   R6,  R15, 4,  R6,  CTRL_ALU(1)      ; y ptr
    S_IMAD_WIDE_U32_I   R8,  R15, 4,  R8,  CTRL_ALU(1)      ; z ptr
    S_IMAD_WIDE_U32_I   R10, R0,  16, R10, CTRL_ALU(6)      ; ssm_norm[lane*4..+3]

    S_LDG_E_128         R16, R6,  0, CTRL_WR(0, 1)          ; y[0..3] (bar 0)
    S_LDG_E_128         R20, R8,  0, CTRL_WR(1, 1)          ; z[0..3] (bar 1)
    S_LDG_E_128_NC      R24, R10, 0, CTRL_WR(2, 4)          ; w[0..3] (bar 2, read-only L1!)

    ; Bit-exact RMSNorm(y, eps=1e-6, dim=128) — reuses dead R0..R3 so max GP = R27 (true regs=32!)
    S_FMUL_R            R0, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R0, R17, R17, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R18, R18, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R19, R19, R0, CTRL_ALU(6)
    WARP_SUM_F32        R0, R1
    S_FMUL_I            R0, R0, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R0, R0, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)     ; rms_scale (bar 0)

    ; y_norm = y * rms * w
    S_FMUL_R            R16, R16, R0, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R0, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R0, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R0, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R24, CTRL_WAIT(4, 1)      ; wait w bar 2
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(6)

    ; Bit-exact SiLU(z) = z / (1 + exp(-z)) (wait z bar 1)
    S_FMUL_I            R0, R20, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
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

    DQ_PACK4_F16        R16, R17, R18, R19, R0, R1
    S_STG_E_64          R4, 0, R0, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
