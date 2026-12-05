; ============================================================================
; kernels_q3_conv_ab_sm70.asm - Experiment Q3:
;   1. k_conv4_silu_par_q38     (2D parallel causal Conv1D k=4 + SiLU over B!)
;   2. k_conv4_save_state_q38   (Race-free conv_state[3, 5120] shift for any B>=1)
;   3. k_alpha_beta_fused_q38   (5-in-1 fused Q8_0 ssm_alpha + ssm_beta + Kahan
;                                softplus + exp + sigmoid, 3072 CTAs at B=512!)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
; ============================================================================

global k_conv4_silu_par_q38
global k_conv4_save_state_q38
global k_alpha_beta_fused_q38

; ============================================================================
; 1. k_conv4_silu_par_q38
;    Read-only on conv_st & qkv_in; splits B into 16-token chunks -> 1280 CTAs
;    at B=512 (32x more parallelism than serial 40-CTA Q0 conv4!).
;
;    grid = (40, ceil(B/16), 1), block = 128, regs = 40, smem = 0x400
;    c0[0x160] u64 qkv_out_va    ([B, 5120] f32)
;    c0[0x168] u64 qkv_in_va     ([B, 5120] f32)
;    c0[0x170] u64 conv_w_va     ([5120, 4] f32)
;    c0[0x178] u64 conv_st_va    ([3, 5120] f32)
;    c0[0x180] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_conv4_silu_par_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; ch_blk (0..39)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t_blk
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; qkv_in_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; conv_w_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; conv_st_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    S_LDG_E             R14, R12, 16, CTRL_WR(3, 1)         ; B (bar 3)
    S_IMAD_I            R15, R1, 128, R0, CTRL_WAIT(7, 6)   ; ch (0..5119)
    S_SHL_I             R24, R2, 4, CTRL_ALU(6)             ; t0 = t_blk * 16

    ; Exit if t0 >= B
    S_ISETP_U32_R       CMP_GE, P0, R24, R14, CTRL_WAIT_YLD(8, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; t_end (R14) = min(t0 + 16, B)
    S_IADD3_I           R28, R24, 16, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R14, R14, R28, CTRL_ALU(6)

    ; Load w0..w3 (R16..R19) from conv_w_va + ch*16
    S_IMAD_WIDE_U32_I   R8, R15, 16, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R8, 0, CTRL_WR(0, 1)

    ; Base channel pointers: conv_st + ch*4 (R10:11), qkv_in + ch*4 (R28:29)
    S_IMAD_WIDE_U32_I   R10, R15, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R15, 4, R6,  CTRL_ALU(6)

    ; Load initial history h0 (t0-3), h1 (t0-2), h2 (t0-1):
    ;   If t0 == 0 (ctaid.y == 0): read conv_st[0..2, ch]
    ;   Else (t0 >= 16 >= 3!): read qkv_in[t0-3, t0-2, t0-1, ch]!
    S_ISETP_U32_I       CMP_EQ, P1, R24, 0, CTRL_YLD(13)
    S_BRA               .cvp_st, PRED_P1, CTRL_ALU(5)

    ; t0 >= 16: h_ptr = qkv_in_ch + (t0 - 3) * 20480
    S_IADD3_I           R30, R24, -3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R30, 20480, R28, CTRL_ALU(6)
    S_LDG_E             R20, R30, 0,     CTRL_WR(1, 1)      ; qkv_in[t0-3]
    S_LDG_E             R21, R30, 20480, CTRL_WR(1, 1)      ; qkv_in[t0-2]
    S_LDG_E             R22, R30, 40960, CTRL_WR(1, 2)      ; qkv_in[t0-1]
    S_BRA               .cvp_go, PRED_PT, CTRL_ALU(5)

.cvp_st:
    S_LDG_E             R20, R10, 0,     CTRL_WR(1, 1)      ; conv_st[0]
    S_LDG_E             R21, R10, 20480, CTRL_WR(1, 1)      ; conv_st[1]
    S_LDG_E             R22, R10, 40960, CTRL_WR(1, 2)      ; conv_st[2]

.cvp_go:
    ; Set qkv_out (R4:5) and qkv_in (R6:7) to [t0, ch]
    S_IMAD_I            R32, R24, 5120, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R32, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R32, 4, R6, CTRL_ALU(1)
    S_MOV_I             R25, 1, CTRL_WAIT(3, 6)             ; wait w(bar 0) + h0..2(bar 1)

.cvp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R24, R14, CTRL_YLD(13)
    S_BRA               .cvp_done, PRED_P0, CTRL_ALU(5)

    S_LDG_E             R23, R6, 0, CTRL_WR(0, 1)           ; h3 = qkv_in[t, ch]
    S_FMUL_R            R26, R16, R20, CTRL_ALU(6)
    S_FFMA_R            R26, R17, R21, R26, CTRL_ALU(6)
    S_FFMA_R            R26, R18, R22, R26, CTRL_ALU(6)
    S_FFMA_R            R26, R19, R23, R26, CTRL_WAIT(1, 6)

    S_FMUL_I            R27, R26, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(1, 4)
    S_FADD_I            R27, R27, F32_ONE, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_RCP, R27, R27, CTRL_WR(1, 4)
    S_FMUL_R            R26, R26, R27, CTRL_WAIT(2, 6)

    S_STG_E             R4, 0, R26, CTRL_RD(5, 2)
    S_MOV_R             R20, R21, CTRL_ALU(1)
    S_MOV_R             R21, R22, CTRL_ALU(1)
    S_MOV_R             R22, R23, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R25, 20480, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R25, 20480, R4, CTRL_WAIT(32, 1)
    S_IADD3_I           R24, R24, 1, RZ, CTRL_ALU(6)
    S_BRA               .cvp_lp, PRED_PT, CTRL_ALU(5)

.cvp_done:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 2. k_conv4_save_state_q38
;    Updates conv_st[0..2, ch] after k_conv4_silu_par_q38 finishes.
;    Handles B=1 ([st1,st2,in0]), B=2 ([st2,in0,in1]), B>=3 ([in_{B-3..B-1}])!
;    grid = (40, 1, 1), block = 128, regs = 32, smem = 0x400
;    c0[0x160] u64 conv_st_va    ([3, 5120] f32)
;    c0[0x168] u64 qkv_in_va     ([B, 5120] f32)
;    c0[0x170] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_conv4_save_state_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; conv_st_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; qkv_in_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)

    S_LDG_E             R10, R8, 16, CTRL_WR(2, 1)          ; B (bar 2)
    S_IMAD_I            R11, R1, 128, R0, CTRL_WAIT(3, 6)   ; ch (0..5119)
    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, CTRL_ALU(1)         ; &conv_st[0, ch]
    S_IMAD_WIDE_U32_I   R6, R11, 4, R6, CTRL_ALU(6)         ; &qkv_in[0, ch]

    S_ISETP_U32_I       CMP_GE, P0, R10, 3, CTRL_WAIT_YLD(4, 13)
    S_BRA               .cvs_ge3, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_EQ, P1, R10, 2, CTRL_YLD(13)
    S_BRA               .cvs_eq2, PRED_P1, CTRL_ALU(5)

    ; B == 1: [st1, st2, in0]
    S_LDG_E             R16, R4, 20480, CTRL_WR(0, 1)
    S_LDG_E             R17, R4, 40960, CTRL_WR(0, 1)
    S_LDG_E             R18, R6, 0,     CTRL_WR(0, 2)
    S_BRA               .cvs_st, PRED_PT, CTRL_ALU(5)

.cvs_eq2:
    ; B == 2: [st2, in0, in1]
    S_LDG_E             R16, R4, 40960, CTRL_WR(0, 1)
    S_LDG_E             R17, R6, 0,     CTRL_WR(0, 1)
    S_LDG_E             R18, R6, 20480, CTRL_WR(0, 2)
    S_BRA               .cvs_st, PRED_PT, CTRL_ALU(5)

.cvs_ge3:
    ; B >= 3: [in_{B-3}, in_{B-2}, in_{B-1}]
    S_IADD3_I           R12, R10, -3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 20480, R6, CTRL_ALU(6)
    S_LDG_E             R16, R6, 0,     CTRL_WR(0, 1)
    S_LDG_E             R17, R6, 20480, CTRL_WR(0, 1)
    S_LDG_E             R18, R6, 40960, CTRL_WR(0, 2)

.cvs_st:
    S_STG_E             R4, 0,     R16, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E             R4, 20480, R17, CTRL_RD(5, 1)
    S_STG_E             R4, 40960, R18, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 3. k_alpha_beta_fused_q38
;    5-in-1 Fused GDN Gate Kernel:
;      Replaces (dq_alpha + gemm_alpha + dq_beta + gemm_beta + delta_gates)!
;      Directly reads raw GGUF Q8_0 ssm_alpha[24, 5120] & ssm_beta[24, 5120]
;      and X_f16[B, 5120] ONCE per token, computes alpha & beta dot products
;      across 20 superblocks (5120 dims, 100% coalesced LDG.E.128 on X_f16!),
;      and writes exact Kahan softplus -> g = exp(A*sp) into sa[t, vh] and
;      sigmoid(beta) into sb[t, vh]!
;
;    grid = (24, ceil(B/4), 1), block = 128 (4 warps = 4 tokens/CTA), regs = 48
;    c0[0x160] u64 sa_va         ([B, 64] f32)
;    c0[0x168] u64 sb_va         ([B, 64] f32)
;    c0[0x170] u64 w_alpha_va    ([24, 5440B] raw Q8_0)
;    c0[0x178] u64 w_beta_va     ([24, 5440B] raw Q8_0)
;    c0[0x180] u64 x_f16_va      ([B, 5120] f16)
;    c0[0x188] u64 acoef_va      ([24] f32)
;    c0[0x190] u64 dt_va         ([24] f32)
;    c0[0x198] u64 state_va      ([+16] = B)
; ============================================================================
; Helper macro: unpack 8 signed s8 weights from 4 u16 regs (%1..%4) and dot with X (%5..%5+7) -> acc (%6) * d (%7)
; Uses scratch R36..R43!
%macro Q8_DOT8_F32 7
    ; Low 4 weights (bytes from %1, %2)
    S_LOP3_I            R36, %1, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, %1, 8,    CTRL_ALU(1)
    S_LOP3_I            R38, %2, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R39, %2, 8,    CTRL_ALU(6)
    S_LOP3_I            R36, R36, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R36, R36, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R37, R37, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R38, R38, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R39, R39, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R37, R37, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R38, R38, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R39, R39, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R40, R36, (%5+0), CTRL_ALU(6)
    S_FFMA_R            R40, R37, (%5+1), R40, CTRL_ALU(6)
    S_FFMA_R            R40, R38, (%5+2), R40, CTRL_ALU(6)
    S_FFMA_R            R40, R39, (%5+3), R40, CTRL_ALU(6)

    ; High 4 weights (bytes from %3, %4)
    S_LOP3_I            R36, %3, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, %3, 8,    CTRL_ALU(1)
    S_LOP3_I            R38, %4, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R39, %4, 8,    CTRL_ALU(6)
    S_LOP3_I            R36, R36, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R36, R36, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R37, R37, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R38, R38, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R39, R39, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R37, R37, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R38, R38, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R39, R39, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FFMA_R            R40, R36, (%5+4), R40, CTRL_ALU(6)
    S_FFMA_R            R40, R37, (%5+5), R40, CTRL_ALU(6)
    S_FFMA_R            R40, R38, (%5+6), R40, CTRL_ALU(6)
    S_FFMA_R            R40, R39, (%5+7), R40, CTRL_ALU(6)

    S_FFMA_R            %6, R40, %7, %6, CTRL_ALU(1)
%endmacro

align 256
k_alpha_beta_fused_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; vh (0..23)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; tok_blk
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R4,  0x170, CTRL_ALU(1)             ; w_alpha_va
    S_MOV_C0            R5,  0x174, CTRL_ALU(1)
    S_MOV_C0            R6,  0x178, CTRL_ALU(1)             ; w_beta_va
    S_MOV_C0            R7,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x19c, CTRL_ALU(6)

    S_LDG_E             R12, R10, 16, CTRL_WR(4, 1)         ; B (bar 4)
    S_SHF_R_U32_I       R13, R0, 5, CTRL_WAIT(15, 6)        ; warp_id (0..3)
    S_IMAD_I            R13, R2, 4, R13, CTRL_ALU(6)        ; t = tok_blk*4 + warp_id

    S_ISETP_U32_R       CMP_GE, P0, R13, R12, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; sub (R14) = lane >> 2 (0..7), j8 (R15) = (lane & 3) * 8 (0,8,16,24)
    S_SHF_R_U32_I       R14, R3, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R15, R15, 3, CTRL_ALU(6)

    ; wa_ptr (R4:5) = w_alpha_va + vh*5440 + sub*34   (q_ptr = wa_ptr + j8 + 2!)
    ; wb_ptr (R6:7) = w_beta_va  + vh*5440 + sub*34
    S_IMAD_I            R12, R1, 5440, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R14, 34, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R12, 1, R6, CTRL_ALU(6)
    ; Also pre-offset wa_q_ptr (R10:11) & wb_q_ptr (R14:15) by j8 (load at +2,+4,+6,+8!)
    S_IMAD_WIDE_U32_I   R10, R15, 1, R4, CTRL_ALU(1)        ; wa_q_ptr
    S_IMAD_WIDE_U32_I   R14, R15, 1, R6, CTRL_ALU(1)        ; wb_q_ptr

    ; x_ptr (R8:9) = x_f16_va + (t*5120 + (lane >> 2)*32 + j8) * 2
    ; Note: (lane >> 2)*32 + (lane & 3)*8 = lane * 8 !! (SUPER CLEAN!)
    S_IMAD_I            R12, R13, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R3, 8, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R12, 2, R8, CTRL_ALU(6)

    S_MOV_I             R34, 0, CTRL_ALU(1)                 ; acc_a = 0.0f
    S_MOV_I             R35, 0, CTRL_ALU(1)                 ; acc_b = 0.0f
    S_MOV_I             R12, 0, CTRL_ALU(1)                 ; sb = 0
    S_MOV_I             R33, 1, CTRL_ALU(6)                 ; const 1

.abf_lp:
    S_ISETP_U32_I       CMP_GE, P1, R12, 20, CTRL_YLD(13)
    S_BRA               .abf_red, PRED_P1, CTRL_ALU(5)

    ; 1. Load 8 FP16 activations (1x LDG.E.128 -> R24..R27) + wa d/q + wb d/q!
    S_LDG_E_128         R24, R8,  0, CTRL_WR(0, 1)          ; X_f16[0..7] (bar 0)
    S_LDG_E_U16         R32, R4,  0, CTRL_WR(1, 1)          ; da_f16 (bar 1)
    S_LDG_E_U16         R28, R10, 2, CTRL_WR(1, 1)          ; qa[0,1]
    S_LDG_E_U16         R29, R10, 4, CTRL_WR(1, 1)          ; qa[2,3]
    S_LDG_E_U16         R30, R10, 6, CTRL_WR(1, 1)          ; qa[4,5]
    S_LDG_E_U16         R31, R10, 8, CTRL_WR(1, 2)          ; qa[6,7]

    ; Unpack 8 FP16 X -> R16..R23 (wait X bar 0!)
    S_F16_TO_F32_H0     R16, R24, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R17, R24, CTRL_ALU(1)
    S_F16_TO_F32_H0     R18, R25, CTRL_ALU(1)
    S_F16_TO_F32_H1     R19, R25, CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R26, CTRL_ALU(1)
    S_F16_TO_F32_H1     R21, R26, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R27, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R27, CTRL_ALU(1)

    ; Unpack da_f16 -> R32 (wait bar 1!) AND issue wb loads (bar 2) overlapped!
    S_F16_TO_F32_H0     R32, R32, CTRL_WAIT(2, 1)
    S_LDG_E_U16         R24, R6,  0, CTRL_WR(2, 1)          ; db_f16 (bar 2)
    S_LDG_E_U16         R25, R14, 2, CTRL_WR(2, 1)          ; qb[0,1]
    S_LDG_E_U16         R26, R14, 4, CTRL_WR(2, 1)          ; qb[2,3]
    S_LDG_E_U16         R27, R14, 6, CTRL_WR(2, 1)          ; qb[4,5]
    S_LDG_E_U16         R41, R14, 8, CTRL_WR(2, 6)          ; qb[6,7] (9c+ after HADD2!)

    ; Alpha dot8 -> acc_a (R34)
    Q8_DOT8_F32         R28, R29, R30, R31, R16, R34, R32

    ; Unpack db_f16 -> R32 (wait bar 2!) and advance pointers while HADD2 resolves (>=9c!)
    S_F16_TO_F32_H0     R32, R24, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R4,  R33, 272, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R33, 272, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R33, 272, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R33, 272, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R33, 512, R8,  CTRL_ALU(1)
    S_IADD3_I           R12, R12, 1, RZ, CTRL_ALU(4)        ; >=9c since HADD2 R32!

    ; Beta dot8 -> acc_b (R35)
    Q8_DOT8_F32         R25, R26, R27, R41, R16, R35, R32
    S_BRA               .abf_lp, PRED_PT, CTRL_ALU(5)

.abf_red:
    ; Reduce acc_a (R34) and acc_b (R35) across 32 lanes
    WARP_SUM_F32        R34, R36
    WARP_SUM_F32        R35, R36

    ; Only lane 0 runs exact Kahan softplus + exp + sigmoid and writes sa[t, vh], sb[t, vh]!
    S_ISETP_U32_I       CMP_NE, P2, R3, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sa_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sb_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x188, CTRL_ALU(1)             ; acoef_va
    S_MOV_C0            R9,  0x18c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)             ; dt_va
    S_MOV_C0            R11, 0x194, CTRL_ALU(6)

    S_IMAD_I            R12, R13, 64, R1, CTRL_ALU(6)       ; t*64 + vh
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4,  CTRL_ALU(1)       ; &sa[t, vh]
    S_IMAD_WIDE_U32_I   R6,  R12, 4, R6,  CTRL_ALU(1)       ; &sb[t, vh]
    S_IMAD_WIDE_U32_I   R8,  R1,  4, R8,  CTRL_ALU(1)       ; &A[vh]
    S_IMAD_WIDE_U32_I   R10, R1,  4, R10, CTRL_ALU(6)       ; &dt[vh]

    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)          ; A[vh]
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)          ; dt[vh]

    ; Exact Kahan softplus + beta_sig (identical to k_delta_gates_batch_q38!)
    S_FADD_R            R16, R34, R19, CTRL_WAIT(1, 6)      ; x = alpha + dt_bias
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
    S_FMUL_I            R16, R16, F32_LOG2E, CTRL_ALU(6)    ; R16 = log2(g) <= 0
    S_MUFU              MUFU_EX2, R24, R16, CTRL_WR(2, 4)   ; R24 = g = exp(...)

    S_STG_E             R6, 0,   R17, CTRL_RD_WAIT(5, 2, 1) ; sb[t, vh] = beta
    S_STG_E             R4, 0,   R24, CTRL_RD_WAIT(5, 4, 1) ; sa[t, vh] = g
    S_STG_E             R4, 128, R16, CTRL_RD(5, 2)         ; sa[t, vh+32] = log2(g)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
