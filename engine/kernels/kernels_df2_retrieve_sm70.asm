; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_df2_retrieve_sm70.asm - DFlash2 Pre-RoPE Int8 Far-KV Passage Retrieval
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100) SASS Machine Code
;
; TP=2 Sharded Geometry (L=5, NKV_local=4, NQ_local=16, GQA 4:1, hd=128):
;   CHUNK=16, K_ret=32 (<= 512 retrieved far tokens + 1536 recent = 2048 exact)
;   Capacity C in {16384, 32768} (any power-of-two >= 16, NC = C / 16 <= 2048).
;
; Exports (5 kernels; zero MUFU.SIN/COS inside gather):
;   1. k_df2_far_store_int8_sm70     - Pre-RoPE k_norm + V symmetric int8 archive
;   2. k_df2_far_update_ksum_sm70    - Masked chunk mean (clears stale wrap rows)
;   3. k_df2_far_score_chunks_sm70   - Anchor row-0 pre-RoPE q_bar chunk scoring
;   4. k_df2_far_topk_chunks_sm70    - Deterministic top-32 + chrono sort + dedup
;   5. k_df2_far_gather_rope_sm70    - Int8 dequant + angle-add RoPE(p_virt)
; ============================================================================

%ifndef F32_ZERO
%define F32_ZERO            0x00000000
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6         0x358637bd
%endif
%ifndef F32_INV_128
%define F32_INV_128         0x3c000000
%endif

%define DF2R_F32_1E_8       0x322bcc77  ; 1.0e-8f
%define DF2R_F32_65504      0x477fe000  ; 65504.0f (FP16 finite clamp)
%define DF2R_F32_127        0x42fe0000  ; +127.0f
%define DF2R_F32_NEG_127    0xc2fe0000  ; -127.0f
%define DF2R_F32_INV_127    0x3c010204  ; 1.0f / 127.0f
%define DF2R_F32_0P25       0x3e800000  ; 0.25f (1 / GQA_4)
%define DF2R_F32_NEG_MAX    0xff7fffff  ; -FLT_MAX sentinel

global k_df2_far_store_int8_sm70
global k_df2_far_update_ksum_sm70
global k_df2_far_score_chunks_sm70
global k_df2_far_topk_chunks_sm70
global k_df2_far_gather_rope_sm70

; ============================================================================
; Local helper macros (DF2R_ prefix -> zero macro collisions)
; ============================================================================

; Pack 4 FP32 regs (%1..%4) -> 2 FP16x2 regs (%5, %6) using XU bars 0..3.
; Caller must ensure XU bars 0..3 are drained before invocation.
%macro DF2R_PACK4_F16 6
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(12, 6)
%endmacro

; Warp-wide FP32 sum reduction via 5x SHFL.BFLY on %1 (scratch %2, uses bar 0)
%macro DF2R_WARP_SUM_F32 2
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

; Warp-wide FP32 max reduction via 5x SHFL.BFLY on %1 (scratch %2, uses bar 0)
%macro DF2R_WARP_MAX_F32 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

; Quantize 4 FP32 regs (%1..%4) with inv_s (%5) -> 1 packed int8x4 u32 (%6).
; Clobbers %1..%4 and tmp regs %7..%10; uses XU bars 0..3 (must be drained!).
%macro DF2R_QUANT4_S8 10
    S_FMUL_R            %1, %1, %5, CTRL_ALU(1)
    S_FMUL_R            %2, %2, %5, CTRL_ALU(1)
    S_FMUL_R            %3, %3, %5, CTRL_ALU(1)
    S_FMUL_R            %4, %4, %5, CTRL_ALU(6)
    S_MOV_I             %7, DF2R_F32_NEG_127, CTRL_ALU(1)
    S_MOV_I             %8, DF2R_F32_127,     CTRL_ALU(6)
    S_FMAX_R            %1, %1, %7, CTRL_ALU(1)
    S_FMAX_R            %2, %2, %7, CTRL_ALU(1)
    S_FMAX_R            %3, %3, %7, CTRL_ALU(1)
    S_FMAX_R            %4, %4, %7, CTRL_ALU(6)
    S_FMIN_R            %1, %1, %8, CTRL_ALU(1)
    S_FMIN_R            %2, %2, %8, CTRL_ALU(1)
    S_FMIN_R            %3, %3, %8, CTRL_ALU(1)
    S_FMIN_R            %4, %4, %8, CTRL_ALU(6)
    S_F2I_S32_RN        %7,  %1, CTRL_WR(0, 1)
    S_F2I_S32_RN        %8,  %2, CTRL_WR(1, 1)
    S_F2I_S32_RN        %9,  %3, CTRL_WR(2, 1)
    S_F2I_S32_RN        %10, %4, CTRL_WR(3, 4)
    S_PRMT_I            %7, %7, 0x0040, %8,  CTRL_WAIT(3, 1)
    S_PRMT_I            %9, %9, 0x0040, %10, CTRL_WAIT(12, 6)
    S_PRMT_I            %6, %7, 0x5410, %9,  CTRL_ALU(6)
%endmacro

; Deterministic warp argmax step (smaller idx wins on equal score; NaN-safe)
; args: v, idx, tv, ti, sh, cand_i (uses P1, P2, P3, bars 0..1)
%macro DF2R_ARGMAX_STEP 6
    S_SHFL_BFLY         %3, %1, %5, CTRL_WR(0, 1)
    S_SHFL_BFLY         %4, %2, %5, CTRL_WR(1, 4)
    S_FSETP_R           CMP_GT, P1, %3, %1, CTRL_WAIT(3, 1)
    S_FSETP_R           CMP_EQ, P2, %3, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, %4, %2, CTRL_ALU(6)
    S_SEL_R             %6, %4, %2, P3, CTRL_ALU(6)
    S_SEL_R             %2, %6, %2, P2, CTRL_ALU(6)
    S_SEL_R             %1, %3, %1, P1, CTRL_ALU(1)
    S_SEL_R             %2, %4, %2, P1, CTRL_ALU(6)
%endmacro

; Rescan per-thread registers R0..R7 -> (R8=best_val, R9=best_idx), strict '>'
; Expects R24 = tid; clobbers R12, P1.
%macro DF2R_RESCAN8 0
    S_MOV_R             R8, R0,  CTRL_ALU(1)
    S_MOV_R             R9, R24, CTRL_ALU(6)
    %assign _dj 1
    %rep 7
        S_FSETP_R       CMP_GT, P1, _dj, R8, CTRL_ALU(1)
        S_IADD3_I       R12, R24, (_dj * 256), RZ, CTRL_ALU(6)
        S_SEL_R         R8, _dj, R8, P1, CTRL_ALU(1)
        S_SEL_R         R9, R12, R9, P1, CTRL_ALU(6)
        %assign _dj (_dj + 1)
    %endrep
%endmacro

; ----------------------------------------------------------------------------
; 1. k_df2_far_store_int8_sm70
;    Archives pre-RoPE RMSNorm_128(K) and raw V into symmetric int8 cyclic ring.
;    grid = (20, n_ctx_max, 1), block = 32, regs = 48 (max GP R39), smem = 0x400
;    ctaid.x = l*4 + kh (l=0..4, kh=0..3), ctaid.y = t (0..n_ctx-1)
;
;    c0[0x160] u64 fused_kv_va   ([B, 5120] f32: K@l*1024+kh*128, V@+512 floats)
;    c0[0x168] u64 knorm_5l_va   ([5, 128] f32 stacked)
;    c0[0x170] u64 far_k_q_va    ([5, C, 4, 128] int8, pre-RoPE k_norm)
;    c0[0x178] u64 far_v_q_va    ([5, C, 4, 128] int8)
;    c0[0x180] u64 far_k_s_va    ([5, C, 4] fp16, s = clamp(amax/127, 1e-8, 65504))
;    c0[0x188] u64 far_v_s_va    ([5, C, 4] fp16)
;    c0[0x190] u64 far_pos_va    ([C] i32)
;    c0[0x198] u64 state_va      ([+48]=n_ctx, [+52]=pos0; 0 -> imm)
;    c0[0x1a0] u32 cap           (power-of-two capacity C >= 16)
;    c0[0x1a4] u32 n_ctx_imm
;    c0[0x1a8] u32 pos0_imm
; ----------------------------------------------------------------------------
align 256
k_df2_far_store_int8_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; l*4 + kh (0..19)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t

    S_MOV_C0            R4, 0x198, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1a4, CTRL_ALU(1)              ; n_ctx_imm
    S_MOV_C0            R7, 0x1a8, CTRL_ALU(1)              ; pos0_imm
    S_MOV_C0            R9, 0x1a0, CTRL_ALU(6)              ; cap

    S_LOP3_R            R10, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_LDG_E             R6, R4, 48, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R7, R4, 52, CTRL_WR(3, 2), PRED_P0

    S_WARPSYNC_ALL      CTRL_WAIT(15, 6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; pos = pos0 + t, slot = pos & (cap - 1), l = cta >> 2, kh = cta & 3
    S_IADD3_R           R8,  R7, R2, RZ, CTRL_ALU(1)        ; pos
    S_IADD3_I           R10, R9, -1, RZ, CTRL_ALU(1)        ; cap - 1
    S_SHF_R_U32_I       R11, R1, 2, CTRL_ALU(1)             ; l (0..4)
    S_LOP3_I            R12, R1, 3, LOP3_AND, CTRL_ALU(6)   ; kh (0..3)
    S_LOP3_R            R10, R8, R10, LOP3_AND, CTRL_ALU(6) ; slot

    ; Coalesced 128-bit loads for contiguous 4 dims (lane*4..+3)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; fused_kv_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)             ; knorm_5l_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(6)
    S_SHL_I             R13, R0, 2, CTRL_ALU(6)             ; lane*4
    S_IMAD_I            R20, R11, 128, R13, CTRL_ALU(1)     ; l*128 + lane*4
    S_IMAD_I            R13, R2,  5120, R13, CTRL_ALU(6)
    S_IMAD_I            R13, R11, 1024, R13, CTRL_ALU(6)
    S_IMAD_I            R13, R12, 128,  R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R13, 4, R4,  CTRL_ALU(1)       ; K src (+2048B = V src)
    S_IMAD_WIDE_U32_I   R14, R20, 4, R14, CTRL_ALU(6)       ; knorm src

    S_LDG_E_128         R16, R4,  0,    CTRL_WR(0, 1)       ; K[0..3] (bar 0)
    S_LDG_E_128         R20, R14, 0,    CTRL_WR(1, 1)       ; knorm[0..3] (bar 1)
    S_LDG_E_128         R24, R4,  2048, CTRL_WR(2, 2)       ; V[0..3] (bar 2)

    ; Pre-RoPE RMSNorm_128 on K (standard * w)
    S_FMUL_R            R30, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R30, R17, R17, R30, CTRL_ALU(6)
    S_FFMA_R            R30, R18, R18, R30, CTRL_ALU(6)
    S_FFMA_R            R30, R19, R19, R30, CTRL_ALU(6)
    DF2R_WARP_SUM_F32   R30, R31
    S_FMUL_I            R30, R30, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R30, R30, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R30, R30, CTRL_WR(0, 4)

    S_FMUL_R            R16, R16, R30, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R30, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R30, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R30, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    ; Symmetric per-(token, kvh) int8 quantization of pre-RoPE K -> R28, fp16 scale -> R32
    S_FMAX_ABS_R        R30, RZ,  R16, CTRL_ALU(6)
    S_FMAX_ABS_R        R30, R30, R17, CTRL_ALU(6)
    S_FMAX_ABS_R        R30, R30, R18, CTRL_ALU(6)
    S_FMAX_ABS_R        R30, R30, R19, CTRL_ALU(6)
    DF2R_WARP_MAX_F32   R30, R31
    S_FMUL_I            R30, R30, DF2R_F32_INV_127, CTRL_ALU(1)
    S_MOV_I             R36, DF2R_F32_1E_8,         CTRL_ALU(1)
    S_MOV_I             R37, DF2R_F32_65504,        CTRL_ALU(6)
    S_FMAX_R            R30, R30, R36, CTRL_ALU(6)
    S_FMIN_R            R30, R30, R37, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R31, R30, CTRL_WR(0, 1)
    S_F2F_F16_F32       R32, R30,           CTRL_WR(3, 4)
    ; Drain bar 0 (rcp), bar 2 (V LDG), bar 3 (F2F) before DF2R_QUANT4_S8 reuses bars 0..3!
    S_NOP               CTRL_WAIT(13, 1)
    DF2R_QUANT4_S8      R16, R17, R18, R19, R31, R28, R36, R37, R38, R39

    ; Symmetric per-(token, kvh) int8 quantization of V -> R29, fp16 scale -> R35
    S_FMAX_ABS_R        R33, RZ,  R24, CTRL_ALU(6)
    S_FMAX_ABS_R        R33, R33, R25, CTRL_ALU(6)
    S_FMAX_ABS_R        R33, R33, R26, CTRL_ALU(6)
    S_FMAX_ABS_R        R33, R33, R27, CTRL_ALU(6)
    DF2R_WARP_MAX_F32   R33, R34
    S_FMUL_I            R33, R33, DF2R_F32_INV_127, CTRL_ALU(1)
    S_MOV_I             R36, DF2R_F32_1E_8,         CTRL_ALU(1)
    S_MOV_I             R37, DF2R_F32_65504,        CTRL_ALU(6)
    S_FMAX_R            R33, R33, R36, CTRL_ALU(6)
    S_FMIN_R            R33, R33, R37, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R34, R33, CTRL_WR(0, 1)
    S_F2F_F16_F32       R35, R33,           CTRL_WR(3, 4)
    S_NOP               CTRL_WAIT(9, 1)
    DF2R_QUANT4_S8      R24, R25, R26, R27, R34, R29, R36, R37, R38, R39

    ; Destination addresses (all distinct even pairs -> 0 MIO addr WAR)
    S_IMAD_R            R13, R11, R9, R10, CTRL_ALU(6)      ; l*cap + slot
    S_IMAD_I            R13, R13, 4,  R12, CTRL_ALU(6)      ; head_idx = (l*cap+slot)*4 + kh
    S_SHL_I             R20, R0,  2,       CTRL_ALU(6)      ; lane*4
    S_IMAD_I            R20, R13, 128, R20, CTRL_ALU(6)     ; q_byte_off

    S_MOV_C0            R4,  0x170, CTRL_ALU(1)             ; far_k_q_va
    S_MOV_C0            R5,  0x174, CTRL_ALU(1)
    S_MOV_C0            R6,  0x178, CTRL_ALU(1)             ; far_v_q_va
    S_MOV_C0            R7,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)             ; far_k_s_va
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; far_v_s_va
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)             ; far_pos_va
    S_MOV_C0            R19, 0x194, CTRL_ALU(1)
    S_LOP3_R            R21, R0, R1, LOP3_OR, CTRL_ALU(6)   ; 0 iff lane==0 && cta==0

    S_IMAD_WIDE_U32_I   R4,  R20, 1, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R20, 1, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R13, 2, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R13, 2, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R10, 4, R18, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0,  0, CTRL_ALU(1)     ; lane == 0
    S_ISETP_U32_I       CMP_EQ, P2, R21, 0, CTRL_YLD(13)    ; lane == 0 && cta == 0

    S_STG_E             R4,  0, R28, CTRL_RD(5, 1)
    S_STG_E             R6,  0, R29, CTRL_RD(5, 1)
    S_STG_E_U16         R14, 0, R32, CTRL_RD(5, 1), PRED_P1
    S_STG_E_U16         R16, 0, R35, CTRL_RD(5, 1), PRED_P1
    S_STG_E             R18, 0, R8,  CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2. k_df2_far_update_ksum_sm70
;    Computes FP16 mean of dequantized pre-RoPE int8 keys over valid slots
;    matching the active 16-token chunk epoch (p >= 0 && (p & ~15) == c_base).
;    Clears stale wrap-around far_pos slots to -1 at cta==0, lane==0.
;    Writes far_cpos[cslot] = max_p (-1 if empty).
;    grid = (20, n_chunks_touched, 1) [(20, 2, 1) for n_ctx <= 8],
;    block = 32, regs = 48 (max GP R39), smem = 0x400
;
;    c0[0x160] u64 far_k_q_va    ([5, C, 4, 128] int8)
;    c0[0x168] u64 far_k_s_va    ([5, C, 4] fp16)
;    c0[0x170] u64 far_ksum_va   ([5, NC, 4, 128] fp16)
;    c0[0x178] u64 far_pos_va    ([C] i32)
;    c0[0x180] u64 far_cpos_va   ([NC] i32)
;    c0[0x188] u64 state_va      ([+48]=n_ctx, [+52]=pos0; 0 -> imm)
;    c0[0x190] u32 cap           (power-of-two C >= 16; NC = C >> 4)
;    c0[0x194] u32 n_ctx_imm
;    c0[0x198] u32 pos0_imm
; ----------------------------------------------------------------------------
align 256
k_df2_far_update_ksum_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; l*4 + kh (0..19)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; dc (0..1+)

    S_MOV_C0            R4, 0x188, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x194, CTRL_ALU(1)              ; n_ctx_imm
    S_MOV_C0            R7, 0x198, CTRL_ALU(6)              ; pos0_imm

    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)
    S_LDG_E             R6, R4, 48, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R7, R4, 52, CTRL_WR(3, 2), PRED_P0

    S_WARPSYNC_ALL      CTRL_WAIT(15, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; chunk_seq = (pos0 >> 4) + dc; exit if chunk_seq > ((pos0 + n_ctx - 1) >> 4)
    S_SHF_R_U32_I       R8, R7, 4, CTRL_ALU(1)              ; c_first
    S_IADD3_R           R9, R7, R6, RZ, CTRL_ALU(6)         ; pos0 + n_ctx
    S_IADD3_I           R9, R9, -1, RZ, CTRL_ALU(1)         ; last_pos
    S_IADD3_R           R8, R8, R2, RZ, CTRL_ALU(6)         ; chunk_seq
    S_SHF_R_U32_I       R9, R9, 4, CTRL_ALU(6)              ; c_last
    S_ISETP_U32_R       CMP_GT, P0, R8, R9, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R4, 0x190, CTRL_ALU(1)              ; cap
    S_SHL_I             R9, R8, 4, CTRL_ALU(1)              ; c_base = chunk_seq << 4
    S_SHF_R_U32_I       R13, R1, 2, CTRL_ALU(1)             ; l (0..4)
    S_LOP3_I            R14, R1, 3, LOP3_AND, CTRL_ALU(1)   ; kh (0..3)
    S_LOP3_R            R3,  R0, R1, LOP3_OR, CTRL_ALU(6)   ; 0 iff owner (l=0,kh=0,lane=0)

    S_SHF_R_U32_I       R10, R4, 4, CTRL_ALU(6)             ; nc = cap >> 4
    S_IADD3_I           R11, R10, -1, RZ, CTRL_ALU(6)       ; nc - 1
    S_LOP3_R            R11, R8, R11, LOP3_AND, CTRL_ALU(6) ; cslot
    S_SHL_I             R12, R11, 4, CTRL_ALU(6)            ; slot0 = cslot * 16

    ; Accumulators and loop constants
    S_MOV_I             R20, F32_ZERO,   CTRL_ALU(1)
    S_MOV_I             R21, F32_ZERO,   CTRL_ALU(1)
    S_MOV_I             R22, F32_ZERO,   CTRL_ALU(1)
    S_MOV_I             R23, F32_ZERO,   CTRL_ALU(1)
    S_MOV_I             R24, 0,          CTRL_ALU(1)        ; valid_cnt
    S_MOV_I             R25, 0xffffffff, CTRL_ALU(1)        ; max_p = -1
    S_MOV_I             R38, 1,          CTRL_ALU(1)        ; const 1
    S_MOV_I             R39, 0xffffffff, CTRL_ALU(1)        ; const -1
    S_MOV_I             R15, 0,          CTRL_ALU(6)        ; lt = 0..15

    ; Base pointers for lt = 0
    S_IMAD_R            R5,  R13, R4,  R12, CTRL_ALU(6)     ; l*cap + slot0
    S_IMAD_I            R5,  R5,  4,   R14, CTRL_ALU(6)     ; head0
    S_SHL_I             R6,  R0,  2,        CTRL_ALU(6)     ; lane*4
    S_IMAD_I            R6,  R5,  128, R6,  CTRL_ALU(6)     ; kq_off0

    S_MOV_C0            R26, 0x160, CTRL_ALU(1)             ; far_k_q_va
    S_MOV_C0            R27, 0x164, CTRL_ALU(1)
    S_MOV_C0            R28, 0x168, CTRL_ALU(1)             ; far_k_s_va
    S_MOV_C0            R29, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R30, 0x178, CTRL_ALU(1)             ; far_pos_va
    S_MOV_C0            R31, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R6,  1, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R5,  2, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R12, 4, R30, CTRL_ALU(6)

.dfuk_lp:
    S_LDG_E             R16, R30, 0, CTRL_WR(0, 2)          ; p = far_pos[slot0 + lt]
    S_LOP3_I            R17, R16, 0xfffffff0, LOP3_AND, CTRL_WAIT(1, 6)
    ; (p & ~15) == c_base holds iff p >= 0 and p belongs to current chunk epoch
    S_ISETP_U32_R       CMP_EQ, P1, R17, R9, CTRL_YLD(13)
    S_BRA               .dfuk_valid, PRED_P1, CTRL_ALU(5)

    ; Stale wrap-around cleanup: if p >= 0 (from prior ring wrap), clear far_pos -> -1
    S_ISETP_S32_I       CMP_GE, P2, R16, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R3,  0, CTRL_YLD(13)
    S_BRA               .dfuk_next, PRED_NP2, CTRL_ALU(5)
    S_STG_E             R30, 0, R39, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)
    S_BRA               .dfuk_next, PRED_PT, CTRL_ALU(5)

.dfuk_valid:
    S_LDG_E             R17, R26, 0, CTRL_WR(0, 1)          ; 4 packed int8 (bar 0)
    S_LDG_E_U16         R18, R28, 0, CTRL_WR(1, 2)          ; fp16 scale (bar 1, stall>=2!)
    S_IADD3_I           R24, R24, 1, RZ, CTRL_ALU(1)        ; valid_cnt++
    S_ISETP_S32_R       CMP_GT, P2, R16, R25, CTRL_ALU(6)
    S_SEL_R             R25, R16, R25, P2, CTRL_ALU(1)      ; max_p = max(max_p, p)

    S_F16_TO_F32_H0     R19, R18, CTRL_WAIT(2, 1)           ; s_f32 (HADD2 latency covered below!)
    S_PRMT_I            R32, R17, 0x8880, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R33, R17, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R17, 0xaaa2, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R17, 0xbbb3, RZ, CTRL_ALU(6)
    ; Magic-float exact s8 -> f32 (IADD3 -> FADD stall >= 5c; also >= 9c past HADD2.F32!)
    S_IADD3_I           R32, R32, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R33, R33, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R35, R35, 0x4b400000, RZ, CTRL_ALU(5)
    S_FADD_I            R32, R32, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R33, R33, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R34, R34, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R35, R35, 0xcb400000, CTRL_ALU(6)
    S_FFMA_R            R20, R32, R19, R20, CTRL_ALU(1)
    S_FFMA_R            R21, R33, R19, R21, CTRL_ALU(1)
    S_FFMA_R            R22, R34, R19, R22, CTRL_ALU(1)
    S_FFMA_R            R23, R35, R19, R23, CTRL_ALU(6)

.dfuk_next:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R38, 512, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R38, 8,   R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R38, 4,   R30, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R15, 16, CTRL_YLD(13)
    S_BRA               .dfuk_lp, PRED_P0, CTRL_ALU(5)

    ; Divide sum by valid_cnt if > 0
    S_ISETP_U32_I       CMP_GT, P0, R24, 0, CTRL_YLD(13)
    S_BRA               .dfuk_pack, PRED_NP0, CTRL_ALU(5)
    S_I2F_S32           R16, R24, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(0, 4)
    S_FMUL_R            R20, R20, R16, CTRL_WAIT(1, 1)
    S_FMUL_R            R21, R21, R16, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R16, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R16, CTRL_ALU(6)

.dfuk_pack:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    DF2R_PACK4_F16      R20, R21, R22, R23, R36, R37

    ; ksum dst = far_ksum_va + ((l*nc + cslot)*4 + kh)*256 + lane*8
    S_IMAD_R            R5, R13, R10, R11, CTRL_ALU(6)
    S_IMAD_I            R5, R5,  4,   R14, CTRL_ALU(6)
    S_SHL_I             R6, R0,  3,        CTRL_ALU(6)
    S_IMAD_I            R6, R5,  256, R6,  CTRL_ALU(6)
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)              ; far_ksum_va
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)              ; far_cpos_va
    S_MOV_C0            R9, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R6,  1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R11, 4, R8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R3, 0, CTRL_YLD(13)

    S_STG_E_64          R4, 0, R36, CTRL_RD(5, 1)
    S_STG_E             R8, 0, R25, CTRL_RD(5, 2), PRED_P3
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3. k_df2_far_score_chunks_sm70
;    Averages 4 pre-RoPE RMSNorm_128 anchor query heads (row 0) per local kvh,
;    then scores chunks c in [0, nc) with 0 <= far_cpos[c] < (p0 - 1536).
;    Ineligible chunks receive -FLT_MAX. Instant no-op if p0 <= 2048.
;    grid = (4, grid_y, 1) [(4, 32, 1) in prod], block = 256,
;    regs = 48 (max GP R35), smem = 0x800 (4 x 512 B normalized Q heads)
;
;    c0[0x160] u64 out_scores_va   ([4, nc] f32)
;    c0[0x168] u64 qkv_f32_va      ([8, 3072] f32 raw pre-norm QKV; uses row 0)
;    c0[0x170] u64 q_norm_va       ([128] f32 for this layer)
;    c0[0x178] u64 far_ksum_l_va   ([nc, 4, 128] fp16 for this layer)
;    c0[0x180] u64 far_cpos_va     ([nc] i32)
;    c0[0x188] u64 state_va        ([+44]=df2_ctx_len p0; 0 -> p0_imm)
;    c0[0x190] u32 nc              (C / 16: 1..2048)
;    c0[0x194] u32 p0_imm
;    c0[0x198] u32 grid_y          (0 -> default 32)
; ----------------------------------------------------------------------------
align 256
k_df2_far_score_chunks_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; kh (0..3)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; blk
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R10, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R5,  0x194, CTRL_ALU(1)             ; p0_imm
    S_MOV_C0            R7,  0x190, CTRL_ALU(1)             ; nc
    S_MOV_C0            R8,  0x198, CTRL_ALU(6)             ; grid_y

    S_LOP3_R            R12, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_YLD(13)
    S_LDG_E             R5, R10, 44, CTRL_WR(4, 2), PRED_P0

    S_WARPSYNC_ALL      CTRL_WAIT(31, 6)
    S_ISETP_U32_I       CMP_LE, P0, R5, 2048, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_I           R6, R5, -1536, RZ, CTRL_ALU(1)      ; far_cut = p0 - 1536
    S_SHF_R_U32_I       R4, R0, 5,         CTRL_ALU(1)      ; wid (0..7)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_ALU(6)
    S_SEL_I             R8, R8, 32, P0,    CTRL_ALU(6)      ; default grid_y = 32

    ; Warps 0..3 compute pre-RoPE RMSNorm_128 of anchor row-0 Q heads (4*kh + wid)
    S_ISETP_U32_I       CMP_GE, P0, R4, 4, CTRL_YLD(13)
    S_BRA               .dfsc_sync_q, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R12, R1, 4, R4, CTRL_ALU(6)         ; qh = kh*4 + wid
    S_SHL_I             R13, R3, 2,     CTRL_ALU(6)         ; lane*4
    S_IMAD_I            R12, R12, 128, R13, CTRL_ALU(6)     ; qh*128 + lane*4
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)             ; qkv_f32_va
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)             ; q_norm_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R13, 4, R14, CTRL_ALU(6)

    S_LDG_E_128         R16, R10, 0, CTRL_WR(0, 1)          ; Q[0, qh, lane*4..+3]
    S_LDG_E_128         R20, R14, 0, CTRL_WR(1, 2)          ; q_norm[lane*4..+3]

    S_FMUL_R            R24, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R24, R17, R17, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R18, R18, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R19, R19, R24, CTRL_ALU(6)
    DF2R_WARP_SUM_F32   R24, R25
    S_FMUL_I            R24, R24, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R24, R24, CTRL_WR(0, 4)

    S_FMUL_R            R16, R16, R24, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R24, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R24, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R24, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    S_SHL_I             R14, R4, 9, CTRL_ALU(1)             ; wid * 512
    S_SHL_I             R15, R3, 4, CTRL_ALU(6)             ; lane * 16
    S_IADD3_R           R14, R14, R15, RZ, CTRL_ALU(6)
    S_STS_128           R14, 0, R16, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dfsc_sync_q:
    S_BAR_SYNC          CTRL_ALU(6)

    ; Every warp loads the 4 normalized Q heads -> q_bar[lane*4..+3] in R32..R35
    S_SHL_I             R14, R3, 4, CTRL_ALU(6)             ; lane * 16
    S_LDS_128           R32, R14, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R16, R14, 0x200, CTRL_WR(1, 1)
    S_LDS_128           R20, R14, 0x400, CTRL_WR(2, 1)
    S_LDS_128           R24, R14, 0x600, CTRL_WR(3, 2)

    S_FADD_R            R32, R32, R16, CTRL_WAIT(3, 1)
    S_FADD_R            R33, R33, R17, CTRL_ALU(1)
    S_FADD_R            R34, R34, R18, CTRL_ALU(1)
    S_FADD_R            R35, R35, R19, CTRL_ALU(6)
    S_FADD_R            R32, R32, R20, CTRL_WAIT(4, 1)
    S_FADD_R            R33, R33, R21, CTRL_ALU(1)
    S_FADD_R            R34, R34, R22, CTRL_ALU(1)
    S_FADD_R            R35, R35, R23, CTRL_ALU(6)
    S_FADD_R            R32, R32, R24, CTRL_WAIT(8, 1)
    S_FADD_R            R33, R33, R25, CTRL_ALU(1)
    S_FADD_R            R34, R34, R26, CTRL_ALU(1)
    S_FADD_R            R35, R35, R27, CTRL_ALU(6)
    S_FMUL_I            R32, R32, DF2R_F32_0P25, CTRL_ALU(1)
    S_FMUL_I            R33, R33, DF2R_F32_0P25, CTRL_ALU(1)
    S_FMUL_I            R34, R34, DF2R_F32_0P25, CTRL_ALU(1)
    S_FMUL_I            R35, R35, DF2R_F32_0P25, CTRL_ALU(6)

    ; Chunk loop: c = blk*8 + wid, stride = grid_y*8
    S_IMAD_I            R9, R2, 8, R4, CTRL_ALU(1)          ; c
    S_SHL_I             R8, R8, 3,     CTRL_ALU(6)          ; stride

.dfsc_lp:
    S_ISETP_U32_R       CMP_GE, P0, R9, R7, CTRL_YLD(13)
    S_BRA               .dfsc_done, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; far_cpos_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9, 4, R10, CTRL_ALU(6)
    S_LDG_E             R12, R10, 0, CTRL_WR(0, 2)          ; cp = far_cpos[c]
    ; Unsigned cp < far_cut rejects both cp < 0 (bit31=1) and cp >= far_cut
    S_ISETP_U32_R       CMP_LT, P1, R12, R6, CTRL_WAIT_YLD(1, 13)
    S_BRA               .dfsc_dot, PRED_P1, CTRL_ALU(5)

    S_MOV_I             R25, DF2R_F32_NEG_MAX, CTRL_ALU(6)
    S_BRA               .dfsc_st, PRED_PT, CTRL_ALU(5)

.dfsc_dot:
    S_IMAD_I            R12, R9,  4,   R1,  CTRL_ALU(1)     ; c*4 + kh
    S_SHL_I             R13, R3,  3,        CTRL_ALU(6)     ; lane*8
    S_IMAD_I            R12, R12, 256, R13, CTRL_ALU(6)     ; byte off in far_ksum[l]
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; far_ksum_l_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 1, R10, CTRL_ALU(6)
    ; stall >= 2 required before HADD2.F32 wait on GV100!
    S_LDG_E_64          R16, R10, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R20, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R21, R16, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R17, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R17, CTRL_ALU(9)

    S_FMUL_R            R25, R32, R20, CTRL_ALU(1)
    S_FMUL_R            R26, R33, R21, CTRL_ALU(4)
    S_FFMA_R            R25, R34, R22, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R35, R23, R26, CTRL_ALU(4)
    S_FADD_R            R25, R25, R26, CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    DF2R_WARP_SUM_F32   R25, R26

.dfsc_st:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IMAD_R            R12, R1, R7, R9, CTRL_ALU(1)        ; kh*nc + c
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)             ; out_scores_va
    S_MOV_C0            R11, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 4, R10, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R3, 0, CTRL_YLD(13)
    S_STG_E             R10, 0, R25, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)
    S_IADD3_R           R9, R9, R8, RZ, CTRL_ALU(6)
    S_BRA               .dfsc_lp, PRED_PT, CTRL_ALU(5)

.dfsc_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 4. k_df2_far_topk_chunks_sm70
;    Selects top K <= 32 eligible chunks per local kvh with deterministic
;    tie-breaking (smaller chunk slot wins), insertion-sorts ascending by
;    far_cpos (chronological order), and trims any trailing chunk whose cpos
;    already falls inside the recent local suffix ring [p0 - 2048 + found*16, p0).
;    When p0 <= 2048, writes out_nfar[kh] = 0 and exits immediately.
;    grid = (4, 1, 1), block = 256, regs = 48 (max GP R39), smem = 0x400
;
;    SMEM layout (1024 B):
;      +0x000..0x01F: s_wval[8]     f32
;      +0x020..0x03F: s_widx[8]     u32
;      +0x040..0x043: s_win_val     f32
;      +0x044..0x047: s_win_idx     u32
;      +0x080..0x0FF: s_sel_idx[32] u32
;      +0x100..0x17F: s_sel_cpos[32] i32
;
;    c0[0x160] u64 out_topidx_va   ([4, 32] i32; padded with -1 beyond n_far)
;    c0[0x168] u64 out_nfar_va     ([4] u32)
;    c0[0x170] u64 scores_va       ([4, nc] f32)
;    c0[0x178] u64 far_cpos_va     ([nc] i32)
;    c0[0x180] u64 state_va        ([+44]=df2_ctx_len p0; 0 -> p0_imm)
;    c0[0x188] u32 nc              (1..2048)
;    c0[0x18c] u32 k_ret           (1..32; clamped to 32)
;    c0[0x190] u32 p0_imm
; ----------------------------------------------------------------------------
align 256
k_df2_far_topk_chunks_sm70:
    S_S2R               R24, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R25, SR_CTAID_X, CTRL_WR(1, 1)      ; kh (0..3)
    S_S2R               R26, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R28, 0x190, CTRL_ALU(1)             ; p0_imm
    S_MOV_C0            R31, 0x188, CTRL_ALU(1)             ; nc
    S_MOV_C0            R32, 0x18c, CTRL_ALU(1)             ; k_ret
    S_MOV_I             R33, DF2R_F32_NEG_MAX, CTRL_ALU(6)  ; -FLT_MAX

    S_LOP3_R            R12, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_YLD(13)
    S_LDG_E             R28, R10, 44, CTRL_WR(3, 2), PRED_P0

    S_WARPSYNC_ALL      CTRL_WAIT(15, 6)
    S_ISETP_U32_I       CMP_LE, P0, R28, 2048, CTRL_YLD(13)
    S_BRA               .dftk_active, PRED_NP0, CTRL_ALU(5)

    ; p0 <= 2048: set out_nfar[kh] = 0 and exit
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)
    S_MOV_C0            R11, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R25, 4, R10, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R24, 0, CTRL_YLD(13)
    S_STG_E             R10, 0, RZ, CTRL_RD(5, 2), PRED_P1
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.dftk_active:
    S_SHF_R_U32_I       R27, R24, 5, CTRL_ALU(1)            ; wid (0..7)
    ; Clamp k_ret <= 32 and nc <= 2048
    S_ISETP_U32_I       CMP_LE, P0, R32, 32, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P1, R31, 2048, CTRL_ALU(6)
    S_SEL_I             R32, R32, 32,   P0, CTRL_ALU(1)
    S_SEL_I             R31, R31, 2048, P1, CTRL_ALU(6)

    ; Load up to 8 chunk scores into R0..R7 (out-of-range initialized to -FLT_MAX)
    S_MOV_C0            R16, 0x170, CTRL_ALU(1)             ; scores_va
    S_MOV_C0            R17, 0x174, CTRL_ALU(6)
    S_IMAD_R            R12, R25, R31, R24, CTRL_ALU(6)     ; kh*nc + tid
    S_IMAD_WIDE_U32_I   R16, R12, 4, R16, CTRL_ALU(6)

    %assign _dj 0
    %rep 8
        S_MOV_R         _dj, R33, CTRL_ALU(1)
        S_IADD3_I       R12, R24, (_dj * 256), RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LT, P0, R12, R31, CTRL_YLD(13)
        S_LDG_E         _dj, R16, (_dj * 1024), CTRL_WR(0, 2), PRED_P0
        %assign _dj (_dj + 1)
    %endrep
    S_NOP               CTRL_WAIT(1, 1)

    DF2R_RESCAN8

    S_MOV_I             R29, 0, CTRL_ALU(1)                 ; step = 0
    S_MOV_I             R30, 0, CTRL_ALU(6)                 ; found = 0

.dftk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R29, R32, CTRL_YLD(13)
    S_BRA               .dftk_sort, PRED_P0, CTRL_ALU(5)

    ; Warp argmax over (R8, R9) -> (R10, R11)
    S_MOV_R             R10, R8, CTRL_ALU(1)
    S_MOV_R             R11, R9, CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    DF2R_ARGMAX_STEP    R10, R11, R12, R13, 16, R14
    DF2R_ARGMAX_STEP    R10, R11, R12, R13, 8,  R14
    DF2R_ARGMAX_STEP    R10, R11, R12, R13, 4,  R14
    DF2R_ARGMAX_STEP    R10, R11, R12, R13, 2,  R14
    DF2R_ARGMAX_STEP    R10, R11, R12, R13, 1,  R14

    S_SHL_I             R15, R27, 2, CTRL_ALU(1)            ; wid * 4
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_YLD(13)
    S_STS               R15, 0x00, R10, CTRL_RD(5, 1), PRED_P0
    S_STS               R15, 0x20, R11, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Warp 0 reduces the 8 warp winners -> s_win_val (+0x40), s_win_idx (+0x44)
    S_ISETP_U32_I       CMP_NE, P0, R27, 0, CTRL_YLD(13)
    S_BRA               .dftk_bcast, PRED_P0, CTRL_ALU(5)

    S_MOV_R             R10, R33, CTRL_ALU(1)
    S_MOV_I             R11, 0xffffffff, CTRL_ALU(1)
    S_SHL_I             R15, R26, 2, CTRL_ALU(1)            ; lane * 4
    S_ISETP_U32_I       CMP_LT, P1, R26, 8, CTRL_YLD(13)
    S_LDS               R10, R15, 0x00, CTRL_WR(0, 1), PRED_P1
    S_LDS               R11, R15, 0x20, CTRL_WR(1, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(3, 6)
    DF2R_ARGMAX_STEP    R10, R11, R12, R13, 4, R14
    DF2R_ARGMAX_STEP    R10, R11, R12, R13, 2, R14
    DF2R_ARGMAX_STEP    R10, R11, R12, R13, 1, R14
    S_ISETP_U32_I       CMP_EQ, P1, R26, 0, CTRL_YLD(13)
    S_STS               RZ, 0x40, R10, CTRL_RD(5, 1), PRED_P1
    S_STS               RZ, 0x44, R11, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(32, 1)

.dftk_bcast:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R10, RZ, 0x40, CTRL_WR(0, 1)        ; win_val
    S_LDS               R11, RZ, 0x44, CTRL_WR(1, 2)        ; win_idx
    ; Ordered GT: stops on -FLT_MAX, -inf, or NaN
    S_FSETP_R           CMP_GT, P0, R10, R33, CTRL_WAIT_YLD(3, 13)
    S_BRA               .dftk_sort, PRED_NP0, CTRL_ALU(5)

    ; Thread 0 records winner index into s_sel_idx[found]
    S_SHL_I             R15, R30, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R24, 0, CTRL_YLD(13)
    S_STS               R15, 0x80, R11, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(32, 1)
    S_IADD3_I           R30, R30, 1, RZ, CTRL_ALU(1)        ; found++

    ; Only winning thread masks its slot and rescans R0..R7
    S_LOP3_I            R12, R11, 255, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R12, R24, CTRL_YLD(13)
    S_BRA               .dftk_step_nxt, PRED_P1, CTRL_ALU(5)

    S_SHF_R_U32_I       R13, R11, 8, CTRL_ALU(6)            ; wj (0..7)
    %assign _dj 0
    %rep 8
        S_ISETP_U32_I   CMP_EQ, P2, R13, _dj, CTRL_ALU(6)
        S_SEL_R         _dj, R33, _dj, P2, CTRL_ALU(1)
        %assign _dj (_dj + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    DF2R_RESCAN8

.dftk_step_nxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .dftk_lp, PRED_PT, CTRL_ALU(5)

.dftk_sort:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R24, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Thread 0 loads far_cpos[s_sel_idx[m]] -> s_sel_cpos[m] (+0x100)
    S_MOV_I             R12, 0, CTRL_ALU(6)                 ; m = 0
.dftk_cp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R12, R30, CTRL_YLD(13)
    S_BRA               .dftk_ins_init, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R15, R12, 2, CTRL_ALU(6)
    S_LDS               R13, R15, 0x80, CTRL_WR(0, 2)       ; cslot
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)             ; far_cpos_va
    S_MOV_C0            R17, 0x17c, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R16, R13, 4, R16, CTRL_ALU(6)
    S_LDG_E             R14, R16, 0, CTRL_WR(1, 2)          ; cpos
    S_STS               R15, 0x100, R14, CTRL_RD_WAIT(5, 2, 2)
    S_IADD3_I           R12, R12, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .dftk_cp_lp, PRED_PT, CTRL_ALU(5)

.dftk_ins_init:
    ; Insertion-sort ascending by signed far_cpos (tie: smaller cslot first)
    S_MOV_I             R12, 1, CTRL_ALU(6)                 ; i = 1
.dftk_ins_i:
    S_ISETP_U32_R       CMP_GE, P0, R12, R30, CTRL_YLD(13)
    S_BRA               .dftk_trim_init, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R15, R12, 2, CTRL_ALU(6)
    S_LDS               R18, R15, 0x100, CTRL_WR(0, 1)      ; key_cp
    S_LDS               R19, R15, 0x80,  CTRL_WR(1, 2)      ; key_id
    S_MOV_R             R13, R12, CTRL_WAIT(3, 6)           ; j = i
.dftk_ins_j:
    S_ISETP_U32_I       CMP_EQ, P0, R13, 0, CTRL_YLD(13)
    S_BRA               .dftk_ins_put, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R14, R13, -1, RZ, CTRL_ALU(6)       ; j - 1
    S_SHL_I             R15, R14, 2, CTRL_ALU(6)
    S_LDS               R20, R15, 0x100, CTRL_WR(0, 1)      ; prev_cp
    S_LDS               R21, R15, 0x80,  CTRL_WR(1, 2)      ; prev_id
    S_ISETP_S32_R       CMP_GT, P1, R20, R18, CTRL_WAIT(3, 1)
    S_ISETP_S32_R       CMP_EQ, P2, R20, R18, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R21, R19, CTRL_YLD(13)
    S_BRA               .dftk_ins_shift, PRED_P1, CTRL_ALU(5)
    S_BRA               .dftk_ins_put,   PRED_NP2, CTRL_ALU(5)
    S_BRA               .dftk_ins_put,   PRED_NP3, CTRL_ALU(5)
.dftk_ins_shift:
    S_SHL_I             R22, R13, 2, CTRL_ALU(6)
    S_STS               R22, 0x100, R20, CTRL_RD(5, 1)
    S_STS               R22, 0x80,  R21, CTRL_RD(5, 2)
    S_MOV_R             R13, R14, CTRL_WAIT(32, 6)
    S_BRA               .dftk_ins_j, PRED_PT, CTRL_ALU(5)
.dftk_ins_put:
    S_SHL_I             R22, R13, 2, CTRL_ALU(6)
    S_STS               R22, 0x100, R18, CTRL_RD(5, 1)
    S_STS               R22, 0x80,  R19, CTRL_RD(5, 2)
    S_IADD3_I           R12, R12, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .dftk_ins_i, PRED_PT, CTRL_ALU(5)

.dftk_trim_init:
    ; Pop trailing chunks overlapping local ring suffix [p0 - 2048 + found*16, p0)
    S_IADD3_I           R34, R28, -2048, RZ, CTRL_ALU(6)    ; p_lo = p0 - 2048
.dftk_trim_lp:
    S_ISETP_U32_I       CMP_EQ, P0, R30, 0, CTRL_YLD(13)
    S_BRA               .dftk_write, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R12, R30, -1, RZ, CTRL_ALU(6)
    S_SHL_I             R15, R12, 2, CTRL_ALU(6)
    S_LDS               R18, R15, 0x100, CTRL_WR(0, 2)      ; last_cp
    S_SHL_I             R13, R30, 4, CTRL_ALU(6)            ; found * 16
    S_IADD3_R           R13, R34, R13, RZ, CTRL_ALU(6)      ; local_start
    S_ISETP_S32_R       CMP_LT, P1, R18, R13, CTRL_WAIT_YLD(1, 13)
    S_BRA               .dftk_write, PRED_P1, CTRL_ALU(5)
    S_MOV_R             R30, R12, CTRL_ALU(6)               ; found--
    S_BRA               .dftk_trim_lp, PRED_PT, CTRL_ALU(5)

.dftk_write:
    S_MOV_C0            R16, 0x168, CTRL_ALU(1)             ; out_nfar_va
    S_MOV_C0            R17, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R36, 0x160, CTRL_ALU(1)             ; out_topidx_va
    S_MOV_C0            R37, 0x164, CTRL_ALU(1)
    S_MOV_I             R38, 0xffffffff, CTRL_ALU(1)        ; -1 pad
    S_SHL_I             R14, R25, 5, CTRL_ALU(6)            ; kh * 32
    S_IMAD_WIDE_U32_I   R16, R25, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R14, 4, R36, CTRL_ALU(6)
    S_STG_E             R16, 0, R30, CTRL_RD(5, 2)
    S_MOV_I             R12, 0, CTRL_WAIT(32, 6)
    S_MOV_I             R39, 1, CTRL_ALU(6)

.dftk_wlp:
    S_ISETP_U32_I       CMP_GE, P0, R12, 32, CTRL_YLD(13)
    S_BRA               .dftk_done, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R18, R38, CTRL_ALU(1)               ; default -1
    S_SHL_I             R15, R12, 2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R12, R30, CTRL_YLD(13)
    S_LDS               R18, R15, 0x80, CTRL_WR(0, 2), PRED_P1
    S_STG_E             R36, 0, R18, CTRL_RD_WAIT(5, 1, 2)
    S_IMAD_WIDE_U32_I   R36, R39, 4, R36, CTRL_WAIT(32, 1)
    S_IADD3_I           R12, R12, 1, RZ, CTRL_ALU(6)
    S_BRA               .dftk_wlp, PRED_PT, CTRL_ALU(5)

.dftk_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 5. k_df2_far_gather_rope_sm70
;    Dequantizes selected <= 32x16 = 512 pre-RoPE int8 keys and values into
;    per-layer FP16 scratch ws_far_{k,v}16[kh, idx, 128], applying exact
;    single NeoX RoPE(p_virt) via R(base_pos) * R(idx) angle-addition with
;    zero MUFU.SIN/COS instructions! Invalid/stale slots write FP16 zero.
;    grid = (4, 32, 1), block = 256 (8 warps x 2 tokens/warp = 16 toks/chunk),
;    regs = 48 (max GP R43), smem = 0x400
;
;    c0[0x160] u64 ws_far_k16_va      ([4, 512, 128] fp16)
;    c0[0x168] u64 ws_far_v16_va      ([4, 512, 128] fp16)
;    c0[0x170] u64 far_k_q_l_va       ([C, 4, 128] int8 for this layer)
;    c0[0x178] u64 far_v_q_l_va       ([C, 4, 128] int8 for this layer)
;    c0[0x180] u64 far_k_s_l_va       ([C, 4] fp16 for this layer)
;    c0[0x188] u64 far_v_s_l_va       ([C, 4] fp16 for this layer)
;    c0[0x190] u64 far_pos_va         ([C] i32)
;    c0[0x198] u64 far_cpos_va        ([NC] i32)
;    c0[0x1a0] u64 topidx_va          ([4, 32] i32)
;    c0[0x1a8] u64 nfar_va            ([4] u32)
;    c0[0x1b0] u64 rope_base_cs_va    ([2, 64] f32: cos@+0, sin@+256)
;    c0[0x1b8] u64 rope_delta_cos_va  ([512, 64] f32)
;    c0[0x1c0] u64 rope_delta_sin_va  ([512, 64] f32)
; ----------------------------------------------------------------------------
align 256
k_df2_far_gather_rope_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; kh (0..3)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; fi (0..31)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R8, 0x1a8, CTRL_ALU(1)              ; nfar_va
    S_MOV_C0            R9, 0x1ac, CTRL_WAIT(15, 6)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(6)
    S_LDG_E             R5, R8, 0, CTRL_WR(0, 2)            ; n_far = nfar_va[kh]
    S_ISETP_U32_R       CMP_GE, P0, R2, R5, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Load cslot = topidx[kh*32 + fi]
    S_IMAD_I            R12, R1, 32, R2, CTRL_ALU(1)
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R12, 4, R8, CTRL_ALU(6)
    S_LDG_E             R6,  R8, 0, CTRL_WR(0, 2)           ; cslot
    S_ISETP_S32_I       CMP_LT, P0, R6, 0, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Load chunk far_cpos[cslot] -> c_base = cp & ~15 (if cp < 0, keep R7=0xffffffff)
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)
    S_MOV_C0            R9, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R6, 4, R8, CTRL_ALU(6)
    S_LDG_E             R7, R8, 0, CTRL_WR(0, 2)            ; cp
    S_SHF_R_U32_I       R4, R0, 5, CTRL_ALU(1)              ; wid (0..7)
    S_MOV_C0            R8, 0x1b0, CTRL_WAIT(1, 1)          ; rope_base_cs_va (wait B0 before R8!)
    S_MOV_C0            R9, 0x1b4, CTRL_ALU(6)
    S_LOP3_I            R7, R7, 0xfffffff0, LOP3_AND, CTRL_ALU(6) ; c_base
    S_ISETP_S32_I       CMP_GE, P4, R7, 0, CTRL_ALU(1)      ; P4 = (cp >= 0)

    ; Load base RoPE pair (lane*2, lane*2 + 1) ONCE -> R28:R29 (cos), R30:R31 (sin)
    S_IMAD_WIDE_U32_I   R8, R3, 8, R8, CTRL_ALU(6)
    S_LDG_E_64          R28, R8, 0,   CTRL_WR(0, 1)         ; cb0, cb1
    S_LDG_E_64          R30, R8, 256, CTRL_WR(1, 2)         ; sb0, sb1
    S_MOV_I             R10, 0, CTRL_WAIT(3, 6)             ; sub = 0..1

.dfgr_lp:
    S_IMAD_I            R11, R4, 2,  R10, CTRL_ALU(6)       ; lt = wid*2 + sub
    S_IMAD_I            R12, R2, 16, R11, CTRL_ALU(1)       ; idx = fi*16 + lt
    S_IMAD_I            R13, R6, 16, R11, CTRL_ALU(6)       ; slot = cslot*16 + lt

    ; Output dst pointers: ws_far_{k,v}16[kh, idx, lane*2] (+128B = +64 dims)
    S_IMAD_I            R14, R1,  512, R12, CTRL_ALU(1)     ; kh*512 + idx
    S_SHL_I             R15, R3,  2,        CTRL_ALU(6)     ; lane*4
    S_IMAD_I            R14, R14, 256, R15, CTRL_ALU(6)     ; byte off
    S_MOV_C0            R40, 0x160, CTRL_ALU(1)             ; ws_far_k16_va
    S_MOV_C0            R41, 0x164, CTRL_ALU(1)
    S_MOV_C0            R42, 0x168, CTRL_ALU(1)             ; ws_far_v16_va
    S_MOV_C0            R43, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x190, CTRL_ALU(1)             ; far_pos_va
    S_MOV_C0            R9,  0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R14, 1, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R14, 1, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R13, 4, R8,  CTRL_ALU(6)

    ; Verify slot matches active chunk epoch (else write clean FP16 zeros)
    S_LDG_E             R15, R8, 0, CTRL_WR(0, 2)           ; p = far_pos[slot]
    S_LOP3_I            R16, R15, 0xfffffff0, LOP3_AND, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_EQ, P1, R16, R7, CTRL_YLD(13)
    S_BRA               .dfgr_zero, PRED_NP4, CTRL_ALU(5)
    S_BRA               .dfgr_ok,   PRED_P1,  CTRL_ALU(5)

.dfgr_zero:
    S_STG_E             R40, 0,   RZ, CTRL_RD(5, 1)
    S_STG_E             R40, 128, RZ, CTRL_RD(5, 1)
    S_STG_E             R42, 0,   RZ, CTRL_RD(5, 1)
    S_STG_E             R42, 128, RZ, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BRA               .dfgr_next, PRED_PT, CTRL_ALU(5)

.dfgr_ok:
    S_IMAD_I            R15, R13, 4,   R1,  CTRL_ALU(1)     ; head = slot*4 + kh
    S_SHL_I             R16, R3,  1,        CTRL_ALU(1)     ; lane*2
    S_SHL_I             R17, R3,  3,        CTRL_ALU(6)     ; lane*8
    S_IMAD_I            R16, R15, 128, R16, CTRL_ALU(1)     ; q_off = head*128 + lane*2
    S_IMAD_I            R17, R12, 256, R17, CTRL_ALU(6)     ; dcs_off = idx*256 + lane*8

    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; far_k_q_l_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)             ; far_k_s_l_va
    S_MOV_C0            R19, 0x184, CTRL_ALU(1)
    S_MOV_C0            R20, 0x1b8, CTRL_ALU(1)             ; rope_delta_cos_va
    S_MOV_C0            R21, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1c0, CTRL_ALU(1)             ; rope_delta_sin_va
    S_MOV_C0            R23, 0x1c4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R16, 1, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R15, 2, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R17, 1, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R17, 1, R22, CTRL_ALU(6)

    S_LDG_E_U16         R24, R8,  0,  CTRL_WR(0, 1)         ; k0, k1 (int8x2)
    S_LDG_E_U16         R25, R8,  64, CTRL_WR(0, 1)         ; k2, k3 (int8x2)
    S_LDG_E_U16         R26, R18, 0,  CTRL_WR(1, 2)         ; ks (fp16)
    S_LDG_E_64          R32, R20, 0,  CTRL_WR(2, 1)         ; cd0, cd1
    S_LDG_E_64          R34, R22, 0,  CTRL_WR(3, 2)         ; sd0, sd1

    ; Unpack ks (bar 1 -> R18:R19 free after wait!) and k0..k3 (bar 0)
    S_F16_TO_F32_H0     R27, R26, CTRL_WAIT(2, 1)
    S_PRMT_I            R16, R24, 0x8880, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R17, R24, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R18, R25, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R19, R25, 0x9991, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R17, R17, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R18, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 0x4b400000, RZ, CTRL_ALU(5)
    S_FADD_I            R16, R16, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R17, R17, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R18, R18, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R19, R19, 0xcb400000, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R27, CTRL_ALU(1)          ; k0
    S_FMUL_R            R17, R17, R27, CTRL_ALU(1)          ; k1
    S_FMUL_R            R18, R18, R27, CTRL_ALU(1)          ; k2 (dim +64)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(6)          ; k3 (dim +65)

    ; Exact angle addition: R(base_pos + idx) = R(base_pos) * R(idx)
    ; Wait bars 2 & 3 (cd/sd -> R20..R23 free!)
    S_FMUL_R            R20, R28, R32, CTRL_WAIT(12, 1)     ; cb0*cd0
    S_FMUL_R            R21, R30, R32, CTRL_ALU(1)          ; sb0*cd0
    S_FMUL_R            R22, R29, R33, CTRL_ALU(1)          ; cb1*cd1
    S_FMUL_R            R23, R31, R33, CTRL_ALU(6)          ; sb1*cd1
    S_FFMA_NEGA_R       R20, R30, R34, R20, CTRL_ALU(1)     ; c0 = cb0*cd0 - sb0*sd0
    S_FFMA_R            R21, R28, R34, R21, CTRL_ALU(1)     ; s0 = sb0*cd0 + cb0*sd0
    S_FFMA_NEGA_R       R22, R31, R35, R22, CTRL_ALU(1)     ; c1 = cb1*cd1 - sb1*sd1
    S_FFMA_R            R23, R29, R35, R23, CTRL_ALU(6)     ; s1 = sb1*cd1 + cb1*sd1

    ; NeoX split-half RoPE: (k0,k2) by (c0,s0), (k1,k3) by (c1,s1)
    S_FMUL_R            R32, R16, R20, CTRL_ALU(1)
    S_FMUL_R            R34, R18, R20, CTRL_ALU(1)
    S_FMUL_R            R33, R17, R22, CTRL_ALU(1)
    S_FMUL_R            R35, R19, R22, CTRL_ALU(6)
    S_FFMA_NEGA_R       R32, R18, R21, R32, CTRL_ALU(1)     ; rk0
    S_FFMA_R            R34, R16, R21, R34, CTRL_ALU(1)     ; rk2
    S_FFMA_NEGA_R       R33, R19, R23, R33, CTRL_ALU(1)     ; rk1
    S_FFMA_R            R35, R17, R23, R35, CTRL_ALU(6)     ; rk3

    DF2R_PACK4_F16      R32, R33, R34, R35, R36, R37
    S_STG_E             R40, 0,   R36, CTRL_RD(5, 1)
    S_STG_E             R40, 128, R37, CTRL_RD(5, 1)

    ; Values V (no RoPE): dequantize and store FP16x2
    S_SHL_I             R16, R3,  1,        CTRL_ALU(6)
    S_IMAD_I            R16, R15, 128, R16, CTRL_ALU(6)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; far_v_q_l_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x188, CTRL_ALU(1)             ; far_v_s_l_va
    S_MOV_C0            R19, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R16, 1, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R15, 2, R18, CTRL_ALU(6)

    S_LDG_E_U16         R24, R8,  0,  CTRL_WR(0, 1)
    S_LDG_E_U16         R25, R8,  64, CTRL_WR(0, 1)
    S_LDG_E_U16         R26, R18, 0,  CTRL_WR(1, 2)

    S_F16_TO_F32_H0     R27, R26, CTRL_WAIT(2, 1)
    S_PRMT_I            R16, R24, 0x8880, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R17, R24, 0x9991, RZ, CTRL_ALU(1)
    S_PRMT_I            R18, R25, 0x8880, RZ, CTRL_ALU(1)
    S_PRMT_I            R19, R25, 0x9991, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R17, R17, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R18, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 0x4b400000, RZ, CTRL_ALU(5)
    S_FADD_I            R16, R16, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R17, R17, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R18, R18, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            R19, R19, 0xcb400000, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R27, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R27, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R27, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(6)

    DF2R_PACK4_F16      R16, R17, R18, R19, R38, R39
    S_STG_E             R42, 0,   R38, CTRL_RD(5, 1)
    S_STG_E             R42, 128, R39, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dfgr_next:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R10, 2, CTRL_YLD(13)
    S_BRA               .dfgr_lp, PRED_P0, CTRL_ALU(5)

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
