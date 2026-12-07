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

; Convert raw IEEE-754 FP32 score bits (%1) and chunk index (%2) into
; strictly monotonic unsigned 64-bit descending key (%3=hi, %4=lo).
;   - Canonicalizes -0.0 -> +0.0 (so -0.0 and +0.0 tie on smaller chunk index).
;   - Eligible iff score > -FLT_MAX (ordered): ord in [0x00800001, 0xff800000].
;   - Rejects -FLT_MAX, -inf, +NaN, and -NaN -> (0, 0).
;   - Valid key_lo = ~chunk_idx (smaller chunk index produces larger key_lo).
; Uses scratch %5, %6 and predicate P1.
%macro DF2R_ORDER_SCORE 6
    S_ISETP_U32_I       CMP_NE, P1, %1, 0x80000000, CTRL_ALU(6)
    S_SEL_I             %5, %1, 0, P1, CTRL_ALU(4)          ; canon -0.0 -> +0.0
    S_ISETP_S32_I       CMP_LT, P1, %5, 0, CTRL_ALU(1)      ; sign bit == 1?
    S_MOV_I             %6, 0xffffffff, CTRL_ALU(6)         ; neg mask (P1=7c, IMAD->INT=6c)
    S_SEL_I             %6, %6, 0x80000000, P1, CTRL_ALU(4) ; neg->0xffffffff, pos->0x80000000
    S_LOP3_R            %5, %5, %6, LOP3_XOR, CTRL_ALU(4)   ; order_float(bits)
    ; Eligible iff u32(ord - 0x00800001) < 0xff000000 (0xff7fffff == -0x00800001 mod 2^32)
    S_IADD3_I           %6, %5, 0xff7fffff, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P1, %6, 0xff000000, CTRL_ALU(1)
    S_LOP3_I            %6, %2, 0xffffffff, LOP3_XOR, CTRL_ALU(5) ; ~c (P1 gap = 6c)
    S_SEL_I             %3, %5, 0, P1, CTRL_ALU(1)          ; key_hi (0 if ineligible)
    S_SEL_I             %4, %6, 0, P1, CTRL_ALU(4)          ; key_lo (0 if ineligible)
%endmacro

; 1 step of 32-lane 64-bit unsigned (R2=hi, R3=lo) bitonic compare-exchange.
;   Args: %1=j (1,2,4,8,16), %2=k (2,4,8,16,32; 32 -> descending merge),
;         %3=log2(j) (0..4), %4=log2(k) (1..5).
;   Uses R23=const 1 (odd), R26=lane, scratch R16..R21, P2..P4, bars 0..1.
;   Leaves all bars drained and >= 6c stall on R2, R3 for next SHFL.
%macro DF2R_BITONIC_STEP 4
    S_SHFL_BFLY         R16, R2, %1, CTRL_WR(0, 1)          ; partner_hi (bar 0)
    S_SHFL_BFLY         R17, R3, %1, CTRL_WR(1, 1)          ; partner_lo (bar 1)
    ; want_min (R18 in {0,1}) overlapped with SHFL latency:
    ;   k < 32:  ((lane >> log2(j)) ^ (lane >> log2(k))) & 1   (LOP3 0x48 = (A ^ C) & B)
    ;   k == 32: (lane >> log2(j)) & 1
    %if %2 < 32
        %if %3 == 0
            S_SHF_R_U32_I   R19, R26, %4, CTRL_ALU(4)
            S_LOP3_3I       R18, R26, 1, R19, 0x48, CTRL_ALU(1)
        %else
            S_SHF_R_U32_I   R18, R26, %3, CTRL_ALU(1)
            S_SHF_R_U32_I   R19, R26, %4, CTRL_ALU(4)
            S_LOP3_3I       R18, R18, 1, R19, 0x48, CTRL_ALU(1)
        %endif
    %else
        %if %3 == 0
            S_LOP3_I        R18, R26, 1, LOP3_AND, CTRL_ALU(2)
        %else
            S_SHF_R_U32_I   R18, R26, %3, CTRL_ALU(4)
            S_LOP3_I        R18, R18, 1, LOP3_AND, CTRL_ALU(1)
        %endif
    %endif
    ; pgt = (R16 > R2) || (R16 == R2 && R17 > R3); take_partner = pgt ^ want_min
    S_ISETP_U32_R       CMP_GT, P2, R16, R2, CTRL_WAIT(3, 1) ; drain bars 0+1
    S_ISETP_U32_R       CMP_EQ, P3, R16, R2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R17, R3, CTRL_ALU(4)    ; P2,P3,P4 each >= 6c before SEL
    S_SEL_I             R19, R23, 0, P2, CTRL_ALU(1)        ; hi_gt
    S_SEL_I             R20, R23, 0, P3, CTRL_ALU(1)        ; hi_eq
    S_SEL_I             R21, R23, 0, P4, CTRL_ALU(4)        ; lo_gt
    S_LOP3_3R           R19, R19, R20, R21, LOP3_A_OR_BC, CTRL_ALU(4) ; 2 odd + 1 even (0 bank conflict)
    S_LOP3_R            R19, R19, R18, LOP3_XOR, CTRL_ALU(4) ; take_partner
    S_ISETP_U32_I       CMP_NE, P2, R19, 0, CTRL_ALU(6)     ; P2 -> SEL >= 6c
    S_SEL_R             R2,  R16, R2, P2, CTRL_ALU(1)
    S_SEL_R             R3,  R17, R3, P2, CTRL_ALU(6)       ; R2=7c, R3=6c >= 6c for SHFL
%endmacro

; 64-bit unsigned half-cleaner max: (R2, R3) = max((R0, R1), (R16, R17)).
;   %1 = scoreboard wait mask on first ISETP (0 if already drained).
;   Uses R19 scratch, P2..P4. Leaves >= 6c stall on R2, R3 for SHFL.
%macro DF2R_HALF_CLEAN_MAX 1
    S_ISETP_U32_R       CMP_GT, P2, R16, R0, CTRL_WAIT(%1, 1)
    S_ISETP_U32_R       CMP_EQ, P3, R16, R0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R17, R1, CTRL_ALU(6)    ; P4 -> SEL >= 6c
    S_SEL_R             R19, R17, R1,  P4, CTRL_ALU(4)      ; max_lo on tie
    S_SEL_R             R3,  R19, R1,  P3, CTRL_ALU(4)      ; hi_eq ? max_lo : R1
    S_SEL_R             R2,  R16, R0,  P2, CTRL_ALU(1)      ; hi_gt ? R16 : R0
    S_SEL_R             R3,  R17, R3,  P2, CTRL_ALU(6)      ; hi_gt ? R17 : R3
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
;    Selects top K <= 32 eligible chunks per local kvh via parallel 32-lane
;    warp-bitonic streaming compaction + 3-barrier SMEM tree merge (8->4->2->1),
;    parallel 32-lane far_cpos load + ascending bitonic chronological sort,
;    branchless ballot overlap trim against [p0 - 2048 + found*16, p0), and
;    parallel 32-lane coalesced output store.
;    Bit-exact tie-breaking: smaller chunk slot wins equal score (including
;    -0.0 == +0.0) and equal far_cpos; -FLT_MAX / -inf / NaN safely excluded.
;    Handles worst-case clustering (all 32 winners inside one warp or 4 threads).
;    When p0 <= 2048, writes out_nfar[kh] = 0 and exits immediately.
;    grid = (4, 1, 1), block = 256 (8w), regs = 48 (max GP R38), smem = 0x400
;
;    SMEM layout (1,024 B exact, 0-way bank-conflict-free 64-bit access):
;      4 slots x 32 lanes x 8 B {u32 key_hi, u32 key_lo} (slot*256 + lane*8)
;      +0x000..0x0FF: slot 0 (W warp 4 -> R warp 0 across BAR #1)
;      +0x100..0x1FF: slot 1 (W warp 5 -> R warp 1 across BAR #1)
;      +0x200..0x2FF: slot 2 (W warp 6 -> R warp 2 BAR #1; W warp 2 -> R warp 0 BAR #2)
;      +0x300..0x3FF: slot 3 (W warp 7 -> R warp 3 BAR #1; W warp 3 -> R warp 1 BAR #2;
;                             W warp 1 -> R warp 0 BAR #3)
;
;    c0[0x160] u64 out_topidx_va   ([4, 32] i32; padded with -1 beyond n_far)
;    c0[0x168] u64 out_nfar_va     ([4] u32)
;    c0[0x170] u64 scores_va       ([4, nc] f32)
;    c0[0x178] u64 far_cpos_va     ([nc] i32)
;    c0[0x180] u64 state_va        ([+44]=df2_ctx_len p0; 0 -> p0_imm)
;    c0[0x188] u32 nc              (0..2048; clamped to 2048)
;    c0[0x18c] u32 k_ret           (0..32; clamped to 32)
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

    ; Prefetch up to 8 coalesced chunk scores into R8..R15 in parallel
    S_MOV_C0            R16, 0x170, CTRL_ALU(1)             ; scores_va
    S_MOV_C0            R17, 0x174, CTRL_ALU(6)
    S_IMAD_R            R18, R25, R31, R24, CTRL_ALU(6)     ; kh*nc + tid
    S_IMAD_WIDE_U32_I   R16, R18, 4, R16, CTRL_ALU(6)

    %assign _dj 0
    %rep 8
        S_MOV_R         (8 + _dj), R33, CTRL_ALU(1)
        S_IADD3_I       R18, R24, (_dj * 256), RZ, CTRL_ALU(4)
        S_ISETP_U32_R   CMP_LT, P0, R18, R31, CTRL_YLD(13)
        S_LDG_E         (8 + _dj), R16, (_dj * 1024), CTRL_WR(0, 2), PRED_P0
        %assign _dj (_dj + 1)
    %endrep

    ; Overlap warp state initialization with in-flight score loads
    S_MOV_I             R0,  0, CTRL_ALU(1)                 ; cur_hi = 0
    S_MOV_I             R1,  0, CTRL_ALU(1)                 ; cur_lo = 0
    S_MOV_I             R4,  0, CTRL_ALU(1)                 ; th_hi = lane31(cur_hi)
    S_MOV_I             R5,  0, CTRL_ALU(1)                 ; has_any = 0 (uniform/warp)
    S_MOV_R             R6,  R24, CTRL_ALU(1)               ; c = tid + r*256
    S_MOV_I             R7,  0, CTRL_ALU(1)                 ; r = 0..7
    S_MOV_I             R23, 1, CTRL_ALU(1)                 ; const 1 (odd bank)
    S_SHL_I             R38, R27, 5, CTRL_ALU(1)            ; warp_base = wid*32 + r*256
    S_SHL_I             R35, R26, 3, CTRL_ALU(1)            ; lane_off = lane * 8
    S_LOP3_I            R34, R26, 31, LOP3_XOR, CTRL_ALU(6) ; lane ^ 31 (INT->IMAD 6c)
    S_SHL_I             R34, R34, 3, CTRL_WAIT(1, 6)        ; lane_rev_off; drain bar 0!

    ; ========================================================================
    ; Phase 1: Per-Warp Streaming Bitonic Top-32 (<= 8 rounds, 0 BAR.SYNC!)
    ;   In round r, every chunk index c >= r*256 + wid*32 strictly exceeds all
    ;   indices from prior rounds (<= (r-1)*256 + wid*32 + 31), so c_hi > th_hi
    ;   is both necessary and sufficient for an incoming chunk to beat lane 31.
    ; ========================================================================
.dftk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R38, R31, CTRL_YLD(13)  ; warp_base >= nc? (uniform)
    S_BRA               .dftk_tree, PRED_P0, CTRL_ALU(5)

    ; 3-level binary mux: R18 = sc[r] from R8..R15 (0 branches)
    S_LOP3_I            R19, R7, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R20, R7, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R7, 4, LOP3_AND, CTRL_ALU(2)
    S_ISETP_U32_I       CMP_NE, P1, R19, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_ALU(4)
    S_SEL_R             R18, R9,  R8,  P1, CTRL_ALU(1)
    S_SEL_R             R19, R11, R10, P1, CTRL_ALU(1)
    S_SEL_R             R20, R13, R12, P1, CTRL_ALU(1)
    S_SEL_R             R21, R15, R14, P1, CTRL_ALU(4)
    S_SEL_R             R18, R19, R18, P2, CTRL_ALU(1)
    S_SEL_R             R20, R21, R20, P2, CTRL_ALU(4)
    S_SEL_R             R18, R20, R18, P3, CTRL_ALU(4)

    DF2R_ORDER_SCORE    R18, R6, R2, R3, R19, R20

    ; Lossless ballot skip when no lane can enter this warp's sorted Top-32
    S_ISETP_U32_R       CMP_GT, P1, R2, R4, CTRL_YLD(13)    ; c_hi > th_hi?
    S_VOTE_ANY          R19, P0, P1, CTRL_YLD(13)           ; uniform warp predicate P0
    S_BRA               .dftk_lp_nxt, PRED_NP0, CTRL_ALU(5)

    S_MOV_I             R29, 0, CTRL_ALU(1)                 ; ret_id = 0 (.dftk_ret_inc)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BRA               .dftk_sort32, PRED_PT, CTRL_ALU(5)

.dftk_ret_inc:
    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_YLD(13)     ; has_any != 0? (uniform)
    S_BRA               .dftk_do_lpmerge, PRED_P0, CTRL_ALU(5)

    ; First non-empty round: adopt inc_desc directly without 5-step merge
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(1)
    S_MOV_I             R5, 1,  CTRL_ALU(6)                 ; R0 gap = 8c >= 6c
    S_SHFL_IDX          R4, R0, 31, CTRL_WR(0, 2)           ; th_hi = lane31(R0)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .dftk_lp_nxt, PRED_PT, CTRL_ALU(5)

.dftk_do_lpmerge:
    ; Bitonic merge: max(cur[lane], inc[31 - lane]) -> 5-step descending merge32
    S_SHFL_BFLY         R16, R2, 31, CTRL_WR(0, 1)          ; inc[31 - lane].hi
    S_SHFL_BFLY         R17, R3, 31, CTRL_WR(1, 2)          ; inc[31 - lane].lo
    DF2R_HALF_CLEAN_MAX 3
    S_MOV_I             R29, 1, CTRL_ALU(1)                 ; ret_id = 1 (.dftk_ret_lpmerge)
    S_BRA               .dftk_merge32, PRED_PT, CTRL_ALU(5)

.dftk_ret_lpmerge:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(6)                 ; R0 gap = 7c >= 6c
    S_SHFL_IDX          R4, R0, 31, CTRL_WR(0, 2)           ; update th_hi
    S_NOP               CTRL_WAIT(1, 1)

.dftk_lp_nxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R7,  R7,  1,   RZ, CTRL_ALU(1)      ; r++
    S_IADD3_I           R6,  R6,  256, RZ, CTRL_ALU(1)      ; c += 256
    S_IADD3_I           R38, R38, 256, RZ, CTRL_ALU(4)      ; warp_base += 256
    S_BRA               .dftk_lp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 2: 3-Barrier Parallel SMEM Tree Merge (8 -> 4 -> 2 -> 1 warps)
    ;   All 8 warps execute BAR #1, #2, #3 (deadlock-free; 0 WAW/WAR across slots).
    ; ========================================================================
.dftk_tree:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Stage 1 store: warps 4..7 store into slots 0..3
    S_ISETP_U32_I       CMP_LT, P0, R27, 4, CTRL_YLD(13)
    S_BRA               .dftk_bar1, PRED_P0, CTRL_ALU(5)

    S_IADD3_I           R22, R27, -4, RZ, CTRL_ALU(6)       ; slot = wid - 4
    S_SHL_I             R22, R22, 8, CTRL_ALU(6)            ; slot * 256
    S_IADD3_R           R22, R22, R35, RZ, CTRL_ALU(6)      ; + lane * 8
    S_STS_64            R22, 0, R0, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dftk_bar1:
    S_BAR_SYNC          CTRL_ALU(6)                         ; BAR #1 of 3

    ; Stage 1 merge: warps 0..3 load partner slot wid reversed & merge
    S_ISETP_U32_I       CMP_GE, P0, R27, 4, CTRL_YLD(13)
    S_BRA               .dftk_bar2, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R22, R27, 8, CTRL_ALU(6)            ; wid * 256
    S_IADD3_R           R22, R22, R34, RZ, CTRL_ALU(6)      ; + (lane ^ 31) * 8
    S_LDS_64            R16, R22, 0, CTRL_WR(0, 2)
    S_WARPSYNC_ALL      CTRL_WAIT(1, 6)
    DF2R_HALF_CLEAN_MAX 0
    S_MOV_I             R29, 2, CTRL_ALU(1)                 ; ret_id = 2 (.dftk_ret_t1)
    S_BRA               .dftk_merge32, PRED_PT, CTRL_ALU(5)

.dftk_ret_t1:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(6)
    ; Warps 2..3 overwrite their own private slot wid (0x200 / 0x300)
    S_ISETP_U32_I       CMP_LT, P0, R27, 2, CTRL_YLD(13)
    S_BRA               .dftk_bar2, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R22, R27, 8, CTRL_ALU(6)            ; wid * 256
    S_IADD3_R           R22, R22, R35, RZ, CTRL_ALU(6)      ; + lane * 8
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_STS_64            R22, 0, R0, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dftk_bar2:
    S_BAR_SYNC          CTRL_ALU(6)                         ; BAR #2 of 3

    ; Stage 2 merge: warps 0..1 load partner slot (wid + 2) reversed & merge
    S_ISETP_U32_I       CMP_GE, P0, R27, 2, CTRL_YLD(13)
    S_BRA               .dftk_bar3, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R22, R27, 8, CTRL_ALU(6)            ; wid * 256
    S_IADD3_R           R22, R22, R34, RZ, CTRL_ALU(6)      ; + (lane ^ 31) * 8
    S_LDS_64            R16, R22, 0x200, CTRL_WR(0, 2)      ; slot wid + 2
    S_WARPSYNC_ALL      CTRL_WAIT(1, 6)
    DF2R_HALF_CLEAN_MAX 0
    S_MOV_I             R29, 3, CTRL_ALU(1)                 ; ret_id = 3 (.dftk_ret_t2)
    S_BRA               .dftk_merge32, PRED_PT, CTRL_ALU(5)

.dftk_ret_t2:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(6)
    ; Warp 1 overwrites its own private slot 3 (0x300)
    S_ISETP_U32_I       CMP_EQ, P0, R27, 0, CTRL_YLD(13)
    S_BRA               .dftk_bar3, PRED_P0, CTRL_ALU(5)

    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_STS_64            R35, 0x300, R0, CTRL_RD(5, 2)       ; R35 = lane * 8
    S_NOP               CTRL_WAIT(32, 1)

.dftk_bar3:
    S_BAR_SYNC          CTRL_ALU(6)                         ; BAR #3 of 3

    ; Warps 1..7 exit; Warp 0 finishes Stage 3, chrono sort, trim & output
    S_ISETP_U32_I       CMP_NE, P0, R27, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS_64            R16, R34, 0x300, CTRL_WR(0, 2)      ; R34 = (lane ^ 31) * 8
    S_WARPSYNC_ALL      CTRL_WAIT(1, 6)
    DF2R_HALF_CLEAN_MAX 0
    S_MOV_I             R29, 4, CTRL_ALU(1)                 ; ret_id = 4 (.dftk_ret_t3)
    S_BRA               .dftk_merge32, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 3 (Warp 0): Parallel far_cpos LDG, Bitonic Chrono Sort, Trim & STG
    ; ========================================================================
.dftk_ret_t3:
    ; Global Top-32 descending in (R2, R3); lane selected iff R2 != 0 && lane < k_ret
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R26, R32, CTRL_ALU(5)   ; P1=6c, P2=6c at SEL
    S_SEL_I             R18, R23, 0, P1, CTRL_ALU(1)
    S_SEL_I             R19, R23, 0, P2, CTRL_ALU(4)
    S_LOP3_R            R18, R18, R19, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P5, R18, 0, CTRL_YLD(13)    ; P5 = selected
    S_VOTE_ANY          R19, P0, P5, CTRL_YLD(13)
    S_MOV_I             R30, 0, CTRL_ALU(1)                 ; default found = 0
    S_MOV_I             R15, 0xffffffff, CTRL_ALU(1)        ; default cslot = -1
    S_BRA               .dftk_write, PRED_NP0, CTRL_ALU(5)

    ; Parallel 32-lane LDG of far_cpos[cslot] (1 round-trip vs 32 serialized)
    S_LOP3_I            R18, R3, 0xffffffff, LOP3_XOR, CTRL_ALU(1) ; cslot = ~key_lo
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)             ; far_cpos_va
    S_MOV_C0            R17, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R18, 4, R16, CTRL_ALU(6)
    S_MOV_I             R14, 0, CTRL_ALU(6)
    S_LDG_E             R14, R16, 0, CTRL_WR(0, 2), PRED_P5 ; cpos (bar 0)
    ; Descending key for ascending signed far_cpos, tie: smaller cslot first:
    ;   cp_key_hi = cpos ^ 0x7fffffff (INT32_MIN->0xffffffff .. INT32_MAX->0x00000000)
    ;   cp_key_lo = ~cslot (>= 0xfffff800 for cslot <= 2047; strictly > invalid 0)
    S_LOP3_I            R14, R14, 0x7fffffff, LOP3_XOR, CTRL_WAIT(1, 4)
    S_SEL_I             R2,  R14, 0, P5, CTRL_ALU(1)
    S_SEL_I             R3,  R3,  0, P5, CTRL_ALU(1)
    S_MOV_I             R29, 5, CTRL_ALU(1)                 ; ret_id = 5 (.dftk_ret_cp)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BRA               .dftk_sort32, PRED_PT, CTRL_ALU(5)

.dftk_ret_cp:
    ; Unpack sorted ascending (cpos, cslot); valid lanes have R3 != 0
    S_LOP3_I            R14, R2, 0x7fffffff, LOP3_XOR, CTRL_ALU(1) ; cpos (i32)
    S_LOP3_I            R15, R3, 0xffffffff, LOP3_XOR, CTRL_ALU(1) ; cslot (u32)
    ; Exact parallel trailing overlap trim against [p0 - 2048 + found*16, p0):
    ;   new_found = max({lane + 1 : valid && cpos <s (p0 - 2048) + (lane + 1)*16}, 0)
    S_IADD3_I           R18, R28, -2048, RZ, CTRL_ALU(1)    ; p_lo = p0 - 2048
    S_IADD3_I           R19, R26, 1, RZ, CTRL_ALU(6)        ; lane + 1
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)            ; (lane + 1) * 16
    S_IADD3_R           R18, R18, R19, RZ, CTRL_ALU(4)      ; local_start(lane)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(1)      ; valid?
    S_ISETP_S32_R       CMP_LT, P2, R14, R18, CTRL_ALU(5)   ; cpos <s local_start?
    S_SEL_I             R18, R23, 0, P1, CTRL_ALU(1)
    S_SEL_I             R19, R23, 0, P2, CTRL_ALU(4)
    S_LOP3_R            R18, R18, R19, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R18, 0, CTRL_YLD(13)
    S_VOTE_ANY          R19, P0, P1, CTRL_ALU(6)            ; keep_ok ballot mask
    ; Branchless msb_plus_1(R19) -> R30 in 0..32 (0 SMEM, 0 loops)
    S_MOV_I             R30, 0, CTRL_ALU(6)
    %assign _ms 16
    %rep 5
        S_SHF_R_U32_I   R20, R19, _ms, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, P1, R20, 0, CTRL_ALU(1)
        S_IADD3_I       R21, R30, _ms, RZ, CTRL_ALU(5)      ; P1 gap = 6c
        S_SEL_R         R19, R20, R19, P1, CTRL_ALU(1)
        S_SEL_R         R30, R21, R30, P1, CTRL_ALU(4)
        %assign _ms (_ms >> 1)
    %endrep
    S_IADD3_R           R30, R30, R19, RZ, CTRL_ALU(4)      ; new_found (0..32)

.dftk_write:
    ; Parallel 32-lane coalesced 128B write of out_topidx[kh, 0..31] + lane-0 out_nfar[kh]
    S_MOV_C0            R16, 0x168, CTRL_ALU(1)             ; out_nfar_va
    S_MOV_C0            R17, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R36, 0x160, CTRL_ALU(1)             ; out_topidx_va
    S_MOV_C0            R37, 0x164, CTRL_ALU(1)
    S_IMAD_I            R18, R25, 32, R26, CTRL_ALU(6)      ; kh * 32 + lane
    S_IMAD_WIDE_U32_I   R16, R25, 4, R16, CTRL_ALU(1)       ; &out_nfar[kh]
    S_IMAD_WIDE_U32_I   R36, R18, 4, R36, CTRL_ALU(1)       ; &out_topidx[kh, lane]
    S_ISETP_U32_R       CMP_LT, P1, R26, R30, CTRL_ALU(1)   ; lane < found?
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_YLD(12)    ; lane == 0?
    S_SEL_I             R18, R15, 0xffffffff, P1, CTRL_ALU(6) ; cslot or -1 pad
    S_STG_E             R16, 0, R30, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R36, 0, R18, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

    ; ========================================================================
    ; Shared 15-Step 32-Lane Bitonic Sort / 5-Step Merge (R2=hi, R3=lo desc)
    ;   Dispatched via R29 in {0..5} to stay well below the 12 KiB L0I$ cliff.
    ; ========================================================================
.dftk_sort32:
    DF2R_BITONIC_STEP   1,  2,  0, 1
    DF2R_BITONIC_STEP   2,  4,  1, 2
    DF2R_BITONIC_STEP   1,  4,  0, 2
    DF2R_BITONIC_STEP   4,  8,  2, 3
    DF2R_BITONIC_STEP   2,  8,  1, 3
    DF2R_BITONIC_STEP   1,  8,  0, 3
    DF2R_BITONIC_STEP   8,  16, 3, 4
    DF2R_BITONIC_STEP   4,  16, 2, 4
    DF2R_BITONIC_STEP   2,  16, 1, 4
    DF2R_BITONIC_STEP   1,  16, 0, 4
.dftk_merge32:
    DF2R_BITONIC_STEP   16, 32, 4, 5
    DF2R_BITONIC_STEP   8,  32, 3, 5
    DF2R_BITONIC_STEP   4,  32, 2, 5
    DF2R_BITONIC_STEP   2,  32, 1, 5
    DF2R_BITONIC_STEP   1,  32, 0, 5

    S_ISETP_U32_I       CMP_EQ, P0, R29, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R29, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R29, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R29, 3, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R29, 4, CTRL_YLD(12)
    S_BRA               .dftk_ret_inc,     PRED_P0, CTRL_ALU(5)
    S_BRA               .dftk_ret_lpmerge, PRED_P1, CTRL_ALU(5)
    S_BRA               .dftk_ret_t1,      PRED_P2, CTRL_ALU(5)
    S_BRA               .dftk_ret_t2,      PRED_P3, CTRL_ALU(5)
    S_BRA               .dftk_ret_t3,      PRED_P4, CTRL_ALU(5)
    S_BRA               .dftk_ret_cp,      PRED_PT, CTRL_ALU(5)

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
