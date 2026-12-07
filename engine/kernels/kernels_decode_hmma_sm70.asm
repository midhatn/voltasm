; ============================================================================
; kernels_decode_hmma_sm70.asm - Experiment Q19 (Lossless Decode Rocket)
;   Target: Cut --dflash2 cycle time from 29.1 ms -> ~12-14 ms (~350-600+ tok/s!)
;   Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> Volta SM70 SASS.
;   Uniform 64 KB SMEM / 64 KB L1 carveout compatible across ALL 13 kernels!
;
; Kernel Inventory (13 SM70 SASS kernels across 4 groups):
;   Group 1 - Split-K=16 FlashDecoding for DFlash2 W=2048 Ring SWA (-2.5 ms @ long ctx):
;     1. k_df2_swa_attn_b8_splitk_sm70         grid=(16, 16, 1),    blk=256, regs=64, smem=0x2000
;     2. k_df2_swa_attn_b8_splitk_red_sm70     grid=(16, 8, 1),     blk=32,  regs=48, smem=0x400
;   Group 2 - BN=8 Volta HMMA.884 96-Bit Planar Q6_K LM-Head + Fused Top-16 (-3.3 ms/cycle):
;     3. k_q19_repack_q6k_planar_sm70          grid=(n_rows, 1, 1), blk=320, regs=48, smem=0x400
;     4. k_lmhead_b8_hmma_planar_q6k_sm70      grid=(240, 1, 1),    blk=128, regs=64, smem=0x5500
;   Group 3 - Parallel GPU-Local CandidateSelector (-1.2 ms/cycle, exact 7/7 parity):
;     5. k_df2_top16_merge_sm70                grid=(7, 1, 1),      blk=256, regs=48, smem=0x8400
;     6. k_df2_sel_gather_succ_sm70            grid=(112, 1, 1),    blk=256, regs=32, smem=0x400
;     7. k_df2_selector_walk_fast_sm70         grid=(1, 1, 1),      blk=256, regs=48, smem=0x1000
;   Group 4 - --decode-raw Compact Raw GGUF BN=8 HMMA (ALL 6 Quants, -4.96 GB/GPU, -10 ms verify):
;     8. k_gemv_bn8_hmma_q5k_raw_v2_sm70       grid=(M/32, sk, 1),  blk=128, regs=64, smem=0x5000
;     9. k_gemv_bn8_hmma_q6k_raw_v2_sm70       grid=(M/32, sk, 1),  blk=128, regs=64, smem=0x5000
;    10. k_gemv_bn8_hmma_q4k_raw_sm70          grid=(M/32, sk, 1),  blk=128, regs=64, smem=0x5000
;    11. k_gemv_bn8_hmma_q8_0_raw_sm70         grid=(M/32, sk, 1),  blk=128, regs=64, smem=0x5000
;    12. k_gemv_bn8_hmma_iq4_xs_raw_sm70       grid=(M/32, sk, 1),  blk=128, regs=64, smem=0x5100
;    13. k_gemv_bn8_hmma_iq4_nl_raw_sm70       grid=(M/32, sk, 1),  blk=128, regs=64, smem=0x5100
; ============================================================================

; Guarded shared FP32 constants (zero collisions with kernels_all_q38.asm or P3!)
%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_NEG_ONE
%define F32_NEG_ONE             0xbf800000
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6             0x358637bd
%endif
%ifndef F32_INV_5120
%define F32_INV_5120            0x394ccccd
%endif
%ifndef F32_INV_SQRT128
%define F32_INV_SQRT128         0x3db504f3
%endif
%ifndef F32_LOG2E
%define F32_LOG2E               0x3fb8aa3b
%endif
%ifndef F32_NEG_INF
%define F32_NEG_INF             0xff800000
%endif
%ifndef F32_NEG_BIG
%define F32_NEG_BIG             0xf1800000
%endif
%ifndef F32_MAGIC_U32
%define F32_MAGIC_U32           0x4b000000
%endif
%ifndef F32_NEG_MAGIC_U32
%define F32_NEG_MAGIC_U32       0xcb000000
%endif
%ifndef F32_NEG_MAGIC_P32
%define F32_NEG_MAGIC_P32       0xcb000020
%endif
%ifndef F32_NEG_MAGIC_P128
%define F32_NEG_MAGIC_P128      0xcb000080
%endif
%ifndef LOP3_AB_OR_C
%define LOP3_AB_OR_C            0xea
%endif

%define Q19_F32_POS_INF         0x7f800000  ; +inf
%define Q19_F32_16              0x41800000  ; 16.0f
%define Q19_F32_32              0x42000000  ; 32.0f
%define Q19_F32_64              0x42800000  ; 64.0f
%define Q19_F32_256             0x43800000  ; 256.0f
%define Q19_F32_NEG_1P5         0xbfc00000  ; -1.5f
%define Q19_F32_127             0x42fe0000  ; +127.0f
%define Q19_F32_NEG_127         0xc2fe0000  ; -127.0f
%define Q19_F32_INV_127         0x3c010204  ; 1.0f / 127.0f
%define Q19_F32_MIN_AMAX        0x0da24260  ; 1.0e-30f (matches TD_F32_MIN_AMAX; prevents 127/amax +inf -> 0*inf NaN!)
%define Q19_F32_F16_MAX         0x477fe000  ; +65504.0f (FP16 finite max)
%define Q19_F32_F16_MIN         0xc77fe000  ; -65504.0f (FP16 finite min)
%define Q19_F16X2_ONE           0x3c003c00  ; {1.0h, 1.0h} for direct FP16x2 HFMA2 unpack
%define Q19_F16X2_NEG_1P5       0xbe00be00  ; {-1.5h, -1.5h} exact FP16x2 bias multiplier

; Export all 13 Q19 SM70 SASS kernels
global k_df2_swa_attn_b8_splitk_sm70
global k_df2_swa_attn_b8_splitk_red_sm70
global k_q19_repack_q6k_planar_sm70
global k_lmhead_b8_hmma_planar_q6k_sm70
global k_q19_f32_to_f16_5120_sm70
global k_df2_top16_merge_sm70
global k_df2_sel_gather_succ_sm70
global k_df2_selector_walk_fast_sm70
global k_gemv_bn8_hmma_q5k_raw_v2_sm70
global k_gemv_bn8_hmma_q6k_raw_v2_sm70
global k_gemv_bn8_hmma_q4k_raw_sm70
global k_gemv_bn8_hmma_q8_0_raw_sm70
global k_gemv_bn8_hmma_iq4_xs_raw_sm70
global k_gemv_bn8_hmma_iq4_nl_raw_sm70

; ============================================================================
; SHARED Q19 HELPER MACROS (Q19_ prefix -> zero collisions!)
; ============================================================================

; Pack 4 FP32 regs (%1..%4) -> 2 packed FP16x2 regs (%5, %6) using XU bars 0..3
%macro Q19_PACK4_F16 6
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(12, 6)
%endmacro

; 4-step Volta HMMA.884.F32.F32.RC on 8x32 warp tile
%macro Q19_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Warp-wide FP32 sum reduction via 5x SHFL.BFLY on %1 (scratch %2, uses bar 0)
%macro Q19_WARP_SUM_F32 2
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

; 4-way batched warp FP32 sum reduction on %1..%1+3 (scratch %2..%2+3, bars 0..3)
%macro Q19_WARP_SUM4_F32 2
    %assign _q19_sh 16
    %rep 5
        S_SHFL_BFLY     (%2+0), (%1+0), _q19_sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     (%2+1), (%1+1), _q19_sh, CTRL_WR(1, 1)
        S_SHFL_BFLY     (%2+2), (%1+2), _q19_sh, CTRL_WR(2, 1)
        S_SHFL_BFLY     (%2+3), (%1+3), _q19_sh, CTRL_WR(3, 2)
        S_FADD_R        (%1+0), (%1+0), (%2+0), CTRL_WAIT(1, 1)
        S_FADD_R        (%1+1), (%1+1), (%2+1), CTRL_WAIT(2, 1)
        S_FADD_R        (%1+2), (%1+2), (%2+2), CTRL_WAIT(4, 1)
        S_FADD_R        (%1+3), (%1+3), (%2+3), CTRL_WAIT(8, 6)
        %assign _q19_sh (_q19_sh >> 1)
    %endrep
%endmacro

; Warp argmax reduction across 32 lanes (steps=5) or 16 lanes (steps=4)
; args: val_reg, idx_reg, tmp_v, tmp_i, steps (uses P3, bars 0..1)
%macro Q19_WARP_ARGMAX 5
    %assign _q19_am (1 << ((%5) - 1))
    %rep %5
        S_SHFL_BFLY     %3, %1, _q19_am, CTRL_WR(0, 1)
        S_SHFL_BFLY     %4, %2, _q19_am, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P3, %3, %1, CTRL_WAIT_YLD(3, 13)
        S_SEL_R         %1, %3, %1, P3, CTRL_ALU(1)
        S_SEL_R         %2, %4, %2, P3, CTRL_ALU(6)
        %assign _q19_am (_q19_am >> 1)
    %endrep
%endmacro

; Warp argmin reduction across 32 lanes (steps=5)
; args: val_reg, idx_reg, tmp_v, tmp_i, steps (uses P3, bars 0..1)
%macro Q19_WARP_ARGMIN 5
    %assign _q19_an (1 << ((%5) - 1))
    %rep %5
        S_SHFL_BFLY     %3, %1, _q19_an, CTRL_WR(0, 1)
        S_SHFL_BFLY     %4, %2, _q19_an, CTRL_WR(1, 4)
        S_FSETP_R       CMP_LT, P3, %3, %1, CTRL_WAIT_YLD(3, 13)
        S_SEL_R         %1, %3, %1, P3, CTRL_ALU(1)
        S_SEL_R         %2, %4, %2, P3, CTRL_ALU(6)
        %assign _q19_an (_q19_an >> 1)
    %endrep
%endmacro

; Quantize 4 FP32 regs (%1..%4) with precomputed inv_d (%5) -> 1 packed int8x4 u32 (%6)
; Uses tmp regs %7, %8, %9, %10 and XU bars 0..3; clobbers %1..%4!
%macro Q19_QUANT4_S8 10
    S_FMUL_R            %1, %1, %5, CTRL_ALU(1)
    S_FMUL_R            %2, %2, %5, CTRL_ALU(1)
    S_FMUL_R            %3, %3, %5, CTRL_ALU(1)
    S_FMUL_R            %4, %4, %5, CTRL_ALU(6)
    S_MOV_I             %7, Q19_F32_NEG_127, CTRL_ALU(1)
    S_MOV_I             %8, Q19_F32_127, CTRL_ALU(6)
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

; ============================================================================
; GROUP 1: SPLIT-K=16 FLASHDECODING FOR DFLASH2 W=2048 RING SWA
;   Replaces 16-CTA serial k_df2_swa_attn_b8_sm70 (2,903 us @ plen=3361)
;   with 256-CTA Stage 1 + 128-CTA Stage 2 (~260 us total -> -2.6 ms saved!).
;
;   Exact Partitioning (0 empty splits, 0 NaNs for ALL df2_ctx_len s >= 0!):
;     lo    = (s > 2047) ? (s - 2047) : 0
;     n_ctx = s - lo  (0..2047)
;     chunk = max(16, (n_ctx + 15) >> 4)  (16..128)
;     Split sk (0..15): context [p_start = lo + sk*chunk, p_end = min(s, p_start + chunk))
;     - Split 0 ALWAYS also attends the 8 bidirectional block tokens [0..7] -> l_part > 0 even when s==0!
;     - Splits sk >= 1 exit immediately if p_start >= s; when active, p_start >= lo + 16 so
;       (s + i) - p_k <= 2038 < 2048 for ALL i=0..7 -> ZERO masked tokens, l_part > 0 guaranteed!
;
;   Scratch layout @ sk_buf_va (ACT_SK_OFF, 1.016 MiB <= 10 MiB):
;     +0x000000..+0x0FFFFF (1.00 MiB): O_part[16 (qh), 8 (i), 16 (sk), 128] f32
;     +0x100000..+0x103FFF (16 KiB):   ML_part[16 (qh), 8 (i), 16 (sk)] x {f32 m, f32 l}
; ============================================================================

; Fast 2-acc Q*K (pre-scaled Q!) + online softmax + V accumulation step
; Expects: R24=smem_k_off (k_idx*256 + lane*8), R32..35=Q*inv_sqrt128, R36..39=O, R40=m, R41=l!
%macro Q19_SWA_ATTEND_KV_STEP 0
    S_LDS_64            R16, R24, 0x0000, CTRL_WR(0, 1)     ; 4 FP16 K (bar 0)
    S_LDS_64            R18, R24, 0x1000, CTRL_WR(1, 2)     ; 4 FP16 V (bar 1)

    S_F16_TO_F32_H0     R20, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R21, R16, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R17, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R17, CTRL_ALU(9)

    S_FMUL_R            R25, R32, R20, CTRL_ALU(1)
    S_FMUL_R            R26, R33, R21, CTRL_ALU(4)
    S_FFMA_R            R25, R34, R22, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R35, R23, R26, CTRL_ALU(4)
    S_FADD_R            R25, R25, R26, CTRL_ALU(6)
    Q19_WARP_SUM_F32    R25, R26                            ; score = dot(Q_scaled, K)

    S_FMAX_R            R26, R40, R25, CTRL_ALU(6)          ; m_new
    S_FSUB_R            R27, R40, R26, CTRL_ALU(1)          ; m - m_new
    S_FSUB_R            R28, R25, R26, CTRL_ALU(6)          ; score - m_new
    S_FMUL_I            R27, R27, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R28, R28, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(2, 1)   ; alpha (bar 2)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(3, 1)   ; p_w   (bar 3)

    S_F16_TO_F32_H0     R20, R18, CTRL_WAIT(2, 1)           ; unpack V while EX2 runs!
    S_F16_TO_F32_H1     R21, R18, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R19, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R19, CTRL_ALU(9)

    S_FFMA_R            R41, R41, R27, R28, CTRL_WAIT(12, 1) ; l = l*alpha + p_w
    S_MOV_R             R40, R26, CTRL_ALU(1)               ; m = m_new
    S_FMUL_R            R36, R36, R27, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R27, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R27, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R27, CTRL_ALU(6)
    S_FFMA_R            R36, R20, R28, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R21, R28, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R22, R28, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R23, R28, R39, CTRL_ALU(6)
%endmacro

; ----------------------------------------------------------------------------
; 1. k_df2_swa_attn_b8_splitk_sm70
;    grid = (16, 16, 1), block = 256 (8 warps = 8 queries), regs = 64, smem = 0x2000
;    c0[0x160] u64 sk_buf_va      (ACT_SK_OFF, >= 1.02 MiB)
;    c0[0x168] u64 q_blk_f32_va   ([8, 2048] f32 post-RoPE block Q)
;    c0[0x170] u64 kv_ring_k_va   ([2048, 4, 128] f16 ring K for this layer)
;    c0[0x178] u64 kv_ring_v_va   ([2048, 4, 128] f16 ring V for this layer)
;    c0[0x180] u64 k_blk_f16_va   ([8, 4, 128] f16 ephemeral block K)
;    c0[0x188] u64 v_blk_f16_va   ([8, 4, 128] f16 ephemeral block V)
;    c0[0x190] u64 state_va       ([+44]=df2_ctx_len s; 0 -> c0[0x198]=s_imm)
;    c0[0x198] u32 s_imm
;    c0[0x1a0] u64 ws_far_k16_va  ([4, 512, 128] f16; 0 = disabled, bit-exact SWA)
;    c0[0x1a8] u64 ws_far_v16_va  ([4, 512, 128] f16)
;    c0[0x1b0] u64 ws_far_nfar_va ([4] u32 chunk counts 0..32 per local kvh)
; ----------------------------------------------------------------------------
align 256
k_df2_swa_attn_b8_splitk_sm70:
    S_S2R               R54, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R55, SR_CTAID_X, CTRL_WR(1, 1)      ; qh  (0..15)
    S_S2R               R61, SR_CTAID_Y, CTRL_WR(2, 1)      ; sk  (0..15)
    S_S2R               R56, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R4,  0x190, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x194, CTRL_ALU(1)
    S_MOV_C0            R57, 0x198, CTRL_ALU(6)             ; s_imm
    S_LOP3_R            R6,  R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(13)
    S_LDG_E             R57, R4, 44, CTRL_WR(4, 2), PRED_P0 ; s = df2_ctx_len (bar 4)

    ; Wait SR bars 0..3 + s bar 4 (mask 31)
    ; Optional Pre-RoPE Far-KV prefix splice: active iff ws_far_k16_va != 0 &&
    ; ws_far_nfar_va != 0 && s > 2048 && n_far > 0. Sets R0 = s-2048, R1 = R0 + n_far*16.
    ; When disabled or n_far == 0: R0 = 0, R1 = 0 -> exact bit-identical stock SWA!
    S_MOV_I             R0, 0, CTRL_WAIT(31, 1)             ; far_lo
    S_MOV_I             R1, 0, CTRL_ALU(1)                  ; p_far_end (0 = off)
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)             ; ws_far_k16_va
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1b0, CTRL_ALU(1)             ; ws_far_nfar_va
    S_MOV_C0            R11, 0x1b4, CTRL_ALU(6)
    S_LOP3_R            R8,  R8,  R9,  LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R12, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R8,  0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P2, R57, 2048, CTRL_YLD(13)
    S_BRA               .swsk_stock_win, PRED_P0, CTRL_ALU(5)
    S_BRA               .swsk_stock_win, PRED_P1, CTRL_ALU(5)
    S_BRA               .swsk_stock_win, PRED_P2, CTRL_ALU(5)

    S_SHF_R_U32_I       R12, R55, 2, CTRL_ALU(6)            ; kh = qh >> 2
    S_IMAD_WIDE_U32_I   R10, R12, 4, R10, CTRL_ALU(6)
    S_LDG_E             R8,  R10, 0, CTRL_WR(4, 2)          ; n_far = ws_far_nfar[kh]
    S_ISETP_U32_I       CMP_LE, P0, R8, 32, CTRL_WAIT(16, 6)
    S_SEL_I             R8,  R8, 32, P0, CTRL_ALU(6)        ; clamp <= 32
    S_ISETP_U32_I       CMP_EQ, P0, R8, 0, CTRL_YLD(13)
    S_BRA               .swsk_stock_win, PRED_P0, CTRL_ALU(5)

    ; Active Far-KV window: exact 2048 context tokens = n_far*16 far + (2048-n_far*16) recent
    S_IADD3_I           R0, R57, -2048, RZ, CTRL_ALU(1)     ; far_lo = s - 2048
    S_SHL_I             R8, R8, 4, CTRL_ALU(6)              ; n_far_tok = n_far * 16
    S_IADD3_R           R1, R0, R8, RZ, CTRL_ALU(1)         ; p_far_end = far_lo + n_far_tok
    S_MOV_R             R6, R0, CTRL_ALU(1)                 ; lo = s - 2048
    S_MOV_I             R7, 128, CTRL_ALU(6)                ; chunk = 128 (16 active splits)
    S_BRA               .swsk_win_ready, PRED_PT, CTRL_ALU(5)

.swsk_stock_win:
    ; lo = (s > 2047) ? (s - 2047) : 0; n_ctx = s - lo; chunk = max(16, (n_ctx + 15) >> 4)
    S_IADD3_I           R6,  R57, -2047, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P0, R57, 2047, CTRL_YLD(13)
    S_SEL_I             R6,  R6,  0,  P0, CTRL_ALU(6)       ; lo
    S_ISUB_R            R7,  R57, R6, CTRL_ALU(6)           ; n_ctx (0..2047)
    S_IADD3_I           R7,  R7,  15, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R7,  R7,  4,  CTRL_ALU(6)           ; (n_ctx + 15) >> 4
    S_ISETP_U32_I       CMP_GE, P0, R7, 16, CTRL_YLD(13)
    S_SEL_I             R7,  R7,  16, P0, CTRL_ALU(6)       ; chunk (16..128)

.swsk_win_ready:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; p_start (R48) = lo + sk * chunk; p_end (R42) = min(s, p_start + chunk)
    S_IMAD_R            R48, R61, R7, R6, CTRL_ALU(6)       ; p_start
    S_IADD3_R           R42, R48, R7, RZ, CTRL_ALU(6)       ; p_start + chunk
    S_IMIN_U32_R        R42, R42, R57, CTRL_ALU(6)          ; p_end

    ; Fast CTA-wide exit for inactive splits: (sk != 0) && (p_start >= s)
    S_ISETP_U32_I       CMP_NE, P0, R61, 0, CTRL_ALU(1)     ; P0 = (sk != 0)
    S_ISETP_U32_R       CMP_GE, P1, R48, R57, CTRL_YLD(13)  ; P1 = (p_start >= s)
    S_BRA               .swsk_go, PRED_NP0, CTRL_ALU(5)     ; sk == 0 ALWAYS active!
    S_EXIT              PRED_P1, CTRL_ALU(4)                ; sk > 0 && p_start >= s -> exit!

.swsk_go:
    ; i = tid>>5 (0..7), kh = qh>>2 (0..3), pos_q (R58) = s + i
    S_SHF_R_U32_I       R59, R54, 5, CTRL_ALU(1)            ; i (0..7)
    S_SHF_R_U32_I       R60, R55, 2, CTRL_ALU(6)            ; kh (0..3)
    S_IADD3_R           R58, R57, R59, RZ, CTRL_ALU(6)      ; pos_q = s + i

    ; Load Q[i, qh, lane*4..+3] -> R32..R35 & pre-scale by 1/sqrt(128)!
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; q_blk_f32_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R6, R59, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R6, R55, 128, R6, CTRL_ALU(6)
    S_IMAD_I            R6, R56, 4,   R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R6,  4,   R4, CTRL_ALU(6)
    S_LDG_E_128         R32, R4, 0, CTRL_WR(4, 1)           ; Q[0..3] (bar 4)

    S_MOV_I             R36, F32_ZERO,    CTRL_ALU(1)       ; O0
    S_MOV_I             R37, F32_ZERO,    CTRL_ALU(1)       ; O1
    S_MOV_I             R38, F32_ZERO,    CTRL_ALU(1)       ; O2
    S_MOV_I             R39, F32_ZERO,    CTRL_ALU(1)       ; O3
    S_MOV_I             R40, F32_NEG_BIG, CTRL_ALU(1)       ; m_i
    S_MOV_I             R41, F32_ZERO,    CTRL_ALU(1)       ; l_i
    S_MOV_I             R43, 1,           CTRL_ALU(6)       ; const 1

    ; Cooperative tile loader coords: t_pos = tid>>4 (0..15), c8 = tid&15 (8 FP16 = 16B)
    S_SHL_I             R52, R54, 4, CTRL_ALU(1)            ; tid * 16
    S_SHL_I             R53, R56, 3, CTRL_ALU(1)            ; lane * 8
    S_SHF_R_U32_I       R50, R54, 4, CTRL_ALU(1)            ; t_pos (0..15)
    S_LOP3_I            R51, R54, 15, LOP3_AND, CTRL_ALU(6) ; c8 (0..15)
    S_SHL_I             R2,  R51, 4, CTRL_ALU(1)            ; c8 * 16 (byte off for ws_far)
    S_SHL_I             R51, R51, 3, CTRL_ALU(6)            ; c8 * 8 (FP16 elem)
    S_IMAD_I            R51, R60, 128, R51, CTRL_ALU(6)     ; kh*128 + c8*8

    S_MOV_C0            R44, 0x170, CTRL_ALU(1)             ; kv_ring_k_va
    S_MOV_C0            R45, 0x174, CTRL_ALU(1)
    S_MOV_C0            R46, 0x178, CTRL_ALU(1)             ; kv_ring_v_va
    S_MOV_C0            R47, 0x17c, CTRL_ALU(6)

    ; Pre-scale Q once (wait Q bar 4 = mask 16)
    S_FMUL_I            R32, R32, F32_INV_SQRT128, CTRL_WAIT(16, 1)
    S_FMUL_I            R33, R33, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I            R34, R34, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I            R35, R35, F32_INV_SQRT128, CTRL_ALU(6)

    ; Phase A: Context Ring Slice [p_start (R48) .. p_end (R42))
.swsk_ctxlp:
    S_ISETP_U32_R       CMP_GE, P0, R48, R42, CTRL_YLD(13)
    S_BRA               .swsk_blk_chk, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R6, R48, R50, RZ, CTRL_ALU(6)       ; p = p_tile + t_pos
    S_ISETP_U32_R       CMP_LT, P1, R6, R42, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R48, R1, CTRL_YLD(13)   ; pure-far tile? (false when R1==0)
    S_BRA               .swsk_ld_far, PRED_P2, CTRL_ALU(5)

    S_LOP3_I            R7, R6, 2047, LOP3_AND, CTRL_ALU(6) ; ring_slot = p & 2047
    S_IMAD_I            R7, R7, 512, R51, CTRL_ALU(6)       ; slot*4*128 + kh*128 + c8*8
    S_IMAD_WIDE_U32_I   R8,  R7, 2, R44, CTRL_ALU(1)        ; &K_ring
    S_IMAD_WIDE_U32_I   R10, R7, 2, R46, CTRL_ALU(6)        ; &V_ring
    S_LDG_E_128         R16, R8,  0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 2), PRED_P1
    S_BRA               .swsk_sts_tile, PRED_PT, CTRL_ALU(5)

.swsk_ld_far:
    ; Pure-far 16-token tile from ws_far_{k,v}16[kh, p - far_lo, c8*8]
    S_ISUB_R            R7, R6, R0, CTRL_ALU(6)             ; far_idx = p - far_lo (0..511)
    S_IMAD_I            R7, R60, 512, R7, CTRL_ALU(6)       ; kh*512 + far_idx
    S_IMAD_I            R7, R7,  256, R2, CTRL_ALU(1)       ; *256 + c8*16
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)             ; ws_far_k16_va
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1a8, CTRL_ALU(1)             ; ws_far_v16_va
    S_MOV_C0            R11, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R7, 1, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R7, 1, R10, CTRL_ALU(6)
    S_LDG_E_128         R16, R8,  0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 2), PRED_P1

.swsk_sts_tile:
    S_STS_128           R52, 0x0000, R16, CTRL_RD_WAIT(5, 1, 1), PRED_P1
    S_STS_128           R52, 0x1000, R20, CTRL_RD_WAIT(5, 2, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_MOV_I             R49, 0, CTRL_ALU(6)                 ; k_idx = 0..15
.swsk_kin:
    S_ISETP_U32_I       CMP_GE, P1, R49, 16, CTRL_YLD(13)
    S_BRA               .swsk_ctxnxt, PRED_P1, CTRL_ALU(5)
    S_IADD3_R           R6, R48, R49, RZ, CTRL_ALU(6)       ; p_k = p_tile + k_idx
    S_ISETP_U32_R       CMP_GE, P1, R6, R42, CTRL_YLD(13)
    S_BRA               .swsk_ctxnxt, PRED_P1, CTRL_ALU(5)
    ; Exact SWA visibility: retrieved far tokens (p_k < p_far_end) visible to all i=0..7;
    ; ring tokens enforce (pos_q - p_k) < 2048 (R1==0 when disabled -> exact stock SWA).
    S_ISETP_U32_R       CMP_LT, P2, R6, R1, CTRL_YLD(13)
    S_BRA               .swsk_kvis, PRED_P2, CTRL_ALU(5)
    S_ISUB_R            R7, R58, R6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P2, R7, 2048, CTRL_YLD(13)
    S_BRA               .swsk_kskip, PRED_P2, CTRL_ALU(5)
.swsk_kvis:

    S_SHL_I             R24, R49, 8, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R53, RZ, CTRL_ALU(6)
    Q19_SWA_ATTEND_KV_STEP

.swsk_kskip:
    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(6)
    S_BRA               .swsk_kin, PRED_PT, CTRL_ALU(5)

.swsk_ctxnxt:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R48, R48, 16, RZ, CTRL_ALU(6)
    S_BRA               .swsk_ctxlp, PRED_PT, CTRL_ALU(5)

.swsk_blk_chk:
    ; Phase B: Split 0 ONLY attends the 8 bidirectional ephemeral block tokens [0..7]!
    S_ISETP_U32_I       CMP_NE, P0, R61, 0, CTRL_YLD(13)
    S_BRA               .swsk_store, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R44, 0x180, CTRL_ALU(1)             ; k_blk_f16_va
    S_MOV_C0            R45, 0x184, CTRL_ALU(1)
    S_MOV_C0            R46, 0x188, CTRL_ALU(1)             ; v_blk_f16_va
    S_MOV_C0            R47, 0x18c, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P1, R50, 8, CTRL_YLD(13)    ; tid < 128 -> j=0..7
    S_IMAD_I            R7, R50, 512, R51, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R7, 2, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R7, 2, R46, CTRL_ALU(6)
    S_LDG_E_128         R16, R8,  0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 2), PRED_P1
    S_STS_128           R52, 0x0000, R16, CTRL_RD_WAIT(5, 1, 1), PRED_P1
    S_STS_128           R52, 0x1000, R20, CTRL_RD_WAIT(5, 2, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_MOV_I             R49, 0, CTRL_ALU(6)
.swsk_blklp:
    S_ISETP_U32_I       CMP_GE, P1, R49, 8, CTRL_YLD(13)
    S_BRA               .swsk_store, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R24, R49, 8, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R53, RZ, CTRL_ALU(6)
    Q19_SWA_ATTEND_KV_STEP
    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(6)
    S_BRA               .swsk_blklp, PRED_PT, CTRL_ALU(5)

.swsk_store:
    ; slot (R6) = (qh * 8 + i) * 16 + sk  (0..2047)
    S_IMAD_I            R6, R55, 8,  R59, CTRL_ALU(6)
    S_IMAD_I            R6, R6,  16, R61, CTRL_ALU(6)
    S_MOV_C0            R8,  0x160, CTRL_ALU(1)             ; sk_buf_va
    S_MOV_C0            R9,  0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_MOV_I             R12, 0x100000, CTRL_ALU(6)          ; ML_part offset (1.00 MiB)

    S_IMAD_WIDE_U32_I   R8,  R6,  512, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R56, 16,  R8,  CTRL_ALU(1)     ; &O_part[slot, lane*4]
    S_IMAD_WIDE_U32_R   R10, R43, R12, R10, CTRL_ALU(6)     ; sk_buf_va + 0x100000
    S_IMAD_WIDE_U32_I   R10, R6,  8,   R10, CTRL_ALU(6)     ; &ML_part[slot]

    S_ISETP_U32_I       CMP_EQ, P2, R56, 0, CTRL_YLD(13)
    S_STG_E_128         R8,  0, R36, CTRL_RD(5, 1)          ; O_part[0..3]
    S_STG_E_64          R10, 0, R40, CTRL_RD(5, 2), PRED_P2 ; {m_i, l_i}
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; Non-destructive clamped FP32->FP16x2 pack (bit-exact to k_pr7_tap_f32_to_f16_clamped_sm70:
;   NaN -> +0.0f, -0.0f preserved, FMNMX clamp [-65504.0f, +65504.0f], RNE F2F.F16.F32).
; All SM70 cross-pipe / FALU / MIO store-data stalls strictly >= 6c (FSETP->SEL >= 13c).
; Args: s0, s1, s2, s3, t0, t1, t2, t3, d0, d1, r_max, r_min
%macro Q19_CLAMP_PACK4_F16_COPY 12
    S_FSETP_R           CMP_EQ, P0, %1, %1, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P1, %2, %2, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, %3, %3, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P3, %4, %4, CTRL_YLD(13)
    S_SEL_R             %5, %1, RZ, P0, CTRL_ALU(1)
    S_SEL_R             %6, %2, RZ, P1, CTRL_ALU(1)
    S_SEL_R             %7, %3, RZ, P2, CTRL_ALU(1)
    S_SEL_R             %8, %4, RZ, P3, CTRL_ALU(6)
    S_FMIN_R            %5, %5, %11, CTRL_ALU(1)
    S_FMIN_R            %6, %6, %11, CTRL_ALU(1)
    S_FMIN_R            %7, %7, %11, CTRL_ALU(1)
    S_FMIN_R            %8, %8, %11, CTRL_ALU(6)
    S_FMAX_R            %5, %5, %12, CTRL_ALU(1)
    S_FMAX_R            %6, %6, %12, CTRL_ALU(1)
    S_FMAX_R            %7, %7, %12, CTRL_ALU(1)
    S_FMAX_R            %8, %8, %12, CTRL_ALU(6)
    S_F2F_F16_F32       %5, %5, CTRL_WR(0, 1)
    S_F2F_F16_F32       %6, %6, CTRL_WR(1, 1)
    S_F2F_F16_F32       %7, %7, CTRL_WR(2, 1)
    S_F2F_F16_F32       %8, %8, CTRL_WR(3, 4)
    S_PRMT_I            %9,  %5, 0x5410, %6, CTRL_WAIT(3, 1)
    S_PRMT_I            %10, %7, 0x5410, %8, CTRL_WAIT(12, 6)
%endmacro

; ----------------------------------------------------------------------------
; 2. k_df2_swa_attn_b8_splitk_red_sm70
;    Exact log-sum-exp combine across active splits + optional FP32 store +
;    optional clamped FP16 store + fused Q8_1_F32 quantization!
;    grid = (16, 8, 1), block = 32 (1 warp), regs = 48 (max GP <= R43), smem = 0x400
;    c0[0x160] u64 out_f32_va     ([8, 2048] f32; 0 = skip)
;    c0[0x168] u64 out_qs_va      ([8, 2048] int8 Q8_1_F32; 0 = skip)
;    c0[0x170] u64 out_d_va       ([8, 64] f32 Q8_1_F32 scales)
;    c0[0x178] u64 sk_buf_va      (ACT_SK_OFF)
;    c0[0x180] u64 state_va       ([+44]=df2_ctx_len s; 0 -> c0[0x188]=s_imm)
;    c0[0x188] u32 s_imm
;    (c0[0x18c..0x19f] reserved for HMMA split-K reducer ring_cap/split_k/far ABI)
;    c0[0x1a0] u64 out_f16_va     (optional [8, 2048] f16 clamped [-65504,65504]+NaN->0; 0 = skip)
; ----------------------------------------------------------------------------
align 256
k_df2_swa_attn_b8_splitk_red_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; qh   (0..15)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; i    (0..7)

    S_MOV_C0            R4, 0x180, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x184, CTRL_ALU(1)
    S_MOV_C0            R3, 0x188, CTRL_ALU(6)              ; s_imm
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(13)
    S_LDG_E             R3, R4, 44, CTRL_WR(3, 2), PRED_P0  ; s = df2_ctx_len (bar 3)

    ; Exact same lo & chunk as Stage 1 (wait bars 0..3 = mask 15)
    S_IADD3_I           R4, R3, -2047, RZ, CTRL_WAIT(15, 1)
    S_ISETP_U32_I       CMP_GT, P0, R3, 2047, CTRL_YLD(13)
    S_SEL_I             R4, R4, 0, P0, CTRL_ALU(6)          ; lo
    S_ISUB_R            R5, R3, R4, CTRL_ALU(6)             ; n_ctx
    S_IADD3_I           R5, R5, 15, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R5, 4,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R5, 16, CTRL_YLD(13)
    S_SEL_I             R5, R5, 16, P0, CTRL_ALU(6)         ; chunk (16..128)

    ; slot_base (R6) = (qh * 8 + i) * 16
    S_IMAD_I            R6, R1, 8,  R2, CTRL_ALU(6)
    S_SHL_I             R6, R6, 4,  CTRL_ALU(6)

    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; sk_buf_va -> o_ptr
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; sk_buf_va -> ml_ptr
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_I             R15, 1,     CTRL_ALU(1)             ; const 1
    S_MOV_I             R12, 0x100000, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R8,  R6,  512, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R0,  16,  R8,  CTRL_ALU(1)     ; &O_part[slot_base, lane*4]
    S_IMAD_WIDE_U32_R   R10, R15, R12, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R6,  8,   R10, CTRL_ALU(6)     ; &ML_part[slot_base]

    ; Init directly from Split 0 (ALWAYS active!)
    S_LDG_E_128         R36, R8,  0, CTRL_WR(0, 1)          ; O[0..3] (bar 0)
    S_LDG_E_64          R40, R10, 0, CTRL_WR(1, 2)          ; m (R40), l (R41) (bar 1)
    S_IADD3_R           R13, R4, R5, RZ, CTRL_WAIT(3, 1)    ; p_cur = lo + chunk (wait bar 0,1 before advancing ptrs!)
    S_MOV_I             R14, 1, CTRL_ALU(1)                 ; sk = 1
    S_IMAD_WIDE_U32_I   R8,  R15, 512, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 8,   R10, CTRL_ALU(6)

.swsr_lp:
    S_ISETP_U32_I       CMP_GE, P0, R14, 16, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R13, R3, CTRL_YLD(13)
    S_BRA               .swsr_done, PRED_P0, CTRL_ALU(5)
    S_BRA               .swsr_done, PRED_P1, CTRL_ALU(5)

    S_LDG_E_64          R24, R10, 0, CTRL_WR(0, 1)          ; m_s (R24), l_s (R25)
    S_LDG_E_128         R20, R8,  0, CTRL_WR(1, 2)          ; o_s[0..3] (R20..R23)

    S_FMAX_R            R26, R40, R24, CTRL_WAIT(1, 6)      ; m_new (wait bar 0)
    S_FSUB_R            R27, R40, R26, CTRL_ALU(1)
    S_FSUB_R            R28, R24, R26, CTRL_ALU(6)
    S_FMUL_I            R27, R27, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R28, R28, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(2, 1)   ; a_old (bar 2)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(3, 4)   ; a_new (bar 3)

    ; Wait bar 1 (o_s) + bar 2 (a_old) + bar 3 (a_new) = mask 14
    S_MOV_R             R40, R26, CTRL_WAIT(14, 1)
    S_FMUL_R            R41, R41, R27, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R27, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R27, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R27, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R27, CTRL_ALU(6)

    S_FFMA_R            R41, R25, R28, R41, CTRL_ALU(1)
    S_FFMA_R            R36, R20, R28, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R21, R28, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R22, R28, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R23, R28, R39, CTRL_ALU(1)

    ; Advance ptrs after bar 0 & 1 already waited -> 0 MIO WAR!
    S_IMAD_WIDE_U32_I   R8,  R15, 512, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 8,   R10, CTRL_ALU(1)
    S_IADD3_R           R13, R13, R5,  RZ,  CTRL_ALU(1)
    S_IADD3_I           R14, R14, 1,   RZ,  CTRL_ALU(6)
    S_BRA               .swsr_lp, PRED_PT, CTRL_ALU(5)

.swsr_done:
    ; Normalize O[0..3] /= l
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(0, 4)
    S_FMUL_R            R36, R36, R41, CTRL_WAIT(1, 1)
    S_FMUL_R            R37, R37, R41, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R41, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R41, CTRL_ALU(6)

    ; elem_off (R12) = i*2048 + qh*128 + lane*4
    S_IMAD_I            R12, R2, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R1, 128, R12, CTRL_ALU(6)
    S_IMAD_I            R12, R0, 4,   R12, CTRL_ALU(6)

    ; Optional FP32 store
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f32_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_BRA               .swsr_f16, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R36, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.swsr_f16:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Optional clamped FP16 store ([-65504, 65504] + NaN->0; preserves R36..R39!)
    S_MOV_C0            R4, 0x1a0, CTRL_ALU(1)              ; out_f16_va (leaves 0x18c..0x19f free)
    S_MOV_C0            R5, 0x1a4, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_BRA               .swsr_q81, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R28, Q19_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R29, Q19_F32_F16_MIN, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R12, 2, R4, CTRL_ALU(6)         ; &out_f16[i, qh*128 + lane*4]
    Q19_CLAMP_PACK4_F16_COPY R36, R37, R38, R39, R20, R21, R22, R23, R24, R25, R28, R29
    S_STG_E_64          R4, 0, R24, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.swsr_q81:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; out_qs_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; out_d_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R8, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Fused Q8_1_F32 Quantization (8 lanes x 4 floats = 32-elem block, 1e-30f guard!)
    S_FMAX_ABS_R        R16, RZ,  R36, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R37, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R38, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R39, CTRL_ALU(6)
    S_SHFL_BFLY         R17, R16, 1, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R17, R16, 2, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R17, R16, 4, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)      ; amax32

    S_MOV_I             R17, Q19_F32_MIN_AMAX, CTRL_ALU(1)
    S_FMUL_I            R18, R16, Q19_F32_INV_127, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R16, R17, CTRL_YLD(13)
    S_MUFU              MUFU_RCP, R19, R16, CTRL_WR(0, 4)
    S_FMUL_I            R19, R19, Q19_F32_127, CTRL_WAIT(1, 6)
    S_SEL_I             R18, R18, 0, P1, CTRL_ALU(1)
    S_SEL_I             R19, R19, 0, P1, CTRL_ALU(6)

    Q19_QUANT4_S8       R36, R37, R38, R39, R19, R20, R24, R25, R26, R27

    S_IMAD_WIDE_U32_I   R4, R12, 1, R4, CTRL_ALU(1)         ; &out_qs[i, qh*128+lane*4]
    S_SHF_R_U32_I       R9, R12, 5, CTRL_ALU(1)             ; kb = elem_off >> 5
    S_LOP3_I            R10, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R10, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R6, R9, 4, R6, CTRL_ALU(6)          ; &out_d[i, kb]
    S_STG_E             R4, 0, R20, CTRL_RD(5, 1)
    S_STG_E             R6, 0, R18, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; GROUP 2: BN=8 NATIVE VOLTA HMMA.884 96-BIT PLANAR Q6_K LM-HEAD + FUSED TOP-16
;   Consumes Pillar P3-6's exact 96-bit contiguous 6-bit Planar Q6_K layout:
;     Plane 0 (q_lo): @ +0        [M, 320] x {u32 w0, u32 w1}  (2,560 B/row)
;     Plane 1 (q_hi): @ +M*2560   [M, 320] x  u32 w2           (1,280 B/row)
;     Plane 2 (sc):   @ +M*3840   [M, 320] x  int8 sc          (  320 B/row)
;     Plane 3 (d):    @ +M*4160   [M,  20] x  fp16 d           (   40 B/row)
;   Total = M * 4200 B (+0.00 MiB VRAM vs raw Q6_K!)
; ============================================================================

; Shared 0-way bank-conflict-free 8-step HMMA.884 K=64 inner macro (used by LM-head + all 6 raw GEMVs!)
%macro Q19_BN8_HMMA_K64 0
    ; Double-buffered 0-way LDS.128 -> HMMA.884 K=64 (hides ~25c SMEM LDS latency behind HMMA!)
    ; Even steps: R24/R25 -> R16..R23 (bar 0); Odd steps: R26/R27 -> R28..R35 (bar 2); HMMA bar 1.
    ; Clobbers ONLY R16..R35 and bars 0, 1, 2 (preserves R8..R15, R36..R61, bars 3, 4, 5!)
    S_LOP3_I            R24, R51, 0, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R52, 0, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R24, RZ, 28, R24, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 28, R25, CTRL_ALU(4)
    S_IADD3_R           R24, R49, R24, RZ, CTRL_ALU(1)
    S_IADD3_R           R25, R50, R25, RZ, CTRL_ALU(6)
    S_LDS_128           R16, R24, 0, CTRL_WR(0, 1)
    S_LDS_128           R20, R25, 0, CTRL_WR(0, 2)
    %assign _q19_c8 0
    %rep 8
        %if _q19_c8 < 7
            %assign _q19_nx (_q19_c8 + 1)
            %if (_q19_nx & 1) == 1
                S_LOP3_I        R26, R51, _q19_nx, LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I        R27, R52, _q19_nx, LOP3_XOR, CTRL_ALU(4)
                S_SHF_R_U32_2R  R26, RZ, 28, R26, CTRL_ALU(1)
                S_SHF_R_U32_2R  R27, RZ, 28, R27, CTRL_ALU(4)
                S_IADD3_R       R26, R49, R26, RZ, CTRL_ALU(1)
                S_IADD3_R       R27, R50, R27, RZ, CTRL_ALU(6)
                %if _q19_c8 == 0
                    S_LDS_128   R28, R26, 0, CTRL_WR(2, 1)
                %else
                    S_LDS_128   R28, R26, 0, CTRL_WR_WAIT(2, 2, 1)
                %endif
                S_LDS_128       R32, R27, 0, CTRL_WR(2, 2)
            %else
                S_LOP3_I        R24, R51, _q19_nx, LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I        R25, R52, _q19_nx, LOP3_XOR, CTRL_ALU(4)
                S_SHF_R_U32_2R  R24, RZ, 28, R24, CTRL_ALU(1)
                S_SHF_R_U32_2R  R25, RZ, 28, R25, CTRL_ALU(4)
                S_IADD3_R       R24, R49, R24, RZ, CTRL_ALU(1)
                S_IADD3_R       R25, R50, R25, RZ, CTRL_ALU(6)
                S_LDS_128       R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
                S_LDS_128       R20, R25, 0, CTRL_WR(0, 2)
            %endif
        %endif
        %if (_q19_c8 & 1) == 0
            Q19_HMMA_RC4        0, 16, 20, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
            Q19_HMMA_RC4        0, 18, 22, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %else
            %if _q19_c8 == 7
                Q19_HMMA_RC4    0, 28, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
            %else
                Q19_HMMA_RC4    0, 28, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
            %endif
            Q19_HMMA_RC4        0, 30, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %endif
        %assign _q19_c8 (_q19_c8 + 1)
    %endrep
%endmacro
; Double-buffered 0-way LDS.128 -> HMMA.884 K=32 (for 8-warp 256-thread CTAs: 8 warps x K=32 = K=256!)
; Clobbers ONLY R16..R35 and bars 0, 1, 2 (preserves R8..R15, R36..R61, bars 3, 4, 5!)
%macro Q19_BN8_HMMA_K32 0
    S_LOP3_I            R24, R51, 0, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R52, 0, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R24, RZ, 28, R24, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 28, R25, CTRL_ALU(4)
    S_IADD3_R           R24, R49, R24, RZ, CTRL_ALU(1)
    S_IADD3_R           R25, R50, R25, RZ, CTRL_ALU(6)
    S_LDS_128           R16, R24, 0, CTRL_WR(0, 1)
    S_LDS_128           R20, R25, 0, CTRL_WR(0, 2)
    %assign _q19_c4 0
    %rep 4
        %if _q19_c4 < 3
            %assign _q19_nx (_q19_c4 + 1)
            %if (_q19_nx & 1) == 1
                S_LOP3_I        R26, R51, _q19_nx, LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I        R27, R52, _q19_nx, LOP3_XOR, CTRL_ALU(4)
                S_SHF_R_U32_2R  R26, RZ, 28, R26, CTRL_ALU(1)
                S_SHF_R_U32_2R  R27, RZ, 28, R27, CTRL_ALU(4)
                S_IADD3_R       R26, R49, R26, RZ, CTRL_ALU(1)
                S_IADD3_R       R27, R50, R27, RZ, CTRL_ALU(6)
                %if _q19_c4 == 0
                    S_LDS_128   R28, R26, 0, CTRL_WR(2, 1)
                %else
                    S_LDS_128   R28, R26, 0, CTRL_WR_WAIT(2, 2, 1)
                %endif
                S_LDS_128       R32, R27, 0, CTRL_WR(2, 2)
            %else
                S_LOP3_I        R24, R51, _q19_nx, LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I        R25, R52, _q19_nx, LOP3_XOR, CTRL_ALU(4)
                S_SHF_R_U32_2R  R24, RZ, 28, R24, CTRL_ALU(1)
                S_SHF_R_U32_2R  R25, RZ, 28, R25, CTRL_ALU(4)
                S_IADD3_R       R24, R49, R24, RZ, CTRL_ALU(1)
                S_IADD3_R       R25, R50, R25, RZ, CTRL_ALU(6)
                S_LDS_128       R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
                S_LDS_128       R20, R25, 0, CTRL_WR(0, 2)
            %endif
        %endif
        %if (_q19_c4 & 1) == 0
            Q19_HMMA_RC4        0, 16, 20, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
            Q19_HMMA_RC4        0, 18, 22, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %else
            %if _q19_c4 == 3
                Q19_HMMA_RC4    0, 28, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
            %else
                Q19_HMMA_RC4    0, 28, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
            %endif
            Q19_HMMA_RC4        0, 30, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %endif
        %assign _q19_c4 (_q19_c4 + 1)
    %endrep
%endmacro


; ----------------------------------------------------------------------------
; 3. k_q19_repack_q6k_planar_sm70
;    Standalone chunked load-time scatter repack (100% binary-identical layout
;    to Pillar P3-6's k_repack_q6k_planar_lmhead_sm70, zero symbol collision!).
;    grid = (n_rows, 1, 1), block = 320, regs = 48 (max GP <= R41), smem = 0x400
;    c0[0x160] u64 src_raw_va   ([n_rows, 4200B] raw GGUF Q6_K chunk)
;    c0[0x168] u64 dst_base_va  ([M_total, 4200B] 4-plane planar Q6_K)
;    c0[0x170] u32 row_offset   (starting global row index)
;    c0[0x174] u32 n_rows       (rows in this chunk, <= 16384)
;    c0[0x178] u32 M_total      (total vocab rows on this GPU, e.g. 124160)
; ----------------------------------------------------------------------------
%macro Q19_REPACK_EXTRACT_PAIR 4
    S_SHF_R_U32_I       R36, %1, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, %2, 2, CTRL_ALU(6)
    S_SEL_R             R36, R36, %1, P2, CTRL_ALU(1)
    S_SEL_R             R37, R37, %2, P1, CTRL_ALU(6)
    S_SHF_R_U32_I       R38, R37, 4, CTRL_ALU(6)
    S_SEL_R             R37, R38, R37, P2, CTRL_ALU(6)

    S_LOP3_I            R38, R36, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R37, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R36, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R37, 8,  CTRL_ALU(6)
    S_SHL_I             R39, R39, 4,  CTRL_ALU(1)
    S_LOP3_I            R36, R36, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 3,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            %3,  R38, R39, LOP3_OR, CTRL_ALU(1)
    S_SHL_I             R37, R37, 4,  CTRL_ALU(6)
    S_LOP3_R            %4,  R36, R37, LOP3_OR, CTRL_ALU(6)
%endmacro

align 256
k_q19_repack_q6k_planar_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; s_global (0..319)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; row_local (0..n_rows-1)

    S_MOV_C0            R2, 0x174, CTRL_ALU(1)              ; n_rows
    S_MOV_C0            R3, 0x170, CTRL_ALU(1)              ; row_offset
    S_MOV_C0            R4, 0x178, CTRL_ALU(6)              ; M_total

    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GE, P0, R0, 320, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R5,  R0, 4,  CTRL_ALU(1)            ; sb (0..19)
    S_LOP3_I            R6,  R0, 15, LOP3_AND, CTRL_ALU(6)  ; s (0..15)
    S_SHF_R_U32_I       R7,  R6, 3,  CTRL_ALU(1)            ; h (0..1)
    S_SHF_R_U32_I       R8,  R6, 1,  CTRL_ALU(1)
    S_LOP3_I            R9,  R6, 1,  LOP3_AND, CTRL_ALU(6)  ; is (0..1)
    S_LOP3_I            R8,  R8, 3,  LOP3_AND, CTRL_ALU(6)  ; q (0..3)

    S_LOP3_I            R10, R8, 1, LOP3_AND, CTRL_ALU(1)   ; q & 1
    S_LOP3_I            R11, R8, 2, LOP3_AND, CTRL_ALU(6)   ; q & 2
    S_ISETP_U32_I       CMP_NE, P1, R10, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R11, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R6,  0, CTRL_ALU(1)

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 4200, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R5, 210, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R14, 1, R12, CTRL_ALU(6)

    S_IADD3_I           R15, R6, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R15, 1, R12, CTRL_ALU(6)
    S_LDG_E_U8          R34, R40, 0,   CTRL_WR(2, 1)
    S_LDG_E_U16         R35, R12, 208, CTRL_WR(2, 1), PRED_P3

    S_SHL_I             R15, R7,  6, CTRL_ALU(1)
    S_SHL_I             R16, R10, 5, CTRL_ALU(1)
    S_SHL_I             R17, R9,  4, CTRL_ALU(1)
    S_SHL_I             R18, R7,  5, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R16, R17, CTRL_ALU(1)
    S_IADD3_R           R18, R18, R17, RZ,  CTRL_ALU(6)
    S_IADD3_I           R18, R18, 128, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R15, 1, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R18, 1, R12, CTRL_ALU(6)

    S_LDG_E_U16         R26, R22, 0,  CTRL_WR(0, 1)
    S_LDG_E_U16         R27, R24, 0,  CTRL_WR(0, 1)
    S_LDG_E_U16         R28, R22, 2,  CTRL_WR(0, 1)
    S_LDG_E_U16         R29, R24, 2,  CTRL_WR(0, 1)
    S_LDG_E_U16         R30, R22, 4,  CTRL_WR(1, 1)
    S_LDG_E_U16         R31, R24, 4,  CTRL_WR(1, 1)
    S_LDG_E_U16         R32, R22, 6,  CTRL_WR(1, 1)
    S_LDG_E_U16         R33, R24, 6,  CTRL_WR(1, 2)

    S_NOP               CTRL_WAIT(1, 1)
    Q19_REPACK_EXTRACT_PAIR R26, R27, R16, R19
    S_SHL_I             R19, R19, 6, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R19, LOP3_OR, CTRL_ALU(1)
    Q19_REPACK_EXTRACT_PAIR R28, R29, R19, R20
    S_SHL_I             R19, R19, 12, CTRL_ALU(1)
    S_SHL_I             R20, R20, 18, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R20, LOP3_OR, CTRL_ALU(1)

    S_NOP               CTRL_WAIT(2, 1)
    Q19_REPACK_EXTRACT_PAIR R30, R31, R19, R20
    S_SHL_I             R19, R19, 24, CTRL_ALU(1)
    S_SHL_I             R21, R20, 30, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R20, 2,  CTRL_ALU(6)
    S_LOP3_R            R16, R16, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R21, LOP3_OR, CTRL_ALU(1)
    Q19_REPACK_EXTRACT_PAIR R32, R33, R19, R20
    S_SHL_I             R19, R19, 4,  CTRL_ALU(1)
    S_SHL_I             R20, R20, 10, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R20, LOP3_OR, CTRL_ALU(1)

    S_LDG_E_U16         R26, R22, 8,  CTRL_WR(0, 1)
    S_LDG_E_U16         R27, R24, 8,  CTRL_WR(0, 1)
    S_LDG_E_U16         R28, R22, 10, CTRL_WR(0, 1)
    S_LDG_E_U16         R29, R24, 10, CTRL_WR(0, 1)
    S_LDG_E_U16         R30, R22, 12, CTRL_WR(1, 1)
    S_LDG_E_U16         R31, R24, 12, CTRL_WR(1, 1)
    S_LDG_E_U16         R32, R22, 14, CTRL_WR(1, 1)
    S_LDG_E_U16         R33, R24, 14, CTRL_WR(1, 2)

    S_NOP               CTRL_WAIT(1, 1)
    Q19_REPACK_EXTRACT_PAIR R26, R27, R19, R20
    S_SHL_I             R19, R19, 16, CTRL_ALU(1)
    S_SHL_I             R20, R20, 22, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R20, LOP3_OR, CTRL_ALU(1)
    Q19_REPACK_EXTRACT_PAIR R28, R29, R19, R20
    S_SHL_I             R21, R19, 28, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R19, 4,  CTRL_ALU(1)
    S_SHL_I             R20, R20, 2,  CTRL_ALU(6)
    S_LOP3_R            R17, R17, R21, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R20, LOP3_OR, CTRL_ALU(1)

    S_NOP               CTRL_WAIT(2, 1)
    Q19_REPACK_EXTRACT_PAIR R30, R31, R19, R20
    S_SHL_I             R19, R19, 8,  CTRL_ALU(1)
    S_SHL_I             R20, R20, 14, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R20, LOP3_OR, CTRL_ALU(1)
    Q19_REPACK_EXTRACT_PAIR R32, R33, R19, R20
    S_SHL_I             R19, R19, 20, CTRL_ALU(1)
    S_SHL_I             R20, R20, 26, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R20, LOP3_OR, CTRL_ALU(6)

    S_IADD3_R           R1, R3, R1, RZ, CTRL_ALU(1)
    S_MOV_C0            R26, 0x168, CTRL_ALU(1)
    S_MOV_C0            R27, 0x16c, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R28, R1, 2560, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R0, 8,    R28, CTRL_ALU(6)
    S_STG_E_64          R28, 0, R16, CTRL_RD(5, 1)

    S_IMAD_WIDE_U32_I   R30, R4, 2560, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R1, 1280, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R0, 4,    R30, CTRL_ALU(6)
    S_STG_E             R30, 0, R18, CTRL_RD(5, 1)

    S_IMAD_WIDE_U32_I   R32, R4, 3840, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R1, 320,  R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R0, 1,    R32, CTRL_WAIT(4, 6)
    S_STG_E_U8          R32, 0, R34, CTRL_RD(5, 2)

    S_IMAD_WIDE_U32_I   R28, R4, 4160, R26, CTRL_WAIT(32, 6)
    S_IMAD_WIDE_U32_I   R28, R1, 40,   R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R5, 2,    R28, CTRL_ALU(6)
    S_STG_E_U16         R28, 0, R35, CTRL_RD(5, 2), PRED_P3

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 4. k_lmhead_b8_hmma_planar_q6k_sm70
;    Native Volta HMMA.884 (BN=8, M_tile=32, BK=256) 96-Bit Planar Q6_K LM-Head!
;      - 100% HBM2-saturated (~580-650 us vs 2,032-2,178 us scalar!)
;      - Supports ALL 3 output modes (any combination!):
;          1. Verify Argmax Mode (out_pair_va != 0) -> feeds k_argmax_b8_reduce_sm70
;          2. Draft Fused Stage-1 Top-16 Mode (top16_val_va != 0) -> ELIMINATES
;             k_df2_top16_extract_sm70 (-423 us!) & 3.48 MB DF2_LOGITS_OFF traffic!
;          3. Full Logits Mode (logits_out_va != 0) -> writes [B, M] FP32 logits
;      - Optional fused RMSNorm (norm_w_va != 0) or fast path (norm_w_va == 0)
;      - Handles B = 0..8 cleanly, any M >= 1, any grid_x >= 1!
;
;    grid = (240, 1, 1) [3.0 waves = 3 CTAs/SM], block = 128, regs = 64 (max <= R61),
;    smem = 0x5500 (21,760 B -> 3 CTAs/SM @ 64 KB carveout!)
;
;    c0[0x160] u64 out_pair_va    ([B, grid_x] x {f32 val, u32 global_tok_id}; 0 = skip)
;    c0[0x168] u64 w_planar_va    ([M, 4200B] 4-plane 96-bit planar Q6_K)
;    c0[0x170] u64 x_f32_va       ([B, 5120] f32)
;    c0[0x178] u64 norm_w_va      ([5120] f32; 0 = x already RMSNormalized!)
;    c0[0x180] u64 state_va       ([+16]=B in 0..8; 0 -> c0[0x1a0]=B_imm)
;    c0[0x188] u64 logits_out_va  (optional [B, M] f32; 0 = skip)
;    c0[0x190] u32 M              (124160)
;    c0[0x194] u32 vocab_off      (0 on GPU 0, 124160 on GPU 1)
;    c0[0x198] u32 grid_x         (240)
;    c0[0x19c] u32 reserved       (0)
;    c0[0x1a0] u32 B_imm          (fallback B in 1..8 when state_va == 0)
;    c0[0x1a4] u32 reserved2      (0)
;    c0[0x1a8] u64 top16_val_va   (optional [B, grid_x * 16] f32; 0 = skip)
;    c0[0x1b0] u64 top16_id_va    (optional [B, grid_x * 16] u32; 0 = skip)
; ----------------------------------------------------------------------------
; Tiny utility kernel: k_q19_f32_to_f16_5120_sm70
;   Converts [B, 5120] FP32 -> [B, 5120] FP16 once before LM-head (~3 us, eliminates 320x redundant X F2F!)
;   grid = (B, 1, 1), block = 256, regs = 32, smem = 0x400
;   c0[0x160] u64 dst_f16_va ([B, 5120] f16)
;   c0[0x168] u64 src_f32_va ([B, 5120] f32)
align 256
k_q19_f32_to_f16_5120_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; b (0..B-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_f32_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(6)
    S_IMAD_I            R2, R1, 5120, RZ, CTRL_WAIT(3, 6)
    S_IMAD_I            R2, R0, 4,    R2, CTRL_ALU(6)       ; b*5120 + tid*4
    S_IMAD_WIDE_U32_I   R4, R2, 2,    R4, CTRL_ALU(1)       ; dst_ptr
    S_IMAD_WIDE_U32_I   R6, R2, 4,    R6, CTRL_ALU(6)       ; src_ptr

    S_LDG_E_128         R8,  R6, 0,     CTRL_WR(0, 1)
    S_LDG_E_128         R12, R6, 4096,  CTRL_WR(1, 1)
    S_LDG_E_128         R16, R6, 8192,  CTRL_WR(2, 1)
    S_LDG_E_128         R20, R6, 12288, CTRL_WR(3, 1)
    S_LDG_E_128         R24, R6, 16384, CTRL_WR(4, 2)

    S_NOP               CTRL_WAIT(1, 1)
    Q19_PACK4_F16       R8,  R9,  R10, R11, R28, R29
    S_STG_E_64          R4,  0,    R28, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(34, 1)
    Q19_PACK4_F16       R12, R13, R14, R15, R28, R29
    S_STG_E_64          R4,  2048, R28, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(36, 1)
    Q19_PACK4_F16       R16, R17, R18, R19, R28, R29
    S_STG_E_64          R4,  4096, R28, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(40, 1)
    Q19_PACK4_F16       R20, R21, R22, R23, R28, R29
    S_STG_E_64          R4,  6144, R28, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(48, 1)
    Q19_PACK4_F16       R24, R25, R26, R27, R28, R29
    S_STG_E_64          R4,  8192, R28, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; Pipelined HFMA2 Unpack + Store of 16 Planar Q6_K weights (8 FP16x2 -> R16..R23)
; ZERO weight F2F! Only 1 F2F for sc64 + HMUL2(-1.5h) for bias!
; args:
;   %1=r_w0, %2=r_w1, %3=r_w2, %4=r_sc, %5=r_d,
;   %6=bar_w_mask, %7=bar_sd_mask, %8=pred_ok, %9=pred_nok, %10=pred_raw (P3 or P4),
;   %11=smem_off (0,1024,2048,3072),
;   %12=has_nxt (0 or 1), %13=nxt_row_add (16 or 24),
;   %14=nxt_off_lo, %15=nxt_off_hi, %16=nxt_off_sc, %17=nxt_off_d,
;   %18=nxt_bar_w, %19=nxt_bar_sd
%macro Q19_LMH_HFMA2_ITER 19
    ; 1. Wait sc & d -> compute FP32 sc64 -> 1x F2F on bar 4
    S_F16_TO_F32_H0     %5, %5, CTRL_WAIT((%7), 1), %8
    S_I2F_S32           %4, %4, CTRL_ALU(6), %8             ; >= 12c since HADD2.F32!
    S_FMUL_R            R9, %5, %4, CTRL_ALU(6), %8
    S_FMUL_I            R9, R9, Q19_F32_64, CTRL_ALU(6), %8
    S_MOV_I             R9, F32_ZERO, CTRL_ALU(6), %9
    S_F2F_F16_F32       R9, R9, CTRL_WR(4, 1)               ; bar 4: sc64_f16 (only 1 XU op!)

%if %12 == 1
    ; Pre-compute next iter's OOB predicate (reuses %10 now that %8/%9 are dead! >=35c before LDG!)
    S_IADD3_I           R41, R8, %13, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, %10, R41, R55, CTRL_ALU(1)
%endif

    ; 2. Wait w0..w2 (%6) + prev STS (bar 5 = 32) -> Batch A shifts (q0..q7 -> R16..R18, R20..R23)
    S_SHF_R_U32_2R      R16, RZ, 28, %1, CTRL_WAIT(((%6) | 32), 1) ; q0 -> [9:4]
    S_SHF_R_U32_2R      R20, RZ, 18, %1, CTRL_ALU(1)               ; q1 -> [25:20]
    S_SHF_R_U32_I       R17, %1, 8,      CTRL_ALU(1)               ; q2
    S_SHF_R_U32_2R      R21, RZ, 30, %1, CTRL_ALU(1)               ; q3
    S_SHF_R_U32_I       R18, %1, 20,     CTRL_ALU(1)               ; q4
    S_SHF_R_U32_2R      R22, %1, 10, %2, CTRL_ALU(1)               ; q5
    S_SHF_R_U32_2R      R23, RZ, 22, %2, CTRL_ALU(1)               ; q7 (q6 already at %2[9:4]!)

    ; Broadcast sc64_h2 (R9) & compute exact bias_h2 (R15) = -1.5h * sc64_h2 while Batch A LOP3s run!
    S_MOV_I             R15, Q19_F16X2_NEG_1P5, CTRL_ALU(1)
    S_PRMT_I            R9,  R9, 0x1010, RZ, CTRL_WAIT(16, 6)      ; wait F2F bar 4 -> sc64_h2
    S_HMUL2_R           R15, R9, R15, CTRL_ALU(1)                  ; bias_h2 (ready in 9c!)

    ; Batch A LOP3s (8+4 = 12c >= 9c HMUL2 R15 latency!)
    S_LOP3_3I           R16, R16, 0x000003f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R17, R17, 0x000003f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R18, R18, 0x000003f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R19, %2,  0x000003f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R16, R20, 0x03f00000, R16, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R17, R21, 0x03f00000, R17, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R18, R22, 0x03f00000, R18, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R19, R23, 0x03f00000, R19, LOP3_AB_OR_C, CTRL_ALU(6)

    ; Batch A HFMA2 (4x FP16x2 -> R16..R19; latency hidden completely by Batch B!)
    S_HFMA2_R           R16, R16, R9, R15, CTRL_ALU(1)
    S_HFMA2_R           R17, R17, R9, R15, CTRL_ALU(1)
    S_HFMA2_R           R18, R18, R9, R15, CTRL_ALU(1)
    S_HFMA2_R           R19, R19, R9, R15, CTRL_ALU(1)

    ; Batch B shifts (q8..q15 -> R20..R23, temps R24, R25, R31, R41)
    S_SHF_R_U32_I       R20, %2, 12,     CTRL_ALU(1)               ; q8
    S_SHF_R_U32_I       R24, %2, 2,      CTRL_ALU(1)               ; q9
    S_SHF_R_U32_2R      R21, %2, 24, %3, CTRL_ALU(1)               ; q10
    S_SHF_R_U32_2R      R25, RZ, 14, %3, CTRL_ALU(1)               ; q11
    S_SHF_R_U32_I       R22, %3, 4,      CTRL_ALU(1)               ; q12
    S_SHF_R_U32_2R      R31, RZ, 26, %3, CTRL_ALU(1)               ; q13
    S_SHF_R_U32_I       R23, %3, 16,     CTRL_ALU(1)               ; q14
    S_SHF_R_U32_I       R41, %3, 6,      CTRL_ALU(1)               ; q15

    ; Batch B LOP3s
    S_LOP3_3I           R20, R20, 0x000003f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R21, R21, 0x000003f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R22, R22, 0x000003f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R23, R23, 0x000003f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R20, R24, 0x03f00000, R20, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R21, R25, 0x03f00000, R21, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R22, R31, 0x03f00000, R22, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R23, R41, 0x03f00000, R23, LOP3_AB_OR_C, CTRL_ALU(6)

    ; Batch B HFMA2 (4x FP16x2 -> R20..R23)
    S_HFMA2_R           R20, R20, R9, R15, CTRL_ALU(1)
    S_HFMA2_R           R21, R21, R9, R15, CTRL_ALU(1)
    S_HFMA2_R           R22, R22, R9, R15, CTRL_ALU(1)
    S_HFMA2_R           R23, R23, R9, R15, CTRL_ALU(1)

    ; Store first 8 weights (R16..R19, >20c old!) + prefetch next iter into freed %1..%5!
    S_STS_128           R40, %11, R16, CTRL_RD(5, 1)
%if %12 == 1
    S_LDG_E_64_EF       %1, R32, %14, CTRL_WR(%18, 1), %8
    S_LDG_E_EF          %3, R34, %15, CTRL_WR(%18, 1), %8
    S_LDG_E_S8_EF       %4, R36, %16, CTRL_WR(%19, 1), %8
    S_LDG_E_U16_EF      %5, R38, %17, CTRL_WR(%19, 2), %8
    S_LOP3_I            R31, R40, 16, LOP3_XOR, CTRL_ALU(6)        ; >= 12c since HFMA2 R23!
%else
    S_LOP3_I            R31, R40, 16, LOP3_XOR, CTRL_ALU(9)        ; >= 10c since HFMA2 R23!
%endif
    S_STS_128           R31, %11, R20, CTRL_RD(5, 2)
%endmacro

align 256
k_lmhead_b8_hmma_planar_q6k_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R59, SR_CTAID_X, CTRL_WR(1, 1)      ; cta
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    ; Load B from state_va[+16] or B_imm; exit if B == 0!
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)
    S_MOV_C0            R60, 0x1a0, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R6,  R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(13)
    S_LDG_E             R60, R4, 16, CTRL_WR(3, 2), PRED_P0 ; B (bar 3)

    S_ISETP_U32_I       CMP_EQ, P0, R60, 0, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    ; Clamp B <= 8
    S_ISETP_U32_I       CMP_LE, P0, R60, 8, CTRL_YLD(13)
    S_SEL_I             R60, R60, 8, P0, CTRL_ALU(6)

    ; Init SMEM top16_val[8, 16] = -inf (0x5000..0x51FF), top16_id = 0 (0x5200..0x53FF),
    ; and orthogonal verify argmax_val[8] = -inf (0x5460..0x547F), argmax_id[8] = 0 (0x5480..0x549F)!
    S_SHL_I             R10, R57, 2, CTRL_ALU(1)            ; tid * 4 (0..508)
    S_MOV_I             R11, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R12, 0, CTRL_ALU(1)
    S_MOV_I             R56, 1, CTRL_ALU(1)                 ; const 1
    S_MOV_I             R61, F32_ONE, CTRL_ALU(1)           ; 0x3f800000 for Step 1 RMSNorm
    S_ISETP_U32_I       CMP_LT, P1, R57, 8, CTRL_YLD(13)
    S_STS               R10, 0x5000, R11, CTRL_RD(5, 1)
    S_STS               R10, 0x5200, R12, CTRL_RD(5, 1)
    S_STS               R10, 0x5460, R11, CTRL_RD(5, 1), PRED_P1
    S_STS               R10, 0x5480, R12, CTRL_RD(5, 2), PRED_P1

    ; Compute & store 4 planar weight plane base pointers in SMEM[0x5440..0x545F] (tid == 0)
    S_MOV_C0            R55, 0x190, CTRL_ALU(1)             ; M
    S_MOV_C0            R54, 0x198, CTRL_ALU(1)             ; grid_x
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)             ; w_planar_va
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_ALU(1)     ; tid == 0
    S_SHF_R_U32_I       R47, R57, 5, CTRL_ALU(6)            ; warp_id (0..3)

    S_IMAD_WIDE_U32_I   R22, R55, 2560, R20, CTRL_WAIT(32, 1) ; q_hi_base
    S_IMAD_WIDE_U32_I   R24, R55, 3840, R20, CTRL_ALU(1)    ; sc_base
    S_IMAD_WIDE_U32_I   R26, R55, 4160, R20, CTRL_ALU(6)    ; d_base
    S_STS_64            RZ, 0x5440, R20, CTRL_RD(5, 1), PRED_P2
    S_STS_64            RZ, 0x5448, R22, CTRL_RD(5, 1), PRED_P2
    S_STS_64            RZ, 0x5450, R24, CTRL_RD(5, 1), PRED_P2
    S_STS_64            RZ, 0x5458, R26, CTRL_RD(5, 2), PRED_P2

    ; Fast path: if c0[0x19c] (x_is_f16) != 0, skip Step 1 RMSNorm completely!
    S_MOV_C0            R10, 0x19c, CTRL_WAIT(32, 6)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .lmh_setup, PRED_P0, CTRL_ALU(5)

    ; Step 1 (legacy FP32 path): Compute inv_rms[0..B-1] -> SMEM[0x5400..0x541F]
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)              ; norm_w_va
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R10, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R10, 0, CTRL_ALU(1)     ; P5 = has_norm_w
    S_SHL_I             R13, R47, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_ALU(1)     ; lane == 0
    S_MOV_I             R11, 0, CTRL_ALU(6)                 ; b = 0

.lmh_rmslp:
    S_ISETP_U32_R       CMP_GE, P0, R11, R60, CTRL_YLD(13)
    S_BRA               .lmh_setup, PRED_P0, CTRL_ALU(5)

    S_BRA               .lmh_rms_one, PRED_NP5, CTRL_ALU(5)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)             ; x_f32_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_IMAD_I            R16, R11, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R57, 4, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R16, 4, R14, CTRL_ALU(6)
    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(6)
.lmh_sslp:
    S_ISETP_U32_I       CMP_GE, P3, R21, 10, CTRL_YLD(13)
    S_BRA               .lmh_ssred, PRED_P3, CTRL_ALU(5)
    S_LDG_E_128         R24, R14, 0, CTRL_WR(0, 4)
    S_FFMA_R            R20, R24, R24, R20, CTRL_WAIT(1, 6)
    S_FFMA_R            R20, R25, R25, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R26, R26, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R27, R27, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R56, 2048, R14, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_BRA               .lmh_sslp, PRED_PT, CTRL_ALU(5)

.lmh_ssred:
    Q19_WARP_SUM_F32    R20, R24
    S_STS               R13, 0x5420, R20, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R24, RZ, 0x5420, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
    S_FADD_R            R20, R24, R26, CTRL_ALU(6)
    S_FMUL_I            R20, R20, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R20, R20, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R20, R20, CTRL_WR(1, 4)
    S_SHL_I             R21, R11, 2, CTRL_WAIT(2, 6)
    S_STS               R21, 0x5400, R20, CTRL_RD(5, 2), PRED_P2
    S_BRA               .lmh_rmsnxt, PRED_PT, CTRL_ALU(5)

.lmh_rms_one:
    S_SHL_I             R21, R11, 2, CTRL_ALU(6)
    S_STS               R21, 0x5400, R61, CTRL_RD(5, 2), PRED_P2

.lmh_rmsnxt:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R11, R11, 1, RZ, CTRL_ALU(6)
    S_BRA               .lmh_rmslp, PRED_PT, CTRL_ALU(5)

.lmh_setup:
    S_BAR_SYNC          CTRL_ALU(6)

    ; Switch R61 = Q19_F16X2_ONE (0x3c003c00) for HFMA2 weight unpack!
    S_MOV_I             R61, Q19_F16X2_ONE, CTRL_ALU(1)
    S_SHL_I             R59, R59, 5, CTRL_ALU(1)            ; cta * 32
    S_SHL_I             R54, R54, 5, CTRL_ALU(6)            ; grid_x * 32

    ; Precompute X loader pointers (x2 if x_is_f16!=0, else x4!) & 0-way SMEM store offset (R48):
    S_SHF_R_U32_I       R17, R57, 4, CTRL_ALU(1)            ; tok (0..7)
    S_LOP3_I            R18, R57, 15, LOP3_AND, CTRL_ALU(6) ; c16 (0..15)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(1)            ; k64 = c16 >> 2 (0..3)
    S_LOP3_I            R20, R18, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R20, R20, 1, CTRL_ALU(6)            ; (c16 & 3) * 2

    S_MOV_C0            R44, 0x170, CTRL_ALU(1)             ; x_va (f16 or f32)
    S_MOV_C0            R45, 0x174, CTRL_ALU(1)
    S_MOV_C0            R42, 0x178, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R43, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x19c, CTRL_ALU(1)             ; x_is_f16
    S_SHL_I             R21, R18, 4, CTRL_ALU(6)            ; c16 * 16
    S_IMAD_I            R22, R17, 5120, R21, CTRL_ALU(1)    ; tok*5120 + c16*16
    S_ISETP_U32_I       CMP_NE, P2, R10, 0, CTRL_ALU(6)     ; P2 = (x_is_f16 != 0)
    S_SHL_I             R23, R22, 1, CTRL_ALU(6)            ; *2 for f32
    S_SEL_R             R22, R22, R23, P2, CTRL_ALU(6)      ; elem_off (f16) or elem_off*2 (f32)
    S_IMAD_WIDE_U32_I   R44, R22, 2, R44, CTRL_ALU(1)       ; x_base
    S_IMAD_WIDE_U32_I   R42, R21, 4, R42, CTRL_ALU(6)       ; norm_w_base

    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)      ; s_x_st0

    ; Precompute invariant W SMEM store offset (R46) for (warp_id, half_w, s):
    S_SHF_R_U32_I       R18, R58, 4, CTRL_ALU(1)            ; half_w (0..1)
    S_LOP3_I            R19, R58, 15, LOP3_AND, CTRL_ALU(6) ; s (0..15)
    S_IMAD_I            R20, R47, 2, R18, CTRL_ALU(1)       ; r0_loc (0..7)
    S_SHF_R_U32_I       R21, R19, 2, CTRL_ALU(1)            ; k64 = s >> 2 (0..3)
    S_LOP3_I            R22, R19, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R22, R22, 1, CTRL_ALU(6)            ; c8 = (s & 3) * 2
    S_LOP3_R            R22, R22, R20, LOP3_XOR, CTRL_ALU(1) ; swz = c8 ^ r0_loc
    S_SHL_I             R21, R21, 12, CTRL_ALU(1)
    S_SHL_I             R20, R20, 7,  CTRL_ALU(6)
    S_SHL_I             R22, R22, 4,  CTRL_ALU(6)
    S_IADD3_R           R46, R21, R20, RZ, CTRL_ALU(6)
    S_IADD3_R           R46, R46, R22, RZ, CTRL_ALU(6)
    S_IADD3_I           R46, R46, 0x1000, RZ, CTRL_ALU(6)   ; s_w_st_base

    ; Precompute HMMA.884 0-way LDS bases (R49..R52)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R20, R58, 12, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(6)
    S_IMAD_I            R22, R20, 2,  R21, CTRL_ALU(6)
    S_SHL_I             R49, R47, 10, CTRL_ALU(1)
    S_SHL_I             R50, R47, 12, CTRL_ALU(1)
    S_LOP3_I            R51, R21, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R52, R22, 7,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(1)
    S_IMAD_I            R50, R22, 128, R50, CTRL_ALU(6)
    S_IADD3_I           R50, R50, 0x1000, RZ, CTRL_ALU(6)

    ; ========================================================================
    ; Outer Vocab Row-Tile Loop (32 rows/tile, stride = grid_x * 32)
    ; ========================================================================
.lmh_rowlp:
    S_ISETP_U32_R       CMP_GE, P0, R59, R55, CTRL_YLD(13)
    S_BRA               .lmh_final, PRED_P0, CTRL_ALU(5)

    %assign _lz 0
    %rep 8
        S_MOV_I         _lz, F32_ZERO, CTRL_ALU(1)
        %assign _lz (_lz + 1)
    %endrep

    ; Refresh P0 = (tok < B) and P5 = (norm_w_va != 0)
    S_SHF_R_U32_I       R10, R57, 4, CTRL_ALU(6)            ; tok (0..7)
    S_ISETP_U32_R       CMP_LT, P0, R10, R60, CTRL_ALU(1)
    S_MOV_C0            R11, 0x178, CTRL_ALU(1)
    S_MOV_C0            R12, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R11, R11, R12, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R11, 0, CTRL_ALU(1)
    S_MOV_I             R53, 0, CTRL_ALU(6)                 ; sb = 0..19

    ; --- Inner K-Loop: 20 Superblocks x 256 dims = 5,120 dims (2-Stage Pipelined HFMA2!) ---
.lmh_sblp:
    S_ISETP_U32_I       CMP_GE, P2, R53, 20, CTRL_YLD(13)
    S_BRA               .lmh_ep, PRED_P2, CTRL_ALU(5)

    S_MOV_C0            R10, 0x19c, CTRL_ALU(6)             ; x_is_f16
    S_ISETP_U32_I       CMP_NE, P2, R10, 0, CTRL_YLD(13)
    S_BRA               .lmh_x_f32, PRED_NP2, CTRL_ALU(5)

    ; --- FAST PATH (x_is_f16 == 1): Overlap X_f16 LDGs + W(it=0) + W(it=1) LDGs! ---
    S_LDS_64            R32, RZ, 0x5440, CTRL_WR(0, 1)      ; q_lo_base
    S_LDS_64            R34, RZ, 0x5448, CTRL_WR(0, 1)      ; q_hi_base
    S_LDS_64            R36, RZ, 0x5450, CTRL_WR(1, 1)      ; sc_base
    S_LDS_64            R38, RZ, 0x5458, CTRL_WR(1, 2)      ; d_base

    S_SHF_R_U32_I       R8,  R58, 4,  CTRL_ALU(1)           ; half_w (0..1)
    S_LOP3_I            R9,  R58, 15, LOP3_AND, CTRL_ALU(6) ; s (0..15)
    S_IMAD_I            R8,  R47, 2,  R8, CTRL_ALU(1)       ; r0_loc (0..7)
    S_IMAD_I            R9,  R53, 16, R9, CTRL_ALU(6)       ; s_glob = sb*16 + s
    S_IADD3_R           R8,  R59, R8, RZ, CTRL_WAIT(3, 6)   ; r_glob_base

    S_IADD3_I           R41, R8,  8,  RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R8,  R55, CTRL_ALU(1)   ; P3 = (r_glob + 0 < M)
    S_IMAD_WIDE_U32_I   R32, R8,  2560, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R8,  1280, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R8,  320,  R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R8,  40,   R38, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R41, R55, CTRL_ALU(1)   ; P4 = (r_glob + 8 < M)
    S_IMAD_WIDE_U32_I   R32, R9,  8, R32, CTRL_ALU(1)       ; q_lo_cur (CONSTANT across it=0..3!)
    S_IMAD_WIDE_U32_I   R34, R9,  4, R34, CTRL_ALU(1)       ; q_hi_cur
    S_IMAD_WIDE_U32_I   R36, R9,  1, R36, CTRL_ALU(1)       ; sc_cur
    S_IMAD_WIDE_U32_I   R38, R53, 2, R38, CTRL_ALU(1)       ; d_cur
    S_IMAD_WIDE_U32_I   R24, R53, 512, R44, CTRL_ALU(6)     ; x_f16_cur (bar 4 addr)
    S_MOV_R             R40, R46, CTRL_ALU(6)               ; s_w_st_base

    ; Launch X_f16 (bar 4) + W it=0 (bar 0,1) + W it=1 (bar 2,3) simultaneously!
    S_LDG_E_128         R16, R24, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R20, R24, 16, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_64_EF       R10, R32, 0,  CTRL_WR(0, 1), PRED_P3
    S_LDG_E_EF          R12, R34, 0,  CTRL_WR(0, 1), PRED_P3
    S_LDG_E_S8_EF       R13, R36, 0,  CTRL_WR(1, 1), PRED_P3
    S_LDG_E_U16_EF      R14, R38, 0,  CTRL_WR(1, 1), PRED_P3
    S_LDG_E_64_EF       R26, R32, 20480, CTRL_WR(2, 1), PRED_P4
    S_LDG_E_EF          R28, R34, 10240, CTRL_WR(2, 1), PRED_P4
    S_LDG_E_S8_EF       R29, R36, 2560,  CTRL_WR(3, 1), PRED_P4
    S_LDG_E_U16_EF      R30, R38, 320,   CTRL_WR(3, 2), PRED_P4

    ; Finish X_f16 -> SMEM[0x0000..0x0FFF] branchlessly while W it=0 & it=1 fly from HBM2!
    S_LOP3_I            R15, R48, 16, LOP3_XOR, CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R20, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R21, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R22, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R23, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R15, 0, R20, CTRL_RD(5, 2)
    S_BRA               .lmh_w_pipe, PRED_PT, CTRL_ALU(5)

    ; --- LEGACY PATH (x_is_f16 == 0): Load X_f32 + optional RMSNorm -> FP16 -> SMEM ---
.lmh_x_f32:
    S_SHF_R_U32_I       R15, R57, 4, CTRL_ALU(6)
    S_SHL_I             R15, R15, 2, CTRL_ALU(6)
    S_LDS               R14, R15, 0x5400, CTRL_WR(0, 1), PRED_P0
    S_IMAD_WIDE_U32_I   R10, R53, 1024, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R53, 1024, R42, CTRL_ALU(6)

    S_LDG_E_128         R16, R10, 0,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128         R20, R10, 16, CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128         R24, R12, 0,  CTRL_WR(2, 1), PRED_P5
    S_LDG_E_128         R28, R12, 16, CTRL_WR(2, 2), PRED_P5

    S_NOP               CTRL_WAIT(7, 1)
    S_BRA               .lmh_x_zero, PRED_NP0, CTRL_ALU(5)

    S_FMUL_R            R16, R16, R14, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R14, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R14, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R14, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R14, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R14, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R14, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R14, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R23, R23, R31, CTRL_ALU(6), PRED_P5
    Q19_PACK4_F16       R16, R17, R18, R19, R32, R33
    Q19_PACK4_F16       R20, R21, R22, R23, R34, R35
    S_STS_128           R48, 0, R32, CTRL_RD(5, 1)

    S_LDG_E_128         R16, R10, 32, CTRL_WR(1, 1)
    S_LDG_E_128         R20, R10, 48, CTRL_WR(1, 1)
    S_LDG_E_128         R24, R12, 32, CTRL_WR(2, 1), PRED_P5
    S_LDG_E_128         R28, R12, 48, CTRL_WR(2, 2), PRED_P5
    S_FMUL_R            R16, R16, R14, CTRL_WAIT(6, 1)
    S_FMUL_R            R17, R17, R14, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R14, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R14, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R14, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R14, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R14, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R14, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1), PRED_P5
    S_FMUL_R            R23, R23, R31, CTRL_ALU(6), PRED_P5
    Q19_PACK4_F16       R16, R17, R18, R19, R36, R37
    Q19_PACK4_F16       R20, R21, R22, R23, R38, R39
    S_LOP3_I            R15, R48, 16, LOP3_XOR, CTRL_ALU(6)
    S_STS_128           R15, 0, R36, CTRL_RD(5, 2)
    S_BRA               .lmh_f32_winit, PRED_PT, CTRL_ALU(5)

.lmh_x_zero:
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_ALU(1)
    S_LOP3_I            R15, R48, 16, LOP3_XOR, CTRL_ALU(6)
    S_STS_128           R48, 0, R32, CTRL_RD(5, 1)
    S_STS_128           R15, 0, R32, CTRL_RD(5, 2)

.lmh_f32_winit:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_LDS_64            R32, RZ, 0x5440, CTRL_WR(0, 1)
    S_LDS_64            R34, RZ, 0x5448, CTRL_WR(0, 1)
    S_LDS_64            R36, RZ, 0x5450, CTRL_WR(1, 1)
    S_LDS_64            R38, RZ, 0x5458, CTRL_WR(1, 2)
    S_SHF_R_U32_I       R8,  R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R9,  R58, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R8,  R47, 2,  R8, CTRL_ALU(1)
    S_IMAD_I            R9,  R53, 16, R9, CTRL_ALU(6)
    S_IADD3_R           R8,  R59, R8, RZ, CTRL_WAIT(3, 6)
    S_IADD3_I           R41, R8,  8,  RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R8,  R55, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R8,  2560, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R8,  1280, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R8,  320,  R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R8,  40,   R38, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R41, R55, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R9,  8, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R9,  4, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R9,  1, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R53, 2, R38, CTRL_ALU(1)
    S_MOV_R             R40, R46, CTRL_ALU(6)
    S_LDG_E_64_EF       R10, R32, 0,     CTRL_WR(0, 1), PRED_P3
    S_LDG_E_EF          R12, R34, 0,     CTRL_WR(0, 1), PRED_P3
    S_LDG_E_S8_EF       R13, R36, 0,     CTRL_WR(1, 1), PRED_P3
    S_LDG_E_U16_EF      R14, R38, 0,     CTRL_WR(1, 1), PRED_P3
    S_LDG_E_64_EF       R26, R32, 20480, CTRL_WR(2, 1), PRED_P4
    S_LDG_E_EF          R28, R34, 10240, CTRL_WR(2, 1), PRED_P4
    S_LDG_E_S8_EF       R29, R36, 2560,  CTRL_WR(3, 1), PRED_P4
    S_LDG_E_U16_EF      R30, R38, 320,   CTRL_WR(3, 2), PRED_P4

    ; --- Substep B: 4-Way Unrolled 2-Stage Software-Pipelined HFMA2 Unpack! ---
.lmh_w_pipe:
    ; it = 0 -> unpack R10..R14, STS +0, prefetch it = 2 (+40960/+20480/+5120/+640) -> R10..R14
    Q19_LMH_HFMA2_ITER  R10, R11, R12, R13, R14, 1, 2, PRED_P3, PRED_NP3, P3, 0,    1, 16, 40960, 20480, 5120, 640, 0, 1
    ; it = 1 -> unpack R26..R30, STS +1024, prefetch it = 3 (+61440/+30720/+7680/+960) -> R26..R30
    Q19_LMH_HFMA2_ITER  R26, R27, R28, R29, R30, 4, 8, PRED_P4, PRED_NP4, P4, 1024, 1, 24, 61440, 30720, 7680, 960, 2, 3
    ; it = 2 -> unpack R10..R14, STS +2048
    Q19_LMH_HFMA2_ITER  R10, R11, R12, R13, R14, 1, 2, PRED_P3, PRED_NP3, P3, 2048, 0, 0,  0,     0,     0,    0,   0, 0
    ; it = 3 -> unpack R26..R30, STS +3072
    Q19_LMH_HFMA2_ITER  R26, R27, R28, R29, R30, 4, 8, PRED_P4, PRED_NP4, P4, 3072, 0, 0,  0,     0,     0,    0,   0, 0

.lmh_hmma:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q19_BN8_HMMA_K64
    S_BAR_SYNC          CTRL_WAIT(2, 6)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(6)
    S_BRA               .lmh_sblp, PRED_PT, CTRL_ALU(5)

.lmh_ep:
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    ; Store warp HMMA partials R0..R7 -> SMEM[warp*1024 + row_c*128 + col_c*4]
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_SHL_I             R15, R47, 10, CTRL_ALU(1)
    S_SHL_I             R11, R11, 7,  CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 256, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 272, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Warp w handles b = w (pass 0) and b = w + 4 (pass 1) across 32 rows (lane = r_loc)!
    ; Check output mode flags:
    ;   R40 = (logits_out_va != 0), R41 = (out_pair_va != 0), R39 = (top16_val_va != 0)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)             ; logits_out_va
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; out_pair_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a8, CTRL_ALU(1)             ; top16_val_va
    S_MOV_C0            R15, 0x1ac, CTRL_ALU(6)
    S_LOP3_R            R40, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R41, R12, R13, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R39, R14, R15, LOP3_OR, CTRL_ALU(1)

    S_IADD3_R           R38, R59, R58, RZ, CTRL_ALU(1)      ; r_glob = row_tile + lane
    S_MOV_C0            R37, 0x194, CTRL_ALU(6)             ; vocab_off
    S_IADD3_R           R36, R38, R37, RZ, CTRL_ALU(1)      ; global_id = r_glob + vocab_off
    S_MOV_R             R34, R47, CTRL_ALU(1)               ; b = warp_id
    S_MOV_I             R35, 0,   CTRL_ALU(6)               ; pass = 0..1

.lmh_ep_pass:
    S_ISETP_U32_I       CMP_GE, P0, R35, 2, CTRL_YLD(13)
    S_BRA               .lmh_rownxt, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P0, R34, R60, CTRL_YLD(13)  ; b >= B -> skip!
    S_BRA               .lmh_ep_pnxt, PRED_P0, CTRL_ALU(5)

    ; Sum 4 warp partials for (b = R34, r_loc = lane) -> R30
    S_SHL_I             R27, R34, 7, CTRL_ALU(1)
    S_SHL_I             R28, R58, 2, CTRL_ALU(6)
    S_IADD3_R           R27, R27, R28, RZ, CTRL_ALU(6)
    S_LDS               R30, R27, 0x000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x400, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x800, CTRL_WR(1, 1)
    S_LDS               R33, R27, 0xc00, CTRL_WR(1, 2)
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 6)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6)          ; final logit val (R30)

    ; Guard r_glob < M (set OOB val = -inf)
    S_ISETP_U32_R       CMP_LT, P1, R38, R55, CTRL_YLD(13)
    S_SEL_I             R30, R30, F32_NEG_INF, P1, CTRL_ALU(6)

    ; Output A: Optional [B, M] FP32 logits store (when logits_out_va != 0)
    S_ISETP_U32_I       CMP_EQ, P0, R40, 0, CTRL_YLD(13)
    S_BRA               .lmh_ep_am, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_IMAD_R            R12, R34, R55, R38, CTRL_ALU(6)     ; b * M + r_glob
    S_IMAD_WIDE_U32_I   R10, R12, 4, R10, CTRL_ALU(6)
    S_STG_E             R10, 0, R30, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(32, 1)

.lmh_ep_am:
    ; Output B: Optional Verify Argmax update (when out_pair_va != 0)
    S_ISETP_U32_I       CMP_EQ, P0, R41, 0, CTRL_YLD(13)
    S_BRA               .lmh_ep_t16, PRED_P0, CTRL_ALU(5)

    S_MOV_R             R16, R30, CTRL_ALU(1)               ; val copy
    S_MOV_R             R17, R36, CTRL_ALU(6)               ; global_id copy
    Q19_WARP_ARGMAX     R16, R17, R18, R19, 5

    S_ISETP_U32_I       CMP_NE, P2, R58, 0, CTRL_YLD(13)
    S_BRA               .lmh_ep_t16, PRED_P2, CTRL_ALU(5)
    S_SHL_I             R20, R34, 2, CTRL_ALU(6)            ; b * 4B
    S_LDS               R21, R20, 0x5460, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P3, R16, R21, CTRL_WAIT_YLD(1, 13)
    S_STS               R20, 0x5460, R16, CTRL_RD(5, 1), PRED_P3
    S_STS               R20, 0x5480, R17, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)

.lmh_ep_t16:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Output C: Optional Fused Stage-1 Top-16 update (when top16_val_va != 0)
    S_ISETP_U32_I       CMP_EQ, P0, R39, 0, CTRL_YLD(13)
    S_BRA               .lmh_ep_pnxt, PRED_P0, CTRL_ALU(5)

    ; Register-resident warp-parallel top-16 merge (0 SMEM traffic in loop, <=16 iters!)
    ;   Lanes 0..15 hold current top16 slot (R20=t_val, R21=t_id); lanes 16..31 hold t_val=+inf
    ;   All 32 lanes hold candidate (R30=v_cur, R58=lane)
    S_ISETP_U32_I       CMP_LT, P4, R58, 16, CTRL_YLD(13)
    S_SHL_I             R22, R34, 6, CTRL_ALU(1)            ; b * 64B
    S_SHL_I             R23, R58, 2, CTRL_ALU(6)            ; lane * 4
    S_IADD3_R           R22, R22, R23, RZ, CTRL_ALU(6)      ; b*64 + lane*4
    S_MOV_I             R20, Q19_F32_POS_INF, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(6)
    S_LDS               R20, R22, 0x5000, CTRL_WR(0, 1), PRED_P4
    S_LDS               R21, R22, 0x5200, CTRL_WR(1, 4), PRED_P4
    S_NOP               CTRL_WAIT(3, 1)

.lmh_t16_lp:
    ; 1. Find (min_v=R24, min_slot=R25) across 16 slots & broadcast lane 0 for uniform tie-breaking!
    S_MOV_R             R24, R20, CTRL_ALU(1)
    S_MOV_R             R25, R58, CTRL_ALU(6)
    Q19_WARP_ARGMIN     R24, R25, R16, R17, 5
    S_SHFL_IDX          R24, R24, 0, CTRL_WR(0, 1)
    S_SHFL_IDX          R25, R25, 0, CTRL_WR(1, 2)

    ; 2. Find (max_v=R26, max_lane=R27) across 32 new rows & broadcast lane 0 for uniform tie-breaking!
    S_MOV_R             R26, R30, CTRL_WAIT(3, 1)
    S_MOV_R             R27, R58, CTRL_ALU(6)
    Q19_WARP_ARGMAX     R26, R27, R16, R17, 5
    S_SHFL_IDX          R26, R26, 0, CTRL_WR(0, 1)
    S_SHFL_IDX          R27, R27, 0, CTRL_WR(1, 2)

    ; 3. Uniform break if !(max_v > min_v)!
    S_FSETP_R           CMP_GT, P0, R26, R24, CTRL_WAIT_YLD(3, 13)
    S_BRA               .lmh_t16_wb, PRED_NP0, CTRL_ALU(5)

    ; 4. Update lane == min_slot with (max_v, row_tile + max_lane + vocab_off) & mask max_lane!
    S_IADD3_R           R28, R59, R27, RZ, CTRL_ALU(1)      ; row_tile + max_lane
    S_ISETP_U32_R       CMP_EQ, P1, R58, R25, CTRL_ALU(1)   ; P1 = (lane == min_slot)
    S_ISETP_U32_R       CMP_NE, P2, R58, R27, CTRL_ALU(6)   ; P2 = (lane != max_lane)
    S_IADD3_R           R28, R28, R37, RZ, CTRL_ALU(6)      ; win_global_id
    S_SEL_R             R20, R26, R20, P1, CTRL_ALU(1)      ; t_val
    S_SEL_R             R21, R28, R21, P1, CTRL_ALU(1)      ; t_id
    S_SEL_I             R30, R30, F32_NEG_INF, P2, CTRL_ALU(6) ; (lane != max_lane) ? R30 : -inf!
    S_BRA               .lmh_t16_lp, PRED_PT, CTRL_ALU(5)

.lmh_t16_wb:
    S_STS               R22, 0x5000, R20, CTRL_RD(5, 1), PRED_P4
    S_STS               R22, 0x5200, R21, CTRL_RD(5, 2), PRED_P4
    S_NOP               CTRL_WAIT(32, 1)

.lmh_ep_pnxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R34, R34, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R35, R35, 1, RZ, CTRL_ALU(6)
    S_BRA               .lmh_ep_pass, PRED_PT, CTRL_ALU(5)

.lmh_rownxt:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_R           R59, R59, R54, RZ, CTRL_ALU(6)      ; row_tile += grid_x * 32
    S_BRA               .lmh_rowlp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Final CTA Writeout: Verify out_pair_va AND/OR Draft top16_val/id_va!
    ; ========================================================================
.lmh_final:
    S_BAR_SYNC          CTRL_ALU(6)
    S_S2R               R59, SR_CTAID_X, CTRL_WR(0, 1)      ; reload cta id
    S_MOV_C0            R54, 0x198, CTRL_ALU(1)             ; grid_x
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)             ; out_pair_va
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(1)             ; top16_val_va
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1b0, CTRL_ALU(1)             ; top16_id_va
    S_MOV_C0            R15, 0x1b4, CTRL_ALU(6)

    ; 1. Optional Verify out_pair_va[b, cta] = {val, global_tok_id} (tid < B)
    S_LOP3_R            R16, R10, R11, LOP3_OR, CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_BRA               .lmh_fin_t16, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_GE, P1, R57, R60, CTRL_YLD(13)
    S_BRA               .lmh_fin_t16, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R18, R57, 2, CTRL_ALU(6)            ; b * 4B
    S_LDS               R20, R18, 0x5460, CTRL_WR(0, 1)     ; best_val
    S_LDS               R21, R18, 0x5480, CTRL_WR(0, 2)     ; best_id
    S_IMAD_R            R19, R57, R54, R59, CTRL_ALU(6)     ; b * grid_x + cta
    S_IMAD_WIDE_U32_I   R10, R19, 8, R10, CTRL_ALU(6)
    S_STG_E_64          R10, 0, R20, CTRL_RD_WAIT(5, 1, 2)

.lmh_fin_t16:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    ; 2. Optional Draft Fused Top-16 writeout: [B, grid_x * 16] coalesced across 128 threads!
    S_LOP3_R            R16, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R17, R57, 4, CTRL_ALU(1)            ; b (0..7)
    S_LOP3_I            R18, R57, 15, LOP3_AND, CTRL_ALU(6) ; k (0..15)
    S_ISETP_U32_R       CMP_GE, P1, R17, R60, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    S_LOP3_R            R16, R14, R15, LOP3_OR, CTRL_ALU(6) ; guard optional top16_id_va != 0
    S_ISETP_U32_I       CMP_NE, P2, R16, 0, CTRL_YLD(13)
    S_SHL_I             R19, R57, 2, CTRL_ALU(6)            ; (b*16 + k)*4
    S_LDS               R20, R19, 0x5000, CTRL_WR(0, 1)     ; val
    S_LDS               R21, R19, 0x5200, CTRL_WR(1, 2)     ; id
    S_IMAD_R            R22, R17, R54, R59, CTRL_ALU(6)     ; b * grid_x + cta
    S_IMAD_I            R22, R22, 16,  R18, CTRL_ALU(6)     ; (b*grid_x + cta)*16 + k
    S_IMAD_WIDE_U32_I   R12, R22, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R22, 4, R14, CTRL_ALU(6)
    S_STG_E             R12, 0, R20, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E             R14, 0, R21, CTRL_RD_WAIT(5, 2, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; GROUP 3: PARALLEL GPU-LOCAL CANDIDATE SELECTOR (1,316 us -> ~50-60 us!)
;   Eliminates 1,792 serial random NVLink UVA gathers of selector_successor.weight!
;     5. k_df2_top16_merge_sm70       (7 CTAs, SMEM-staged 1-shot merge on BOTH GPUs!)
;     6. k_df2_sel_gather_succ_sm70   (112 CTAs on GPU 1, local HBM2 -> 112 KiB push!)
;     7. k_df2_selector_walk_fast_sm70 (1 CTA on GPU 0, 4-way pipelined local HBM2!)
;   100% FP32 bit-exact parity with k_df2_selector_walk_sm70 (exact 7/7 tokens!).
; ============================================================================

; ----------------------------------------------------------------------------
; 5. k_df2_top16_merge_sm70
;    grid = (7, 1, 1), block = 256 (8 warps), regs = 48 (max GP <= R45), smem = 0x8400
;    SMEM: 0x0000..0x7FFF = vals[<=8192] f32, 0x8000..0x803F = 8-warp argmax scratch
;    c0[0x160] u64 out_unary_va    ([7, 16] f32)
;    c0[0x168] u64 out_cand_id_va  ([7, 16] u32)
;    c0[0x170] u64 val_a_va        ([7, N_a] f32 — GPU 0 first on BOTH GPUs!)
;    c0[0x178] u64 id_a_va         ([7, N_a] u32; 0 -> idx + vocab_off_a)
;    c0[0x180] u64 val_b_va        ([7, N_b] f32 — GPU 1 second; 0 -> N_b = 0)
;    c0[0x188] u64 id_b_va         ([7, N_b] u32; 0 -> idx + vocab_off_b)
;    c0[0x190] u32 N_a             (<= 4096, e.g. 3840 or 512)
;    c0[0x194] u32 N_b             (<= 4096; N_a + N_b <= 8192)
;    c0[0x198] u32 peer_mask       (bit0=A is peer STRONG.SYS, bit1=B is peer STRONG.SYS)
;    c0[0x19c] u32 vocab_off_a     (0)
;    c0[0x1a0] u32 vocab_off_b     (124160)
; ----------------------------------------------------------------------------
align 256
k_df2_top16_merge_sm70:
    S_S2R               R36, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R37, SR_CTAID_X, CTRL_WR(1, 1)      ; i (0..6)
    S_S2R               R38, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R4,  0x170, CTRL_ALU(1)             ; val_a_va
    S_MOV_C0            R5,  0x174, CTRL_ALU(1)
    S_MOV_C0            R6,  0x178, CTRL_ALU(1)             ; id_a_va
    S_MOV_C0            R7,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)             ; val_b_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)             ; id_b_va
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x190, CTRL_ALU(1)             ; N_a
    S_MOV_C0            R41, 0x194, CTRL_ALU(6)             ; N_b

    ; If val_b_va == 0 -> N_b = 0
    S_LOP3_R            R12, R8, R9, LOP3_OR, CTRL_WAIT(7, 6)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_YLD(13)
    S_SEL_I             R41, R41, 0, P0, CTRL_ALU(6)        ; N_b

    ; Row base pointers for position i (R37) using caller stride (N_a, N_b):
    S_IMAD_R            R12, R37, R40, RZ, CTRL_ALU(1)      ; i * N_a
    S_IMAD_R            R13, R37, R41, RZ, CTRL_ALU(6)      ; i * N_b
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4,  CTRL_ALU(1)       ; &val_a[i, 0]
    S_IMAD_WIDE_U32_I   R6,  R12, 4, R6,  CTRL_ALU(1)       ; &id_a[i, 0]
    S_IMAD_WIDE_U32_I   R8,  R13, 4, R8,  CTRL_ALU(1)       ; &val_b[i, 0]
    S_IMAD_WIDE_U32_I   R10, R13, 4, R10, CTRL_ALU(1)       ; &id_b[i, 0]
    S_SHF_R_U32_I       R39, R36, 5, CTRL_ALU(6)            ; warp_id (0..7)

    ; Hard SMEM bounds guard: N_a <= 8192, N_b <= 8192 - N_a (NEVER overflows 0x8000 warp scratch!)
    S_ISETP_U32_I       CMP_LE, P0, R40, 8192, CTRL_YLD(13)
    S_SEL_I             R40, R40, 8192, P0, CTRL_ALU(6)
    S_MOV_I             R14, 8192, CTRL_ALU(6)
    S_ISUB_R            R14, R14, R40, CTRL_ALU(6)          ; rem = 8192 - N_a
    S_IMIN_U32_R        R41, R41, R14, CTRL_ALU(6)          ; N_b = min(N_b, rem)
    S_IADD3_R           R42, R40, R41, RZ, CTRL_ALU(6)      ; N_total = N_a + N_b (<= 8192)
    S_ISETP_U32_I       CMP_EQ, P0, R42, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; --- Pass 0: 4-way pipelined coalesced copy of val_a[i] + val_b[i] -> SMEM ---
    ;   4 independent LDG.E.STRONG.SYS in flight per iter cuts remote NVLink RTTs ~4x (15 -> 4)!
    S_MOV_R             R16, R36, CTRL_ALU(6)               ; idx = tid
.t16m_cpa:
    S_ISETP_U32_R       CMP_GE, P0, R16, R40, CTRL_YLD(13)
    S_BRA               .t16m_cpb_init, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R17, R16, 256, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R16, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R16, 768, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R17, R40, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R18, R40, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R19, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R16, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R17, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R18, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R19, 4, R4, CTRL_YLD(10)       ; >=12c since P1..P3 & >=6c since R20..R26!
    S_LDG_E_STRONG_SYS  R28, R20, CTRL_WR(0, 1)
    S_LDG_E_STRONG_SYS  R29, R22, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_STRONG_SYS  R30, R24, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_STRONG_SYS  R31, R26, CTRL_WR(0, 2), PRED_P3
    S_SHL_I             R12, R16, 2, CTRL_ALU(1)
    S_SHL_I             R13, R17, 2, CTRL_ALU(1)
    S_SHL_I             R14, R18, 2, CTRL_ALU(1)
    S_SHL_I             R15, R19, 2, CTRL_ALU(6)
    S_STS               R12, 0, R28, CTRL_RD_WAIT(5, 1, 1)
    S_STS               R13, 0, R29, CTRL_RD(5, 1), PRED_P1
    S_STS               R14, 0, R30, CTRL_RD(5, 1), PRED_P2
    S_STS               R15, 0, R31, CTRL_RD(5, 2), PRED_P3
    S_IADD3_I           R16, R16, 1024, RZ, CTRL_WAIT(32, 6)
    S_BRA               .t16m_cpa, PRED_PT, CTRL_ALU(5)

.t16m_cpb_init:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MOV_R             R16, R36, CTRL_ALU(6)
.t16m_cpb:
    S_ISETP_U32_R       CMP_GE, P0, R16, R41, CTRL_YLD(13)
    S_BRA               .t16m_kinit, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R17, R16, 256, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R16, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R16, 768, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R17, R41, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R18, R41, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R19, R41, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R16, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R17, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R18, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R19, 4, R8, CTRL_YLD(10)
    S_LDG_E_STRONG_SYS  R28, R20, CTRL_WR(0, 1)
    S_LDG_E_STRONG_SYS  R29, R22, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_STRONG_SYS  R30, R24, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_STRONG_SYS  R31, R26, CTRL_WR(0, 2), PRED_P3
    S_IADD3_R           R12, R40, R16, RZ, CTRL_ALU(1)
    S_IADD3_R           R13, R40, R17, RZ, CTRL_ALU(1)
    S_IADD3_R           R14, R40, R18, RZ, CTRL_ALU(1)
    S_IADD3_R           R15, R40, R19, RZ, CTRL_ALU(6)
    S_SHL_I             R12, R12, 2, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2, CTRL_ALU(1)
    S_SHL_I             R14, R14, 2, CTRL_ALU(1)
    S_SHL_I             R15, R15, 2, CTRL_ALU(6)
    S_STS               R12, 0, R28, CTRL_RD_WAIT(5, 1, 1)
    S_STS               R13, 0, R29, CTRL_RD(5, 1), PRED_P1
    S_STS               R14, 0, R30, CTRL_RD(5, 1), PRED_P2
    S_STS               R15, 0, R31, CTRL_RD(5, 2), PRED_P3
    S_IADD3_I           R16, R16, 1024, RZ, CTRL_WAIT(32, 6)
    S_BRA               .t16m_cpb, PRED_PT, CTRL_ALU(5)

.t16m_kinit:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_I             R44, 0, CTRL_ALU(6)                 ; k = 0..15

    ; --- Passes k = 0..15: 256-thread SMEM argmax + O(1) -inf masking ---
.t16m_klp:
    S_ISETP_U32_I       CMP_GE, P0, R44, 16, CTRL_YLD(13)
    S_BRA               .t16m_done, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R20, F32_NEG_INF, CTRL_ALU(1)       ; best_v
    S_MOV_I             R21, 0, CTRL_ALU(1)                 ; best_pos
    S_MOV_R             R16, R36, CTRL_ALU(6)               ; pos = tid

.t16m_scan:
    S_ISETP_U32_R       CMP_GE, P0, R16, R42, CTRL_YLD(13)
    S_BRA               .t16m_red, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R17, R16, 2, CTRL_ALU(6)
    S_LDS               R22, R17, 0, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P1, R22, R20, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R20, R22, R20, P1, CTRL_ALU(1)
    S_SEL_R             R21, R16, R21, P1, CTRL_ALU(1)
    S_IADD3_I           R16, R16, 256, RZ, CTRL_ALU(6)
    S_BRA               .t16m_scan, PRED_PT, CTRL_ALU(5)

.t16m_red:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q19_WARP_ARGMAX     R20, R21, R22, R23, 5
    S_SHL_I             R17, R39, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R38, 0, CTRL_YLD(13)
    S_STS               R17, 0x8000, R20, CTRL_RD(5, 1), PRED_P1
    S_STS               R17, 0x8020, R21, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Warp 0 reduces 8 warp winners -> lane 0 masks SMEM[best_pos] & writes out_unary/out_cand_id!
    S_ISETP_U32_I       CMP_NE, P0, R39, 0, CTRL_YLD(13)
    S_BRA               .t16m_knxt, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R38, 8, CTRL_YLD(13)
    S_SHL_I             R17, R38, 2, CTRL_ALU(6)
    S_MOV_I             R20, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(6)
    S_LDS               R20, R17, 0x8000, CTRL_WR(0, 1), PRED_P1
    S_LDS               R21, R17, 0x8020, CTRL_WR(1, 4), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)
    Q19_WARP_ARGMAX     R20, R21, R22, R23, 5

    S_ISETP_U32_I       CMP_NE, P2, R38, 0, CTRL_YLD(13)
    S_BRA               .t16m_knxt, PRED_P2, CTRL_ALU(5)

    ; Mask SMEM[best_pos * 4] = -inf in O(1)!
    S_SHL_I             R17, R21, 2, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_INF, CTRL_ALU(6)
    S_STS               R17, 0, R24, CTRL_RD(5, 2)

    ; Resolve win_id (R25) from id_a (best_pos < N_a) or id_b (best_pos >= N_a)!
    S_ISETP_U32_R       CMP_LT, P1, R21, R40, CTRL_YLD(13)
    S_BRA               .t16m_id_b, PRED_NP1, CTRL_ALU(5)

    S_MOV_C0            R26, 0x178, CTRL_ALU(1)             ; id_a_va
    S_MOV_C0            R27, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R28, R26, R27, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R28, 0, CTRL_YLD(13)
    S_BRA               .t16m_ida_raw, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R26, R21, 4, R6, CTRL_ALU(6)        ; &id_a[i, best_pos]
    S_LDG_E_STRONG_SYS  R25, R26, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .t16m_st, PRED_PT, CTRL_ALU(5)
.t16m_ida_raw:
    S_MOV_C0            R28, 0x19c, CTRL_ALU(6)             ; vocab_off_a
    S_IADD3_R           R25, R21, R28, RZ, CTRL_ALU(6)
    S_BRA               .t16m_st, PRED_PT, CTRL_ALU(5)

.t16m_id_b:
    S_ISUB_R            R29, R21, R40, CTRL_ALU(6)          ; b_idx = best_pos - N_a
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)             ; id_b_va
    S_MOV_C0            R27, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R28, R26, R27, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R28, 0, CTRL_YLD(13)
    S_BRA               .t16m_idb_raw, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R26, R29, 4, R10, CTRL_ALU(6)       ; &id_b[i, b_idx]
    S_LDG_E_STRONG_SYS  R25, R26, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .t16m_st, PRED_PT, CTRL_ALU(5)
.t16m_idb_raw:
    S_MOV_C0            R28, 0x1a0, CTRL_ALU(6)             ; vocab_off_b
    S_IADD3_R           R25, R29, R28, RZ, CTRL_ALU(6)

.t16m_st:
    ; Store out_unary_va[i*16 + k] = best_v (R20) & out_cand_id_va[i*16 + k] = win_id (R25)
    S_IMAD_I            R29, R37, 16, R44, CTRL_ALU(1)
    S_MOV_C0            R30, 0x160, CTRL_ALU(1)             ; out_unary_va
    S_MOV_C0            R31, 0x164, CTRL_ALU(1)
    S_MOV_C0            R32, 0x168, CTRL_ALU(1)             ; out_cand_id_va
    S_MOV_C0            R33, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R29, 4, R30, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R29, 4, R32, CTRL_ALU(6)
    S_STG_E             R30, 0, R20, CTRL_RD(5, 1)
    S_STG_E             R32, 0, R25, CTRL_RD(5, 2)

.t16m_knxt:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_BRA               .t16m_klp, PRED_PT, CTRL_ALU(5)

.t16m_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 6. k_df2_sel_gather_succ_sm70
;    Runs on GPU 1: 112 CTAs gather ONLY the 7x16=112 candidate successor rows
;    from GPU 1 LOCAL planar Q8_0 selector_successor.weight -> contiguous
;    [7, 16, 256] FP32 (112 KiB) written to GPU 0 peer-mapped G_PEER_VA[0]!
;    grid = (112, 1, 1), block = 256, regs = 32 (max GP <= R25), smem = 0x400
;    c0[0x160] u64 out_succ_emb_va ([112, 256] f32 = 112 KiB)
;    c0[0x168] u64 cand_id_va      ([112] u32 from GPU 1 k_df2_top16_merge_sm70)
;    c0[0x170] u64 succ_cb_va      (GPU 1 LOCAL planar Q8_0 [vocab_size, 256])
;    c0[0x178] u32 vocab_size      (248320)
; ----------------------------------------------------------------------------
align 256
k_df2_sel_gather_succ_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; r (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; idx (0..111)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_succ_emb_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; cand_id_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; succ_cb_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(6)             ; vocab_size

    S_ISETP_U32_I       CMP_GE, P0, R1, 112, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)          ; &cand_id[idx]
    S_LDG_E             R12, R6, 0, CTRL_WR(0, 2)           ; cid (bar 0)

    S_IADD3_I           R11, R10, -1, RZ, CTRL_ALU(1)       ; vocab_size - 1
    S_SHF_R_U32_I       R13, R0,  5,  CTRL_ALU(6)           ; kb = r >> 5 (0..7)
    S_IMAD_WIDE_U32_I   R14, R10, 256, R8, CTRL_ALU(6)      ; succ_cb + V*256
    S_IMAD_WIDE_U32_I   R14, R13, 2,   R14, CTRL_ALU(1)     ; succ_d_base + kb*2
    S_IMAD_WIDE_U32_I   R8,  R0,  1,   R8,  CTRL_ALU(1)     ; succ_q_base + r

    S_IMAD_I            R16, R1,  256, R0, CTRL_ALU(6)      ; idx*256 + r
    S_IMAD_WIDE_U32_I   R4,  R16, 4,   R4, CTRL_ALU(1)      ; &out_succ_emb[idx, r]

    S_IMIN_U32_R        R12, R12, R11, CTRL_WAIT(1, 6)      ; clamp(cid, 0, V-1)
    S_IMAD_WIDE_U32_I   R8,  R12, 256, R8,  CTRL_ALU(1)     ; &succ_q[cid, r]
    S_IMAD_WIDE_U32_I   R14, R12, 16,  R14, CTRL_ALU(6)     ; &succ_d[cid, kb]
    S_LDG_E_S8_EF       R18, R8,  0, CTRL_WR(1, 1)          ; q_s8 (bar 1)
    S_LDG_E_U16_EF      R19, R14, 0, CTRL_WR(1, 2)          ; d_f16 (bar 1)

    S_F16_TO_F32_H0     R19, R19, CTRL_WAIT(2, 1)
    S_I2F_S32           R18, R18, CTRL_ALU(6)               ; >= 11c since HADD2 R19!
    S_FMUL_R            R18, R18, R19, CTRL_ALU(6)          ; B_r (exact FP32!)
    S_STG_E             R4, 0, R18, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 7. k_df2_selector_walk_fast_sm70
;    Runs on GPU 0: 100% LOCAL HBM2 7-step Markov walk reading pre-gathered
;    contiguous succ_emb[7, 16, 256] FP32 (4-way pipelined Q19_WARP_SUM4_F32!).
;    grid = (1, 1, 1), block = 256 (8 warps), regs = 48 (max GP <= R45), smem = 0x1000
;    SMEM layout:
;      0x000..0x1BF (448B): unary[7, 16] f32
;      0x1C0..0x37F (448B): cand[7, 16]  u32
;      0x600..0x7FF (512B): wsum[16, 8]  f32
;      0x800..0x80F ( 16B): pred_tok     u32
;    c0[0x160] u64 out_verify_ids_va ([8] u32: [anchor, draft[0..6]])
;    c0[0x168] u64 unary_va          ([7, 16] f32 from GPU 0 k_df2_top16_merge_sm70)
;    c0[0x170] u64 cand_id_va        ([7, 16] u32 from GPU 0 k_df2_top16_merge_sm70)
;    c0[0x178] u64 h_proj_va         ([7, 256] f32)
;    c0[0x180] u64 pred_cb_va        (GPU 0 LOCAL planar Q8_0 [vocab_size, 256])
;    c0[0x188] u64 succ_emb_va       ([7, 16, 256] f32 pre-gathered on GPU 0!)
;    c0[0x190] u64 state_va          ([+56]=df2_anchor_tok; 0 -> c0[0x19c]=anchor_imm)
;    c0[0x198] u32 vocab_size        (248320)
;    c0[0x19c] u32 anchor_imm
;    c0[0x1a0] u32 h_proj_sk         (optional split-K count on h_proj_va [sk, 7, 256]; 0/1 = single-split)
; ----------------------------------------------------------------------------
align 256
k_df2_selector_walk_fast_sm70:
    S_S2R               R36, SR_TID_X,  CTRL_WR(0, 1)       ; r (0..255)
    S_S2R               R37, SR_LANEID, CTRL_WR(1, 2)       ; lane (0..31)

    ; Preload unary[7, 16] -> SMEM[0x000..0x1BF] & cand[7, 16] -> SMEM[0x1C0..0x37F]
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; unary_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; cand_id_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R9, 0x194, CTRL_ALU(1)
    S_MOV_C0            R10, 0x19c, CTRL_ALU(6)             ; anchor_imm

    S_ISETP_U32_I       CMP_LT, P0, R36, 112, CTRL_WAIT_YLD(3, 13)
    S_IMAD_WIDE_U32_I   R4, R36, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R36, 4, R6, CTRL_ALU(6)
    S_LDG_E             R12, R4, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R13, R6, 0, CTRL_WR(0, 1), PRED_P0

    ; Load anchor token ID
    S_LOP3_R            R11, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R11, 0, CTRL_YLD(13)
    S_LDG_E             R10, R8, 56, CTRL_WR(1, 2), PRED_P1 ; state[+56] = df2_anchor_tok

    S_SHL_I             R14, R36, 2, CTRL_WAIT(1, 6)
    S_STS               R14, 0x000, R12, CTRL_RD(5, 1), PRED_P0
    S_STS               R14, 0x1c0, R13, CTRL_RD(5, 1), PRED_P0

    ; Load persistent pointers:
    ;   R40:41 = h_ptr, R42:43 = pred_q_base, R44:45 = pred_d_base, R34:35 = succ_ptr
    ;   R38 = warp_id, R39 = vocab_size - 1, R33 = const 1
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)             ; out_verify_ids_va
    S_MOV_C0            R27, 0x164, CTRL_ALU(1)
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)             ; h_proj_va
    S_MOV_C0            R41, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)             ; pred_cb_va
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R34, 0x188, CTRL_ALU(1)             ; succ_emb_va
    S_MOV_C0            R35, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R15, 0x198, CTRL_ALU(1)             ; vocab_size
    S_SHF_R_U32_I       R38, R36, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_MOV_I             R33, 1, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P2, R36, 0, CTRL_WAIT_YLD(2, 13) ; wait anchor bar 1!
    S_STG_E             R26, 0, R10, CTRL_RD(5, 1), PRED_P2 ; verify_ids[0] = anchor
    S_STS               RZ,  0x800, R10, CTRL_RD(5, 2), PRED_P2

    S_IADD3_I           R39, R15, -1, RZ, CTRL_ALU(1)       ; vocab_size - 1
    S_IMAD_WIDE_U32_I   R44, R15, 256, R42, CTRL_ALU(6)     ; pred_cb + V*256
    S_IMAD_WIDE_U32_I   R44, R38, 2,   R44, CTRL_ALU(1)     ; pred_d_base (+ (r>>5)*2)
    S_IMAD_WIDE_U32_I   R42, R36, 1,   R42, CTRL_ALU(1)     ; pred_q_base (+ r)
    S_IMAD_WIDE_U32_I   R40, R36, 4,   R40, CTRL_ALU(1)     ; h_ptr (+ r*4)
    S_IMAD_WIDE_U32_I   R34, R36, 4,   R34, CTRL_ALU(6)     ; succ_ptr (+ r*4)

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_I             R31, 0, CTRL_ALU(6)                 ; step = 0..6

.swkf_stlp:
    S_ISETP_U32_I       CMP_GE, P0, R31, 7, CTRL_YLD(13)
    S_BRA               .swkf_done, PRED_P0, CTRL_ALU(5)

    ; 1. Compute q_r (R32) = A_pred[pred, r] * H[step, r] (100% local HBM2!)
    S_LDS               R8,  RZ,  0x800, CTRL_WR(0, 1)      ; pred
    S_LDG_E             R30, R40, 0,     CTRL_WR(1, 1)      ; H[0, step, r]
    S_MOV_C0            R25, 0x1a0, CTRL_ALU(6)             ; h_proj_sk (0/1 = single-split)
    S_ISETP_U32_I       CMP_EQ, P1, R25, 10, CTRL_YLD(13)
    S_BRA               .swkf_h_nop10, PRED_NP1, CTRL_ALU(5)
    ; Fast path h_proj_sk == 10: overlap all 9 extra splits with pred_q/pred_d HBM2 load (1 RTT!)
    S_LDG_E             R16, R40,  7168, CTRL_WR(1, 1)
    S_LDG_E             R17, R40, 14336, CTRL_WR(1, 1)
    S_LDG_E             R18, R40, 21504, CTRL_WR(1, 1)
    S_LDG_E             R19, R40, 28672, CTRL_WR(1, 1)
    S_LDG_E             R20, R40, 35840, CTRL_WR(1, 1)
    S_LDG_E             R21, R40, 43008, CTRL_WR(1, 1)
    S_LDG_E             R22, R40, 50176, CTRL_WR(1, 1)
    S_LDG_E             R23, R40, 57344, CTRL_WR(1, 1)
    S_LDG_E             R24, R40, 64512, CTRL_WR(1, 2)
.swkf_h_nop10:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IMIN_U32_R        R8,  R8,  R39,   CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R10, R8,  256, R42, CTRL_ALU(1)     ; &pred_q[pred, r]
    S_IMAD_WIDE_U32_I   R12, R8,  16,  R44, CTRL_ALU(6)     ; &pred_d[pred, r>>5]
    S_LDG_E_S8_EF       R14, R10, 0, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R15, R12, 0, CTRL_WR(2, 2)
    S_F16_TO_F32_H0     R15, R15, CTRL_WAIT(4, 1)
    S_I2F_S32           R14, R14, CTRL_ALU(6)               ; >= 11c since HADD2 R15!
    S_FMUL_R            R32, R14, R15, CTRL_ALU(6)          ; A_r
    S_BRA               .swkf_h_chk_gen, PRED_NP1, CTRL_ALU(5)
    S_FADD_R            R30, R30, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R17, R17, R18, CTRL_ALU(1)
    S_FADD_R            R19, R19, R20, CTRL_ALU(1)
    S_FADD_R            R21, R21, R22, CTRL_ALU(1)
    S_FADD_R            R23, R23, R24, CTRL_ALU(6)
    S_FADD_R            R30, R30, R17, CTRL_ALU(1)
    S_FADD_R            R19, R19, R21, CTRL_ALU(6)
    S_FADD_R            R30, R30, R19, CTRL_ALU(6)
    S_FADD_R            R30, R30, R23, CTRL_ALU(6)
    S_BRA               .swkf_h_done, PRED_PT, CTRL_ALU(5)
.swkf_h_chk_gen:
    S_ISETP_U32_I       CMP_GT, P0, R25, 1, CTRL_WAIT_YLD(2, 13)
    S_BRA               .swkf_h_done, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R26, R40, CTRL_ALU(1)
    S_MOV_R             R27, R41, CTRL_ALU(1)
    S_MOV_I             R29, 1,   CTRL_ALU(6)
.swkf_h_lp:
    S_ISETP_U32_R       CMP_GE, P0, R29, R25, CTRL_YLD(13)
    S_BRA               .swkf_h_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R26, R33, 7168, R26, CTRL_ALU(6)    ; + 7 * 256 * 4 B
    S_LDG_E             R28, R26, 0, CTRL_WR(1, 4)
    S_FADD_R            R30, R30, R28, CTRL_WAIT(2, 6)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .swkf_h_lp, PRED_PT, CTRL_ALU(5)
.swkf_h_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FMUL_R            R32, R32, R30, CTRL_ALU(6)          ; q_r = A_r * H_r

    ; 2. Evaluate all 16 candidates in 4 pipelined batches of 4 (0 NVLink traffic!)
    S_MOV_I             R29, 0, CTRL_ALU(6)                 ; j_base = 0, 4, 8, 12
.swkf_j4lp:
    S_ISETP_U32_I       CMP_GE, P1, R29, 16, CTRL_YLD(13)
    S_BRA               .swkf_jred, PRED_P1, CTRL_ALU(5)

    S_LDG_E             R16, R34, 0,    CTRL_WR(0, 1)       ; B[step, j+0, r]
    S_LDG_E             R17, R34, 1024, CTRL_WR(0, 1)       ; B[step, j+1, r]
    S_LDG_E             R18, R34, 2048, CTRL_WR(1, 1)       ; B[step, j+2, r]
    S_LDG_E             R19, R34, 3072, CTRL_WR(1, 2)       ; B[step, j+3, r]

    S_FMUL_R            R16, R16, R32, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R32, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R32, CTRL_WAIT(2, 1)
    S_FMUL_R            R19, R19, R32, CTRL_ALU(6)

    Q19_WARP_SUM4_F32   R16, R20

    ; Lane 0 stores 4 warp partials -> SMEM[0x600 + ((j_base + 0..3)*8 + warp_id)*4]
    S_IMAD_I            R24, R29, 8, R38, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R37, 0, CTRL_YLD(13)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_STS               R24, (0x600 + 0),  R16, CTRL_RD(5, 1), PRED_P2
    S_STS               R24, (0x600 + 32), R17, CTRL_RD(5, 1), PRED_P2
    S_STS               R24, (0x600 + 64), R18, CTRL_RD(5, 1), PRED_P2
    S_STS               R24, (0x600 + 96), R19, CTRL_RD(5, 2), PRED_P2

    S_IMAD_WIDE_U32_I   R34, R33, 4096, R34, CTRL_WAIT(32, 1) ; +4 * 1024B
    S_IADD3_I           R29, R29, 4, RZ, CTRL_ALU(6)
    S_BRA               .swkf_j4lp, PRED_PT, CTRL_ALU(5)

.swkf_jred:
    S_BAR_SYNC          CTRL_ALU(6)

    ; 3. Warp 0 lanes 0..15 sum 8 warp partials + unary[step, j] -> 4-step argmax 16!
    S_ISETP_U32_I       CMP_GE, P1, R36, 32, CTRL_YLD(13)
    S_BRA               .swkf_stnxt, PRED_P1, CTRL_ALU(5)

    S_SHL_I             R28, R31, 6, CTRL_ALU(1)            ; step * 64B
    S_ISETP_U32_I       CMP_LT, P2, R37, 16, CTRL_YLD(13)
    S_MOV_I             R20, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_R             R21, R37, CTRL_ALU(1)
    S_SHL_I             R14, R37, 5, CTRL_ALU(1)            ; j * 32B
    S_IMAD_I            R15, R37, 4, R28, CTRL_ALU(6)       ; step*64 + j*4
    S_LDS_128           R24, R14, 0x600, CTRL_WR(0, 1), PRED_P2
    S_LDS_128           R8,  R14, 0x610, CTRL_WR(1, 1), PRED_P2
    S_LDS               R22, R15, 0x000, CTRL_WR(2, 2), PRED_P2

    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1), PRED_P2
    S_FADD_R            R26, R26, R27, CTRL_ALU(1), PRED_P2
    S_FADD_R            R8,  R8,  R9,  CTRL_WAIT(2, 1), PRED_P2
    S_FADD_R            R10, R10, R11, CTRL_ALU(6), PRED_P2
    S_FADD_R            R24, R24, R26, CTRL_ALU(1), PRED_P2
    S_FADD_R            R8,  R8,  R10, CTRL_ALU(6), PRED_P2
    S_FADD_R            R24, R24, R8,  CTRL_ALU(6), PRED_P2 ; bilinear_score[j]
    S_FADD_R            R20, R24, R22, CTRL_WAIT(4, 6), PRED_P2 ; total_score[j]

    Q19_WARP_ARGMAX     R20, R21, R24, R25, 4

    S_ISETP_U32_I       CMP_NE, P3, R37, 0, CTRL_YLD(13)
    S_BRA               .swkf_stnxt, PRED_P3, CTRL_ALU(5)
    S_IMAD_I            R15, R21, 4, R28, CTRL_ALU(6)
    S_LDS               R23, R15, 0x1c0, CTRL_WR(0, 4)      ; best_cid = cand[step, j*]
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)             ; out_verify_ids_va
    S_MOV_C0            R27, 0x164, CTRL_ALU(1)
    S_IADD3_I           R24, R31, 1, RZ, CTRL_WAIT(1, 6)    ; step + 1 (1..7)
    S_IMAD_WIDE_U32_I   R26, R24, 4, R26, CTRL_ALU(6)
    S_STS               RZ,  0x800, R23, CTRL_RD(5, 1)      ; pred = best_cid
    S_STG_E             R26, 0,     R23, CTRL_RD(5, 2)      ; verify_ids[step + 1] = best_cid

.swkf_stnxt:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R33, 1024, R40, CTRL_ALU(1)    ; next H row (+1024B)
    S_IADD3_I           R31, R31, 1, RZ, CTRL_ALU(6)
    S_BRA               .swkf_stlp, PRED_PT, CTRL_ALU(5)

.swkf_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; GROUP 4: --decode-raw (PATH D-2) COMPACT RAW GGUF BN=8 VOLTA HMMA.884 FAMILY
;   Covers 100% of ALL 400 Qwen3.8-27B target GEMMs (ALL 6 quant types!) directly
;   from raw GGUF bytes (8.858 GB/GPU vs 13.823 GB/GPU 4K+F16 = -4.965 GB/GPU!):
;     8.  k_gemv_bn8_hmma_q5k_raw_v2_sm70    (176 B/SB, 197 tensors, 4.731 GB/GPU)
;     9.  k_gemv_bn8_hmma_q6k_raw_v2_sm70    (210 B/SB, 128 tensors, 2.972 GB/GPU)
;    10.  k_gemv_bn8_hmma_q4k_raw_sm70       (144 B/SB,   9 tensors, 0.181 GB/GPU)
;    11.  k_gemv_bn8_hmma_q8_0_raw_sm70      (272 B/SB,  45 tensors, 0.518 GB/GPU)
;    12.  k_gemv_bn8_hmma_iq4_xs_raw_sm70    (136 B/SB,  18 tensors, 0.380 GB/GPU)
;    13.  k_gemv_bn8_hmma_iq4_nl_raw_sm70    (144 B/SB,   3 tensors, 0.075 GB/GPU)
;
;   100% IDENTICAL cbuf0 ABI to k_gemv_bn8_hmma_* in kernels_dflash2_sm70.asm:
;     c0[0x160] u64 out_va        ([B, ldY] f32/f16, OR [split_k, B, ldY] f32 if split_k>1)
;     c0[0x168] u64 w_va          (Raw GGUF [M, K] weights)
;     c0[0x170] u64 x_f16_va      ([B, K] row-major FP16)
;     c0[0x178] u64 state_va      ([+16]=B in 0..8; 0 -> c0[0x198]=B_imm)
;     c0[0x180] u32 M             (% 32 == 0)
;     c0[0x184] u32 K             (% 256 == 0)
;     c0[0x188] u32 ldY           (0 -> M)
;     c0[0x18c] u32 flag          (0=FP32 write, 1=FP32 acc Y+=out, 2=FP16 write)
;     c0[0x190] u32 split_k       (0 or 1 = direct write; >1 = write FP32 slice CTAID_Y)
;     c0[0x198] u32 B_imm         (fallback B in 1..8 when state_va == 0)
;
;   Launch: grid = (M / 32, split_k, 1), block = 128, regs = 64 (max <= R61),
;           smem = 0x5000 (Q5_K/Q6_K/Q4_K/Q8_0) or 0x5100 (IQ4_XS/IQ4_NL) -> 3 CTAs/SM!
; ============================================================================

; Shared BN=8 Raw Setup Macro (args: lbl_prefix, sb_bytes)
%macro Q19_BN8_RAW_SETUP 2
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; bm (0..M/32-1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)      ; sk (0..split_k-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    %assign _qz 0
    %rep 8
        S_MOV_I         _qz, F32_ZERO, CTRL_ALU(1)
        %assign _qz (_qz + 1)
    %endrep

    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2 ; B (bar 4)

    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(31, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    ; Clamp B <= 8 (guards 8-row HMMA tile if caller passes B > 8!)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)

    S_SHF_R_U32_I       R55, R12, 8, CTRL_ALU(1)            ; n_sb = K / 256
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .%1_nosk, PRED_P2, CTRL_ALU(5)

    ; Exact integer ceil(n_sb / split_k) -> [sb_start (R53), sb_end (R54))
    S_IADD3_R           R16, R55, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, -1, RZ, CTRL_ALU(6)
    S_I2F_S32           R17, R16, CTRL_ALU(6)
    S_I2F_S32           R18, R13, CTRL_ALU(6)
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
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)       ; sb_start
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)          ; sb_end
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)

.%1_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)

.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; X loader coords: tok = tid>>4 (0..7), c16 = tid&15 (0..15), P0 = (tok < B)
    S_SHF_R_U32_I       R17, R57, 4, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 15, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R20, R20, 1, CTRL_ALU(6)

    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)
    S_SHL_I             R22, R18, 4, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)       ; x_ptr

    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)      ; s_x_st0

    ; W base ptr (R40:41) at row (bm*32 + warp_id), sb_start; R46 = 4 * row_bytes
    S_SHF_R_U32_I       R47, R57, 5, CTRL_ALU(6)            ; warp_id (0..3)
    S_IMAD_I            R46, R55, %2, RZ, CTRL_ALU(1)       ; row_bytes = n_sb * sb_bytes
    S_IMAD_I            R17, R8, 32, R47, CTRL_ALU(6)
    S_IMAD_R            R17, R17, R55, R53, CTRL_ALU(6)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R17, %2, R40, CTRL_ALU(6)      ; w_sb_ptr
    S_SHL_I             R46, R46, 2, CTRL_ALU(6)            ; 4 * row_bytes

    ; HMMA 0-way LDS bases (R49..R52)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R20, R58, 12, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(6)
    S_IMAD_I            R22, R20, 2,  R21, CTRL_ALU(6)
    S_SHL_I             R49, R47, 10, CTRL_ALU(1)
    S_SHL_I             R50, R47, 12, CTRL_ALU(1)
    S_LOP3_I            R51, R21, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R52, R22, 7,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(1)
    S_IMAD_I            R50, R22, 128, R50, CTRL_ALU(6)
    S_IADD3_I           R50, R50, 0x1000, RZ, CTRL_ALU(6)
    S_MOV_I             R56, 1, CTRL_ALU(1)                 ; const 1
    S_MOV_I             R61, F32_ONE, CTRL_ALU(6)           ; 0x3f800000
%endmacro

; Shared X[0..B-1, sb*256..+255] FP16 load -> 0-way SMEM[0x0000..0x0FFF]
%macro Q19_BN8_RAW_LOAD_X 0
    S_LDG_E_128         R16, R42, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R20, R42, 16, CTRL_WR(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R20, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R21, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R22, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R23, 0, CTRL_ALU(6), PRED_NP0
    S_LOP3_I            R24, R48, 16, LOP3_XOR, CTRL_ALU(6)
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R24, 0, R20, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R42, R56, 512, R42, CTRL_WAIT(32, 6)
%endmacro

; Shared 4-warp K-reduction & output epilogue (100% identical ABI to TD_BN8_4W_KRED_EPILOGUE!)
%macro Q19_BN8_4W_KRED_EPILOGUE 1
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_SHF_R_U32_I       R10, R57, 5,  CTRL_ALU(1)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_SHL_I             R15, R10, 10, CTRL_ALU(1)
    S_SHL_I             R11, R11, 7,  CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 256, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 272, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)

    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2

    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)
    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(6)

    S_MOV_R             R29, R10, CTRL_ALU(1)
    S_MOV_I             R35, 0,   CTRL_ALU(6)

.%1_pass:
    S_ISETP_U32_I       CMP_GE, P2, R35, 2, CTRL_YLD(13)
    S_BRA               .%1_ep_done, PRED_P2, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P2, R29, R24, CTRL_YLD(13)
    S_BRA               .%1_pass_nxt, PRED_P2, CTRL_ALU(5)

    S_SHL_I             R27, R29, 7, CTRL_ALU(1)
    S_SHL_I             R28, R58, 2, CTRL_ALU(6)
    S_IADD3_R           R27, R27, R28, RZ, CTRL_ALU(6)
    S_LDS               R30, R27, 0x000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x400, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x800, CTRL_WR(1, 1)
    S_LDS               R33, R27, 0xc00, CTRL_WR(1, 2)
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 6)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GT, P4, R23, 1, CTRL_YLD(13)
    S_BRA               .%1_p_dir, PRED_NP4, CTRL_ALU(5)
    S_IMAD_R            R31, R24, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R31, R9,  R31, R26, CTRL_ALU(6)
    S_IMAD_R            R31, R29, R21, R31, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BRA               .%1_pass_nxt, PRED_PT, CTRL_ALU(5)

.%1_p_dir:
    S_IMAD_R            R31, R29, R21, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .%1_p_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BRA               .%1_pass_nxt, PRED_PT, CTRL_ALU(5)

.%1_p_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)

.%1_pass_nxt:
    S_IADD3_I           R29, R29, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R35, R35, 1, RZ, CTRL_ALU(6)
    S_BRA               .%1_pass, PRED_PT, CTRL_ALU(5)

.%1_ep_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

; Init 16-entry FP32 IQ4_NL LUT in SMEM[0x5000..0x503F] (uses P2, preserves P0!)
%macro Q19_INIT_IQ4_LUT 0
    ; Store 16-entry exact FP16 IQ4_NL LUT (-127.0h..+113.0h as u32 0x0000_fp16) in SMEM[0x5000..0x503F]
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_YLD(13)
    S_BRA               %%iq4_lut_done, PRED_NP2, CTRL_ALU(5)
    S_MOV_I             R20, 0x0000d7f0, CTRL_ALU(1) ; -127.0h
    S_MOV_I             R21, 0x0000d680, CTRL_ALU(1) ; -104.0h
    S_MOV_I             R22, 0x0000d530, CTRL_ALU(1) ; -83.0h
    S_MOV_I             R23, 0x0000d410, CTRL_ALU(6) ; -65.0h
    S_STS_128           RZ, 0x5000, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_MOV_I             R20, 0x0000d220, CTRL_ALU(1) ; -49.0h
    S_MOV_I             R21, 0x0000d060, CTRL_ALU(1) ; -35.0h
    S_MOV_I             R22, 0x0000cd80, CTRL_ALU(1) ; -22.0h
    S_MOV_I             R23, 0x0000c900, CTRL_ALU(6) ; -10.0h
    S_STS_128           RZ, 0x5010, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_MOV_I             R20, 0x00003c00, CTRL_ALU(1) ; 1.0h
    S_MOV_I             R21, 0x00004a80, CTRL_ALU(1) ; 13.0h
    S_MOV_I             R22, 0x00004e40, CTRL_ALU(1) ; 25.0h
    S_MOV_I             R23, 0x000050c0, CTRL_ALU(6) ; 38.0h
    S_STS_128           RZ, 0x5020, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_MOV_I             R20, 0x000052a0, CTRL_ALU(1) ; 53.0h
    S_MOV_I             R21, 0x00005450, CTRL_ALU(1) ; 69.0h
    S_MOV_I             R22, 0x00005590, CTRL_ALU(1) ; 89.0h
    S_MOV_I             R23, 0x00005710, CTRL_ALU(6) ; 113.0h
    S_STS_128           RZ, 0x5030, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
%%iq4_lut_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)                     ; SM70 ITS reconvergence before BAR.SYNC!
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; ----------------------------------------------------------------------------
; ----------------------------------------------------------------------------
; 8 & 10. k_gemv_bn8_hmma_q5k_raw_v2_sm70 (176 B/SB) & k_gemv_bn8_hmma_q4k_raw_sm70 (144 B/SB)
;    Q19-R2: 100% FP16x2 HFMA2 direct unpack (ZERO F2F! ZERO HADD2.F32! ZERO XU stalls!)
;            + 1x LDG.E.128.EF header + 2-row software-pipelined ping-pong prefetch
;            + incremental SMEM store ptrs (1 inst/row vs 12)!
; ----------------------------------------------------------------------------

; Unpack 1 row (8 weights/lane) from (%1..%4=hdr0..3, %5=qs4, %6=qh4) -> STS.64 [%7+%9] (lo) & [%8+%9] (hi)
; Clobbers %1..%4, %6, R26..R35, R39! Preserves P0, P2, P3, P4, R0..R7, R8:9, R22..25, R36..38, R40..R61!
; args: %1=h0, %2=h1, %3=h2, %4=h3, %5=qs4, %6=qh4, %7=st_lo, %8=st_hi, %9=st_off, %10=is_q5k
; 8-warp (block = 256 -> 4 CTAs/SM = 32 warps/SM = 2.0x occupancy!) Shared BN=8 Raw Setup
%macro Q19_BN8_RAW_SETUP_8W 2
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; bm (0..M/32-1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)      ; sk (0..split_k-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    %assign _qz 0
    %rep 8
        S_MOV_I         _qz, F32_ZERO, CTRL_ALU(1)
        %assign _qz (_qz + 1)
    %endrep

    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2 ; B (bar 4)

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
    S_I2F_S32           R17, R16, CTRL_ALU(6)
    S_I2F_S32           R18, R13, CTRL_ALU(6)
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
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)       ; sb_start
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)          ; sb_end
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)

.%1_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)

.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; X loader (256 threads = 1x LDG.E.128/thread!): tok = tid>>5 (0..7), c32 = tid&31 (0..31)
    S_SHF_R_U32_I       R17, R57, 5,  CTRL_ALU(1)           ; tok (0..7) == warp_id!
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6) ; c32 (0..31)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)   ; P0 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3,  CTRL_ALU(1)           ; chunk64_x (0..3)
    S_LOP3_I            R20, R18, 7,  LOP3_AND, CTRL_ALU(6) ; c8_x (0..7)

    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)            ; sb_start * 256
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)            ; c32 * 8
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)     ; tok * K + sb*256 + c32*8
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)       ; x_ptr

    ; s_x_st (R48) = chunk64_x*1024 + tok*128 + ((c8_x ^ tok) << 4)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)      ; s_x_st

    ; W base ptr (R40:41) at row (bm*32 + warp_id), sb_start; R46 = 8 * row_bytes!
    S_MOV_R             R47, R17, CTRL_ALU(1)               ; warp_id (0..7)
    S_IMAD_I            R46, R55, %2, RZ, CTRL_ALU(6)       ; row_bytes = n_sb * sb_bytes
    S_IMAD_I            R17, R8, 32, R47, CTRL_ALU(6)       ; bm*32 + warp_id
    S_IMAD_R            R17, R17, R55, R53, CTRL_ALU(6)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R17, %2, R40, CTRL_ALU(6)      ; w_sb_ptr
    S_SHL_I             R46, R46, 3, CTRL_ALU(6)            ; 8 * row_bytes!

    ; HMMA_K32 0-way LDS bases (R49..R52): chunk64 = warp_id>>1 (0..3), half32 = (warp_id&1)<<2 (0 or 4)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R20, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R47, 1,  CTRL_ALU(1)           ; chunk64 (0..3)
    S_LOP3_I            R24, R47, 1,  LOP3_AND, CTRL_ALU(6) ; half32 (0..1)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(1)      ; x_row (0..7)
    S_SHL_I             R24, R24, 2,  CTRL_ALU(6)           ; h4 (0 or 4)
    S_IMAD_I            R22, R20, 2,  R21, CTRL_ALU(6)      ; w_row (0..31)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)           ; chunk64 * 1024
    S_SHL_I             R50, R23, 12, CTRL_ALU(1)           ; chunk64 * 4096
    S_LOP3_I            R51, R21, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R52, R22, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R51, R51, R24, LOP3_XOR, CTRL_ALU(1) ; (x_row & 7) ^ h4
    S_LOP3_R            R52, R52, R24, LOP3_XOR, CTRL_ALU(1) ; (w_row & 7) ^ h4
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(1)
    S_IMAD_I            R50, R22, 128, R50, CTRL_ALU(6)
    S_IADD3_I           R50, R50, 0x1000, RZ, CTRL_ALU(6)
    S_MOV_I             R56, 1, CTRL_ALU(1)
    S_MOV_I             R61, F32_ONE, CTRL_ALU(6)
%endmacro

; 8-warp K-reduction & output epilogue (256 threads = exact 8x32 output elements, 0 loop!)
%macro Q19_BN8_8W_KRED_EPILOGUE 1
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_SHF_R_U32_I       R10, R57, 5,  CTRL_ALU(1)           ; warp_id (0..7)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_SHL_I             R15, R10, 10, CTRL_ALU(1)           ; warp_id * 1024 (0..7168)
    S_SHL_I             R11, R11, 7,  CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 256, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 272, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)

    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2

    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)

    ; tok = R10 (0..7), m_l = R58 (0..31); if tok >= B exit!
    S_ISETP_U32_R       CMP_GE, P2, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(1)       ; global m = bm*32 + m_l
    S_SHL_I             R27, R57, 2, CTRL_ALU(6)            ; tok*128 + m_l*4 == tid*4!
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x0400, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x0800, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x0c00, CTRL_WR(0, 1)
    S_LDS               R34, R27, 0x1000, CTRL_WR(1, 1)
    S_LDS               R35, R27, 0x1400, CTRL_WR(1, 1)
    S_LDS               R38, R27, 0x1800, CTRL_WR(1, 1)
    S_LDS               R39, R27, 0x1c00, CTRL_WR(1, 2)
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

%macro Q19_RAW_Q45K_UNPACK_ROW 10
    ; 47-inst (Q5_K) / 35-inst (Q4_K) PRMT-packed 100% FP16x2 unpack (ZERO F2F, ZERO HADD2.F32!)
    ; Invariants: R47=R_prmt (0x4140 or 0x4342), R55=0x64006400, R61=0x3c003c00,
    ;             R39=R_sh_lo (9,7,5,3), R45=R_sh_hi (8,6,4,2), P4=(chunk64>=2).
    ; Clobbers: %1..%4, R26..R35. Preserves: R36..R61.
    S_PRMT_I            R26, %2,  0x4140, RZ, CTRL_ALU(1), PRED_NP3 ; {s0,s1} u16x2
    S_PRMT_I            R26, %2,  0x4342, RZ, CTRL_ALU(1), PRED_P3  ; {s2,s3} u16x2
    S_PRMT_I            R27, %3,  0x4140, RZ, CTRL_ALU(1), PRED_NP3 ; {m0,m1} u16x2
    S_PRMT_I            R27, %3,  0x4342, RZ, CTRL_ALU(1), PRED_P3  ; {m2,m3} u16x2
    S_PRMT_I            R28, %4,  0x4140, RZ, CTRL_ALU(1), PRED_NP3 ; {s8,s9} u16x2
    S_PRMT_I            R28, %4,  0x4342, RZ, CTRL_ALU(1), PRED_P3  ; {s10,s11} u16x2
    S_PRMT_I            R30, %1,  0x1010, RZ, CTRL_ALU(1)   ; d_h2 (ready for FP16 at t+6)
    S_PRMT_I            R31, %1,  0x3232, RZ, CTRL_ALU(1)   ; dmin_h2 (ready for FP16 at t+6)
%if %10 == 1
    S_MOV_I             %1,  0x50005000, CTRL_ALU(1)        ; {32.0h, 32.0h}
%else
    S_MOV_I             %1,  0x4c004c00, CTRL_ALU(1)        ; {16.0h, 16.0h}
%endif
    S_SHF_R_U32_I       %2,  R26, 2, CTRL_ALU(1)            ; hi2_sc
    S_SHF_R_U32_I       %3,  R27, 2, CTRL_ALU(1)            ; hi2_m
    S_SHF_R_U32_I       R29, R28, 4, CTRL_ALU(1)            ; lo4_m
    S_LOP3_3I           R28, R28, 0x000f000f, R55, LOP3_AB_OR_C, CTRL_ALU(1) ; lo4_sc|0x6400
    S_MOV_I             %4,  0xe400e400, CTRL_ALU(1)        ; {-1024.0h, -1024.0h}
    S_HMUL2_R           R30, R30, %1, CTRL_ALU(1)           ; dK_h2 (R30>=8c, %1>=6c!)
    S_LOP3_3I           R29, R29, 0x000f000f, R55, LOP3_AB_OR_C, CTRL_ALU(1) ; lo4_m|0x6400
    S_LOP3_3I           R26, R26, 0x003f003f, R55, LOP3_AB_OR_C, CTRL_ALU(1), PRED_NP4
    S_LOP3_3I           R26, %2,  0x00300030, R28, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_PRMT_I            %1,  %5,  0x4140, RZ, CTRL_ALU(1)   ; qs01 = {b0, b1} u16x2
    S_LOP3_3I           R27, R27, 0x003f003f, R55, LOP3_AB_OR_C, CTRL_ALU(1), PRED_NP4
    S_LOP3_3I           R27, %3,  0x00300030, R29, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_PRMT_I            %2,  %5,  0x4342, RZ, CTRL_ALU(1)   ; qs23 = {b2, b3} u16x2
%if %10 == 1
    S_PRMT_I            %3,  %6,  0x4140, RZ, CTRL_ALU(1)   ; qh01 = {h0, h1} u16x2
    S_HADD2_R           R26, R26, %4, CTRL_ALU(1)           ; sc_h = {sc_lo, sc_hi} (R26>=6c, %4>=10c!)
    S_PRMT_I            R28, %6,  0x4342, RZ, CTRL_ALU(2)   ; qh23 = {h2, h3} u16x2
    S_HADD2_R           R27, R27, %4, CTRL_ALU(1)           ; m_h  = {m_lo,  m_hi}  (R27>=6c, %4>=13c!)
    ; Wait prev STS bar 5 (mask 32) BEFORE writing R32..R35!
    S_SHF_R_U32_2R      R32, RZ, 27, %1, CTRL_WAIT(32, 1)   ; qs01 << 5
    S_SHF_R_U32_2R      R33, RZ, 27, %2, CTRL_ALU(1)        ; qs23 << 5
    S_SHF_R_U32_2R      R34, RZ, 31, %1, CTRL_ALU(1)        ; qs01 << 1
    S_SHF_R_U32_2R      R35, RZ, 31, %2, CTRL_ALU(1)        ; qs23 << 1
    S_SHF_L_U32_R       %1,  %3, R47, RZ, CTRL_ALU(1)       ; qh01 << sh_lo (bit 2c -> 9/25)
    S_HMUL2_R           R26, R26, R30, CTRL_ALU(1)          ; sc32_h2 (R26>=9c, R30>=18c!)
    S_SHF_L_U32_R       %2,  R28, R47, RZ, CTRL_ALU(1)      ; qh23 << sh_lo
    S_SHF_L_U32_R       %3,  %3,  R45, RZ, CTRL_ALU(1)      ; qh01 << sh_hi (bit 2c+1 -> 9/25)
    S_SHF_L_U32_R       %4,  R28, R45, RZ, CTRL_ALU(1)      ; qh23 << sh_hi
    S_LOP3_3I           R32, R32, 0x01e001e0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x01e001e0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x01e001e0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R35, 0x01e001e0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R32, %1,  0x02000200, R32, LOP3_AB_OR_C, CTRL_ALU(1)
    S_HFMA2_R           R27, R27, R31, R26, CTRL_ALU(1)     ; pos_bias = m_h*dmin + sc32 (R26>=9c!)
    S_LOP3_3I           R33, %2,  0x02000200, R33, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, %3,  0x02000200, R34, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, %4,  0x02000200, R35, LOP3_AB_OR_C, CTRL_ALU(1)
    S_PRMT_I            R28, R26, 0x3232, RZ, CTRL_ALU(1)   ; sc_hi_h2 (R26>=13c!)
    S_PRMT_I            R26, R26, 0x1010, RZ, CTRL_ALU(4)   ; sc_lo_h2
    S_PRMT_I            R29, R27, 0x3232, RZ, CTRL_ALU(1)   ; pb_hi_h2 (R27>=9c!)
    S_PRMT_I            R27, R27, 0x1010, RZ, CTRL_ALU(6)   ; pb_lo_h2 (>=6c INT->FP16!)
    S_HFMA2_NEGC_R      R32, R32, R26, R27, CTRL_ALU(1)     ; w0,w1
    S_HFMA2_NEGC_R      R33, R33, R26, R27, CTRL_ALU(1)     ; w2,w3
    S_HFMA2_NEGC_R      R34, R34, R28, R29, CTRL_ALU(1)     ; w4,w5
    S_HFMA2_NEGC_R      R35, R35, R28, R29, CTRL_ALU(9)     ; w6,w7 (>=9c -> R32..R35 ready!)
    S_STS_64            %7,  %9,  R32, CTRL_RD(5, 1)
    S_STS_64            %8,  %9,  R34, CTRL_RD(5, 2)
%else
    ; Q4_K (no qh4!): 35 instructions total!
    S_NOP               CTRL_ALU(1)                         ; R26 >= 6c before HADD2
    S_HADD2_R           R26, R26, %4, CTRL_ALU(3)           ; sc_h (R26>=6c, %4>=10c!)
    S_HADD2_R           R27, R27, %4, CTRL_ALU(1)           ; m_h  (R27>=6c, %4>=13c!)
    S_SHF_R_U32_2R      R32, RZ, 26, %1, CTRL_WAIT(32, 1)   ; qs01 << 6
    S_SHF_R_U32_2R      R33, RZ, 26, %2, CTRL_ALU(1)        ; qs23 << 6
    S_SHF_R_U32_2R      R34, RZ, 30, %1, CTRL_ALU(1)        ; qs01 << 2
    S_SHF_R_U32_2R      R35, RZ, 30, %2, CTRL_ALU(2)        ; qs23 << 2 (R26 now >=9c!)
    S_HMUL2_R           R26, R26, R30, CTRL_ALU(1)          ; sc16_h2
    S_LOP3_3I           R32, R32, 0x03c003c0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x03c003c0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x03c003c0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R35, 0x03c003c0, R61, LOP3_AB_OR_C, CTRL_ALU(5) ; R26 now >=9c!
    S_HFMA2_R           R27, R27, R31, R26, CTRL_ALU(1)     ; pos_bias = m_h*dmin + sc16
    S_PRMT_I            R28, R26, 0x3232, RZ, CTRL_ALU(1)   ; sc_hi_h2
    S_PRMT_I            R26, R26, 0x1010, RZ, CTRL_ALU(7)   ; sc_lo_h2 (R27 now >=9c!)
    S_PRMT_I            R29, R27, 0x3232, RZ, CTRL_ALU(1)   ; pb_hi_h2
    S_PRMT_I            R27, R27, 0x1010, RZ, CTRL_ALU(6)   ; pb_lo_h2 (>=6c INT->FP16!)
    S_HFMA2_NEGC_R      R32, R32, R26, R27, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R33, R33, R26, R27, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R34, R34, R28, R29, CTRL_ALU(1)
    S_HFMA2_NEGC_R      R35, R35, R28, R29, CTRL_ALU(9)
    S_STS_64            %7,  %9,  R32, CTRL_RD(5, 1)
    S_STS_64            %8,  %9,  R34, CTRL_RD(5, 2)
%endif
%endmacro

%macro Q19_DEFINE_BN8_RAW_Q45K 4
align 256
%1:
    Q19_BN8_RAW_SETUP_8W %2, %3
    S_MOV_I             R61, 0x3c003c00, CTRL_ALU(1)        ; {1.0h, 1.0h}
    S_MOV_I             R55, 0x64006400, CTRL_ALU(1)        ; {1024.0h, 1024.0h}
    S_SHF_R_U32_I       R44, R58, 3, CTRL_ALU(1)            ; chunk64 (0..3)
    S_LOP3_I            R26, R58, 7, LOP3_AND, CTRL_ALU(6)  ; j (0..7)
    S_SHL_I             R26, R26, 2, CTRL_ALU(4)            ; j4 (0,4..28)

    ; Precompute invariant P3=(chunk64&1), P4=(chunk64>=2), s_w_st0 (R59), s_w_st1 (R60)!
    ; Notice (warp_id + 8*k) & 7 == warp_id -> ALL 4 rows share the EXACT same swizzle (+0/+1024/+2048/+3072)!
    S_LOP3_I            R27, R44, 1, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P4, R44, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R26, 3, CTRL_ALU(1)            ; j4 >> 3
    S_LOP3_I            R32, R26, 4, LOP3_AND, CTRL_ALU(1)  ; j4 & 4
    S_LOP3_I            R33, R47, 7, LOP3_AND, CTRL_ALU(4)  ; warp_id & 7
    S_ISETP_U32_I       CMP_NE, P3, R27, 0, CTRL_ALU(1)
    S_LOP3_R            R31, R31, R33, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R32, R32, 1,  CTRL_ALU(1)
    S_SHL_I             R33, R44, 12, CTRL_ALU(6)           ; chunk64 * 4096
    S_SHL_I             R31, R31, 4,  CTRL_ALU(1)
    S_IMAD_I            R33, R47, 128, R33, CTRL_ALU(6)
    S_IADD3_R           R59, R33, R31, RZ, CTRL_ALU(6)
    S_IADD3_R           R59, R59, R32, RZ, CTRL_ALU(6)
    S_IADD3_I           R59, R59, 0x1000, RZ, CTRL_ALU(6)
    S_LOP3_I            R60, R59, 64, LOP3_XOR, CTRL_ALU(1) ; s_w_st1

    ; R47 (warp_id) dead -> reuse R47=R_sh_lo (9-2*c), R45=R_sh_hi (8-2*c), R44=qs_off!
    S_MOV_I             R28, 9, CTRL_ALU(1)
    S_MOV_I             R29, 8, CTRL_ALU(6)
    S_IMAD_I            R47, R44, -2, R28, CTRL_ALU(1)      ; R_sh_lo = 9 - 2*chunk64
    S_IMAD_I            R45, R44, -2, R29, CTRL_ALU(1)      ; R_sh_hi = 8 - 2*chunk64
    S_IMAD_I            R44, R44, 32, R26, CTRL_ALU(6)
%if %4 == 1
    S_IADD3_I           R44, R44, 48, RZ, CTRL_ALU(6)       ; qs_off = chunk64*32 + j4 + 48
%else
    S_IADD3_I           R44, R44, 16, RZ, CTRL_ALU(6)       ; qs_off = chunk64*32 + j4 + 16
%endif

    ; Early exit if empty split
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .%2_ep, PRED_P2, CTRL_ALU(5)

    ; --- Prologue: prefetch SB 0 Row 0 -> Buffer A (bar 3) AND SB 0 X -> R16..R19 (bar 4)! ---
    S_MOV_R             R8,  R40, CTRL_ALU(1)
    S_MOV_R             R9,  R41, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R44, 1, R40, CTRL_ALU(1)       ; qs_ptr (R36:R37)
%if %4 == 1
    S_LOP3_I            R38, R58, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R38, R38, 2, CTRL_ALU(6)
    S_IADD3_I           R38, R38, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R38, 1, R40, CTRL_ALU(6)       ; qh_ptr (R38:R39)
%else
    S_NOP               CTRL_ALU(5)
%endif
    S_LDG_E_128_EF      R12, R8,  0, CTRL_WR(3, 1)          ; SB 0 Row 0 -> Buffer A (bar 3)
    S_LDG_E_EF          R10, R36, 0, CTRL_WR(3, 1)
%if %4 == 1
    S_LDG_E_EF          R11, R38, 0, CTRL_WR(3, 1)
%endif
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0 ; SB 0 X (1x LDG.128/thread, bar 4!)

.%2_klp:
    ; Store X (already in flight on bar 4!) -> SMEM[0x0000..0x0FFF] while Row 0 finishes on bar 3!
    S_NOP               CTRL_WAIT(16, 1)                    ; wait X bar 4
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2)
    ; Wait BOTH X STS (bar 5=32) AND SB Row 0 (bar 3=8) -> mask 40!
    S_IMAD_WIDE_U32_I   R42, R56, 512, R42, CTRL_WAIT(40, 1)

    ; === Row 0 (Buffer A ready!) -> advance ptrs -> prefetch Row 1 (Buffer B, bar 1) -> unpack Row 0 (+0) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R36, CTRL_ALU(1)
%if %4 == 1
    S_IMAD_WIDE_U32_R   R24, R56, R46, R38, CTRL_ALU(6)
%else
    S_NOP               CTRL_ALU(5)
%endif
    S_LDG_E_128_EF      R16, R8,  0, CTRL_WR(1, 1)          ; Row 1 -> Buffer B (bar 1)
    S_LDG_E_EF          R20, R22, 0, CTRL_WR(1, 1)
%if %4 == 1
    S_LDG_E_EF          R21, R24, 0, CTRL_WR(1, 2)
%endif
    Q19_RAW_Q45K_UNPACK_ROW R12, R13, R14, R15, R10, R11, R59, R60, 0, %4

    ; === Row 1 (Wait bar 1) -> advance ptrs -> prefetch Row 2 (Buffer A, bar 3) -> unpack Row 1 (+1024) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(1)
%if %4 == 1
    S_IMAD_WIDE_U32_R   R24, R56, R46, R24, CTRL_ALU(6)
%else
    S_NOP               CTRL_ALU(5)
%endif
    S_LDG_E_128_EF      R12, R8,  0, CTRL_WR(3, 1)          ; Row 2 -> Buffer A (bar 3)
    S_LDG_E_EF          R10, R22, 0, CTRL_WR(3, 1)
%if %4 == 1
    S_LDG_E_EF          R11, R24, 0, CTRL_WR(3, 2)
%endif
    Q19_RAW_Q45K_UNPACK_ROW R16, R17, R18, R19, R20, R21, R59, R60, 1024, %4

    ; === Row 2 (Wait bar 3) -> advance ptrs -> prefetch Row 3 (Buffer B, bar 1) -> unpack Row 2 (+2048) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(1)
%if %4 == 1
    S_IMAD_WIDE_U32_R   R24, R56, R46, R24, CTRL_ALU(6)
%else
    S_NOP               CTRL_ALU(5)
%endif
    S_LDG_E_128_EF      R16, R8,  0, CTRL_WR(1, 1)          ; Row 3 -> Buffer B (bar 1)
    S_LDG_E_EF          R20, R22, 0, CTRL_WR(1, 1)
%if %4 == 1
    S_LDG_E_EF          R21, R24, 0, CTRL_WR(1, 2)
%endif
    Q19_RAW_Q45K_UNPACK_ROW R12, R13, R14, R15, R10, R11, R59, R60, 2048, %4

    ; === Row 3 (Wait bar 1) -> advance SB & prefetch NEXT SB Row 0 (bar 3) BEFORE Row 3 unpack + HMMA! ===
    S_IMAD_WIDE_U32_I   R40, R56, %3, R40, CTRL_WAIT(2, 1)
    S_IADD3_I           R53, R53, 1,  RZ,  CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_MOV_R             R8,  R40, CTRL_ALU(1)
    S_MOV_R             R9,  R41, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R44, 1, R40, CTRL_ALU(1)       ; next qs_ptr (preserved across Row 3 + HMMA!)
%if %4 == 1
    S_LOP3_I            R38, R58, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R38, R38, 2, CTRL_ALU(6)
    S_IADD3_I           R38, R38, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R38, 1, R40, CTRL_ALU(6)       ; next qh_ptr (preserved across Row 3 + HMMA!)
%else
    S_NOP               CTRL_ALU(9)
%endif
    S_LDG_E_128_EF      R12, R8,  0, CTRL_WR(3, 1), PRED_P6 ; NEXT SB Row 0 -> Buffer A (bar 3!)
    S_LDG_E_EF          R10, R36, 0, CTRL_WR(3, 1), PRED_P6
%if %4 == 1
    S_LDG_E_EF          R11, R38, 0, CTRL_WR(3, 1), PRED_P6
%endif
    Q19_RAW_Q45K_UNPACK_ROW R16, R17, R18, R19, R20, R21, R59, R60, 3072, %4

    ; === 8-warp HMMA_K32 (4 steps, DB LDS, overlaps NEXT SB Row 0 on bar 3!) ===
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q19_BN8_HMMA_K32
    S_BAR_SYNC          CTRL_WAIT(2, 6)

    S_BRA               .%2_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0 ; NEXT SB X (bar 4!)
    S_BRA               .%2_klp, PRED_PT, CTRL_ALU(5)

.%2_ep:
    S_NOP               CTRL_WAIT(8, 1)
    Q19_BN8_8W_KRED_EPILOGUE %2
%endmacro

Q19_DEFINE_BN8_RAW_Q45K k_gemv_bn8_hmma_q5k_raw_v2_sm70, q5v2, 176, 1
Q19_DEFINE_BN8_RAW_Q45K k_gemv_bn8_hmma_q4k_raw_sm70,    q4rw, 144, 0

; ----------------------------------------------------------------------------
; 9. k_gemv_bn8_hmma_q6k_raw_v2_sm70 (210 B/SB, 8-warp block=256 -> 32 warps/SM!)
;    48-inst 100% FP16x2 (HFMA2, ZERO F2F, ZERO I2F) + 4-row unrolled ping-pong
;    + SB-to-SB Row-0 overlap + Q19_BN8_HMMA_K32!
; ----------------------------------------------------------------------------
%macro Q19_RAW_Q6K_UNPACK_ROW 9
    ; Inputs: %1=d_f16, %2=ql0, %3=ql1, %4=qh0, %5..%8=sc0..sc3 (s8), %9=st_off (0/1024/2048/3072)
    ; Invariants: R55=0x64806480, R59=s_w_st0, R60=s_w_st1, R61=0x3c003c00
    ; Clobbers ONLY %1..%8 and R28..R35!
    S_PRMT_I            %5,  %5,  0x0400, %6, CTRL_ALU(1)   ; {sc0[7:0], sc1[7:0]} in bytes 0,2
    S_PRMT_I            %7,  %7,  0x0400, %8, CTRL_ALU(1)   ; {sc2[7:0], sc3[7:0]} in bytes 0,2
    S_PRMT_I            %1,  %1,  0x1010, RZ, CTRL_ALU(1)   ; d_h2
    S_MOV_I             %6,  0x54005400, CTRL_ALU(1)        ; {64.0h, 64.0h}
    S_LOP3_I            %5,  %5,  0x00ff00ff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %7,  %7,  0x00ff00ff, LOP3_AND, CTRL_ALU(1)
    S_PRMT_I            %2,  %2,  0x4140, RZ, CTRL_ALU(1)   ; ql0_p = {b0, b1} u16x2
    S_PRMT_I            %3,  %3,  0x4140, RZ, CTRL_ALU(1)   ; ql1_p = {b2, b3} u16x2
    S_LOP3_R            %5,  %5,  R55, LOP3_XOR, CTRL_ALU(1) ; {1152.0h+sc0, 1152.0h+sc1}
    S_LOP3_R            %7,  %7,  R55, LOP3_XOR, CTRL_ALU(1) ; {1152.0h+sc2, 1152.0h+sc3}
    S_HMUL2_R           %1,  %1,  %6, CTRL_ALU(1)           ; d64_h2 (%1>=8c, %6>=7c!)
    S_PRMT_I            %4,  %4,  0x4140, RZ, CTRL_ALU(1)   ; qh0_p = {h0, h1} u16x2
    S_MOV_I             %8,  0xe480e480, CTRL_ALU(1)        ; {-1152.0h, -1152.0h}
    S_MOV_I             %6,  0xbe00be00, CTRL_ALU(1)        ; {-1.5h, -1.5h}
    ; Wait prev STS bar 5 (mask 32) BEFORE writing R32..R35!
    S_SHF_R_U32_2R      R32, RZ, 28, %2, CTRL_WAIT(32, 1)   ; ql0_p << 4
    S_SHF_R_U32_2R      R33, RZ, 28, %3, CTRL_ALU(1)        ; ql1_p << 4
    S_SHF_R_U32_2R      R28, RZ, 24, %4, CTRL_ALU(1)        ; qh0_p << 8
    S_SHF_R_U32_2R      R29, RZ, 26, %4, CTRL_ALU(1)        ; qh0_p << 6
    S_HADD2_R           %5,  %5,  %8, CTRL_ALU(1)           ; {sc0_h, sc1_h} (%5>=10c, %8>=6c!)
    S_HADD2_R           %7,  %7,  %8, CTRL_ALU(1)           ; {sc2_h, sc3_h} (%7>=10c, %8>=7c!)
    S_SHF_R_U32_2R      R30, RZ, 28, %4, CTRL_ALU(1)        ; qh0_p << 4
    S_SHF_R_U32_2R      R31, RZ, 30, %4, CTRL_ALU(1)        ; qh0_p << 2
    S_LOP3_3I           R32, R32, 0x00f000f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x00f000f0, R61, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, %2,  0x00f000f0, R61, LOP3_AB_OR_C, CTRL_ALU(1) ; ql0_hi (0 shift!)
    S_LOP3_3I           R35, %3,  0x00f000f0, R61, LOP3_AB_OR_C, CTRL_ALU(1) ; ql1_hi (0 shift!)
    S_LOP3_3I           R32, R28, 0x03000300, R32, LOP3_AB_OR_C, CTRL_ALU(1)
    S_HMUL2_R           %5,  %5,  %1, CTRL_ALU(1)           ; {sc64_0, sc64_1} (%5>=9c, %1>=17c!)
    S_HMUL2_R           %7,  %7,  %1, CTRL_ALU(1)           ; {sc64_2, sc64_3} (%7>=9c!)
    S_LOP3_3I           R33, R29, 0x03000300, R33, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R30, 0x03000300, R34, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R31, 0x03000300, R35, LOP3_AB_OR_C, CTRL_ALU(5) ; %5>=9c!
    S_HMUL2_R           %2,  %5,  %6, CTRL_ALU(1)           ; {b0, b1} = -1.5 * sc64_01
    S_HMUL2_R           %3,  %7,  %6, CTRL_ALU(1)           ; {b2, b3} = -1.5 * sc64_23
    S_PRMT_I            R28, %5,  0x1010, RZ, CTRL_ALU(1)   ; sc64_0_h2
    S_PRMT_I            R29, %5,  0x3232, RZ, CTRL_ALU(1)   ; sc64_1_h2
    S_PRMT_I            R30, %7,  0x1010, RZ, CTRL_ALU(1)   ; sc64_2_h2
    S_PRMT_I            R31, %7,  0x3232, RZ, CTRL_ALU(4)   ; sc64_3_h2 (%2>=9c!)
    S_PRMT_I            %4,  %2,  0x1010, RZ, CTRL_ALU(1)   ; b0_h2
    S_PRMT_I            %2,  %2,  0x3232, RZ, CTRL_ALU(1)   ; b1_h2
    S_PRMT_I            %6,  %3,  0x1010, RZ, CTRL_ALU(1)   ; b2_h2
    S_PRMT_I            %3,  %3,  0x3232, RZ, CTRL_ALU(6)   ; b3_h2 (>=6c INT->FP16!)
    S_HFMA2_R           R32, R32, R28, %4, CTRL_ALU(1)      ; ql0_lo
    S_HFMA2_R           R33, R33, R29, %2, CTRL_ALU(1)      ; ql1_lo
    S_HFMA2_R           R34, R34, R30, %6, CTRL_ALU(1)      ; ql0_hi
    S_HFMA2_R           R35, R35, R31, %3, CTRL_ALU(9)      ; ql1_hi (>=9c -> R32..R35 ready!)
    S_STS               R59, (%9),          R32, CTRL_RD(5, 1)
    S_STS               R60, (%9),          R33, CTRL_RD(5, 1)
    S_STS               R59, (0x1000 + %9), R34, CTRL_RD(5, 1)
    S_STS               R60, (0x1000 + %9), R35, CTRL_RD(5, 2)
%endmacro

align 256
k_gemv_bn8_hmma_q6k_raw_v2_sm70:
    Q19_BN8_RAW_SETUP_8W q6v2, 210
    S_MOV_I             R61, 0x3c003c00, CTRL_ALU(1)        ; {1.0h, 1.0h}
    S_MOV_I             R55, 0x64806480, CTRL_ALU(1)        ; 1152.0h XOR/OR mask
    S_SHF_R_U32_I       R26, R58, 4, CTRL_ALU(1)            ; h (0..1)
    S_LOP3_I            R27, R58, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R27, R27, 1, CTRL_ALU(6)            ; j2 (0,2..30)

    ; Precompute s_w_st0 (R59) & s_w_st1 (R60 = R59 ^ 64) for warp_id (R47)
    S_SHF_R_U32_I       R28, R27, 3, CTRL_ALU(1)            ; j2 >> 3
    S_LOP3_I            R29, R27, 7, LOP3_AND, CTRL_ALU(1)  ; j2 & 7
    S_LOP3_I            R30, R47, 7, LOP3_AND, CTRL_ALU(6)  ; warp_id & 7
    S_LOP3_R            R28, R28, R30, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R29, R29, 1,  CTRL_ALU(1)
    S_SHL_I             R30, R26, 13, CTRL_ALU(6)           ; h * 8192
    S_SHL_I             R28, R28, 4,  CTRL_ALU(1)
    S_IMAD_I            R30, R47, 128, R30, CTRL_ALU(6)
    S_IADD3_R           R59, R30, R28, RZ, CTRL_ALU(6)
    S_IADD3_R           R59, R59, R29, RZ, CTRL_ALU(6)
    S_IADD3_I           R59, R59, 0x1000, RZ, CTRL_ALU(6)
    S_LOP3_I            R60, R59, 64, LOP3_XOR, CTRL_ALU(1)

    ; Invariant offsets: R44=ql_off (h*64+j2), R45=qh_off (h*32+j2+128), R47=sc_off (h*8+(j2>>4)+192)
    S_IMAD_I            R44, R26, 64, R27, CTRL_ALU(1)      ; ql_off
    S_IMAD_I            R45, R26, 32, R27, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R27, 4, CTRL_ALU(6)            ; is = j2 >> 4
    S_IADD3_I           R45, R45, 128, RZ, CTRL_ALU(1)      ; qh_off
    S_IMAD_I            R47, R26, 8, R31, CTRL_ALU(6)
    S_IADD3_I           R47, R47, 192, RZ, CTRL_ALU(6)      ; sc_off

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q6v2_ep, PRED_P2, CTRL_ALU(5)

    ; --- Prologue: prefetch SB 0 Row 0 (d, ql0, ql1, qh0 -> R10..R13 bar 3; X -> R16..R19 bar 4) ---
    S_MOV_R             R8,  R40, CTRL_ALU(1)
    S_MOV_R             R9,  R41, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R44, 1, R40, CTRL_ALU(1)       ; ql_ptr (R36:R37)
    S_IMAD_WIDE_U32_I   R38, R45, 1, R40, CTRL_ALU(6)       ; qh_ptr (R38:R39)
    S_LDG_E_U16_EF      R10, R8,  208, CTRL_WR(3, 1)        ; d_f16 (also brings sc0..3 line into L1!)
    S_LDG_E_U16_EF      R11, R36, 0,   CTRL_WR(3, 1)        ; ql0
    S_LDG_E_U16_EF      R12, R36, 32,  CTRL_WR(3, 1)        ; ql1
    S_LDG_E_U16_EF      R13, R38, 0,   CTRL_WR(3, 1)        ; qh0
    S_LDG_E_128         R16, R42, 0,   CTRL_WR(4, 2), PRED_P0 ; X (bar 4)

.q6v2_klp:
    ; Store X (bar 4) -> SMEM[0x0000..0x0FFF]
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2)
    ; Wait BOTH X STS (bar 5=32) AND SB Row 0 d/ql/qh (bar 3=8) -> mask 40!
    S_IMAD_WIDE_U32_I   R42, R56, 512, R42, CTRL_WAIT(40, 1)

    ; Move ql_ptr/qh_ptr -> R22:23 / R24:25, compute sc_ptr -> R36:37, issue Row 0 sc0..sc3 (L1 hit, bar 0!)
    S_MOV_R             R22, R36, CTRL_ALU(1)               ; ql_ptr
    S_MOV_R             R23, R37, CTRL_ALU(1)
    S_MOV_R             R24, R38, CTRL_ALU(1)               ; qh_ptr
    S_MOV_R             R25, R39, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R47, 1, R8, CTRL_ALU(6)        ; sc_ptr (R36:R37)
    S_LDG_E_S8_EF       R14, R36, 0, CTRL_WR(0, 1)          ; Row 0 sc0 (L1 hit!)
    S_LDG_E_S8_EF       R15, R36, 2, CTRL_WR(0, 1)          ; Row 0 sc1
    S_LDG_E_S8_EF       R38, R36, 4, CTRL_WR(0, 1)          ; Row 0 sc2
    S_LDG_E_S8_EF       R39, R36, 6, CTRL_WR(0, 2)          ; Row 0 sc3

    ; === Row 0 (wait bar 0 for sc0..3!) -> advance ptrs -> prefetch Row 1 (Buffer B, bar 1) -> unpack Row 0 (+0) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R24, R56, R46, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R36, R56, R46, R36, CTRL_ALU(6)
    S_LDG_E_U16_EF      R16, R8,  208, CTRL_WR(1, 1)        ; Row 1 -> Buffer B (R16..R21, R26, R27, bar 1)
    S_LDG_E_U16_EF      R17, R22, 0,   CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R18, R22, 32,  CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R19, R24, 0,   CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R20, R36, 0,   CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R21, R36, 2,   CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R26, R36, 4,   CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R27, R36, 6,   CTRL_WR(1, 2)
    Q19_RAW_Q6K_UNPACK_ROW R10, R11, R12, R13, R14, R15, R38, R39, 0

    ; === Row 1 (wait bar 1) -> advance ptrs -> prefetch Row 2 (Buffer A, bar 3) -> unpack Row 1 (+1024) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R24, R56, R46, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R36, R56, R46, R36, CTRL_ALU(6)
    S_LDG_E_U16_EF      R10, R8,  208, CTRL_WR(3, 1)        ; Row 2 -> Buffer A (R10..R15, R38, R39, bar 3)
    S_LDG_E_U16_EF      R11, R22, 0,   CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R22, 32,  CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R13, R24, 0,   CTRL_WR(3, 1)
    S_LDG_E_S8_EF       R14, R36, 0,   CTRL_WR(3, 1)
    S_LDG_E_S8_EF       R15, R36, 2,   CTRL_WR(3, 1)
    S_LDG_E_S8_EF       R38, R36, 4,   CTRL_WR(3, 1)
    S_LDG_E_S8_EF       R39, R36, 6,   CTRL_WR(3, 2)
    Q19_RAW_Q6K_UNPACK_ROW R16, R17, R18, R19, R20, R21, R26, R27, 1024

    ; === Row 2 (wait bar 3) -> advance ptrs -> prefetch Row 3 (Buffer B, bar 1) -> unpack Row 2 (+2048) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R24, R56, R46, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R36, R56, R46, R36, CTRL_ALU(6)
    S_LDG_E_U16_EF      R16, R8,  208, CTRL_WR(1, 1)        ; Row 3 -> Buffer B (bar 1)
    S_LDG_E_U16_EF      R17, R22, 0,   CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R18, R22, 32,  CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R19, R24, 0,   CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R20, R36, 0,   CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R21, R36, 2,   CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R26, R36, 4,   CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R27, R36, 6,   CTRL_WR(1, 2)
    Q19_RAW_Q6K_UNPACK_ROW R10, R11, R12, R13, R14, R15, R38, R39, 2048

    ; === Row 3 (wait bar 1) -> advance SB & prefetch NEXT SB Row 0 (bar 3) BEFORE Row 3 unpack + HMMA! ===
    S_IMAD_WIDE_U32_I   R40, R56, 210, R40, CTRL_WAIT(2, 1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_MOV_R             R8,  R40, CTRL_ALU(1)
    S_MOV_R             R9,  R41, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R44, 1, R40, CTRL_ALU(1)       ; next ql_ptr (preserved across Row 3 + HMMA!)
    S_IMAD_WIDE_U32_I   R38, R45, 1, R40, CTRL_ALU(9)       ; next qh_ptr (preserved across Row 3 + HMMA! P6>=12c!)
    S_LDG_E_U16_EF      R10, R8,  208, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R11, R36, 0,   CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R12, R36, 32,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R13, R38, 0,   CTRL_WR(3, 1), PRED_P6
    Q19_RAW_Q6K_UNPACK_ROW R16, R17, R18, R19, R20, R21, R26, R27, 3072

    ; === 8-warp HMMA_K32 (overlaps NEXT SB Row 0 on bar 3!) ===
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q19_BN8_HMMA_K32
    S_BAR_SYNC          CTRL_WAIT(2, 6)

    S_BRA               .q6v2_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0 ; NEXT SB X (bar 4!)
    S_BRA               .q6v2_klp, PRED_PT, CTRL_ALU(5)

.q6v2_ep:
    S_NOP               CTRL_WAIT(8, 1)
    Q19_BN8_8W_KRED_EPILOGUE q6v2

; ----------------------------------------------------------------------------
; 11. k_gemv_bn8_hmma_q8_0_raw_sm70 (272 B/SB = 8 x 34B, 8-warp block=256!)
;     19-inst 100% FP16x2 unpack (ZERO F2F, ZERO cancellation!) + 0-way STS.128!
; ----------------------------------------------------------------------------
%macro Q19_RAW_Q8_0_UNPACK_ROW 6
    ; Inputs: %1=d_f16, %2..%5=q01..q67, %6=st_off (0/1024/2048/3072)
    ; Invariants: R55=0x64806480, R59=s_w_st, R60=0xe480e480 (-1152.0h)
    ; Clobbers ONLY %1..%5 and R26, R32..R35!
    S_PRMT_I            R26, %1,  0x1010, RZ, CTRL_ALU(1)   ; d_h2
    ; Wait prev STS bar 5 (mask 32) BEFORE writing R32..R35!
    S_PRMT_I            R32, %2,  0x4140, RZ, CTRL_WAIT(32, 1)
    S_PRMT_I            R33, %3,  0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, %4,  0x4140, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, %5,  0x4140, RZ, CTRL_ALU(1)
    S_LOP3_R            R32, R32, R55, LOP3_XOR, CTRL_ALU(1) ; {1152.0h+b0, 1152.0h+b1}
    S_LOP3_R            R33, R33, R55, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R34, R34, R55, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R35, R35, R55, LOP3_XOR, CTRL_ALU(6) ; >=6c INT->FP16!
    S_HADD2_R           R32, R32, R60, CTRL_ALU(1)           ; {fp16(b0), fp16(b1)} exact!
    S_HADD2_R           R33, R33, R60, CTRL_ALU(1)
    S_HADD2_R           R34, R34, R60, CTRL_ALU(1)
    S_HADD2_R           R35, R35, R60, CTRL_ALU(9)           ; >=9c HADD2->HMUL2!
    S_HMUL2_R           R32, R32, R26, CTRL_ALU(1)           ; {b0*d, b1*d}
    S_HMUL2_R           R33, R33, R26, CTRL_ALU(1)
    S_HMUL2_R           R34, R34, R26, CTRL_ALU(1)
    S_HMUL2_R           R35, R35, R26, CTRL_ALU(9)           ; >=9c HMUL2->STS!
    S_STS_128           R59, (%6), R32, CTRL_RD(5, 2)
%endmacro

align 256
k_gemv_bn8_hmma_q8_0_raw_sm70:
    Q19_BN8_RAW_SETUP_8W q8rw, 272
    S_MOV_I             R55, 0x64806480, CTRL_ALU(1)
    S_MOV_I             R60, 0xe480e480, CTRL_ALU(1)        ; {-1152.0h, -1152.0h}
    S_SHF_R_U32_I       R44, R58, 2, CTRL_ALU(1)            ; sub (0..7)
    S_LOP3_I            R45, R58, 3, LOP3_AND, CTRL_ALU(6)  ; lane & 3

    ; Precompute 0-way STS.128 base R59 for warp_id (R47)
    S_SHF_R_U32_I       R26, R44, 1, CTRL_ALU(1)            ; k64 = sub >> 1
    S_LOP3_I            R27, R44, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R29, R47, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R27, R27, 2, CTRL_ALU(6)
    S_LOP3_R            R27, R27, R45, LOP3_OR, CTRL_ALU(6) ; c8 (0..7)
    S_LOP3_R            R27, R27, R29, LOP3_XOR, CTRL_ALU(1) ; swz
    S_SHL_I             R26, R26, 12, CTRL_ALU(5)           ; k64 * 4096 (6c gap for R27!)
    S_SHL_I             R27, R27, 4,  CTRL_ALU(6)           ; swz * 16
    S_IMAD_I            R26, R47, 128, R26, CTRL_ALU(6)
    S_IADD3_R           R59, R26, R27, RZ, CTRL_ALU(6)
    S_IADD3_I           R59, R59, 0x1000, RZ, CTRL_ALU(1)

    ; R44 = blk_off = sub*34, R45 = qs_off = sub*34 + j8 + 2
    S_SHL_I             R45, R45, 3, CTRL_ALU(1)            ; j8 (0,8,16,24)
    S_IMAD_I            R44, R44, 34, RZ, CTRL_ALU(6)       ; sub * 34
    S_IADD3_R           R45, R44, R45, RZ, CTRL_ALU(6)
    S_IADD3_I           R45, R45, 2, RZ, CTRL_ALU(6)        ; sub*34 + j8 + 2

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q8rw_ep, PRED_P2, CTRL_ALU(5)

    ; --- Prologue: prefetch SB 0 Row 0 -> Buffer A (R10..R14, bar 3) + X (bar 4) ---
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; blk_ptr (R8:R9)
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(6)       ; qs_ptr  (R36:R37)
    S_LDG_E_U16_EF      R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R11, R36, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R36, 2, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R13, R36, 4, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R14, R36, 6, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.q8rw_klp:
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R42, R56, 512, R42, CTRL_WAIT(40, 1) ; wait X STS (32) + Row 0 (8)

    ; === Row 0 -> prefetch Row 1 (Buffer B: R16..R20, bar 1) -> unpack Row 0 (+0) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R36, CTRL_ALU(6)
    S_LDG_E_U16_EF      R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R17, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R18, R22, 2, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R19, R22, 4, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R20, R22, 6, CTRL_WR(1, 2)
    Q19_RAW_Q8_0_UNPACK_ROW R10, R11, R12, R13, R14, 0

    ; === Row 1 -> prefetch Row 2 (Buffer A: R10..R14, bar 3) -> unpack Row 1 (+1024) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(6)
    S_LDG_E_U16_EF      R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R11, R22, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R22, 2, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R13, R22, 4, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R14, R22, 6, CTRL_WR(3, 2)
    Q19_RAW_Q8_0_UNPACK_ROW R16, R17, R18, R19, R20, 1024

    ; === Row 2 -> prefetch Row 3 (Buffer B: R16..R20, bar 1) -> unpack Row 2 (+2048) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(6)
    S_LDG_E_U16_EF      R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R17, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R18, R22, 2, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R19, R22, 4, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R20, R22, 6, CTRL_WR(1, 2)
    Q19_RAW_Q8_0_UNPACK_ROW R10, R11, R12, R13, R14, 2048

    ; === Row 3 -> advance SB & prefetch NEXT SB Row 0 (bar 3) BEFORE Row 3 unpack + HMMA! ===
    S_IMAD_WIDE_U32_I   R40, R56, 272, R40, CTRL_WAIT(2, 1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; next blk_ptr
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(10)      ; next qs_ptr (P6>=12c!)
    S_LDG_E_U16_EF      R10, R8,  0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R11, R36, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R12, R36, 2, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R13, R36, 4, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R14, R36, 6, CTRL_WR(3, 1), PRED_P6
    Q19_RAW_Q8_0_UNPACK_ROW R16, R17, R18, R19, R20, 3072

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q19_BN8_HMMA_K32
    S_BAR_SYNC          CTRL_WAIT(2, 6)

    S_BRA               .q8rw_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .q8rw_klp, PRED_PT, CTRL_ALU(5)

.q8rw_ep:
    S_NOP               CTRL_WAIT(8, 1)
    Q19_BN8_8W_KRED_EPILOGUE q8rw

; ----------------------------------------------------------------------------
; 12. k_gemv_bn8_hmma_iq4_xs_raw_sm70 (136 B/SB, 8B-aligned, 8-warp block=256!)
;     2 LDGs/row (LDG.64 + LDG.32), batched 8x FP16 LUT LDS + 4x HMUL2 (0 F2F!)
; ----------------------------------------------------------------------------
%macro Q19_RAW_IQ4_LUT8_HMUL 3
    ; Unpack 4 bytes %1 (qs4) via 8x FP16 LUT LDS -> 4x HMUL2 by %2 (dl_h2) -> 2x STS.64 (+%3)
    ; Clobbers R26..R35. Preserves R8..R25, R36..R61.
    S_SHF_R_U32_2R      R26, RZ, 30, %1, CTRL_ALU(1)        ; lo0 << 2
    S_SHF_R_U32_I       R27, %1, 6,  CTRL_ALU(1)            ; lo1 >> 6
    S_SHF_R_U32_I       R28, %1, 14, CTRL_ALU(1)            ; lo2 >> 14
    S_SHF_R_U32_I       R29, %1, 22, CTRL_ALU(1)            ; lo3 >> 22
    S_SHF_R_U32_I       R30, %1, 2,  CTRL_ALU(1)            ; hi0 >> 2
    S_SHF_R_U32_I       R31, %1, 10, CTRL_ALU(1)            ; hi1 >> 10
    ; Wait prev STS bar 5 (mask 32) BEFORE writing R32..R35!
    S_SHF_R_U32_I       R32, %1, 18, CTRL_WAIT(32, 1)       ; hi2 >> 18
    S_SHF_R_U32_I       R33, %1, 26, CTRL_ALU(1)            ; hi3 >> 26
    S_LOP3_I            R26, R26, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R29, R29, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R30, R30, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 0x3c, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 0x3c, LOP3_AND, CTRL_ALU(6) ; >=6c INT->MIO-addr!
    S_LDS               R26, R26, 0x5000, CTRL_WR(0, 1)
    S_LDS               R27, R27, 0x5000, CTRL_WR(0, 1)
    S_LDS               R28, R28, 0x5000, CTRL_WR(0, 1)
    S_LDS               R29, R29, 0x5000, CTRL_WR(0, 1)
    S_LDS               R30, R30, 0x5000, CTRL_WR(0, 1)
    S_LDS               R31, R31, 0x5000, CTRL_WR(0, 1)
    S_LDS               R32, R32, 0x5000, CTRL_WR(0, 1)
    S_LDS               R33, R33, 0x5000, CTRL_WR(0, 4)
    ; Pack 8 FP16 values -> 4 FP16x2 regs R32..R35 (wait bar 0!)
    S_PRMT_I            R34, R30, 0x5410, R31, CTRL_WAIT(1, 1) ; hi0, hi1
    S_PRMT_I            R35, R32, 0x5410, R33, CTRL_ALU(1)     ; hi2, hi3
    S_PRMT_I            R32, R26, 0x5410, R27, CTRL_ALU(1)     ; lo0, lo1
    S_PRMT_I            R33, R28, 0x5410, R29, CTRL_ALU(6)     ; lo2, lo3 (>=6c INT->FP16!)
    S_HMUL2_R           R32, R32, %2, CTRL_ALU(1)
    S_HMUL2_R           R33, R33, %2, CTRL_ALU(1)
    S_HMUL2_R           R34, R34, %2, CTRL_ALU(1)
    S_HMUL2_R           R35, R35, %2, CTRL_ALU(9)              ; >=9c HMUL2->STS!
    S_STS_64            R59, (%3), R32, CTRL_RD(5, 1)
    S_STS_64            R60, (%3), R34, CTRL_RD(5, 2)
%endmacro

%macro Q19_RAW_IQ4XS_UNPACK_ROW 4
    ; Inputs: %1=d|scales_h, %2=scales_l, %3=qs4, %4=st_off (0/1024/2048/3072)
    ; Invariants: P3=(sub&1), P4=(sub&2), P5=(sub&4), R55=0x64006400, R61=0xe420e420 (-1056.0h)
    ; Compute dl_h2 -> %1 (using %1, %2, R26..R29) then call Q19_RAW_IQ4_LUT8_HMUL!
    S_SHF_R_U32_I       R26, %1,  16, CTRL_ALU(1)           ; scales_h
    S_PRMT_I            %1,  %1,  0x1010, RZ, CTRL_ALU(1)   ; d_h2
    S_SHF_R_U32_I       R27, %2,  4,  CTRL_ALU(2)
    S_SHF_R_U32_I       R28, R26, 2,  CTRL_ALU(4)
    S_SEL_R             %2,  R27, %2,  P3, CTRL_ALU(1)
    S_SEL_R             R26, R28, R26, P3, CTRL_ALU(4)
    S_SHF_R_U32_I       R27, %2,  8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R26, 4,  CTRL_ALU(4)
    S_SEL_R             %2,  R27, %2,  P4, CTRL_ALU(1)
    S_SEL_R             R26, R28, R26, P4, CTRL_ALU(4)
    S_SHF_R_U32_I       R27, %2,  16, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R26, 8,  CTRL_ALU(4)
    S_SEL_R             %2,  R27, %2,  P5, CTRL_ALU(1)
    S_SEL_R             R26, R28, R26, P5, CTRL_ALU(4)
    S_LOP3_I            %2,  %2,  15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ,  28, R26, CTRL_ALU(4)      ; scales_h << 4 (INT pipe, 4c!)
    S_LOP3_3I           %2,  R26, 48, %2, LOP3_AB_OR_C, CTRL_ALU(4) ; ls (0..63)
    S_PRMT_I            %2,  %2,  0x1010, RZ, CTRL_ALU(4)   ; {ls, ls} u16x2
    S_LOP3_R            %2,  %2,  R55, LOP3_OR, CTRL_ALU(6) ; {1024.0h+ls, 1024.0h+ls} (>=6c INT->FP16!)
    S_HADD2_R           %2,  %2,  R61, CTRL_ALU(9)          ; {fp16(ls-32), fp16(ls-32)}
    S_HMUL2_R           %1,  %1,  %2,  CTRL_ALU(1)          ; dl_h2 = d * (ls - 32) (hidden behind 16-inst nib extract!)
    Q19_RAW_IQ4_LUT8_HMUL %3, %1, %4
%endmacro

align 256
k_gemv_bn8_hmma_iq4_xs_raw_sm70:
    Q19_BN8_RAW_SETUP_8W iqxs, 136
    Q19_INIT_IQ4_LUT
    S_MOV_I             R55, 0x64006400, CTRL_ALU(1)        ; {1024.0h, 1024.0h}
    S_MOV_I             R61, 0xe420e420, CTRL_ALU(1)        ; {-1056.0h, -1056.0h}
    S_SHF_R_U32_I       R44, R58, 2, CTRL_ALU(1)            ; sub (0..7)
    S_LOP3_I            R45, R58, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R45, R45, 2, CTRL_ALU(6)            ; j4 (0,4,8,12)

    ; Precompute P3=(sub&1), P4=(sub&2), P5=(sub&4)
    S_LOP3_I            R22, R44, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R44, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R44, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P3, R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)

    ; Precompute SMEM bases R59 (low nibbles) & R60 = R59 ^ 32 (high nibbles)
    S_SHF_R_U32_I       R26, R44, 1, CTRL_ALU(1)
    S_LOP3_I            R27, R44, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R45, 3, CTRL_ALU(1)
    S_LOP3_I            R29, R45, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R47, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R27, R27, 2, CTRL_ALU(1)
    S_SHL_I             R29, R29, 1, CTRL_ALU(6)
    S_LOP3_R            R27, R27, R28, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R27, R27, R22, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R26, R26, 12, CTRL_ALU(5)
    S_SHL_I             R27, R27, 4,  CTRL_ALU(6)
    S_IMAD_I            R26, R47, 128, R26, CTRL_ALU(6)
    S_IADD3_R           R59, R26, R27, RZ, CTRL_ALU(6)
    S_IADD3_R           R59, R59, R29, RZ, CTRL_ALU(6)
    S_IADD3_I           R59, R59, 0x1000, RZ, CTRL_ALU(6)
    S_LOP3_I            R60, R59, 32, LOP3_XOR, CTRL_ALU(1)

    ; R44 = qs_off = sub*16 + j4 + 8
    S_IMAD_I            R44, R44, 16, R45, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 8, RZ, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .iqxs_ep, PRED_P2, CTRL_ALU(5)

    ; --- Prologue: prefetch SB 0 Row 0 -> Buffer A (R10:R11 64b hdr, R12 qs4, bar 3) + X (bar 4) ---
    S_MOV_R             R8,  R40, CTRL_ALU(1)
    S_MOV_R             R9,  R41, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R44, 1, R40, CTRL_ALU(6)       ; qs_ptr (R36:R37)
    S_LDG_E_64_EF       R10, R8,  0, CTRL_WR(3, 1)          ; 136 % 8 == 0! d|scales_h + scales_l!
    S_LDG_E_EF          R12, R36, 0, CTRL_WR(3, 1)          ; qs4
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.iqxs_klp:
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R42, R56, 512, R42, CTRL_WAIT(40, 1)

    ; === Row 0 -> prefetch Row 1 (Buffer B: R16:R17, R18, bar 1) -> unpack Row 0 (+0) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R36, CTRL_ALU(6)
    S_LDG_E_64_EF       R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_EF          R18, R22, 0, CTRL_WR(1, 2)
    Q19_RAW_IQ4XS_UNPACK_ROW R10, R11, R12, 0

    ; === Row 1 -> prefetch Row 2 (Buffer A: R10:R11, R12, bar 3) -> unpack Row 1 (+1024) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(6)
    S_LDG_E_64_EF       R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_EF          R12, R22, 0, CTRL_WR(3, 2)
    Q19_RAW_IQ4XS_UNPACK_ROW R16, R17, R18, 1024

    ; === Row 2 -> prefetch Row 3 (Buffer B: R16:R17, R18, bar 1) -> unpack Row 2 (+2048) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(6)
    S_LDG_E_64_EF       R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_EF          R18, R22, 0, CTRL_WR(1, 2)
    Q19_RAW_IQ4XS_UNPACK_ROW R10, R11, R12, 2048

    ; === Row 3 -> advance SB & prefetch NEXT SB Row 0 (bar 3) BEFORE Row 3 unpack + HMMA! ===
    S_IMAD_WIDE_U32_I   R40, R56, 136, R40, CTRL_WAIT(2, 1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_MOV_R             R8,  R40, CTRL_ALU(1)
    S_MOV_R             R9,  R41, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R44, 1, R40, CTRL_ALU(10)      ; P6>=12c!
    S_LDG_E_64_EF       R10, R8,  0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R12, R36, 0, CTRL_WR(3, 1), PRED_P6
    Q19_RAW_IQ4XS_UNPACK_ROW R16, R17, R18, 3072

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q19_BN8_HMMA_K32
    S_BAR_SYNC          CTRL_WAIT(2, 6)

    S_BRA               .iqxs_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .iqxs_klp, PRED_PT, CTRL_ALU(5)

.iqxs_ep:
    S_NOP               CTRL_WAIT(8, 1)
    Q19_BN8_8W_KRED_EPILOGUE iqxs

; ----------------------------------------------------------------------------
; 13. k_gemv_bn8_hmma_iq4_nl_raw_sm70 (144 B/SB = 8 x 18B, 8-warp block=256!)
;     Batched 8x FP16 LUT LDS + 4x HMUL2 (0 F2F!) + 4-row unrolled ping-pong!
; ----------------------------------------------------------------------------
%macro Q19_RAW_IQ4NL_UNPACK_ROW 4
    ; Inputs: %1=d_f16, %2=qs01, %3=qs23, %4=st_off
    S_PRMT_I            %1,  %1,  0x1010, RZ, CTRL_ALU(1)   ; d_h2
    S_PRMT_I            %2,  %2,  0x5410, %3, CTRL_ALU(4)   ; qs4
    Q19_RAW_IQ4_LUT8_HMUL %2, %1, %4
%endmacro

align 256
k_gemv_bn8_hmma_iq4_nl_raw_sm70:
    Q19_BN8_RAW_SETUP_8W iqnl, 144
    Q19_INIT_IQ4_LUT
    S_SHF_R_U32_I       R44, R58, 2, CTRL_ALU(1)            ; sub (0..7)
    S_LOP3_I            R45, R58, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R45, R45, 2, CTRL_ALU(6)            ; j4 (0,4,8,12)

    ; Precompute SMEM bases R59 (low nibbles) & R60 = R59 ^ 32 (high nibbles)
    S_SHF_R_U32_I       R26, R44, 1, CTRL_ALU(1)
    S_LOP3_I            R27, R44, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R45, 3, CTRL_ALU(1)
    S_LOP3_I            R29, R45, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R47, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R27, R27, 2, CTRL_ALU(1)
    S_SHL_I             R29, R29, 1, CTRL_ALU(6)
    S_LOP3_R            R27, R27, R28, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R27, R27, R22, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R26, R26, 12, CTRL_ALU(5)
    S_SHL_I             R27, R27, 4,  CTRL_ALU(6)
    S_IMAD_I            R26, R47, 128, R26, CTRL_ALU(6)
    S_IADD3_R           R59, R26, R27, RZ, CTRL_ALU(6)
    S_IADD3_R           R59, R59, R29, RZ, CTRL_ALU(6)
    S_IADD3_I           R59, R59, 0x1000, RZ, CTRL_ALU(6)
    S_LOP3_I            R60, R59, 32, LOP3_XOR, CTRL_ALU(1)

    ; R44 = blk_off = sub*18, R45 = qs_off = sub*18 + j4 + 2
    S_IMAD_I            R44, R44, 18, RZ, CTRL_ALU(6)
    S_IADD3_R           R45, R44, R45, RZ, CTRL_ALU(6)
    S_IADD3_I           R45, R45, 2, RZ, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .iqnl_ep, PRED_P2, CTRL_ALU(5)

    ; --- Prologue: prefetch SB 0 Row 0 -> Buffer A (R10..R12, bar 3) + X (bar 4) ---
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; blk_ptr
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(6)       ; qs_ptr
    S_LDG_E_U16_EF      R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R11, R36, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R36, 2, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.iqnl_klp:
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R42, R56, 512, R42, CTRL_WAIT(40, 1)

    ; === Row 0 -> prefetch Row 1 (Buffer B: R16..R18, bar 1) -> unpack Row 0 (+0) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R36, CTRL_ALU(6)
    S_LDG_E_U16_EF      R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R17, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R18, R22, 2, CTRL_WR(1, 2)
    Q19_RAW_IQ4NL_UNPACK_ROW R10, R11, R12, 0

    ; === Row 1 -> prefetch Row 2 (Buffer A: R10..R12, bar 3) -> unpack Row 1 (+1024) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(6)
    S_LDG_E_U16_EF      R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R11, R22, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R22, 2, CTRL_WR(3, 2)
    Q19_RAW_IQ4NL_UNPACK_ROW R16, R17, R18, 1024

    ; === Row 2 -> prefetch Row 3 (Buffer B: R16..R18, bar 1) -> unpack Row 2 (+2048) ===
    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R22, R56, R46, R22, CTRL_ALU(6)
    S_LDG_E_U16_EF      R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R17, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R18, R22, 2, CTRL_WR(1, 2)
    Q19_RAW_IQ4NL_UNPACK_ROW R10, R11, R12, 2048

    ; === Row 3 -> advance SB & prefetch NEXT SB Row 0 (bar 3) BEFORE Row 3 unpack + HMMA! ===
    S_IMAD_WIDE_U32_I   R40, R56, 144, R40, CTRL_WAIT(2, 1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(10)      ; P6>=12c!
    S_LDG_E_U16_EF      R10, R8,  0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R11, R36, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R12, R36, 2, CTRL_WR(3, 1), PRED_P6
    Q19_RAW_IQ4NL_UNPACK_ROW R16, R17, R18, 3072

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q19_BN8_HMMA_K32
    S_BAR_SYNC          CTRL_WAIT(2, 6)

    S_BRA               .iqnl_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .iqnl_klp, PRED_PT, CTRL_ALU(5)

.iqnl_ep:
    S_NOP               CTRL_WAIT(8, 1)
    Q19_BN8_8W_KRED_EPILOGUE iqnl
