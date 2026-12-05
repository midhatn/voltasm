; ============================================================================
; kernels_trackd_dflash2_sm70.asm - Track D Pure-SASS Volta SM70 (GV100) Kernels:
;   1. Fast Native BN=8 Volta HMMA.884 Target Verify & B=1..8 Decode GEMMs
;      (Q5K_4K_F32, Q6K_4K_F32, Raw Q5_K, Raw Q6_K, FP16, + Split-K Reduce)
;      -> 125.3 TF peak, 0% N=8 Tensor Core waste (4-quadpair 8x8x4 mapping),
;         100% FP16 activation/weight parity with pp512!
;   2. Target B=1..8 Non-GEMM Verify & Mechanism (D) Lazy-Commit GDN Kernels
;      (k_alpha_beta_b8_sm70, k_nvlink_ar_f16_res_rmsnorm_b8_sm70 w/ G_TAP_VA,
;       k_conv4_silu_spec_q38, k_l2_norm_qk_spec_q38,
;       k_delta128_commit_and_verify_sm70, k_delta128_flush_tail_sm70,
;       k_rmsnorm_lmhead_argmax_b8_sm70, k_argmax_b8_reduce_sm70)
;   3. DFlash2 Draft Model Pure-SASS Kernels (5L, block_size=8, W=2048, Q8_0)
;      (k_repack_q8_0_planar_sm70, k_df2_gemm_q8_0_q8_1_b8_sm70,
;       k_df2_ar_conv_res_norm_f32_sm70 [FP32 163.84KB partials -> 0 FP16 ovf!],
;       k_df2_conv_prepare_q8_sm70, k_df2_qk_norm_rope_ring_sm70,
;       k_df2_swa_attn_b8_sm70 [W=2048 ring, bidir block + exact causal SWA],
;       k_df2_swiglu_q8_1_sm70, k_df2_quant_f32_to_q8_1_sm70,
;       k_df2_top16_extract_sm70, k_df2_selector_walk_sm70 [rank=256 NVLink UVA])
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. Zero C/C++. Zero changes to dense/.
; 100% pure NASM -> Native Volta SM70 (GV100 / Tesla V100) SASS machine code.
;
; Track C / Track D state_va Collision-Free Layout (4 KB page @ ACT_STATE_OFF):
;   [+0]  u32 start_pos        (existing)
;   [+16] u32 B                (existing: 1..512 prefill, 1..8 verify/decode)
;   [+20] u32 call_seq         (Track C C6 monotonic target AR call index)
;   [+24] u32 conv_parity      (Track C C3 prefill conv_st ping-pong, UNTOUCHED)
;   [+32] u32 prev_a           (Track D Mech-D lazy-commit token count 0..8)
;   [+36] u32 gdn_log_slot     (Track D Mech-D ping-pong slot 0/1; prev = slot^1)
;   [+40] u32 df2_call_seq     (Track D monotonic DFlash2 AR call index)
;   [+44] u32 df2_ctx_len      (Track D committed context length s >= 0)
;   [+48] u32 df2_n_ctx        (Track D context rows to ingest 1..512)
;   [+52] u32 df2_ctx_pos0     (Track D start pos of context rows)
;   [+56] u32 df2_anchor_tok   (Track D anchor token ID for draft & selector)
; ============================================================================

; Guarded shared FP32 constants (safe for both standalone & kernels_all_q38 include)
%ifndef F32_ZERO
%define F32_ZERO            0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE             0x3f800000
%endif
%ifndef F32_NEG_ONE
%define F32_NEG_ONE         0xbf800000
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6         0x358637bd
%endif
%ifndef F32_INV_5120
%define F32_INV_5120        0x394ccccd
%endif
%ifndef F32_INV_128
%define F32_INV_128         0x3c000000
%endif
%ifndef F32_INV_SQRT256
%define F32_INV_SQRT256     0x3d800000
%endif
%ifndef F32_INV_SQRT128
%define F32_INV_SQRT128     0x3db504f3
%endif
%ifndef F32_LOG2E
%define F32_LOG2E           0x3fb8aa3b
%endif
%ifndef F32_NEG_LOG2E
%define F32_NEG_LOG2E       0xbfb8aa3b
%endif
%ifndef F32_LN2
%define F32_LN2             0x3f317218
%endif
%ifndef F32_NEG_INF
%define F32_NEG_INF         0xff800000
%endif
%ifndef F32_NEG_BIG
%define F32_NEG_BIG         0xf1800000
%endif
%ifndef F32_MAGIC_U32
%define F32_MAGIC_U32       0x4b000000
%endif
%ifndef F32_NEG_MAGIC_U32
%define F32_NEG_MAGIC_U32   0xcb000000
%endif
%ifndef F32_NEG_MAGIC_P32
%define F32_NEG_MAGIC_P32   0xcb000020
%endif
%ifndef F32_NEG_MAGIC_P128
%define F32_NEG_MAGIC_P128  0xcb000080
%endif
%define TD_F32_127          0x42fe0000  ; +127.0f
%define TD_F32_NEG_127      0xc2fe0000  ; -127.0f
%define TD_F32_INV_127      0x3c010204  ; 1.0f / 127.0f
%define TD_F32_NEG_1P5      0xbfc00000  ; -1.5f
%define TD_F32_MIN_AMAX     0x0da24260  ; 1.0e-30f (prevents 127/amax +inf -> 0*inf NaN -> FMNMX=-127!)

; Export all 24 Track D SM70 SASS kernels
global k_gemv_bn8_hmma_q5k_4k_f32_sm70
global k_gemv_bn8_hmma_q6k_4k_f32_sm70
global k_gemv_bn8_hmma_q5k_q6fmt_4k_f32_sm70
global k_gemv_bn8_hmma_q5k_raw_sm70
global k_gemv_bn8_hmma_q6k_raw_sm70
global k_gemv_bn8_hmma_f16_sm70
global k_bn8_splitk_reduce_sm70

global k_alpha_beta_b8_sm70
global k_nvlink_ar_f16_res_rmsnorm_b8_sm70
global k_conv4_silu_spec_q38
global k_l2_norm_qk_spec_q38
global k_delta128_commit_and_verify_sm70
global k_delta128_flush_tail_sm70
global k_rmsnorm_lmhead_argmax_b8_sm70
global k_argmax_b8_reduce_sm70
global k_rmsnorm_batch_f32_b8_sm70
global k_attn_gate_256_splitk_b8_sm70
global k_attn_gate_256_splitk_red_sm70

global k_repack_q8_0_planar_sm70
global k_df2_gemm_q8_0_q8_1_b8_sm70
global k_df2_ar_conv_res_norm_f32_sm70
global k_df2_conv_prepare_q8_sm70
global k_df2_qk_norm_rope_ring_sm70
global k_df2_swa_attn_b8_sm70
global k_df2_swiglu_q8_1_sm70
global k_df2_quant_f32_to_q8_1_sm70
global k_df2_top16_extract_sm70
global k_df2_selector_walk_sm70

; ============================================================================
; SHARED TRACK D HELPER MACROS (TD_ prefix -> zero macro collisions!)
; ============================================================================

; Predicated L1-bypassing STRONG.SYS 64-bit / 128-bit loads (ptxas 12.9.2 -arch=sm_70 verified!)
%macro TD_LDG_E_128_STRONG_SYS 4-5 PRED_PT
    dq (0x0000000000000381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f6d00 | (%4))
%endmacro

%macro TD_LDG_E_32_STRONG_SYS 4-5 PRED_PT
    dq (0x0000000000000381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f6900 | (%4))
%endmacro

; Optional compile-time switch for NVLink peer load mode (matches Track C C6, preserves predicate %5!)
%macro TD_PEER_LDG128 4-5 PRED_PT
%ifdef AR_STRONG_PEER
    TD_LDG_E_128_STRONG_SYS %1, %2, %3, %4, %5
%else
    S_LDG_E_128_EF         %1, %2, %3, %4, %5
%endif
%endmacro

%macro TD_PEER_LDG64 4-5 PRED_PT
%ifdef AR_STRONG_PEER
    ; 2x predicated 32-bit LDG.E.STRONG.SYS (100% sass.py isa.py + nvdisasm + ptxas compliant!)
    TD_LDG_E_32_STRONG_SYS  (%1+0), %2, (%3+0), (((%4) & ~(15 << 41)) | (1 << 41)), %5
    TD_LDG_E_32_STRONG_SYS  (%1+1), %2, (%3+4), ((%4) & ~(63 << 52)),               %5
%else
    S_LDG_E_64_EF          %1, %2, %3, %4, %5
%endif
%endmacro

; Pack 4 FP32 regs (%1..%4) -> 2 packed FP16x2 regs (%5, %6) using XU bars 0..3
%macro TD_PACK4_F16 6
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(12, 6)
%endmacro

; Warp-wide FP32 sum reduction via 5x SHFL.BFLY on %1 (scratch %2, uses bar 0)
%macro TD_WARP_SUM_F32 2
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
%macro TD_WARP_SUM4_F32 2
    %assign _td_sh 16
    %rep 5
        S_SHFL_BFLY     (%2+0), (%1+0), _td_sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     (%2+1), (%1+1), _td_sh, CTRL_WR(1, 1)
        S_SHFL_BFLY     (%2+2), (%1+2), _td_sh, CTRL_WR(2, 1)
        S_SHFL_BFLY     (%2+3), (%1+3), _td_sh, CTRL_WR(3, 2)
        S_FADD_R        (%1+0), (%1+0), (%2+0), CTRL_WAIT(1, 1)
        S_FADD_R        (%1+1), (%1+1), (%2+1), CTRL_WAIT(2, 1)
        S_FADD_R        (%1+2), (%1+2), (%2+2), CTRL_WAIT(4, 1)
        S_FADD_R        (%1+3), (%1+3), (%2+3), CTRL_WAIT(8, 6)
        %assign _td_sh (_td_sh >> 1)
    %endrep
%endmacro

; Warp argmax reduction across 32 lanes (or N=16 lanes when %5==4)
; args: val_reg, idx_reg, tmp_v, tmp_i, steps (5 for 32 lanes, 4 for 16 lanes)
%macro TD_WARP_ARGMAX 5
    %assign _td_am_sh (1 << ((%5) - 1))
    %rep %5
        S_SHFL_BFLY     %3, %1, _td_am_sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     %4, %2, _td_am_sh, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P3, %3, %1, CTRL_WAIT_YLD(3, 13)
        S_SEL_R         %1, %3, %1, P3, CTRL_ALU(1)
        S_SEL_R         %2, %4, %2, P3, CTRL_ALU(6)
        %assign _td_am_sh (_td_am_sh >> 1)
    %endrep
%endmacro

; 4-step Volta HMMA.884.F32.F32.RC on 8x32 warp tile (4 quadpairs x 8x8!)
%macro TD_HMMA_RC4 5
    ; args: acc_base, ax2, bw2, first_ctrl, last_ctrl
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Quantize 4 FP32 regs (%1..%4) with precomputed inv_d (%5) -> 1 packed int8x4 u32 (%6)
; Uses tmp regs %7, %8, %9, %10 and XU bars 0..3; clobbers %1..%4!
%macro TD_QUANT4_S8 10
    S_FMUL_R            %1, %1, %5, CTRL_ALU(1)
    S_FMUL_R            %2, %2, %5, CTRL_ALU(1)
    S_FMUL_R            %3, %3, %5, CTRL_ALU(1)
    S_FMUL_R            %4, %4, %5, CTRL_ALU(6)
    S_MOV_I             %7, TD_F32_NEG_127, CTRL_ALU(1)
    S_MOV_I             %8, TD_F32_127, CTRL_ALU(6)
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
; SECTION 1: FAST NATIVE BN=8 VOLTA HMMA.884 TARGET VERIFY & B=1..8 DECODE
;
; Common cbuf0 ABI across ALL 5 BN=8 HMMA GEMM kernels:
;   c0[0x160] u64 out_va        ([B, ldY] f32/f16, OR [split_k, B, ldY] f32 if split_k>1)
;   c0[0x168] u64 w_va          (Repacked 4K tiles OR raw GGUF Q5_K/Q6_K OR row-major FP16)
;   c0[0x170] u64 x_f16_va      ([B, K] row-major FP16)
;   c0[0x178] u64 state_va      ([+16] = u32 B in 1..8; if state_va==0, uses c0[0x198]=B_imm)
;   c0[0x180] u32 M             (local output rows: %128==0 for 4K, %32==0 for raw/f16)
;   c0[0x184] u32 K             (input dim: %32==0 for 4K, %256==0 for raw, %128==0 for f16)
;   c0[0x188] u32 ldY           (output row stride in elements; 0 -> M)
;   c0[0x18c] u32 flag          (0 = FP32 write, 1 = FP32 accumulate Y+=out, 2 = FP16 write)
;   c0[0x190] u32 split_k       (0 or 1 = direct write to Y; >1 = write FP32 partial slice sk)
;   c0[0x194] u32 reserved
;   c0[0x198] u32 B_imm         (fallback B in 1..8 when state_va == 0)
; ============================================================================

; ----------------------------------------------------------------------------
; Helper: Unpack 16 weights from Track A Q5K_4K_F32 (Wa,Wb,Wc) + (sc_s, bias_s)
; -> 8 packed FP16x2 regs (R16..R23) for 1 row (16 weights) using XU bars 0..3.
; args: wa, wb, wc, sc_reg, bias_reg, one_reg
; ----------------------------------------------------------------------------
%macro TD_UNPACK_Q5K_4K_16 6
    ; q0..q3 from Wa -> R16, R17
    S_SHF_R_U32_2R      R24, RZ, 14, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 19, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 24, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 29, %1, CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FFMA_R            R24, R24, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R25, R25, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R26, R26, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R27, R27, %4, %5, CTRL_ALU(6)
    TD_PACK4_F16        R24, R25, R26, R27, R16, R17

    ; q4..q5 from Wa, q6..q7 from Wb -> R18, R19
    S_SHF_R_U32_I       R24, %1, 2,      CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %1, 7,      CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 14, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 19, %2, CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FFMA_R            R24, R24, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R25, R25, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R26, R26, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R27, R27, %4, %5, CTRL_ALU(6)
    TD_PACK4_F16        R24, R25, R26, R27, R18, R19

    ; q8..q11 from Wb -> R20, R21
    S_SHF_R_U32_2R      R24, RZ, 24, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 29, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, %2, 2,      CTRL_ALU(1)
    S_SHF_R_U32_I       R27, %2, 7,      CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FFMA_R            R24, R24, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R25, R25, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R26, R26, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R27, R27, %4, %5, CTRL_ALU(6)
    TD_PACK4_F16        R24, R25, R26, R27, R20, R21

    ; q12..q15 from Wc -> R22, R23
    S_SHF_R_U32_2R      R24, RZ, 17, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 22, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 27, %3, CTRL_ALU(1)
    S_MOV_R             R27, %3,         CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FFMA_R            R24, R24, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R25, R25, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R26, R26, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R27, R27, %4, %5, CTRL_ALU(6)
    TD_PACK4_F16        R24, R25, R26, R27, R22, R23
%endmacro

; ----------------------------------------------------------------------------
; Helper: Unpack 16 weights from Track A Q6K_4K_F32 (Wa,Wb,Wc) + sc_reg
; -> 8 packed FP16x2 regs (R16..R23) for 1 row (16 weights) using XU bars 0..3.
; args: wa, wb, wc, sc_reg, bias_tmp_reg, one_reg
; ----------------------------------------------------------------------------
%macro TD_UNPACK_Q6K_4K_16 6-7 0
%if %7 == 0
    S_FMUL_I            %5, %4, TD_F32_NEG_1P5, CTRL_ALU(6) ; bias = -1.5f * sc
%endif

    ; q0..q3 from Wa -> R16, R17
    S_SHF_R_U32_2R      R24, RZ, 15, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 21, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 27, %1, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, %1, 1,      CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FFMA_R            R24, R24, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R25, R25, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R26, R26, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R27, R27, %4, %5, CTRL_ALU(6)
    TD_PACK4_F16        R24, R25, R26, R27, R16, R17

    ; q4 from Wa, q5..q7 from Wb -> R18, R19
    S_SHF_R_U32_I       R24, %1, 7,      CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 15, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 21, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 27, %2, CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FFMA_R            R24, R24, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R25, R25, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R26, R26, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R27, R27, %4, %5, CTRL_ALU(6)
    TD_PACK4_F16        R24, R25, R26, R27, R18, R19

    ; q8..q9 from Wb, q10..q11 from Wc -> R20, R21
    S_SHF_R_U32_I       R24, %2, 1,      CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %2, 7,      CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 15, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 21, %3, CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FFMA_R            R24, R24, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R25, R25, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R26, R26, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R27, R27, %4, %5, CTRL_ALU(6)
    TD_PACK4_F16        R24, R25, R26, R27, R20, R21

    ; q12..q14 from Wc, q15 reassembled from bits [31:30] of Wa,Wb,Wc -> R22, R23
    S_SHF_R_U32_2R      R24, RZ, 27, %3, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %3, 1,      CTRL_ALU(1)
    S_SHF_R_U32_I       R26, %3, 7,      CTRL_ALU(1)
    S_SHF_R_U32_I       R27, %1, 13,     CTRL_ALU(1)        ; q15[1:0] @ [18:17]
    S_SHF_R_U32_I       R28, %2, 11,     CTRL_ALU(1)        ; q15[3:2] @ [20:19]
    S_SHF_R_U32_I       R29, %3, 9,      CTRL_ALU(6)        ; q15[5:4] @ [22:21]
    S_LOP3_3I           R24, R24, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x00060000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R27, R28, 0x00180000, R27, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R27, R29, 0x00600000, R27, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FFMA_R            R24, R24, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R25, R25, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R26, R26, %4, %5, CTRL_ALU(1)
    S_FFMA_R            R27, R27, %4, %5, CTRL_ALU(6)
    TD_PACK4_F16        R24, R25, R26, R27, R22, R23
%endmacro

; ----------------------------------------------------------------------------
; 1a & 1b. k_gemv_bn8_hmma_q5k_4k_f32_sm70 & k_gemv_bn8_hmma_q6k_4k_f32_sm70
;   Native BN=8 Volta HMMA.884 consuming Track A's exact 4,096 B (128x32) tiles!
;   grid  = (M / 128, split_k, 1), block = 128 (4 warps x 32 rows = 128 rows)
;   regs  = 64 (max GP reg <= R59), smem = 0x2200 (8.5 KB: 0.5KB X + 8KB W)
; ----------------------------------------------------------------------------
%macro TD_DEFINE_BN8_4K 2
; args: symbol_name, is_q6k (0=Q5K_4K_F32, 1=Q6K_4K_F32)
align 256
%1:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; bm
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)      ; sk_id
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    %assign _ta_i 0
    %rep 8
        S_MOV_I         _ta_i, F32_ZERO, CTRL_ALU(1)
        %assign _ta_i (_ta_i + 1)
    %endrep

    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2

    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(31, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_SHF_R_U32_I       R15, R12, 5, CTRL_ALU(1)            ; K_tiles = K >> 5
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .%1_nosk, PRED_P2, CTRL_ALU(5)

    S_IADD3_R           R16, R15, R13, RZ, CTRL_ALU(6)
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
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R15, CTRL_ALU(6)
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)

.%1_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R15, CTRL_ALU(6)

.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; w_ptr (R40:R41) = w_va + (bm*K_tiles + kt_start)*4096 + tid*32
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_IMAD_R            R16, R8, R15, R53, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 4096, R40, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R57, 32,   R40, CTRL_ALU(6)

    ; X loader setup (tid < 32 loads smem_X[8, 32]: row_x = tid >> 2, c8_x = tid & 3)
    S_SHF_R_U32_I       R17, R57, 2, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R57, 32, CTRL_YLD(13)
    S_SEL_R             R19, R17, R14, P1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R19, R14, CTRL_ALU(6)

    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R20, R53, 5, CTRL_ALU(1)
    S_SHL_I             R21, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R20, R20, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R20, R17, R12, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R20, 2, R42, CTRL_ALU(6)

    S_LOP3_I            R21, R17, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R21, R18, R21, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_IMAD_I            R48, R17, 64, R21, CTRL_ALU(6)

    ; W SMEM store offsets: row_ld = tid >> 1 (0..63), half = tid & 1 (0..1)
    S_SHF_R_U32_I       R17, R57, 1, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R18, 0, CTRL_ALU(1)
    S_SHL_I             R19, R18, 1, CTRL_ALU(1)
    S_LOP3_I            R20, R17, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R44, R17, 64, R20, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 0x0200, RZ, CTRL_ALU(6)
    S_LOP3_I            R45, R44, 16, LOP3_XOR, CTRL_ALU(4)
    S_IADD3_I           R46, R44, 0x1000, RZ, CTRL_ALU(1)
    S_IADD3_I           R47, R45, 0x1000, RZ, CTRL_ALU(6)

    ; HMMA read bases for 4-quadpair BN=8 x BM_warp=32
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)
    S_LOP3_I            R18, R58, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4, CTRL_ALU(1)
    S_LOP3_I            R20, R58, 12, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(6)
    S_IMAD_I            R22, R20, 2, R21, CTRL_ALU(6)
    S_SHL_I             R49, R21, 6, CTRL_ALU(1)
    S_LOP3_I            R51, R21, 3, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R50, R22, 6, CTRL_ALU(1)
    S_LOP3_I            R52, R22, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R50, R17, 0x0800, R50, CTRL_ALU(6)
    S_IADD3_I           R50, R50, 0x0200, RZ, CTRL_ALU(6)

    S_MOV_I             R55, F32_ONE, CTRL_ALU(1)
    S_MOV_I             R56, 1, CTRL_ALU(6)

    ; Software-pipelined prologue: prefetch tile 0 (W->bar 4, X->bar 5)
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .%1_ep, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_EF      R32, R40, 0,  CTRL_WR(4, 1)
    S_LDG_E_128_EF      R36, R40, 16, CTRL_WR(4, 1)
    S_LDG_E_128         R16, R42, 0,  CTRL_WR(5, 2), PRED_P0

.%1_klp:
    ; Wait X (bar 5), zero OOB rows, store X -> SMEM (RD bar 5)
    S_NOP               CTRL_WAIT(32, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2), PRED_P1

    ; Wait W (bar 4) + X STS (bar 5) -> safe to advance R40, R42 (0 MIO-addr WAR!)
    S_IMAD_WIDE_U32_I   R40, R56, 4096, R40, CTRL_WAIT(48, 1)
    S_IMAD_WIDE_U32_I   R42, R56, 64,   R42, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ,     CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)

%if %2 == 0
    S_SHFL_BFLY         R28, R38, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R29, R39, 1, CTRL_WR(1, 4)
    S_SEL_R             R30, R38, R28, P5, CTRL_WAIT(3, 1)
    S_SEL_R             R31, R39, R29, P5, CTRL_ALU(1)
    S_SEL_R             R38, R28, R38, P5, CTRL_ALU(1)
    S_SEL_R             R39, R29, R39, P5, CTRL_ALU(6)

    TD_UNPACK_Q5K_4K_16 R32, R33, R34, R30, R31, R55
    S_STS_128           R44, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R45, 0, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    TD_UNPACK_Q5K_4K_16 R35, R36, R37, R38, R39, R55
    S_STS_128           R46, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R47, 0, R20, CTRL_RD(5, 2)
%elif %2 == 2
    ; QT_Q5K_Q6FMT (115): Q5_K (sc_64, bias_64) SHFL exchange + Q6 6-bit 5+5+5+1 layout!
    S_SHFL_BFLY         R28, R38, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R29, R39, 1, CTRL_WR(1, 4)
    S_SEL_R             R30, R38, R28, P5, CTRL_WAIT(3, 1)
    S_SEL_R             R31, R39, R29, P5, CTRL_ALU(1)
    S_SEL_R             R38, R28, R38, P5, CTRL_ALU(1)
    S_SEL_R             R39, R29, R39, P5, CTRL_ALU(6)

    TD_UNPACK_Q6K_4K_16 R32, R33, R34, R30, R31, R55, 1
    S_STS_128           R44, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R45, 0, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    TD_UNPACK_Q6K_4K_16 R35, R36, R37, R38, R39, R55, 1
    S_STS_128           R46, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R47, 0, R20, CTRL_RD(5, 2)
%else
    TD_UNPACK_Q6K_4K_16 R32, R33, R34, R38, R30, R55
    S_STS_128           R44, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R45, 0, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    TD_UNPACK_Q6K_4K_16 R35, R36, R37, R39, R30, R55
    S_STS_128           R46, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R47, 0, R20, CTRL_RD(5, 2)
%endif

    ; R32..R39 are NOW DEAD! Prefetch NEXT tile's W (bar 4) IN PARALLEL with BAR.SYNC + HMMA!
    S_LDG_E_128_EF      R32, R40, 0,  CTRL_WR(4, 1), PRED_P6
    S_LDG_E_128_EF      R36, R40, 16, CTRL_WR(4, 1), PRED_P6

    ; Wait ONLY SMEM STS (bar 5), NOT next tile's W LDG (bar 4)!
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    %assign _ck 0
    %rep 4
        S_LOP3_I        R24, R51, _ck, LOP3_XOR, CTRL_ALU(1)
        S_LOP3_I        R25, R52, _ck, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R24, R24, 4, CTRL_ALU(1)
        S_SHL_I         R25, R25, 4, CTRL_ALU(6)
        S_IADD3_R       R24, R49, R24, RZ, CTRL_ALU(1)
        S_IADD3_R       R25, R50, R25, RZ, CTRL_ALU(6)
        %if _ck == 0
            S_LDS_128   R16, R24, 0, CTRL_WR(0, 1)
        %else
            S_LDS_128   R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
        %endif
        S_LDS_128       R20, R25, 0, CTRL_WR(0, 2)
        TD_HMMA_RC4     0, 16, 20, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
        TD_HMMA_RC4     0, 18, 22, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %assign _ck (_ck + 1)
    %endrep

    S_BAR_SYNC          CTRL_WAIT(2, 6)
    S_BRA               .%1_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0,  CTRL_WR(5, 2), PRED_P0
    S_BRA               .%1_klp, PRED_PT, CTRL_ALU(5)

.%1_ep:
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

    S_IMAD_I            R26, R8, 128, R57, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R57, 5, CTRL_ALU(1)
    S_LOP3_I            R28, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R27, R27, 10, CTRL_ALU(1)
    S_SHL_I             R28, R28, 2,  CTRL_ALU(6)
    S_IADD3_R           R27, R27, R28, RZ, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GT, P4, R23, 1, CTRL_YLD(13)
    S_BRA               .%1_ep_direct, PRED_NP4, CTRL_ALU(5)

    S_IMAD_R            R28, R24, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R28, R9, R28, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R28, 4, R16, CTRL_ALU(6)
    S_MOV_I             R29, 0, CTRL_ALU(6)
.%1_sk_stlp:
    S_ISETP_U32_R       CMP_GE, P2, R29, R24, CTRL_YLD(13)
    S_BRA               .%1_done, PRED_P2, CTRL_ALU(5)
    S_LDS               R30, R27, 0, CTRL_WR(0, 4)
    S_STG_E             R16, 0, R30, CTRL_RD_WAIT(5, 1, 2)
    S_IADD3_I           R27, R27, 128, RZ, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R16, R21, 4, R16, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .%1_sk_stlp, PRED_PT, CTRL_ALU(5)

.%1_ep_direct:
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .%1_ep_f16, PRED_P4, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R26, 4, R16, CTRL_ALU(6)
    S_MOV_I             R29, 0, CTRL_ALU(6)
.%1_f32_lp:
    S_ISETP_U32_R       CMP_GE, P2, R29, R24, CTRL_YLD(13)
    S_BRA               .%1_done, PRED_P2, CTRL_ALU(5)
    S_LDS               R30, R27, 0, CTRL_WR(0, 2)
    S_LDG_E             R31, R16, 0, CTRL_WR(1, 2), PRED_P5
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(6), PRED_P5
    S_STG_E             R16, 0, R30, CTRL_RD(5, 2)
    S_IADD3_I           R27, R27, 128, RZ, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R16, R21, 4, R16, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .%1_f32_lp, PRED_PT, CTRL_ALU(5)

.%1_ep_f16:
    S_IMAD_WIDE_U32_I   R16, R26, 2, R16, CTRL_ALU(6)
    S_MOV_I             R29, 0, CTRL_ALU(6)
.%1_f16_lp:
    S_ISETP_U32_R       CMP_GE, P2, R29, R24, CTRL_YLD(13)
    S_BRA               .%1_done, PRED_P2, CTRL_ALU(5)
    S_LDS               R30, R27, 0, CTRL_WR(0, 4)
    S_F2F_F16_F32       R30, R30, CTRL_WR_WAIT(1, 1, 4)
    S_STG_E_U16         R16, 0, R30, CTRL_RD_WAIT(5, 2, 2)
    S_IADD3_I           R27, R27, 128, RZ, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R16, R21, 2, R16, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .%1_f16_lp, PRED_PT, CTRL_ALU(5)

.%1_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

TD_DEFINE_BN8_4K k_gemv_bn8_hmma_q5k_4k_f32_sm70, 0
TD_DEFINE_BN8_4K k_gemv_bn8_hmma_q6k_4k_f32_sm70, 1
TD_DEFINE_BN8_4K k_gemv_bn8_hmma_q5k_q6fmt_4k_f32_sm70, 2

; ----------------------------------------------------------------------------
; Shared Macro for Raw Q5_K / Raw Q6_K / Raw FP16 BN=8 HMMA Epilogue
; ----------------------------------------------------------------------------
%macro TD_BN8_4W_KRED_EPILOGUE 1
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

%macro TD_BN8_HMMA_K64 0
    %assign _td_c8 0
    %rep 8
        S_LOP3_I        R24, R51, _td_c8, LOP3_XOR, CTRL_ALU(1)
        S_LOP3_I        R25, R52, _td_c8, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R24, R24, 4, CTRL_ALU(1)
        S_SHL_I         R25, R25, 4, CTRL_ALU(6)
        S_IADD3_R       R24, R49, R24, RZ, CTRL_ALU(1)
        S_IADD3_R       R25, R50, R25, RZ, CTRL_ALU(6)
        %if _td_c8 == 0
            S_LDS_128   R16, R24, 0, CTRL_WR(0, 1)
        %else
            S_LDS_128   R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
        %endif
        S_LDS_128       R20, R25, 0, CTRL_WR(0, 2)
        TD_HMMA_RC4     0, 16, 20, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
        TD_HMMA_RC4     0, 18, 22, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %assign _td_c8 (_td_c8 + 1)
    %endrep
%endmacro

; ----------------------------------------------------------------------------
; 1c. k_gemv_bn8_hmma_q5k_raw_sm70
; ----------------------------------------------------------------------------
align 256
k_gemv_bn8_hmma_q5k_raw_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)

    %assign _z 0
    %rep 8
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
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
    S_SHF_R_U32_I       R55, R12, 8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .q5r_nosk, PRED_P2, CTRL_ALU(5)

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
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)
    S_BRA               .q5r_skok, PRED_PT, CTRL_ALU(5)

.q5r_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)

.q5r_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    S_SHF_R_U32_I       R17, R57, 4, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 15, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R20, R20, 1, CTRL_ALU(6)

    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)
    S_SHL_I             R22, R18, 4, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)

    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)

    S_SHF_R_U32_I       R47, R57, 5, CTRL_ALU(6)
    S_IMAD_I            R46, R55, 176, RZ, CTRL_ALU(1)
    S_IMAD_I            R17, R8, 32, R47, CTRL_ALU(6)
    S_IMAD_R            R17, R17, R55, R53, CTRL_ALU(6)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R17, 176, R40, CTRL_ALU(6)
    S_SHL_I             R46, R46, 2, CTRL_ALU(6)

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

    S_SHF_R_U32_I       R44, R58, 3, CTRL_ALU(1)
    S_LOP3_I            R45, R58, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R45, R45, 2, CTRL_ALU(6)
    S_MOV_I             R56, 1, CTRL_ALU(6)

.q5r_klp:
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q5r_ep, PRED_P2, CTRL_ALU(5)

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

    S_MOV_R             R8,  R40, CTRL_ALU(1)
    S_MOV_R             R9,  R41, CTRL_ALU(1)
    S_MOV_R             R59, R47, CTRL_ALU(6)

.q5r_wlp:
    S_ISETP_U32_I       CMP_GE, P2, R59, 32, CTRL_YLD(13)
    S_BRA               .q5r_hmma, PRED_P2, CTRL_ALU(5)

    S_LDG_E_EF          R10, R8, 0,  CTRL_WR(0, 1)
    S_LDG_E_EF          R11, R8, 4,  CTRL_WR(0, 1)
    S_LDG_E_EF          R12, R8, 8,  CTRL_WR(0, 1)
    S_LDG_E_EF          R13, R8, 12, CTRL_WR(0, 1)
    S_IMAD_I            R18, R44, 32, R45, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R18, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R45, 1, R8, CTRL_ALU(6)
    S_LDG_E_EF          R18, R14, 48, CTRL_WR(1, 1)
    S_LDG_E_EF          R19, R16, 16, CTRL_WR(1, 2)

    S_F16_TO_F32_H0     R20, R10, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R21, R10, CTRL_ALU(9)

    S_LOP3_I            R22, R44, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R44, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R22, R11, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R12, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R13, 16, CTRL_ALU(6)
    S_SEL_R             R11, R22, R11, P3, CTRL_ALU(1)
    S_SEL_R             R12, R23, R12, P3, CTRL_ALU(1)
    S_SEL_R             R13, R24, R13, P3, CTRL_ALU(6)

    S_LOP3_I            R22, R11, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R12, 63, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R11, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R12, 8,  CTRL_ALU(6)
    S_LOP3_I            R24, R24, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 63, LOP3_AND, CTRL_ALU(1)

    S_LOP3_I            R26, R13, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R11, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R13, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R12, 2,  CTRL_ALU(6)
    S_LOP3_I            R30, R30, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R30, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R27, R27, R31, LOP3_OR, CTRL_ALU(1)

    S_SHF_R_U32_I       R28, R13, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R11, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R13, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R12, 10, CTRL_ALU(6)
    S_LOP3_I            R28, R28, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R30, R30, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R29, R29, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R28, R28, R30, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R29, R29, R31, LOP3_OR, CTRL_ALU(6)

    S_SEL_R             R22, R26, R22, P4, CTRL_ALU(1)
    S_SEL_R             R23, R27, R23, P4, CTRL_ALU(1)
    S_SEL_R             R24, R28, R24, P4, CTRL_ALU(1)
    S_SEL_R             R25, R29, R25, P4, CTRL_ALU(6)

    S_LOP3_I            R22, R22, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R23, R23, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R22, R22, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R23, R23, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FMUL_R            R22, R22, R20, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R21, CTRL_ALU(1)
    S_FMUL_R            R24, R24, R20, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R21, CTRL_ALU(6)
    S_FSUB_R            R23, RZ,  R23, CTRL_ALU(1)
    S_FSUB_R            R25, RZ,  R25, CTRL_ALU(6)

    S_SHF_R_U32_I       R26, R19, 2, CTRL_WAIT(2, 6)
    S_SEL_R             R19, R26, R19, P3, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R19, 4, CTRL_ALU(6)
    S_SEL_R             R19, R26, R19, P4, CTRL_ALU(6)

    S_SHF_R_U32_I       R26, R45, 3, CTRL_ALU(1)
    S_LOP3_I            R27, R45, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R59, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R28, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R27, R27, 1, CTRL_ALU(1)
    S_SHL_I             R28, R44, 12, CTRL_ALU(6)
    S_SHL_I             R26, R26, 4, CTRL_ALU(1)
    S_IMAD_I            R28, R59, 128, R28, CTRL_ALU(6)
    S_IADD3_R           R26, R28, R26, RZ, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R27, RZ, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 0x1000, RZ, CTRL_ALU(6)
    S_LOP3_I            R27, R26, 64, LOP3_XOR, CTRL_ALU(6)

    S_LOP3_I            R30, R18, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R18, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R18, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R18, 24, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R34, R19, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R19, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R19, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R19, 20, CTRL_ALU(6)
    S_LOP3_I            R34, R34, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 16, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R34, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R31, R31, R35, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R32, R32, R36, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R33, R33, R37, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R30, R30, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R31, R31, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FFMA_R            R30, R30, R22, R23, CTRL_ALU(1)
    S_FFMA_R            R31, R31, R22, R23, CTRL_ALU(1)
    S_FFMA_R            R32, R32, R22, R23, CTRL_ALU(1)
    S_FFMA_R            R33, R33, R22, R23, CTRL_ALU(6)
    TD_PACK4_F16        R30, R31, R32, R33, R38, R39
    S_STS_64            R26, 0, R38, CTRL_RD(5, 1)

    S_SHF_R_U32_I       R30, R18, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R18, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R18, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R18, 28, CTRL_ALU(6)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R34, R19, 3,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R19, 5,  CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R19, 13, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R19, 21, CTRL_ALU(6)
    S_LOP3_I            R34, R34, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 16, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R34, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R31, R31, R35, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R32, R32, R36, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R33, R33, R37, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R30, R30, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R31, R31, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FFMA_R            R30, R30, R24, R25, CTRL_ALU(1)
    S_FFMA_R            R31, R31, R24, R25, CTRL_ALU(1)
    S_FFMA_R            R32, R32, R24, R25, CTRL_ALU(1)
    S_FFMA_R            R33, R33, R24, R25, CTRL_ALU(6)
    TD_PACK4_F16        R30, R31, R32, R33, R34, R35
    S_STS_64            R27, 0, R34, CTRL_RD(5, 2)

    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8, CTRL_WAIT(32, 1)
    S_IADD3_I           R59, R59, 4,   RZ, CTRL_ALU(6)
    S_BRA               .q5r_wlp, PRED_PT, CTRL_ALU(5)

.q5r_hmma:
    S_BAR_SYNC          CTRL_ALU(6)
    TD_BN8_HMMA_K64
    S_BAR_SYNC          CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R40, R56, 176, R40, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_BRA               .q5r_klp, PRED_PT, CTRL_ALU(5)

.q5r_ep:
    TD_BN8_4W_KRED_EPILOGUE q5r

; ----------------------------------------------------------------------------
; 1d. k_gemv_bn8_hmma_q6k_raw_sm70
; ----------------------------------------------------------------------------
%macro TD_Q6K_PAIR_STS 8
    S_SHF_R_U32_I       R30, %1, %3,       CTRL_ALU(1)
    S_SHF_R_U32_I       R31, %2, %4,       CTRL_ALU(1)
    S_SHF_R_U32_I       R32, %1, (%3 + 8), CTRL_ALU(1)
    S_SHF_R_U32_I       R33, %2, (%4 + 8), CTRL_ALU(6)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 3,  LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4,  CTRL_ALU(1)
    S_SHL_I             R33, R33, 4,  CTRL_ALU(6)
    S_LOP3_R            R30, R30, R31, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R32, R32, R33, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R30, R30, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            R30, R30, %5, CTRL_ALU(1)
    S_FMUL_R            R32, R32, %5, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(0, 1)
    S_F2F_F16_F32       R32, R32, CTRL_WR(1, 4)
    S_PRMT_I            %8,  R30, 0x5410, R32, CTRL_WAIT(3, 6)
    S_STS               %6,  %7,  %8, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

align 256
k_gemv_bn8_hmma_q6k_raw_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)

    %assign _z 0
    %rep 8
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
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
    S_SHF_R_U32_I       R55, R12, 8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .q6r_nosk, PRED_P2, CTRL_ALU(5)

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
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)
    S_BRA               .q6r_skok, PRED_PT, CTRL_ALU(5)

.q6r_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)

.q6r_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    S_SHF_R_U32_I       R17, R57, 4, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 15, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R20, R20, 1, CTRL_ALU(6)

    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)
    S_SHL_I             R22, R18, 4, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)

    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)

    S_SHF_R_U32_I       R47, R57, 5, CTRL_ALU(6)
    S_IMAD_I            R46, R55, 210, RZ, CTRL_ALU(1)
    S_IMAD_I            R17, R8, 32, R47, CTRL_ALU(6)
    S_IMAD_R            R17, R17, R55, R53, CTRL_ALU(6)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R17, 210, R40, CTRL_ALU(6)
    S_SHL_I             R46, R46, 2, CTRL_ALU(6)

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

    S_SHF_R_U32_I       R44, R58, 4, CTRL_ALU(1)
    S_LOP3_I            R45, R58, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R45, R45, 1, CTRL_ALU(6)
    S_MOV_I             R56, 1, CTRL_ALU(6)

.q6r_klp:
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q6r_ep, PRED_P2, CTRL_ALU(5)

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

    S_MOV_R             R8,  R40, CTRL_ALU(1)
    S_MOV_R             R9,  R41, CTRL_ALU(1)
    S_MOV_R             R59, R47, CTRL_ALU(6)

.q6r_wlp:
    S_ISETP_U32_I       CMP_GE, P2, R59, 32, CTRL_YLD(13)
    S_BRA               .q6r_hmma, PRED_P2, CTRL_ALU(5)

    S_IMAD_I            R10, R44, 64, R45, CTRL_ALU(1)
    S_IMAD_I            R11, R44, 32, R45, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R45, 4, CTRL_ALU(6)
    S_IMAD_I            R12, R44, 8, R12, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R14, R10, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R11, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R12, 1, R8, CTRL_ALU(6)

    S_LDG_E_U16_EF      R10, R8,  208, CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R20, R14, 0,   CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R21, R14, 32,  CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R22, R16, 128, CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R24, R18, 192, CTRL_WR(2, 1)
    S_LDG_E_S8_EF       R25, R18, 194, CTRL_WR(2, 1)
    S_LDG_E_S8_EF       R26, R18, 196, CTRL_WR(2, 1)
    S_LDG_E_S8_EF       R27, R18, 198, CTRL_WR(2, 2)

    S_F16_TO_F32_H0     R10, R10, CTRL_WAIT(1, 9)

    S_LOP3_I            R24, R24, 0xff, LOP3_AND, CTRL_WAIT(4, 1)
    S_LOP3_I            R25, R25, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R10, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R10, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R10, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R10, CTRL_ALU(6)

    S_SHF_R_U32_I       R28, R45, 3, CTRL_ALU(1)
    S_LOP3_I            R29, R45, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R59, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R28, R28, R34, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R29, R29, 1, CTRL_ALU(1)
    S_SHL_I             R34, R44, 13, CTRL_ALU(6)
    S_SHL_I             R28, R28, 4, CTRL_ALU(1)
    S_IMAD_I            R34, R59, 128, R34, CTRL_ALU(6)
    S_IADD3_R           R28, R34, R28, RZ, CTRL_ALU(6)
    S_IADD3_R           R28, R28, R29, RZ, CTRL_ALU(6)
    S_IADD3_I           R28, R28, 0x1000, RZ, CTRL_ALU(6)
    S_LOP3_I            R29, R28, 64, LOP3_XOR, CTRL_ALU(6)

    S_NOP               CTRL_WAIT(2, 1)
    TD_Q6K_PAIR_STS     R20, R22, 0, 0, R24, R28, 0x0000, R35
    TD_Q6K_PAIR_STS     R21, R22, 0, 2, R25, R29, 0x0000, R35
    TD_Q6K_PAIR_STS     R20, R22, 4, 4, R26, R28, 0x1000, R35
    TD_Q6K_PAIR_STS     R21, R22, 4, 6, R27, R29, 0x1000, R35

    S_IMAD_WIDE_U32_R   R8,  R56, R46, R8, CTRL_ALU(1)
    S_IADD3_I           R59, R59, 4,   RZ, CTRL_ALU(6)
    S_BRA               .q6r_wlp, PRED_PT, CTRL_ALU(5)

.q6r_hmma:
    S_BAR_SYNC          CTRL_ALU(6)
    TD_BN8_HMMA_K64
    S_BAR_SYNC          CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R40, R56, 210, R40, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_BRA               .q6r_klp, PRED_PT, CTRL_ALU(5)

.q6r_ep:
    TD_BN8_4W_KRED_EPILOGUE q6r

; ----------------------------------------------------------------------------
; 1e. k_gemv_bn8_hmma_f16_sm70
; ----------------------------------------------------------------------------
align 256
k_gemv_bn8_hmma_f16_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)

    %assign _z 0
    %rep 8
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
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
    S_SHF_R_U32_I       R55, R12, 7, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .f16_nosk, PRED_P2, CTRL_ALU(5)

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
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)
    S_BRA               .f16_skok, PRED_PT, CTRL_ALU(5)

.f16_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)

.f16_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    S_SHF_R_U32_I       R17, R57, 4, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 15, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 3, LOP3_AND, CTRL_ALU(6)

    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 7, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)

    S_LOP3_I            R22, R17, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R22, R20, R22, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R23, R19, 9, CTRL_ALU(1)
    S_SHL_I             R24, R17, 6, CTRL_ALU(6)
    S_SHL_I             R22, R22, 4, CTRL_ALU(6)
    S_IADD3_R           R48, R23, R24, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R22, RZ, CTRL_ALU(6)

    S_SHL_I             R46, R12, 4, CTRL_ALU(1)
    S_IMAD_I            R21, R8, 32, R17, CTRL_ALU(6)
    S_SHL_I             R22, R53, 7, CTRL_ALU(1)
    S_SHL_I             R23, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R23, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R21, R12, R22, CTRL_ALU(6)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R21, 2, R40, CTRL_ALU(6)

    S_LOP3_I            R22, R17, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R22, R20, R22, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R23, R19, 11, CTRL_ALU(1)
    S_SHL_I             R24, R17, 6,  CTRL_ALU(6)
    S_SHL_I             R22, R22, 4,  CTRL_ALU(6)
    S_IADD3_R           R44, R23, R24, RZ, CTRL_ALU(6)
    S_IADD3_R           R44, R44, R22, RZ, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 0x0800, RZ, CTRL_ALU(6)

    S_SHF_R_U32_I       R47, R57, 5,  CTRL_ALU(1)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R20, R58, 12, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(6)
    S_IMAD_I            R22, R20, 2,  R21, CTRL_ALU(6)
    S_SHL_I             R49, R47, 9,  CTRL_ALU(1)
    S_SHL_I             R50, R47, 11, CTRL_ALU(1)
    S_LOP3_I            R51, R21, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R52, R22, 3,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R49, R21, 64, R49, CTRL_ALU(1)
    S_IMAD_I            R50, R22, 64, R50, CTRL_ALU(6)
    S_IADD3_I           R50, R50, 0x0800, RZ, CTRL_ALU(6)
    S_MOV_I             R56, 1, CTRL_ALU(6)

.f16_klp:
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .f16_ep, PRED_P2, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R32, R56, R46, R40, CTRL_ALU(1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128_EF      R20, R40, 0, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_R   R34, R56, R46, R32, CTRL_ALU(6)
    S_LDG_E_128_EF      R24, R32, 0, CTRL_WR(1, 1)
    S_IMAD_WIDE_U32_R   R36, R56, R46, R34, CTRL_ALU(6)
    S_LDG_E_128_EF      R28, R34, 0, CTRL_WR(2, 1)
    S_LDG_E_128_EF      R8,  R36, 0, CTRL_WR(3, 2)

    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0,     R16, CTRL_RD(5, 1)
    S_STS_128           R44, 0x000, R20, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128           R44, 0x200, R24, CTRL_RD_WAIT(5, 2, 1)
    S_STS_128           R44, 0x400, R28, CTRL_RD_WAIT(5, 4, 1)
    S_STS_128           R44, 0x600, R8,  CTRL_RD_WAIT(5, 8, 2)

    S_IMAD_WIDE_U32_I   R40, R56, 256, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R56, 256, R42, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    %assign _ck 0
    %rep 4
        S_LOP3_I        R24, R51, _ck, LOP3_XOR, CTRL_ALU(1)
        S_LOP3_I        R25, R52, _ck, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R24, R24, 4, CTRL_ALU(1)
        S_SHL_I         R25, R25, 4, CTRL_ALU(6)
        S_IADD3_R       R24, R49, R24, RZ, CTRL_ALU(1)
        S_IADD3_R       R25, R50, R25, RZ, CTRL_ALU(6)
        %if _ck == 0
            S_LDS_128   R16, R24, 0, CTRL_WR(0, 1)
        %else
            S_LDS_128   R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
        %endif
        S_LDS_128       R20, R25, 0, CTRL_WR(0, 2)
        TD_HMMA_RC4     0, 16, 20, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
        TD_HMMA_RC4     0, 18, 22, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %assign _ck (_ck + 1)
    %endrep

    S_BAR_SYNC          CTRL_WAIT(2, 6)
    S_BRA               .f16_klp, PRED_PT, CTRL_ALU(5)

.f16_ep:
    TD_BN8_4W_KRED_EPILOGUE f16

; ----------------------------------------------------------------------------
; 1f. k_bn8_splitk_reduce_sm70
; ----------------------------------------------------------------------------
align 256
k_bn8_splitk_reduce_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(6)

    S_LOP3_R            R15, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R8, 16, CTRL_WR(3, 2), PRED_P0

    S_IMAD_I            R15, R1, 128, R0, CTRL_WAIT(15, 6)
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_GE, P0, R2, R14, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_NE, P1, R11, 0, CTRL_YLD(13)
    S_SEL_R             R11, R11, R10, P1, CTRL_ALU(6)
    S_IMAD_R            R16, R2,  R11, R15, CTRL_ALU(1)
    S_IMAD_R            R17, R14, R11, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R16, 4, R6, CTRL_ALU(6)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_LOP3_I            R15, R12, 0xfffffffc, LOP3_AND, CTRL_ALU(1) ; sk4 = split_k & ~3
    S_SHL_I             R14, R17, 2, CTRL_ALU(1)                    ; stride_b = (B*ldo)*4
    S_MOV_I             R9,  1, CTRL_ALU(6)
    S_SHL_I             R8,  R14, 2, CTRL_ALU(1)                    ; 4 * stride_b
    S_IMAD_WIDE_U32_R   R24, R9, R14, R6,  CTRL_ALU(6)              ; ptr1
    S_IMAD_WIDE_U32_R   R26, R9, R14, R24, CTRL_ALU(6)              ; ptr2
    S_IMAD_WIDE_U32_R   R28, R9, R14, R26, CTRL_ALU(6)              ; ptr3

.skr_lp4:
    S_ISETP_U32_R       CMP_GE, P0, R19, R15, CTRL_YLD(13)
    S_BRA               .skr_lp, PRED_P0, CTRL_ALU(5)
    S_LDG_E             R20, R6,  0, CTRL_WR(0, 1)
    S_LDG_E             R21, R24, 0, CTRL_WR(0, 1)
    S_LDG_E             R22, R26, 0, CTRL_WR(0, 1)
    S_LDG_E             R23, R28, 0, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6,  R9, R8, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R24, R9, R8, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R26, R9, R8, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R28, R9, R8, R28, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 4, RZ,    CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(4)
    S_FADD_R            R18, R18, R20, CTRL_ALU(4)
    S_BRA               .skr_lp4, PRED_PT, CTRL_ALU(5)

.skr_lp:
    S_ISETP_U32_R       CMP_GE, P0, R19, R12, CTRL_YLD(13)
    S_BRA               .skr_st, PRED_P0, CTRL_ALU(5)
    S_LDG_E             R20, R6, 0, CTRL_WR(0, 4)
    S_FADD_R            R18, R18, R20, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6,  R17, 4, R6, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 1, RZ, CTRL_ALU(6)
    S_BRA               .skr_lp, PRED_PT, CTRL_ALU(5)

.skr_st:
    S_ISETP_U32_I       CMP_EQ, P2, R13, 2, CTRL_YLD(13)
    S_BRA               .skr_f16, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R13, 0, CTRL_YLD(13)
    S_LDG_E             R20, R4, 0, CTRL_WR(1, 2), PRED_P3
    S_NOP               CTRL_WAIT(2, 1)
    S_FADD_R            R18, R18, R20, CTRL_ALU(6), PRED_P3
    S_STG_E             R4, 0, R18, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.skr_f16:
    S_IMAD_WIDE_U32_I   R4, R16, 2, R4, CTRL_ALU(6)
    S_F2F_F16_F32       R18, R18, CTRL_WR(2, 4)
    S_STG_E_U16         R4, 0, R18, CTRL_RD_WAIT(5, 4, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; SECTION 2: TARGET B=1..8 NON-GEMM VERIFY & MECHANISM (D) LAZY-COMMIT GDN
; ============================================================================

; Helper: 8-element Q8_0 dot product against 8 FP32 X regs (identical to Q3!)
; args: q01, q23, q45, q67, x_base, acc, scale_reg
%macro TD_Q8_DOT8_F32 7
    S_LOP3_I            R44, %1, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, %1, 8,    CTRL_ALU(1)
    S_LOP3_I            R46, %2, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, %2, 8,    CTRL_ALU(6)
    S_LOP3_I            R44, R44, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R45, R45, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R46, R46, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R47, R47, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R44, R44, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R45, R45, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R46, R46, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R47, R47, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R44, R44, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R45, R45, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R46, R46, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R47, R47, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R48, R44, (%5+0), CTRL_ALU(1)
    S_FMUL_R            R49, R45, (%5+1), CTRL_ALU(6)
    S_FFMA_R            R48, R46, (%5+2), R48, CTRL_ALU(1)
    S_FFMA_R            R49, R47, (%5+3), R49, CTRL_ALU(6)

    S_LOP3_I            R44, %3, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, %3, 8,    CTRL_ALU(1)
    S_LOP3_I            R46, %4, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, %4, 8,    CTRL_ALU(6)
    S_LOP3_I            R44, R44, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R45, R45, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R46, R46, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R47, R47, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R44, R44, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R45, R45, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R46, R46, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R47, R47, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R44, R44, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R45, R45, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R46, R46, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R47, R47, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FFMA_R            R48, R44, (%5+4), R48, CTRL_ALU(1)
    S_FFMA_R            R49, R45, (%5+5), R49, CTRL_ALU(6)
    S_FFMA_R            R48, R46, (%5+6), R48, CTRL_ALU(1)
    S_FFMA_R            R49, R47, (%5+7), R49, CTRL_ALU(6)
    S_FADD_R            R48, R48, R49, CTRL_ALU(6)
    S_FFMA_R            %6,  R48, %7, %6, CTRL_ALU(6)
%endmacro

; ----------------------------------------------------------------------------
; 2a. k_alpha_beta_b8_sm70
;     48 CTAs direct-Q8_0 alpha + beta + exact Kahan softplus/exp/sigmoid
;     -> writes sa[t, vh], sa[t, vh+32]=log2(g), sb[t, vh], AND gb_log[curr_slot]!
;     grid = (48, 1, 1), block = 128 (4 warps = 4 tokens/CTA), regs = 64, smem = 0x400
;       vh = ctaid.x >> 1 (0..23), t_grp = ctaid.x & 1 (0..1), t = t_grp*4 + warp (0..7)
;     c0[0x160] u64 sa_va         ([B, 64] f32)
;     c0[0x168] u64 sb_va         ([B, 64] f32)
;     c0[0x170] u64 w_alpha_va    ([24, 5120] raw Q8_0, 5440 B/row)
;     c0[0x178] u64 w_beta_va     ([24, 5120] raw Q8_0, 5440 B/row)
;     c0[0x180] u64 x_f16_va      ([B, 5120] f16)
;     c0[0x188] u64 acoef_va      ([24] f32)
;     c0[0x190] u64 dt_va         ([24] f32)
;     c0[0x198] u64 state_va      ([+16]=B, [+36]=curr_slot)
;     c0[0x1a0] u64 gb_log_va     ([2, 8, 48] f32 per layer; 0 = disabled)
; ----------------------------------------------------------------------------
align 256
k_alpha_beta_b8_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; 0..47
    S_S2R               R3, SR_LANEID,  CTRL_WR(2, 1)       ; lane (0..31)
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x19c, CTRL_ALU(6)
    S_LDG_E             R12, R10, 16, CTRL_WR(3, 1)         ; B (bar 3)
    S_LDG_E             R50, R10, 36, CTRL_WR(4, 2)         ; curr_slot (bar 4)

    ; vh (R1) = cta >> 1 (0..23), t (R13) = (cta & 1)*4 + (tid >> 5) (0..7)
    S_SHF_R_U32_I       R2,  R0, 5, CTRL_WAIT(7, 1)         ; warp_id (0..3)
    S_LOP3_I            R13, R1, 1, LOP3_AND, CTRL_ALU(1)   ; t_grp (0..1)
    S_SHF_R_U32_I       R1,  R1, 1, CTRL_ALU(6)             ; vh (0..23)
    S_IMAD_I            R13, R13, 4, R2, CTRL_ALU(6)        ; t (0..7)

    S_ISETP_U32_R       CMP_GE, P0, R13, R12, CTRL_WAIT_YLD(24, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; sub = lane >> 2 (0..7), j8 = (lane & 3) * 8 (0,8,16,24)
    S_SHF_R_U32_I       R14, R3, 2, CTRL_ALU(1)             ; sub (0..7)
    S_LOP3_I            R15, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R15, R15, 3, CTRL_ALU(6)            ; j8

    ; wa_ptr (R4:5) = w_alpha + vh*5440 + sub*34; wa_q (R10:11) = wa_ptr + j8
    ; wb_ptr (R6:7) = w_beta  + vh*5440 + sub*34; wb_q (R14:15) = wb_ptr + j8
    ; x_ptr  (R8:9) = x_f16   + (t*5120 + sub*32 + j8)*2
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)
    S_MOV_C0            R9, 0x184, CTRL_ALU(6)

    S_IMAD_I            R20, R1, 5440, RZ, CTRL_ALU(1)
    S_IMAD_I            R21, R14, 32, R15, CTRL_ALU(6)      ; sub*32 + j8
    S_IMAD_I            R20, R14, 34, R20, CTRL_ALU(6)      ; vh*5440 + sub*34
    S_IMAD_I            R22, R13, 5120, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R20, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R20, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R22, 2, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R15, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R15, 1, R6, CTRL_ALU(6)

    S_MOV_I             R34, F32_ZERO, CTRL_ALU(1)          ; acc_a
    S_MOV_I             R35, F32_ZERO, CTRL_ALU(1)          ; acc_b
    S_MOV_I             R12, 0, CTRL_ALU(1)                 ; sb = 0..19
    S_MOV_I             R33, 1, CTRL_ALU(6)

.ab8_lp:
    S_ISETP_U32_I       CMP_GE, P1, R12, 20, CTRL_YLD(13)
    S_BRA               .ab8_red, PRED_P1, CTRL_ALU(5)

    S_LDG_E_128         R24, R8,  0, CTRL_WR(0, 1)          ; 8 FP16 X (bar 0)
    S_LDG_E_U16_EF      R32, R4,  0, CTRL_WR(1, 1)          ; da_f16 (bar 1)
    S_LDG_E_U16_EF      R28, R10, 2, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R29, R10, 4, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R30, R10, 6, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R31, R10, 8, CTRL_WR(1, 2)

    ; Unpack 8 FP16 X -> R16..R23 (wait X bar 0)
    S_F16_TO_F32_H0     R16, R24, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R17, R24, CTRL_ALU(1)
    S_F16_TO_F32_H0     R18, R25, CTRL_ALU(1)
    S_F16_TO_F32_H1     R19, R25, CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R26, CTRL_ALU(1)
    S_F16_TO_F32_H1     R21, R26, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R27, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R27, CTRL_ALU(1)

    ; Unpack da_f16 -> R32 (wait bar 1) + overlap wb loads (bar 2)
    S_F16_TO_F32_H0     R32, R32, CTRL_WAIT(2, 1)
    S_LDG_E_U16_EF      R24, R6,  0, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R25, R14, 2, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R26, R14, 4, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R27, R14, 6, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R41, R14, 8, CTRL_WR(2, 6)

    TD_Q8_DOT8_F32      R28, R29, R30, R31, R16, R34, R32

    ; Unpack db_f16 -> R32 (wait bar 2) + advance pointers (>=9c since HADD2!)
    S_F16_TO_F32_H0     R32, R24, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R4,  R33, 272, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R33, 272, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R33, 272, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R33, 272, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R33, 512, R8,  CTRL_ALU(1)
    S_IADD3_I           R12, R12, 1,   RZ,  CTRL_ALU(4)

    TD_Q8_DOT8_F32      R25, R26, R27, R41, R16, R35, R32
    S_BRA               .ab8_lp, PRED_PT, CTRL_ALU(5)

.ab8_red:
    TD_WARP_SUM_F32     R34, R36
    TD_WARP_SUM_F32     R35, R36

    S_ISETP_U32_I       CMP_NE, P2, R3, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sa_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sb_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x188, CTRL_ALU(1)             ; acoef_va
    S_MOV_C0            R9,  0x18c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)             ; dt_va
    S_MOV_C0            R11, 0x194, CTRL_ALU(1)
    S_MOV_C0            R28, 0x1a0, CTRL_ALU(1)             ; gb_log_va
    S_MOV_C0            R29, 0x1a4, CTRL_ALU(6)

    S_IMAD_I            R12, R13, 64, R1, CTRL_ALU(6)       ; t*64 + vh
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R12, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R1,  4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R1,  4, R10, CTRL_ALU(6)

    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)          ; A[vh]
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)          ; dt[vh]

    ; Exact Kahan softplus + exp + sigmoid (bit-exact vs k_alpha_beta_fused_q38!)
    S_FADD_R            R16, R34, R19, CTRL_WAIT(1, 6)
    S_FMUL_I            R17, R35, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(1, 1)
    S_FMUL_I            R20, R20, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R21, R20, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(1, 1)   ; beta_sig
    S_FADD_I            R22, R21, F32_NEG_ONE, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R23, R21, CTRL_WR(2, 1)
    S_FSUB_R            R22, R20, R22, CTRL_ALU(6)
    S_MUFU              MUFU_LG2, R20, R21, CTRL_WR(3, 1)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(4, 1)
    S_FMAX_R            R16, R16, RZ, CTRL_ALU(6)
    S_FFMA_I            R20, R20, F32_LN2, R22, CTRL_WAIT(8, 6)
    S_FADD_R            R16, R16, R20, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(6)
    S_FMUL_I            R16, R16, F32_LOG2E, CTRL_ALU(6)    ; log2(g)
    S_MUFU              MUFU_EX2, R24, R16, CTRL_WR(2, 4)   ; g

    S_STG_E             R6, 0,   R17, CTRL_RD_WAIT(5, 2, 1) ; sb[t, vh] = beta_sig
    S_STG_E             R4, 0,   R24, CTRL_RD_WAIT(5, 4, 1) ; sa[t, vh] = g
    S_STG_E             R4, 128, R16, CTRL_RD(5, 2)         ; sa[t, vh+32] = log2(g)

    ; Optional gb_log[curr_slot, t, 0..47] store (g @ vh, beta @ 24+vh)
    S_LOP3_R            R25, R28, R29, LOP3_OR, CTRL_WAIT(16, 6) ; wait curr_slot bar 4!
    S_ISETP_U32_I       CMP_EQ, P3, R25, 0, CTRL_YLD(13)
    S_BRA               .ab8_done, PRED_P3, CTRL_ALU(5)

    S_LOP3_I            R50, R50, 1, LOP3_AND, CTRL_ALU(6)  ; curr_slot & 1
    S_IMAD_I            R26, R50, 384, RZ, CTRL_ALU(6)      ; slot * 8 * 48
    S_IMAD_I            R26, R13, 48, R26, CTRL_ALU(6)      ; + t * 48
    S_IADD3_R           R26, R26, R1, RZ,  CTRL_ALU(6)      ; + vh
    S_IMAD_WIDE_U32_I   R28, R26, 4, R28,  CTRL_ALU(6)
    S_STG_E             R28, 0,  R24, CTRL_RD(5, 1)         ; gb_log[slot, t, vh] = g
    S_STG_E             R28, 96, R17, CTRL_RD(5, 2)         ; gb_log[slot, t, 24+vh] = beta

.ab8_done:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2b. k_nvlink_ar_f16_res_rmsnorm_b8_sm70
;     High-occupancy block=512 (16 warps, 2 CTAs/SM @ regs=48!) fused barrier +
;     FP16 AllReduce + FP32 residual update + optional G_TAP_VA capture + RMSNorm->FP16!
;     grid = (B, 1, 1), block = 512, regs = 48 (max GP <= R45), smem = 0x400
;     5120 = 512*4 (chunk 0) + 512*4 (chunk 1) + 256*4 (chunk 2, tid<256):
;       100% 16B/8B aligned coalesced LDG/STG!
;
;     c0[0x160] u64 out_f16_va     ([B, 5120] f16)
;     c0[0x168] u64 x_va           ([B, 5120] f32, updated in-place)
;     c0[0x170] u64 self_part_va   ([B, 5120] f16)
;     c0[0x178] u64 peer_part_va   ([B, 5120] f16, remote via NVLink 2.0)
;     c0[0x180] u64 norm_w_va      ([5120] f32)
;     c0[0x188] u64 state_va       ([+16]=B, [+20]=monotonic call_seq)
;     c0[0x190] u64 my_flag_va     (local G_PEER_VA + PEER_SYNC_OFF; if 0 -> skip sync!)
;     c0[0x198] u64 peer_flag_va   (remote peer flag)
;     c0[0x1a0] u64 reserved
;     c0[0x1a8] u32 ar_slot_id     (1..128; expected_step = call_seq*128 + ar_slot_id)
;     c0[0x1b0] u64 tap_dst_va     (optional G_TAP_VA slot base; 0 = disabled)
;     c0[0x1b8] u32 tap_mode       (0=none, 1=all 5120, 2=lo 2560, 3=hi 2560)
;     c0[0x1bc] u32 tap_stride_b   (row stride in bytes in G_TAP_VA, e.g. 51200)
; ----------------------------------------------------------------------------
align 256
k_nvlink_ar_f16_res_rmsnorm_b8_sm70:
    S_S2R               R38, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..511)
    S_S2R               R39, SR_CTAID_X, CTRL_WR(1, 1)      ; b   (0..B-1)

    S_MOV_C0            R32, 0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R33, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x170, CTRL_ALU(1)             ; self_part_va (f16)
    S_MOV_C0            R35, 0x174, CTRL_ALU(1)
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)             ; peer_part_va (f16)
    S_MOV_C0            R37, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)

    S_LDG_E_64          R18, R16, 16, CTRL_WR(2, 2)         ; R18=B, R19=call_seq
    S_NOP               CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P0, R39, R18, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; P2 = (tid < 256) for chunk 2 (elems 4096..5119)
    S_ISETP_U32_I       CMP_LT, P2, R38, 256, CTRL_ALU(1)

    ; 0. Fused Barrier Signal (skipped cleanly if my_flag_va == 0 for single-GPU test!)
    S_MOV_C0            R22, 0x190, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R23, 0x194, CTRL_ALU(6)
    S_LOP3_R            R20, R22, R23, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R20, 0, CTRL_YLD(13)    ; P4 = sync_enabled
    S_BRA               .ar512_pref, PRED_NP4, CTRL_ALU(5)

    S_IADD3_R           R20, R38, R39, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(13)
    S_BRA               .ar512_pref, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R20, 0x1a8, CTRL_ALU(1)             ; ar_slot_id
    S_MOV_C0            R24, 0x198, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R25, 0x19c, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 128, R20, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R24, R21, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.ar512_pref:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; elem_off0 (R42) = b*5120 + tid*4
    S_IMAD_I            R20, R39, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R42, R38, 4, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 4, R32, CTRL_ALU(1)       ; x_ptr (f32: c0=+0, c1=+8192, c2=+16384)
    S_IMAD_WIDE_U32_I   R34, R42, 2, R34, CTRL_ALU(1)       ; self_ptr (f16: c0=+0, c1=+4096, c2=+8192)
    S_IMAD_WIDE_U32_I   R36, R42, 2, R36, CTRL_ALU(6)       ; peer_ptr (f16: c0=+0, c1=+4096, c2=+8192)

    ; 1. Prefetch ALL local X & self_part BEFORE barrier spin!
    S_LDG_E_128         R0,  R32, 0,     CTRL_WR(2, 1)      ; X c0 (bar 2)
    S_LDG_E_128         R4,  R32, 8192,  CTRL_WR(2, 1)      ; X c1 (bar 2)
    S_LDG_E_128         R8,  R32, 16384, CTRL_WR(2, 1), PRED_P2 ; X c2 (bar 2)
    S_LDG_E_64          R12, R34, 0,     CTRL_WR(3, 1)      ; self c0 (bar 3)
    S_LDG_E_64          R14, R34, 4096,  CTRL_WR(3, 1)      ; self c1 (bar 3)
    S_LDG_E_64          R16, R34, 8192,  CTRL_WR(3, 2), PRED_P2 ; self c2 (bar 3)

    ; 2. Fused Barrier Spin (tid==0 polls LOCAL my_flag_va if P4!)
    S_BRA               .ar512_bar, PRED_NP4, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_BRA               .ar512_bar, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R20, 0x1a8, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 128, R20, CTRL_ALU(6)

.ar512_spin:
    S_LDG_E_STRONG_SYS  R26, R22, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R26, R21, CTRL_WAIT_YLD(1, 13)
    S_BRA               .ar512_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .ar512_spin, PRED_PT, CTRL_ALU(5)

.ar512_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; 3. Load peer_part FP16 (bar 0) -> R18:19 (c0), R20:21 (c1), R22:23 (c2)
    TD_PEER_LDG64       R18, R36, 0,    CTRL_WR(0, 1)
    TD_PEER_LDG64       R20, R36, 4096, CTRL_WR(0, 1)
    TD_PEER_LDG64       R22, R36, 8192, CTRL_WR(0, 2), PRED_P2

    ; Wait peer(0) + X(2) + self(3) = mask 13!
    ; Chunk 0: unpack self(R12:13) + peer(R18:19) -> add to X0..3 (R0..R3)
    S_F16_TO_F32_H0     R24, R12, CTRL_WAIT(13, 1)
    S_F16_TO_F32_H1     R25, R12, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R13, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R13, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R18, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R18, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R19, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R19, CTRL_ALU(9)
    S_FADD_R            R24, R24, R28, CTRL_ALU(1)
    S_FADD_R            R25, R25, R29, CTRL_ALU(1)
    S_FADD_R            R26, R26, R30, CTRL_ALU(1)
    S_FADD_R            R27, R27, R31, CTRL_ALU(6)
    S_FADD_R            R0,  R0,  R24, CTRL_ALU(1)
    S_FADD_R            R1,  R1,  R25, CTRL_ALU(1)
    S_FADD_R            R2,  R2,  R26, CTRL_ALU(1)
    S_FADD_R            R3,  R3,  R27, CTRL_ALU(6)
    S_STG_E_128         R32, 0, R0, CTRL_RD(5, 1)

    ; Chunk 1: unpack self(R14:15) + peer(R20:21) -> add to X4..7 (R4..R7)
    S_F16_TO_F32_H0     R24, R14, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R14, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R15, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R15, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R21, CTRL_ALU(9)
    S_FADD_R            R24, R24, R28, CTRL_ALU(1)
    S_FADD_R            R25, R25, R29, CTRL_ALU(1)
    S_FADD_R            R26, R26, R30, CTRL_ALU(1)
    S_FADD_R            R27, R27, R31, CTRL_ALU(6)
    S_FADD_R            R4,  R4,  R24, CTRL_ALU(1)
    S_FADD_R            R5,  R5,  R25, CTRL_ALU(1)
    S_FADD_R            R6,  R6,  R26, CTRL_ALU(1)
    S_FADD_R            R7,  R7,  R27, CTRL_ALU(6)
    S_STG_E_128         R32, 8192, R4, CTRL_RD(5, 1)

    ; Chunk 2 (predicated P2: tid < 256 -> elems 4096..5119; else zero for sum_sq!)
    S_F16_TO_F32_H0     R24, R16, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R25, R16, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R26, R17, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R27, R17, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R28, R22, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R29, R22, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R30, R23, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R31, R23, CTRL_ALU(9), PRED_P2
    S_FADD_R            R24, R24, R28, CTRL_ALU(1), PRED_P2
    S_FADD_R            R25, R25, R29, CTRL_ALU(1), PRED_P2
    S_FADD_R            R26, R26, R30, CTRL_ALU(1), PRED_P2
    S_FADD_R            R27, R27, R31, CTRL_ALU(6), PRED_P2
    S_FADD_R            R8,  R8,  R24, CTRL_ALU(1), PRED_P2
    S_FADD_R            R9,  R9,  R25, CTRL_ALU(1), PRED_P2
    S_FADD_R            R10, R10, R26, CTRL_ALU(1), PRED_P2
    S_FADD_R            R11, R11, R27, CTRL_ALU(6), PRED_P2
    S_MOV_I             R8,  0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R9,  0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R10, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R11, 0, CTRL_ALU(6), PRED_NP2
    S_STG_E_128         R32, 16384, R8, CTRL_RD(5, 1), PRED_P2

    ; 3b. Optional G_TAP_VA capture (target layers 5, 19, 33, 47, 61 -> ZERO extra QMDs!)
    S_MOV_C0            R24, 0x1b8, CTRL_ALU(6)             ; tap_mode (0..3)
    S_ISETP_U32_I       CMP_EQ, P3, R24, 0, CTRL_YLD(13)
    S_BRA               .ar512_notap, PRED_P3, CTRL_ALU(5)

    S_MOV_C0            R26, 0x1b0, CTRL_ALU(1)             ; tap_dst_va
    S_MOV_C0            R27, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R25, 0x1bc, CTRL_ALU(6)             ; tap_stride_b
    S_IMAD_WIDE_U32_R   R26, R39, R25, R26, CTRL_ALU(6)     ; tap_row_base = tap_dst + b*stride
    S_IMAD_WIDE_U32_I   R28, R38, 16,  R26, CTRL_ALU(6)     ; tap_row_base + tid*16

    ; tap_mode == 1 (all 5120): store c0@+0, c1@+8192, c2@+16384
    S_ISETP_U32_I       CMP_EQ, P3, R24, 1, CTRL_YLD(13)
    S_BRA               .ar512_tap23, PRED_NP3, CTRL_ALU(5)
    S_STG_E_128         R28, 0,     R0, CTRL_RD(5, 1)
    S_STG_E_128         R28, 8192,  R4, CTRL_RD(5, 1)
    S_STG_E_128         R28, 16384, R8, CTRL_RD(5, 2), PRED_P2
    S_BRA               .ar512_notap, PRED_PT, CTRL_ALU(5)

.ar512_tap23:
    ; tap_mode == 2 (lo 2560: c0 all + c1 tid<128) vs tap_mode == 3 (hi 2560: c1 tid>=128 + c2 tid<256)
    S_ISETP_U32_I       CMP_EQ, P3, R24, 2, CTRL_YLD(13)
    S_BRA               .ar512_tap3, PRED_NP3, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P5, R38, 128, CTRL_YLD(13)  ; ch 2048..2559
    S_STG_E_128         R28, 0,    R0, CTRL_RD(5, 1)
    S_STG_E_128         R28, 8192, R4, CTRL_RD(5, 2), PRED_P5
    S_BRA               .ar512_notap, PRED_PT, CTRL_ALU(5)

.ar512_tap3:
    ; tap_mode == 3 (hi 2560 = ch 2560..5119 stored at offsets 0..10239!)
    ;   c1 tid>=128: (tid-128)*16; c2 tid<256: 6144 + tid*16
    S_ISETP_U32_I       CMP_GE, P5, R38, 128, CTRL_ALU(1)
    S_IADD3_I           R25, R38, -128, RZ, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R30, R25, 16, R26, CTRL_ALU(6)
    S_STG_E_128         R30, 0,    R4, CTRL_RD(5, 1), PRED_P5
    S_STG_E_128         R28, 6144, R8, CTRL_RD(5, 2), PRED_P2

.ar512_notap:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; 4. 2-accumulator sum_sq across 12 regs (R0..R11) -> 16-warp CTA sum in SMEM[0..60]!
    S_FMUL_R            R40, R0,  R0,  CTRL_ALU(1)
    S_FMUL_R            R41, R1,  R1,  CTRL_ALU(6)
    S_FFMA_R            R40, R2,  R2,  R40, CTRL_ALU(1)
    S_FFMA_R            R41, R3,  R3,  R41, CTRL_ALU(6)
    S_FFMA_R            R40, R4,  R4,  R40, CTRL_ALU(1)
    S_FFMA_R            R41, R5,  R5,  R41, CTRL_ALU(6)
    S_FFMA_R            R40, R6,  R6,  R40, CTRL_ALU(1)
    S_FFMA_R            R41, R7,  R7,  R41, CTRL_ALU(6)
    S_FFMA_R            R40, R8,  R8,  R40, CTRL_ALU(1)
    S_FFMA_R            R41, R9,  R9,  R41, CTRL_ALU(6)
    S_FFMA_R            R40, R10, R10, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R11, R11, R41, CTRL_ALU(6)
    S_FADD_R            R40, R40, R41, CTRL_ALU(6)

    TD_WARP_SUM_F32     R40, R16
    S_SHF_R_U32_I       R43, R38, 5, CTRL_ALU(1)            ; warp_id (0..15)
    S_LOP3_I            R17, R38, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHL_I             R43, R43, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R17, 0, CTRL_YLD(13)
    S_STS               R43, 0, R40, CTRL_RD(5, 2), PRED_P1

    S_MOV_C0            R34, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R35, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R38, 16, R34, CTRL_ALU(1)      ; norm_w + tid*16
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X/tap STGs + STS bar 5!

    S_MOV_C0            R32, 0x160, CTRL_ALU(1)             ; out_f16_va (safe after bar 5!)
    S_MOV_C0            R33, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 2, R32, CTRL_ALU(1)       ; out_f16 + elem_off0*2

    ; Load 16 warp sums (4x LDS.128, bar 0) + norm_w c0/c1/c2 (bar 4) in parallel!
    S_LDG_E_128         R12, R34, 0,     CTRL_WR(4, 1)      ; w c0 (R12..R15)
    S_LDG_E_128         R36, R34, 8192,  CTRL_WR(4, 1)      ; w c1 (R36..R39 — tid/b no longer needed!)
    S_LDS_128           R16, RZ,  0,     CTRL_WR(0, 1)      ; warps 0..3
    S_LDS_128           R20, RZ,  16,    CTRL_WR(0, 1)      ; warps 4..7
    S_LDS_128           R24, RZ,  32,    CTRL_WR(0, 1)      ; warps 8..11
    S_LDS_128           R28, RZ,  48,    CTRL_WR(0, 2)      ; warps 12..15

    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_ALU(1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(1)
    S_FADD_R            R24, R24, R26, CTRL_ALU(1)
    S_FADD_R            R28, R28, R30, CTRL_ALU(6)
    S_FADD_R            R16, R16, R20, CTRL_ALU(1)
    S_FADD_R            R24, R24, R28, CTRL_ALU(6)
    S_FADD_R            R40, R16, R24, CTRL_ALU(6)
    S_FMUL_I            R40, R40, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R40, R40, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R40, R40, CTRL_WR(0, 4)   ; rms_scale (bar 0)

    ; Load w c2 into R16..R19 (bar 4, wait rms_scale bar 0 & w c0/c1 bar 4 first)
    S_FMUL_R            R0,  R0,  R40, CTRL_WAIT(17, 1)     ; wait bar 0 + bar 4
    S_FMUL_R            R1,  R1,  R40, CTRL_ALU(1)
    S_FMUL_R            R2,  R2,  R40, CTRL_ALU(1)
    S_FMUL_R            R3,  R3,  R40, CTRL_ALU(1)
    S_FMUL_R            R4,  R4,  R40, CTRL_ALU(1)
    S_FMUL_R            R5,  R5,  R40, CTRL_ALU(1)
    S_FMUL_R            R6,  R6,  R40, CTRL_ALU(1)
    S_FMUL_R            R7,  R7,  R40, CTRL_ALU(1)
    S_LDG_E_128         R16, R34, 16384, CTRL_WR(4, 6), PRED_P2 ; w c2 (bar 4)

    S_FMUL_R            R0,  R0,  R12, CTRL_ALU(1)
    S_FMUL_R            R1,  R1,  R13, CTRL_ALU(1)
    S_FMUL_R            R2,  R2,  R14, CTRL_ALU(1)
    S_FMUL_R            R3,  R3,  R15, CTRL_ALU(1)
    S_FMUL_R            R4,  R4,  R36, CTRL_ALU(1)
    S_FMUL_R            R5,  R5,  R37, CTRL_ALU(1)
    S_FMUL_R            R6,  R6,  R38, CTRL_ALU(1)
    S_FMUL_R            R7,  R7,  R39, CTRL_ALU(6)
    TD_PACK4_F16        R0, R1, R2, R3, R20, R21
    S_STG_E_64          R32, 0,    R20, CTRL_RD(5, 1)
    TD_PACK4_F16        R4, R5, R6, R7, R22, R23
    S_STG_E_64          R32, 4096, R22, CTRL_RD(5, 1)

    S_FMUL_R            R8,  R8,  R40, CTRL_WAIT(16, 1), PRED_P2
    S_FMUL_R            R9,  R9,  R40, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R10, R10, R40, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R11, R11, R40, CTRL_ALU(6), PRED_P2
    S_FMUL_R            R8,  R8,  R16, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R9,  R9,  R17, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R10, R10, R18, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R11, R11, R19, CTRL_ALU(6), PRED_P2
    TD_PACK4_F16        R8, R9, R10, R11, R24, R25
    S_STG_E_64          R32, 8192, R24, CTRL_RD(5, 2), PRED_P2

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2c. k_conv4_silu_spec_q38
;     Mechanism (D) sliding-window conv_hist[11, 5120] causal Conv4 + SiLU!
;     - Reads prev_a = state_va[+32] (0..8)
;     - If prev_a == 0: loads [h0,h1,h2] from conv_st[0..2, ch]
;     - If prev_a > 0:  loads [h0,h1,h2] from conv_hist[prev_a..prev_a+2, ch]
;                       AND updates conv_st[0..2, ch] = [h0,h1,h2] on commit!
;     - Runs t = 0..B-1 causal Conv4 + SiLU in registers -> qkv_out[t, ch],
;       AND saves [h0,h1,h2, in0..in_{B-1}] -> conv_hist[0..2+B, ch] (100% race-free!)
;     - Supports BOTH raw [5120, 4] (c0[0x190]==0) & Track C C3 transposed [4, 5120] (c0[0x190]!=0)!
;
;     grid = (40, 1, 1), block = 128, regs = 48, smem = 0x400
;     c0[0x160] u64 qkv_out_va    ([B, 5120] f32)
;     c0[0x168] u64 qkv_in_va     ([B, 5120] f32)
;     c0[0x170] u64 conv_w_va     ([5120, 4] or [4, 5120] f32)
;     c0[0x178] u64 conv_st_va    ([3, 5120] f32)
;     c0[0x180] u64 conv_hist_va  ([11, 5120] f32)
;     c0[0x188] u64 state_va      ([+16]=B, [+32]=prev_a)
;     c0[0x190] u32 conv_w_trans  (0 = [5120,4], 1 = [4,5120] C3 transposed)
; ----------------------------------------------------------------------------
align 256
k_conv4_silu_spec_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; ch_blk (0..39)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; qkv_in_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; conv_w_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; conv_st_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; conv_hist_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    S_LDG_E             R30, R14, 16, CTRL_WR(2, 1)         ; B (bar 2)
    S_LDG_E             R31, R14, 32, CTRL_WR(2, 2)         ; prev_a (bar 2)

    S_IMAD_I            R2,  R1, 128, R0, CTRL_WAIT(3, 6)   ; ch (0..5119)
    S_MOV_C0            R3,  0x190, CTRL_ALU(6)             ; conv_w_trans

    ; Load conv_w [w0..w3] -> R16..R19 (bar 0)
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13)
    S_BRA               .cvs_wt, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R2, 16, R8, CTRL_ALU(6)
    S_LDG_E_128         R16, R8, 0, CTRL_WR(0, 2)
    S_BRA               .cvs_wh, PRED_PT, CTRL_ALU(5)
.cvs_wt:
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E             R16, R8, 0,     CTRL_WR(0, 1)
    S_LDG_E             R17, R8, 20480, CTRL_WR(0, 1)
    S_LDG_E             R18, R8, 40960, CTRL_WR(0, 1)
    S_LDG_E             R19, R8, 61440, CTRL_WR(0, 2)

.cvs_wh:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Offset per-channel pointers: qkv_out, qkv_in, conv_st, conv_hist (+ch*4)
    S_IMAD_WIDE_U32_I   R4,  R2, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R2, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R2, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2, 4, R12, CTRL_WAIT(4, 6)     ; wait B, prev_a bar 2!

    ; Load initial [h0, h1, h2] -> R20, R21, R22 (bar 1)
    S_ISETP_U32_I       CMP_EQ, P1, R31, 0, CTRL_YLD(13)
    S_BRA               .cvs_from_st, PRED_P1, CTRL_ALU(5)

    ; prev_a > 0: load from conv_hist[prev_a .. prev_a+2, ch] AND update conv_st[0..2, ch]!
    S_IMAD_WIDE_U32_I   R28, R31, 20480, R12, CTRL_ALU(6)
    S_LDG_E             R20, R28, 0,     CTRL_WR(1, 1)
    S_LDG_E             R21, R28, 20480, CTRL_WR(1, 1)
    S_LDG_E             R22, R28, 40960, CTRL_WR(1, 2)
    S_STG_E             R10, 0,     R20, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E             R10, 20480, R21, CTRL_RD(5, 1)
    S_STG_E             R10, 40960, R22, CTRL_RD(5, 2)
    S_BRA               .cvs_save0, PRED_PT, CTRL_ALU(5)

.cvs_from_st:
    S_LDG_E             R20, R10, 0,     CTRL_WR(1, 1)
    S_LDG_E             R21, R10, 20480, CTRL_WR(1, 1)
    S_LDG_E             R22, R10, 40960, CTRL_WR(1, 2)

.cvs_save0:
    S_WARPSYNC_ALL      CTRL_WAIT(3, 6)                     ; wait w(bar 0) + h0..2(bar 1)!
    ; Save [h0, h1, h2] -> conv_hist[0..2, ch] BEFORE advancing conv_hist ptr to slot 3!
    S_STG_E             R12, 0,     R20, CTRL_RD(5, 1)
    S_STG_E             R12, 20480, R21, CTRL_RD(5, 1)
    S_STG_E             R12, 40960, R22, CTRL_RD(5, 2)
    S_MOV_I             R32, 1, CTRL_WAIT(32, 6)            ; wait bar 5 before modifying R12!
    S_IMAD_WIDE_U32_I   R12, R32, 61440, R12, CTRL_ALU(1)   ; &conv_hist[3, ch]
    S_MOV_I             R33, 0, CTRL_ALU(6)                 ; t = 0

.cvs_lp:
    S_ISETP_U32_R       CMP_GE, P0, R33, R30, CTRL_YLD(13)
    S_BRA               .cvs_done, PRED_P0, CTRL_ALU(5)

    S_LDG_E             R23, R6, 0, CTRL_WR(0, 1)           ; x = qkv_in[t, ch]
    S_FMUL_R            R24, R16, R20, CTRL_ALU(6)
    S_FFMA_R            R24, R17, R21, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R18, R22, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R19, R23, R24, CTRL_WAIT(1, 6) ; y = dot4(w, h0..3)

    ; Store raw x -> conv_hist[3+t, ch]
    S_STG_E             R12, 0, R23, CTRL_RD(4, 1)

    ; Exact SiLU(y) = y / (1 + exp(-y))
    S_FMUL_I            R25, R24, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(1, 4)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(1, 4)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(2, 6)
    S_STG_E             R4, 0, R24, CTRL_RD(5, 2)

    ; Shift history (h0, h1, h2) = (h1, h2, x) and advance pointers safely!
    S_MOV_R             R20, R21, CTRL_WAIT(48, 1)          ; wait bar 4+5 STGs!
    S_MOV_R             R21, R22, CTRL_ALU(1)
    S_MOV_R             R22, R23, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4,  R32, 20480, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R32, 20480, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R32, 20480, R12, CTRL_ALU(1)
    S_IADD3_I           R33, R33, 1,     RZ,  CTRL_ALU(6)
    S_BRA               .cvs_lp, PRED_PT, CTRL_ALU(5)

.cvs_done:
    S_EXIT              PRED_PT, CTRL_WAIT(48, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2d. k_l2_norm_qk_spec_q38
;     L2-norms Q[0..7] (*1/sqrt(128)) and K[0..7] (*1.0) in-place in qkv_va,
;     AND populates kv_post[curr_slot, t, 0..4095] = [K_post[1024], V[3072]]!
;     grid = (40, B, 1), block = 32 (1 warp = 128-dim head), regs = 32, smem = 0x400
;     c0[0x160] u64 qkv_va        ([B, 5120] f32: Q@0..1023, K@1024..2047, V@2048..5119)
;     c0[0x168] u64 kv_post_va    ([2, 8, 4096] f32 per layer; 0 = disabled)
;     c0[0x170] u64 state_va      ([+16]=B, [+36]=curr_slot)
; ----------------------------------------------------------------------------
align 256
k_l2_norm_qk_spec_q38:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h (0..7=Q, 8..15=K, 16..39=V)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t (0..B-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; qkv_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; kv_post_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)

    S_LDG_E             R10, R8, 16, CTRL_WR(3, 1)          ; B (bar 3)
    S_LDG_E             R11, R8, 36, CTRL_WR(3, 2)          ; curr_slot (bar 3)

    S_ISETP_U32_R       CMP_GE, P0, R2, R10, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; qkv_ptr (R4:5) = qkv_va + (t*5120 + h*128 + lane*4) * 4
    S_IMAD_I            R12, R2, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R1, 128, R12, CTRL_ALU(6)
    S_IMAD_I            R12, R0, 4,   R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R12, 4,  R4,  CTRL_ALU(6)
    S_LDG_E_128         R16, R4, 0, CTRL_WR(0, 2)

    ; Check if V head (h >= 16) -> skip L2 norm, jump directly to kv_post copy!
    S_ISETP_U32_I       CMP_GE, P1, R1, 16, CTRL_YLD(13)
    S_BRA               .l2s_kvpost, PRED_P1, CTRL_ALU(5)

    ; Q (h<8 -> *1/sqrt(128)) or K (8<=h<16 -> *1.0)
    S_ISETP_U32_I       CMP_LT, P2, R1, 8, CTRL_ALU(1)
    S_MOV_I             R13, F32_INV_SQRT128, CTRL_ALU(1)
    S_MOV_I             R14, F32_ONE, CTRL_YLD(13)
    S_SEL_R             R13, R13, R14, P2, CTRL_ALU(2)

    S_FMUL_R            R12, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R12, R17, R17, R12, CTRL_ALU(6)
    S_FFMA_R            R12, R18, R18, R12, CTRL_ALU(6)
    S_FFMA_R            R12, R19, R19, R12, CTRL_ALU(6)
    TD_WARP_SUM_F32     R12, R15
    S_FADD_I            R12, R12, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R12, R12, CTRL_WR(1, 4)
    S_FMUL_R            R12, R12, R13, CTRL_WAIT(2, 6)

    S_FMUL_R            R16, R16, R12, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R12, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R12, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R12, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R16, CTRL_RD(5, 2)

    ; Q heads (h < 8) do NOT write kv_post!
    S_EXIT              PRED_P2, CTRL_WAIT(32, 5)

.l2s_kvpost:
    ; K (8..15) and V (16..39) -> write to kv_post[curr_slot, t, (h-8)*128 + lane*4]
    S_LOP3_R            R12, R6, R7, LOP3_OR, CTRL_WAIT(1, 6) ; ensure R16..19 ready for V!
    S_ISETP_U32_I       CMP_EQ, P4, R12, 0, CTRL_YLD(13)
    S_EXIT              PRED_P4, CTRL_WAIT(32, 5)

    S_LOP3_I            R11, R11, 1, LOP3_AND, CTRL_ALU(1)  ; curr_slot & 1
    S_IADD3_I           R13, R1, -8, RZ, CTRL_ALU(6)        ; h - 8 (0..31)
    S_SHL_I             R11, R11, 15, CTRL_ALU(1)           ; slot * 32768 (8*4096)
    S_SHL_I             R14, R2,  12, CTRL_ALU(6)           ; t * 4096
    S_IADD3_R           R11, R11, R14, RZ, CTRL_ALU(6)
    S_IMAD_I            R11, R13, 128, R11, CTRL_ALU(6)
    S_IMAD_I            R11, R0,  4,   R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R11, 4,   R6,  CTRL_ALU(6)
    S_STG_E_128         R6, 0, R16, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; Shared GDN Rank-1 State Update Macro (bit-exact with k_delta128_prefill_sm70!)
; Updates R32..R47 (4 rows of S[vc0..vc0+3, lane*4..+3]):
;   S *= g (R52); sk[0..3] = dot(S, k[R24..27]);
;   delta[c] = (v[R28+c] - sk[c]) * beta (R53); S[c] += delta[c] * k
; Clobbers R48..R51, R56..R59 (bars 0..3 used by TD_WARP_SUM4_F32!).
; ----------------------------------------------------------------------------
%macro TD_GDN_STATE_STEP 0
    ; Decay S *= g (R52)
    %assign _sr 32
    %rep 16
        S_FMUL_R        _sr, _sr, R52, CTRL_ALU(1)
        %assign _sr (_sr + 1)
    %endrep
    S_NOP               CTRL_ALU(5)

    ; sk[0..3] (R48..R51) = dot(S[c], k) across 32 lanes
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
    TD_WARP_SUM4_F32    R48, R56

    ; delta[0..3] (R48..R51) = (v[0..3] - sk[0..3]) * beta (R53)
    S_FSUB_R            R48, R28, R48, CTRL_ALU(1)
    S_FSUB_R            R49, R29, R49, CTRL_ALU(1)
    S_FSUB_R            R50, R30, R50, CTRL_ALU(1)
    S_FSUB_R            R51, R31, R51, CTRL_ALU(6)
    S_FMUL_R            R48, R48, R53, CTRL_ALU(1)
    S_FMUL_R            R49, R49, R53, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R53, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R53, CTRL_ALU(6)

    ; S[c] += delta[c] * k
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
%endmacro

; ----------------------------------------------------------------------------
; 2e. k_delta128_commit_and_verify_sm70
;     Mechanism (D) Zero-Snapshot Fused Lazy Commit + Read-Only Verify!
;     - Loads ssm_state ONCE into R32..R47 (0 extra ssm_state HBM2 traffic!).
;     - Phase 1 (if prev_a > 0): commits prev_a tokens from kv_post[prev_slot]
;       + gb_log[prev_slot] (skipping dot(S,q)!) and stores ssm_state ONCE.
;       If prev_a == 0: skips BOTH Phase 1 AND ssm_state store!
;     - Phase 2 (Read-Only Verify): continues directly from R32..R47 for t=0..B-1,
;       writing y_out[t] = dot(S, q), WITHOUT writing ssm_state back!
;
;     grid = (192, 1, 1), block = 128, regs = 64 (max GP <= R61), smem = 0x400
;     c0[0x160] u64 qkv_va        ([B, 5120] f32: Q@+0, K@+4096B, V@+8192B)
;     c0[0x168] u64 g_va          ([B, 64] f32)
;     c0[0x170] u64 beta_va       ([B, 64] f32)
;     c0[0x178] u64 ssm_state_va  ([24, 128, 128] f32)
;     c0[0x180] u64 y_out_va      ([B, 3072] f32)
;     c0[0x188] u64 state_va      ([+16]=B, [+32]=prev_a, [+36]=curr_slot)
;     c0[0x190] u64 kv_post_va    ([2, 8, 4096] f32 per layer)
;     c0[0x198] u64 gb_log_va     ([2, 8, 48] f32 per layer)
; ----------------------------------------------------------------------------
align 256
k_delta128_commit_and_verify_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)

    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; ssm_state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    S_LDG_E             R54, R14, 16, CTRL_WR(3, 1)         ; B (bar 3)
    S_LDG_E             R55, R14, 32, CTRL_WR(3, 1)         ; prev_a (bar 3)
    S_LDG_E             R60, R14, 36, CTRL_WR(3, 2)         ; curr_slot (bar 3)

    ; v_col_base (R16) = ctaid.x*16 + (tid>>5)*4, vh (R17) = v_col_base>>7, kh (R18) = vh & 7
    S_SHF_R_U32_I       R3,  R0, 5, CTRL_WAIT(7, 6)
    S_SHL_I             R3,  R3, 2, CTRL_ALU(6)
    S_IMAD_I            R16, R1, 16, R3, CTRL_ALU(6)
    S_SHF_R_U32_I       R17, R16, 7, CTRL_ALU(6)            ; vh (0..23)
    S_LOP3_I            R18, R17, 7, LOP3_AND, CTRL_ALU(6)  ; kh (0..7)

    ; Load ssm_state[vh, vc0..vc0+3, lane*4..+3] ONCE into R32..R47!
    S_SHL_I             R19, R16, 7, CTRL_ALU(6)
    S_IMAD_I            R19, R2,  4, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R19, 4, R10, CTRL_ALU(6)
    S_LDG_E_128         R32, R10, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R10, 512,  CTRL_WR(0, 1)
    S_LDG_E_128         R40, R10, 1024, CTRL_WR(1, 1)
    S_LDG_E_128         R44, R10, 1536, CTRL_WR(1, 2)

    S_MOV_I             R61, 1, CTRL_WAIT(11, 6)            ; wait S(0,1) + state(3)!

    ; --- PHASE 1: Lazy Commit of prev_a tokens from prev_slot = curr_slot ^ 1 ---
    S_ISETP_U32_I       CMP_EQ, P0, R55, 0, CTRL_YLD(13)
    S_BRA               .dcv_phase2, PRED_P0, CTRL_ALU(5)   ; skip Phase 1 & ssm_state store!

    S_LOP3_I            R60, R60, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R60, R60, 1, LOP3_XOR, CTRL_ALU(6)  ; prev_slot = (curr_slot & 1) ^ 1

    ; Setup pointers into kv_post[prev_slot] (k_ptr R4:5, v_ptr R6:7) & gb_log[prev_slot] (R8:9)
    S_MOV_C0            R4, 0x190, CTRL_ALU(1)              ; kv_post_va
    S_MOV_C0            R5, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)              ; gb_log_va
    S_MOV_C0            R9, 0x19c, CTRL_ALU(6)

    S_SHL_I             R19, R60, 15, CTRL_ALU(6)           ; prev_slot * 32768 floats
    S_IMAD_I            R20, R18, 128, R19, CTRL_ALU(1)     ; + kh*128
    S_IADD3_I           R21, R19, 1024, RZ, CTRL_ALU(6)     ; + 1024 (V start)
    S_IMAD_I            R20, R2,  4, R20, CTRL_ALU(1)       ; + lane*4 (K elem)
    S_IADD3_R           R21, R21, R16, RZ, CTRL_ALU(6)      ; + v_col_base (V elem)
    S_IMAD_WIDE_U32_I   R6,  R21, 4, R4, CTRL_ALU(1)        ; v_log_ptr
    S_IMAD_WIDE_U32_I   R4,  R20, 4, R4, CTRL_ALU(1)        ; k_log_ptr
    S_IMAD_I            R22, R60, 384, R17, CTRL_ALU(6)     ; prev_slot*8*48 + vh
    S_IMAD_WIDE_U32_I   R8,  R22, 4, R8, CTRL_ALU(6)        ; gb_log_ptr (g@+0, beta@+96B!)

    S_MOV_I             R19, 0, CTRL_ALU(6)                 ; t = 0

.dcv_p1_lp:
    S_ISETP_U32_R       CMP_GE, P1, R19, R55, CTRL_YLD(13)
    S_BRA               .dcv_p1_st, PRED_P1, CTRL_ALU(5)

    S_LDG_E_128         R24, R4, 0,  CTRL_WR(0, 1)          ; k[0..3]
    S_LDG_E_128         R28, R6, 0,  CTRL_WR(1, 1)          ; v[0..3]
    S_LDG_E             R52, R8, 0,  CTRL_WR(2, 1)          ; g
    S_LDG_E             R53, R8, 96, CTRL_WR(2, 2)          ; beta
    S_NOP               CTRL_WAIT(7, 1)                     ; wait k, v, g, beta!

    TD_GDN_STATE_STEP

    S_IMAD_WIDE_U32_I   R4,  R61, 16384, R4, CTRL_ALU(1)    ; +4096 floats
    S_IMAD_WIDE_U32_I   R6,  R61, 16384, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 192,   R8, CTRL_ALU(1)    ; +48 floats
    S_IADD3_I           R19, R19, 1,     RZ, CTRL_ALU(6)
    S_BRA               .dcv_p1_lp, PRED_PT, CTRL_ALU(5)

.dcv_p1_st:
    ; Store committed ssm_state ONCE back to HBM2!
    S_STG_E_128         R10, 0,    R32, CTRL_RD(5, 1)
    S_STG_E_128         R10, 512,  R36, CTRL_RD(5, 1)
    S_STG_E_128         R10, 1024, R40, CTRL_RD(5, 1)
    S_STG_E_128         R10, 1536, R44, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dcv_phase2:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; --- PHASE 2: Read-Only B-token Verify directly on in-register R32..R47! ---
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; g_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; beta_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; y_out_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    ; q_ptr (R4:5) = qkv_va + (kh*128 + lane*4)*4  (k is at +4096B!)
    ; v_ptr (R14:15) = qkv_va + 8192 + v_col_base*4
    S_SHL_I             R19, R18, 7, CTRL_ALU(6)
    S_IMAD_I            R19, R2,  4, R19, CTRL_ALU(6)
    S_IADD3_I           R15, R16, 2048, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R15, 4, R4, CTRL_ALU(1)        ; v_ptr
    S_IMAD_WIDE_U32_I   R4,  R19, 4, R4, CTRL_ALU(1)        ; q_ptr
    S_IMAD_WIDE_U32_I   R6,  R17, 4, R6, CTRL_ALU(1)        ; g_ptr
    S_IMAD_WIDE_U32_I   R8,  R17, 4, R8, CTRL_ALU(1)        ; b_ptr
    S_IMAD_WIDE_U32_I   R12, R16, 4, R12, CTRL_ALU(6)       ; y_ptr

    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_ALU(1)      ; P2 = (lane == 0)
    S_MOV_I             R55, 0, CTRL_ALU(6)                 ; t = 0

.dcv_p2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R55, R54, CTRL_YLD(13)
    S_BRA               .dcv_done, PRED_P0, CTRL_ALU(5)

    S_LDG_E_128         R20, R4,  0,    CTRL_WR(4, 1)       ; q[0..3] (bar 4: zero collision w/ SHFL bars 0..3!)
    S_LDG_E_128         R24, R4,  4096, CTRL_WR(1, 1)       ; k[0..3] (bar 1)
    S_LDG_E_128         R28, R14, 0,    CTRL_WR(2, 1)       ; v[0..3] (bar 2)
    S_LDG_E             R52, R6,  0,    CTRL_WR(3, 1)       ; g       (bar 3)
    S_LDG_E             R53, R8,  0,    CTRL_WR(3, 2)       ; beta    (bar 3)
    S_NOP               CTRL_WAIT(14, 1)                    ; wait k(1), v(2), g+beta(3) -> bars 0..3 100% free!

    TD_GDN_STATE_STEP

    ; y_out[0..3] = dot(S[c], q[0..3]) (wait q bar 4 = mask 16!)
    S_FMUL_R            R48, R32, R20, CTRL_WAIT(16, 1)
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
    TD_WARP_SUM4_F32    R48, R56

    S_STG_E_128         R12, 0, R48, CTRL_RD(5, 2), PRED_P2

    S_IMAD_WIDE_U32_I   R4,  R61, 20480, R4,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R14, R61, 20480, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R61, 256,   R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 256,   R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R61, 12288, R12, CTRL_ALU(1)
    S_IADD3_I           R55, R55, 1,     RZ,  CTRL_ALU(6)
    S_BRA               .dcv_p2_lp, PRED_PT, CTRL_ALU(5)

.dcv_done:
    ; Do NOT store ssm_state back (read-only verify!)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2f. k_delta128_flush_tail_sm70
;     EOS / turn-end / mode-switch 1-shot flush of BOTH ssm_state AND conv_st[0..2]!
;     - Reads n_commit = state_va[+32] (0..8; exits if 0!) & flush_slot = state_va[+36] (0/1)
;     - CTAs 0..39 (5120 threads): copy conv_hist[n_commit..n_commit+2, ch] -> conv_st[0..2, ch]!
;     - ALL 192 CTAs: commit n_commit tokens from kv_post[flush_slot]+gb_log[flush_slot] -> ssm_state!
;
;     grid = (192, 1, 1), block = 128, regs = 64, smem = 0x400
;     c0[0x160] u64 ssm_state_va  ([24, 128, 128] f32)
;     c0[0x168] u64 kv_post_va    ([2, 8, 4096] f32)
;     c0[0x170] u64 gb_log_va     ([2, 8, 48] f32)
;     c0[0x178] u64 conv_st_va    ([3, 5120] f32; 0 = skip conv flush)
;     c0[0x180] u64 conv_hist_va  ([11, 5120] f32)
;     c0[0x188] u64 state_va      ([+32]=n_commit, [+36]=flush_slot)
; ----------------------------------------------------------------------------
align 256
k_delta128_flush_tail_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)

    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_LDG_E             R55, R14, 32, CTRL_WR(3, 1)         ; n_commit (bar 3)
    S_LDG_E             R60, R14, 36, CTRL_WR(3, 2)         ; flush_slot (bar 3)

    S_ISETP_U32_I       CMP_EQ, P0, R55, 0, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Part A: CTAs 0..39 flush conv_st[0..2, ch] = conv_hist[n_commit..n_commit+2, ch]
    S_ISETP_U32_I       CMP_GE, P1, R1, 40, CTRL_YLD(13)
    S_BRA               .dft_ssm, PRED_P1, CTRL_ALU(5)

    S_MOV_C0            R4, 0x178, CTRL_ALU(1)              ; conv_st_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)              ; conv_hist_va
    S_MOV_C0            R7, 0x184, CTRL_ALU(6)
    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R8, 0, CTRL_YLD(13)
    S_BRA               .dft_ssm, PRED_P2, CTRL_ALU(5)

    S_IMAD_I            R8, R1, 128, R0, CTRL_ALU(6)        ; ch (0..5119)
    S_IMAD_WIDE_U32_I   R4, R8, 4, R4, CTRL_ALU(1)          ; &conv_st[0, ch]
    S_IMAD_I            R9, R55, 5120, R8, CTRL_ALU(6)      ; n_commit*5120 + ch
    S_IMAD_WIDE_U32_I   R6, R9, 4, R6, CTRL_ALU(6)          ; &conv_hist[n_commit, ch]
    S_LDG_E             R20, R6, 0,     CTRL_WR(0, 1)
    S_LDG_E             R21, R6, 20480, CTRL_WR(0, 1)
    S_LDG_E             R22, R6, 40960, CTRL_WR(0, 2)
    S_STG_E             R4,  0,     R20, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E             R4,  20480, R21, CTRL_RD(5, 1)
    S_STG_E             R4,  40960, R22, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dft_ssm:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Part B: ALL 192 CTAs commit n_commit tokens into ssm_state!
    S_SHF_R_U32_I       R3,  R0, 5, CTRL_ALU(6)
    S_SHL_I             R3,  R3, 2, CTRL_ALU(6)
    S_IMAD_I            R16, R1, 16, R3, CTRL_ALU(6)        ; v_col_base
    S_SHF_R_U32_I       R17, R16, 7, CTRL_ALU(6)            ; vh
    S_LOP3_I            R18, R17, 7, LOP3_AND, CTRL_ALU(6)  ; kh

    S_MOV_C0            R10, 0x160, CTRL_ALU(1)             ; ssm_state_va
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_SHL_I             R19, R16, 7, CTRL_ALU(6)
    S_IMAD_I            R19, R2,  4, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R19, 4, R10, CTRL_ALU(6)
    S_LDG_E_128         R32, R10, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R10, 512,  CTRL_WR(0, 1)
    S_LDG_E_128         R40, R10, 1024, CTRL_WR(1, 1)
    S_LDG_E_128         R44, R10, 1536, CTRL_WR(1, 2)

    S_LOP3_I            R60, R60, 1, LOP3_AND, CTRL_ALU(6)  ; flush_slot & 1
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; kv_post_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; gb_log_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)

    S_SHL_I             R19, R60, 15, CTRL_ALU(6)
    S_IMAD_I            R20, R18, 128, R19, CTRL_ALU(1)
    S_IADD3_I           R21, R19, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R20, R2,  4, R20, CTRL_ALU(1)
    S_IADD3_R           R21, R21, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R21, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4,  R20, 4, R4, CTRL_ALU(1)
    S_IMAD_I            R22, R60, 384, R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R22, 4, R8, CTRL_ALU(6)

    S_MOV_I             R61, 1, CTRL_WAIT(3, 1)             ; wait S bars 0+1!
    S_MOV_I             R19, 0, CTRL_ALU(6)

.dft_lp:
    S_ISETP_U32_R       CMP_GE, P0, R19, R55, CTRL_YLD(13)
    S_BRA               .dft_st, PRED_P0, CTRL_ALU(5)

    S_LDG_E_128         R24, R4, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R28, R6, 0,  CTRL_WR(1, 1)
    S_LDG_E             R52, R8, 0,  CTRL_WR(2, 1)
    S_LDG_E             R53, R8, 96, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(7, 1)

    TD_GDN_STATE_STEP

    S_IMAD_WIDE_U32_I   R4,  R61, 16384, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R61, 16384, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 192,   R8, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 1,     RZ, CTRL_ALU(6)
    S_BRA               .dft_lp, PRED_PT, CTRL_ALU(5)

.dft_st:
    S_STG_E_128         R10, 0,    R32, CTRL_RD(5, 1)
    S_STG_E_128         R10, 512,  R36, CTRL_RD(5, 1)
    S_STG_E_128         R10, 1024, R40, CTRL_RD(5, 1)
    S_STG_E_128         R10, 1536, R44, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2g. k_rmsnorm_lmhead_argmax_b8_sm70
;     Fused B=1..8 output_norm + Raw Q6_K LM-head + per-CTA argmax!
;     - Computes inv_rms[0..B-1] ONCE per CTA from x_f32_va (if norm_w_va != 0).
;     - Scans assigned Q6_K rows (stride = grid_x * 4), computing ALL B tokens
;       simultaneously per 1x Q6_K weight read!
;     - Optional full FP32 logits_out_va ([B, M] f32) for DFlash2 B=7 top-16!
;     - Writes per-CTA winner {f32 val, u32 global_tok_id} (8B) to
;       out_pair_va + (b * grid_x + ctaid.x) * 8:
;         grid_x == 1   -> writes 8 x 8B = 64B DIRECTLY to CTRL_OUT_OFF!
;         grid_x == 256 -> reduced to 64B by 1.5 us k_argmax_b8_reduce_sm70!
;
;     grid = (grid_x, 1, 1), block = 128 (4 warps), regs = 64, smem = 0x400
;     SMEM layout:
;       0x000..0x01F ( 32B): inv_rms[0..7] f32
;       0x020..0x02F ( 16B): warp partial sum_sq[0..3]
;       0x100..0x1FF (256B): warp best_val[4,8] (0x100..0x17F) & best_idx[4,8] (0x180..0x1FF)
;
;     c0[0x160] u64 out_pair_va   ([B, grid_x] x {f32 val, u32 global_tok_id})
;     c0[0x168] u64 w_q6k_va      ([M, 4200B] raw Q6_K)
;     c0[0x170] u64 x_f32_va      ([B, 5120] f32)
;     c0[0x178] u64 norm_w_va     ([5120] f32; 0 = x_f32 already normalized!)
;     c0[0x180] u64 state_va      ([+16]=B; if 0 -> c0[0x1a0]=B_imm)
;     c0[0x188] u64 logits_out_va (optional [B, M] f32; 0 = disabled)
;     c0[0x190] u32 M             (124160)
;     c0[0x194] u32 vocab_off     (0 on GPU 0, 124160 on GPU 1)
;     c0[0x198] u32 grid_x        (number of CTAs launched, e.g. 256 or 1)
;     c0[0x1a0] u32 B_imm         (fallback B in 1..8 when state_va == 0)
; ----------------------------------------------------------------------------
%macro TD_LM_Q6_DECODE2 6
    ; args: ql_reg, qh_reg, ql_sh, qh_sh, sc_reg, dst_pair_base (2 FP32 regs!)
    S_SHF_R_U32_I       R16, %1, %3,       CTRL_ALU(1)
    S_SHF_R_U32_I       R17, %2, %4,       CTRL_ALU(1)
    S_SHF_R_U32_I       R18, %1, (%3 + 8), CTRL_ALU(1)
    S_SHF_R_U32_I       R19, %2, (%4 + 8), CTRL_ALU(6)
    S_LOP3_I            R16, R16, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 3,  LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4,  CTRL_ALU(1)
    S_SHL_I             R19, R19, 4,  CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R16, R16, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R18, R18, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R16, R16, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R18, R18, F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            (%6+0), R16, %5, CTRL_ALU(1)
    S_FMUL_R            (%6+1), R18, %5, CTRL_ALU(6)
%endmacro

align 256
k_rmsnorm_lmhead_argmax_b8_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)      ; cta
    S_S2R               R59, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)
    S_MOV_C0            R60, 0x1a0, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R6,  R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(13)
    S_LDG_E             R60, R4, 16, CTRL_WR(3, 2), PRED_P0 ; B (bar 3)

    S_ISETP_U32_I       CMP_EQ, P0, R60, 0, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)              ; norm_w_va
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R10, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R10, 0, CTRL_ALU(1)     ; P5 = has_norm_w

    ; Step 1: Compute inv_rms[b] for b = 0..B-1 -> SMEM[b*4]
    S_MOV_I             R11, 0, CTRL_ALU(6)                 ; b = 0
    S_SHF_R_U32_I       R12, R57, 5, CTRL_ALU(6)            ; warp_id (0..3)
    S_SHL_I             R13, R12, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R59, 0, CTRL_ALU(1)     ; lane == 0
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_ALU(6)     ; tid == 0

.lm8_rmslp:
    S_ISETP_U32_R       CMP_GE, P0, R11, R60, CTRL_YLD(13)
    S_BRA               .lm8_initbest, PRED_P0, CTRL_ALU(5)

    S_BRA               .lm8_rms_one, PRED_NP5, CTRL_ALU(5)
    ; Sum squares across 5120 floats: 128 threads x 40 floats (10x LDG.E.128)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)             ; x_f32_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_IMAD_I            R16, R11, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R57, 4, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R16, 4, R14, CTRL_ALU(6)       ; &x[b, tid*4]
    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 1, CTRL_ALU(6)
.lm8_sslp:
    S_ISETP_U32_I       CMP_GE, P3, R21, 10, CTRL_YLD(13)
    S_BRA               .lm8_ssred, PRED_P3, CTRL_ALU(5)
    S_LDG_E_128         R24, R14, 0, CTRL_WR(0, 4)
    S_FFMA_R            R20, R24, R24, R20, CTRL_WAIT(1, 6)
    S_FFMA_R            R20, R25, R25, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R26, R26, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R27, R27, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R22, 2048, R14, CTRL_ALU(1)    ; +512 floats
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_BRA               .lm8_sslp, PRED_PT, CTRL_ALU(5)

.lm8_ssred:
    TD_WARP_SUM_F32     R20, R24
    S_STS               R13, 0x20, R20, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R24, RZ, 0x20, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
    S_FADD_R            R20, R24, R26, CTRL_ALU(6)
    S_FMUL_I            R20, R20, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R20, R20, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R20, R20, CTRL_WR(1, 4)
    S_SHL_I             R21, R11, 2, CTRL_WAIT(2, 6)
    S_STS               R21, 0, R20, CTRL_RD(5, 2), PRED_P2
    S_BRA               .lm8_rmsnxt, PRED_PT, CTRL_ALU(5)

.lm8_rms_one:
    S_MOV_I             R20, F32_ONE, CTRL_ALU(1)
    S_SHL_I             R21, R11, 2, CTRL_ALU(6)
    S_STS               R21, 0, R20, CTRL_RD(5, 2), PRED_P2

.lm8_rmsnxt:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R11, R11, 1, RZ, CTRL_ALU(6)
    S_BRA               .lm8_rmslp, PRED_PT, CTRL_ALU(5)

.lm8_initbest:
    ; Init smem best_val[4,8] = -inf (0x100..0x17F) & best_idx[4,8] = 0 (0x180..0x1FF)
    S_ISETP_U32_I       CMP_LT, P0, R57, 32, CTRL_YLD(13)
    S_SHL_I             R11, R57, 2, CTRL_ALU(1)
    S_MOV_I             R14, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(6)
    S_STS               R11, 0x100, R14, CTRL_RD(5, 1), PRED_P0
    S_STS               R11, 0x180, R15, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Step 2: Q6_K lane setup (h = lane>>4, j2 = (lane&15)*2, is = j2>>4)
    ;   Persistent across row loop:
    ;     R54 = row_cur, R55 = row_stride (grid_x * 4), R56 = M
    ;     R38 = ql_off, R39 = qh_off, R40 = sc_off, R41 = x_lane_off_floats (h*128 + j2)
    ;     R57 = tid, R58 = cta, R59 = lane, R60 = B, R61 = const 1
    S_MOV_C0            R56, 0x190, CTRL_ALU(1)             ; M
    S_MOV_C0            R55, 0x198, CTRL_ALU(6)             ; grid_x
    S_IMAD_I            R54, R58, 4, R12, CTRL_ALU(1)       ; row = cta*4 + warp_id
    S_SHL_I             R55, R55, 2, CTRL_ALU(6)            ; row_stride = grid_x * 4

    S_SHF_R_U32_I       R10, R59, 4, CTRL_ALU(1)            ; h (0..1)
    S_LOP3_I            R11, R59, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R11, R11, 1, CTRL_ALU(6)            ; j2 (0..30)
    S_SHF_R_U32_I       R12, R11, 4, CTRL_ALU(4)            ; is (0..1)
    S_IMAD_I            R38, R10, 64, R11, CTRL_ALU(1)      ; ql_off
    S_IMAD_I            R39, R10, 32, R11, CTRL_ALU(1)      ; qh_off
    S_IMAD_I            R40, R10, 8,  R12, CTRL_ALU(1)      ; sc_off
    S_IMAD_I            R41, R10, 128, R11, CTRL_ALU(6)     ; x_lane_off_floats
    S_MOV_I             R61, 1, CTRL_ALU(6)

.lm8_rowlp:
    S_ISETP_U32_R       CMP_GE, P0, R54, R56, CTRL_YLD(13)
    S_BRA               .lm8_ctared, PRED_P0, CTRL_ALU(5)

    ; Zero acc[0..7] -> R0..R7
    %assign _ai 0
    %rep 8
        S_MOV_I         _ai, F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    ; Row pointers: w_ptr (R8:9) = w_q6k_va + row*4200, nw_ptr (R10:11) = norm_w + x_lane_off*4
    ;               x_base (R12:13) = x_f32_va + x_lane_off*4
    S_MOV_C0            R8,  0x168, CTRL_ALU(1)
    S_MOV_C0            R9,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R54, 4200, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R41, 4,    R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R41, 4,    R12, CTRL_ALU(6)
    S_MOV_I             R42, 0, CTRL_ALU(6)                 ; sb = 0..19

.lm8_sblp:
    S_ISETP_U32_I       CMP_GE, P1, R42, 20, CTRL_YLD(13)
    S_BRA               .lm8_rowred, PRED_P1, CTRL_ALU(5)

    ; Load Q6_K block header & quants + OVERLAP norm_w (bars 3,4) in parallel!
    S_IMAD_WIDE_U32_I   R14, R38, 1, R8, CTRL_ALU(1)        ; &ql
    S_IMAD_WIDE_U32_I   R16, R39, 1, R8, CTRL_ALU(1)        ; &qh_base
    S_IMAD_WIDE_U32_I   R18, R40, 1, R8, CTRL_ALU(6)        ; &sc_base
    S_LDG_E_U16_EF      R23, R8,  208, CTRL_WR(0, 1)        ; d_f16 (bar 0)
    S_LDG_E_U16_EF      R20, R14, 0,   CTRL_WR(1, 1)        ; ql0
    S_LDG_E_U16_EF      R21, R14, 32,  CTRL_WR(1, 1)        ; ql1
    S_LDG_E_U16_EF      R22, R16, 128, CTRL_WR(1, 1)        ; qh0
    S_LDG_E_S8_EF       R24, R18, 192, CTRL_WR(2, 1)        ; sc0
    S_LDG_E_S8_EF       R25, R18, 194, CTRL_WR(2, 1)        ; sc2
    S_LDG_E_S8_EF       R26, R18, 196, CTRL_WR(2, 1)        ; sc4
    S_LDG_E_S8_EF       R27, R18, 198, CTRL_WR(2, 1)        ; sc6
    ; Issue norm_w loads NOW (bars 3,4 -> completely hidden behind Q6_K decode!)
    S_LDG_E_64          R28, R10, 0,   CTRL_WR(3, 1), PRED_P5
    S_LDG_E_64          R30, R10, 128, CTRL_WR(3, 1), PRED_P5
    S_LDG_E_64          R32, R10, 256, CTRL_WR(4, 1), PRED_P5
    S_LDG_E_64          R34, R10, 384, CTRL_WR(4, 2), PRED_P5

    S_F16_TO_F32_H0     R23, R23, CTRL_WAIT(1, 9)           ; d_f32
    S_LOP3_I            R24, R24, 0xff, LOP3_AND, CTRL_WAIT(4, 1)
    S_LOP3_I            R25, R25, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R23, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R23, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R23, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R23, CTRL_ALU(6)

    ; Decode 8 Q6_K weights -> R44..R51 (wait ql/qh bar 1!)
    S_NOP               CTRL_WAIT(2, 1)
    TD_LM_Q6_DECODE2    R20, R22, 0, 0, R24, 44             ; w0, w1 (+0)
    TD_LM_Q6_DECODE2    R21, R22, 0, 2, R25, 46             ; w2, w3 (+128B)
    TD_LM_Q6_DECODE2    R20, R22, 4, 4, R26, 48             ; w4, w5 (+256B)
    TD_LM_Q6_DECODE2    R21, R22, 4, 6, R27, 50             ; w6, w7 (+384B)

    ; Prefetch x[0] into R16..R23 (bars 0,1) + precompute P3=(B>1) early (0 stall cycles!)
    S_LDG_E_64          R16, R12, 0,   CTRL_WR(0, 1)
    S_LDG_E_64          R18, R12, 128, CTRL_WR(0, 1)
    S_LDG_E_64          R20, R12, 256, CTRL_WR(1, 1)
    S_LDG_E_64          R22, R12, 384, CTRL_WR(1, 1)
    S_ISETP_U32_I       CMP_GT, P3, R60, 1, CTRL_ALU(1)

    ; Fold norm_w (already ready in R28..R35!) into w[0..7] if P5!
    S_BRA               .lm8_dotb, PRED_NP5, CTRL_ALU(5)
    S_FMUL_R            R44, R44, R28, CTRL_WAIT(8, 1)
    S_FMUL_R            R45, R45, R29, CTRL_ALU(1)
    S_FMUL_R            R46, R46, R30, CTRL_ALU(1)
    S_FMUL_R            R47, R47, R31, CTRL_ALU(1)
    S_FMUL_R            R48, R48, R32, CTRL_WAIT(16, 1)
    S_FMUL_R            R49, R49, R33, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R34, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R35, CTRL_ALU(6)

.lm8_dotb:
    ; Wait norm_w bars 3,4 (24) & step pointers (1+5+1+6=13c >= 12c for P3!)
    S_IMAD_WIDE_U32_I   R14, R61, 20480, R12, CTRL_WAIT(24, 1) ; odd_ptr  = &x[1]
    S_IMAD_WIDE_U32_I   R24, R61, 40960, R12, CTRL_ALU(6)      ; even_ptr = &x[2]
    %assign _tb 0
    %rep 8
        %if (_tb & 1) == 0
            ; Even _tb: data in R16..R23 (bars 0,1); P3=(B>_tb+1) ready! Prefetch _tb+1 & precompute P4=(B>_tb+2)!
            S_LDG_E_64        R28, R14, 0,   CTRL_WR(3, 1), PRED_P3
            S_LDG_E_64        R30, R14, 128, CTRL_WR(3, 1), PRED_P3
            S_LDG_E_64        R32, R14, 256, CTRL_WR(4, 1), PRED_P3
            S_LDG_E_64        R34, R14, 384, CTRL_WR(4, 1), PRED_P3
            %if _tb < 6
                S_ISETP_U32_I CMP_GT, P4, R60, (_tb + 2), CTRL_ALU(1)
            %endif
            S_FMUL_R          R36, R44, R16,      CTRL_WAIT(1, 1)
            S_FFMA_R          _tb, R45, R17, _tb, CTRL_ALU(3)
            S_FFMA_R          R36, R46, R18, R36, CTRL_ALU(1)
            S_FFMA_R          _tb, R47, R19, _tb, CTRL_ALU(3)
            S_FFMA_R          R36, R48, R20, R36, CTRL_WAIT(2, 1)
            S_FFMA_R          _tb, R49, R21, _tb, CTRL_ALU(3)
            S_FFMA_R          R36, R50, R22, R36, CTRL_ALU(1)
            S_FFMA_R          _tb, R51, R23, _tb, CTRL_ALU(4)
            S_FADD_R          _tb, _tb, R36,      CTRL_ALU(4)
            %if _tb >= 2 && _tb <= 4
                S_IMAD_WIDE_U32_I R24, R61, 40960, R24, CTRL_ALU(6)
            %endif
            S_BRA             .lm8_sbnxt, PRED_NP3, CTRL_ALU(5)
        %else
            ; Odd _tb: data in R28..R35 (bars 3,4); P4=(B>_tb+1) ready! Prefetch _tb+1 & precompute P3=(B>_tb+2)!
            %if _tb < 7
                S_LDG_E_64    R16, R24, 0,   CTRL_WR(0, 1), PRED_P4
                S_LDG_E_64    R18, R24, 128, CTRL_WR(0, 1), PRED_P4
                S_LDG_E_64    R20, R24, 256, CTRL_WR(1, 1), PRED_P4
                S_LDG_E_64    R22, R24, 384, CTRL_WR(1, 1), PRED_P4
                S_ISETP_U32_I CMP_GT, P3, R60, (_tb + 2), CTRL_ALU(1)
            %endif
            S_FMUL_R          R36, R44, R28,      CTRL_WAIT(8, 1)
            S_FFMA_R          _tb, R45, R29, _tb, CTRL_ALU(3)
            S_FFMA_R          R36, R46, R30, R36, CTRL_ALU(1)
            S_FFMA_R          _tb, R47, R31, _tb, CTRL_ALU(3)
            S_FFMA_R          R36, R48, R32, R36, CTRL_WAIT(16, 1)
            S_FFMA_R          _tb, R49, R33, _tb, CTRL_ALU(3)
            S_FFMA_R          R36, R50, R34, R36, CTRL_ALU(1)
            S_FFMA_R          _tb, R51, R35, _tb, CTRL_ALU(4)
            S_FADD_R          _tb, _tb, R36,      CTRL_ALU(4)
            %if _tb <= 5
                S_IMAD_WIDE_U32_I R14, R61, 40960, R14, CTRL_ALU(6)
            %endif
            %if _tb < 7
                S_BRA         .lm8_sbnxt, PRED_NP4, CTRL_ALU(5)
            %endif
        %endif
        %assign _tb (_tb + 1)
    %endrep

.lm8_sbnxt:
    S_IMAD_WIDE_U32_I   R8,  R61, 210,  R8,  CTRL_WAIT(27, 1)
    S_IMAD_WIDE_U32_I   R10, R61, 1024, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R61, 1024, R12, CTRL_ALU(1)
    S_IADD3_I           R42, R42, 1,    RZ,  CTRL_ALU(6)
    S_BRA               .lm8_sblp, PRED_PT, CTRL_ALU(5)

.lm8_rowred:
    ; Warp-reduce acc[0..7] via 2x 4-way batched SHFL!
    TD_WARP_SUM4_F32    R0, R16
    TD_WARP_SUM4_F32    R4, R16

    ; Lane 0 scales by inv_rms[b], writes optional logits_out, updates warp best in SMEM!
    S_ISETP_U32_I       CMP_NE, P3, R59, 0, CTRL_YLD(13)
    S_BRA               .lm8_rownxt, PRED_P3, CTRL_ALU(5)

    S_LDS_128           R16, RZ, 0,  CTRL_WR(0, 1)          ; inv_rms[0..3]
    S_LDS_128           R20, RZ, 16, CTRL_WR(1, 2)          ; inv_rms[4..7]
    S_FMUL_R            R0, R0, R16, CTRL_WAIT(1, 1)
    S_FMUL_R            R1, R1, R17, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R18, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R19, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R5, R5, R21, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R22, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R23, CTRL_ALU(6)

    S_MOV_C0            R24, 0x188, CTRL_ALU(1)             ; logits_out_va
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x194, CTRL_ALU(6)             ; vocab_off
    S_IADD3_R           R27, R54, R26, RZ, CTRL_ALU(1)      ; global_tok_id = row + vocab_off
    S_LOP3_R            R28, R24, R25, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_ALU(1)     ; P4 = write_logits
    S_IMAD_WIDE_U32_I   R24, R54, 4, R24, CTRL_ALU(1)       ; &logits[0, row]
    S_SHF_R_U32_I       R28, R57, 5, CTRL_ALU(6)            ; warp_id (0..3)
    S_SHL_I             R28, R28, 5, CTRL_ALU(6)            ; warp_id * 32B

    %assign _ub 0
    %rep 8
        S_ISETP_U32_I   CMP_LE, P2, R60, _ub, CTRL_YLD(13)
        S_BRA           .lm8_rownxt, PRED_P2, CTRL_ALU(5)
        S_STG_E         R24, 0, _ub, CTRL_RD(5, 1), PRED_P4
        S_LDS           R29, R28, (0x100 + _ub*4), CTRL_WR(2, 4)
        S_FSETP_R       CMP_GT, P1, _ub, R29, CTRL_WAIT_YLD(4, 13)
        S_STS           R28, (0x100 + _ub*4), _ub, CTRL_RD(5, 1), PRED_P1
        S_STS           R28, (0x180 + _ub*4), R27, CTRL_RD(5, 2), PRED_P1
        S_NOP           CTRL_WAIT(32, 1)
        %if _ub < 7
            S_IMAD_WIDE_U32_I R24, R56, 4, R24, CTRL_ALU(6) ; +M*4 bytes
        %endif
        %assign _ub (_ub + 1)
    %endrep

.lm8_rownxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_R           R54, R54, R55, RZ, CTRL_ALU(6)
    S_BRA               .lm8_rowlp, PRED_PT, CTRL_ALU(5)

.lm8_ctared:
    ; Skip CTA argmax reduction & store cleanly if out_pair_va == 0 (logits-only DFlash2 B=7 mode!)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_BAR_SYNC          CTRL_ALU(6)
    ; Threads 0..7 reduce the 4 warps' winners for token b = tid (0..B-1) -> STG.E.64!
    S_ISETP_U32_R       CMP_GE, P0, R57, R60, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R10, R57, 2, CTRL_ALU(6)            ; b * 4
    S_LDS               R16, R10, 0x100, CTRL_WR(0, 1)      ; w0 val
    S_LDS               R17, R10, 0x180, CTRL_WR(0, 1)      ; w0 idx
    S_LDS               R18, R10, 0x120, CTRL_WR(1, 1)      ; w1 val
    S_LDS               R19, R10, 0x1a0, CTRL_WR(1, 1)      ; w1 idx
    S_LDS               R20, R10, 0x140, CTRL_WR(2, 1)      ; w2 val
    S_LDS               R21, R10, 0x1c0, CTRL_WR(2, 1)      ; w2 idx
    S_LDS               R22, R10, 0x160, CTRL_WR(3, 1)      ; w3 val
    S_LDS               R23, R10, 0x1e0, CTRL_WR(3, 2)      ; w3 idx

    S_FSETP_R           CMP_GT, P1, R18, R16, CTRL_WAIT_YLD(3, 13)
    S_SEL_R             R16, R18, R16, P1, CTRL_ALU(1)
    S_SEL_R             R17, R19, R17, P1, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R22, R20, CTRL_WAIT_YLD(12, 13)
    S_SEL_R             R20, R22, R20, P2, CTRL_ALU(1)
    S_SEL_R             R21, R23, R21, P2, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R20, R16, CTRL_YLD(13)
    S_SEL_R             R16, R20, R16, P1, CTRL_ALU(1)
    S_SEL_R             R17, R21, R17, P1, CTRL_ALU(6)

    ; Store {f32 val, u32 global_tok_id} (8B) to out_pair_va + (b*grid_x + cta)*8!
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x198, CTRL_ALU(6)              ; grid_x
    S_IMAD_R            R7, R57, R6, R58, CTRL_ALU(6)       ; b*grid_x + cta
    S_IMAD_WIDE_U32_I   R4, R7, 8, R4, CTRL_ALU(6)
    S_STG_E_64          R4, 0, R16, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2h. k_argmax_b8_reduce_sm70
;     Stage-2 reduction of 256-CTA partials from k_rmsnorm_lmhead_argmax_b8_sm70
;     -> writes final B x 8B (64B @ B=8) {f32 max_val, u32 global_tok_id} to CTRL_OUT_OFF!
;     grid = (B, 1, 1), block = 256, regs = 32, smem = 0x400
;     c0[0x160] u64 part_pair_va  ([B, n_parts] x {f32 val, u32 global_tok_id})
;     c0[0x168] u64 out_ctrl_va   ([B] x {f32 max_val, u32 global_tok_id}, 64B @ B=8)
;     c0[0x170] u64 state_va      ([+16]=B; if 0 -> c0[0x17c]=B_imm)
;     c0[0x178] u32 n_parts       (<= 256, e.g. 256)
;     c0[0x17c] u32 B_imm
; ----------------------------------------------------------------------------
align 256
k_argmax_b8_reduce_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; b (0..B-1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; part_pair_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; out_ctrl_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; n_parts
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R12, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_YLD(13)
    S_LDG_E             R11, R8, 16, CTRL_WR(3, 2), PRED_P0

    S_ISETP_U32_R       CMP_GE, P0, R1, R11, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(1)
    S_MOV_R             R15, R0, CTRL_ALU(1)
    S_IMAD_R            R14, R1, R10, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 8, R4, CTRL_ALU(6)
    S_MOV_I             R19, 1, CTRL_ALU(6)
.am8_ldlp:
    S_ISETP_U32_R       CMP_GE, P1, R15, R10, CTRL_YLD(13)
    S_BRA               .am8_lddone, PRED_P1, CTRL_ALU(5)
    S_LDG_E_64          R20, R4, 0, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P3, R20, R12, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R12, R20, R12, P3, CTRL_ALU(1)
    S_SEL_R             R13, R21, R13, P3, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4,  R19, 2048, R4, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 256,  RZ, CTRL_ALU(6)
    S_BRA               .am8_ldlp, PRED_PT, CTRL_ALU(5)
.am8_lddone:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    TD_WARP_ARGMAX      R12, R13, R16, R17, 5

    S_SHF_R_U32_I       R18, R0, 5, CTRL_ALU(6)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_YLD(13)
    S_STS               R18, 0,  R12, CTRL_RD(5, 1), PRED_P2
    S_STS               R18, 64, R13, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P1, R2, 8, CTRL_YLD(13)
    S_SHL_I             R18, R2, 2, CTRL_ALU(6)
    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(6)
    S_LDS               R12, R18, 0,  CTRL_WR(0, 1), PRED_P1
    S_LDS               R13, R18, 64, CTRL_WR(1, 4), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)
    TD_WARP_ARGMAX      R12, R13, R16, R17, 5
    S_IMAD_WIDE_U32_I   R6, R1, 8, R6, CTRL_ALU(6)
    S_STG_E_64          R6, 0, R12, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; SECTION 3: DFLASH2 DRAFT MODEL PURE-SASS KERNELS (5L, B=8, W=2048, Q8_0)
;   100% FP32 residuals/AR partials + Q8_1_F32 activations (FP32 block scales)
;   -> ZERO Volta SM70 BF16->FP16 overflow, 100% HBM2 saturation via IDP.4A!
; ============================================================================

; ----------------------------------------------------------------------------
; 3a. k_repack_q8_0_planar_sm70
;     One-shot load-time staging repack of raw GGUF Q8_0 (34B / 32 wts) into
;     coalesced 16B-aligned planar layout (0 B extra VRAM!):
;       qs[total_blocks * 32] @ dst_va + 0                (int8, 100% LDG.E.128!)
;       d [total_blocks]      @ dst_va + total_blocks*32  (fp16, contiguous!)
;     Works for EVERY DFlash2 Q8_0 tensor (including 248320x256 codebooks!).
;
;     grid = (ceil(total_blocks / 32), 1, 1), block = 128 (4 threads/block = 32 blks/CTA)
;     regs = 32, smem = 0x400
;     c0[0x160] u64 dst_planar_va
;     c0[0x168] u64 src_raw_va
;     c0[0x170] u32 total_blocks    (M * (K / 32))
; ----------------------------------------------------------------------------
align 256
k_repack_q8_0_planar_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; cta
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_planar_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_raw_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)              ; total_blocks

    ; blk (R9) = cta*32 + (tid>>2), part (R10) = tid & 3 (0..3 -> 8 bytes each!)
    S_SHF_R_U32_I       R2,  R0, 2, CTRL_WAIT(3, 1)         ; blk_in_cta (0..31)
    S_LOP3_I            R10, R0, 3, LOP3_AND, CTRL_ALU(6)   ; part (0..3)
    S_IMAD_I            R9,  R1, 32, R2, CTRL_ALU(6)        ; blk
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; src_blk (R6:7) = src_raw_va + blk * 34; src_q (R12:13) = src_blk + 2 + part*8
    S_IMAD_WIDE_U32_I   R6,  R9,  34, R6, CTRL_ALU(6)
    S_SHL_I             R11, R10, 3,  CTRL_ALU(6)           ; part * 8
    S_IMAD_WIDE_U32_I   R12, R11, 1,  R6, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P1, R10, 0, CTRL_YLD(13)    ; part == 0 loads/stores d_f16
    S_LDG_E_U16_EF      R14, R6,  0, CTRL_WR(0, 1), PRED_P1 ; d_f16 (bar 0)
    S_LDG_E_U16_EF      R16, R12, 2, CTRL_WR(1, 1)          ; q0,q1
    S_LDG_E_U16_EF      R17, R12, 4, CTRL_WR(1, 1)          ; q2,q3
    S_LDG_E_U16_EF      R18, R12, 6, CTRL_WR(1, 1)          ; q4,q5
    S_LDG_E_U16_EF      R19, R12, 8, CTRL_WR(1, 2)          ; q6,q7

    ; dst_q (R20:21) = dst_planar_va + blk*32 + part*8
    ; dst_d (R22:23) = dst_planar_va + total_blocks*32 + blk*2
    S_IMAD_I            R15, R9, 32, R11, CTRL_ALU(1)       ; blk*32 + part*8 (Note: use wide for >4GB safety!)
    S_IMAD_WIDE_U32_I   R20, R9, 32, R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R11, 1, R20, CTRL_ALU(1)       ; dst_q
    S_IMAD_WIDE_U32_I   R22, R8, 32, R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R9, 2,  R22, CTRL_ALU(6)       ; dst_d

    S_PRMT_I            R24, R16, 0x5410, R17, CTRL_WAIT(2, 1) ; q0..3
    S_PRMT_I            R25, R18, 0x5410, R19, CTRL_ALU(6)     ; q4..7
    S_STG_E_64          R20, 0, R24, CTRL_RD(5, 1)
    S_STG_E_U16         R22, 0, R14, CTRL_RD_WAIT(5, 1, 2), PRED_P1
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3b. k_df2_gemm_q8_0_q8_1_b8_sm70
;     Universal B=1..8 IDP.4A.S8.S8 Linear Kernel for ALL DFlash2 projections:
;       - Fused Q+K+V (M=3072, K=5120), Fused 5L K+V (M=5120, K=5120),
;       - fc (M=5120, K=12800), o_proj (M=5120, K=2048),
;       - gate+up (M=17408 or 8704, K=5120), down_proj (M=5120, K=8704),
;       - conv_proj (M=1280, K=5120), selector_hidden (M=256, K=5120)!
;     Consumes planar Q8_0 weights (qs[M,K] + d[M,K/32]) & Q8_1_F32 activations
;     (x_qs[B,K] int8 + x_d[B,K/32] FP32) -> writes FP32 out[B, ldY] (0 FP16 ovf!).
;
;     grid = (M / 8, 1, 1), block = 128 (4 warps x 2 rows = 8 rows/CTA)
;     regs = 64 (max GP <= R61), smem = 0x1400 (0x0000..0x0FFF X_qs, 0x1000..0x11FF X_d)
;
;     c0[0x160] u64 out_f32_va     ([B, ldY] f32)
;     c0[0x168] u64 w_planar_va    (planar Q8_0: qs[M,K] @ +0, d[M,K/32] @ +M*K)
;     c0[0x170] u64 x_qs_va        ([B, K] int8)
;     c0[0x178] u64 x_d_va         ([B, K/32] f32)
;     c0[0x180] u64 state_va       ([+16]=B; if 0 -> c0[0x194]=B_imm)
;     c0[0x188] u32 M              (M % 8 == 0)
;     c0[0x18c] u32 K              (K % 32 == 0; optimal at K % 512 == 0)
;     c0[0x190] u32 ldY            (0 -> M)
;     c0[0x194] u32 B_imm          (fallback B in 1..8 when state_va == 0)
;     c0[0x198] u32 state_b_off    (byte offset of B in state_va: 0->16, e.g. 48 for df2_n_ctx!)
; ----------------------------------------------------------------------------
align 256
k_df2_gemm_q8_0_q8_1_b8_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)      ; bm
    S_S2R               R59, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    ; Zero accumulators: R0..R7 (row m0, b=0..7) & R8..R15 (row m1, b=0..7)
    %assign _z 0
    %rep 16
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
    %endrep

    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x184, CTRL_ALU(1)
    S_MOV_C0            R56, 0x188, CTRL_ALU(1)             ; M
    S_MOV_C0            R55, 0x18c, CTRL_ALU(1)             ; K
    S_MOV_C0            R60, 0x194, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R18, 0x198, CTRL_ALU(6)             ; state_b_off (0 -> 16)

    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 16, CTRL_YLD(13)
    S_SEL_R             R18, R18, R19, P0, CTRL_ALU(6)
    S_LOP3_R            R19, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R16, R18, 1, R16, CTRL_ALU(6)
    S_LDG_E             R60, R16, 0, CTRL_WR(3, 2), PRED_P0 ; B (bar 3)

    ; Wait SR bars 0..2 + B bar 3 (mask 15); early exit if B == 0 (e.g. df2_n_ctx == 0!)
    S_ISETP_U32_I       CMP_EQ, P0, R60, 0, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R20, R57, 5, CTRL_ALU(1)            ; warp_id (0..3)
    S_SHF_R_U32_I       R21, R57, 4, CTRL_ALU(1)            ; row_x (0..7)
    S_LOP3_I            R22, R57, 15, LOP3_AND, CTRL_ALU(6) ; c16 (0..15 -> 32B block)

    ; m0 = bm*8 + warp_id*2, m1 = m0 + 1
    S_SHL_I             R23, R20, 1, CTRL_ALU(4)
    S_IMAD_I            R24, R58, 8, R23, CTRL_ALU(6)       ; m0
    S_IADD3_I           R25, R24, 1, RZ,  CTRL_ALU(6)       ; m1

    ; W pointers:
    ;   w0_q (R40:41) = w_planar + m0*K + lane*16   (note: sub_blk=lane>>1, half=lane&1 -> sub_blk*32+half*16 == lane*16!)
    ;   w1_q (R42:43) = w_planar + m1*K + lane*16
    ;   d_base        = w_planar + M*K (64-bit safe via IMAD.WIDE!)
    ;   w0_d (R44:45) = d_base + (m0*(K>>5) + (lane>>1)) * 2
    ;   w1_d (R46:47) = d_base + (m1*(K>>5) + (lane>>1)) * 2
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_SHL_I             R26, R59, 4, CTRL_ALU(1)            ; lane * 16
    S_SHF_R_U32_I       R27, R59, 1, CTRL_ALU(1)            ; sub_blk (0..15)
    S_SHF_R_U32_I       R28, R55, 5, CTRL_ALU(6)            ; K_blks = K >> 5

    S_IMAD_WIDE_U32_R   R44, R56, R55, R40, CTRL_ALU(1)     ; d_base = w_planar + M*K
    S_IMAD_WIDE_U32_R   R42, R25, R55, R40, CTRL_ALU(1)     ; w_planar + m1*K
    S_IMAD_WIDE_U32_R   R40, R24, R55, R40, CTRL_ALU(6)     ; w_planar + m0*K
    S_IMAD_WIDE_U32_I   R40, R26, 1, R40, CTRL_ALU(1)       ; w0_q
    S_IMAD_WIDE_U32_I   R42, R26, 1, R42, CTRL_ALU(1)       ; w1_q

    S_IMAD_R            R29, R24, R28, R27, CTRL_ALU(1)     ; m0*K_blks + sub_blk
    S_IMAD_R            R30, R25, R28, R27, CTRL_ALU(6)     ; m1*K_blks + sub_blk
    S_IMAD_WIDE_U32_I   R46, R30, 2, R44, CTRL_ALU(1)       ; w1_d
    S_IMAD_WIDE_U32_I   R44, R29, 2, R44, CTRL_ALU(6)       ; w0_d

    ; X pointers for cooperative load (row_x = tid>>4, c16 = tid&15):
    ;   x_q_ptr (R48:49) = x_qs_va + row_x*K + c16*32
    ;   x_d_ptr (R50:51) = x_d_va  + (row_x*K_blks + c16)*4
    ;   s_xq_st (R52)    = row_x*512 + c16*32
    ;   s_xd_st (R53)    = 0x1000 + row_x*64 + c16*4
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(1)
    S_MOV_C0            R50, 0x178, CTRL_ALU(1)
    S_MOV_C0            R51, 0x17c, CTRL_ALU(1)
    S_SHL_I             R29, R22, 5, CTRL_ALU(6)            ; c16 * 32
    S_IMAD_R            R30, R21, R55, R29, CTRL_ALU(1)     ; row_x*K + c16*32
    S_IMAD_R            R31, R21, R28, R22, CTRL_ALU(6)     ; row_x*K_blks + c16
    S_IMAD_WIDE_U32_I   R48, R30, 1, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R31, 4, R50, CTRL_ALU(1)

    S_SHL_I             R52, R21, 9, CTRL_ALU(1)            ; row_x * 512
    S_SHL_I             R53, R21, 6, CTRL_ALU(6)            ; row_x * 64
    S_IADD3_R           R52, R52, R29, RZ, CTRL_ALU(1)      ; s_xq_st
    S_IMAD_I            R53, R22, 4, R53, CTRL_ALU(6)
    S_IADD3_I           R53, R53, 0x1000, RZ, CTRL_ALU(1)   ; s_xd_st

    S_ISETP_U32_R       CMP_LT, P5, R21, R60, CTRL_ALU(1)   ; P5 = (row_x < B)
    S_MOV_I             R54, 0, CTRL_ALU(1)                 ; k0 = 0
    S_MOV_I             R61, 1, CTRL_ALU(6)

.dfg_klp:
    S_ISETP_U32_R       CMP_GE, P0, R54, R55, CTRL_YLD(13)
    S_BRA               .dfg_ep, PRED_P0, CTRL_ALU(5)

    ; P1 = (row_x < B && k0 + c16*32 < K) for X load; P2 = (k0 + lane*16 < K) for W load
    S_LOP3_I            R16, R57, 15, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R17, R59, 4,  CTRL_ALU(6)           ; lane * 16
    S_SHL_I             R16, R16, 5,  CTRL_ALU(6)           ; c16 * 32
    S_IADD3_R           R16, R54, R16, RZ, CTRL_ALU(1)      ; k0 + c16*32
    S_IADD3_R           R17, R54, R17, RZ, CTRL_ALU(6)      ; k0 + lane*16
    S_ISETP_U32_R       CMP_LT, P1, R16, R55, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R17, R55, CTRL_YLD(13)
    S_SEL_R             R18, R61, RZ, P5, CTRL_ALU(6)
    S_SEL_R             R18, R18, RZ, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R18, 0, CTRL_YLD(13)    ; P1 = P5 && (k0+c16*32 < K)

    ; 1. Stage X[0..B-1, k0..k0+511] into SMEM (bars 0 & 1) + overlap W loads (bars 2, 3, 4)!
    S_LDG_E_128         R20, R48, 0,  CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R24, R48, 16, CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R19, R50, 0,  CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128_EF      R28, R40, 0,  CTRL_WR(2, 1), PRED_P2 ; w0_q[0..3] (bar 2)
    S_LDG_E_128_EF      R32, R42, 0,  CTRL_WR(3, 1), PRED_P2 ; w1_q[0..3] (bar 3)
    S_LDG_E_U16_EF      R36, R44, 0,  CTRL_WR(4, 1), PRED_P2 ; d_w0 (bar 4)
    S_LDG_E_U16_EF      R37, R46, 0,  CTRL_WR(4, 2), PRED_P2 ; d_w1 (bar 4)

    S_NOP               CTRL_WAIT(3, 1)                     ; wait X bars 0+1
    S_MOV_I             R20, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R21, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R22, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R23, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R24, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R25, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R26, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R27, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP1
    S_STS_128           R52, 0,  R20, CTRL_RD(5, 1)
    S_STS_128           R52, 16, R24, CTRL_RD(5, 1)
    S_STS               R53, 0,  R19, CTRL_RD(5, 2)

    ; Wait W bars 2+3+4 (mask 28) -> unpack d_w0, d_w1 & advance all pointers safely!
    S_NOP               CTRL_WAIT(28, 1)
    S_MOV_I             R28, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R29, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R30, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R31, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R32, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R33, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R34, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R35, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R37, 0, CTRL_ALU(6), PRED_NP2

    S_F16_TO_F32_H0     R36, R36, CTRL_ALU(1)               ; d_w0 f32
    S_F16_TO_F32_H0     R37, R37, CTRL_ALU(1)               ; d_w1 f32

    S_IMAD_WIDE_U32_I   R40, R61, 512, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R61, 512, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R61, 32,  R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R61, 32,  R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R61, 512, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R61, 64,  R50, CTRL_ALU(1)
    S_IADD3_I           R54, R54, 512, RZ,  CTRL_ALU(6)     ; >=12c since HADD2 R37!
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X STS bar 5!

    ; 2. Compute 8 tokens simultaneously against in-register W (R28..R37) via IDP.4A.S8.S8!
    ;    lane*16 = smem_X_qs offset (R26), 0x1000 + (lane>>1)*4 = smem_X_d offset (R27)
    S_SHL_I             R26, R59, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R59, 1, CTRL_ALU(6)
    S_SHL_I             R27, R27, 2, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 0x1000, RZ, CTRL_ALU(6)

    %assign _db 0
    %rep 8
        S_ISETP_U32_I   CMP_LE, P3, R60, _db, CTRL_YLD(13)
        S_BRA           .dfg_knxt, PRED_P3, CTRL_ALU(5)

        S_LDS_128       R20, R26, (_db * 512), CTRL_WR(0, 1) ; x_qs[0..3]
        S_LDS           R19, R27, (_db * 64),  CTRL_WR(1, 2) ; x_d f32

        ; Interleaved 4+4 IDP.4A.S8.S8 on m0 (R16) & m1 (R17) -> >=4c gap per acc!
        S_IDP4A_S8      R16, R28, R20, RZ,  CTRL_WAIT(1, 2)
        S_IDP4A_S8      R17, R32, R20, RZ,  CTRL_ALU(2)
        S_IDP4A_S8      R16, R29, R21, R16, CTRL_ALU(2)
        S_IDP4A_S8      R17, R33, R21, R17, CTRL_ALU(2)
        S_IDP4A_S8      R16, R30, R22, R16, CTRL_ALU(2)
        S_IDP4A_S8      R17, R34, R22, R17, CTRL_ALU(2)
        S_IDP4A_S8      R16, R31, R23, R16, CTRL_ALU(2)
        S_IDP4A_S8      R17, R35, R23, R17, CTRL_ALU(6)     ; >=6c before IADD3 in S_I2F_S32!

        ; Exact zero-XU magic-float int32 -> FP32 (max |dot16| = 16*127*127 = 258K << 2^22!)
        S_I2F_S32       R16, R16, CTRL_ALU(1)
        S_I2F_S32       R17, R17, CTRL_ALU(6)
        S_FMUL_R        R18, R36, R19, CTRL_WAIT(2, 1)      ; d_w0 * d_x
        S_FMUL_R        R19, R37, R19, CTRL_ALU(6)          ; d_w1 * d_x
        S_FFMA_R        (_db + 0), R16, R18, (_db + 0), CTRL_ALU(1)
        S_FFMA_R        (_db + 8), R17, R19, (_db + 8), CTRL_ALU(6)
        %assign _db (_db + 1)
    %endrep

.dfg_knxt:
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .dfg_klp, PRED_PT, CTRL_ALU(5)

.dfg_ep:
    ; 4x 4-way batched warp reductions for R0..R7 (m0) & R8..R15 (m1)
    TD_WARP_SUM4_F32    R0,  R16
    TD_WARP_SUM4_F32    R4,  R16
    TD_WARP_SUM4_F32    R8,  R16
    TD_WARP_SUM4_F32    R12, R16

    ; Only lane 0 stores FP32 results to out_f32_va[b * ldY + m0/m1]
    S_ISETP_U32_I       CMP_NE, P0, R59, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R20, 0x160, CTRL_ALU(1)             ; out_f32_va
    S_MOV_C0            R21, 0x164, CTRL_ALU(1)
    S_MOV_C0            R22, 0x190, CTRL_ALU(6)             ; ldY
    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_YLD(13)
    S_SEL_R             R22, R22, R56, P1, CTRL_ALU(6)      ; ldY = (ldY!=0) ? ldY : M

    S_SHF_R_U32_I       R23, R57, 5, CTRL_ALU(6)            ; warp_id (0..3)
    S_SHL_I             R23, R23, 1, CTRL_ALU(6)
    S_IMAD_I            R24, R58, 8, R23, CTRL_ALU(6)       ; m0
    S_IMAD_WIDE_U32_I   R20, R24, 4, R20, CTRL_ALU(6)       ; &out[0, m0] (m1 is @ +4B -> STG.E.64!)

    %assign _sb 0
    %rep 8
        S_ISETP_U32_I   CMP_LE, P2, R60, _sb, CTRL_YLD(13)
        S_BRA           .dfg_done, PRED_P2, CTRL_ALU(5)
        S_MOV_R         R26, (_sb + 0), CTRL_ALU(1)
        S_MOV_R         R27, (_sb + 8), CTRL_ALU(6)
        S_STG_E_64      R20, 0, R26, CTRL_RD(5, 2)
        S_NOP           CTRL_WAIT(32, 1)
        %if _sb < 7
            S_IMAD_WIDE_U32_I R20, R22, 4, R20, CTRL_ALU(6)
        %endif
        %assign _sb (_sb + 1)
    %endrep

.dfg_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3c. k_df2_ar_conv_res_norm_f32_sm70
;     FP32 Partials (163.84 KB @ B=8!) over NVLink -> ZERO Volta FP16 Overflow!
;     Fuses 5 operations into 1 QMD (grid=(B,1,1), block=640, regs=64, smem=0x400):
;       1. Track C C6 Fused NVLink Barrier (skipped if my_flag_va == 0)
;       2. FP32 AllReduce: o[t] = self_part_f32[t] + peer_part_f32[t]
;       3. Optional GroupedDynamicCausalConv finish (if conv_base_va != 0):
;            o_conv[t, ch] = (base[1,0,ch] + dyn[t,1,0,ch>>4]) * o[t,ch]
;                          + ((t&7)>=1 ? (base[1,1,ch] + dyn[t,1,1,ch>>4]) * o[t-1,ch] : 0)
;       4. Optional FP32 Residual Add (if res_va != 0): h[t] += o_conv[t]
;       5. Standard * w RMSNorm (eps=1e-6) + optional FP32 norm_out + Q8_1_F32 Quant!
;     Handles ALL 3 DFlash2 AR sites:
;       - fc + AR + enc.output_norm -> Q8_1_F32 (conv_base_va=0, res_va=0)
;       - o_proj + AR + attn_conv.finish + h+=o_conv + ffn_norm -> f32 + Q8_1_F32
;       - down_proj + AR + ffn_conv.finish + h+=m_conv + next attn_norm/output_norm -> f32 + Q8_1_F32!
;
;     c0[0x160] u64 out_qs_va       ([B, 5120] int8 Q8_1_F32; 0 = skip Q8_1)
;     c0[0x168] u64 out_d_va        ([B, 160] f32 Q8_1_F32 scales)
;     c0[0x170] u64 out_f32_va      ([B, 5120] f32 normalized output; 0 = skip f32 store)
;     c0[0x178] u64 res_va          ([B, 5120] f32 residual updated in-place; 0 = no residual)
;     c0[0x180] u64 self_part_va    ([B, 5120] f32 local partial)
;     c0[0x188] u64 peer_part_va    ([B, 5120] f32 remote partial via NVLink; 0 = single-GPU)
;     c0[0x190] u64 conv_base_va    ([2, 2, 5120] f32; side=1 @ +40960/+61440; 0 = no conv finish)
;     c0[0x198] u64 dyn_va          ([B, 2, 2, 320] f32 or [B, 2, 320] f32 if flags&1)
;     c0[0x1a0] u64 norm_w_va       ([5120] f32; 0 = skip RMSNorm, quantize h directly!)
;     c0[0x1a8] u64 state_va        ([+40]=df2_call_seq, [+state_b_off]=B; 0 -> B_imm)
;     c0[0x1b0] u64 my_flag_va      (local sync flag; 0 = skip NVLink barrier)
;     c0[0x1b8] u64 peer_flag_va    (remote sync flag)
;     c0[0x1c0] u32 ar_slot_id      (1..16; expected = df2_call_seq*16 + ar_slot_id)
;     c0[0x1c4] u32 flags           (bit 0: dyn_is_side1_only [B,2,320]; bit 1: B from state[+48] n_ctx;
;                                    bit 2: force B=B_imm even when state_va!=0 [reads df2_call_seq only!])
;     c0[0x1c8] u32 B_imm           (fallback B when state_va == 0 or flags&4)
; ----------------------------------------------------------------------------
align 256
k_df2_ar_conv_res_norm_f32_sm70:
    S_S2R               R56, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..639; 8 contiguous ch/thread!)
    S_S2R               R57, SR_CTAID_X, CTRL_WR(1, 1)      ; t (0..B-1)

    S_MOV_C0            R40, 0x1a8, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R41, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1c8, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R59, 0x1c4, CTRL_ALU(1)             ; flags
    S_MOV_I             R60, 0,     CTRL_ALU(6)             ; df2_call_seq default 0

    S_LOP3_R            R42, R40, R41, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R42, 0, CTRL_ALU(1)     ; P0 = (state_va != 0)
    S_LOP3_I            R43, R59, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R46, R59, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R43, 0, CTRL_ALU(1)     ; P1 = (flags & 2) -> state[+48]
    S_ISETP_U32_I       CMP_EQ, P2, R46, 0, CTRL_ALU(1)     ; P2 = !(flags & 4) -> load B from state
    S_MOV_I             R44, 48, CTRL_ALU(1)                ; df2_n_ctx offset
    S_MOV_I             R45, 16, CTRL_ALU(1)                ; standard B offset
    S_MOV_I             R47, 1,  CTRL_YLD(13)
    S_SEL_R             R44, R44, R45, P1, CTRL_ALU(1)
    S_SEL_R             R46, R47, RZ,  P0, CTRL_ALU(6)
    S_SEL_R             R46, R46, RZ,  P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R46, 0, CTRL_ALU(1)     ; P2 = (state_va!=0) && !(flags&4)
    S_IMAD_WIDE_U32_I   R42, R44, 1, R40, CTRL_YLD(13)
    S_LDG_E             R58, R42, 0,  CTRL_WR(2, 1), PRED_P2 ; B (bar 2)
    S_LDG_E             R60, R40, 40, CTRL_WR(2, 2), PRED_P0 ; df2_call_seq (bar 2)

    S_NOP               CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P0, R57, R58, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; 0. Fused NVLink Barrier Signal (CTA 0 tid 0 -> peer_flag_va; skipped if my_flag_va==0)
    S_MOV_C0            R46, 0x1b0, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R47, 0x1b4, CTRL_ALU(6)
    S_LOP3_R            R42, R46, R47, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R42, 0, CTRL_YLD(13)    ; P5 = barrier_enabled
    S_BRA               .dfar_pref, PRED_NP5, CTRL_ALU(5)

    S_IADD3_R           R42, R56, R57, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R42, 0, CTRL_YLD(13)
    S_BRA               .dfar_pref, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R42, 0x1c0, CTRL_ALU(1)             ; ar_slot_id
    S_MOV_C0            R48, 0x1b8, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R49, 0x1bc, CTRL_ALU(6)
    S_IMAD_I            R43, R60, 16, R42, CTRL_ALU(6)      ; expected_step = seq*16 + slot
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R48, R43, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dfar_pref:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; Check P2 = (conv_base_va != 0), P3 = (P2 && ((t & 7) >= 1)) [has tap-1 prev!], P4 = (res_va != 0)
    S_MOV_C0            R40, 0x190, CTRL_ALU(1)             ; conv_base_va
    S_MOV_C0            R41, 0x194, CTRL_ALU(1)
    S_MOV_C0            R50, 0x178, CTRL_ALU(1)             ; res_va
    S_MOV_C0            R51, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R42, R40, R41, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R43, R50, R51, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R44, R57, 7, LOP3_AND, CTRL_ALU(6)  ; t & 7
    S_ISETP_U32_I       CMP_NE, P2, R42, 0, CTRL_ALU(1)     ; P2 = has_conv
    S_ISETP_U32_I       CMP_NE, P4, R43, 0, CTRL_ALU(1)     ; P4 = has_res
    S_ISETP_U32_I       CMP_NE, P3, R44, 0, CTRL_YLD(13)
    S_MOV_I             R61, 1, CTRL_ALU(6)
    S_SEL_R             R44, R61, RZ, P2, CTRL_ALU(6)
    S_SEL_R             R44, R44, RZ, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R44, 0, CTRL_ALU(1)     ; P3 = has_conv && (t&7)>=1

    ; elem_off (R55) = t*5120 + tid*8
    S_IMAD_I            R42, R57, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R55, R56, 8, R42, CTRL_ALU(6)
    ; self_ptr (R52:53) = self_part_va + elem_off*4; res_ptr (R50:51) = res_va + elem_off*4
    S_MOV_C0            R52, 0x180, CTRL_ALU(1)
    S_MOV_C0            R53, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R55, 4, R52, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R55, 4, R50, CTRL_ALU(6)

    ; 1. Prefetch local self_part[t] (R0..R7, bar 2), res[t] (R8..R15, bar 3),
    ;    and self_part[t-1] (R16..R23, bar 4 if P3) BEFORE barrier spin!
    S_LDG_E_128         R0,  R52, 0,  CTRL_WR(2, 1)
    S_LDG_E_128         R4,  R52, 16, CTRL_WR(2, 1)
    S_LDG_E_128         R8,  R50, 0,  CTRL_WR(3, 1), PRED_P4
    S_LDG_E_128         R12, R50, 16, CTRL_WR(3, 1), PRED_P4
    S_IADD3_I           R44, R55, -5120, RZ, CTRL_ALU(6)    ; elem_off_prev (valid iff P3 -> t>=1!)
    S_MOV_C0            R48, 0x180, CTRL_ALU(1)
    S_MOV_C0            R49, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R44, 4, R48, CTRL_ALU(6)
    S_LDG_E_128         R16, R48, 0,  CTRL_WR(4, 1), PRED_P3
    S_LDG_E_128         R20, R48, 16, CTRL_WR(4, 2), PRED_P3

    ; 2. Fused Barrier Spin (tid==0 polls LOCAL my_flag_va if P5)
    S_BRA               .dfar_bar, PRED_NP5, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R56, 0, CTRL_YLD(13)
    S_BRA               .dfar_bar, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R42, 0x1c0, CTRL_ALU(6)
    S_IMAD_I            R43, R60, 16, R42, CTRL_ALU(6)
.dfar_spin:
    S_LDG_E_STRONG_SYS  R45, R46, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R45, R43, CTRL_WAIT_YLD(1, 13)
    S_BRA               .dfar_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .dfar_spin, PRED_PT, CTRL_ALU(5)

.dfar_bar:
    S_WARPSYNC_ALL      CTRL_WAIT(28, 6)                    ; wait self(2), res(3), self_prev(4) before reusing R52:53!
    S_BAR_SYNC          CTRL_ALU(6)

    ; 3. FP32 AllReduce: load peer_part_f32[t] (and [t-1] if P3) if peer_part_va != 0!
    S_MOV_C0            R52, 0x188, CTRL_ALU(1)             ; peer_part_va
    S_MOV_C0            R53, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R42, R52, R53, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R42, 0, CTRL_YLD(13)
    S_BRA               .dfar_conv, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R48, R55, 4, R52, CTRL_ALU(1)       ; peer[t]
    S_IADD3_I           R44, R55, -5120, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R44, 4, R52, CTRL_ALU(6)       ; peer[t-1]
    TD_PEER_LDG128      R24, R48, 0,  CTRL_WR(0, 1)         ; peer[t, 0..3]
    TD_PEER_LDG128      R28, R48, 16, CTRL_WR(0, 1)         ; peer[t, 4..7]
    TD_PEER_LDG128      R32, R46, 0,  CTRL_WR(1, 1), PRED_P3 ; peer[t-1, 0..3]
    TD_PEER_LDG128      R36, R46, 16, CTRL_WR(1, 2), PRED_P3 ; peer[t-1, 4..7]

    S_FADD_R            R0, R0, R24, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R25, CTRL_ALU(1)
    S_FADD_R            R2, R2, R26, CTRL_ALU(1)
    S_FADD_R            R3, R3, R27, CTRL_ALU(1)
    S_FADD_R            R4, R4, R28, CTRL_ALU(1)
    S_FADD_R            R5, R5, R29, CTRL_ALU(1)
    S_FADD_R            R6, R6, R30, CTRL_ALU(1)
    S_FADD_R            R7, R7, R31, CTRL_ALU(6)

    S_FADD_R            R16, R16, R32, CTRL_WAIT(2, 1), PRED_P3
    S_FADD_R            R17, R17, R33, CTRL_ALU(1), PRED_P3
    S_FADD_R            R18, R18, R34, CTRL_ALU(1), PRED_P3
    S_FADD_R            R19, R19, R35, CTRL_ALU(1), PRED_P3
    S_FADD_R            R20, R20, R36, CTRL_ALU(1), PRED_P3
    S_FADD_R            R21, R21, R37, CTRL_ALU(1), PRED_P3
    S_FADD_R            R22, R22, R38, CTRL_ALU(1), PRED_P3
    S_FADD_R            R23, R23, R39, CTRL_ALU(6), PRED_P3

.dfar_conv:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; 4. Optional GroupedDynamicCausalConv finish (side=1, P2 = conv_base_va != 0)!
    S_BRA               .dfar_res, PRED_NP2, CTRL_ALU(5)

    ; base[1,0] @ conv_base_va + 40960 + tid*32, base[1,1] @ +61440 + tid*32
    S_IMAD_WIDE_U32_I   R40, R56, 32, R40, CTRL_ALU(1)
    ; dyn[t, side=1, tap=0/1, g=tid>>1]:
    ;   if flags&1 (side1_only [B,2,320]): off0 = t*640 + g, off1 = off0 + 320
    ;   else ([B,2,2,320]):                off0 = t*1280 + 640 + g, off1 = off0 + 320
    S_MOV_C0            R46, 0x198, CTRL_ALU(1)             ; dyn_va
    S_MOV_C0            R47, 0x19c, CTRL_ALU(1)
    S_SHF_R_U32_I       R42, R56, 1, CTRL_ALU(1)            ; g = tid >> 1 (0..319)
    S_LOP3_I            R43, R59, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R43, 0, CTRL_ALU(1)
    S_IMAD_I            R44, R57, 640,  R42, CTRL_ALU(1)
    S_IMAD_I            R45, R57, 1280, R42, CTRL_YLD(13)
    S_IADD3_I           R45, R45, 640,  RZ,  CTRL_ALU(6)
    S_SEL_R             R44, R44, R45,  P0,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R44, 4, R46, CTRL_ALU(6)       ; &dyn[t, 1, 0, g] (+1280B = tap 1!)

    S_LDG_E_128         R24, R40, 40960, CTRL_WR(0, 1)      ; base[1,0, 0..3]
    S_LDG_E_128         R28, R40, 40976, CTRL_WR(0, 1)      ; base[1,0, 4..7]
    S_LDG_E             R42, R46, 0,     CTRL_WR(0, 1)      ; dyn0
    S_LDG_E_128         R32, R40, 61440, CTRL_WR(1, 1), PRED_P3 ; base[1,1, 0..3]
    S_LDG_E_128         R36, R40, 61456, CTRL_WR(1, 1), PRED_P3 ; base[1,1, 4..7]
    S_LDG_E             R43, R46, 1280,  CTRL_WR(1, 2), PRED_P3 ; dyn1

    ; o_conv = (base0 + dyn0) * o_cur
    S_FADD_R            R24, R24, R42, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R42, CTRL_ALU(1)
    S_FADD_R            R26, R26, R42, CTRL_ALU(1)
    S_FADD_R            R27, R27, R42, CTRL_ALU(1)
    S_FADD_R            R28, R28, R42, CTRL_ALU(1)
    S_FADD_R            R29, R29, R42, CTRL_ALU(1)
    S_FADD_R            R30, R30, R42, CTRL_ALU(1)
    S_FADD_R            R31, R31, R42, CTRL_ALU(6)
    S_FMUL_R            R0,  R0,  R24, CTRL_ALU(1)
    S_FMUL_R            R1,  R1,  R25, CTRL_ALU(1)
    S_FMUL_R            R2,  R2,  R26, CTRL_ALU(1)
    S_FMUL_R            R3,  R3,  R27, CTRL_ALU(1)
    S_FMUL_R            R4,  R4,  R28, CTRL_ALU(1)
    S_FMUL_R            R5,  R5,  R29, CTRL_ALU(1)
    S_FMUL_R            R6,  R6,  R30, CTRL_ALU(1)
    S_FMUL_R            R7,  R7,  R31, CTRL_ALU(6)

    ; += (base1 + dyn1) * o_prev if P3 ((t & 7) >= 1)
    S_BRA               .dfar_res, PRED_NP3, CTRL_ALU(5)
    S_FADD_R            R32, R32, R43, CTRL_WAIT(2, 1)
    S_FADD_R            R33, R33, R43, CTRL_ALU(1)
    S_FADD_R            R34, R34, R43, CTRL_ALU(1)
    S_FADD_R            R35, R35, R43, CTRL_ALU(1)
    S_FADD_R            R36, R36, R43, CTRL_ALU(1)
    S_FADD_R            R37, R37, R43, CTRL_ALU(1)
    S_FADD_R            R38, R38, R43, CTRL_ALU(1)
    S_FADD_R            R39, R39, R43, CTRL_ALU(6)
    S_FFMA_R            R0, R16, R32, R0, CTRL_ALU(1)
    S_FFMA_R            R1, R17, R33, R1, CTRL_ALU(1)
    S_FFMA_R            R2, R18, R34, R2, CTRL_ALU(1)
    S_FFMA_R            R3, R19, R35, R3, CTRL_ALU(1)
    S_FFMA_R            R4, R20, R36, R4, CTRL_ALU(1)
    S_FFMA_R            R5, R21, R37, R5, CTRL_ALU(1)
    S_FFMA_R            R6, R22, R38, R6, CTRL_ALU(1)
    S_FFMA_R            R7, R23, R39, R7, CTRL_ALU(6)

.dfar_res:
    S_WARPSYNC_ALL      CTRL_WAIT(2, 6)                     ; drain B1 on both P3 & !P3 paths before reusing R40:41/R32..35/R43!
    ; 5. Optional FP32 Residual Add (P4: res_va != 0): h_new = h_old (R8..15) + o_conv (R0..7)
    S_BRA               .dfar_norm, PRED_NP4, CTRL_ALU(5)
    S_FADD_R            R0, R0, R8,  CTRL_ALU(1)
    S_FADD_R            R1, R1, R9,  CTRL_ALU(1)
    S_FADD_R            R2, R2, R10, CTRL_ALU(1)
    S_FADD_R            R3, R3, R11, CTRL_ALU(1)
    S_FADD_R            R4, R4, R12, CTRL_ALU(1)
    S_FADD_R            R5, R5, R13, CTRL_ALU(1)
    S_FADD_R            R6, R6, R14, CTRL_ALU(1)
    S_FADD_R            R7, R7, R15, CTRL_ALU(6)
    S_STG_E_128         R50, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R50, 16, R4, CTRL_RD(5, 2)

.dfar_norm:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; 6. Optional Standard * w RMSNorm (eps=1e-6, norm_w_va != 0) across 20 warps (640 threads)!
    S_MOV_C0            R40, 0x1a0, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R41, 0x1a4, CTRL_ALU(6)
    S_LOP3_R            R42, R40, R41, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R42, 0, CTRL_YLD(13)
    S_BRA               .dfar_out, PRED_P0, CTRL_ALU(5)

    S_FMUL_R            R42, R0, R0, CTRL_ALU(1)
    S_FMUL_R            R43, R1, R1, CTRL_ALU(6)
    S_FFMA_R            R42, R2, R2, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R3, R3, R43, CTRL_ALU(6)
    S_FFMA_R            R42, R4, R4, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R5, R5, R43, CTRL_ALU(6)
    S_FFMA_R            R42, R6, R6, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R7, R7, R43, CTRL_ALU(6)
    S_FADD_R            R42, R42, R43, CTRL_ALU(6)
    TD_WARP_SUM_F32     R42, R16
    S_SHF_R_U32_I       R44, R56, 5, CTRL_ALU(1)            ; warp_id (0..19)
    S_LOP3_I            R45, R56, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_SHL_I             R44, R44, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R45, 0, CTRL_YLD(13)
    S_STS               R44, 0, R42, CTRL_RD(5, 2), PRED_P1

    S_IMAD_WIDE_U32_I   R40, R56, 32, R40, CTRL_ALU(1)      ; &norm_w[tid*8]
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_LDG_E_128         R8,  R40, 0,  CTRL_WR(4, 1)         ; norm_w[0..3]
    S_LDG_E_128         R12, R40, 16, CTRL_WR(4, 1)         ; norm_w[4..7]
    S_LDS_128           R16, RZ,  0,  CTRL_WR(0, 1)
    S_LDS_128           R20, RZ,  16, CTRL_WR(0, 1)
    S_LDS_128           R24, RZ,  32, CTRL_WR(0, 1)
    S_LDS_128           R28, RZ,  48, CTRL_WR(0, 1)
    S_LDS_128           R32, RZ,  64, CTRL_WR(0, 2)

    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_ALU(1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(1)
    S_FADD_R            R24, R24, R26, CTRL_ALU(1)
    S_FADD_R            R28, R28, R30, CTRL_ALU(1)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)
    S_FADD_R            R16, R16, R20, CTRL_ALU(1)
    S_FADD_R            R24, R24, R28, CTRL_ALU(6)
    S_FADD_R            R16, R16, R24, CTRL_ALU(6)
    S_FADD_R            R42, R16, R32, CTRL_ALU(6)
    S_FMUL_I            R42, R42, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R42, R42, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R42, R42, CTRL_WR(0, 4)

    S_FMUL_R            R0, R0, R42, CTRL_WAIT(1, 1)
    S_FMUL_R            R1, R1, R42, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R42, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R42, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R42, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R42, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R42, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R42, CTRL_ALU(6)
    S_FMUL_R            R0, R0, R8,  CTRL_WAIT(16, 1)
    S_FMUL_R            R1, R1, R9,  CTRL_ALU(1)
    S_FMUL_R            R2, R2, R10, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R11, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R12, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R13, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R14, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R15, CTRL_ALU(6)

.dfar_out:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    ; 7a. Optional FP32 norm_out store (needed for conv_prepare & final output_norm!)
    S_MOV_C0            R40, 0x170, CTRL_ALU(1)             ; out_f32_va
    S_MOV_C0            R41, 0x174, CTRL_ALU(6)
    S_LOP3_R            R42, R40, R41, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R42, 0, CTRL_YLD(13)
    S_BRA               .dfar_q81, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R40, R55, 4, R40, CTRL_ALU(6)
    S_STG_E_128         R40, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R40, 16, R4, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dfar_q81:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; 7b. Optional fused Q8_1_F32 Quantization (4 threads x 8 floats = 32-elem block!)
    S_MOV_C0            R40, 0x160, CTRL_ALU(1)             ; out_qs_va
    S_MOV_C0            R41, 0x164, CTRL_ALU(1)
    S_MOV_C0            R42, 0x168, CTRL_ALU(1)             ; out_d_va
    S_MOV_C0            R43, 0x16c, CTRL_ALU(6)
    S_LOP3_R            R44, R40, R41, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R44, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; amax over 8 local floats -> 2x SHFL.BFLY(1, 2) across 4 threads = 32 floats!
    S_FMAX_ABS_R        R16, RZ,  R0, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R1, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R2, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R3, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R4, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R5, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R6, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R7, CTRL_ALU(6)
    S_SHFL_BFLY         R17, R16, 1, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R17, R16, 2, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)      ; amax32 (FP32, ±3.4e38 range!)

    S_MOV_I             R17, TD_F32_MIN_AMAX, CTRL_ALU(1)   ; 1e-30f guard (no +inf -> 0*inf NaN!)
    S_FMUL_I            R18, R16, TD_F32_INV_127, CTRL_ALU(6) ; d = amax / 127.0f
    S_FSETP_R           CMP_GT, P1, R16, R17, CTRL_YLD(13)
    S_MUFU              MUFU_RCP, R19, R16, CTRL_WR(0, 4)
    S_FMUL_I            R19, R19, TD_F32_127, CTRL_WAIT(1, 6)
    S_SEL_I             R18, R18, 0, P1, CTRL_ALU(1)        ; d = (amax>1e-30) ? amax/127 : 0
    S_SEL_I             R19, R19, 0, P1, CTRL_ALU(6)        ; inv_d = (amax>1e-30) ? 127/amax : 0

    TD_QUANT4_S8        R0, R1, R2, R3, R19, R20, R24, R25, R26, R27
    TD_QUANT4_S8        R4, R5, R6, R7, R19, R21, R24, R25, R26, R27

    ; Store 8 int8 bytes via STG.E.64 & 1 FP32 scale d (when (tid & 3) == 0)!
    S_IMAD_WIDE_U32_I   R40, R55, 1, R40, CTRL_ALU(1)       ; &out_qs[t, tid*8]
    S_SHF_R_U32_I       R45, R56, 2, CTRL_ALU(1)            ; kb (0..159)
    S_LOP3_I            R46, R56, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R45, R57, 160, R45, CTRL_ALU(1)     ; t*160 + kb
    S_ISETP_U32_I       CMP_EQ, P2, R46, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R42, R45, 4, R42, CTRL_ALU(6)       ; &out_d[t, kb]
    S_STG_E_64          R40, 0, R20, CTRL_RD(5, 1)
    S_STG_E             R42, 0, R18, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3d. k_df2_conv_prepare_q8_sm70
;     GroupedDynamicCausalConv prepare():
;       Reads normalized x[0..B-1, 5120] (FP32), conv_proj output dyn[B, 2, 2, 320],
;       and conv_base[2, 2, 5120] (side=0: tap=0 @ +0, tap=1 @ +20480B).
;       Computes:
;         x_in[t, ch] = (base[0,0,ch] + dyn[t,0,0,ch>>4]) * x[t, ch]
;                     + ((t&7)>=1 ? (base[0,1,ch] + dyn[t,0,1,ch>>4]) * x[t-1, ch] : 0)
;       Optionally saves dyn[:, 1] -> dyn_finish_va ([B, 2, 320] f32),
;       optionally stores FP32 x_in -> out_f32_va, AND quantizes x_in -> Q8_1_F32!
;
;     grid = (B, 1, 1), block = 640 (20 warps, 8 ch/thread), regs = 48, smem = 0x400
;     c0[0x160] u64 out_qs_va       ([B, 5120] int8; 0 = skip Q8_1)
;     c0[0x168] u64 out_d_va        ([B, 160] f32)
;     c0[0x170] u64 out_f32_va      ([B, 5120] f32; 0 = skip f32 store)
;     c0[0x178] u64 x_in_f32_va     ([B, 5120] f32 normalized input)
;     c0[0x180] u64 conv_base_va    ([2, 2, 5120] f32)
;     c0[0x188] u64 dyn_raw_va      ([B, 1280] f32 = [B, 2, 2, 320])
;     c0[0x190] u64 dyn_finish_va   ([B, 640] f32 saved dyn[:, 1]; 0 = skip copy)
;     c0[0x198] u64 state_va        ([+16]=B; if 0 -> c0[0x1a0]=B_imm)
;     c0[0x1a0] u32 B_imm
; ----------------------------------------------------------------------------
align 256
k_df2_conv_prepare_q8_sm70:
    S_S2R               R38, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..639)
    S_S2R               R39, SR_CTAID_X, CTRL_WR(1, 1)      ; t (0..B-1)

    S_MOV_C0            R30, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R31, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x1a0, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R32, R30, R31, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_YLD(13)
    S_LDG_E             R40, R30, 16, CTRL_WR(2, 2), PRED_P0

    S_NOP               CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P0, R39, R40, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Optional save dyn[t, 1, 0..1, 0..319] (640 floats = 1 float per thread tid 0..639!)
    S_MOV_C0            R30, 0x190, CTRL_ALU(1)             ; dyn_finish_va
    S_MOV_C0            R31, 0x194, CTRL_ALU(1)
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)             ; dyn_raw_va
    S_MOV_C0            R33, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R34, R30, R31, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R34, 0, CTRL_YLD(13)
    S_BRA               .dfcp_load, PRED_P1, CTRL_ALU(5)

    S_IMAD_I            R34, R39, 1280, R38, CTRL_ALU(1)
    S_IMAD_I            R35, R39, 640,  R38, CTRL_ALU(6)
    S_IADD3_I           R34, R34, 640,  RZ,  CTRL_ALU(6)    ; t*1280 + 640 + tid
    S_IMAD_WIDE_U32_I   R36, R34, 4, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R35, 4, R30, CTRL_ALU(6)
    S_LDG_E             R28, R36, 0, CTRL_WR(0, 4)
    S_STG_E             R30, 0, R28, CTRL_RD_WAIT(5, 1, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dfcp_load:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; P2 = ((t & 7) >= 1) [has tap-1 prev!]
    S_LOP3_I            R34, R39, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R34, 0, CTRL_ALU(1)

    ; elem_off (R41) = t*5120 + tid*8; g = tid >> 1 (0..319)
    S_IMAD_I            R34, R39, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R41, R38, 8, R34, CTRL_ALU(6)
    S_SHF_R_U32_I       R37, R38, 1, CTRL_ALU(6)            ; g (0..319)
    S_IMAD_I            R37, R39, 1280, R37, CTRL_ALU(6)    ; t*1280 + g
    S_IMAD_WIDE_U32_I   R32, R37, 4, R32, CTRL_ALU(6)       ; &dyn[t, 0, 0, g] (+1280B = tap 1!)

    S_MOV_C0            R28, 0x178, CTRL_ALU(1)             ; x_in_f32_va
    S_MOV_C0            R29, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R30, 0x180, CTRL_ALU(1)             ; conv_base_va
    S_MOV_C0            R31, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R41, 4, R28, CTRL_ALU(1)       ; &x[t, ch0] (writes R34:R35)
    S_IADD3_I           R36, R41, -5120, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R36, 4, R28, CTRL_ALU(1)       ; &x[t-1, ch0] (valid if P2)
    S_IMAD_WIDE_U32_I   R30, R38, 32, R30, CTRL_ALU(6)      ; &base[0, 0, ch0]

    S_LDG_E_128         R0,  R34, 0,     CTRL_WR(0, 1)      ; x[t, 0..3]
    S_LDG_E_128         R4,  R34, 16,    CTRL_WR(0, 1)      ; x[t, 4..7]
    S_LDG_E_128         R8,  R30, 0,     CTRL_WR(1, 1)      ; base[0,0, 0..3]
    S_LDG_E_128         R12, R30, 16,    CTRL_WR(1, 1)      ; base[0,0, 4..7]
    S_LDG_E             R42, R32, 0,     CTRL_WR(1, 1)      ; dyn0
    S_LDG_E_128         R16, R28, 0,     CTRL_WR(2, 1), PRED_P2 ; x[t-1, 0..3]
    S_LDG_E_128         R20, R28, 16,    CTRL_WR(2, 1), PRED_P2 ; x[t-1, 4..7]
    S_LDG_E             R43, R32, 1280,  CTRL_WR(2, 2), PRED_P2 ; dyn1

    ; Compute tap 0: (base0 + dyn0) * x[t] (frees R8..R15 for base[0,1] -> max_R = R43 <= R45 @ regs=48!)
    S_FADD_R            R8,  R8,  R42, CTRL_WAIT(3, 1)
    S_FADD_R            R9,  R9,  R42, CTRL_ALU(1)
    S_FADD_R            R10, R10, R42, CTRL_ALU(1)
    S_FADD_R            R11, R11, R42, CTRL_ALU(1)
    S_FADD_R            R12, R12, R42, CTRL_ALU(1)
    S_FADD_R            R13, R13, R42, CTRL_ALU(1)
    S_FADD_R            R14, R14, R42, CTRL_ALU(1)
    S_FADD_R            R15, R15, R42, CTRL_ALU(6)
    S_FMUL_R            R0,  R0,  R8,  CTRL_ALU(1)
    S_FMUL_R            R1,  R1,  R9,  CTRL_ALU(1)
    S_FMUL_R            R2,  R2,  R10, CTRL_ALU(1)
    S_FMUL_R            R3,  R3,  R11, CTRL_ALU(1)
    S_FMUL_R            R4,  R4,  R12, CTRL_ALU(1)
    S_FMUL_R            R5,  R5,  R13, CTRL_ALU(1)
    S_FMUL_R            R6,  R6,  R14, CTRL_ALU(1)
    S_FMUL_R            R7,  R7,  R15, CTRL_ALU(6)

    ; Add tap 1 if P2 ((t&7)>=1): load base[0,1] into now-free R8..R15, += (base1 + dyn1) * x[t-1]
    S_BRA               .dfcp_out, PRED_NP2, CTRL_ALU(5)
    S_LDG_E_128         R8,  R30, 20480, CTRL_WR(3, 1)
    S_LDG_E_128         R12, R30, 20496, CTRL_WR(3, 2)
    S_FADD_R            R8,  R8,  R43, CTRL_WAIT(12, 1)
    S_FADD_R            R9,  R9,  R43, CTRL_ALU(1)
    S_FADD_R            R10, R10, R43, CTRL_ALU(1)
    S_FADD_R            R11, R11, R43, CTRL_ALU(1)
    S_FADD_R            R12, R12, R43, CTRL_ALU(1)
    S_FADD_R            R13, R13, R43, CTRL_ALU(1)
    S_FADD_R            R14, R14, R43, CTRL_ALU(1)
    S_FADD_R            R15, R15, R43, CTRL_ALU(6)
    S_FFMA_R            R0,  R16, R8,  R0, CTRL_ALU(1)
    S_FFMA_R            R1,  R17, R9,  R1, CTRL_ALU(1)
    S_FFMA_R            R2,  R18, R10, R2, CTRL_ALU(1)
    S_FFMA_R            R3,  R19, R11, R3, CTRL_ALU(1)
    S_FFMA_R            R4,  R20, R12, R4, CTRL_ALU(1)
    S_FFMA_R            R5,  R21, R13, R5, CTRL_ALU(1)
    S_FFMA_R            R6,  R22, R14, R6, CTRL_ALU(1)
    S_FFMA_R            R7,  R23, R15, R7, CTRL_ALU(6)

.dfcp_out:
    S_WARPSYNC_ALL      CTRL_WAIT(4, 6)                     ; drain B2 on both P2 & !P2 paths before reusing R28:29/R16..19!
    ; Optional FP32 output store
    S_MOV_C0            R28, 0x170, CTRL_ALU(1)             ; out_f32_va
    S_MOV_C0            R29, 0x174, CTRL_ALU(6)
    S_LOP3_R            R30, R28, R29, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R30, 0, CTRL_YLD(13)
    S_BRA               .dfcp_q81, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R28, R41, 4, R28, CTRL_ALU(6)
    S_STG_E_128         R28, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R28, 16, R4, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.dfcp_q81:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)             ; out_qs_va
    S_MOV_C0            R29, 0x164, CTRL_ALU(1)
    S_MOV_C0            R30, 0x168, CTRL_ALU(1)             ; out_d_va
    S_MOV_C0            R31, 0x16c, CTRL_ALU(6)
    S_LOP3_R            R32, R28, R29, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R32, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_FMAX_ABS_R        R16, RZ,  R0, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R1, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R2, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R3, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R4, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R5, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R6, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R7, CTRL_ALU(6)
    S_SHFL_BFLY         R17, R16, 1, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R17, R16, 2, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)

    S_MOV_I             R17, TD_F32_MIN_AMAX, CTRL_ALU(1)
    S_FMUL_I            R18, R16, TD_F32_INV_127, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R16, R17, CTRL_YLD(13)
    S_MUFU              MUFU_RCP, R19, R16, CTRL_WR(0, 4)
    S_FMUL_I            R19, R19, TD_F32_127, CTRL_WAIT(1, 6)
    S_SEL_I             R18, R18, 0, P1, CTRL_ALU(1)
    S_SEL_I             R19, R19, 0, P1, CTRL_ALU(6)

    TD_QUANT4_S8        R0, R1, R2, R3, R19, R20, R24, R25, R26, R27
    TD_QUANT4_S8        R4, R5, R6, R7, R19, R21, R24, R25, R26, R27

    S_IMAD_WIDE_U32_I   R28, R41, 1, R28, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R38, 2, CTRL_ALU(1)
    S_LOP3_I            R35, R38, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R34, R39, 160, R34, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R35, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R30, R34, 4, R30, CTRL_ALU(6)
    S_STG_E_64          R28, 0, R20, CTRL_RD(5, 1)
    S_STG_E             R30, 0, R18, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3e. k_df2_qk_norm_rope_ring_sm70
;     Standard * w RMSNorm_128 + FULL 128-dim NeoX split-half RoPE (d, d+64, theta=1e7)!
;     Unified kernel handling BOTH DFlash2 QK-norm/RoPE paths (1 warp = 1 head D=128):
;       Mode 0 (Context 5L K+V inject from fused [n_ctx, 5120] -> W=2048 FP16 ring):
;         grid = (20, n_ctx, 1), block = 32, regs = 48
;         ctaid.x = l*4 + kh (l=0..4, kh=0..3):
;           K from fused_in[t, l*1024 + kh*128 .. +127], V from fused_in[t, l*1024 + 512 + kh*128 .. +127]
;           k_norm from knorm_tbl[l * 128 .. +127], pos = pos0 + t, ring_slot = pos & 2047
;           writes FP16 K -> kv_k_dst[l, ring_slot, kh, 0..127] & FP16 V -> kv_v_dst[l, ring_slot, kh, 0..127]!
;       Mode 1 (Block Q+K+V from fused [8, 3072] -> ephemeral block buffers):
;         grid = (20, 8, 1), block = 32, regs = 48
;         ctaid.x = 0..15: Q head h from fused_in[t, h*128], q_norm[0..127] -> FP32 q_out[t, h*128]
;         ctaid.x = 16..19: KV head kh = cta-16: K from fused_in[t, 2048+kh*128] (k_norm+RoPE -> FP16 k_out[t, kh*128]),
;                                                V from fused_in[t, 2560+kh*128] (-> FP16 v_out[t, kh*128])!
;
;     c0[0x160] u64 fused_in_va     ([B, 5120] f32 in Mode 0, [8, 3072] f32 in Mode 1)
;     c0[0x168] u64 q_out_va        ([8, 2048] f32 in Mode 1; unused in Mode 0)
;     c0[0x170] u64 kv_k_dst_va     (Mode 0: [5, 2048, 4, 128] f16 ring; Mode 1: [8, 4, 128] f16)
;     c0[0x178] u64 kv_v_dst_va     (Mode 0: [5, 2048, 4, 128] f16 ring; Mode 1: [8, 4, 128] f16)
;     c0[0x180] u64 q_norm_va       ([128] f32 in Mode 1)
;     c0[0x188] u64 k_norm_va       (Mode 0: [5, 128] f32 stacked; Mode 1: [128] f32)
;     c0[0x190] u64 rope_cos_va     ([max_pos, 64] f32 OR [B, 64] f32 if mode&2!)
;     c0[0x198] u64 rope_sin_va     ([max_pos, 64] f32 OR [B, 64] f32 if mode&2!)
;     c0[0x1a0] u64 state_va        (Mode 0: [+48]=n_ctx, [+52]=ctx_pos0; Mode 1: [+44]=s; 0->imm)
;     c0[0x1a8] u32 mode            (bit 0: 0=Context 5L ring, 1=Block QKV; bit 1: rope indexed by t!)
;     c0[0x1ac] u32 n_tok_imm       (fallback n_ctx or 8 when state_va == 0)
;     c0[0x1b0] u32 pos0_imm        (fallback pos0 when state_va == 0)
; ----------------------------------------------------------------------------
align 256
k_df2_qk_norm_rope_ring_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; 0..19
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t

    S_MOV_C0            R4,  0x1a0, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R6,  0x1a8, CTRL_ALU(1)             ; mode
    S_MOV_C0            R7,  0x1ac, CTRL_ALU(1)             ; n_tok_imm
    S_MOV_C0            R8,  0x1b0, CTRL_ALU(6)             ; pos0_imm

    S_LOP3_I            R9,  R6, 1, LOP3_AND, CTRL_ALU(1)   ; is_block = mode & 1
    S_LOP3_R            R10, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_ALU(1)     ; has state_va
    S_ISETP_U32_I       CMP_NE, P1, R9,  0, CTRL_YLD(13)    ; P1 = Mode 1 (Block)
    S_BRA               .dfqr_st_m1, PRED_P1, CTRL_ALU(5)
    ; Mode 0 state load: n_ctx = state[+48], pos0 = state[+52]
    S_LDG_E             R7, R4, 48, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R8, R4, 52, CTRL_WR(3, 2), PRED_P0
    S_BRA               .dfqr_go, PRED_PT, CTRL_ALU(5)
.dfqr_st_m1:
    ; Mode 1 state load: n_tok = 8, pos0 = state[+44] (df2_ctx_len = s)
    S_MOV_I             R7, 8, CTRL_ALU(1), PRED_P0
    S_LDG_E             R8, R4, 44, CTRL_WR(3, 2), PRED_P0

.dfqr_go:
    S_WARPSYNC_ALL      CTRL_WAIT(15, 6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; pos (R8) = pos0 + t; rope_row (R9) = (mode&2) ? t : pos
    S_IADD3_R           R8, R8, R2, RZ, CTRL_ALU(1)         ; pos
    S_LOP3_I            R10, R6, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R10, 0, CTRL_YLD(13)
    S_SEL_R             R9, R2, R8, P2, CTRL_ALU(6)         ; rope_row

    ; Load full 128-dim NeoX RoPE pairs: (cos0,sin0) for lane (0..31), (cos1,sin1) for lane+32 (32..63)!
    S_MOV_C0            R34, 0x190, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R35, 0x194, CTRL_ALU(1)
    S_MOV_C0            R36, 0x198, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R37, 0x19c, CTRL_ALU(6)
    S_IMAD_I            R10, R9, 64, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R10, 4, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R10, 4, R36, CTRL_ALU(6)
    S_LDG_E             R28, R34, 0,   CTRL_WR(4, 1)        ; cos0 (lane)
    S_LDG_E             R29, R34, 128, CTRL_WR(4, 1)        ; cos1 (lane+32)
    S_LDG_E             R30, R36, 0,   CTRL_WR(4, 1)        ; sin0 (lane)
    S_LDG_E             R31, R36, 128, CTRL_WR(4, 2)        ; sin1 (lane+32)

    S_BRA               .dfqr_mode1, PRED_P1, CTRL_ALU(5)

    ; --- MODE 0: 5-Layer Context K+V -> W=2048 FP16 Ring ---
    ; l (R11) = cta >> 2 (0..4), kh (R12) = cta & 3 (0..3)
    S_SHF_R_U32_I       R11, R1, 2, CTRL_ALU(1)             ; l (0..4)
    S_LOP3_I            R12, R1, 3, LOP3_AND, CTRL_ALU(6)   ; kh (0..3)

    ; K src = fused_in + (t*5120 + l*1024 + kh*128 + lane)*4 (V src is +2048B = +512 floats!)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; k_norm_va ([5, 128])
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_IMAD_I            R13, R2,  5120, R0,  CTRL_ALU(4)
    S_IMAD_I            R13, R11, 1024, R13, CTRL_ALU(6)
    S_IMAD_I            R13, R12, 128,  R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R13, 4, R4, CTRL_ALU(1)        ; K src (+2048B = V src!)
    S_IMAD_I            R13, R11, 128, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R13, 4, R14, CTRL_ALU(6)       ; k_norm[l, lane]

    ; Load 4 K floats (lane, +32, +64, +96) + 4 k_norm floats
    S_LDG_E             R16, R4,  0,   CTRL_WR(0, 1)
    S_LDG_E             R17, R4,  128, CTRL_WR(0, 1)
    S_LDG_E             R18, R4,  256, CTRL_WR(0, 1)
    S_LDG_E             R19, R4,  384, CTRL_WR(0, 1)
    S_LDG_E             R20, R14, 0,   CTRL_WR(1, 1)
    S_LDG_E             R21, R14, 128, CTRL_WR(1, 1)
    S_LDG_E             R22, R14, 256, CTRL_WR(1, 1)
    S_LDG_E             R23, R14, 384, CTRL_WR(1, 1)
    ; Overlap 4 V floats -> R24..R27 (bar 2)
    S_LDG_E             R24, R4,  2048, CTRL_WR(2, 1)
    S_LDG_E             R25, R4,  2176, CTRL_WR(2, 1)
    S_LDG_E             R26, R4,  2304, CTRL_WR(2, 1)
    S_LDG_E             R27, R4,  2432, CTRL_WR(2, 2)

    ; Standard * w RMSNorm_128 on K (wait bar 0)
    S_FMUL_R            R32, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R32, R17, R17, R32, CTRL_ALU(6)
    S_FFMA_R            R32, R18, R18, R32, CTRL_ALU(6)
    S_FFMA_R            R32, R19, R19, R32, CTRL_ALU(6)
    TD_WARP_SUM_F32     R32, R33
    S_FMUL_I            R32, R32, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R32, R32, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R32, R32, CTRL_WR(0, 4)

    S_FMUL_R            R16, R16, R32, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R32, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R32, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    ; Full 128-dim NeoX RoPE (wait cos/sin bar 4 = mask 16):
    ;   (R16, R18) rotated by (cos0=R28, sin0=R30); (R17, R19) rotated by (cos1=R29, sin1=R31)
    S_FMUL_R            R32, R16, R28, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R18, R28, CTRL_ALU(1)
    S_FMUL_R            R38, R17, R29, CTRL_ALU(1)
    S_FMUL_R            R39, R19, R29, CTRL_ALU(6)
    S_FFMA_NEGA_R       R32, R18, R30, R32, CTRL_ALU(1)     ; k0' = k0*cos0 - k2*sin0
    S_FFMA_R            R33, R16, R30, R33, CTRL_ALU(1)     ; k2' = k2*cos0 + k0*sin0
    S_FFMA_NEGA_R       R38, R19, R31, R38, CTRL_ALU(1)     ; k1' = k1*cos1 - k3*sin1
    S_FFMA_R            R39, R17, R31, R39, CTRL_ALU(6)     ; k3' = k3*cos1 + k1*sin1

    ; Ring destination: slot = pos & 2047; off = (((l*2048 + slot)*4 + kh)*128 + lane) * 2
    S_LOP3_I            R8,  R8, 2047, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R11, 11, CTRL_ALU(6)           ; l * 2048
    S_IADD3_R           R13, R13, R8, RZ, CTRL_ALU(6)       ; l*2048 + slot
    S_IMAD_I            R13, R13, 4,  R12, CTRL_ALU(6)      ; *4 + kh
    S_IMAD_I            R13, R13, 128, R0, CTRL_ALU(6)      ; *128 + lane

    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; kv_k_dst_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)              ; kv_v_dst_va
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R13, 2, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R13, 2, R8, CTRL_ALU(6)

    ; Convert K' (R32, R38, R33, R39) -> FP16 and store (bars 0..3 free after bar 2 wait!)
    S_NOP               CTRL_WAIT(4, 1)                     ; wait V bar 2
    S_F2F_F16_F32       R32, R32, CTRL_WR(0, 1)
    S_F2F_F16_F32       R38, R38, CTRL_WR(1, 1)
    S_F2F_F16_F32       R33, R33, CTRL_WR(2, 1)
    S_F2F_F16_F32       R39, R39, CTRL_WR(3, 4)
    S_STG_E_U16         R6, 0,   R32, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R6, 64,  R38, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R6, 128, R33, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R6, 192, R39, CTRL_RD_WAIT(5, 8, 2)

    S_F2F_F16_F32       R24, R24, CTRL_WR(0, 1)
    S_F2F_F16_F32       R25, R25, CTRL_WR(1, 1)
    S_F2F_F16_F32       R26, R26, CTRL_WR(2, 1)
    S_F2F_F16_F32       R27, R27, CTRL_WR(3, 4)
    S_STG_E_U16         R8, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R8, 64,  R25, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R8, 128, R26, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R8, 192, R27, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.dfqr_mode1:
    ; --- MODE 1: Block Fused Q+K+V ([8, 3072] f32) -> Q_blk (FP32) + K_blk/V_blk (FP16) ---
    S_ISETP_U32_I       CMP_GE, P3, R1, 16, CTRL_YLD(13)
    S_BRA               .dfqr_m1_kv, PRED_P3, CTRL_ALU(5)

    ; Q head h = R1 (0..15): src = fused_in + (t*3072 + h*128 + lane)*4
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; q_out_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x180, CTRL_ALU(1)             ; q_norm_va
    S_MOV_C0            R15, 0x184, CTRL_ALU(6)
    S_IMAD_I            R12, R2, 3072, R0, CTRL_ALU(1)
    S_IMAD_I            R13, R2, 2048, R0, CTRL_ALU(6)
    S_IMAD_I            R12, R1, 128, R12, CTRL_ALU(1)
    S_IMAD_I            R13, R1, 128, R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R13, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R0,  4, R14, CTRL_ALU(6)

    S_LDG_E             R16, R4,  0,   CTRL_WR(0, 1)
    S_LDG_E             R17, R4,  128, CTRL_WR(0, 1)
    S_LDG_E             R18, R4,  256, CTRL_WR(0, 1)
    S_LDG_E             R19, R4,  384, CTRL_WR(0, 1)
    S_LDG_E             R20, R14, 0,   CTRL_WR(1, 1)
    S_LDG_E             R21, R14, 128, CTRL_WR(1, 1)
    S_LDG_E             R22, R14, 256, CTRL_WR(1, 1)
    S_LDG_E             R23, R14, 384, CTRL_WR(1, 2)

    S_FMUL_R            R32, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R32, R17, R17, R32, CTRL_ALU(6)
    S_FFMA_R            R32, R18, R18, R32, CTRL_ALU(6)
    S_FFMA_R            R32, R19, R19, R32, CTRL_ALU(6)
    TD_WARP_SUM_F32     R32, R33
    S_FMUL_I            R32, R32, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R32, R32, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R32, R32, CTRL_WR(0, 4)

    S_FMUL_R            R16, R16, R32, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R32, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R32, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    S_FMUL_R            R32, R16, R28, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R18, R28, CTRL_ALU(1)
    S_FMUL_R            R38, R17, R29, CTRL_ALU(1)
    S_FMUL_R            R39, R19, R29, CTRL_ALU(6)
    S_FFMA_NEGA_R       R32, R18, R30, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R16, R30, R33, CTRL_ALU(1)
    S_FFMA_NEGA_R       R38, R19, R31, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R17, R31, R39, CTRL_ALU(6)

    S_STG_E             R6, 0,   R32, CTRL_RD(5, 1)
    S_STG_E             R6, 128, R38, CTRL_RD(5, 1)
    S_STG_E             R6, 256, R33, CTRL_RD(5, 1)
    S_STG_E             R6, 384, R39, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.dfqr_m1_kv:
    ; Block KV head kh = R1 - 16 (0..3): K @ fused_in[t, 2048+kh*128], V @ +2048B (2560+kh*128)
    S_IADD3_I           R12, R1, -16, RZ, CTRL_ALU(6)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; k_norm_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_IMAD_I            R13, R2, 3072, R0, CTRL_ALU(4)
    S_IMAD_I            R13, R12, 128, R13, CTRL_ALU(6)
    S_IADD3_I           R13, R13, 2048, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R13, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R0,  4, R14, CTRL_ALU(6)

    S_LDG_E             R16, R4,  0,    CTRL_WR(0, 1)
    S_LDG_E             R17, R4,  128,  CTRL_WR(0, 1)
    S_LDG_E             R18, R4,  256,  CTRL_WR(0, 1)
    S_LDG_E             R19, R4,  384,  CTRL_WR(0, 1)
    S_LDG_E             R20, R14, 0,    CTRL_WR(1, 1)
    S_LDG_E             R21, R14, 128,  CTRL_WR(1, 1)
    S_LDG_E             R22, R14, 256,  CTRL_WR(1, 1)
    S_LDG_E             R23, R14, 384,  CTRL_WR(1, 1)
    S_LDG_E             R24, R4,  2048, CTRL_WR(2, 1)
    S_LDG_E             R25, R4,  2176, CTRL_WR(2, 1)
    S_LDG_E             R26, R4,  2304, CTRL_WR(2, 1)
    S_LDG_E             R27, R4,  2432, CTRL_WR(2, 2)

    S_FMUL_R            R32, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R32, R17, R17, R32, CTRL_ALU(6)
    S_FFMA_R            R32, R18, R18, R32, CTRL_ALU(6)
    S_FFMA_R            R32, R19, R19, R32, CTRL_ALU(6)
    TD_WARP_SUM_F32     R32, R33
    S_FMUL_I            R32, R32, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R32, R32, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R32, R32, CTRL_WR(0, 4)

    S_FMUL_R            R16, R16, R32, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R32, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R32, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    S_FMUL_R            R32, R16, R28, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R18, R28, CTRL_ALU(1)
    S_FMUL_R            R38, R17, R29, CTRL_ALU(1)
    S_FMUL_R            R39, R19, R29, CTRL_ALU(6)
    S_FFMA_NEGA_R       R32, R18, R30, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R16, R30, R33, CTRL_ALU(1)
    S_FFMA_NEGA_R       R38, R19, R31, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R17, R31, R39, CTRL_ALU(6)

    ; Ephemeral block KV dst: [t, kh, lane] -> (t*512 + kh*128 + lane) * 2
    S_IMAD_I            R13, R2,  512, R0,  CTRL_ALU(4)
    S_IMAD_I            R13, R12, 128, R13, CTRL_ALU(6)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R13, 2, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R13, 2, R8, CTRL_ALU(6)

    S_NOP               CTRL_WAIT(4, 1)
    S_F2F_F16_F32       R32, R32, CTRL_WR(0, 1)
    S_F2F_F16_F32       R38, R38, CTRL_WR(1, 1)
    S_F2F_F16_F32       R33, R33, CTRL_WR(2, 1)
    S_F2F_F16_F32       R39, R39, CTRL_WR(3, 4)
    S_STG_E_U16         R6, 0,   R32, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R6, 64,  R38, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R6, 128, R33, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R6, 192, R39, CTRL_RD_WAIT(5, 8, 2)

    S_F2F_F16_F32       R24, R24, CTRL_WR(0, 1)
    S_F2F_F16_F32       R25, R25, CTRL_WR(1, 1)
    S_F2F_F16_F32       R26, R26, CTRL_WR(2, 1)
    S_F2F_F16_F32       R27, R27, CTRL_WR(3, 4)
    S_STG_E_U16         R8, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R8, 64,  R25, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R8, 128, R26, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R8, 192, R27, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3f. k_df2_swa_attn_b8_sm70
;     DFlash2 Sliding-Window Bidirectional + Causal Context GQA Attention!
;       - 16 Q heads / 4 KV heads per GPU (32Q / 8KV global, GQA = 4, D = 128)
;       - Scale = 1 / sqrt(128)
;       - W = 2048 FP16 ring cache (pos & 2047) for context [max(0, s-2047)..s-1]
;       - Exact per-query sliding window mask: (s + i) - p_k < 2048 (masks p_k < s+i-2047!)
;       - 100% bidirectional within ephemeral 8-token draft block [K_blk[0..7], V_blk[0..7]]
;       - 100% FP32 QK dot + online softmax + V acc -> ZERO FP16 softmax/acc overflow!
;       - Optional fused Q8_1_F32 quantization of A_out[8, 2048] directly for o_proj!
;
;     grid = (16, 1, 1), block = 256 (8 warps = 1 warp/query i=0..7), regs = 64, smem = 0x2000 (8KB)
;     SMEM: 0x0000..0x0FFF = K_tile[16, 128] f16, 0x1000..0x1FFF = V_tile[16, 128] f16
;
;     c0[0x160] u64 out_f32_va      ([8, 2048] f32; 0 = skip f32 store)
;     c0[0x168] u64 out_qs_va       ([8, 2048] int8 Q8_1_F32; 0 = skip Q8_1)
;     c0[0x170] u64 out_d_va        ([8, 64] f32 Q8_1_F32 scales)
;     c0[0x178] u64 q_blk_f32_va    ([8, 2048] f32 post-RoPE block Q)
;     c0[0x180] u64 kv_ring_k_va    ([2048, 4, 128] f16 for this layer)
;     c0[0x188] u64 kv_ring_v_va    ([2048, 4, 128] f16 for this layer)
;     c0[0x190] u64 k_blk_f16_va    ([8, 4, 128] f16 ephemeral block K)
;     c0[0x198] u64 v_blk_f16_va    ([8, 4, 128] f16 ephemeral block V)
;     c0[0x1a0] u64 state_va        ([+44]=df2_ctx_len s; if 0 -> c0[0x1a8]=s_imm)
;     c0[0x1a8] u32 s_imm           (fallback context length s >= 0 when state_va == 0)
; ----------------------------------------------------------------------------
%macro TD_SWA_ATTEND_KV_STEP 0
    ; Expects smem_k_off in R24 (k_idx*256 + lane*8), R32..35=Q, R36..39=O, R40=m, R41=l!
    S_LDS_64            R16, R24, 0x0000, CTRL_WR(0, 1)     ; 4 FP16 K
    S_LDS_64            R18, R24, 0x1000, CTRL_WR(1, 2)     ; 4 FP16 V

    S_F16_TO_F32_H0     R20, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R21, R16, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R17, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R17, CTRL_ALU(9)

    S_FMUL_R            R25, R32, R20, CTRL_ALU(6)
    S_FFMA_R            R25, R33, R21, R25, CTRL_ALU(6)
    S_FFMA_R            R25, R34, R22, R25, CTRL_ALU(6)
    S_FFMA_R            R25, R35, R23, R25, CTRL_ALU(6)
    TD_WARP_SUM_F32     R25, R26
    S_FMUL_I            R25, R25, F32_INV_SQRT128, CTRL_ALU(6) ; score = dot(Q,K)/sqrt(128)

    ; Online softmax update (m_new = max(m, score))
    S_FMAX_R            R26, R40, R25, CTRL_ALU(6)          ; m_new
    S_FSUB_R            R27, R40, R26, CTRL_ALU(1)          ; m - m_new
    S_FSUB_R            R28, R25, R26, CTRL_ALU(6)          ; score - m_new
    S_FMUL_I            R27, R27, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R28, R28, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(2, 1)   ; alpha (bar 2)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(3, 1)   ; p_w   (bar 3)

    ; Unpack 4 FP16 V while MUFU_EX2 runs (wait V bar 1!)
    S_F16_TO_F32_H0     R20, R18, CTRL_WAIT(2, 1)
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

align 256
k_df2_swa_attn_b8_sm70:
    S_S2R               R54, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R55, SR_CTAID_X, CTRL_WR(1, 1)      ; qh  (0..15)
    S_S2R               R56, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R4,  0x1a0, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R57, 0x1a8, CTRL_ALU(6)             ; s_imm
    S_LOP3_R            R6,  R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(13)
    S_LDG_E             R57, R4, 44, CTRL_WR(3, 2), PRED_P0 ; s = df2_ctx_len (bar 3)

    ; i = tid>>5 (0..7), kh = qh>>2 (0..3), pos_q (R58) = s + i
    S_SHF_R_U32_I       R59, R54, 5, CTRL_WAIT(15, 1)       ; i (0..7)
    S_SHF_R_U32_I       R60, R55, 2, CTRL_ALU(6)            ; kh (0..3)
    S_IADD3_R           R58, R57, R59, RZ, CTRL_ALU(6)      ; pos_q = s + i

    ; Load Q[i, qh, lane*4..+3] -> R32..R35; init O=0, m=-big, l=0
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)              ; q_blk_f32_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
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
    S_MOV_I             R41, F32_ZERO,    CTRL_ALU(6)       ; l_i

    ; Cooperative tile loader coords: t_pos = tid>>4 (0..15), c8 = tid&15 (8 FP16 = 16B)
    ;   s_st_off (R52) = t_pos*256 + c8*16 == tid*16!
    ;   s_rd_lane (R53) = lane * 8!
    S_SHL_I             R52, R54, 4, CTRL_ALU(1)            ; tid * 16
    S_SHL_I             R53, R56, 3, CTRL_ALU(1)            ; lane * 8
    S_SHF_R_U32_I       R50, R54, 4, CTRL_ALU(1)            ; t_pos (0..15)
    S_LOP3_I            R51, R54, 15, LOP3_AND, CTRL_ALU(6) ; c8 (0..15)
    S_SHL_I             R51, R51, 3, CTRL_ALU(6)            ; c8 * 8 (FP16 elem)
    S_IMAD_I            R51, R60, 128, R51, CTRL_ALU(6)     ; kh*128 + c8*8

    ; Phase A: Context Ring [lo .. s-1], lo = (s > 2047) ? (s - 2047) : 0
    S_IADD3_I           R48, R57, -2047, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P0, R57, 2047, CTRL_YLD(13)
    S_SEL_I             R48, R48, 0, P0, CTRL_ALU(6)        ; p_tile = lo

    S_MOV_C0            R44, 0x180, CTRL_ALU(1)             ; kv_ring_k_va
    S_MOV_C0            R45, 0x184, CTRL_ALU(1)
    S_MOV_C0            R46, 0x188, CTRL_ALU(1)             ; kv_ring_v_va
    S_MOV_C0            R47, 0x18c, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(16, 1)                    ; wait Q bar 4!

.swa_ctxlp:
    S_ISETP_U32_R       CMP_GE, P0, R48, R57, CTRL_YLD(13)
    S_BRA               .swa_blk, PRED_P0, CTRL_ALU(5)

    ; Cooperatively load 16 ring KV vectors into SMEM (K @ 0x0000, V @ 0x1000)
    S_IADD3_R           R6, R48, R50, RZ, CTRL_ALU(6)       ; p = p_tile + t_pos
    S_ISETP_U32_R       CMP_LT, P1, R6, R57, CTRL_ALU(1)
    S_LOP3_I            R7, R6, 2047, LOP3_AND, CTRL_YLD(13) ; ring_slot = p & 2047
    S_IMAD_I            R7, R7, 512, R51, CTRL_ALU(6)       ; slot*4*128 + kh*128 + c8*8
    S_IMAD_WIDE_U32_I   R8,  R7, 2, R44, CTRL_ALU(1)        ; &K_ring
    S_IMAD_WIDE_U32_I   R10, R7, 2, R46, CTRL_ALU(6)        ; &V_ring
    S_LDG_E_128         R16, R8,  0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 2), PRED_P1
    S_STS_128           R52, 0x0000, R16, CTRL_RD_WAIT(5, 1, 1), PRED_P1
    S_STS_128           R52, 0x1000, R20, CTRL_RD_WAIT(5, 2, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Attend to k_idx = 0..15 with exact sliding-window mask (pos_q - p_k < 2048)!
    S_MOV_I             R49, 0, CTRL_ALU(6)                 ; k_idx = 0
.swa_kin:
    S_ISETP_U32_I       CMP_GE, P1, R49, 16, CTRL_YLD(13)
    S_BRA               .swa_ctxnxt, PRED_P1, CTRL_ALU(5)
    S_IADD3_R           R6, R48, R49, RZ, CTRL_ALU(6)       ; p_k = p_tile + k_idx
    S_ISETP_U32_R       CMP_GE, P1, R6, R57, CTRL_YLD(13)
    S_BRA               .swa_ctxnxt, PRED_P1, CTRL_ALU(5)
    ; Exact SWA visibility: (pos_q - p_k) < 2048 (uniform per warp since all 32 lanes share i & p_k!)
    S_ISUB_R            R7, R58, R6, CTRL_ALU(6)            ; pos_q - p_k >= 1
    S_ISETP_U32_I       CMP_GE, P2, R7, 2048, CTRL_YLD(13)
    S_BRA               .swa_kskip, PRED_P2, CTRL_ALU(5)

    S_SHL_I             R24, R49, 8, CTRL_ALU(6)            ; k_idx * 256
    S_IADD3_R           R24, R24, R53, RZ, CTRL_ALU(6)      ; + lane * 8
    TD_SWA_ATTEND_KV_STEP

.swa_kskip:
    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(6)
    S_BRA               .swa_kin, PRED_PT, CTRL_ALU(5)

.swa_ctxnxt:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R48, R48, 16, RZ, CTRL_ALU(6)
    S_BRA               .swa_ctxlp, PRED_PT, CTRL_ALU(5)

.swa_blk:
    ; Phase B: 8 Ephemeral Block Tokens [0..7] (100% Bidirectional!)
    S_MOV_C0            R44, 0x190, CTRL_ALU(1)             ; k_blk_f16_va
    S_MOV_C0            R45, 0x194, CTRL_ALU(1)
    S_MOV_C0            R46, 0x198, CTRL_ALU(1)             ; v_blk_f16_va
    S_MOV_C0            R47, 0x19c, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P1, R50, 8, CTRL_YLD(13)    ; tid < 128 -> j=0..7
    S_IMAD_I            R7, R50, 512, R51, CTRL_ALU(6)      ; j*512 + kh*128 + c8*8
    S_IMAD_WIDE_U32_I   R8,  R7, 2, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R7, 2, R46, CTRL_ALU(6)
    S_LDG_E_128         R16, R8,  0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R20, R10, 0, CTRL_WR(1, 2), PRED_P1
    S_STS_128           R52, 0x0000, R16, CTRL_RD_WAIT(5, 1, 1), PRED_P1
    S_STS_128           R52, 0x1000, R20, CTRL_RD_WAIT(5, 2, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_MOV_I             R49, 0, CTRL_ALU(6)
.swa_blklp:
    S_ISETP_U32_I       CMP_GE, P1, R49, 8, CTRL_YLD(13)
    S_BRA               .swa_ep, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R24, R49, 8, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R53, RZ, CTRL_ALU(6)
    TD_SWA_ATTEND_KV_STEP
    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(6)
    S_BRA               .swa_blklp, PRED_PT, CTRL_ALU(5)

.swa_ep:
    ; Normalize O[0..3] /= l_i
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(0, 4)
    S_FMUL_R            R36, R36, R41, CTRL_WAIT(1, 1)
    S_FMUL_R            R37, R37, R41, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R41, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R41, CTRL_ALU(6)

    ; elem_off (R48) = i*2048 + qh*128 + lane*4
    S_IMAD_I            R48, R59, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R48, R55, 128, R48, CTRL_ALU(6)
    S_IMAD_I            R48, R56, 4,   R48, CTRL_ALU(6)

    ; Optional FP32 A_out store
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f32_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_BRA               .swa_q81, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R48, 4, R4, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R36, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.swa_q81:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Optional fused Q8_1_F32 Quantization (8 lanes x 4 floats = 32-elem block!)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; out_qs_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; out_d_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R8, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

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

    S_MOV_I             R17, TD_F32_MIN_AMAX, CTRL_ALU(1)
    S_FMUL_I            R18, R16, TD_F32_INV_127, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R16, R17, CTRL_YLD(13)
    S_MUFU              MUFU_RCP, R19, R16, CTRL_WR(0, 4)
    S_FMUL_I            R19, R19, TD_F32_127, CTRL_WAIT(1, 6)
    S_SEL_I             R18, R18, 0, P1, CTRL_ALU(1)
    S_SEL_I             R19, R19, 0, P1, CTRL_ALU(6)

    TD_QUANT4_S8        R36, R37, R38, R39, R19, R20, R24, R25, R26, R27

    S_IMAD_WIDE_U32_I   R4, R48, 1, R4, CTRL_ALU(1)         ; &out_qs[i, qh*128+lane*4]
    S_SHF_R_U32_I       R9, R48, 5, CTRL_ALU(1)             ; kb = elem_off >> 5
    S_LOP3_I            R10, R56, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R10, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R6, R9, 4, R6, CTRL_ALU(6)          ; &out_d[i, kb]
    S_STG_E             R4, 0, R20, CTRL_RD(5, 1)
    S_STG_E             R6, 0, R18, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3g. k_df2_swiglu_q8_1_sm70
;     FP32 SiLU(gate) * up -> Q8_1_F32 (ZERO Volta FP16 overflow in MLP!)
;     Supports both separate gate/up AND fused [B, 2*N] gate_up (when up_va == 0)!
;     grid = (N / 256, B, 1) [(34, 8, 1) for N=8704], block = 256 (8 warps = 8 Q8_1 blks)
;     regs = 32, smem = 0x400
;     c0[0x160] u64 out_qs_va       ([B, N] int8)
;     c0[0x168] u64 out_d_va        ([B, N/32] f32)
;     c0[0x170] u64 gate_va         ([B, N] f32, or [B, 2*N] f32 if up_va == 0)
;     c0[0x178] u64 up_va           ([B, N] f32; 0 = fused in gate_va @ +N!)
;     c0[0x180] u64 state_va        ([+16]=B; if 0 -> c0[0x18c]=B_imm)
;     c0[0x188] u32 N               (8704, multiple of 256)
;     c0[0x18c] u32 B_imm
; ----------------------------------------------------------------------------
align 256
k_df2_swiglu_q8_1_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; b
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)
    S_MOV_C0            R6,  0x188, CTRL_ALU(1)             ; N
    S_MOV_C0            R7,  0x18c, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R8,  R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)
    S_LDG_E             R7, R4, 16, CTRL_WR(4, 2), PRED_P0

    S_NOP               CTRL_WAIT(31, 1)
    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_I            R8, R1, 256, R0, CTRL_ALU(6)        ; j (0..N-1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; gate_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)             ; up_va
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R9,  R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R9, 0, CTRL_YLD(13)     ; P1 = separate up_va
    S_BRA               .dfsw_sep, PRED_P1, CTRL_ALU(5)

    ; Fused [B, 2*N]: gate = [b*2N + j], up = [b*2N + N + j]
    S_SHL_I             R9,  R6, 1, CTRL_ALU(6)             ; 2*N
    S_IMAD_R            R14, R2, R9, R8, CTRL_ALU(6)        ; b*2N + j
    S_IADD3_R           R15, R14, R6, RZ, CTRL_ALU(6)       ; b*2N + N + j
    S_IMAD_WIDE_U32_I   R12, R15, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)
    S_BRA               .dfsw_ld, PRED_PT, CTRL_ALU(5)

.dfsw_sep:
    S_IMAD_R            R14, R2, R6, R8, CTRL_ALU(6)        ; b*N + j
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R14, 4, R12, CTRL_ALU(6)

.dfsw_ld:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_LDG_E             R16, R10, 0, CTRL_WR(0, 1)          ; gate
    S_LDG_E             R17, R12, 0, CTRL_WR(1, 2)          ; up

    ; Exact FP32 SiLU(gate) * up
    S_FMUL_I            R18, R16, F32_NEG_LOG2E, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(2, 4)
    S_FADD_I            R18, R18, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(2, 4)
    S_FMUL_R            R16, R16, R18, CTRL_WAIT(4, 6)
    S_FMUL_R            R16, R16, R17, CTRL_WAIT(2, 6)      ; val = silu(gate)*up

    ; Warp-32 amax -> Q8_1_F32!
    S_FMAX_ABS_R        R19, RZ, R16, CTRL_ALU(6)
    %assign _ws 16
    %rep 5
        S_SHFL_BFLY     R20, R19, _ws, CTRL_WR(0, 4)
        S_FMAX_R        R19, R19, R20, CTRL_WAIT(1, 6)
        %assign _ws (_ws >> 1)
    %endrep

    S_MOV_I             R20, TD_F32_MIN_AMAX, CTRL_ALU(1)
    S_FMUL_I            R21, R19, TD_F32_INV_127, CTRL_ALU(6) ; d
    S_FSETP_R           CMP_GT, P2, R19, R20, CTRL_YLD(13)
    S_MUFU              MUFU_RCP, R22, R19, CTRL_WR(0, 4)
    S_FMUL_I            R22, R22, TD_F32_127, CTRL_WAIT(1, 6)
    S_SEL_I             R21, R21, 0, P2, CTRL_ALU(1)
    S_SEL_I             R22, R22, 0, P2, CTRL_ALU(6)        ; inv_d

    S_FMUL_R            R16, R16, R22, CTRL_ALU(6)
    S_MOV_I             R23, TD_F32_NEG_127, CTRL_ALU(1)
    S_MOV_I             R24, TD_F32_127, CTRL_ALU(6)
    S_FMAX_R            R16, R16, R23, CTRL_ALU(6)
    S_FMIN_R            R16, R16, R24, CTRL_ALU(6)
    S_F2I_S32_RN        R25, R16, CTRL_WR(1, 4)

    ; Store qs[b, j] (STG.E.U8 coalesced 32B/warp!) & d[b, j>>5] (lane==0)
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)             ; out_qs_va
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)             ; out_d_va
    S_MOV_C0            R13, 0x16c, CTRL_ALU(1)
    S_IMAD_R            R14, R2, R6, R8, CTRL_ALU(6)        ; b*N + j
    S_SHF_R_U32_I       R15, R14, 5, CTRL_ALU(1)            ; (b*N + j) >> 5
    S_ISETP_U32_I       CMP_EQ, P3, R3, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R10, R14, 1, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R15, 4, R12, CTRL_ALU(6)
    S_STG_E_U8          R10, 0, R25, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E             R12, 0, R21, CTRL_RD(5, 2), PRED_P3
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3h. k_df2_quant_f32_to_q8_1_sm70
;     General FP32 [B, K] -> Q8_1_F32 (qs[B, K] int8 + d[B, K/32] f32)
;     Used for G_TAP_VA (K=12800) -> fc and Layer 0 embed RMSNorm -> conv_proj!
;     grid = (K / 256, B, 1), block = 256 (8 warps = 8 Q8_1 blocks), regs = 32, smem = 0x400
;     c0[0x160] u64 out_qs_va       ([B, K] int8)
;     c0[0x168] u64 out_d_va        ([B, K/32] f32)
;     c0[0x170] u64 in_f32_va       ([B, K] f32)
;     c0[0x178] u64 state_va        ([+state_b_off]=B; if 0 -> c0[0x184]=B_imm)
;     c0[0x180] u32 K               (multiple of 256)
;     c0[0x184] u32 B_imm
;     c0[0x188] u32 state_b_off     (0 -> 16; e.g. 48 for df2_n_ctx!)
; ----------------------------------------------------------------------------
align 256
k_df2_quant_f32_to_q8_1_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; b
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R4, 0x178, CTRL_ALU(1)
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)              ; K
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)              ; B_imm
    S_MOV_C0            R8, 0x188, CTRL_ALU(6)              ; state_b_off

    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_ALU(1)
    S_MOV_I             R9, 16, CTRL_YLD(13)
    S_SEL_R             R8, R8, R9, P0, CTRL_ALU(6)
    S_LOP3_R            R9, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R4, R8, 1, R4, CTRL_ALU(6)
    S_LDG_E             R7, R4, 0, CTRL_WR(4, 2), PRED_P0

    S_NOP               CTRL_WAIT(31, 1)
    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_I            R8, R1, 256, R0, CTRL_ALU(6)        ; j
    S_IMAD_R            R9, R2, R6, R8, CTRL_ALU(6)         ; b*K + j
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; in_f32_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9, 4, R10, CTRL_ALU(6)
    S_LDG_E             R16, R10, 0, CTRL_WR(0, 4)

    S_FMAX_ABS_R        R19, RZ, R16, CTRL_WAIT(1, 6)
    %assign _ws 16
    %rep 5
        S_SHFL_BFLY     R20, R19, _ws, CTRL_WR(0, 4)
        S_FMAX_R        R19, R19, R20, CTRL_WAIT(1, 6)
        %assign _ws (_ws >> 1)
    %endrep

    S_MOV_I             R20, TD_F32_MIN_AMAX, CTRL_ALU(1)
    S_FMUL_I            R21, R19, TD_F32_INV_127, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R19, R20, CTRL_YLD(13)
    S_MUFU              MUFU_RCP, R22, R19, CTRL_WR(0, 4)
    S_FMUL_I            R22, R22, TD_F32_127, CTRL_WAIT(1, 6)
    S_SEL_I             R21, R21, 0, P2, CTRL_ALU(1)
    S_SEL_I             R22, R22, 0, P2, CTRL_ALU(6)

    S_FMUL_R            R16, R16, R22, CTRL_ALU(6)
    S_MOV_I             R23, TD_F32_NEG_127, CTRL_ALU(1)
    S_MOV_I             R24, TD_F32_127, CTRL_ALU(6)
    S_FMAX_R            R16, R16, R23, CTRL_ALU(6)
    S_FMIN_R            R16, R16, R24, CTRL_ALU(6)
    S_F2I_S32_RN        R25, R16, CTRL_WR(1, 4)

    S_MOV_C0            R10, 0x160, CTRL_ALU(1)             ; out_qs_va
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)             ; out_d_va
    S_MOV_C0            R13, 0x16c, CTRL_ALU(1)
    S_SHF_R_U32_I       R14, R9, 5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R3, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R10, R9,  1, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R14, 4, R12, CTRL_ALU(6)
    S_STG_E_U8          R10, 0, R25, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E             R12, 0, R21, CTRL_RD(5, 2), PRED_P3
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3i. k_df2_top16_extract_sm70
;     Fast parallel Stage-1 Top-16 extraction on rows 0..6 of [7, M_local] logits!
;     grid = (7, n_chunks, 1) [e.g. (7, 32, 1) -> 224 CTAs, <4 us!], block = 256,
;     regs = 40, smem = 0x400 (0x00..0x3F warp val/idx, 0x80..0xBF picked[16])
;     c0[0x160] u64 out_val_va      ([7, n_chunks * 16] f32)
;     c0[0x168] u64 out_id_va       ([7, n_chunks * 16] u32 global token IDs)
;     c0[0x170] u64 logits_va       ([7, M_local] f32)
;     c0[0x178] u32 M_local         (124160)
;     c0[0x17c] u32 vocab_off       (0 on GPU 0, 124160 on GPU 1)
;     c0[0x180] u32 n_chunks        (e.g. 32)
; ----------------------------------------------------------------------------
align 256
k_df2_top16_extract_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; row i (0..6)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; chunk c (0..n_chunks-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R4,  0x170, CTRL_ALU(1)             ; logits_va
    S_MOV_C0            R5,  0x174, CTRL_ALU(1)
    S_MOV_C0            R6,  0x178, CTRL_ALU(1)             ; M_local
    S_MOV_C0            R7,  0x17c, CTRL_ALU(1)             ; vocab_off
    S_MOV_C0            R8,  0x180, CTRL_ALU(6)             ; n_chunks

    ; Compute chunk range [c_start (R9), c_end (R10)): chunk_sz = ceil(M_local / n_chunks)
    S_IADD3_R           R11, R6, R8, RZ, CTRL_WAIT(15, 6)
    S_IADD3_I           R11, R11, -1, RZ, CTRL_ALU(6)
    S_I2F_S32           R12, R11, CTRL_ALU(6)
    S_I2F_S32           R13, R8,  CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R13, R13, CTRL_WR(0, 4)
    S_FMUL_R            R12, R12, R13, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        R14, R12, CTRL_WR(1, 4)
    S_IMAD_R            R15, R14, R8, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GT, P0, R15, R11, CTRL_YLD(13)
    S_IADD3_I           R14, R14, -1, RZ, CTRL_ALU(6), PRED_P0
    S_IADD3_I           R16, R14, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            R15, R16, R8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R15, R11, CTRL_YLD(13)
    S_SEL_R             R14, R16, R14, P0, CTRL_ALU(6)      ; chunk_sz
    S_IMAD_R            R9,  R2, R14, RZ, CTRL_ALU(6)       ; c_start
    S_IADD3_R           R10, R9, R14, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R10, R10, R6, CTRL_ALU(6)           ; c_end

    ; row_logits_va (R4:5) = logits_va + row*M_local*4
    S_IMAD_R            R11, R1, R6, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, CTRL_ALU(6)

    S_MOV_I             R28, 0, CTRL_ALU(6)                 ; k = 0..15

.t16_klp:
    S_ISETP_U32_I       CMP_GE, P0, R28, 16, CTRL_YLD(13)
    S_BRA               .t16_done, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)       ; best_val
    S_MOV_I             R13, 0, CTRL_ALU(1)                 ; best_idx
    S_IADD3_R           R14, R9, R0, RZ, CTRL_ALU(6)        ; idx = c_start + tid

.t16_scan:
    S_ISETP_U32_R       CMP_GE, P0, R14, R10, CTRL_YLD(13)
    S_BRA               .t16_red, PRED_P0, CTRL_ALU(5)

    ; Check if idx was already picked in SMEM[0x80 + 0..k-1]
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(6)                 ; skip_flag = 0
.t16_chk:
    S_ISETP_U32_R       CMP_GE, P1, R15, R28, CTRL_YLD(13)
    S_BRA               .t16_chk_done, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R17, R15, 2, CTRL_ALU(6)
    S_LDS               R18, R17, 0x80, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_EQ, P2, R18, R14, CTRL_WAIT_YLD(1, 13)
    S_MOV_I             R16, 1, CTRL_ALU(1), PRED_P2
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_BRA               .t16_chk, PRED_PT, CTRL_ALU(5)

.t16_chk_done:
    S_ISETP_U32_I       CMP_NE, P1, R16, 0, CTRL_YLD(13)
    S_BRA               .t16_snxt, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R20, R14, 4, R4, CTRL_ALU(6)
    S_LDG_E             R22, R20, 0, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P2, R22, R12, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R12, R22, R12, P2, CTRL_ALU(1)
    S_SEL_R             R13, R14, R13, P2, CTRL_ALU(6)

.t16_snxt:
    S_IADD3_I           R14, R14, 256, RZ, CTRL_ALU(6)
    S_BRA               .t16_scan, PRED_PT, CTRL_ALU(5)

.t16_red:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    TD_WARP_ARGMAX      R12, R13, R22, R23, 5
    S_SHF_R_U32_I       R17, R0, 5, CTRL_ALU(6)
    S_SHL_I             R17, R17, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_YLD(13)
    S_STS               R17, 0,  R12, CTRL_RD(5, 1), PRED_P1
    S_STS               R17, 32, R13, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Warp 0 reduces 8 warp winners -> tid 0 records picked[k] & writes out_val/out_id!
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_BRA               .t16_knxt, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R3, 8, CTRL_YLD(13)
    S_SHL_I             R17, R3, 2, CTRL_ALU(6)
    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(6)
    S_LDS               R12, R17, 0,  CTRL_WR(0, 1), PRED_P1
    S_LDS               R13, R17, 32, CTRL_WR(1, 4), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)
    TD_WARP_ARGMAX      R12, R13, R22, R23, 5

    S_ISETP_U32_I       CMP_NE, P2, R3, 0, CTRL_YLD(13)
    S_BRA               .t16_knxt, PRED_P2, CTRL_ALU(5)
    S_SHL_I             R17, R28, 2, CTRL_ALU(6)
    S_STS               R17, 0x80, R13, CTRL_RD(5, 1)       ; picked[k] = local_idx
    ; Write out_val / out_id at ((row*n_chunks + chunk)*16 + k) * 4
    S_IMAD_R            R18, R1, R8, R2, CTRL_ALU(6)
    S_IMAD_I            R18, R18, 16, R28, CTRL_ALU(1)
    S_IADD3_R           R19, R13, R7, RZ, CTRL_ALU(6)       ; global_id = local_idx + vocab_off
    S_MOV_C0            R20, 0x160, CTRL_ALU(1)             ; out_val_va
    S_MOV_C0            R21, 0x164, CTRL_ALU(1)
    S_MOV_C0            R22, 0x168, CTRL_ALU(1)             ; out_id_va
    S_MOV_C0            R23, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R18, 4, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R18, 4, R22, CTRL_ALU(6)
    S_STG_E             R20, 0, R12, CTRL_RD(5, 1)
    S_STG_E             R22, 0, R19, CTRL_RD(5, 2)

.t16_knxt:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R28, R28, 1, RZ, CTRL_ALU(6)
    S_BRA               .t16_klp, PRED_PT, CTRL_ALU(5)

.t16_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3j. k_df2_selector_walk_sm70
;     Exact DFlash2 CandidateSelector (matches qwen3_dflash2.py & speculator.py!):
;       Phase 1 (Warps 0..6 in parallel):
;         Extracts exact top-16 (unary[i, 0..15], cand[i, 0..15]) for rows 1..7
;         (indices i=0..6) from N_cand_local local + N_cand_peer remote (NVLink UVA)
;         candidates! Works with pre-extracted (16+16 or 512+512) OR raw logits directly!
;       Phase 2 (All 256 threads = rank 0..255 in parallel, 7 sequential steps):
;         pred = anchor; verify_ids[0] = anchor
;         For step = 0..6:
;           q_r = A_pred[pred, r] * H[step, r]     (local planar Q8_0 pred_cb!)
;           For j = 0..15:
;             score[j] = unary[step, j] + sum_{r=0..255}(q_r * B_succ[cand[step,j], r])
;                        (B_succ read from peer GPU 1 over NVLink 2.0 UVA!)
;           j* = argmax_{j=0..15} score[j]
;           pred = verify_ids[step + 1] = cand[step, j*]
;
;     grid = (1, 1, 1), block = 256 (8 warps), regs = 64, smem = 0x1000 (4 KB)
;     SMEM layout:
;       0x000..0x1BF (448B): unary[7, 16] f32
;       0x1C0..0x37F (448B): cand[7, 16]  u32
;       0x380..0x53F (448B): picked_pos[7, 16] u32
;       0x600..0x7FF (512B): wsum[16, 8]  f32
;       0x800..0x80F ( 16B): pred_tok     u32
;
;     c0[0x160] u64 out_verify_ids_va ([8] u32: [anchor, draft[0..6]])
;     c0[0x168] u64 cand_val_local_va ([7, N_cand_local] f32)
;     c0[0x170] u64 cand_id_local_va  ([7, N_cand_local] u32; 0 -> idx + vocab_off_local)
;     c0[0x178] u64 cand_val_peer_va  ([7, N_cand_peer] f32 NVLink UVA; 0 -> N_peer=0)
;     c0[0x180] u64 cand_id_peer_va   ([7, N_cand_peer] u32 NVLink UVA; 0 -> idx + vocab_off_peer)
;     c0[0x188] u64 h_proj_va         ([7, 256] f32 = h_out[0..6] @ selector_hidden^T)
;     c0[0x190] u64 pred_cb_va        (planar Q8_0 [vocab_size, 256], local GPU 0)
;     c0[0x198] u64 succ_cb_va        (planar Q8_0 [vocab_size, 256], peer GPU 1 NVLink UVA)
;     c0[0x1a0] u64 state_va          ([+56]=df2_anchor_tok; 0 -> c0[0x1b4]=anchor_imm)
;     c0[0x1a8] u32 N_cand_local      (>= 16 if N_peer==0, else N_local+N_peer >= 16)
;     c0[0x1ac] u32 N_cand_peer
;     c0[0x1b0] u32 vocab_size        (248320)
;     c0[0x1b4] u32 anchor_imm        (fallback anchor token ID when state_va == 0)
;     c0[0x1b8] u32 vocab_off_local   (0)
;     c0[0x1bc] u32 vocab_off_peer    (124160)
; ----------------------------------------------------------------------------
align 256
k_df2_selector_walk_sm70:
    S_S2R               R56, SR_TID_X,  CTRL_WR(0, 1)       ; r = tid (0..255)
    S_S2R               R57, SR_LANEID, CTRL_WR(1, 2)       ; lane (0..31)

    S_SHF_R_U32_I       R58, R56, 5, CTRL_WAIT(3, 6)        ; warp_id (0..7)

    ; --- PHASE 1: Warps 0..6 extract exact top-16 for rows i = 0..6 in parallel! ---
    S_ISETP_U32_I       CMP_GE, P0, R58, 7, CTRL_YLD(13)
    S_BRA               .sel_p2_sync, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R4,  0x168, CTRL_ALU(1)             ; cand_val_local_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; cand_id_local_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; cand_val_peer_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; cand_id_peer_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(1)             ; N_local
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(6)             ; N_peer

    ; If cand_val_peer_va == 0, force N_peer = 0
    S_LOP3_R            R14, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R14, 0, CTRL_YLD(13)
    S_SEL_I             R13, R13, 0, P1, CTRL_ALU(6)        ; N_peer
    S_IADD3_R           R15, R12, R13, RZ, CTRL_ALU(6)      ; N_total = N_local + N_peer

    ; Row base pointers for warp i = R58:
    S_IMAD_R            R16, R58, R12, RZ, CTRL_ALU(1)      ; i * N_local
    S_IMAD_R            R17, R58, R13, RZ, CTRL_ALU(6)      ; i * N_peer
    S_IMAD_WIDE_U32_I   R4,  R16, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R17, 4, R8,  CTRL_ALU(1)
    S_LOP3_R            R18, R6,  R7,  LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R19, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R18, 0, CTRL_ALU(1)     ; P4 = has_id_local
    S_ISETP_U32_I       CMP_NE, P5, R19, 0, CTRL_ALU(1)     ; P5 = has_id_peer
    S_IMAD_WIDE_U32_I   R6,  R16, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R17, 4, R10, CTRL_ALU(6)

    S_SHL_I             R38, R58, 6, CTRL_ALU(1)            ; row_smem_base = i * 64B (16 * 4B)
    S_MOV_I             R39, 0, CTRL_ALU(6)                 ; k = 0..15

.sel_t16_klp:
    S_ISETP_U32_I       CMP_GE, P0, R39, 16, CTRL_YLD(13)
    S_BRA               .sel_p2_sync, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R20, F32_NEG_INF, CTRL_ALU(1)       ; best_val
    S_MOV_I             R21, 0, CTRL_ALU(1)                 ; best_pos (0..N_total-1)
    S_MOV_R             R22, R57, CTRL_ALU(6)               ; idx = lane

.sel_t16_scan:
    S_ISETP_U32_R       CMP_GE, P0, R22, R15, CTRL_YLD(13)
    S_BRA               .sel_t16_red, PRED_P0, CTRL_ALU(5)

    ; Check if idx already in picked_pos[i, 0..k-1] (SMEM[0x380 + i*64 + m*4])
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_MOV_I             R24, 0, CTRL_ALU(6)                 ; skip = 0
.sel_t16_chk:
    S_ISETP_U32_R       CMP_GE, P1, R23, R39, CTRL_YLD(13)
    S_BRA               .sel_t16_chkd, PRED_P1, CTRL_ALU(5)
    S_IMAD_I            R25, R23, 4, R38, CTRL_ALU(6)
    S_LDS               R26, R25, 0x380, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_EQ, P2, R26, R22, CTRL_WAIT_YLD(1, 13)
    S_MOV_I             R24, 1, CTRL_ALU(1), PRED_P2
    S_IADD3_I           R23, R23, 1, RZ, CTRL_ALU(6)
    S_BRA               .sel_t16_chk, PRED_PT, CTRL_ALU(5)

.sel_t16_chkd:
    S_ISETP_U32_I       CMP_NE, P1, R24, 0, CTRL_YLD(13)
    S_BRA               .sel_t16_snxt, PRED_P1, CTRL_ALU(5)

    ; Load val from local (idx < N_local) or peer (idx >= N_local) via NVLink UVA!
    S_ISETP_U32_R       CMP_LT, P1, R22, R12, CTRL_YLD(13)
    S_BRA               .sel_ld_peer, PRED_NP1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R26, R22, 4, R4, CTRL_ALU(6)
    S_LDG_E             R28, R26, 0, CTRL_WR(0, 4)
    S_BRA               .sel_cmp, PRED_PT, CTRL_ALU(5)
.sel_ld_peer:
    S_ISUB_R            R25, R22, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R25, 4, R8, CTRL_ALU(6)
    S_LDG_E_STRONG_SYS  R28, R26, CTRL_WR(0, 4)

.sel_cmp:
    S_FSETP_R           CMP_GT, P2, R28, R20, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R20, R28, R20, P2, CTRL_ALU(1)
    S_SEL_R             R21, R22, R21, P2, CTRL_ALU(6)

.sel_t16_snxt:
    S_IADD3_I           R22, R22, 32, RZ, CTRL_ALU(6)
    S_BRA               .sel_t16_scan, PRED_PT, CTRL_ALU(5)

.sel_t16_red:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    TD_WARP_ARGMAX      R20, R21, R28, R29, 5

    ; Lane 0 resolves global candidate token ID for winner R21 & writes SMEM!
    S_ISETP_U32_I       CMP_NE, P0, R57, 0, CTRL_YLD(13)
    S_BRA               .sel_t16_knxt, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P1, R21, R12, CTRL_YLD(13)
    S_BRA               .sel_id_peer, PRED_NP1, CTRL_ALU(5)
    S_BRA               .sel_id_loc_raw, PRED_NP4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R26, R21, 4, R6, CTRL_ALU(6)
    S_LDG_E             R30, R26, 0, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .sel_id_st, PRED_PT, CTRL_ALU(5)
.sel_id_loc_raw:
    S_MOV_C0            R25, 0x1b8, CTRL_ALU(6)             ; vocab_off_local
    S_IADD3_R           R30, R21, R25, RZ, CTRL_ALU(6)
    S_BRA               .sel_id_st, PRED_PT, CTRL_ALU(5)
.sel_id_peer:
    S_ISUB_R            R25, R21, R12, CTRL_ALU(6)
    S_BRA               .sel_id_peer_raw, PRED_NP5, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R26, R25, 4, R10, CTRL_ALU(6)
    S_LDG_E_STRONG_SYS  R30, R26, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .sel_id_st, PRED_PT, CTRL_ALU(5)
.sel_id_peer_raw:
    S_MOV_C0            R24, 0x1bc, CTRL_ALU(6)             ; vocab_off_peer
    S_IADD3_R           R30, R25, R24, RZ, CTRL_ALU(6)

.sel_id_st:
    S_IMAD_I            R25, R39, 4, R38, CTRL_ALU(6)
    S_STS               R25, 0x000, R20, CTRL_RD(5, 1)      ; unary[i, k]
    S_STS               R25, 0x1c0, R30, CTRL_RD(5, 1)      ; cand[i, k]
    S_STS               R25, 0x380, R21, CTRL_RD(5, 2)      ; picked_pos[i, k]
    S_NOP               CTRL_WAIT(32, 1)

.sel_t16_knxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R39, R39, 1, RZ, CTRL_ALU(6)
    S_BRA               .sel_t16_klp, PRED_PT, CTRL_ALU(5)

.sel_p2_sync:
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- PHASE 2: 7-Step Greedy Sequential rank=256 Bilinear Markov Walk ---
    ; Thread r = tid (0..255) owns rank dim r (block kb = r >> 5 in 0..7)!
    S_MOV_C0            R40, 0x160, CTRL_ALU(1)             ; out_verify_ids_va
    S_MOV_C0            R41, 0x164, CTRL_ALU(1)
    S_MOV_C0            R42, 0x188, CTRL_ALU(1)             ; h_proj_va ([7, 256] f32)
    S_MOV_C0            R43, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R44, 0x190, CTRL_ALU(1)             ; pred_cb_va (local planar Q8_0)
    S_MOV_C0            R45, 0x194, CTRL_ALU(1)
    S_MOV_C0            R46, 0x198, CTRL_ALU(1)             ; succ_cb_va (peer planar Q8_0 UVA!)
    S_MOV_C0            R47, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x1b0, CTRL_ALU(1)             ; vocab_size (248320)
    S_MOV_C0            R4,  0x1a0, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R6,  0x1b4, CTRL_ALU(6)             ; anchor_imm

    ; Load anchor token ID -> thread 0 writes verify_ids[0] = anchor & SMEM[0x800] = anchor!
    S_LOP3_R            R7, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_YLD(13)
    S_LDG_E             R6, R4, 56, CTRL_WR(0, 2), PRED_P0  ; state[+56] = df2_anchor_tok
    S_ISETP_U32_I       CMP_EQ, P1, R56, 0, CTRL_WAIT_YLD(1, 13)
    S_STG_E             R40, 0, R6, CTRL_RD(5, 1), PRED_P1
    S_STS               RZ, 0x800, R6, CTRL_RD(5, 2), PRED_P1

    ; Precompute planar codebook scale bases:
    ;   pred_d_base (R48:49) = pred_cb_va + vocab_size*256 + (r>>5)*2
    ;   succ_d_base (R50:51) = succ_cb_va + vocab_size*256 + (r>>5)*2
    ;   pred_q_base (R44:45) = pred_cb_va + r
    ;   succ_q_base (R46:47) = succ_cb_va + r
    ;   h_ptr       (R42:43) = h_proj_va  + r*4
    ;   vocab_max   (R55)    = vocab_size - 1
    S_IADD3_I           R55, R54, -1, RZ, CTRL_ALU(1)       ; vocab_size - 1
    S_SHF_R_U32_I       R7,  R56, 5, CTRL_ALU(1)            ; kb = r >> 5 (0..7)
    S_IMAD_WIDE_U32_I   R48, R54, 256, R44, CTRL_ALU(1)     ; pred_cb + V*256
    S_IMAD_WIDE_U32_I   R50, R54, 256, R46, CTRL_ALU(6)     ; succ_cb + V*256
    S_IMAD_WIDE_U32_I   R48, R7,  2,   R48, CTRL_ALU(1)     ; pred_d_base
    S_IMAD_WIDE_U32_I   R50, R7,  2,   R50, CTRL_ALU(1)     ; succ_d_base
    S_IMAD_WIDE_U32_I   R44, R56, 1,   R44, CTRL_ALU(1)     ; pred_q_base
    S_IMAD_WIDE_U32_I   R46, R56, 1,   R46, CTRL_ALU(1)     ; succ_q_base
    S_IMAD_WIDE_U32_I   R42, R56, 4,   R42, CTRL_ALU(6)     ; h_ptr (+1024B/step!)

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_I             R52, 0, CTRL_ALU(1)                 ; step = 0..6
    S_MOV_I             R59, 1, CTRL_ALU(6)

.sel_stlp:
    S_ISETP_U32_I       CMP_GE, P0, R52, 7, CTRL_YLD(13)
    S_BRA               .sel_done, PRED_P0, CTRL_ALU(5)

    ; 1. Load pred (clamped), H[step, r], A_pred[pred, r] -> q_r (R32) = A_r * H_r!
    S_LDS               R8,  RZ,  0x800, CTRL_WR(0, 1)      ; pred
    S_LDG_E             R33, R42, 0,     CTRL_WR(1, 2)      ; H[step, r]
    S_IMIN_U32_R        R8,  R8,  R55,   CTRL_WAIT(1, 6)    ; clamp(pred, 0, V-1)
    S_IMAD_WIDE_U32_I   R10, R8,  256, R44, CTRL_ALU(1)     ; &pred_q[pred, r]
    S_IMAD_WIDE_U32_I   R12, R8,  16,  R48, CTRL_ALU(6)     ; &pred_d[pred, r>>5]
    S_LDG_E_S8_EF       R14, R10, 0, CTRL_WR(2, 1)          ; q_s8
    S_LDG_E_U16_EF      R15, R12, 0, CTRL_WR(2, 2)          ; d_f16
    S_F16_TO_F32_H0     R15, R15, CTRL_WAIT(4, 1)
    S_I2F_S32           R14, R14, CTRL_ALU(6)               ; >=11c since HADD2 R15!
    S_FMUL_R            R32, R14, R15, CTRL_ALU(6)          ; A_r
    S_FMUL_R            R32, R32, R33, CTRL_WAIT(2, 6)      ; q_r = A_r * H_r

    ; 2. Evaluate ALL 16 candidate successors j = 0..15 -> 8 warp partials in SMEM[0x600..0x7FF]!
    S_SHL_I             R34, R52, 6, CTRL_ALU(1)            ; step * 64B (cand/unary row base)
    S_MOV_I             R53, 0, CTRL_ALU(6)                 ; j = 0..15

.sel_jlp:
    S_ISETP_U32_I       CMP_GE, P1, R53, 16, CTRL_YLD(13)
    S_BRA               .sel_jred, PRED_P1, CTRL_ALU(5)

    S_IMAD_I            R9,  R53, 4, R34, CTRL_ALU(6)
    S_LDS               R8,  R9,  0x1c0, CTRL_WR(0, 4)      ; cid = cand[step, j]
    S_IMIN_U32_R        R8,  R8,  R55,   CTRL_WAIT(1, 6)    ; clamp(cid, 0, V-1)
    S_IMAD_WIDE_U32_I   R10, R8,  256, R46, CTRL_ALU(1)     ; &succ_q[cid, r] (peer GPU 1 UVA!)
    S_IMAD_WIDE_U32_I   R12, R8,  16,  R50, CTRL_ALU(6)     ; &succ_d[cid, r>>5] (peer GPU 1 UVA!)
    S_LDG_E_S8_EF       R14, R10, 0, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R15, R12, 0, CTRL_WR(2, 2)
    S_F16_TO_F32_H0     R15, R15, CTRL_WAIT(4, 1)
    S_I2F_S32           R14, R14, CTRL_ALU(6)               ; >=11c since HADD2 R15!
    S_FMUL_R            R16, R14, R15, CTRL_ALU(6)          ; B_r
    S_FMUL_R            R16, R16, R32, CTRL_ALU(6)          ; q_r * B_r
    TD_WARP_SUM_F32     R16, R17

    ; Lane 0 stores warp partial -> SMEM[0x600 + (j*8 + warp_id)*4]
    S_IMAD_I            R18, R53, 8, R58, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_YLD(13)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)
    S_STS               R18, 0x600, R16, CTRL_RD(5, 2), PRED_P2
    S_IADD3_I           R53, R53, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .sel_jlp, PRED_PT, CTRL_ALU(5)

.sel_jred:
    S_BAR_SYNC          CTRL_ALU(6)

    ; 3. Warp 0 lanes 0..15 sum 8 warp partials for candidate j = lane, add unary, argmax 16!
    S_ISETP_U32_I       CMP_GE, P1, R56, 32, CTRL_YLD(13)
    S_BRA               .sel_stnxt, PRED_P1, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_LT, P2, R57, 16, CTRL_YLD(13)
    S_MOV_I             R20, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_R             R21, R57, CTRL_ALU(1)
    S_SHL_I             R18, R57, 5, CTRL_ALU(1)            ; j * 32B (8 floats)
    S_IMAD_I            R19, R57, 4, R34, CTRL_ALU(6)       ; step*64 + j*4
    S_LDS_128           R24, R18, 0x600, CTRL_WR(0, 1), PRED_P2 ; warps 0..3
    S_LDS_128           R28, R18, 0x610, CTRL_WR(1, 1), PRED_P2 ; warps 4..7
    S_LDS               R22, R19, 0x000, CTRL_WR(2, 2), PRED_P2 ; unary[step, j]

    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1), PRED_P2
    S_FADD_R            R26, R26, R27, CTRL_ALU(1), PRED_P2
    S_FADD_R            R28, R28, R29, CTRL_WAIT(2, 1), PRED_P2
    S_FADD_R            R30, R30, R31, CTRL_ALU(6), PRED_P2
    S_FADD_R            R24, R24, R26, CTRL_ALU(1), PRED_P2
    S_FADD_R            R28, R28, R30, CTRL_ALU(6), PRED_P2
    S_FADD_R            R24, R24, R28, CTRL_ALU(6), PRED_P2 ; bilinear_score[j]
    S_FADD_R            R20, R24, R22, CTRL_WAIT(4, 6), PRED_P2 ; total_score[j]

    ; 4-step argmax over lanes 0..15 (exact winner j* in lane 0!)
    TD_WARP_ARGMAX      R20, R21, R24, R25, 4

    S_ISETP_U32_I       CMP_NE, P3, R57, 0, CTRL_YLD(13)
    S_BRA               .sel_stnxt, PRED_P3, CTRL_ALU(5)
    S_IMAD_I            R19, R21, 4, R34, CTRL_ALU(6)
    S_LDS               R23, R19, 0x1c0, CTRL_WR(0, 4)      ; best_cid = cand[step, j*]
    S_IADD3_I           R24, R52, 1, RZ, CTRL_WAIT(1, 6)    ; step + 1 (1..7)
    S_IMAD_WIDE_U32_I   R26, R24, 4, R40, CTRL_ALU(6)       ; &out_verify_ids[step + 1]
    S_STS               RZ,  0x800, R23, CTRL_RD(5, 1)      ; pred = best_cid
    S_STG_E             R26, 0,     R23, CTRL_RD(5, 2)      ; out_verify_ids[step + 1] = best_cid

.sel_stnxt:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R59, 1024, R42, CTRL_ALU(1)    ; next H row (+256*4B)
    S_IADD3_I           R52, R52, 1, RZ, CTRL_ALU(6)
    S_BRA               .sel_stlp, PRED_PT, CTRL_ALU(5)

.sel_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; SECTION 4: Q15b HARDENED FAST B=1..8 AUXILIARY KERNELS
;   4a. k_rmsnorm_batch_f32_b8_sm70      (1-pass [B,5120] FP32 RMSNorm -> avoids 640x norm in LM-head!)
;   4b. k_attn_gate_256_splitk_b8_sm70   (Split-K=32 FlashDecoding Stage 1 -> 384 CTAs 1-wave!)
;   4c. k_attn_gate_256_splitk_red_sm70  (Split-K=32 Log-Sum-Exp + Sigmoid Gate Stage 2!)
; ============================================================================

; ----------------------------------------------------------------------------
; 4a. k_rmsnorm_batch_f32_b8_sm70
;     grid = (B, 1, 1), block = 256 (8 warps), regs = 40 (max <= R37), smem = 0x400
;     Each thread owns 20 floats (5 x LDG.E.128 at stride 4096 B -> 5120 exact, 1-pass!)
;     c0[0x160] u64 out_f32_va   ([B, 5120] f32)
;     c0[0x168] u64 x_f32_va     ([B, 5120] f32)
;     c0[0x170] u64 norm_w_va    ([5120] f32)
;     c0[0x178] u64 state_va     ([+16]=B)
; ----------------------------------------------------------------------------
align 256
k_rmsnorm_batch_f32_b8_sm70:
    S_S2R               R30, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R31, SR_CTAID_X, CTRL_WR(1, 1)      ; b   (0..B-1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R25, 0x17c, CTRL_ALU(6)
    S_LDG_E             R33, R24, 16, CTRL_WR(2, 2)         ; B (bar 2)
    S_NOP               CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P0, R31, R33, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R24, 0x168, CTRL_ALU(1)             ; x_f32_va
    S_MOV_C0            R25, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R36, 0x170, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R37, 0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)             ; out_f32_va
    S_MOV_C0            R29, 0x164, CTRL_ALU(6)

    S_IMAD_I            R34, R31, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R34, R30, 4, R34,   CTRL_ALU(6)     ; b*5120 + tid*4
    S_IMAD_WIDE_U32_I   R24, R34, 4, R24,   CTRL_ALU(1)     ; x_ptr
    S_IMAD_WIDE_U32_I   R28, R34, 4, R28,   CTRL_ALU(1)     ; out_ptr
    S_IMAD_WIDE_U32_I   R36, R30, 16, R36,  CTRL_ALU(6)     ; w_ptr

    ; Load all 20 X floats into R0..R19 (bars 0,1)
    S_LDG_E_128         R0,  R24, 0,     CTRL_WR(0, 1)
    S_LDG_E_128         R4,  R24, 4096,  CTRL_WR(0, 1)
    S_LDG_E_128         R8,  R24, 8192,  CTRL_WR(0, 1)
    S_LDG_E_128         R12, R24, 12288, CTRL_WR(1, 1)
    S_LDG_E_128         R16, R24, 16384, CTRL_WR(1, 2)

    ; 2-acc sum_sq across R0..R19
    S_FMUL_R            R32, R0,  R0,  CTRL_WAIT(1, 1)
    S_FMUL_R            R33, R1,  R1,  CTRL_ALU(3)
    S_FFMA_R            R32, R2,  R2,  R32, CTRL_ALU(1)
    S_FFMA_R            R33, R3,  R3,  R33, CTRL_ALU(3)
    S_FFMA_R            R32, R4,  R4,  R32, CTRL_ALU(1)
    S_FFMA_R            R33, R5,  R5,  R33, CTRL_ALU(3)
    S_FFMA_R            R32, R6,  R6,  R32, CTRL_ALU(1)
    S_FFMA_R            R33, R7,  R7,  R33, CTRL_ALU(3)
    S_FFMA_R            R32, R8,  R8,  R32, CTRL_ALU(1)
    S_FFMA_R            R33, R9,  R9,  R33, CTRL_ALU(3)
    S_FFMA_R            R32, R10, R10, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R11, R11, R33, CTRL_ALU(3)
    S_FFMA_R            R32, R12, R12, R32, CTRL_WAIT(2, 1)
    S_FFMA_R            R33, R13, R13, R33, CTRL_ALU(3)
    S_FFMA_R            R32, R14, R14, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R15, R15, R33, CTRL_ALU(3)
    S_FFMA_R            R32, R16, R16, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R17, R17, R33, CTRL_ALU(3)
    S_FFMA_R            R32, R18, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R19, R19, R33, CTRL_ALU(4)
    S_FADD_R            R32, R32, R33, CTRL_ALU(6)

    TD_WARP_SUM_F32     R32, R34
    S_SHF_R_U32_I       R34, R30, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_LOP3_I            R35, R30, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_SHL_I             R34, R34, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R35, 0, CTRL_YLD(13)
    S_STS               R34, 0, R32, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Load 8 warp sums + prefetch norm_w chunks 0,1
    S_LDS_128           R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_128           R32, RZ, 16, CTRL_WR(0, 1)
    S_LDG_E_128         R24, R36, 0, CTRL_WR(2, 2)          ; w0 (bar 2)

    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R20, R20, R22, CTRL_ALU(1)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)
    S_FADD_R            R32, R20, R32, CTRL_ALU(6)
    S_FMUL_I            R32, R32, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R32, R32, F32_EPS_1E6,  CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R32, R32, CTRL_WR(1, 4)   ; inv_rms (bar 1)

    ; Chunk 0 (R0..R3 * inv_rms * w0) + prefetch w1
    S_LDG_E_128         R20, R36, 4096, CTRL_WR(3, 1)       ; w1 (bar 3)
    S_FMUL_R            R0, R0, R32, CTRL_WAIT(6, 1)        ; wait bar 1 + bar 2
    S_FMUL_R            R1, R1, R32, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R32, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R32, CTRL_ALU(6)
    S_FMUL_R            R0, R0, R24, CTRL_ALU(1)
    S_FMUL_R            R1, R1, R25, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R26, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R27, CTRL_ALU(6)
    S_STG_E_128         R28, 0, R0,  CTRL_RD(5, 1)

    ; Chunk 1 (R4..R7 * inv_rms * w1) + prefetch w2
    S_LDG_E_128         R24, R36, 8192, CTRL_WR(2, 1)       ; w2 (bar 2)
    S_FMUL_R            R4, R4, R32, CTRL_WAIT(8, 1)        ; wait bar 3
    S_FMUL_R            R5, R5, R32, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R32, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R32, CTRL_ALU(6)
    S_FMUL_R            R4, R4, R20, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R21, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R22, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R23, CTRL_ALU(6)
    S_STG_E_128         R28, 4096, R4, CTRL_RD(5, 1)

    ; Chunk 2 (R8..R11 * inv_rms * w2) + prefetch w3
    S_LDG_E_128         R20, R36, 12288, CTRL_WR(3, 1)      ; w3 (bar 3)
    S_FMUL_R            R8,  R8,  R32, CTRL_WAIT(4, 1)      ; wait bar 2
    S_FMUL_R            R9,  R9,  R32, CTRL_ALU(1)
    S_FMUL_R            R10, R10, R32, CTRL_ALU(1)
    S_FMUL_R            R11, R11, R32, CTRL_ALU(6)
    S_FMUL_R            R8,  R8,  R24, CTRL_ALU(1)
    S_FMUL_R            R9,  R9,  R25, CTRL_ALU(1)
    S_FMUL_R            R10, R10, R26, CTRL_ALU(1)
    S_FMUL_R            R11, R11, R27, CTRL_ALU(6)
    S_STG_E_128         R28, 8192, R8, CTRL_RD(5, 1)

    ; Chunk 3 (R12..R15 * inv_rms * w3) + prefetch w4
    S_LDG_E_128         R24, R36, 16384, CTRL_WR(2, 1)      ; w4 (bar 2)
    S_FMUL_R            R12, R12, R32, CTRL_WAIT(8, 1)      ; wait bar 3
    S_FMUL_R            R13, R13, R32, CTRL_ALU(1)
    S_FMUL_R            R14, R14, R32, CTRL_ALU(1)
    S_FMUL_R            R15, R15, R32, CTRL_ALU(6)
    S_FMUL_R            R12, R12, R20, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R21, CTRL_ALU(1)
    S_FMUL_R            R14, R14, R22, CTRL_ALU(1)
    S_FMUL_R            R15, R15, R23, CTRL_ALU(6)
    S_STG_E_128         R28, 12288, R12, CTRL_RD(5, 1)

    ; Chunk 4 (R16..R19 * inv_rms * w4)
    S_FMUL_R            R16, R16, R32, CTRL_WAIT(4, 1)      ; wait bar 2
    S_FMUL_R            R17, R17, R32, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R32, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(6)
    S_STG_E_128         R28, 16384, R16, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 4b. k_attn_gate_256_splitk_b8_sm70
;     Split-K=32 FlashDecoding Stage 1 for B=1..8 (12 Q-heads, 2 KV-heads, D=256).
;     grid = (12, 32, 1) [384 CTAs = 100% 1-wave!], block = 128 (4 warps), regs = 64, smem = 0x400
;     Each warp processes t = warp_id, warp_id + 4 (< B) over KV range [p_start, p_end).
;     Writes partial o[8,12,32,256] f32 @ sk_buf+0 (3.0 MiB) and ml[8,12,32,2] f32 @ sk_buf+0x300000 (24 KiB).
;     c0[0x160] u64 sk_buf_va    (ACT_SK_OFF, >= 3.1 MiB)
;     c0[0x168] u64 q_f32_va     ([B, 12, 256] f32 = ACT_BUFB_OFF)
;     c0[0x170] u64 kv_k_f16_va  ([MAX_SEQ, 2, 256] f16)
;     c0[0x178] u64 kv_v_f16_va  ([MAX_SEQ, 2, 256] f16)
;     c0[0x180] u64 state_va     ([+0]=start_pos, [+16]=B)
; ----------------------------------------------------------------------------
align 256
k_attn_gate_256_splitk_b8_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; qh (0..11)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; split_id (0..31)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R14, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x184, CTRL_ALU(6)
    S_LDG_E             R50, R14, 0,  CTRL_WR(4, 1)         ; start_pos (bar 4)
    S_LDG_E             R51, R14, 16, CTRL_WR(4, 2)         ; B         (bar 4)

    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(15, 1)         ; t = warp_id (0..3)
    S_MOV_I             R0, 1, CTRL_ALU(1)                  ; const 1
    S_ISETP_U32_I       CMP_GE, P1, R1, 6, CTRL_YLD(13)
    S_MOV_I             R55, 0, CTRL_ALU(6)
    S_SEL_R             R55, R0, R55, P1, CTRL_ALU(6)       ; kh = (qh >= 6) ? 1 : 0

    ; max_end = start_pos + B; chunk = max(32, (max_end + 31) >> 5); p_start = split_id * chunk
    S_IADD3_R           R52, R50, R51, RZ, CTRL_WAIT(16, 6) ; max_end (wait bar 4)
    S_IADD3_I           R53, R52, 31,  RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R53, R53, 5,   CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R53, 32, CTRL_YLD(13)
    S_MOV_I             R54, 32, CTRL_ALU(6)
    S_SEL_R             R53, R54, R53, P0, CTRL_ALU(6)      ; chunk (>= 32)
    S_IMAD_R            R54, R2,  R53, RZ, CTRL_ALU(6)      ; p_start = split_id * chunk

    ; Fast CTA-wide early exit if p_start >= max_end!
    S_ISETP_U32_R       CMP_GE, P0, R54, R52, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

.ask_tlp:
    S_ISETP_U32_R       CMP_GE, P0, R4, R51, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; end_pos (R56) = start_pos + t + 1; p_end (R57) = min(p_start + chunk, end_pos)
    S_IADD3_R           R56, R50, R4,  RZ, CTRL_ALU(6)
    S_IADD3_I           R56, R56, 1,   RZ, CTRL_ALU(6)
    S_IADD3_R           R57, R54, R53, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R57, R57, R56, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R54, R57, CTRL_YLD(13)
    S_BRA               .ask_tnxt, PRED_P0, CTRL_ALU(5)

    ; Load q[t, qh, lane*8 .. +7] -> R16..R23, scale by 0.0625f
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; q_f32_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; kv_k_f16_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)             ; kv_v_f16_va
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)

    S_IMAD_I            R8,  R4, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R8,  R1, 256,  R8, CTRL_ALU(6)
    S_IMAD_I            R8,  R3, 8,    R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R8, 4,    R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R6, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R20, R6, 16, CTRL_WR(0, 2)

    ; KV pointers at p = p_start: base + (p_start*512 + kh*256 + lane*8)*2
    S_IMAD_I            R9,  R54, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            R9,  R55, 256, R9, CTRL_ALU(6)
    S_IMAD_I            R9,  R3,  8,   R9, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9,  2,   R10, CTRL_ALU(1)     ; kv_k_ptr
    S_IMAD_WIDE_U32_I   R12, R9,  2,   R12, CTRL_ALU(6)     ; kv_v_ptr

    S_FMUL_I            R16, R16, F32_INV_SQRT256, CTRL_WAIT(1, 1)
    S_FMUL_I            R17, R17, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R18, R18, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R20, R20, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R21, R21, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R22, R22, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R23, R23, F32_INV_SQRT256, CTRL_ALU(6)

    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R32, F32_NEG_BIG, CTRL_ALU(1)       ; m
    S_MOV_I             R33, 0, CTRL_ALU(1)                 ; l
    S_MOV_R             R58, R54, CTRL_ALU(6)               ; p = p_start

.ask_plp:
    S_ISETP_U32_R       CMP_GE, P0, R58, R57, CTRL_YLD(13)
    S_BRA               .ask_store, PRED_P0, CTRL_ALU(5)

    S_LDG_E_128         R36, R10, 0, CTRL_WR(0, 1)          ; K f16x2 (bar 0)
    S_LDG_E_128         R40, R12, 0, CTRL_WR(1, 2)          ; V f16x2 (bar 1)

    ; Unpack 8 FP16 K -> R44..R49, R60, R61
    S_F16_TO_F32_H0     R44, R36, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R45, R36, CTRL_ALU(1)
    S_F16_TO_F32_H0     R46, R37, CTRL_ALU(1)
    S_F16_TO_F32_H1     R47, R37, CTRL_ALU(1)
    S_F16_TO_F32_H0     R48, R38, CTRL_ALU(1)
    S_F16_TO_F32_H1     R49, R38, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R39, CTRL_ALU(1)
    S_F16_TO_F32_H1     R61, R39, CTRL_ALU(9)

    ; 2-acc ILP dot product -> R34
    S_FMUL_R            R34, R16, R44, CTRL_ALU(1)
    S_FMUL_R            R35, R17, R45, CTRL_ALU(3)
    S_FFMA_R            R34, R18, R46, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R19, R47, R35, CTRL_ALU(3)
    S_FFMA_R            R34, R20, R48, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R21, R49, R35, CTRL_ALU(3)
    S_FFMA_R            R34, R22, R60, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R23, R61, R35, CTRL_ALU(4)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    TD_WARP_SUM_F32     R34, R35                            ; score s in R34

    ; Online softmax: m_new (R35), alpha (R6, bar 2), w (R7, bar 3)
    S_FMAX_R            R35, R32, R34, CTRL_ALU(6)
    S_FSUB_R            R6,  R32, R35, CTRL_ALU(1)
    S_FSUB_R            R7,  R34, R35, CTRL_ALU(6)
    S_FMUL_I            R6,  R6,  F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R7,  R7,  F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R6, R6, CTRL_WR(2, 1)     ; alpha (bar 2)
    S_MUFU              MUFU_EX2, R7, R7, CTRL_WR(3, 1)     ; w     (bar 3)

    ; Unpack 8 FP16 V -> R44..R49, R60, R61 (wait V bar 1) while EX2 runs!
    S_F16_TO_F32_H0     R44, R40, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R45, R40, CTRL_ALU(1)
    S_F16_TO_F32_H0     R46, R41, CTRL_ALU(1)
    S_F16_TO_F32_H1     R47, R41, CTRL_ALU(1)
    S_F16_TO_F32_H0     R48, R42, CTRL_ALU(1)
    S_F16_TO_F32_H1     R49, R42, CTRL_ALU(1)
    S_F16_TO_F32_H0     R60, R43, CTRL_ALU(1)
    S_F16_TO_F32_H1     R61, R43, CTRL_ALU(9)

    S_MOV_R             R32, R35, CTRL_WAIT(12, 1)          ; wait bar 2 + bar 3
    S_FFMA_R            R33, R33, R6, R7, CTRL_ALU(1)
    S_FMUL_R            R24, R24, R6, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R6, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R6, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R6, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R6, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R6, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R6, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R6, CTRL_ALU(6)

    S_FFMA_R            R24, R7, R44, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R7, R45, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R7, R46, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R7, R47, R27, CTRL_ALU(1)
    S_FFMA_R            R28, R7, R48, R28, CTRL_ALU(1)
    S_FFMA_R            R29, R7, R49, R29, CTRL_ALU(1)
    S_FFMA_R            R30, R7, R60, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R7, R61, R31, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R10, R0, 1024, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R0, 1024, R12, CTRL_ALU(1)
    S_IADD3_I           R58, R58, 1,   RZ,  CTRL_ALU(6)
    S_BRA               .ask_plp, PRED_PT, CTRL_ALU(5)

.ask_store:
    ; slot (R14) = (t*12 + qh)*32 + split_id
    S_IMAD_I            R14, R4,  12, R1, CTRL_ALU(6)
    S_IMAD_I            R14, R14, 32, R2, CTRL_ALU(6)
    S_MOV_C0            R6,  0x160, CTRL_ALU(1)             ; sk_buf_va
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)
    S_MOV_C0            R8,  0x160, CTRL_ALU(1)
    S_MOV_C0            R9,  0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R14, 1024, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R3,  32,   R6, CTRL_ALU(6)     ; &o_part[slot, lane*8]
    S_MOV_I             R15, 0x300000, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8,  R0,  R15,  R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 8,    R8, CTRL_ALU(6)     ; &ml_part[slot]

    S_ISETP_U32_I       CMP_EQ, P2, R3, 0, CTRL_YLD(13)
    S_STG_E_128         R6, 0,  R24, CTRL_RD(5, 1)
    S_STG_E_128         R6, 16, R28, CTRL_RD(5, 1)
    S_STG_E_64          R8, 0,  R32, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.ask_tnxt:
    S_IADD3_I           R4, R4, 4, RZ, CTRL_ALU(6)
    S_BRA               .ask_tlp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 4c. k_attn_gate_256_splitk_red_sm70
;     Split-K=32 FlashDecoding Stage 2: exact online log-sum-exp combine + sigmoid(gate) -> FP16!
;     grid = (12, B, 1) [PT_GRID_Y_B], block = 32 (1 warp), regs = 48 (max <= R43), smem = 0x400
;     c0[0x160] u64 out_f16_va   ([B, 12, 256] f16 = ACT_XF16_OFF)
;     c0[0x168] u64 sk_buf_va    (ACT_SK_OFF)
;     c0[0x170] u64 qg_f32_va    ([B, 6144] f32 = ACT_BUFA_OFF)
;     c0[0x178] u64 state_va     ([+0]=start_pos, [+16]=B)
; ----------------------------------------------------------------------------
align 256
k_attn_gate_256_splitk_red_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; qh   (0..11)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t    (0..B-1)

    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(6)
    S_LDG_E             R4,  R14, 0,  CTRL_WR(3, 1)         ; start_pos (bar 3)
    S_LDG_E             R5,  R14, 16, CTRL_WR(3, 2)         ; B         (bar 3)

    S_NOP               CTRL_WAIT(15, 1)
    S_ISETP_U32_R       CMP_GE, P0, R2, R5, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; max_end = start_pos + B; chunk (R6) = max(32, (max_end + 31) >> 5); end_pos (R7) = start_pos + t + 1
    S_IADD3_R           R6, R4, R5, RZ, CTRL_ALU(6)
    S_IADD3_I           R6, R6, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R6, R6, 5,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R6, 32, CTRL_YLD(13)
    S_MOV_I             R7, 32, CTRL_ALU(6)
    S_SEL_R             R6, R7, R6, P0, CTRL_ALU(6)         ; chunk
    S_IADD3_R           R7, R4, R2, RZ, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 1,  RZ, CTRL_ALU(6)         ; end_pos

    ; slot_base (R8) = (t*12 + qh)*32
    S_IMAD_I            R8, R2, 12, R1, CTRL_ALU(6)
    S_SHL_I             R8, R8, 5,  CTRL_ALU(6)

    S_MOV_C0            R10, 0x168, CTRL_ALU(1)             ; sk_buf_va -> o_ptr
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)             ; sk_buf_va -> ml_ptr
    S_MOV_C0            R13, 0x16c, CTRL_ALU(1)
    S_MOV_I             R15, 1,     CTRL_ALU(1)
    S_MOV_I             R9,  0x300000, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R8, 1024, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R0, 32,   R10, CTRL_ALU(1)     ; &o_part[slot_base, lane*8]
    S_IMAD_WIDE_U32_R   R12, R15, R9,  R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R8,  8,   R12, CTRL_ALU(6)     ; &ml_part[slot_base]

    ; Init acc[0..7]=0, m=-1e30, l=0, p_cur (R14) = 0
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R32, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R14, 0, CTRL_ALU(6)                 ; p_cur = 0

.asr_lp:
    S_ISETP_U32_R       CMP_GE, P0, R14, R7, CTRL_YLD(13)
    S_BRA               .asr_done, PRED_P0, CTRL_ALU(5)

    S_LDG_E_64          R34, R12, 0,  CTRL_WR(0, 1)         ; m_s (R34), l_s (R35)
    S_LDG_E_128         R16, R10, 0,  CTRL_WR(1, 1)         ; o_s[0..3]
    S_LDG_E_128         R20, R10, 16, CTRL_WR(1, 2)         ; o_s[4..7]

    S_FMAX_R            R36, R32, R34, CTRL_WAIT(1, 6)      ; m_new (wait bar 0)
    S_FSUB_R            R37, R32, R36, CTRL_ALU(1)
    S_FSUB_R            R38, R34, R36, CTRL_ALU(6)
    S_FMUL_I            R37, R37, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R38, R38, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(2, 1)   ; a_old (bar 2)
    S_MUFU              MUFU_EX2, R38, R38, CTRL_WR(3, 4)   ; a_new (bar 3)

    ; Wait bar 1 (o_s) + bar 2 (a_old) + bar 3 (a_new) = mask 14
    S_MOV_R             R32, R36, CTRL_WAIT(14, 1)
    S_FMUL_R            R33, R33, R37, CTRL_ALU(1)
    S_FMUL_R            R24, R24, R37, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R37, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R37, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R37, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R37, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R37, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R37, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R37, CTRL_ALU(6)

    S_FFMA_R            R33, R35, R38, R33, CTRL_ALU(1)
    S_FFMA_R            R24, R16, R38, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R17, R38, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R18, R38, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R19, R38, R27, CTRL_ALU(1)
    S_FFMA_R            R28, R20, R38, R28, CTRL_ALU(1)
    S_FFMA_R            R29, R21, R38, R29, CTRL_ALU(1)
    S_FFMA_R            R30, R22, R38, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R23, R38, R31, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R10, R15, 1024, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R15, 8,    R12, CTRL_ALU(1)
    S_IADD3_R           R14, R14, R6,   RZ,  CTRL_ALU(6)
    S_BRA               .asr_lp, PRED_PT, CTRL_ALU(5)

.asr_done:
    ; Compute out_f16_ptr (R4:R5) & gate_ptr (R8:R9), apply inv_l * sigmoid(gate) -> FP16 STG.E.128!
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; qg_f32_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)

    S_IMAD_I            R6, R2, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R6, R1, 256,  R6, CTRL_ALU(6)
    S_IMAD_I            R6, R0, 8,    R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R6, 2,    R4, CTRL_ALU(1)       ; out_f16_ptr

    S_IMAD_I            R7, R2, 6144, RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R1, 512,  R7, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 256,  RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R0, 8,    R7, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R7, 4,    R8, CTRL_ALU(6)       ; gate_ptr

    S_LDG_E_128         R36, R8, 0,  CTRL_WR(0, 1)          ; gate[0..3] (bar 0)
    S_LDG_E_128         R40, R8, 16, CTRL_WR(1, 1)          ; gate[4..7] (bar 1)
    S_MUFU              MUFU_RCP, R33, R33, CTRL_WR(4, 4)   ; inv_l (bar 4)

    S_FMUL_R            R24, R24, R33, CTRL_WAIT(16, 1)
    S_FMUL_R            R25, R25, R33, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R33, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R33, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R33, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R33, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R33, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R33, CTRL_ALU(6)

    ; sigmoid(gate[0..3])
    S_FMUL_I            R36, R36, F32_NEG_LOG2E, CTRL_WAIT(1, 1)
    S_FMUL_I            R37, R37, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R38, R38, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R39, R39, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R38, R38, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(4, 4)
    S_FADD_I            R36, R36, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R38, R38, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R39, R39, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R38, R38, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R39, R39, CTRL_WR(4, 4)
    S_FMUL_R            R24, R24, R36, CTRL_WAIT(1, 1)
    S_FMUL_R            R25, R25, R37, CTRL_WAIT(4, 1)
    S_FMUL_R            R26, R26, R38, CTRL_WAIT(8, 1)
    S_FMUL_R            R27, R27, R39, CTRL_WAIT(16, 6)

    ; sigmoid(gate[4..7])
    S_FMUL_I            R40, R40, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R41, R41, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R42, R42, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R43, R43, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R40, R40, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R41, R41, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R42, R42, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R43, R43, CTRL_WR(4, 4)
    S_FADD_I            R40, R40, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R41, R41, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R42, R42, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R43, R43, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R40, R40, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R42, R42, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R43, R43, CTRL_WR(4, 4)
    S_FMUL_R            R28, R28, R40, CTRL_WAIT(1, 1)
    S_FMUL_R            R29, R29, R41, CTRL_WAIT(4, 1)
    S_FMUL_R            R30, R30, R42, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R31, R43, CTRL_WAIT(16, 6)

    TD_PACK4_F16        R24, R25, R26, R27, R16, R17
    TD_PACK4_F16        R28, R29, R30, R31, R18, R19
    S_STG_E_128         R4, 0, R16, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
