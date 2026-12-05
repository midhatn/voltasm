; ============================================================================
; kernels_trackab_fused_128x256_sm70.asm - Track A x B Super-Fusion SM70 SASS
;   Fused Zero-Tensor-Contention Q5_K_4K_F32 & Q6_K_4K_F32 Method B Dequant
;   Inside Volta GV100 8-Warp 128x256 DP, 128x256 Two-Phase HSK, and
;   Dual-GEMM 128x128 Two-Phase HSK + In-Register SwiGLU->FP16 Kernels!
;
; Zero nvcc. Zero ptxas. Zero cuBLAS. 100% hand-assembled SM70 SASS via NASM.
;
; Architectural Highlights:
;   1. 100% IDENTICAL Track A 4,096 B tile format (k_repack_q5k_4k_f32_sm70 /
;      k_repack_q6k_4k_f32_sm70) -> ZERO extra repack kernels, ZERO extra VRAM,
;      100% compatible with Track A 128x128_4w for B <= 128 decode guard!
;   2. Exact 1-Way (0 Bank Conflict) SMEM_B STS.64 mapping into Track B's
;      slice-strided [0x2080..0x60FF] (stride 0x810) layout via:
;        sub_tile = (tid >> 5) & 1       (Warps {0,2,4,6}=0 on SMSPs 0,2;
;                                         Warps {1,3,5,7}=1 on SMSPs 1,3 ->
;                                         0% L0 I-Cache thrash in Mixed Dual!)
;        ltid     = ((tid >> 1) & 0x60) | (tid & 0x1f)
;        row_ld   = ltid >> 1, half = ltid & 1
;        sts_slot = (row_ld & 0x38) | (r1 << 2) | (r0 << 1) | r2
;        sts_B0   = 0x2080 + sub_tile*0x400 + half*0x2040 + sts_slot*8
;   3. Strict ptxas-calibrated Volta SM70 cross-pipe latencies enforced across
;      every prologue & K-loop slot:
;        - INT32 -> FP32 (FFMA)           >= 6c (>= 5c hw req)
;        - FP32  -> XU   (F2F.F16.F32)    >= 6c (>= 6c hw req)
;        - ANY   -> LSU  (STS.64/STG.128) >= 8c (>= 8c hw req)
;        - F2F   -> F2F                   >= 8c (full XU throughput)
;        - F2F   -> PRMT                  >= 16c, SHFL -> SEL >= 20c
;        - bar 5 strictly LSU STS rd=5 (0 mixed XU-wr / LSU-rd collisions!)
;        - bar 0 strictly X LDG, bar 4 strictly s in [5..54] (0 HMMA rd=4 clash!)
;   4. L0 I-Cache Guaranteed <= 12.00 KiB (<= 768 insts) on EVERY K-loop:
;        - Q5_K_4K_F32 K-loop: 722 insts (11.28 KiB, 46 insts headroom!)
;        - Q6_K_4K_F32 K-loop: 728 insts (11.38 KiB, 40 insts headroom!)
;        - F16 half    K-loop: 577 insts ( 9.02 KiB, 191 insts headroom!)
;      Preserves Track B's exact 32-insn (33 incl. BAR.SYNC.DEFER) / 60c defer window!
;   5. Max GP Register <= R249 <= R252 (regs=255, 1 CTA/SM, smem=0xC400, 0x11).
;
; Exported Kernels (7):
;   1. k_gemm_q5k_128x256_8w_sm70                 (Single 128x256 DP, Q5_K)
;   2. k_gemm_q6k_128x256_8w_sm70                 (Single 128x256 DP, Q6_K)
;   3. k_gemm_q5k_128x256_8w_hsk_sm70             (Single 128x256 HSK, Q5_K)
;   4. k_gemm_q6k_128x256_8w_hsk_sm70             (Single 128x256 HSK, Q6_K)
;   5. k_dual_gemm_q5k_q5k_128x128_8w_hsk_swiglu_sm70 (Homog Q5K+Q5K Dual, 33L)
;   6. k_dual_gemm_q6k_q6k_128x128_8w_hsk_swiglu_sm70 (Homog Q6K+Q6K Dual,  7L)
;   7. k_dual_gemm_mixed_128x128_8w_hsk_swiglu_sm70   (Universal 9-way Mixed
;                                                      {F16,Q5K,Q6K}^2 Dual, 19L)
;
; Dependencies (already included before this file in kernels_all_q38.asm):
;   - ../dense/sass_sm70.inc
;   - kernels_trackb_128x256_sm70.asm (TB_SLICE_K4, TB_EPILOGUE_*, TB_RCP_U32,
;     TB_EXACT_DIV_U32, S_BAR_SYNC_DEFER, S_LDG_E_128_CONST_GPU, S_STG_E_EF_*)
; ============================================================================

global k_gemm_q5k_128x256_8w_sm70
global k_gemm_q6k_128x256_8w_sm70
global k_gemm_q5k_128x256_8w_hsk_sm70
global k_gemm_q6k_128x256_8w_hsk_sm70
global k_dual_gemm_q5k_q5k_128x128_8w_hsk_swiglu_sm70
global k_dual_gemm_q6k_q6k_128x128_8w_hsk_swiglu_sm70
global k_dual_gemm_mixed_128x128_8w_hsk_swiglu_sm70

; ============================================================================
; SECTION 1: SHARED SMEM OFFSET PRECOMPUTE (1-WAY SMEM_A + 1-WAY TRACK-A SMEM_B)
;   Input : R232 = tid (0..255) [PRESERVED]
;   Output: R214 = sts_A0, R215 = sts_B0 (Track A 1-way!), R216 = lds_A0,
;           R217 = lds_B0, R218 = row_g, R219 = k_chunk
;   args  : is_dual (0 = 128x256 B-warp stride 0x200; 1 = dual128 stride 0x100)
;   Clobbers: R233..R243 ONLY (preserves R244..R248!).
; ============================================================================
%macro TAB_PRECOMP_SMEM_OFFS 1
    ; --- 1a. Track B exact sts_A0 (R214), row_g (R218), k_chunk (R219) ---
    S_LOP3_I            R219, R232, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk = tid & 3
    S_SHF_R_U32_I       R233, R232, 2, CTRL_ALU(6)                  ; u = tid >> 2 (0..63)

    S_LOP3_I            R234, R233, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R235, R233, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R236, R233, 2, CTRL_ALU(6)
    S_LOP3_I            R235, R235, 1, LOP3_AND, CTRL_ALU(1)        ; u1
    S_LOP3_I            R236, R236, 1, LOP3_AND, CTRL_ALU(1)        ; u2
    S_LOP3_I            R237, R233, 0x39, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R238, R233, 0x3c, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R218, R235, 4, R237, CTRL_ALU(1)
    S_IMAD_I            R239, R234, 2, R238, CTRL_ALU(6)
    S_IMAD_I            R218, R236, 2, R218, CTRL_ALU(1)            ; row_g
    S_IADD3_R           R239, R239, R235, RZ, CTRL_ALU(6)           ; sts_slot_A

    S_SHL_I             R240, R239, 3, CTRL_ALU(6)
    S_IMAD_I            R214, R219, 0x820, R240, CTRL_ALU(1)        ; sts_A0

    ; --- 1b. Track A x B 1-Way sts_B0 (R215) with SMSP-aligned sub_tile=(tid>>5)&1 ---
    S_SHF_R_U32_I       R233, R232, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R234, R232, 1, CTRL_ALU(1)
    S_LOP3_I            R235, R232, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R233, R233, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0..1)
    S_LOP3_3I           R234, R234, 0x60, R235, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid (0..127)
    S_SHF_R_U32_I       R236, R234, 1, CTRL_ALU(1)                  ; row_ld (0..63)
    S_LOP3_I            R237, R234, 1, LOP3_AND, CTRL_ALU(6)        ; half (0..1)

    ; sts_slot_B = (row_ld & 0x38) | (r1 << 2) | (r0 << 1) | r2
    S_LOP3_I            R238, R236, 0x38, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R239, R236, 1, LOP3_AND, CTRL_ALU(1)        ; r0
    S_SHF_R_U32_I       R240, R236, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R241, R236, 2, CTRL_ALU(6)
    S_LOP3_I            R240, R240, 1, LOP3_AND, CTRL_ALU(1)        ; r1
    S_LOP3_I            R241, R241, 1, LOP3_AND, CTRL_ALU(6)        ; r2
    S_IMAD_I            R238, R240, 4, R238, CTRL_ALU(6)
    S_IMAD_I            R238, R239, 2, R238, CTRL_ALU(6)
    S_IADD3_R           R238, R238, R241, RZ, CTRL_ALU(6)           ; sts_slot_B (0..63)

    S_SHL_I             R238, R238, 3, CTRL_ALU(6)                  ; sts_slot_B * 8
    S_IMAD_I            R215, R233, 0x400, R238, CTRL_ALU(6)
    S_IMAD_I            R215, R237, 0x2040, R215, CTRL_ALU(6)
    S_IADD3_I           R215, R215, 0x2080, RZ, CTRL_ALU(1)         ; sts_B0

    ; --- 1c. Track B exact lds_A0 (R216), lds_B0 (R217) ---
    S_SHF_R_U32_I       R234, R232, 7, CTRL_ALU(1)                  ; warp_n (0..1)
    S_SHF_R_U32_I       R235, R232, 5, CTRL_ALU(1)
    S_LOP3_I            R236, R232, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_LOP3_I            R235, R235, 3, LOP3_AND, CTRL_ALU(1)        ; warp_m (0..3)
    S_SHF_R_U32_I       R237, R236, 1, CTRL_ALU(1)
    S_LOP3_I            R238, R236, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R239, R236, 3, LOP3_AND, CTRL_ALU(6)

    S_LOP3_I            R240, R237, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R241, R237, 12, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R238, R238, R240, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R239, R239, R241, LOP3_OR, CTRL_ALU(6)

    S_SHL_I             R238, R238, 4, CTRL_ALU(1)
    S_SHL_I             R239, R239, 4, CTRL_ALU(6)
    S_IMAD_I            R216, R234, 0x200, R238, CTRL_ALU(1)        ; lds_A0
%if %1 == 0
    S_IMAD_I            R217, R235, 0x200, R239, CTRL_ALU(6)
%else
    S_IMAD_I            R217, R235, 0x100, R239, CTRL_ALU(6)
%endif
    S_IADD3_I           R217, R217, 0x2080, RZ, CTRL_ALU(6)         ; lds_B0
%endmacro

; ============================================================================
; SECTION 2: VERIFIED PTXAS-STRICT ZERO-HAZARD INTERLEAVED SLOT TABLES
; ============================================================================
; --- Auto-scheduled & ptxas-strict verified slot table: Q5F32 ---
%macro TAB_OP_Q5F32_S2_40 0
    S_SHFL_BFLY         R202, R142, 1, CTRL_WR_WAIT(1, 2, 1) ; c=337 (SHFL0)
%endmacro
%macro TAB_OP_Q5F32_S2_41 0
    S_SHFL_BFLY         R203, R143, 1, CTRL_WR(2, 1) ; c=339 (SHFL1)
%endmacro
%macro TAB_OP_Q5F32_S2_42 0
    S_IMAD_WIDE_U32_I   R196, R210, 4096, R196, CTRL_ALU(1) ; c=341 (W_ADV)
%endmacro
%macro TAB_OP_Q5F32_S2_51 0
    S_SEL_R             R198, R142, R202, P5, CTRL_WAIT(6, 1) ; c=359 (SEL0)
%endmacro
%macro TAB_OP_Q5F32_S2_52 0
    S_SEL_R             R199, R143, R203, P5, CTRL_ALU(1) ; c=361 (SEL1)
%endmacro
%macro TAB_OP_Q5F32_S2_53 0
    S_SEL_R             R200, R202, R142, P5, CTRL_ALU(1) ; c=363 (SEL2)
%endmacro
%macro TAB_OP_Q5F32_S2_54 0
    S_SEL_R             R201, R203, R143, P5, CTRL_ALU(1) ; c=365 (SEL3)
%endmacro
%macro TAB_OP_Q5F32_S3_0 0
    S_SHF_R_U32_2R      R233, RZ, 14, R136, CTRL_ALU(1) ; c=385 (M0B0_S0)
%endmacro
%macro TAB_OP_Q5F32_S3_1 0
    S_SHF_R_U32_2R      R234, RZ, 19, R136, CTRL_ALU(1) ; c=387 (M0B0_S1)
%endmacro
%macro TAB_OP_Q5F32_S3_2 0
    S_SHF_R_U32_2R      R235, RZ, 24, R136, CTRL_ALU(1) ; c=389 (M0B0_S2)
%endmacro
%macro TAB_OP_Q5F32_S3_3 0
    S_LOP3_3I           R233, R233, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=391 (M0B0_L0)
%endmacro
%macro TAB_OP_Q5F32_S3_5 0
    S_LOP3_3I           R234, R234, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=395 (M0B0_L1)
%endmacro
%macro TAB_OP_Q5F32_S3_6 0
    S_FFMA_R            R233, R233, R198, R199, CTRL_ALU(1) ; c=397 (M0B0_M0)
%endmacro
%macro TAB_OP_Q5F32_S3_7 0
    S_LOP3_3I           R235, R235, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=399 (M0B0_L2)
%endmacro
%macro TAB_OP_Q5F32_S3_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1) ; c=403 (M0B0_C0)
%endmacro
%macro TAB_OP_Q5F32_S3_10 0
    S_FFMA_R            R234, R234, R198, R199, CTRL_ALU(1) ; c=405 (M0B0_M1)
%endmacro
%macro TAB_OP_Q5F32_S3_11 0
    S_FFMA_R            R235, R235, R198, R199, CTRL_ALU(1) ; c=407 (M0B0_M2)
%endmacro
%macro TAB_OP_Q5F32_S3_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(3, 1) ; c=411 (M0B0_C1)
%endmacro
%macro TAB_OP_Q5F32_S3_14 0
    S_SHF_R_U32_2R      R236, RZ, 29, R136, CTRL_ALU(1) ; c=413 (M0B0_S3)
%endmacro
%macro TAB_OP_Q5F32_S3_15 0
    S_SHF_R_U32_I       R237, R136, 2, CTRL_ALU(1) ; c=415 (M0B1_S0)
%endmacro
%macro TAB_OP_Q5F32_S3_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1) ; c=419 (M0B0_C2)
%endmacro
%macro TAB_OP_Q5F32_S3_18 0
    S_LOP3_3I           R236, R236, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=421 (M0B0_L3)
%endmacro
%macro TAB_OP_Q5F32_S3_19 0
    S_LOP3_3I           R237, R237, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=423 (M0B1_L0)
%endmacro
%macro TAB_OP_Q5F32_S3_20 0
    S_SHF_R_U32_I       R238, R136, 7, CTRL_ALU(1) ; c=425 (M0B1_S1)
%endmacro
%macro TAB_OP_Q5F32_S3_21 0
    S_PRMT_I            R144, R233, 0x5410, R234, CTRL_WAIT(10, 1) ; c=427 (M0B0_P0)
%endmacro
%macro TAB_OP_Q5F32_S3_22 0
    S_FFMA_R            R236, R236, R198, R199, CTRL_ALU(1) ; c=429 (M0B0_M3)
%endmacro
%macro TAB_OP_Q5F32_S3_23 0
    S_FFMA_R            R237, R237, R198, R199, CTRL_ALU(1) ; c=431 (M0B1_M0)
%endmacro
%macro TAB_OP_Q5F32_S3_24 0
    S_LOP3_3I           R238, R238, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=433 (M0B1_L1)
%endmacro
%macro TAB_OP_Q5F32_S3_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1) ; c=435 (M0B0_C3)
%endmacro
%macro TAB_OP_Q5F32_S3_26 0
    S_SHF_R_U32_2R      R239, RZ, 14, R137, CTRL_ALU(1) ; c=437 (M0B1_S2)
%endmacro
%macro TAB_OP_Q5F32_S3_27 0
    S_FFMA_R            R238, R238, R198, R199, CTRL_ALU(1) ; c=439 (M0B1_M1)
%endmacro
%macro TAB_OP_Q5F32_S3_28 0
    S_SHF_R_U32_2R      R240, RZ, 19, R137, CTRL_ALU(1) ; c=441 (M0B1_S3)
%endmacro
%macro TAB_OP_Q5F32_S3_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(3, 1) ; c=443 (M0B1_C0)
%endmacro
%macro TAB_OP_Q5F32_S3_30 0
    S_LOP3_3I           R239, R239, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=445 (M0B1_L2)
%endmacro
%macro TAB_OP_Q5F32_S3_31 0
    S_LOP3_3I           R240, R240, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=447 (M0B1_L3)
%endmacro
%macro TAB_OP_Q5F32_S3_33 0
    S_PRMT_I            R145, R235, 0x5410, R236, CTRL_WAIT(18, 1) ; c=451 (M0B0_P1)
%endmacro
%macro TAB_OP_Q5F32_S3_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1) ; c=453 (M0B1_C1)
%endmacro
%macro TAB_OP_Q5F32_S3_35 0
    S_FFMA_R            R239, R239, R198, R199, CTRL_ALU(1) ; c=455 (M0B1_M2)
%endmacro
%macro TAB_OP_Q5F32_S3_36 0
    S_FFMA_R            R240, R240, R198, R199, CTRL_ALU(1) ; c=457 (M0B1_M3)
%endmacro
%macro TAB_OP_Q5F32_S3_37 0
    S_STS_64            R205, 0x0000, R144, CTRL_RD(5, 1) ; c=459 (M0B0_STS)
%endmacro
%macro TAB_OP_Q5F32_S3_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1) ; c=461 (M0B1_C2)
%endmacro
%macro TAB_OP_Q5F32_S3_42 0
    S_PRMT_I            R146, R237, 0x5410, R238, CTRL_WAIT(10, 1) ; c=469 (M0B1_P0)
%endmacro
%macro TAB_OP_Q5F32_S3_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1) ; c=471 (M0B1_C3)
%endmacro
%macro TAB_OP_Q5F32_S3_51 0
    S_PRMT_I            R147, R239, 0x5410, R240, CTRL_WAIT(18, 1) ; c=487 (M0B1_P1)
%endmacro
%macro TAB_OP_Q5F32_S3_55 0
    S_STS_64            R205, 0x0810, R146, CTRL_RD(5, 1) ; c=495 (M0B1_STS)
%endmacro
%macro TAB_OP_Q5F32_S4_0 0
    S_SHF_R_U32_2R      R233, RZ, 24, R137, CTRL_ALU(1) ; c=513 (M0B2_S0)
%endmacro
%macro TAB_OP_Q5F32_S4_1 0
    S_SHF_R_U32_2R      R234, RZ, 29, R137, CTRL_ALU(1) ; c=515 (M0B2_S1)
%endmacro
%macro TAB_OP_Q5F32_S4_2 0
    S_SHF_R_U32_I       R235, R137, 2, CTRL_ALU(1) ; c=517 (M0B2_S2)
%endmacro
%macro TAB_OP_Q5F32_S4_3 0
    S_LOP3_3I           R233, R233, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=519 (M0B2_L0)
%endmacro
%macro TAB_OP_Q5F32_S4_5 0
    S_LOP3_3I           R234, R234, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=523 (M0B2_L1)
%endmacro
%macro TAB_OP_Q5F32_S4_6 0
    S_FFMA_R            R233, R233, R198, R199, CTRL_ALU(1) ; c=525 (M0B2_M0)
%endmacro
%macro TAB_OP_Q5F32_S4_7 0
    S_LOP3_3I           R235, R235, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=527 (M0B2_L2)
%endmacro
%macro TAB_OP_Q5F32_S4_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1) ; c=531 (M0B2_C0)
%endmacro
%macro TAB_OP_Q5F32_S4_10 0
    S_FFMA_R            R234, R234, R198, R199, CTRL_ALU(1) ; c=533 (M0B2_M1)
%endmacro
%macro TAB_OP_Q5F32_S4_11 0
    S_FFMA_R            R235, R235, R198, R199, CTRL_ALU(1) ; c=535 (M0B2_M2)
%endmacro
%macro TAB_OP_Q5F32_S4_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(2, 1) ; c=539 (M0B2_C1)
%endmacro
%macro TAB_OP_Q5F32_S4_14 0
    S_SHF_R_U32_I       R236, R137, 7, CTRL_ALU(1) ; c=541 (M0B2_S3)
%endmacro
%macro TAB_OP_Q5F32_S4_15 0
    S_SHF_R_U32_2R      R237, RZ, 17, R138, CTRL_ALU(1) ; c=543 (M0B3_S0)
%endmacro
%macro TAB_OP_Q5F32_S4_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1) ; c=547 (M0B2_C2)
%endmacro
%macro TAB_OP_Q5F32_S4_18 0
    S_LOP3_3I           R236, R236, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=549 (M0B2_L3)
%endmacro
%macro TAB_OP_Q5F32_S4_19 0
    S_LOP3_3I           R237, R237, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=551 (M0B3_L0)
%endmacro
%macro TAB_OP_Q5F32_S4_20 0
    S_SHF_R_U32_2R      R238, RZ, 22, R138, CTRL_ALU(1) ; c=553 (M0B3_S1)
%endmacro
%macro TAB_OP_Q5F32_S4_21 0
    S_PRMT_I            R148, R233, 0x5410, R234, CTRL_WAIT(6, 1) ; c=555 (M0B2_P0)
%endmacro
%macro TAB_OP_Q5F32_S4_22 0
    S_FFMA_R            R236, R236, R198, R199, CTRL_ALU(1) ; c=557 (M0B2_M3)
%endmacro
%macro TAB_OP_Q5F32_S4_23 0
    S_FFMA_R            R237, R237, R198, R199, CTRL_ALU(1) ; c=559 (M0B3_M0)
%endmacro
%macro TAB_OP_Q5F32_S4_24 0
    S_LOP3_3I           R238, R238, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=561 (M0B3_L1)
%endmacro
%macro TAB_OP_Q5F32_S4_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1) ; c=563 (M0B2_C3)
%endmacro
%macro TAB_OP_Q5F32_S4_26 0
    S_SHF_R_U32_2R      R239, RZ, 27, R138, CTRL_ALU(1) ; c=565 (M0B3_S2)
%endmacro
%macro TAB_OP_Q5F32_S4_27 0
    S_FFMA_R            R238, R238, R198, R199, CTRL_ALU(1) ; c=567 (M0B3_M1)
%endmacro
%macro TAB_OP_Q5F32_S4_28 0
    S_LOP3_3I           R240, R138, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=569 (M0B3_L3)
%endmacro
%macro TAB_OP_Q5F32_S4_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(2, 1) ; c=571 (M0B3_C0)
%endmacro
%macro TAB_OP_Q5F32_S4_30 0
    S_LOP3_3I           R239, R239, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=573 (M0B3_L2)
%endmacro
%macro TAB_OP_Q5F32_S4_31 0
    S_FFMA_R            R240, R240, R198, R199, CTRL_ALU(1) ; c=575 (M0B3_M3)
%endmacro
%macro TAB_OP_Q5F32_S4_33 0
    S_PRMT_I            R149, R235, 0x5410, R236, CTRL_WAIT(18, 1) ; c=579 (M0B2_P1)
%endmacro
%macro TAB_OP_Q5F32_S4_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1) ; c=581 (M0B3_C1)
%endmacro
%macro TAB_OP_Q5F32_S4_35 0
    S_FFMA_R            R239, R239, R198, R199, CTRL_ALU(1) ; c=583 (M0B3_M2)
%endmacro
%macro TAB_OP_Q5F32_S4_37 0
    S_STS_64            R205, 0x1020, R148, CTRL_RD(5, 1) ; c=587 (M0B2_STS)
%endmacro
%macro TAB_OP_Q5F32_S4_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1) ; c=589 (M0B3_C2)
%endmacro
%macro TAB_OP_Q5F32_S4_42 0
    S_PRMT_I            R150, R237, 0x5410, R238, CTRL_WAIT(6, 1) ; c=597 (M0B3_P0)
%endmacro
%macro TAB_OP_Q5F32_S4_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1) ; c=599 (M0B3_C3)
%endmacro
%macro TAB_OP_Q5F32_S4_51 0
    S_PRMT_I            R151, R239, 0x5410, R240, CTRL_WAIT(18, 1) ; c=615 (M0B3_P1)
%endmacro
%macro TAB_OP_Q5F32_S4_55 0
    S_STS_64            R205, 0x1830, R150, CTRL_RD(5, 1) ; c=623 (M0B3_STS)
%endmacro
%macro TAB_OP_Q5F32_S5_0 0
    S_STS_64            R204, 0x0000, R128, CTRL_RD_WAIT(5, 1, 1) ; c=641 (X_STS0)
%endmacro
%macro TAB_OP_Q5F32_S5_1 0
    S_STS_64            R204, 0x0410, R130, CTRL_RD(5, 1) ; c=643 (X_STS1)
%endmacro
%macro TAB_OP_Q5F32_S5_2 0
    S_STS_64            R204, 0x0200, R132, CTRL_RD(5, 1) ; c=645 (X_STS2)
%endmacro
%macro TAB_OP_Q5F32_S5_3 0
    S_STS_64            R204, 0x0610, R134, CTRL_RD(5, 1) ; c=647 (X_STS3)
%endmacro
%macro TAB_OP_Q5F32_S5_5 0
    S_SHF_R_U32_2R      R233, RZ, 14, R139, CTRL_ALU(1) ; c=651 (M1B0_S0)
%endmacro
%macro TAB_OP_Q5F32_S5_6 0
    S_SHF_R_U32_2R      R234, RZ, 19, R139, CTRL_ALU(1) ; c=653 (M1B0_S1)
%endmacro
%macro TAB_OP_Q5F32_S5_7 0
    S_SHF_R_U32_2R      R235, RZ, 24, R139, CTRL_ALU(1) ; c=655 (M1B0_S2)
%endmacro
%macro TAB_OP_Q5F32_S5_9 0
    S_LOP3_3I           R233, R233, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=659 (M1B0_L0)
%endmacro
%macro TAB_OP_Q5F32_S5_10 0
    S_LOP3_3I           R234, R234, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=661 (M1B0_L1)
%endmacro
%macro TAB_OP_Q5F32_S5_11 0
    S_LOP3_3I           R235, R235, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=663 (M1B0_L2)
%endmacro
%macro TAB_OP_Q5F32_S5_13 0
    S_FFMA_R            R233, R233, R200, R201, CTRL_ALU(1) ; c=667 (M1B0_M0)
%endmacro
%macro TAB_OP_Q5F32_S5_14 0
    S_FFMA_R            R234, R234, R200, R201, CTRL_ALU(1) ; c=669 (M1B0_M1)
%endmacro
%macro TAB_OP_Q5F32_S5_15 0
    S_FFMA_R            R235, R235, R200, R201, CTRL_ALU(1) ; c=671 (M1B0_M2)
%endmacro
%macro TAB_OP_Q5F32_S5_17 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1) ; c=675 (M1B0_C0)
%endmacro
%macro TAB_OP_Q5F32_S5_18 0
    S_SHF_R_U32_2R      R236, RZ, 29, R139, CTRL_ALU(1) ; c=677 (M1B0_S3)
%endmacro
%macro TAB_OP_Q5F32_S5_19 0
    S_IMAD_WIDE_U32_I   R192, R210, 64, R192, CTRL_ALU(1) ; c=679 (X_ADV0)
%endmacro
%macro TAB_OP_Q5F32_S5_20 0
    S_IMAD_WIDE_U32_I   R194, R210, 64, R194, CTRL_ALU(1) ; c=681 (X_ADV1)
%endmacro
%macro TAB_OP_Q5F32_S5_21 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(3, 1) ; c=683 (M1B0_C1)
%endmacro
%macro TAB_OP_Q5F32_S5_22 0
    S_LOP3_3I           R236, R236, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=685 (M1B0_L3)
%endmacro
%macro TAB_OP_Q5F32_S5_23 0
    S_SHF_R_U32_I       R237, R139, 2, CTRL_ALU(1) ; c=687 (M1B1_S0)
%endmacro
%macro TAB_OP_Q5F32_S5_24 0
    S_SHF_R_U32_I       R238, R139, 7, CTRL_ALU(1) ; c=689 (M1B1_S1)
%endmacro
%macro TAB_OP_Q5F32_S5_25 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1) ; c=691 (M1B0_C2)
%endmacro
%macro TAB_OP_Q5F32_S5_26 0
    S_FFMA_R            R236, R236, R200, R201, CTRL_ALU(1) ; c=693 (M1B0_M3)
%endmacro
%macro TAB_OP_Q5F32_S5_27 0
    S_LOP3_3I           R237, R237, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=695 (M1B1_L0)
%endmacro
%macro TAB_OP_Q5F32_S5_28 0
    S_LOP3_3I           R238, R238, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=697 (M1B1_L1)
%endmacro
%macro TAB_OP_Q5F32_S5_29 0
    S_PRMT_I            R152, R233, 0x5410, R234, CTRL_WAIT(10, 1) ; c=699 (M1B0_P0)
%endmacro
%macro TAB_OP_Q5F32_S5_30 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1) ; c=701 (M1B0_C3)
%endmacro
%macro TAB_OP_Q5F32_S5_31 0
    S_FFMA_R            R237, R237, R200, R201, CTRL_ALU(1) ; c=703 (M1B1_M0)
%endmacro
%macro TAB_OP_Q5F32_S5_32 0
    S_FFMA_R            R238, R238, R200, R201, CTRL_ALU(1) ; c=705 (M1B1_M1)
%endmacro
%macro TAB_OP_Q5F32_S5_33 0
    S_SHF_R_U32_2R      R239, RZ, 14, R140, CTRL_ALU(1) ; c=707 (M1B1_S2)
%endmacro
%macro TAB_OP_Q5F32_S5_34 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(3, 1) ; c=709 (M1B1_C0)
%endmacro
%macro TAB_OP_Q5F32_S5_35 0
    S_SHF_R_U32_2R      R240, RZ, 19, R140, CTRL_ALU(1) ; c=711 (M1B1_S3)
%endmacro
%macro TAB_OP_Q5F32_S5_36 0
    S_LOP3_3I           R239, R239, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=713 (M1B1_L2)
%endmacro
%macro TAB_OP_Q5F32_S5_38 0
    S_PRMT_I            R153, R235, 0x5410, R236, CTRL_WAIT(18, 1) ; c=717 (M1B0_P1)
%endmacro
%macro TAB_OP_Q5F32_S5_39 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1) ; c=719 (M1B1_C1)
%endmacro
%macro TAB_OP_Q5F32_S5_40 0
    S_FFMA_R            R239, R239, R200, R201, CTRL_ALU(1) ; c=721 (M1B1_M2)
%endmacro
%macro TAB_OP_Q5F32_S5_41 0
    S_LOP3_3I           R240, R240, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=723 (M1B1_L3)
%endmacro
%macro TAB_OP_Q5F32_S5_42 0
    S_STS_64            R205, 0x0200, R152, CTRL_RD(5, 1) ; c=725 (M1B0_STS)
%endmacro
%macro TAB_OP_Q5F32_S5_43 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1) ; c=727 (M1B1_C2)
%endmacro
%macro TAB_OP_Q5F32_S5_44 0
    S_FFMA_R            R240, R240, R200, R201, CTRL_ALU(1) ; c=729 (M1B1_M3)
%endmacro
%macro TAB_OP_Q5F32_S5_47 0
    S_PRMT_I            R154, R237, 0x5410, R238, CTRL_WAIT(10, 1) ; c=735 (M1B1_P0)
%endmacro
%macro TAB_OP_Q5F32_S5_48 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1) ; c=737 (M1B1_C3)
%endmacro
%macro TAB_OP_Q5F32_S5_56 0
    S_PRMT_I            R155, R239, 0x5410, R240, CTRL_WAIT(18, 1) ; c=753 (M1B1_P1)
%endmacro
%macro TAB_OP_Q5F32_S5_60 0
    S_STS_64            R205, 0x0a10, R154, CTRL_RD(5, 1) ; c=761 (M1B1_STS)
%endmacro
%macro TAB_OP_Q5F32_S6_0 0
    S_SHF_R_U32_2R      R233, RZ, 24, R140, CTRL_ALU(1) ; c=769 (M1B2_S0)
%endmacro
%macro TAB_OP_Q5F32_S6_1 0
    S_SHF_R_U32_2R      R234, RZ, 29, R140, CTRL_ALU(1) ; c=771 (M1B2_S1)
%endmacro
%macro TAB_OP_Q5F32_S6_2 0
    S_SHF_R_U32_I       R235, R140, 2, CTRL_ALU(1) ; c=773 (M1B2_S2)
%endmacro
%macro TAB_OP_Q5F32_S6_3 0
    S_LOP3_3I           R233, R233, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=775 (M1B2_L0)
%endmacro
%macro TAB_OP_Q5F32_S6_5 0
    S_LOP3_3I           R234, R234, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=779 (M1B2_L1)
%endmacro
%macro TAB_OP_Q5F32_S6_6 0
    S_FFMA_R            R233, R233, R200, R201, CTRL_ALU(1) ; c=781 (M1B2_M0)
%endmacro
%macro TAB_OP_Q5F32_S6_7 0
    S_LOP3_3I           R235, R235, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=783 (M1B2_L2)
%endmacro
%macro TAB_OP_Q5F32_S6_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1) ; c=787 (M1B2_C0)
%endmacro
%macro TAB_OP_Q5F32_S6_10 0
    S_FFMA_R            R234, R234, R200, R201, CTRL_ALU(1) ; c=789 (M1B2_M1)
%endmacro
%macro TAB_OP_Q5F32_S6_11 0
    S_FFMA_R            R235, R235, R200, R201, CTRL_ALU(1) ; c=791 (M1B2_M2)
%endmacro
%macro TAB_OP_Q5F32_S6_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(2, 1) ; c=795 (M1B2_C1)
%endmacro
%macro TAB_OP_Q5F32_S6_14 0
    S_SHF_R_U32_I       R236, R140, 7, CTRL_ALU(1) ; c=797 (M1B2_S3)
%endmacro
%macro TAB_OP_Q5F32_S6_15 0
    S_SHF_R_U32_2R      R237, RZ, 17, R141, CTRL_ALU(1) ; c=799 (M1B3_S0)
%endmacro
%macro TAB_OP_Q5F32_S6_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1) ; c=803 (M1B2_C2)
%endmacro
%macro TAB_OP_Q5F32_S6_18 0
    S_LOP3_3I           R236, R236, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=805 (M1B2_L3)
%endmacro
%macro TAB_OP_Q5F32_S6_19 0
    S_LOP3_3I           R237, R237, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=807 (M1B3_L0)
%endmacro
%macro TAB_OP_Q5F32_S6_20 0
    S_SHF_R_U32_2R      R238, RZ, 22, R141, CTRL_ALU(1) ; c=809 (M1B3_S1)
%endmacro
%macro TAB_OP_Q5F32_S6_21 0
    S_PRMT_I            R156, R233, 0x5410, R234, CTRL_WAIT(6, 1) ; c=811 (M1B2_P0)
%endmacro
%macro TAB_OP_Q5F32_S6_22 0
    S_FFMA_R            R236, R236, R200, R201, CTRL_ALU(1) ; c=813 (M1B2_M3)
%endmacro
%macro TAB_OP_Q5F32_S6_23 0
    S_FFMA_R            R237, R237, R200, R201, CTRL_ALU(1) ; c=815 (M1B3_M0)
%endmacro
%macro TAB_OP_Q5F32_S6_24 0
    S_LOP3_3I           R238, R238, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=817 (M1B3_L1)
%endmacro
%macro TAB_OP_Q5F32_S6_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1) ; c=819 (M1B2_C3)
%endmacro
%macro TAB_OP_Q5F32_S6_26 0
    S_SHF_R_U32_2R      R239, RZ, 27, R141, CTRL_ALU(1) ; c=821 (M1B3_S2)
%endmacro
%macro TAB_OP_Q5F32_S6_27 0
    S_FFMA_R            R238, R238, R200, R201, CTRL_ALU(1) ; c=823 (M1B3_M1)
%endmacro
%macro TAB_OP_Q5F32_S6_28 0
    S_LOP3_3I           R240, R141, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=825 (M1B3_L3)
%endmacro
%macro TAB_OP_Q5F32_S6_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(2, 1) ; c=827 (M1B3_C0)
%endmacro
%macro TAB_OP_Q5F32_S6_30 0
    S_LOP3_3I           R239, R239, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=829 (M1B3_L2)
%endmacro
%macro TAB_OP_Q5F32_S6_31 0
    S_FFMA_R            R240, R240, R200, R201, CTRL_ALU(1) ; c=831 (M1B3_M3)
%endmacro
%macro TAB_OP_Q5F32_S6_33 0
    S_PRMT_I            R157, R235, 0x5410, R236, CTRL_WAIT(18, 1) ; c=835 (M1B2_P1)
%endmacro
%macro TAB_OP_Q5F32_S6_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1) ; c=837 (M1B3_C1)
%endmacro
%macro TAB_OP_Q5F32_S6_35 0
    S_FFMA_R            R239, R239, R200, R201, CTRL_ALU(1) ; c=839 (M1B3_M2)
%endmacro
%macro TAB_OP_Q5F32_S6_37 0
    S_STS_64            R205, 0x1220, R156, CTRL_RD(5, 1) ; c=843 (M1B2_STS)
%endmacro
%macro TAB_OP_Q5F32_S6_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1) ; c=845 (M1B3_C2)
%endmacro
%macro TAB_OP_Q5F32_S6_42 0
    S_PRMT_I            R158, R237, 0x5410, R238, CTRL_WAIT(6, 1) ; c=853 (M1B3_P0)
%endmacro
%macro TAB_OP_Q5F32_S6_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1) ; c=855 (M1B3_C3)
%endmacro
%macro TAB_OP_Q5F32_S6_51 0
    S_PRMT_I            R159, R239, 0x5410, R240, CTRL_WAIT(18, 1) ; c=871 (M1B3_P1)
%endmacro
%macro TAB_OP_Q5F32_S6_55 0
    S_STS_64            R205, 0x1a30, R158, CTRL_RD(5, 1) ; c=879 (M1B3_STS)
%endmacro
; --- Auto-scheduled & ptxas-strict verified slot table: Q6F32 ---
%macro TAB_OP_Q6F32_S2_40 0
    S_FMUL_I            R199, R142, 0xbfc00000, CTRL_WAIT(2, 1) ; c=337 (FMUL0)
%endmacro
%macro TAB_OP_Q6F32_S2_41 0
    S_FMUL_I            R201, R143, 0xbfc00000, CTRL_ALU(1) ; c=339 (FMUL1)
%endmacro
%macro TAB_OP_Q6F32_S2_42 0
    S_IMAD_WIDE_U32_I   R196, R210, 4096, R196, CTRL_ALU(1) ; c=341 (W_ADV)
%endmacro
%macro TAB_OP_Q6F32_S2_43 0
    S_SHF_R_U32_I       R202, R136, 13, CTRL_ALU(1) ; c=343 (Q15M0_S0)
%endmacro
%macro TAB_OP_Q6F32_S2_44 0
    S_SHF_R_U32_I       R241, R137, 11, CTRL_ALU(1) ; c=345 (Q15M0_S1)
%endmacro
%macro TAB_OP_Q6F32_S2_45 0
    S_SHF_R_U32_I       R203, R139, 13, CTRL_ALU(1) ; c=347 (Q15M1_S0)
%endmacro
%macro TAB_OP_Q6F32_S2_46 0
    S_LOP3_3I           R202, R202, 0x00060000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=349 (Q15M0_L0)
%endmacro
%macro TAB_OP_Q6F32_S2_48 0
    S_LOP3_3I           R203, R203, 0x00060000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=353 (Q15M1_L0)
%endmacro
%macro TAB_OP_Q6F32_S2_49 0
    S_LOP3_3I           R202, R241, 0x00180000, R202, LOP3_AB_OR_C, CTRL_ALU(1) ; c=355 (Q15M0_L1)
%endmacro
%macro TAB_OP_Q6F32_S2_50 0
    S_SHF_R_U32_I       R241, R140, 11, CTRL_ALU(1) ; c=357 (Q15M1_S1)
%endmacro
%macro TAB_OP_Q6F32_S2_53 0
    S_LOP3_3I           R203, R241, 0x00180000, R203, LOP3_AB_OR_C, CTRL_ALU(1) ; c=363 (Q15M1_L1)
%endmacro
%macro TAB_OP_Q6F32_S3_0 0
    S_SHF_R_U32_2R      R233, RZ, 15, R136, CTRL_ALU(1) ; c=385 (M0B0_S0)
%endmacro
%macro TAB_OP_Q6F32_S3_1 0
    S_SHF_R_U32_2R      R234, RZ, 21, R136, CTRL_ALU(1) ; c=387 (M0B0_S1)
%endmacro
%macro TAB_OP_Q6F32_S3_2 0
    S_SHF_R_U32_2R      R235, RZ, 27, R136, CTRL_ALU(1) ; c=389 (M0B0_S2)
%endmacro
%macro TAB_OP_Q6F32_S3_3 0
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=391 (M0B0_L0)
%endmacro
%macro TAB_OP_Q6F32_S3_5 0
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=395 (M0B0_L1)
%endmacro
%macro TAB_OP_Q6F32_S3_6 0
    S_FFMA_R            R233, R233, R142, R199, CTRL_ALU(1) ; c=397 (M0B0_M0)
%endmacro
%macro TAB_OP_Q6F32_S3_7 0
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=399 (M0B0_L2)
%endmacro
%macro TAB_OP_Q6F32_S3_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1) ; c=403 (M0B0_C0)
%endmacro
%macro TAB_OP_Q6F32_S3_10 0
    S_FFMA_R            R234, R234, R142, R199, CTRL_ALU(1) ; c=405 (M0B0_M1)
%endmacro
%macro TAB_OP_Q6F32_S3_11 0
    S_FFMA_R            R235, R235, R142, R199, CTRL_ALU(1) ; c=407 (M0B0_M2)
%endmacro
%macro TAB_OP_Q6F32_S3_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(3, 1) ; c=411 (M0B0_C1)
%endmacro
%macro TAB_OP_Q6F32_S3_14 0
    S_SHF_R_U32_I       R236, R136, 1, CTRL_ALU(1) ; c=413 (M0B0_S3)
%endmacro
%macro TAB_OP_Q6F32_S3_15 0
    S_SHF_R_U32_I       R237, R136, 7, CTRL_ALU(1) ; c=415 (M0B1_S0)
%endmacro
%macro TAB_OP_Q6F32_S3_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1) ; c=419 (M0B0_C2)
%endmacro
%macro TAB_OP_Q6F32_S3_18 0
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=421 (M0B0_L3)
%endmacro
%macro TAB_OP_Q6F32_S3_19 0
    S_LOP3_3I           R237, R237, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=423 (M0B1_L0)
%endmacro
%macro TAB_OP_Q6F32_S3_20 0
    S_SHF_R_U32_2R      R238, RZ, 15, R137, CTRL_ALU(1) ; c=425 (M0B1_S1)
%endmacro
%macro TAB_OP_Q6F32_S3_21 0
    S_PRMT_I            R144, R233, 0x5410, R234, CTRL_WAIT(10, 1) ; c=427 (M0B0_P0)
%endmacro
%macro TAB_OP_Q6F32_S3_22 0
    S_FFMA_R            R236, R236, R142, R199, CTRL_ALU(1) ; c=429 (M0B0_M3)
%endmacro
%macro TAB_OP_Q6F32_S3_23 0
    S_FFMA_R            R237, R237, R142, R199, CTRL_ALU(1) ; c=431 (M0B1_M0)
%endmacro
%macro TAB_OP_Q6F32_S3_24 0
    S_LOP3_3I           R238, R238, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=433 (M0B1_L1)
%endmacro
%macro TAB_OP_Q6F32_S3_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1) ; c=435 (M0B0_C3)
%endmacro
%macro TAB_OP_Q6F32_S3_26 0
    S_SHF_R_U32_2R      R239, RZ, 21, R137, CTRL_ALU(1) ; c=437 (M0B1_S2)
%endmacro
%macro TAB_OP_Q6F32_S3_27 0
    S_FFMA_R            R238, R238, R142, R199, CTRL_ALU(1) ; c=439 (M0B1_M1)
%endmacro
%macro TAB_OP_Q6F32_S3_28 0
    S_SHF_R_U32_2R      R240, RZ, 27, R137, CTRL_ALU(1) ; c=441 (M0B1_S3)
%endmacro
%macro TAB_OP_Q6F32_S3_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(3, 1) ; c=443 (M0B1_C0)
%endmacro
%macro TAB_OP_Q6F32_S3_30 0
    S_LOP3_3I           R239, R239, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=445 (M0B1_L2)
%endmacro
%macro TAB_OP_Q6F32_S3_31 0
    S_LOP3_3I           R240, R240, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=447 (M0B1_L3)
%endmacro
%macro TAB_OP_Q6F32_S3_33 0
    S_PRMT_I            R145, R235, 0x5410, R236, CTRL_WAIT(18, 1) ; c=451 (M0B0_P1)
%endmacro
%macro TAB_OP_Q6F32_S3_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1) ; c=453 (M0B1_C1)
%endmacro
%macro TAB_OP_Q6F32_S3_35 0
    S_FFMA_R            R239, R239, R142, R199, CTRL_ALU(1) ; c=455 (M0B1_M2)
%endmacro
%macro TAB_OP_Q6F32_S3_36 0
    S_FFMA_R            R240, R240, R142, R199, CTRL_ALU(1) ; c=457 (M0B1_M3)
%endmacro
%macro TAB_OP_Q6F32_S3_37 0
    S_STS_64            R205, 0x0000, R144, CTRL_RD(5, 1) ; c=459 (M0B0_STS)
%endmacro
%macro TAB_OP_Q6F32_S3_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1) ; c=461 (M0B1_C2)
%endmacro
%macro TAB_OP_Q6F32_S3_42 0
    S_PRMT_I            R146, R237, 0x5410, R238, CTRL_WAIT(10, 1) ; c=469 (M0B1_P0)
%endmacro
%macro TAB_OP_Q6F32_S3_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1) ; c=471 (M0B1_C3)
%endmacro
%macro TAB_OP_Q6F32_S3_51 0
    S_PRMT_I            R147, R239, 0x5410, R240, CTRL_WAIT(18, 1) ; c=487 (M0B1_P1)
%endmacro
%macro TAB_OP_Q6F32_S3_55 0
    S_STS_64            R205, 0x0810, R146, CTRL_RD(5, 1) ; c=495 (M0B1_STS)
%endmacro
%macro TAB_OP_Q6F32_S4_0 0
    S_SHF_R_U32_I       R233, R137, 1, CTRL_ALU(1) ; c=513 (M0B2_S0)
%endmacro
%macro TAB_OP_Q6F32_S4_1 0
    S_SHF_R_U32_I       R234, R137, 7, CTRL_ALU(1) ; c=515 (M0B2_S1)
%endmacro
%macro TAB_OP_Q6F32_S4_2 0
    S_SHF_R_U32_2R      R235, RZ, 15, R138, CTRL_ALU(1) ; c=517 (M0B2_S2)
%endmacro
%macro TAB_OP_Q6F32_S4_3 0
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=519 (M0B2_L0)
%endmacro
%macro TAB_OP_Q6F32_S4_5 0
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=523 (M0B2_L1)
%endmacro
%macro TAB_OP_Q6F32_S4_6 0
    S_FFMA_R            R233, R233, R142, R199, CTRL_ALU(1) ; c=525 (M0B2_M0)
%endmacro
%macro TAB_OP_Q6F32_S4_7 0
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=527 (M0B2_L2)
%endmacro
%macro TAB_OP_Q6F32_S4_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1) ; c=531 (M0B2_C0)
%endmacro
%macro TAB_OP_Q6F32_S4_10 0
    S_FFMA_R            R234, R234, R142, R199, CTRL_ALU(1) ; c=533 (M0B2_M1)
%endmacro
%macro TAB_OP_Q6F32_S4_11 0
    S_FFMA_R            R235, R235, R142, R199, CTRL_ALU(1) ; c=535 (M0B2_M2)
%endmacro
%macro TAB_OP_Q6F32_S4_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(2, 1) ; c=539 (M0B2_C1)
%endmacro
%macro TAB_OP_Q6F32_S4_14 0
    S_SHF_R_U32_2R      R236, RZ, 21, R138, CTRL_ALU(1) ; c=541 (M0B2_S3)
%endmacro
%macro TAB_OP_Q6F32_S4_15 0
    S_SHF_R_U32_2R      R237, RZ, 27, R138, CTRL_ALU(1) ; c=543 (M0B3_S0)
%endmacro
%macro TAB_OP_Q6F32_S4_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1) ; c=547 (M0B2_C2)
%endmacro
%macro TAB_OP_Q6F32_S4_18 0
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=549 (M0B2_L3)
%endmacro
%macro TAB_OP_Q6F32_S4_19 0
    S_LOP3_3I           R237, R237, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=551 (M0B3_L0)
%endmacro
%macro TAB_OP_Q6F32_S4_20 0
    S_SHF_R_U32_I       R238, R138, 1, CTRL_ALU(1) ; c=553 (M0B3_S1)
%endmacro
%macro TAB_OP_Q6F32_S4_21 0
    S_PRMT_I            R148, R233, 0x5410, R234, CTRL_WAIT(6, 1) ; c=555 (M0B2_P0)
%endmacro
%macro TAB_OP_Q6F32_S4_22 0
    S_FFMA_R            R236, R236, R142, R199, CTRL_ALU(1) ; c=557 (M0B2_M3)
%endmacro
%macro TAB_OP_Q6F32_S4_23 0
    S_FFMA_R            R237, R237, R142, R199, CTRL_ALU(1) ; c=559 (M0B3_M0)
%endmacro
%macro TAB_OP_Q6F32_S4_24 0
    S_LOP3_3I           R238, R238, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=561 (M0B3_L1)
%endmacro
%macro TAB_OP_Q6F32_S4_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1) ; c=563 (M0B2_C3)
%endmacro
%macro TAB_OP_Q6F32_S4_26 0
    S_SHF_R_U32_I       R239, R138, 7, CTRL_ALU(1) ; c=565 (M0B3_S2)
%endmacro
%macro TAB_OP_Q6F32_S4_27 0
    S_FFMA_R            R238, R238, R142, R199, CTRL_ALU(1) ; c=567 (M0B3_M1)
%endmacro
%macro TAB_OP_Q6F32_S4_28 0
    S_SHF_R_U32_I       R240, R138, 9, CTRL_ALU(1) ; c=569 (M0B3_S3)
%endmacro
%macro TAB_OP_Q6F32_S4_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(2, 1) ; c=571 (M0B3_C0)
%endmacro
%macro TAB_OP_Q6F32_S4_30 0
    S_LOP3_3I           R239, R239, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=573 (M0B3_L2)
%endmacro
%macro TAB_OP_Q6F32_S4_31 0
    S_LOP3_3I           R240, R240, 0x00600000, R202, LOP3_AB_OR_C, CTRL_ALU(1) ; c=575 (M0B3_L3)
%endmacro
%macro TAB_OP_Q6F32_S4_33 0
    S_PRMT_I            R149, R235, 0x5410, R236, CTRL_WAIT(18, 1) ; c=579 (M0B2_P1)
%endmacro
%macro TAB_OP_Q6F32_S4_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1) ; c=581 (M0B3_C1)
%endmacro
%macro TAB_OP_Q6F32_S4_35 0
    S_FFMA_R            R239, R239, R142, R199, CTRL_ALU(1) ; c=583 (M0B3_M2)
%endmacro
%macro TAB_OP_Q6F32_S4_36 0
    S_FFMA_R            R240, R240, R142, R199, CTRL_ALU(1) ; c=585 (M0B3_M3)
%endmacro
%macro TAB_OP_Q6F32_S4_37 0
    S_STS_64            R205, 0x1020, R148, CTRL_RD(5, 1) ; c=587 (M0B2_STS)
%endmacro
%macro TAB_OP_Q6F32_S4_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1) ; c=589 (M0B3_C2)
%endmacro
%macro TAB_OP_Q6F32_S4_42 0
    S_PRMT_I            R150, R237, 0x5410, R238, CTRL_WAIT(6, 1) ; c=597 (M0B3_P0)
%endmacro
%macro TAB_OP_Q6F32_S4_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1) ; c=599 (M0B3_C3)
%endmacro
%macro TAB_OP_Q6F32_S4_51 0
    S_PRMT_I            R151, R239, 0x5410, R240, CTRL_WAIT(18, 1) ; c=615 (M0B3_P1)
%endmacro
%macro TAB_OP_Q6F32_S4_55 0
    S_STS_64            R205, 0x1830, R150, CTRL_RD(5, 1) ; c=623 (M0B3_STS)
%endmacro
%macro TAB_OP_Q6F32_S5_0 0
    S_STS_64            R204, 0x0000, R128, CTRL_RD_WAIT(5, 1, 1) ; c=641 (X_STS0)
%endmacro
%macro TAB_OP_Q6F32_S5_1 0
    S_STS_64            R204, 0x0410, R130, CTRL_RD(5, 1) ; c=643 (X_STS1)
%endmacro
%macro TAB_OP_Q6F32_S5_2 0
    S_STS_64            R204, 0x0200, R132, CTRL_RD(5, 1) ; c=645 (X_STS2)
%endmacro
%macro TAB_OP_Q6F32_S5_3 0
    S_STS_64            R204, 0x0610, R134, CTRL_RD(5, 1) ; c=647 (X_STS3)
%endmacro
%macro TAB_OP_Q6F32_S5_5 0
    S_SHF_R_U32_2R      R233, RZ, 15, R139, CTRL_ALU(1) ; c=651 (M1B0_S0)
%endmacro
%macro TAB_OP_Q6F32_S5_6 0
    S_SHF_R_U32_2R      R234, RZ, 21, R139, CTRL_ALU(1) ; c=653 (M1B0_S1)
%endmacro
%macro TAB_OP_Q6F32_S5_7 0
    S_SHF_R_U32_2R      R235, RZ, 27, R139, CTRL_ALU(1) ; c=655 (M1B0_S2)
%endmacro
%macro TAB_OP_Q6F32_S5_9 0
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=659 (M1B0_L0)
%endmacro
%macro TAB_OP_Q6F32_S5_10 0
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=661 (M1B0_L1)
%endmacro
%macro TAB_OP_Q6F32_S5_11 0
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=663 (M1B0_L2)
%endmacro
%macro TAB_OP_Q6F32_S5_13 0
    S_FFMA_R            R233, R233, R143, R201, CTRL_ALU(1) ; c=667 (M1B0_M0)
%endmacro
%macro TAB_OP_Q6F32_S5_14 0
    S_FFMA_R            R234, R234, R143, R201, CTRL_ALU(1) ; c=669 (M1B0_M1)
%endmacro
%macro TAB_OP_Q6F32_S5_15 0
    S_FFMA_R            R235, R235, R143, R201, CTRL_ALU(1) ; c=671 (M1B0_M2)
%endmacro
%macro TAB_OP_Q6F32_S5_17 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1) ; c=675 (M1B0_C0)
%endmacro
%macro TAB_OP_Q6F32_S5_18 0
    S_SHF_R_U32_I       R236, R139, 1, CTRL_ALU(1) ; c=677 (M1B0_S3)
%endmacro
%macro TAB_OP_Q6F32_S5_19 0
    S_IMAD_WIDE_U32_I   R192, R210, 64, R192, CTRL_ALU(1) ; c=679 (X_ADV0)
%endmacro
%macro TAB_OP_Q6F32_S5_20 0
    S_IMAD_WIDE_U32_I   R194, R210, 64, R194, CTRL_ALU(1) ; c=681 (X_ADV1)
%endmacro
%macro TAB_OP_Q6F32_S5_21 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(3, 1) ; c=683 (M1B0_C1)
%endmacro
%macro TAB_OP_Q6F32_S5_22 0
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=685 (M1B0_L3)
%endmacro
%macro TAB_OP_Q6F32_S5_23 0
    S_SHF_R_U32_I       R237, R139, 7, CTRL_ALU(1) ; c=687 (M1B1_S0)
%endmacro
%macro TAB_OP_Q6F32_S5_24 0
    S_SHF_R_U32_2R      R238, RZ, 15, R140, CTRL_ALU(1) ; c=689 (M1B1_S1)
%endmacro
%macro TAB_OP_Q6F32_S5_25 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1) ; c=691 (M1B0_C2)
%endmacro
%macro TAB_OP_Q6F32_S5_26 0
    S_FFMA_R            R236, R236, R143, R201, CTRL_ALU(1) ; c=693 (M1B0_M3)
%endmacro
%macro TAB_OP_Q6F32_S5_27 0
    S_LOP3_3I           R237, R237, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=695 (M1B1_L0)
%endmacro
%macro TAB_OP_Q6F32_S5_28 0
    S_LOP3_3I           R238, R238, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=697 (M1B1_L1)
%endmacro
%macro TAB_OP_Q6F32_S5_29 0
    S_PRMT_I            R152, R233, 0x5410, R234, CTRL_WAIT(10, 1) ; c=699 (M1B0_P0)
%endmacro
%macro TAB_OP_Q6F32_S5_30 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1) ; c=701 (M1B0_C3)
%endmacro
%macro TAB_OP_Q6F32_S5_31 0
    S_FFMA_R            R237, R237, R143, R201, CTRL_ALU(1) ; c=703 (M1B1_M0)
%endmacro
%macro TAB_OP_Q6F32_S5_32 0
    S_FFMA_R            R238, R238, R143, R201, CTRL_ALU(1) ; c=705 (M1B1_M1)
%endmacro
%macro TAB_OP_Q6F32_S5_33 0
    S_SHF_R_U32_2R      R239, RZ, 21, R140, CTRL_ALU(1) ; c=707 (M1B1_S2)
%endmacro
%macro TAB_OP_Q6F32_S5_34 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(3, 1) ; c=709 (M1B1_C0)
%endmacro
%macro TAB_OP_Q6F32_S5_35 0
    S_SHF_R_U32_2R      R240, RZ, 27, R140, CTRL_ALU(1) ; c=711 (M1B1_S3)
%endmacro
%macro TAB_OP_Q6F32_S5_36 0
    S_LOP3_3I           R239, R239, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=713 (M1B1_L2)
%endmacro
%macro TAB_OP_Q6F32_S5_38 0
    S_PRMT_I            R153, R235, 0x5410, R236, CTRL_WAIT(18, 1) ; c=717 (M1B0_P1)
%endmacro
%macro TAB_OP_Q6F32_S5_39 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1) ; c=719 (M1B1_C1)
%endmacro
%macro TAB_OP_Q6F32_S5_40 0
    S_FFMA_R            R239, R239, R143, R201, CTRL_ALU(1) ; c=721 (M1B1_M2)
%endmacro
%macro TAB_OP_Q6F32_S5_41 0
    S_LOP3_3I           R240, R240, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=723 (M1B1_L3)
%endmacro
%macro TAB_OP_Q6F32_S5_42 0
    S_STS_64            R205, 0x0200, R152, CTRL_RD(5, 1) ; c=725 (M1B0_STS)
%endmacro
%macro TAB_OP_Q6F32_S5_43 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1) ; c=727 (M1B1_C2)
%endmacro
%macro TAB_OP_Q6F32_S5_44 0
    S_FFMA_R            R240, R240, R143, R201, CTRL_ALU(1) ; c=729 (M1B1_M3)
%endmacro
%macro TAB_OP_Q6F32_S5_47 0
    S_PRMT_I            R154, R237, 0x5410, R238, CTRL_WAIT(10, 1) ; c=735 (M1B1_P0)
%endmacro
%macro TAB_OP_Q6F32_S5_48 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1) ; c=737 (M1B1_C3)
%endmacro
%macro TAB_OP_Q6F32_S5_56 0
    S_PRMT_I            R155, R239, 0x5410, R240, CTRL_WAIT(18, 1) ; c=753 (M1B1_P1)
%endmacro
%macro TAB_OP_Q6F32_S5_60 0
    S_STS_64            R205, 0x0a10, R154, CTRL_RD(5, 1) ; c=761 (M1B1_STS)
%endmacro
%macro TAB_OP_Q6F32_S6_0 0
    S_SHF_R_U32_I       R233, R140, 1, CTRL_ALU(1) ; c=769 (M1B2_S0)
%endmacro
%macro TAB_OP_Q6F32_S6_1 0
    S_SHF_R_U32_I       R234, R140, 7, CTRL_ALU(1) ; c=771 (M1B2_S1)
%endmacro
%macro TAB_OP_Q6F32_S6_2 0
    S_SHF_R_U32_2R      R235, RZ, 15, R141, CTRL_ALU(1) ; c=773 (M1B2_S2)
%endmacro
%macro TAB_OP_Q6F32_S6_3 0
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=775 (M1B2_L0)
%endmacro
%macro TAB_OP_Q6F32_S6_5 0
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=779 (M1B2_L1)
%endmacro
%macro TAB_OP_Q6F32_S6_6 0
    S_FFMA_R            R233, R233, R143, R201, CTRL_ALU(1) ; c=781 (M1B2_M0)
%endmacro
%macro TAB_OP_Q6F32_S6_7 0
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=783 (M1B2_L2)
%endmacro
%macro TAB_OP_Q6F32_S6_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1) ; c=787 (M1B2_C0)
%endmacro
%macro TAB_OP_Q6F32_S6_10 0
    S_FFMA_R            R234, R234, R143, R201, CTRL_ALU(1) ; c=789 (M1B2_M1)
%endmacro
%macro TAB_OP_Q6F32_S6_11 0
    S_FFMA_R            R235, R235, R143, R201, CTRL_ALU(1) ; c=791 (M1B2_M2)
%endmacro
%macro TAB_OP_Q6F32_S6_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(2, 1) ; c=795 (M1B2_C1)
%endmacro
%macro TAB_OP_Q6F32_S6_14 0
    S_SHF_R_U32_2R      R236, RZ, 21, R141, CTRL_ALU(1) ; c=797 (M1B2_S3)
%endmacro
%macro TAB_OP_Q6F32_S6_15 0
    S_SHF_R_U32_2R      R237, RZ, 27, R141, CTRL_ALU(1) ; c=799 (M1B3_S0)
%endmacro
%macro TAB_OP_Q6F32_S6_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1) ; c=803 (M1B2_C2)
%endmacro
%macro TAB_OP_Q6F32_S6_18 0
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=805 (M1B2_L3)
%endmacro
%macro TAB_OP_Q6F32_S6_19 0
    S_LOP3_3I           R237, R237, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=807 (M1B3_L0)
%endmacro
%macro TAB_OP_Q6F32_S6_20 0
    S_SHF_R_U32_I       R238, R141, 1, CTRL_ALU(1) ; c=809 (M1B3_S1)
%endmacro
%macro TAB_OP_Q6F32_S6_21 0
    S_PRMT_I            R156, R233, 0x5410, R234, CTRL_WAIT(6, 1) ; c=811 (M1B2_P0)
%endmacro
%macro TAB_OP_Q6F32_S6_22 0
    S_FFMA_R            R236, R236, R143, R201, CTRL_ALU(1) ; c=813 (M1B2_M3)
%endmacro
%macro TAB_OP_Q6F32_S6_23 0
    S_FFMA_R            R237, R237, R143, R201, CTRL_ALU(1) ; c=815 (M1B3_M0)
%endmacro
%macro TAB_OP_Q6F32_S6_24 0
    S_LOP3_3I           R238, R238, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=817 (M1B3_L1)
%endmacro
%macro TAB_OP_Q6F32_S6_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1) ; c=819 (M1B2_C3)
%endmacro
%macro TAB_OP_Q6F32_S6_26 0
    S_SHF_R_U32_I       R239, R141, 7, CTRL_ALU(1) ; c=821 (M1B3_S2)
%endmacro
%macro TAB_OP_Q6F32_S6_27 0
    S_FFMA_R            R238, R238, R143, R201, CTRL_ALU(1) ; c=823 (M1B3_M1)
%endmacro
%macro TAB_OP_Q6F32_S6_28 0
    S_SHF_R_U32_I       R240, R141, 9, CTRL_ALU(1) ; c=825 (M1B3_S3)
%endmacro
%macro TAB_OP_Q6F32_S6_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(2, 1) ; c=827 (M1B3_C0)
%endmacro
%macro TAB_OP_Q6F32_S6_30 0
    S_LOP3_3I           R239, R239, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=829 (M1B3_L2)
%endmacro
%macro TAB_OP_Q6F32_S6_31 0
    S_LOP3_3I           R240, R240, 0x00600000, R203, LOP3_AB_OR_C, CTRL_ALU(1) ; c=831 (M1B3_L3)
%endmacro
%macro TAB_OP_Q6F32_S6_33 0
    S_PRMT_I            R157, R235, 0x5410, R236, CTRL_WAIT(18, 1) ; c=835 (M1B2_P1)
%endmacro
%macro TAB_OP_Q6F32_S6_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1) ; c=837 (M1B3_C1)
%endmacro
%macro TAB_OP_Q6F32_S6_35 0
    S_FFMA_R            R239, R239, R143, R201, CTRL_ALU(1) ; c=839 (M1B3_M2)
%endmacro
%macro TAB_OP_Q6F32_S6_36 0
    S_FFMA_R            R240, R240, R143, R201, CTRL_ALU(1) ; c=841 (M1B3_M3)
%endmacro
%macro TAB_OP_Q6F32_S6_37 0
    S_STS_64            R205, 0x1220, R156, CTRL_RD(5, 1) ; c=843 (M1B2_STS)
%endmacro
%macro TAB_OP_Q6F32_S6_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1) ; c=845 (M1B3_C2)
%endmacro
%macro TAB_OP_Q6F32_S6_42 0
    S_PRMT_I            R158, R237, 0x5410, R238, CTRL_WAIT(6, 1) ; c=853 (M1B3_P0)
%endmacro
%macro TAB_OP_Q6F32_S6_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1) ; c=855 (M1B3_C3)
%endmacro
%macro TAB_OP_Q6F32_S6_51 0
    S_PRMT_I            R159, R239, 0x5410, R240, CTRL_WAIT(18, 1) ; c=871 (M1B3_P1)
%endmacro
%macro TAB_OP_Q6F32_S6_55 0
    S_STS_64            R205, 0x1a30, R158, CTRL_RD(5, 1) ; c=879 (M1B3_STS)
%endmacro


; --- Zero-Thrash Unified Single-Loop Mixed Dual-GEMM slot table: MXU (743 insts = 11.61 KiB < 12 KiB!) ---
;   Handles ALL 9 {F16, Q5K_Q6FMT, Q6K}^2 pairs in ONE branchless SM-shared K-loop!
;   P4 = (my_qt == 0 [F16]), P2 = (my_qt == 1 [Q5K_Q6FMT]), P5 = (half == 0)
;   F16 Wm0 = R196:197 (bar 1 @ c=3,7 -> 334c hiding), F16 Wm1 = R246:247 (bar 0 @ c=41,45 -> 600c hiding!).
%macro TAB_OP_MXU_S0_1 0
    S_LDG_E_128_CONST_GPU R144, R196, 0,  CTRL_WR(1, 1), PRED_P4 ; F16 Wm0_0 (bar 1, 334c to S2 s=40)
%endmacro
%macro TAB_OP_MXU_S0_3 0
    S_LDG_E_128_CONST_GPU R148, R196, 16, CTRL_WR(1, 1), PRED_P4 ; F16 Wm0_1 (bar 1, 330c to S2 s=40)
%endmacro
%macro TAB_OP_MXU_S0_20 0
    S_LDG_E_128_CONST_GPU R152, R246, 0,  CTRL_WR(0, 1), PRED_P4 ; F16 Wm1_0 (bar 0, 600c to S5 s=0)
%endmacro
%macro TAB_OP_MXU_S0_22 0
    S_LDG_E_128_CONST_GPU R156, R246, 16, CTRL_WR(0, 1), PRED_P4 ; F16 Wm1_1 (bar 0, 596c to S5 s=0)
%endmacro
%macro TAB_OP_MXU_S2_40 0
    S_SHFL_BFLY         R242, R142, 1, CTRL_WR_WAIT(1, 2, 1) ; wait W/Wm0 bar 1; SHFL0 -> bar 1
%endmacro
%macro TAB_OP_MXU_S2_41 0
    S_SHFL_BFLY         R243, R143, 1, CTRL_WR(2, 1) ; SHFL1 -> bar 2
%endmacro
%macro TAB_OP_MXU_S2_42 0
    S_IMAD_WIDE_U32_I   R196, R210, 4096, R196, CTRL_ALU(1), PRED_NP4 ; Q56 W_ptr += 4096 (post bar 1)
%endmacro
%macro TAB_OP_MXU_S2_43 0
    S_SHF_R_U32_I       R202, R136, 13, CTRL_ALU(1) ; Q15M0_S0
%endmacro
%macro TAB_OP_MXU_S2_44 0
    S_SHF_R_U32_I       R241, R137, 11, CTRL_ALU(1) ; Q15M0_S1
%endmacro
%macro TAB_OP_MXU_S2_45 0
    S_SHF_R_U32_I       R203, R139, 13, CTRL_ALU(1) ; Q15M1_S0
%endmacro
%macro TAB_OP_MXU_S2_46 0
    S_LOP3_3I           R202, R202, 0x00060000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; Q15M0_L0
%endmacro
%macro TAB_OP_MXU_S2_47 0
    S_FMUL_I            R244, R142, 0xbfc00000, CTRL_ALU(1) ; Q6K bias0
%endmacro
%macro TAB_OP_MXU_S2_48 0
    S_LOP3_3I           R203, R203, 0x00060000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; Q15M1_L0
%endmacro
%macro TAB_OP_MXU_S2_49 0
    S_LOP3_3I           R202, R241, 0x00180000, R202, LOP3_AB_OR_C, CTRL_ALU(1) ; Q15M0_L1
%endmacro
%macro TAB_OP_MXU_S2_50 0
    S_SHF_R_U32_I       R241, R140, 11, CTRL_ALU(1) ; Q15M1_S1
%endmacro
%macro TAB_OP_MXU_S2_51 0
    S_FMUL_I            R245, R143, 0xbfc00000, CTRL_ALU(1) ; Q6K bias1
%endmacro
%macro TAB_OP_MXU_S2_52 0
    S_IMAD_WIDE_U32_I   R196, R210, 64,   R196, CTRL_ALU(1), PRED_P4 ; F16 Wm0 += 64 (post bar 1)
%endmacro
%macro TAB_OP_MXU_S2_53 0
    S_LOP3_3I           R203, R241, 0x00180000, R203, LOP3_AB_OR_C, CTRL_ALU(1) ; Q15M1_L1
%endmacro
%macro TAB_OP_MXU_S2_55 0
    S_SEL_R             R198, R142, R242, P5, CTRL_WAIT(6, 1) ; wait SHFL bar 1|2 -> Q5K sc0
%endmacro
%macro TAB_OP_MXU_S2_56 0
    S_SEL_R             R199, R143, R243, P5, CTRL_ALU(1) ; Q5K bias0
%endmacro
%macro TAB_OP_MXU_S2_57 0
    S_SEL_R             R200, R242, R142, P5, CTRL_ALU(1) ; Q5K sc1
%endmacro
%macro TAB_OP_MXU_S2_58 0
    S_SEL_R             R201, R243, R143, P5, CTRL_ALU(1) ; Q5K bias1
%endmacro
%macro TAB_OP_MXU_S2_59 0
    S_SEL_R             R198, R198, R142, P2, CTRL_ALU(1) ; P2 ? Q5K_sc0 : Q6K_sc0
%endmacro
%macro TAB_OP_MXU_S2_60 0
    S_SEL_R             R199, R199, R244, P2, CTRL_ALU(1) ; P2 ? Q5K_b0  : Q6K_b0
%endmacro
%macro TAB_OP_MXU_S2_61 0
    S_SEL_R             R200, R200, R143, P2, CTRL_ALU(1) ; P2 ? Q5K_sc1 : Q6K_sc1
%endmacro
%macro TAB_OP_MXU_S2_62 0
    S_SEL_R             R201, R201, R245, P2, CTRL_ALU(1) ; P2 ? Q5K_b1  : Q6K_b1
%endmacro
%macro TAB_OP_MXU_S3_0 0
    S_SHF_R_U32_2R      R233, RZ, 15, R136, CTRL_ALU(1) ; c=385 (M0B0_S0)
%endmacro
%macro TAB_OP_MXU_S3_1 0
    S_SHF_R_U32_2R      R234, RZ, 21, R136, CTRL_ALU(1) ; c=387 (M0B0_S1)
%endmacro
%macro TAB_OP_MXU_S3_2 0
    S_SHF_R_U32_2R      R235, RZ, 27, R136, CTRL_ALU(1) ; c=389 (M0B0_S2)
%endmacro
%macro TAB_OP_MXU_S3_3 0
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=391 (M0B0_L0)
%endmacro
%macro TAB_OP_MXU_S3_5 0
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=395 (M0B0_L1)
%endmacro
%macro TAB_OP_MXU_S3_6 0
    S_FFMA_R            R233, R233, R198, R199, CTRL_ALU(1) ; c=397 (M0B0_M0)
%endmacro
%macro TAB_OP_MXU_S3_7 0
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=399 (M0B0_L2)
%endmacro
%macro TAB_OP_MXU_S3_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1), PRED_NP4 ; c=403 (M0B0_C0)
%endmacro
%macro TAB_OP_MXU_S3_10 0
    S_FFMA_R            R234, R234, R198, R199, CTRL_ALU(1) ; c=405 (M0B0_M1)
%endmacro
%macro TAB_OP_MXU_S3_11 0
    S_FFMA_R            R235, R235, R198, R199, CTRL_ALU(1) ; c=407 (M0B0_M2)
%endmacro
%macro TAB_OP_MXU_S3_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(3, 1), PRED_NP4 ; c=411 (M0B0_C1)
%endmacro
%macro TAB_OP_MXU_S3_14 0
    S_SHF_R_U32_I       R236, R136, 1, CTRL_ALU(1) ; c=413 (M0B0_S3)
%endmacro
%macro TAB_OP_MXU_S3_15 0
    S_SHF_R_U32_I       R237, R136, 7, CTRL_ALU(1) ; c=415 (M0B1_S0)
%endmacro
%macro TAB_OP_MXU_S3_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1), PRED_NP4 ; c=419 (M0B0_C2)
%endmacro
%macro TAB_OP_MXU_S3_18 0
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=421 (M0B0_L3)
%endmacro
%macro TAB_OP_MXU_S3_19 0
    S_LOP3_3I           R237, R237, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=423 (M0B1_L0)
%endmacro
%macro TAB_OP_MXU_S3_20 0
    S_SHF_R_U32_2R      R238, RZ, 15, R137, CTRL_ALU(1) ; c=425 (M0B1_S1)
%endmacro
%macro TAB_OP_MXU_S3_21 0
    S_PRMT_I            R144, R233, 0x5410, R234, CTRL_WAIT(10, 1), PRED_NP4 ; c=427 (M0B0_P0)
%endmacro
%macro TAB_OP_MXU_S3_22 0
    S_FFMA_R            R236, R236, R198, R199, CTRL_ALU(1) ; c=429 (M0B0_M3)
%endmacro
%macro TAB_OP_MXU_S3_23 0
    S_FFMA_R            R237, R237, R198, R199, CTRL_ALU(1) ; c=431 (M0B1_M0)
%endmacro
%macro TAB_OP_MXU_S3_24 0
    S_LOP3_3I           R238, R238, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=433 (M0B1_L1)
%endmacro
%macro TAB_OP_MXU_S3_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1), PRED_NP4 ; c=435 (M0B0_C3)
%endmacro
%macro TAB_OP_MXU_S3_26 0
    S_SHF_R_U32_2R      R239, RZ, 21, R137, CTRL_ALU(1) ; c=437 (M0B1_S2)
%endmacro
%macro TAB_OP_MXU_S3_27 0
    S_FFMA_R            R238, R238, R198, R199, CTRL_ALU(1) ; c=439 (M0B1_M1)
%endmacro
%macro TAB_OP_MXU_S3_28 0
    S_SHF_R_U32_2R      R240, RZ, 27, R137, CTRL_ALU(1) ; c=441 (M0B1_S3)
%endmacro
%macro TAB_OP_MXU_S3_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(3, 1), PRED_NP4 ; c=443 (M0B1_C0)
%endmacro
%macro TAB_OP_MXU_S3_30 0
    S_LOP3_3I           R239, R239, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=445 (M0B1_L2)
%endmacro
%macro TAB_OP_MXU_S3_31 0
    S_LOP3_3I           R240, R240, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=447 (M0B1_L3)
%endmacro
%macro TAB_OP_MXU_S3_33 0
    S_PRMT_I            R145, R235, 0x5410, R236, CTRL_WAIT(18, 1), PRED_NP4 ; c=451 (M0B0_P1)
%endmacro
%macro TAB_OP_MXU_S3_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1), PRED_NP4 ; c=453 (M0B1_C1)
%endmacro
%macro TAB_OP_MXU_S3_35 0
    S_FFMA_R            R239, R239, R198, R199, CTRL_ALU(1) ; c=455 (M0B1_M2)
%endmacro
%macro TAB_OP_MXU_S3_36 0
    S_FFMA_R            R240, R240, R198, R199, CTRL_ALU(1) ; c=457 (M0B1_M3)
%endmacro
%macro TAB_OP_MXU_S3_37 0
    S_STS_64            R205, 0x0000, R144, CTRL_RD(5, 1) ; c=459 (M0B0_STS)
%endmacro
%macro TAB_OP_MXU_S3_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1), PRED_NP4 ; c=461 (M0B1_C2)
%endmacro
%macro TAB_OP_MXU_S3_42 0
    S_PRMT_I            R146, R237, 0x5410, R238, CTRL_WAIT(10, 1), PRED_NP4 ; c=469 (M0B1_P0)
%endmacro
%macro TAB_OP_MXU_S3_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1), PRED_NP4 ; c=471 (M0B1_C3)
%endmacro
%macro TAB_OP_MXU_S3_51 0
    S_PRMT_I            R147, R239, 0x5410, R240, CTRL_WAIT(18, 1), PRED_NP4 ; c=487 (M0B1_P1)
%endmacro
%macro TAB_OP_MXU_S3_55 0
    S_STS_64            R205, 0x0810, R146, CTRL_RD(5, 1) ; c=495 (M0B1_STS)
%endmacro
%macro TAB_OP_MXU_S4_0 0
    S_SHF_R_U32_I       R233, R137, 1, CTRL_ALU(1) ; c=513 (M0B2_S0)
%endmacro
%macro TAB_OP_MXU_S4_1 0
    S_SHF_R_U32_I       R234, R137, 7, CTRL_ALU(1) ; c=515 (M0B2_S1)
%endmacro
%macro TAB_OP_MXU_S4_2 0
    S_SHF_R_U32_2R      R235, RZ, 15, R138, CTRL_ALU(1) ; c=517 (M0B2_S2)
%endmacro
%macro TAB_OP_MXU_S4_3 0
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=519 (M0B2_L0)
%endmacro
%macro TAB_OP_MXU_S4_5 0
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=523 (M0B2_L1)
%endmacro
%macro TAB_OP_MXU_S4_6 0
    S_FFMA_R            R233, R233, R198, R199, CTRL_ALU(1) ; c=525 (M0B2_M0)
%endmacro
%macro TAB_OP_MXU_S4_7 0
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=527 (M0B2_L2)
%endmacro
%macro TAB_OP_MXU_S4_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1), PRED_NP4 ; c=531 (M0B2_C0)
%endmacro
%macro TAB_OP_MXU_S4_10 0
    S_FFMA_R            R234, R234, R198, R199, CTRL_ALU(1) ; c=533 (M0B2_M1)
%endmacro
%macro TAB_OP_MXU_S4_11 0
    S_FFMA_R            R235, R235, R198, R199, CTRL_ALU(1) ; c=535 (M0B2_M2)
%endmacro
%macro TAB_OP_MXU_S4_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(2, 1), PRED_NP4 ; c=539 (M0B2_C1)
%endmacro
%macro TAB_OP_MXU_S4_14 0
    S_SHF_R_U32_2R      R236, RZ, 21, R138, CTRL_ALU(1) ; c=541 (M0B2_S3)
%endmacro
%macro TAB_OP_MXU_S4_15 0
    S_SHF_R_U32_2R      R237, RZ, 27, R138, CTRL_ALU(1) ; c=543 (M0B3_S0)
%endmacro
%macro TAB_OP_MXU_S4_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1), PRED_NP4 ; c=547 (M0B2_C2)
%endmacro
%macro TAB_OP_MXU_S4_18 0
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=549 (M0B2_L3)
%endmacro
%macro TAB_OP_MXU_S4_19 0
    S_LOP3_3I           R237, R237, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=551 (M0B3_L0)
%endmacro
%macro TAB_OP_MXU_S4_20 0
    S_SHF_R_U32_I       R238, R138, 1, CTRL_ALU(1) ; c=553 (M0B3_S1)
%endmacro
%macro TAB_OP_MXU_S4_21 0
    S_PRMT_I            R148, R233, 0x5410, R234, CTRL_WAIT(6, 1), PRED_NP4 ; c=555 (M0B2_P0)
%endmacro
%macro TAB_OP_MXU_S4_22 0
    S_FFMA_R            R236, R236, R198, R199, CTRL_ALU(1) ; c=557 (M0B2_M3)
%endmacro
%macro TAB_OP_MXU_S4_23 0
    S_FFMA_R            R237, R237, R198, R199, CTRL_ALU(1) ; c=559 (M0B3_M0)
%endmacro
%macro TAB_OP_MXU_S4_24 0
    S_LOP3_3I           R238, R238, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=561 (M0B3_L1)
%endmacro
%macro TAB_OP_MXU_S4_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1), PRED_NP4 ; c=563 (M0B2_C3)
%endmacro
%macro TAB_OP_MXU_S4_26 0
    S_SHF_R_U32_I       R239, R138, 7, CTRL_ALU(1) ; c=565 (M0B3_S2)
%endmacro
%macro TAB_OP_MXU_S4_27 0
    S_FFMA_R            R238, R238, R198, R199, CTRL_ALU(1) ; c=567 (M0B3_M1)
%endmacro
%macro TAB_OP_MXU_S4_28 0
    S_SHF_R_U32_I       R240, R138, 9, CTRL_ALU(1) ; c=569 (M0B3_S3)
%endmacro
%macro TAB_OP_MXU_S4_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(2, 1), PRED_NP4 ; c=571 (M0B3_C0)
%endmacro
%macro TAB_OP_MXU_S4_30 0
    S_LOP3_3I           R239, R239, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=573 (M0B3_L2)
%endmacro
%macro TAB_OP_MXU_S4_31 0
    S_LOP3_3I           R240, R240, 0x00600000, R202, LOP3_AB_OR_C, CTRL_ALU(1) ; c=575 (M0B3_L3)
%endmacro
%macro TAB_OP_MXU_S4_33 0
    S_PRMT_I            R149, R235, 0x5410, R236, CTRL_WAIT(18, 1), PRED_NP4 ; c=579 (M0B2_P1)
%endmacro
%macro TAB_OP_MXU_S4_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1), PRED_NP4 ; c=581 (M0B3_C1)
%endmacro
%macro TAB_OP_MXU_S4_35 0
    S_FFMA_R            R239, R239, R198, R199, CTRL_ALU(1) ; c=583 (M0B3_M2)
%endmacro
%macro TAB_OP_MXU_S4_36 0
    S_FFMA_R            R240, R240, R198, R199, CTRL_ALU(1) ; c=585 (M0B3_M3)
%endmacro
%macro TAB_OP_MXU_S4_37 0
    S_STS_64            R205, 0x1020, R148, CTRL_RD(5, 1) ; c=587 (M0B2_STS)
%endmacro
%macro TAB_OP_MXU_S4_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1), PRED_NP4 ; c=589 (M0B3_C2)
%endmacro
%macro TAB_OP_MXU_S4_42 0
    S_PRMT_I            R150, R237, 0x5410, R238, CTRL_WAIT(6, 1), PRED_NP4 ; c=597 (M0B3_P0)
%endmacro
%macro TAB_OP_MXU_S4_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1), PRED_NP4 ; c=599 (M0B3_C3)
%endmacro
%macro TAB_OP_MXU_S4_51 0
    S_PRMT_I            R151, R239, 0x5410, R240, CTRL_WAIT(18, 1), PRED_NP4 ; c=615 (M0B3_P1)
%endmacro
%macro TAB_OP_MXU_S4_55 0
    S_STS_64            R205, 0x1830, R150, CTRL_RD(5, 1) ; c=623 (M0B3_STS)
%endmacro
%macro TAB_OP_MXU_S5_0 0
    S_STS_64            R204, 0x0000, R128, CTRL_RD_WAIT(5, 1, 1) ; c=641 (X_STS0)
%endmacro
%macro TAB_OP_MXU_S5_1 0
    S_STS_64            R204, 0x0410, R130, CTRL_RD(5, 1) ; c=643 (X_STS1)
%endmacro
%macro TAB_OP_MXU_S5_2 0
    S_STS_64            R204, 0x0200, R132, CTRL_RD(5, 1) ; c=645 (X_STS2)
%endmacro
%macro TAB_OP_MXU_S5_3 0
    S_STS_64            R204, 0x0610, R134, CTRL_RD(5, 1) ; c=647 (X_STS3)
%endmacro
%macro TAB_OP_MXU_S5_5 0
    S_SHF_R_U32_2R      R233, RZ, 15, R139, CTRL_ALU(1) ; c=651 (M1B0_S0)
%endmacro
%macro TAB_OP_MXU_S5_6 0
    S_SHF_R_U32_2R      R234, RZ, 21, R139, CTRL_ALU(1) ; c=653 (M1B0_S1)
%endmacro
%macro TAB_OP_MXU_S5_7 0
    S_SHF_R_U32_2R      R235, RZ, 27, R139, CTRL_ALU(1) ; c=655 (M1B0_S2)
%endmacro
%macro TAB_OP_MXU_S5_9 0
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=659 (M1B0_L0)
%endmacro
%macro TAB_OP_MXU_S5_10 0
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=661 (M1B0_L1)
%endmacro
%macro TAB_OP_MXU_S5_11 0
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=663 (M1B0_L2)
%endmacro
%macro TAB_OP_MXU_S5_13 0
    S_FFMA_R            R233, R233, R200, R201, CTRL_ALU(1) ; c=667 (M1B0_M0)
%endmacro
%macro TAB_OP_MXU_S5_14 0
    S_FFMA_R            R234, R234, R200, R201, CTRL_ALU(1) ; c=669 (M1B0_M1)
%endmacro
%macro TAB_OP_MXU_S5_15 0
    S_FFMA_R            R235, R235, R200, R201, CTRL_ALU(1) ; c=671 (M1B0_M2)
%endmacro
%macro TAB_OP_MXU_S5_17 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1), PRED_NP4 ; c=675 (M1B0_C0)
%endmacro
%macro TAB_OP_MXU_S5_18 0
    S_SHF_R_U32_I       R236, R139, 1, CTRL_ALU(1) ; c=677 (M1B0_S3)
%endmacro
%macro TAB_OP_MXU_S5_19 0
    S_IMAD_WIDE_U32_I   R192, R210, 64, R192, CTRL_ALU(1) ; c=679 (X_ADV0)
%endmacro
%macro TAB_OP_MXU_S5_20 0
    S_IMAD_WIDE_U32_I   R194, R210, 64, R194, CTRL_ALU(1) ; c=681 (X_ADV1)
%endmacro
%macro TAB_OP_MXU_S5_21 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(3, 1), PRED_NP4 ; c=683 (M1B0_C1)
%endmacro
%macro TAB_OP_MXU_S5_22 0
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=685 (M1B0_L3)
%endmacro
%macro TAB_OP_MXU_S5_23 0
    S_SHF_R_U32_I       R237, R139, 7, CTRL_ALU(1) ; c=687 (M1B1_S0)
%endmacro
%macro TAB_OP_MXU_S5_24 0
    S_SHF_R_U32_2R      R238, RZ, 15, R140, CTRL_ALU(1) ; c=689 (M1B1_S1)
%endmacro
%macro TAB_OP_MXU_S5_25 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1), PRED_NP4 ; c=691 (M1B0_C2)
%endmacro
%macro TAB_OP_MXU_S5_26 0
    S_FFMA_R            R236, R236, R200, R201, CTRL_ALU(1) ; c=693 (M1B0_M3)
%endmacro
%macro TAB_OP_MXU_S5_27 0
    S_LOP3_3I           R237, R237, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=695 (M1B1_L0)
%endmacro
%macro TAB_OP_MXU_S5_28 0
    S_LOP3_3I           R238, R238, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=697 (M1B1_L1)
%endmacro
%macro TAB_OP_MXU_S5_29 0
    S_PRMT_I            R152, R233, 0x5410, R234, CTRL_WAIT(10, 1), PRED_NP4 ; c=699 (M1B0_P0)
%endmacro
%macro TAB_OP_MXU_S5_30 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1), PRED_NP4 ; c=701 (M1B0_C3)
%endmacro
%macro TAB_OP_MXU_S5_31 0
    S_FFMA_R            R237, R237, R200, R201, CTRL_ALU(1) ; c=703 (M1B1_M0)
%endmacro
%macro TAB_OP_MXU_S5_32 0
    S_FFMA_R            R238, R238, R200, R201, CTRL_ALU(1) ; c=705 (M1B1_M1)
%endmacro
%macro TAB_OP_MXU_S5_33 0
    S_SHF_R_U32_2R      R239, RZ, 21, R140, CTRL_ALU(1) ; c=707 (M1B1_S2)
%endmacro
%macro TAB_OP_MXU_S5_34 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(3, 1), PRED_NP4 ; c=709 (M1B1_C0)
%endmacro
%macro TAB_OP_MXU_S5_35 0
    S_SHF_R_U32_2R      R240, RZ, 27, R140, CTRL_ALU(1) ; c=711 (M1B1_S3)
%endmacro
%macro TAB_OP_MXU_S5_36 0
    S_LOP3_3I           R239, R239, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=713 (M1B1_L2)
%endmacro
%macro TAB_OP_MXU_S5_38 0
    S_PRMT_I            R153, R235, 0x5410, R236, CTRL_WAIT(18, 1), PRED_NP4 ; c=717 (M1B0_P1)
%endmacro
%macro TAB_OP_MXU_S5_39 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1), PRED_NP4 ; c=719 (M1B1_C1)
%endmacro
%macro TAB_OP_MXU_S5_40 0
    S_FFMA_R            R239, R239, R200, R201, CTRL_ALU(1) ; c=721 (M1B1_M2)
%endmacro
%macro TAB_OP_MXU_S5_41 0
    S_LOP3_3I           R240, R240, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=723 (M1B1_L3)
%endmacro
%macro TAB_OP_MXU_S5_42 0
    S_STS_64            R205, 0x0200, R152, CTRL_RD(5, 1) ; c=725 (M1B0_STS)
%endmacro
%macro TAB_OP_MXU_S5_43 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1), PRED_NP4 ; c=727 (M1B1_C2)
%endmacro
%macro TAB_OP_MXU_S5_44 0
    S_FFMA_R            R240, R240, R200, R201, CTRL_ALU(1) ; c=729 (M1B1_M3)
%endmacro
%macro TAB_OP_MXU_S5_47 0
    S_PRMT_I            R154, R237, 0x5410, R238, CTRL_WAIT(10, 1), PRED_NP4 ; c=735 (M1B1_P0)
%endmacro
%macro TAB_OP_MXU_S5_48 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1), PRED_NP4 ; c=737 (M1B1_C3)
%endmacro
%macro TAB_OP_MXU_S5_56 0
    S_PRMT_I            R155, R239, 0x5410, R240, CTRL_WAIT(18, 1), PRED_NP4 ; c=753 (M1B1_P1)
%endmacro
%macro TAB_OP_MXU_S5_51 0
    S_IMAD_WIDE_U32_I   R246, R210, 64,   R246, CTRL_ALU(1), PRED_P4 ; F16 Wm1 += 64 (post bar 0!)
%endmacro
%macro TAB_OP_MXU_S5_60 0
    S_STS_64            R205, 0x0a10, R154, CTRL_RD(5, 1) ; c=761 (M1B1_STS)
%endmacro
%macro TAB_OP_MXU_S6_0 0
    S_SHF_R_U32_I       R233, R140, 1, CTRL_ALU(1) ; c=769 (M1B2_S0)
%endmacro
%macro TAB_OP_MXU_S6_1 0
    S_SHF_R_U32_I       R234, R140, 7, CTRL_ALU(1) ; c=771 (M1B2_S1)
%endmacro
%macro TAB_OP_MXU_S6_2 0
    S_SHF_R_U32_2R      R235, RZ, 15, R141, CTRL_ALU(1) ; c=773 (M1B2_S2)
%endmacro
%macro TAB_OP_MXU_S6_3 0
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=775 (M1B2_L0)
%endmacro
%macro TAB_OP_MXU_S6_5 0
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=779 (M1B2_L1)
%endmacro
%macro TAB_OP_MXU_S6_6 0
    S_FFMA_R            R233, R233, R200, R201, CTRL_ALU(1) ; c=781 (M1B2_M0)
%endmacro
%macro TAB_OP_MXU_S6_7 0
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=783 (M1B2_L2)
%endmacro
%macro TAB_OP_MXU_S6_9 0
    S_F2F_F16_F32       R233, R233, CTRL_WR(1, 1), PRED_NP4 ; c=787 (M1B2_C0)
%endmacro
%macro TAB_OP_MXU_S6_10 0
    S_FFMA_R            R234, R234, R200, R201, CTRL_ALU(1) ; c=789 (M1B2_M1)
%endmacro
%macro TAB_OP_MXU_S6_11 0
    S_FFMA_R            R235, R235, R200, R201, CTRL_ALU(1) ; c=791 (M1B2_M2)
%endmacro
%macro TAB_OP_MXU_S6_13 0
    S_F2F_F16_F32       R234, R234, CTRL_WR(2, 1), PRED_NP4 ; c=795 (M1B2_C1)
%endmacro
%macro TAB_OP_MXU_S6_14 0
    S_SHF_R_U32_2R      R236, RZ, 21, R141, CTRL_ALU(1) ; c=797 (M1B2_S3)
%endmacro
%macro TAB_OP_MXU_S6_15 0
    S_SHF_R_U32_2R      R237, RZ, 27, R141, CTRL_ALU(1) ; c=799 (M1B3_S0)
%endmacro
%macro TAB_OP_MXU_S6_17 0
    S_F2F_F16_F32       R235, R235, CTRL_WR(4, 1), PRED_NP4 ; c=803 (M1B2_C2)
%endmacro
%macro TAB_OP_MXU_S6_18 0
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=805 (M1B2_L3)
%endmacro
%macro TAB_OP_MXU_S6_19 0
    S_LOP3_3I           R237, R237, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=807 (M1B3_L0)
%endmacro
%macro TAB_OP_MXU_S6_20 0
    S_SHF_R_U32_I       R238, R141, 1, CTRL_ALU(1) ; c=809 (M1B3_S1)
%endmacro
%macro TAB_OP_MXU_S6_21 0
    S_PRMT_I            R156, R233, 0x5410, R234, CTRL_WAIT(6, 1), PRED_NP4 ; c=811 (M1B2_P0)
%endmacro
%macro TAB_OP_MXU_S6_22 0
    S_FFMA_R            R236, R236, R200, R201, CTRL_ALU(1) ; c=813 (M1B2_M3)
%endmacro
%macro TAB_OP_MXU_S6_23 0
    S_FFMA_R            R237, R237, R200, R201, CTRL_ALU(1) ; c=815 (M1B3_M0)
%endmacro
%macro TAB_OP_MXU_S6_24 0
    S_LOP3_3I           R238, R238, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=817 (M1B3_L1)
%endmacro
%macro TAB_OP_MXU_S6_25 0
    S_F2F_F16_F32       R236, R236, CTRL_WR(1, 1), PRED_NP4 ; c=819 (M1B2_C3)
%endmacro
%macro TAB_OP_MXU_S6_26 0
    S_SHF_R_U32_I       R239, R141, 7, CTRL_ALU(1) ; c=821 (M1B3_S2)
%endmacro
%macro TAB_OP_MXU_S6_27 0
    S_FFMA_R            R238, R238, R200, R201, CTRL_ALU(1) ; c=823 (M1B3_M1)
%endmacro
%macro TAB_OP_MXU_S6_28 0
    S_SHF_R_U32_I       R240, R141, 9, CTRL_ALU(1) ; c=825 (M1B3_S3)
%endmacro
%macro TAB_OP_MXU_S6_29 0
    S_F2F_F16_F32       R237, R237, CTRL_WR(2, 1), PRED_NP4 ; c=827 (M1B3_C0)
%endmacro
%macro TAB_OP_MXU_S6_30 0
    S_LOP3_3I           R239, R239, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1) ; c=829 (M1B3_L2)
%endmacro
%macro TAB_OP_MXU_S6_31 0
    S_LOP3_3I           R240, R240, 0x00600000, R203, LOP3_AB_OR_C, CTRL_ALU(1) ; c=831 (M1B3_L3)
%endmacro
%macro TAB_OP_MXU_S6_33 0
    S_PRMT_I            R157, R235, 0x5410, R236, CTRL_WAIT(18, 1), PRED_NP4 ; c=835 (M1B2_P1)
%endmacro
%macro TAB_OP_MXU_S6_34 0
    S_F2F_F16_F32       R238, R238, CTRL_WR(1, 1), PRED_NP4 ; c=837 (M1B3_C1)
%endmacro
%macro TAB_OP_MXU_S6_35 0
    S_FFMA_R            R239, R239, R200, R201, CTRL_ALU(1) ; c=839 (M1B3_M2)
%endmacro
%macro TAB_OP_MXU_S6_36 0
    S_FFMA_R            R240, R240, R200, R201, CTRL_ALU(1) ; c=841 (M1B3_M3)
%endmacro
%macro TAB_OP_MXU_S6_37 0
    S_STS_64            R205, 0x1220, R156, CTRL_RD(5, 1) ; c=843 (M1B2_STS)
%endmacro
%macro TAB_OP_MXU_S6_38 0
    S_F2F_F16_F32       R239, R239, CTRL_WR(4, 1), PRED_NP4 ; c=845 (M1B3_C2)
%endmacro
%macro TAB_OP_MXU_S6_42 0
    S_PRMT_I            R158, R237, 0x5410, R238, CTRL_WAIT(6, 1), PRED_NP4 ; c=853 (M1B3_P0)
%endmacro
%macro TAB_OP_MXU_S6_43 0
    S_F2F_F16_F32       R240, R240, CTRL_WR(1, 1), PRED_NP4 ; c=855 (M1B3_C3)
%endmacro
%macro TAB_OP_MXU_S6_51 0
    S_PRMT_I            R159, R239, 0x5410, R240, CTRL_WAIT(18, 1), PRED_NP4 ; c=871 (M1B3_P1)
%endmacro
%macro TAB_OP_MXU_S6_55 0
    S_STS_64            R205, 0x1a30, R158, CTRL_RD(5, 1) ; c=879 (M1B3_STS)
%endmacro

; ============================================================================
; SECTION 3: DEDICATED NON-INTERLEAVED STAGE-0 PROLOGUES (PTXAS-STRICT!)
;   All cross-pipe stalls explicit:
;     INT32 -> FP32 >= 6c, FP32 -> XU >= 6c, PRMT/MOV -> STS.64 >= 8c!
;   F2F uses ONLY XU bars 0..3 (NEVER touches bar 5 = STS.64 rd=5!).
;   Row m0 writes R144..R151, Row m1 writes R152..R159 -> 0 m0->m1 bar5 stall!
; ============================================================================

; Helper: 4x FP32 FFMA + 4-wide F2F (bars 0..3) + 2x PRMT -> out_p0:out_p1 (>=8c before STS!)
%macro TAB_P0_FFMA4_PACK 8
    ; args: f0..f3 (%1..%4), sc (%5), bias (%6), out_p0 (%7), out_p1 (%8)
    S_FFMA_R            %1, %1, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %2, %2, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %3, %3, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %4, %4, %5, %6, CTRL_ALU(6)
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %7, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %8, %3, 0x5410, %4, CTRL_WAIT(12, 8)
%endmacro

; Non-interleaved Q5_K_4K_F32 row unpack (Wa, Wb, Wc, sc, bias -> out_base..out_base+7 + 4x STS.64)
; args: wa(%1), wb(%2), wc(%3), sc(%4), bias(%5), out_base(%6), sts_row_off(%7: 0x000 or 0x200)
%macro TAB_P0_UNPACK_Q5F32_ROW 7
    ; Batch 0 (q0..q3 -> R233..R236 -> out+0, out+1 -> STS +0x000)
    S_SHF_R_U32_2R      R233, RZ, 14, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 19, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 24, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R236, RZ, 29, %1, CTRL_ALU(6)
    S_LOP3_3I           R233, R233, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R236, R236, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(6)
    TAB_P0_FFMA4_PACK   R233, R234, R235, R236, %4, %5, (%6+0), (%6+1)
    S_STS_64            R205, (%7 + 0x0000), (%6+0), CTRL_RD(5, 1)

    ; Batch 1 (q4,q5 from Wa, q6,q7 from Wb -> out+2, out+3 -> STS +0x810)
    S_SHF_R_U32_I       R233, %1, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R234, %1, 7,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 14, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R236, RZ, 19, %2, CTRL_ALU(6)
    S_LOP3_3I           R233, R233, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R236, R236, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(6)
    TAB_P0_FFMA4_PACK   R233, R234, R235, R236, %4, %5, (%6+2), (%6+3)
    S_STS_64            R205, (%7 + 0x0810), (%6+2), CTRL_RD(5, 1)

    ; Batch 2 (q8..q11 from Wb -> out+4, out+5 -> STS +0x1020)
    S_SHF_R_U32_2R      R233, RZ, 24, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 29, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, %2, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R236, %2, 7,  CTRL_ALU(6)
    S_LOP3_3I           R233, R233, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R236, R236, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(6)
    TAB_P0_FFMA4_PACK   R233, R234, R235, R236, %4, %5, (%6+4), (%6+5)
    S_STS_64            R205, (%7 + 0x1020), (%6+4), CTRL_RD(5, 1)

    ; Batch 3 (q12..q15 from Wc -> out+6, out+7 -> STS +0x1830)
    S_SHF_R_U32_2R      R233, RZ, 17, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 22, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 27, %3, CTRL_ALU(6)
    S_LOP3_3I           R233, R233, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R236, %3,   0x007c0000, R213, LOP3_AB_OR_C, CTRL_ALU(6)
    TAB_P0_FFMA4_PACK   R233, R234, R235, R236, %4, %5, (%6+6), (%6+7)
    S_STS_64            R205, (%7 + 0x1830), (%6+6), CTRL_RD(5, 2)
%endmacro

; Non-interleaved Q6_K_4K_F32 row unpack (Wa, Wb, Wc, sc, bias -> out_base..out_base+7 + 4x STS.64)
; args: wa(%1), wb(%2), wc(%3), sc(%4), bias(%5), q15_reg(%6), out_base(%7), sts_row_off(%8)
%macro TAB_P0_UNPACK_Q6F32_ROW 8-9 0
%if %9 == 0
    S_FMUL_I            %5, %4, 0xbfc00000, CTRL_ALU(6)
%endif
    ; Batch 0 (q0..q3 from Wa) + q15 lo
    S_SHF_R_U32_2R      R233, RZ, 15, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 21, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 27, %1, CTRL_ALU(1)
    S_SHF_R_U32_I       R236, %1, 1,  CTRL_ALU(1)
    S_SHF_R_U32_I       %6,   %1, 13, CTRL_ALU(6)
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %6,   %6,   0x00060000, R213, LOP3_AB_OR_C, CTRL_ALU(6)
    TAB_P0_FFMA4_PACK   R233, R234, R235, R236, %4, %5, (%7+0), (%7+1)
    S_STS_64            R205, (%8 + 0x0000), (%7+0), CTRL_RD(5, 1)

    ; Batch 1 (q4 from Wa, q5..q7 from Wb) + q15 mid
    S_SHF_R_U32_I       R233, %1, 7,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 15, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 21, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R236, RZ, 27, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R241, %2, 11, CTRL_ALU(6)
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %6,   R241, 0x00180000, %6,   LOP3_AB_OR_C, CTRL_ALU(6)
    TAB_P0_FFMA4_PACK   R233, R234, R235, R236, %4, %5, (%7+2), (%7+3)
    S_STS_64            R205, (%8 + 0x0810), (%7+2), CTRL_RD(5, 1)

    ; Batch 2 (q8,q9 from Wb, q10,q11 from Wc)
    S_SHF_R_U32_I       R233, %2, 1,  CTRL_ALU(1)
    S_SHF_R_U32_I       R234, %2, 7,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 15, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R236, RZ, 21, %3, CTRL_ALU(6)
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R236, R236, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(6)
    TAB_P0_FFMA4_PACK   R233, R234, R235, R236, %4, %5, (%7+4), (%7+5)
    S_STS_64            R205, (%8 + 0x1020), (%7+4), CTRL_RD(5, 1)

    ; Batch 3 (q12..q14 from Wc, q15 hi from Wc[31:30] | q15_reg)
    S_SHF_R_U32_2R      R233, RZ, 27, %3, CTRL_ALU(1)
    S_SHF_R_U32_I       R234, %3, 1,  CTRL_ALU(1)
    S_SHF_R_U32_I       R235, %3, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       R236, %3, 9,  CTRL_ALU(6)
    S_LOP3_3I           R233, R233, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007e0000, R213, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R236, R236, 0x00600000, %6,   LOP3_AB_OR_C, CTRL_ALU(6)
    TAB_P0_FFMA4_PACK   R233, R234, R235, R236, %4, %5, (%7+6), (%7+7)
    S_STS_64            R205, (%8 + 0x1830), (%7+6), CTRL_RD(5, 2)
%endmacro

; Complete Stage-0 Prologue Body (LDG + ptr step + X zero/STS + W unpack/STS)
; Stops right BEFORE S_BAR_SYNC_DEFER (so Mixed Dual can converge at shared .mx_p0_join!)
; args: fmt_id (0 = Q5F32, 1 = Q6F32, 2 = F16_HALF)
%macro TAB_PROLOGUE_STAGE0_BODY 1
    S_LDG_E_128_CONST_GPU R128, R192, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128_CONST_GPU R132, R194, 0,  CTRL_WR(0, 1), PRED_P1
%if %1 == 2
    S_LDG_E_128_CONST_GPU R144, R196, 0,  CTRL_WR(1, 1)
    S_LDG_E_128_CONST_GPU R148, R196, 16, CTRL_WR(1, 1)
    S_LDG_E_128_CONST_GPU R152, R246, 0,  CTRL_WR(1, 1)
    S_LDG_E_128_CONST_GPU R156, R246, 16, CTRL_WR(1, 2)
%else
    S_LDG_E_128_CONST_GPU R136, R196, 0,  CTRL_WR(1, 1)
    S_LDG_E_128_CONST_GPU R140, R196, 16, CTRL_WR(1, 2)
%endif

    ; Wait BOTH bar 0 (X) and bar 1 (W) before stepping pointers -> 0 MIO addr WAR!
    S_IMAD_WIDE_U32_I   R192, R210, 64,   R192, CTRL_WAIT(3, 1)
    S_IMAD_WIDE_U32_I   R194, R210, 64,   R194, CTRL_ALU(1)
%if %1 == 2
    S_IMAD_WIDE_U32_I   R196, R210, 64,   R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R246, R210, 64,   R246, CTRL_ALU(1)
%else
    S_IMAD_WIDE_U32_I   R196, R210, 4096, R196, CTRL_ALU(1)
%endif

    S_BRA               %%p0_noz, PRED_P6, CTRL_ALU(5)
    S_MOV_I             R128, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R129, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R130, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R131, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R132, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R133, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R134, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R135, 0, CTRL_ALU(8), PRED_NP1
%%p0_noz:
    S_STS_64            R204, 0x0000, R128, CTRL_RD(5, 1)
    S_STS_64            R204, 0x0410, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x0200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0x0610, R134, CTRL_RD(5, 2)

%if %1 == 0
    S_SHFL_BFLY         R202, R142, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R203, R143, 1, CTRL_WR(1, 2)
    S_SEL_R             R198, R142, R202, P5, CTRL_WAIT(3, 1)
    S_SEL_R             R199, R143, R203, P5, CTRL_ALU(1)
    S_SEL_R             R200, R202, R142, P5, CTRL_ALU(1)
    S_SEL_R             R201, R203, R143, P5, CTRL_ALU(6)
    TAB_P0_UNPACK_Q5F32_ROW R136, R137, R138, R198, R199, 144, 0x0000
    TAB_P0_UNPACK_Q5F32_ROW R139, R140, R141, R200, R201, 152, 0x0200
%elif %1 == 3
    ; Q5K_Q6FMT Stage-0: SHFL+SEL -> (R198,R199,R200,R201), then Q6-layout unpack (skip_fmul=1)!
    S_SHFL_BFLY         R202, R142, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R203, R143, 1, CTRL_WR(1, 2)
    S_SEL_R             R198, R142, R202, P5, CTRL_WAIT(3, 1)
    S_SEL_R             R199, R143, R203, P5, CTRL_ALU(1)
    S_SEL_R             R200, R202, R142, P5, CTRL_ALU(1)
    S_SEL_R             R201, R203, R143, P5, CTRL_ALU(6)
    TAB_P0_UNPACK_Q6F32_ROW R136, R137, R138, R198, R199, R202, 144, 0x0000, 1
    TAB_P0_UNPACK_Q6F32_ROW R139, R140, R141, R200, R201, R203, 152, 0x0200, 1
%elif %1 == 1
    TAB_P0_UNPACK_Q6F32_ROW R136, R137, R138, R142, R199, R202, 144, 0x0000
    TAB_P0_UNPACK_Q6F32_ROW R139, R140, R141, R143, R201, R203, 152, 0x0200
%else
    ; F16 half Stage-0: R144..R159 loaded! Zero R136..R143 for clean dummy ALU in unified loop!
    S_STS_64            R205, 0x0000, R144, CTRL_RD(5, 1)
    S_STS_64            R205, 0x0810, R146, CTRL_RD(5, 1)
    S_STS_64            R205, 0x1020, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0x1830, R150, CTRL_RD(5, 1)
    S_STS_64            R205, 0x0200, R152, CTRL_RD(5, 1)
    S_STS_64            R205, 0x0a10, R154, CTRL_RD(5, 1)
    S_STS_64            R205, 0x1220, R156, CTRL_RD(5, 1)
    S_STS_64            R205, 0x1a30, R158, CTRL_RD(5, 2)
    S_MOV_I             R136, 0, CTRL_ALU(1)
    S_MOV_I             R137, 0, CTRL_ALU(1)
    S_MOV_I             R138, 0, CTRL_ALU(1)
    S_MOV_I             R139, 0, CTRL_ALU(1)
    S_MOV_I             R140, 0, CTRL_ALU(1)
    S_MOV_I             R141, 0, CTRL_ALU(1)
    S_MOV_I             R142, 0, CTRL_ALU(1)
    S_MOV_I             R143, 0, CTRL_ALU(1)
%endif
%endmacro

; ============================================================================
; SECTION 4: INTERLEAVED 8-WARP 128x256 / DUAL-128x128 K-LOOP MACROS
; ============================================================================

; Emit 1 HMMA 4-step subtile with exact 2c HMMA cadence + optional interleaved
; aux ops in slots (4*sub+0 .. 4*sub+3).
; args: acc(%1), ax(%2), bw(%3), c0(%4), c3(%5), fmt_tag(%6), slice_id(%7), sub(%8),
;       fixed_k0(%9: 0=none, 1=LDS, 2=W_LDG0, 3=X_LDG0, 4=X_LDG1),
;       a1(%10), a2(%11), a3(%12), a4(%13)
%macro TAB_HMMA4_SUB 13
    %assign _s0 ((%8) * 4 + 0)
    %assign _s1 ((%8) * 4 + 1)
    %assign _s2 ((%8) * 4 + 2)
    %assign _s3 ((%8) * 4 + 3)

    ; --- STEP 0 (+ optional slot _s0) ---
    %if (%9) != 0
        S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), (((%4) & ~0x00001e0000000000) | (1 << 41) | CTRL_REUSE_AB)
        %if (%9) == 1
            S_LDS_128               %10, %11, %12, %13
        %elif (%9) == 2
          %ifidn %6, MXU
            S_LDG_E_128_CONST_GPU   R136, R196, 0, CTRL_WR(1, 1), PRED_NP4
          %else
            S_LDG_E_128_CONST_GPU   R136, R196, 0, CTRL_WR(1, 1)
          %endif
        %elif (%9) == 3
            S_LDG_E_128_CONST_GPU   R128, R192, 0, CTRL_WR(0, 1), PRED_P0
        %elif (%9) == 4
            S_LDG_E_128_CONST_GPU   R132, R194, 0, CTRL_WR(0, 1), PRED_P1
        %endif
    %elifmacro TAB_OP_%6_S%7_%[_s0] 0
        S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), (((%4) & ~0x00001e0000000000) | (1 << 41) | CTRL_REUSE_AB)
        TAB_OP_%6_S%7_%[_s0]
    %else
        S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    %endif

    ; --- STEP 1 (+ optional slot _s1) ---
    %ifmacro TAB_OP_%6_S%7_%[_s1] 0
        S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(1) | CTRL_REUSE_AB)
        TAB_OP_%6_S%7_%[_s1]
    %else
        S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    %endif

    ; --- STEP 2 (+ optional slot _s2) ---
    %if (%9) == 2
        S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(1) | CTRL_REUSE_AB)
      %ifidn %6, MXU
        S_LDG_E_128_CONST_GPU   R140, R196, 16, CTRL_WR(1, 1), PRED_NP4
      %else
        S_LDG_E_128_CONST_GPU   R140, R196, 16, CTRL_WR(1, 1)
      %endif
    %elifmacro TAB_OP_%6_S%7_%[_s2] 0
        S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(1) | CTRL_REUSE_AB)
        TAB_OP_%6_S%7_%[_s2]
    %else
        S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    %endif

    ; --- STEP 3 (+ optional slot _s3) ---
    %ifmacro TAB_OP_%6_S%7_%[_s3] 0
        S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (((%5) & ~0x00001e0000000000) | (1 << 41))
        TAB_OP_%6_S%7_%[_s3]
    %else
        S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
    %endif
%endmacro

; Fused K=4 Slice (Slices 0, 2, 3, 4, 5, 6 for Q5F32 / Q6F32)
; args: cur_a(%1), cur_b(%2), wait_mask(%3), nxt_a(%4), nxt_b(%5), lds_bar(%6),
;       off_a(%7), off_b(%8), b1_off(%9), fmt_tag(%10), slice_id(%11)
%macro TAB_SLICE_K4_FUSED 11
    %assign _a0 (%1 + 0)
    %assign _a1 (%1 + 2)
    %assign _a2 (%1 + 4)
    %assign _a3 (%1 + 6)
    %assign _b0 (%2 + 0)
    %assign _b1 (%2 + 2)
    %assign _b2 (%2 + 4)
    %assign _b3 (%2 + 6)

    ; (0): acc=0, A0 x B0 (Slice 0 issues 2x W LDG -> bar 1!)
%if %11 == 0
    TAB_HMMA4_SUB 0, _a0, _b0, CTRL_WAIT(%3, 2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 0, 2, 0, 0, 0, 0
%else
    TAB_HMMA4_SUB 0, _a0, _b0, CTRL_WAIT(%3, 2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 0, 0, 0, 0, 0, 0
%endif
    ; (1..4): 4x LDS.128 prefetch next slice (slots 4, 8, 12, 16)
    TAB_HMMA4_SUB 8,  _a1, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 1, 1, (%4 + 0), R206, (%7 + 0x000), CTRL_WR_WAIT(%6, 16, 1)
    TAB_HMMA4_SUB 16, _a2, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 2, 1, (%4 + 4), R206, (%7 + 0x100), CTRL_WR(%6, 1)
    TAB_HMMA4_SUB 24, _a3, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), %10, %11, 3, 1, (%5 + 0), R207, (%8 + 0x000), CTRL_WR(%6, 1)
    TAB_HMMA4_SUB 56, _a3, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 4, 1, (%5 + 4), R207, (%8 + %9),    CTRL_WR(%6, 1)
    ; (5): acc=48, A2 x B1
    TAB_HMMA4_SUB 48, _a2, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 5, 0, 0, 0, 0, 0
    ; (6..7): Slice 0 issues X0, X1 LDG -> bar 0!
%if %11 == 0
    TAB_HMMA4_SUB 40, _a1, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 6, 3, 0, 0, 0, 0
    TAB_HMMA4_SUB 32, _a0, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), %10, %11, 7, 4, 0, 0, 0, 0
%else
    TAB_HMMA4_SUB 40, _a1, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 6, 0, 0, 0, 0, 0
    TAB_HMMA4_SUB 32, _a0, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), %10, %11, 7, 0, 0, 0, 0, 0
%endif
    ; (8..14)
    TAB_HMMA4_SUB 64,  _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 8,  0, 0, 0, 0, 0
    TAB_HMMA4_SUB 72,  _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 9,  0, 0, 0, 0, 0
    TAB_HMMA4_SUB 80,  _a2, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 10, 0, 0, 0, 0, 0
    TAB_HMMA4_SUB 88,  _a3, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), %10, %11, 11, 0, 0, 0, 0, 0
    TAB_HMMA4_SUB 120, _a3, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 12, 0, 0, 0, 0, 0
    TAB_HMMA4_SUB 112, _a2, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 13, 0, 0, 0, 0, 0
    TAB_HMMA4_SUB 104, _a1, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), %10, %11, 14, 0, 0, 0, 0, 0
    ; (15): last HMMA of slice: rd=4 + !Y=0 yield (slot 63 reserved!)
    TAB_HMMA4_SUB 96,  _a0, _b3, CTRL_ALU(2), SASS_CTRL(2, 0, 7, 4, 0),     %10, %11, 15, 0, 0, 0, 0, 0
%endmacro

; F16-Half K=4 Slice for Mixed Dual-GEMM (Warps with my_qt == 0: 2 W ptrs R196/R198!)
; aux_mode: 1 = Slice 0 (X0,X1,Wm0_0,Wm0_1), 2 = Slice 1 (Wm1_0,Wm1_1), 5 = Slice 5 (STS X+W + ptr steps)
%macro TAB_SLICE_K4_F16_HALF 11
    %assign _a0 (%1 + 0)
    %assign _a1 (%1 + 2)
    %assign _a2 (%1 + 4)
    %assign _a3 (%1 + 6)
    %assign _b0 (%2 + 0)
    %assign _b1 (%2 + 2)
    %assign _b2 (%2 + 4)
    %assign _b3 (%2 + 6)

    TB_HMMA_4STEP     0,  _a0, _b0, CTRL_WAIT(%3, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    TB_HMMA_4STEP_OP1 8,  _a1, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 1, (%4 + 0), R206, (%7 + 0x000), CTRL_WR_WAIT(%6, 16, 1), PRED_PT
    TB_HMMA_4STEP_OP1 16, _a2, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 1, (%4 + 4), R206, (%7 + 0x100), CTRL_WR(%6, 1), PRED_PT
    TB_HMMA_4STEP_OP1 24, _a3, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 1, (%5 + 0), R207, (%8 + 0x000), CTRL_WR(%6, 1), PRED_PT
    TB_HMMA_4STEP_OP1 56, _a3, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 1, (%5 + 4), R207, (%8 + %9),    CTRL_WR(%6, 1), PRED_PT

%if %10 == 5
    TB_HMMA_4STEP_OP2 48, _a2, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R204, 0x0000, R128, CTRL_RD_WAIT(5, 1, 1), PRED_PT, \
        3, R204, 0x0410, R130, CTRL_RD(5, 1), PRED_PT
    TB_HMMA_4STEP_OP2 40, _a1, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R204, 0x0200, R132, CTRL_RD(5, 1), PRED_PT, \
        3, R204, 0x0610, R134, CTRL_RD(5, 1), PRED_PT
    TB_HMMA_4STEP_OP2 32, _a0, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), \
        4, R192, 0, 0, CTRL_ALU(1), PRED_PT, \
        4, R194, 0, 0, CTRL_ALU(1), PRED_PT
    TB_HMMA_4STEP_OP2 64, _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R205, 0x0000, R136, CTRL_RD_WAIT(5, 2, 1), PRED_PT, \
        3, R205, 0x0810, R138, CTRL_RD(5, 1), PRED_PT
    TB_HMMA_4STEP_OP2 72, _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R205, 0x1020, R140, CTRL_RD(5, 1), PRED_PT, \
        3, R205, 0x1830, R142, CTRL_RD(5, 1), PRED_PT
    TB_HMMA_4STEP_OP2 80, _a2, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R205, 0x0200, R144, CTRL_RD(5, 1), PRED_PT, \
        3, R205, 0x0a10, R146, CTRL_RD(5, 1), PRED_PT
    TB_HMMA_4STEP_OP2 88, _a3, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), \
        3, R205, 0x1220, R148, CTRL_RD(5, 1), PRED_PT, \
        3, R205, 0x1a30, R150, CTRL_RD(5, 1), PRED_PT
    TB_HMMA_4STEP_OP2 120, _a3, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        4, R196, 0, 0, CTRL_ALU(1), PRED_PT, \
        4, R198, 0, 0, CTRL_ALU(1), PRED_PT
%elif %10 == 1
    TB_HMMA_4STEP     48, _a2, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
    TB_HMMA_4STEP_OP1 40, _a1, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 2, R128, R192, 0,  CTRL_WR(0, 1), PRED_P0
    TB_HMMA_4STEP_OP1 32, _a0, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), 2, R132, R194, 0,  CTRL_WR(0, 1), PRED_P1
    TB_HMMA_4STEP_OP1 64, _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 2, R136, R196, 0,  CTRL_WR(1, 1), PRED_PT
    TB_HMMA_4STEP_OP1 72, _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 2, R140, R196, 16, CTRL_WR(1, 1), PRED_PT
    TB_HMMA_4STEP     80, _a2, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
    TB_HMMA_4STEP     88, _a3, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
    TB_HMMA_4STEP     120, _a3, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%elif %10 == 2
    TB_HMMA_4STEP     48, _a2, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
    TB_HMMA_4STEP     40, _a1, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
    TB_HMMA_4STEP     32, _a0, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
    TB_HMMA_4STEP_OP1 64, _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 2, R144, R198, 0,  CTRL_WR(1, 1), PRED_PT
    TB_HMMA_4STEP_OP1 72, _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), 2, R148, R198, 16, CTRL_WR(1, 1), PRED_PT
    TB_HMMA_4STEP     80, _a2, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
    TB_HMMA_4STEP     88, _a3, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
    TB_HMMA_4STEP     120, _a3, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif
    TB_HMMA_4STEP     112, _a2, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
    TB_HMMA_4STEP     104, _a1, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
    TB_HMMA_4STEP     96,  _a0, _b3, CTRL_ALU(2), SASS_CTRL(2, 0, 7, 4, 0)
%endmacro

; Shared Final K=32 Tail Stage (100% identical across F16, Q5K, Q6K -> reused by all!)
%macro TAB_EMIT_TAIL 1
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x0410, 0x0810, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x0820, 0x1020, %1, 0, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x0c30, 0x1830, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x1040, 0x2040, %1, 0, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x1450, 0x2850, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x1860, 0x3060, %1, 0, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x1c70, 0x3870, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 0, 160, 168, 2, 0x0000, 0x0000, %1, 0, 1

    ; Drain all barriers + >=24c tensor-latency pad + CTA sync before epilogue SMEM reuse!
    S_NOP               CTRL_WAIT_YLD(63, 12)
    S_NOP               CTRL_YLD(12)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; Hot Fused K=32 Loop Body (722 insts Q5F32 / 728 insts Q6F32 < 768 Volta L0 I-Cache!)
; args: b1_off(%1), fmt_tag(%2), lp_lbl(%3), zero_x_lbl(%4), s5_lbl(%5)
%macro TAB_EMIT_FUSED_LP 5
%3:
    TAB_SLICE_K4_FUSED 160, 168, 4, 176, 184, 3, 0x0410, 0x0810, %1, %2, 0
    TB_SLICE_K4        176, 184, 8, 1, 160, 168, 2, 0x0820, 0x1020, %1, 0, 0
    TAB_SLICE_K4_FUSED 160, 168, 4, 176, 184, 3, 0x0c30, 0x1830, %1, %2, 2
    TAB_SLICE_K4_FUSED 176, 184, 8, 160, 168, 2, 0x1040, 0x2040, %1, %2, 3
    TAB_SLICE_K4_FUSED 160, 168, 4, 176, 184, 3, 0x1450, 0x2850, %1, %2, 4
    S_BRA              %4, PRED_NP6, CTRL_ALU(5)
%5:
    TAB_SLICE_K4_FUSED 176, 184, 8, 160, 168, 2, 0x1860, 0x3060, %1, %2, 5
    TAB_SLICE_K4_FUSED 160, 168, 4, 176, 184, 3, 0x1c70, 0x3870, %1, %2, 6
    TB_SLICE_K4        176, 184, 8, 0, 160, 168, 2, 0x0000, 0x0000, %1, 7, 0
    S_BRA              %3, PRED_P3, CTRL_ALU(5)
%endmacro

; Out-of-Line !P6 Tail-B X-Zeroing Block (saves 9 insts inside L0 I-Cache K-loop!)
; args: zero_x_lbl(%1), s5_return_lbl(%2)
%macro TAB_EMIT_OOL_ZERO_X 2
%1:
    S_NOP               CTRL_WAIT(1, 1)
    S_MOV_I             R128, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R129, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R130, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R131, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R132, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R133, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R134, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R135, 0, CTRL_ALU(8), PRED_NP1
    S_BRA               %2, PRED_PT, CTRL_ALU(5)
%endmacro

; Full Prologue + Fused K-Loop + Tail for Homogeneous Kernels (DP, HSK, Dual Homog)
; args: b1_off(%1), fmt_tag(%2), fmt_id(%3), lbl_pfx(%4)
%macro TAB_RUN_FUSED_KLOOP 4
    TAB_PROLOGUE_STAGE0_BODY %3
    S_BAR_SYNC_DEFER    CTRL_WAIT(32, 6)

    ; Flip STS pointers to Stage 1 (+0x6100) while LDS stays at Stage 0
    S_IADD3_R           R204, R204, R208, RZ, CTRL_ALU(1)
    S_IADD3_R           R205, R205, R208, RZ, CTRL_ALU(1)
    S_LOP3_I            R208, R208, TB_STAGE_NEG_XOR, LOP3_XOR, CTRL_ALU(1)

    ; Prefetch Slice 0 (even) from Stage 0 -> bar 2
    S_LDS_128           R160, R206, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R164, R206, 0x100, CTRL_WR(2, 1)
    S_LDS_128           R168, R207, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R172, R207, %1,    CTRL_WR(2, 2)

    S_ISETP_U32_R       CMP_LT, P3, R212, R211, CTRL_YLD(13)
    S_BRA               .%4_tail, PRED_NP3, CTRL_ALU(5)

    TAB_EMIT_FUSED_LP   %1, %2, .%4_lp, .%4_zero_x, .%4_s5

.%4_tail:
    TAB_EMIT_TAIL       %1
%endmacro

; ============================================================================
; SECTION 5: KERNELS 1 & 2 - SINGLE 128x256 8-WARP DP FUSED GEMM (Q5_K / Q6_K)
;   Targets: ffn_down, gdn_qkv, gdn_out, att_o (M % 256 == 0, K % 32 == 0)
;   100% drop-in ABI compatible with k_gemm_f16_128x256_8w_sm70 AND Track A
;   k_gemm_q{5,6}k_4k_f32_128x128_4w_sm70 (supports out_flag = 0, 1, 2!).
;   grid = (ceil(B/128), M/256, 1) [swizzle_xy=1], block=256, regs=255, smem=0xC400
; ============================================================================
; args: sym_name(%1), fmt_tag(%2), fmt_id(%3: 0=Q5F32, 1=Q6F32)
%macro TAB_DEFINE_DP_128x256 3
align 256
%1:
    S_S2R               R232, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R225, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R226, SR_CTAID_Y, CTRL_WR(2, 1)

    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, TB_F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_C0            R244, 0x178, CTRL_ALU(1)                    ; state_va
    S_MOV_C0            R245, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R246, 0x184, CTRL_ALU(1)                    ; K
    S_MOV_C0            R247, 0x188, CTRL_ALU(1)                    ; X_row_stride (= K*2)
    S_MOV_C0            R248, 0x194, CTRL_ALU(6)                    ; swizzle_xy
    S_LDG_E             R220, R244, 16, CTRL_WR(4, 1)               ; batch_B (bar 4)
    S_MOV_I             R210, 1, CTRL_ALU(1)
    S_MOV_I             R213, F32_ONE, CTRL_ALU(1)                  ; 1.0f constant!
    S_ISETP_U32_I       CMP_NE, P2, R248, 0, CTRL_YLD(13)

    S_MOV_R             R248, R225, CTRL_WAIT(7, 6)
    S_SEL_R             R225, R226, R248, P2, CTRL_ALU(1)           ; bm_256
    S_SEL_R             R226, R248, R226, P2, CTRL_ALU(6)           ; bn

    TAB_PRECOMP_SMEM_OFFS 0

    S_MOV_R             R204, R214, CTRL_ALU(1)
    S_MOV_R             R205, R215, CTRL_ALU(1)
    S_MOV_R             R206, R216, CTRL_ALU(1)
    S_MOV_R             R207, R217, CTRL_ALU(1)
    S_MOV_I             R208, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R209, TB_STAGE_STRIDE, CTRL_ALU(1)

    ; X row indices & bounds predicates P0, P1, P6
    S_IMAD_I            R233, R226, 128, R218, CTRL_ALU(1)          ; n0
    S_IADD3_I           R238, R226, 1, RZ, CTRL_ALU(6)
    S_IADD3_I           R239, R233, 64, RZ, CTRL_ALU(1)             ; n1 = n0 + 64
    S_SHL_I             R238, R238, 7, CTRL_ALU(6)                  ; (bn+1)*128

    S_ISETP_U32_R       CMP_LT, P0, R233, R220, CTRL_WAIT(16, 1)    ; wait B (bar 4)
    S_ISETP_U32_R       CMP_LT, P1, R239, R220, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R238, R220, CTRL_ALU(1)

    ; X pointers (R192:193, R194:195)
    S_SHL_I             R240, R219, 4, CTRL_ALU(6)                  ; k_chunk * 16 bytes
    S_MOV_C0            R192, 0x170, CTRL_ALU(1)                    ; X_va
    S_MOV_C0            R193, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R194, R239, R247, R192, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R192, R233, R247, R192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R194, R240, 1, R194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R192, R240, 1, R192, CTRL_ALU(1)

    ; Single 64-bit W_4K tile ptr (R196:197):
    ;   sub_tile = (tid >> 5) & 1, ltid = ((tid >> 1) & 0x60) | (tid & 0x1f)
    ;   bm_128 = bm_256 * 2 + sub_tile, tile_idx = bm_128 * (K >> 5)
    ;   W_ptr = W_4k_va + tile_idx * 4096 + ltid * 32
    S_SHF_R_U32_I       R234, R232, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, R232, 1, CTRL_ALU(1)
    S_LOP3_I            R236, R232, 0x1f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R241, R246, 5, CTRL_ALU(6)                  ; K_tiles = K >> 5
    S_LOP3_I            R234, R234, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile
    S_LOP3_3I           R235, R235, 0x60, R236, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid
%if %3 == 0
    S_LOP3_I            R237, R235, 1, LOP3_AND, CTRL_ALU(6)        ; half
    S_ISETP_U32_I       CMP_EQ, P5, R237, 0, CTRL_ALU(1)            ; P5 = (half == 0)!
%endif
    S_IMAD_I            R234, R225, 2, R234, CTRL_ALU(6)            ; bm_128
    S_IMAD_R            R234, R234, R241, RZ, CTRL_ALU(6)           ; tile_idx
    S_MOV_C0            R196, 0x168, CTRL_ALU(1)                    ; W_4k_va
    S_MOV_C0            R197, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R196, R234, 4096, R196, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R196, R235, 32,   R196, CTRL_ALU(1)

    ; k_iters (R211) = K_tiles - 1, k_ctr (R212) = 0
    S_IADD3_I           R211, R241, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R212, 0, CTRL_ALU(6)

    ; ---- Execute Fused 8-Warp 128x256 K-loop ----
    TAB_RUN_FUSED_KLOOP 0x100, %2, %3, dp

    ; ---- Epilogue Dispatch: FP32 (flag 0/1) vs FP16 (flag 2) ----
    S_S2R               R133, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R128, 0x160, CTRL_ALU(1)
    S_MOV_C0            R129, 0x164, CTRL_ALU(1)
    S_MOV_C0            R130, 0x180, CTRL_ALU(1)
    S_MOV_C0            R134, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R135, 0x190, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P4, R135, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R134, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R134, 2, CTRL_YLD(13)
    S_SEL_R             R130, R135, R130, P4, CTRL_ALU(1)
    S_SHL_I             R131, R226, 7, CTRL_ALU(1)
    S_MOV_R             R132, R220, CTRL_WAIT(1, 6)

    S_BRA               .dp_ep_f16, PRED_P6, CTRL_ALU(5)

    S_SHL_I             R136, R225, 10, CTRL_ALU(1)
    S_SHL_I             R130, R130, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R136, 1, R128, CTRL_ALU(6)
    TB_EPILOGUE_FP32    0, 1, dp_f32
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.dp_ep_f16:
    S_SHL_I             R136, R225, 9, CTRL_ALU(1)
    S_SHL_I             R130, R130, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R136, 1, R128, CTRL_ALU(6)
    TB_EPILOGUE_FP16_128x256
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

    TAB_EMIT_OOL_ZERO_X .dp_zero_x, .dp_s5
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

TAB_DEFINE_DP_128x256 k_gemm_q5k_128x256_8w_sm70, Q5F32, 0
TAB_DEFINE_DP_128x256 k_gemm_q6k_128x256_8w_sm70, Q6F32, 1

; ============================================================================
; SECTION 6: KERNELS 3 & 4 - SINGLE 128x256 8-WARP TWO-PHASE HSK FUSED GEMM
;   Targets: gdn_gate (3072x5120), att_q (6144x5120), att_k/v (512x5120)
;   100% ABI-compatible with Track B k_gemm_f16_128x256_8w_hsk_sm70 AND
;   reuses Track B's k_streamk_fixup_128x256_sm70 BIT-FOR-BIT!
;   grid = (80, 1, 1), block = 256, regs = 255, smem = 0xC400
; ============================================================================
; args: sym_name(%1), fmt_tag(%2), fmt_id(%3: 0=Q5F32, 1=Q6F32)
%macro TAB_DEFINE_HSK_128x256 3
align 256
%1:
    S_S2R               R232, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R221, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R244, 0x178, CTRL_ALU(1)
    S_MOV_C0            R245, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R246, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R247, 0x184, CTRL_ALU(6)                    ; K
    S_LDG_E             R220, R244, 16, CTRL_WR(4, 2)               ; B
    S_MOV_I             R210, 1, CTRL_ALU(1)
    S_MOV_I             R213, F32_ONE, CTRL_ALU(1)                  ; 1.0f constant!

    S_NOP               CTRL_WAIT(3, 1)
    TAB_PRECOMP_SMEM_OFFS 0

    S_SHF_R_U32_I       R231, R246, 8, CTRL_WAIT(16, 1)             ; M_tiles = M >> 8
    S_SHF_R_U32_I       R230, R247, 5, CTRL_ALU(1)                  ; K_tiles = K >> 5
    S_IADD3_I           R233, R220, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R233, R233, 7, CTRL_ALU(6)                  ; N_tiles

    TB_RCP_U32          R234, R233
    S_MOV_I             R235, 80, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R236, R235, R233, R234, R237, R238          ; P_m = 80 // N_tiles
    S_IMAD_R            R239, R236, R233, RZ, CTRL_ALU(6)           ; active_ctas
    S_ISETP_U32_R       CMP_GE, P0, R221, R239, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_EXACT_DIV_U32    R240, R221, R233, R234, R237, R238          ; sk_id
    S_IMAD_R            R241, R240, R233, RZ, CTRL_ALU(6)
    S_ISUB_R            R241, R221, R241, CTRL_ALU(6)               ; bn
    S_IMAD_I            R220, R241, 65536, R220, CTRL_ALU(1)        ; R220 = B | (bn << 16)

    TB_RCP_U32          R234, R236
    TB_EXACT_DIV_U32    R242, R231, R236, R234, R237, R238
    S_IMAD_R            R229, R242, R236, RZ, CTRL_ALU(6)           ; M_dp
    S_ISUB_R            R243, R231, R229, CTRL_ALU(6)               ; M_rem

    S_IMAD_R            R244, R243, R230, RZ, CTRL_ALU(6)           ; T_sk
    TB_EXACT_DIV_U32    R245, R244, R236, R234, R237, R238          ; q
    S_IMAD_R            R246, R245, R236, RZ, CTRL_ALU(6)
    S_ISUB_R            R246, R244, R246, CTRL_ALU(6)               ; rem

    S_IMIN_U32_R        R247, R240, R246, CTRL_ALU(1)
    S_IADD3_I           R248, R240, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R249, R248, R246, CTRL_ALU(6)
    S_IMAD_R            R222, R240, R245, R247, CTRL_ALU(1)         ; iter_cur
    S_IMAD_R            R223, R248, R245, R249, CTRL_ALU(1)         ; iter_end

    S_MOV_R             R227, R240, CTRL_ALU(1)                     ; dp_bm = sk_id
    S_MOV_R             R226, R236, CTRL_ALU(1)                     ; P_m
    S_MOV_I             R228, 0, CTRL_ALU(6)                        ; is_sk = 0

.hsk_work_lp:
    S_ISETP_U32_I       CMP_NE, P0, R228, 0, CTRL_YLD(13)
    S_BRA               .hsk_phase2, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P0, R227, R229, CTRL_YLD(13)
    S_BRA               .hsk_enter_p2, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R225, R227, CTRL_ALU(1)                     ; bm_256
    S_IADD3_R           R227, R227, R226, RZ, CTRL_ALU(1)
    S_MOV_I             R245, 0, CTRL_ALU(1)                        ; seg_k_start = 0
    S_IADD3_I           R211, R230, -1, RZ, CTRL_ALU(1)
    S_BRA               .hsk_run_seg, PRED_PT, CTRL_ALU(5)

.hsk_enter_p2:
    S_MOV_I             R228, 1, CTRL_ALU(6)

.hsk_phase2:
    S_ISETP_U32_R       CMP_GE, P0, R222, R223, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_RCP_U32          R234, R230
    TB_EXACT_DIV_U32    R242, R222, R230, R234, R237, R238          ; bm_rel
    S_IMAD_R            R243, R242, R230, RZ, CTRL_ALU(6)
    S_ISUB_R            R245, R222, R243, CTRL_ALU(1)               ; seg_k_start
    S_IADD3_R           R244, R243, R230, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R224, R223, R244, CTRL_ALU(6)
    S_ISUB_R            R211, R224, R222, CTRL_ALU(6)
    S_IADD3_I           R211, R211, -1, RZ, CTRL_ALU(1)
    S_IADD3_R           R225, R229, R242, RZ, CTRL_ALU(1)           ; bm_256
    S_MOV_R             R222, R224, CTRL_ALU(1)

.hsk_run_seg:
    S_LOP3_I            R221, R221, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R221, R245, 65536, R221, CTRL_ALU(1)

    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, TB_F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_R             R204, R214, CTRL_ALU(1)
    S_MOV_R             R205, R215, CTRL_ALU(1)
    S_MOV_R             R206, R216, CTRL_ALU(1)
    S_MOV_R             R207, R217, CTRL_ALU(1)
    S_MOV_I             R208, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R209, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R212, 0, CTRL_ALU(1)

    S_LOP3_I            R233, R220, 0xffff, LOP3_AND, CTRL_ALU(1)   ; B
    S_SHF_R_U32_I       R234, R220, 16, CTRL_ALU(1)                 ; bn
    S_MOV_C0            R236, 0x188, CTRL_ALU(6)                    ; X_row_stride (= K*2)

    S_IMAD_I            R237, R234, 128, R218, CTRL_ALU(1)          ; n0
    S_IADD3_I           R239, R234, 1, RZ, CTRL_ALU(6)
    S_IADD3_I           R240, R237, 64, RZ, CTRL_ALU(1)             ; n1
    S_SHL_I             R239, R239, 7, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_LT, P0, R237, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R240, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R239, R233, CTRL_ALU(1)

    ; X pointers (R192:193, R194:195)
    S_SHL_I             R241, R245, 6, CTRL_ALU(1)
    S_SHL_I             R242, R219, 4, CTRL_ALU(6)
    S_IADD3_R           R241, R241, R242, RZ, CTRL_ALU(6)

    S_MOV_C0            R192, 0x170, CTRL_ALU(1)
    S_MOV_C0            R193, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R194, R240, R236, R192, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R192, R237, R236, R192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R194, R241, 1, R194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R192, R241, 1, R192, CTRL_ALU(1)

    ; Single 64-bit W_4K tile pointer (R196:197):
    ;   tile_idx = (bm_256*2 + sub_tile) * K_tiles + seg_k_start
    S_SHF_R_U32_I       R234, R232, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, R232, 1, CTRL_ALU(1)
    S_LOP3_I            R236, R232, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R234, R234, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile
    S_LOP3_3I           R235, R235, 0x60, R236, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid
%if %3 == 0
    S_LOP3_I            R237, R235, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R237, 0, CTRL_ALU(1)            ; P5 = (half == 0)
%endif
    S_IMAD_I            R234, R225, 2, R234, CTRL_ALU(6)            ; bm_128
    S_IMAD_R            R234, R234, R230, R245, CTRL_ALU(6)         ; tile_idx
    S_MOV_C0            R196, 0x168, CTRL_ALU(1)
    S_MOV_C0            R197, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R196, R234, 4096, R196, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R196, R235, 32,   R196, CTRL_ALU(6)

    TAB_RUN_FUSED_KLOOP 0x100, %2, %3, hsk

    ; ---- Segment Epilogue: Direct Y vs SK_PART[ctaid] ----
    S_S2R               R133, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R128, 0x160, CTRL_ALU(1)
    S_MOV_C0            R129, 0x164, CTRL_ALU(1)
    S_MOV_C0            R136, 0x198, CTRL_ALU(1)
    S_MOV_C0            R137, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R130, 0x180, CTRL_ALU(1)
    S_MOV_C0            R138, 0x190, CTRL_ALU(1)

    S_SHF_R_U32_I       R139, R221, 16, CTRL_ALU(1)
    S_LOP3_I            R140, R221, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R141, R220, 16, CTRL_ALU(1)
    S_LOP3_I            R132, R220, 0xffff, LOP3_AND, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P4, R138, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R139, 0, CTRL_YLD(13)
    S_SEL_R             R130, R138, R130, P4, CTRL_ALU(6)
    S_SHL_I             R130, R130, 2, CTRL_ALU(1)

    S_SHL_I             R142, R225, 10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R142, 1, R128, CTRL_ALU(1)
    S_SHL_I             R131, R141, 7, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R136, R140, 131072, R136, CTRL_ALU(6)
    S_ISUB_R            R143, R132, R131, CTRL_ALU(1)
    S_MOV_I             R144, 1024, CTRL_ALU(6)

    S_SEL_R             R128, R136, R128, P1, CTRL_ALU(1)
    S_SEL_R             R129, R137, R129, P1, CTRL_ALU(1)
    S_SEL_R             R130, R144, R130, P1, CTRL_ALU(1)
    S_SEL_R             R131, RZ,   R131, P1, CTRL_ALU(1)
    S_SEL_R             R132, R143, R132, P1, CTRL_WAIT(1, 6)

    TB_EPILOGUE_FP32    0, 0, hsk_ep
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .hsk_work_lp, PRED_PT, CTRL_ALU(5)

    TAB_EMIT_OOL_ZERO_X .hsk_zero_x, .hsk_s5
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

TAB_DEFINE_HSK_128x256 k_gemm_q5k_128x256_8w_hsk_sm70, Q5F32, 0
TAB_DEFINE_HSK_128x256 k_gemm_q6k_128x256_8w_hsk_sm70, Q6F32, 1

; ============================================================================
; SECTION 7: KERNELS 5 & 6 - HOMOGENEOUS DUAL-GEMM 128x128 8w HSK + SwiGLU->FP16
;   Covers 40/64 FFN layers of Qwen3.8-27B-UD-Q5_K_M:
;     - k_dual_gemm_q5k_q5k_128x128_8w_hsk_swiglu_sm70 (33 layers)
;     - k_dual_gemm_q6k_q6k_128x128_8w_hsk_swiglu_sm70 ( 7 layers)
;   100% ABI-compatible with Track B k_dual_gemm_f16_128x128_8w_hsk_swiglu_sm70
;   AND reuses Track B's k_dual_streamk_fixup_swiglu_sm70 BIT-FOR-BIT!
;   grid = (80, 1, 1), block = 256, regs = 255, smem = 0xC400
; ============================================================================
; args: sym_name(%1), fmt_tag(%2), fmt_id(%3: 0=Q5F32, 1=Q6F32)
%macro TAB_DEFINE_DUAL_HOMOG 3
align 256
%1:
    S_S2R               R232, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R221, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R244, 0x178, CTRL_ALU(1)
    S_MOV_C0            R245, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R246, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R247, 0x184, CTRL_ALU(6)                    ; K
    S_LDG_E             R220, R244, 16, CTRL_WR(4, 2)               ; B
    S_MOV_I             R210, 1, CTRL_ALU(1)
    S_MOV_I             R213, F32_ONE, CTRL_ALU(1)

    S_NOP               CTRL_WAIT(3, 1)
    TAB_PRECOMP_SMEM_OFFS 1

    S_SHF_R_U32_I       R231, R246, 7, CTRL_WAIT(16, 1)             ; M_tiles = M >> 7
    S_SHF_R_U32_I       R230, R247, 5, CTRL_ALU(1)                  ; K_tiles = K >> 5
    S_IADD3_I           R233, R220, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R233, R233, 7, CTRL_ALU(6)                  ; N_tiles

    TB_RCP_U32          R234, R233
    S_MOV_I             R235, 80, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R236, R235, R233, R234, R237, R238          ; P_m
    S_IMAD_R            R239, R236, R233, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R221, R239, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_EXACT_DIV_U32    R240, R221, R233, R234, R237, R238          ; sk_id
    S_IMAD_R            R241, R240, R233, RZ, CTRL_ALU(6)
    S_ISUB_R            R241, R221, R241, CTRL_ALU(6)               ; bn
    S_IMAD_I            R220, R241, 65536, R220, CTRL_ALU(1)
    S_IMAD_I            R226, R233, 65536, R236, CTRL_ALU(1)        ; P_m | (N_tiles << 16)

    TB_RCP_U32          R234, R236
    TB_EXACT_DIV_U32    R242, R231, R236, R234, R237, R238
    S_IMAD_R            R229, R242, R236, RZ, CTRL_ALU(6)           ; M_dp
    S_ISUB_R            R243, R231, R229, CTRL_ALU(6)               ; M_rem

    S_IMAD_R            R244, R243, R230, RZ, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R245, R244, R236, R234, R237, R238
    S_IMAD_R            R246, R245, R236, RZ, CTRL_ALU(6)
    S_ISUB_R            R246, R244, R246, CTRL_ALU(6)

    S_IMIN_U32_R        R247, R240, R246, CTRL_ALU(1)
    S_IADD3_I           R248, R240, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R249, R248, R246, CTRL_ALU(6)
    S_IMAD_R            R222, R240, R245, R247, CTRL_ALU(1)
    S_IMAD_R            R223, R248, R245, R249, CTRL_ALU(1)

    S_MOV_R             R227, R240, CTRL_ALU(1)
    S_MOV_I             R228, 0, CTRL_ALU(6)

.dh_work_lp:
    S_ISETP_U32_I       CMP_NE, P0, R228, 0, CTRL_YLD(13)
    S_BRA               .dh_phase2, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P0, R227, R229, CTRL_YLD(13)
    S_BRA               .dh_enter_p2, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R225, R227, CTRL_ALU(1)                     ; bm_128
    S_LOP3_I            R236, R226, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           R227, R227, R236, RZ, CTRL_ALU(1)
    S_MOV_I             R245, 0, CTRL_ALU(1)
    S_IADD3_I           R211, R230, -1, RZ, CTRL_ALU(1)
    S_BRA               .dh_run_seg, PRED_PT, CTRL_ALU(5)

.dh_enter_p2:
    S_MOV_I             R228, 1, CTRL_ALU(6)

.dh_phase2:
    S_ISETP_U32_R       CMP_GE, P0, R222, R223, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_RCP_U32          R234, R230
    TB_EXACT_DIV_U32    R242, R222, R230, R234, R237, R238
    S_IMAD_R            R243, R242, R230, RZ, CTRL_ALU(6)
    S_ISUB_R            R245, R222, R243, CTRL_ALU(1)
    S_IADD3_R           R244, R243, R230, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R224, R223, R244, CTRL_ALU(6)
    S_ISUB_R            R211, R224, R222, CTRL_ALU(6)
    S_IADD3_I           R211, R211, -1, RZ, CTRL_ALU(1)
    S_IADD3_R           R225, R229, R242, RZ, CTRL_ALU(1)
    S_MOV_R             R222, R224, CTRL_ALU(1)

.dh_run_seg:
    S_LOP3_I            R221, R221, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R221, R245, 65536, R221, CTRL_ALU(1)

    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, TB_F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_R             R204, R214, CTRL_ALU(1)
    S_MOV_R             R205, R215, CTRL_ALU(1)
    S_MOV_R             R206, R216, CTRL_ALU(1)
    S_MOV_R             R207, R217, CTRL_ALU(1)
    S_MOV_I             R208, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R209, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R212, 0, CTRL_ALU(1)

    S_LOP3_I            R233, R220, 0xffff, LOP3_AND, CTRL_ALU(1)   ; B
    S_SHF_R_U32_I       R234, R220, 16, CTRL_ALU(1)                 ; bn
    S_MOV_C0            R236, 0x188, CTRL_ALU(6)                    ; X_row_stride

    S_IMAD_I            R237, R234, 128, R218, CTRL_ALU(1)          ; n0
    S_IADD3_I           R239, R234, 1, RZ, CTRL_ALU(6)
    S_IADD3_I           R240, R237, 64, RZ, CTRL_ALU(1)             ; n1
    S_SHL_I             R239, R239, 7, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_LT, P0, R237, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R240, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R239, R233, CTRL_ALU(1)

    ; X pointers
    S_SHL_I             R241, R245, 6, CTRL_ALU(1)
    S_SHL_I             R242, R219, 4, CTRL_ALU(6)
    S_IADD3_R           R241, R241, R242, RZ, CTRL_ALU(6)

    S_MOV_C0            R192, 0x170, CTRL_ALU(1)
    S_MOV_C0            R193, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R194, R240, R236, R192, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R192, R237, R236, R192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R194, R241, 1, R194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R192, R241, 1, R192, CTRL_ALU(1)

    ; Dual-GEMM 4-warp split W_4K ptr:
    ;   sub_tile==0 -> W_gate_va (0x168), sub_tile==1 -> W_up_va (0x190)
    ;   tile_idx = bm_128 * K_tiles + seg_k_start
    S_SHF_R_U32_I       R234, R232, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, R232, 1, CTRL_ALU(1)
    S_LOP3_I            R236, R232, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R234, R234, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile
    S_LOP3_3I           R235, R235, 0x60, R236, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid
    S_ISETP_U32_I       CMP_EQ, P4, R234, 0, CTRL_ALU(1)            ; P4 = (sub_tile == 0)
%if %3 == 0
    S_LOP3_I            R237, R235, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R237, 0, CTRL_ALU(1)            ; P5 = (half == 0)
%endif
    S_MOV_C0            R196, 0x168, CTRL_ALU(1)                    ; W_gate_va
    S_MOV_C0            R197, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R238, 0x190, CTRL_ALU(1)                    ; W_up_va
    S_MOV_C0            R239, 0x194, CTRL_ALU(6)
    S_IMAD_R            R234, R225, R230, R245, CTRL_ALU(1)         ; tile_idx
    S_SEL_R             R196, R196, R238, P4, CTRL_ALU(1)
    S_SEL_R             R197, R197, R239, P4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R196, R234, 4096, R196, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R196, R235, 32,   R196, CTRL_ALU(6)

    ; ---- Execute Fused Dual-GEMM K-loop (B1_OFF = 0x400 -> W_up!) ----
    TAB_RUN_FUSED_KLOOP 0x400, %2, %3, dh

    ; ---- Epilogue Dispatch: Phase 1 DP (SwiGLU->FP16) vs Phase 2 SK (FP32 Partial) ----
    S_S2R               R133, SR_TID_X, CTRL_WR(0, 1)
    S_ISETP_U32_I       CMP_NE, P0, R228, 0, CTRL_YLD(13)
    S_BRA               .dh_ep_sk, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R128, 0x160, CTRL_ALU(1)
    S_MOV_C0            R129, 0x164, CTRL_ALU(1)
    S_MOV_C0            R130, 0x180, CTRL_ALU(1)
    S_MOV_C0            R134, 0x18c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R134, 0, CTRL_YLD(13)
    S_SEL_R             R130, R134, R130, P4, CTRL_ALU(6)
    S_SHL_I             R130, R130, 1, CTRL_ALU(1)
    S_SHL_I             R135, R225, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R131, R220, 16, CTRL_ALU(1)
    S_LOP3_I            R132, R220, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R135, 1, R128, CTRL_ALU(1)
    S_SHL_I             R131, R131, 7, CTRL_WAIT(1, 6)

    TB_EPILOGUE_DUAL_SWIGLU_FP16
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .dh_work_lp, PRED_PT, CTRL_ALU(5)

.dh_ep_sk:
    S_MOV_C0            R128, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R129, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R136, 0x198, CTRL_ALU(1)
    S_MOV_C0            R137, 0x19c, CTRL_ALU(1)

    S_SHF_R_U32_I       R139, R221, 16, CTRL_ALU(1)
    S_LOP3_I            R140, R221, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R141, R220, 16, CTRL_ALU(1)
    S_LOP3_I            R132, R220, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R142, R226, 16, CTRL_ALU(1)
    S_ISUB_R            R143, R225, R229, CTRL_ALU(6)

    S_IMAD_R            R143, R143, R142, R141, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R139, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R128, R143, 131072, R128, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R136, R140, 131072, R136, CTRL_ALU(6)

    S_SHL_I             R144, R141, 7, CTRL_ALU(6)
    S_ISUB_R            R132, R132, R144, CTRL_ALU(1)
    S_SEL_R             R128, R136, R128, P1, CTRL_ALU(1)
    S_SEL_R             R129, R137, R129, P1, CTRL_ALU(1)
    S_MOV_I             R130, 1024, CTRL_ALU(1)
    S_MOV_I             R131, 0, CTRL_WAIT(1, 6)

    TB_EPILOGUE_FP32    1, 0, dh_sk
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .dh_work_lp, PRED_PT, CTRL_ALU(5)

    TAB_EMIT_OOL_ZERO_X .dh_zero_x, .dh_s5
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

TAB_DEFINE_DUAL_HOMOG k_dual_gemm_q5k_q5k_128x128_8w_hsk_swiglu_sm70, Q5F32, 0
TAB_DEFINE_DUAL_HOMOG k_dual_gemm_q6k_q6k_128x128_8w_hsk_swiglu_sm70, Q6F32, 1

; ============================================================================
; SECTION 8: KERNEL 7 - UNIVERSAL MIXED-QUANT DUAL-GEMM 128x128 8w HSK+SwiGLU
;   Handles ALL 9 (qt_gate, qt_up) in {0=F16, 1=Q5K_4K_F32, 2=Q6K_4K_F32}^2!
;   Covers ALL 19 mixed FFN layers of Qwen3.8-27B-UD-Q5_K_M:
;     (Q5K,Q6K)=9, (F16,Q5K)=6, (Q5K,F16)=2, (Q6K,F16)=1, (Q6K,Q5K)=1
;   SMSP L0 I-Cache Isolation:
;     sub_tile = (tid >> 5) & 1 -> Warps {0,2,4,6} (SMSPs 0,2) run qt_gate,
;     Warps {1,3,5,7} (SMSPs 1,3) run qt_up -> EVERY SMSP runs ONLY ONE
;     <= 11.38 KiB K-loop (0% L0 I-Cache thrash, 0 warp divergence!).
;   Synchronization:
;     All 8 warps execute IDENTICAL number of BAR.SYNC.DEFER_BLOCKING 0x0
;     (1 shared Stage-0 + k_iters loop barriers + 1 shared post-tail BAR.SYNC).
;   Extra cbuf0 args (0x160..0x1a7 100% identical to Track B Dual-GEMM):
;     c0[0x1a8] u32 qt_gate  (0=F16, 1=Q5K_4K_F32, 2=Q6K_4K_F32)
;     c0[0x1ac] u32 qt_up    (0=F16, 1=Q5K_4K_F32, 2=Q6K_4K_F32)
;   Reuses Track B's k_dual_streamk_fixup_swiglu_sm70 BIT-FOR-BIT!
;   grid = (80, 1, 1), block = 256, regs = 255, smem = 0xC400
; ============================================================================
align 256
k_dual_gemm_mixed_128x128_8w_hsk_swiglu_sm70:
    S_S2R               R232, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R221, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R244, 0x178, CTRL_ALU(1)
    S_MOV_C0            R245, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R246, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R247, 0x184, CTRL_ALU(6)                    ; K
    S_LDG_E             R220, R244, 16, CTRL_WR(4, 2)               ; B
    S_MOV_I             R210, 1, CTRL_ALU(1)
    S_MOV_I             R213, F32_ONE, CTRL_ALU(1)

    S_NOP               CTRL_WAIT(3, 1)
    TAB_PRECOMP_SMEM_OFFS 1

    S_SHF_R_U32_I       R231, R246, 7, CTRL_WAIT(16, 1)             ; M_tiles = M >> 7
    S_SHF_R_U32_I       R230, R247, 5, CTRL_ALU(1)                  ; K_tiles = K >> 5
    S_IADD3_I           R233, R220, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R233, R233, 7, CTRL_ALU(6)                  ; N_tiles

    TB_RCP_U32          R234, R233
    S_MOV_I             R235, 80, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R236, R235, R233, R234, R237, R238          ; P_m
    S_IMAD_R            R239, R236, R233, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R221, R239, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_EXACT_DIV_U32    R240, R221, R233, R234, R237, R238          ; sk_id
    S_IMAD_R            R241, R240, R233, RZ, CTRL_ALU(6)
    S_ISUB_R            R241, R221, R241, CTRL_ALU(6)               ; bn
    S_IMAD_I            R220, R241, 65536, R220, CTRL_ALU(1)
    S_IMAD_I            R226, R233, 65536, R236, CTRL_ALU(1)        ; P_m | (N_tiles << 16)

    TB_RCP_U32          R234, R236
    TB_EXACT_DIV_U32    R242, R231, R236, R234, R237, R238
    S_IMAD_R            R229, R242, R236, RZ, CTRL_ALU(6)           ; M_dp
    S_ISUB_R            R243, R231, R229, CTRL_ALU(6)               ; M_rem

    S_IMAD_R            R244, R243, R230, RZ, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R245, R244, R236, R234, R237, R238
    S_IMAD_R            R246, R245, R236, RZ, CTRL_ALU(6)
    S_ISUB_R            R246, R244, R246, CTRL_ALU(6)

    S_IMIN_U32_R        R247, R240, R246, CTRL_ALU(1)
    S_IADD3_I           R248, R240, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R249, R248, R246, CTRL_ALU(6)
    S_IMAD_R            R222, R240, R245, R247, CTRL_ALU(1)
    S_IMAD_R            R223, R248, R245, R249, CTRL_ALU(1)

    S_MOV_R             R227, R240, CTRL_ALU(1)
    S_MOV_I             R228, 0, CTRL_ALU(6)

.mx_work_lp:
    S_ISETP_U32_I       CMP_NE, P0, R228, 0, CTRL_YLD(13)
    S_BRA               .mx_phase2, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P0, R227, R229, CTRL_YLD(13)
    S_BRA               .mx_enter_p2, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R225, R227, CTRL_ALU(1)
    S_LOP3_I            R236, R226, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           R227, R227, R236, RZ, CTRL_ALU(1)
    S_MOV_I             R245, 0, CTRL_ALU(1)
    S_IADD3_I           R211, R230, -1, RZ, CTRL_ALU(1)
    S_BRA               .mx_run_seg, PRED_PT, CTRL_ALU(5)

.mx_enter_p2:
    S_MOV_I             R228, 1, CTRL_ALU(6)

.mx_phase2:
    S_ISETP_U32_R       CMP_GE, P0, R222, R223, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_RCP_U32          R234, R230
    TB_EXACT_DIV_U32    R242, R222, R230, R234, R237, R238
    S_IMAD_R            R243, R242, R230, RZ, CTRL_ALU(6)
    S_ISUB_R            R245, R222, R243, CTRL_ALU(1)
    S_IADD3_R           R244, R243, R230, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R224, R223, R244, CTRL_ALU(6)
    S_ISUB_R            R211, R224, R222, CTRL_ALU(6)
    S_IADD3_I           R211, R211, -1, RZ, CTRL_ALU(1)
    S_IADD3_R           R225, R229, R242, RZ, CTRL_ALU(1)
    S_MOV_R             R222, R224, CTRL_ALU(1)

.mx_run_seg:
    S_LOP3_I            R221, R221, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R221, R245, 65536, R221, CTRL_ALU(1)

    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, TB_F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_R             R204, R214, CTRL_ALU(1)
    S_MOV_R             R205, R215, CTRL_ALU(1)
    S_MOV_R             R206, R216, CTRL_ALU(1)
    S_MOV_R             R207, R217, CTRL_ALU(1)
    S_MOV_I             R208, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R209, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R212, 0, CTRL_ALU(1)

    S_LOP3_I            R233, R220, 0xffff, LOP3_AND, CTRL_ALU(1)   ; B
    S_SHF_R_U32_I       R234, R220, 16, CTRL_ALU(1)                 ; bn
    S_MOV_C0            R236, 0x188, CTRL_ALU(6)                    ; W_row_stride (= K*2)

    S_IMAD_I            R237, R234, 128, R218, CTRL_ALU(1)          ; n0
    S_IADD3_I           R239, R234, 1, RZ, CTRL_ALU(6)
    S_IADD3_I           R240, R237, 64, RZ, CTRL_ALU(1)             ; n1
    S_SHL_I             R239, R239, 7, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_LT, P0, R237, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R240, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R239, R233, CTRL_ALU(1)

    ; X pointers (shared by all 8 warps!)
    S_SHL_I             R241, R245, 6, CTRL_ALU(1)
    S_SHL_I             R242, R219, 4, CTRL_ALU(6)
    S_IADD3_R           R241, R241, R242, RZ, CTRL_ALU(6)

    S_MOV_C0            R192, 0x170, CTRL_ALU(1)
    S_MOV_C0            R193, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R194, R240, R236, R192, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R192, R237, R236, R192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R194, R241, 1, R194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R192, R241, 1, R192, CTRL_ALU(1)

    ; Warp-uniform quant selection: sub_tile=(tid>>5)&1 -> my_qt in R224 (0=F16,1=Q5K,2=Q6K)
    S_SHF_R_U32_I       R234, R232, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, R232, 1, CTRL_ALU(1)
    S_LOP3_I            R237, R232, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R234, R234, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (warp-uniform!)
    S_LOP3_3I           R235, R235, 0x60, R237, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid (0..127)
    S_LOP3_I            R238, R235, 1, LOP3_AND, CTRL_ALU(1)        ; half
    S_ISETP_U32_I       CMP_EQ, P4, R234, 0, CTRL_ALU(6)            ; P4 = (sub_tile == 0)
    S_ISETP_U32_I       CMP_EQ, P5, R238, 0, CTRL_ALU(1)            ; P5 = (half == 0)

    S_MOV_C0            R196, 0x168, CTRL_ALU(1)                    ; W_gate_va
    S_MOV_C0            R197, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R239, 0x190, CTRL_ALU(1)                    ; W_up_va
    S_MOV_C0            R240, 0x194, CTRL_ALU(1)
    S_MOV_C0            R241, 0x1a8, CTRL_ALU(1)                    ; qt_gate
    S_MOV_C0            R242, 0x1ac, CTRL_ALU(6)                    ; qt_up

    S_SEL_R             R196, R196, R239, P4, CTRL_ALU(1)           ; W_base_va lo
    S_SEL_R             R197, R197, R240, P4, CTRL_ALU(1)           ; W_base_va hi
    S_SEL_R             R224, R241, R242, P4, CTRL_ALU(6)           ; R224 = my_qt (0/1/2)

    S_ISETP_U32_I       CMP_EQ, P4, R224, 0, CTRL_ALU(1)            ; P4 = (my_qt == F16)
    S_ISETP_U32_I       CMP_EQ, P2, R224, 1, CTRL_YLD(13)           ; P2 = (my_qt == Q5K)
    S_BRA               .mx_p0_f16, PRED_P4, CTRL_ALU(5)

    ; --- Quantized Half (Q5K or Q6K): single W_4K pointer in R196:197 ---
    S_IMAD_R            R234, R225, R230, R245, CTRL_ALU(6)         ; tile_idx
    S_IMAD_WIDE_U32_I   R196, R234, 4096, R196, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R196, R235, 32,   R196, CTRL_ALU(6)
    S_BRA               .mx_p0_q5k, PRED_P2, CTRL_ALU(5)

    ; --- Stage-0 Prologue: Q6K ---
    TAB_PROLOGUE_STAGE0_BODY 1
    S_BRA               .mx_p0_join, PRED_PT, CTRL_ALU(5)

.mx_p0_q5k:
    ; --- Stage-0 Prologue: Q5K_Q6FMT ---
    TAB_PROLOGUE_STAGE0_BODY 3
    S_BRA               .mx_p0_join, PRED_PT, CTRL_ALU(5)

.mx_p0_f16:
    ; --- Stage-0 Prologue: F16 Half (2 pointers R196:197=m0, R246:247=m1) ---
    S_SHF_R_U32_I       R239, R235, 1, CTRL_ALU(1)                  ; row_ld
    S_SHL_I             R240, R245, 6, CTRL_ALU(1)                  ; seg_k_start * 64
    S_SHL_I             R241, R238, 5, CTRL_ALU(6)                  ; half * 32
    S_IMAD_I            R239, R225, 128, R239, CTRL_ALU(1)          ; m0
    S_IADD3_R           R240, R240, R241, RZ, CTRL_ALU(6)           ; k_byte
    S_IADD3_I           R242, R239, 64, RZ, CTRL_ALU(6)             ; m1 = m0 + 64
    S_IMAD_WIDE_U32_R   R246, R242, R236, R196, CTRL_ALU(1)         ; W_m1 -> R246:247!
    S_IMAD_WIDE_U32_R   R196, R239, R236, R196, CTRL_ALU(6)         ; W_m0 -> R196:197!
    S_IMAD_WIDE_U32_I   R246, R240, 1, R246, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R196, R240, 1, R196, CTRL_ALU(6)
    TAB_PROLOGUE_STAGE0_BODY 2

.mx_p0_join:
    ; ALL 8 WARPS converge at ONE shared Stage-0 barrier AND ONE single 11.61 KiB K-loop!
    ; (Eliminates Volta SM-shared 12 KiB L0 I-Cache thrash completely!)
    S_BAR_SYNC_DEFER    CTRL_WAIT(32, 6)

    S_IADD3_R           R204, R204, R208, RZ, CTRL_ALU(1)
    S_IADD3_R           R205, R205, R208, RZ, CTRL_ALU(1)
    S_LOP3_I            R208, R208, TB_STAGE_NEG_XOR, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R160, R206, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R164, R206, 0x100, CTRL_WR(2, 1)
    S_LDS_128           R168, R207, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R172, R207, 0x400, CTRL_WR(2, 2)

    S_ISETP_U32_R       CMP_LT, P3, R212, R211, CTRL_YLD(13)
    S_BRA               .mx_tail, PRED_NP3, CTRL_ALU(5)

    ; --- ONE Single Unified Branchless K-Loop (743 insts = 11.61 KiB < 12.00 KiB!) ---
    ; P4 = (my_qt == 0 F16), P2 = (my_qt == 1 Q5K_Q6FMT) — already set & >= 200c ready!
    TAB_EMIT_FUSED_LP   0x400, MXU, .mx_lp_uni, .mx_zx_uni, .mx_s5_uni

.mx_tail:
    ; ALL 8 WARPS converge at ONE shared Tail + BAR.SYNC + Epilogue!
    TAB_EMIT_TAIL       0x400

    S_S2R               R133, SR_TID_X, CTRL_WR(0, 1)
    S_ISETP_U32_I       CMP_NE, P0, R228, 0, CTRL_YLD(13)
    S_BRA               .mx_ep_sk, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R128, 0x160, CTRL_ALU(1)
    S_MOV_C0            R129, 0x164, CTRL_ALU(1)
    S_MOV_C0            R130, 0x180, CTRL_ALU(1)
    S_MOV_C0            R134, 0x18c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R134, 0, CTRL_YLD(13)
    S_SEL_R             R130, R134, R130, P4, CTRL_ALU(6)
    S_SHL_I             R130, R130, 1, CTRL_ALU(1)
    S_SHL_I             R135, R225, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R131, R220, 16, CTRL_ALU(1)
    S_LOP3_I            R132, R220, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R135, 1, R128, CTRL_ALU(1)
    S_SHL_I             R131, R131, 7, CTRL_WAIT(1, 6)

    TB_EPILOGUE_DUAL_SWIGLU_FP16
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .mx_work_lp, PRED_PT, CTRL_ALU(5)

.mx_ep_sk:
    S_MOV_C0            R128, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R129, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R136, 0x198, CTRL_ALU(1)
    S_MOV_C0            R137, 0x19c, CTRL_ALU(1)

    S_SHF_R_U32_I       R139, R221, 16, CTRL_ALU(1)
    S_LOP3_I            R140, R221, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R141, R220, 16, CTRL_ALU(1)
    S_LOP3_I            R132, R220, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R142, R226, 16, CTRL_ALU(1)
    S_ISUB_R            R143, R225, R229, CTRL_ALU(6)

    S_IMAD_R            R143, R143, R142, R141, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R139, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R128, R143, 131072, R128, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R136, R140, 131072, R136, CTRL_ALU(6)

    S_SHL_I             R144, R141, 7, CTRL_ALU(6)
    S_ISUB_R            R132, R132, R144, CTRL_ALU(1)
    S_SEL_R             R128, R136, R128, P1, CTRL_ALU(1)
    S_SEL_R             R129, R137, R129, P1, CTRL_ALU(1)
    S_MOV_I             R130, 1024, CTRL_ALU(1)
    S_MOV_I             R131, 0, CTRL_WAIT(1, 6)

    TB_EPILOGUE_FP32    1, 0, mx_sk
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .mx_work_lp, PRED_PT, CTRL_ALU(5)

    TAB_EMIT_OOL_ZERO_X .mx_zx_uni, .mx_s5_uni
    S_END_KERNEL
    S_Q4K_PAD_256
