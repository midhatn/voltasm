; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; kernels_diamond_fast_sm70.asm - DIAMOND V100-FP6 (E2M3) & INT8 (g=64) Speed Rocket
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100: Tesla V100) SASS Machine Code.
;   Zero nvcc. Zero ptxas. Zero cuBLAS. Zero libc. Zero libcuda.so.
;
; Nine Standalone, Co-Include-Safe Volta SM70 SASS Kernels (100% DF_-prefixed):
;
;   PREFILL FUSED 256(N)x128(M) 8-WARP HMMA.884.F16.F16 HSK (ZERO 2-PASS FP16 SCRATCH!):
;     1.  k_gemm_vfp6_rd32_h884_sm70          grid=(80,1,1), blk=256(8w), regs=192, smem=0xC400
;         - Direct QT_VFP6_RD32 (6,400 B / 32x256) fused prefill GEMM (1/2/3-way CTA fusion,
;           out_flag=0/1/2, Q18 SP-TP 2x L2-lockstep, deterministic atomicAdd Stream-K)
;         - Exact 18.5-inst Distance-8 non-FTZ HMUL2 unpack hidden 100% in STEP0 AUX slots
;     1b. k_gemm_vfp6_rd32_swiglu_h884_sm70   grid=(80,1,1), blk=256(8w), regs=192, smem=0xC400
;         - Direct QT_VFP6_RD32 fused Dual-GEMM 256x(64 gate + 64 up) + exact FP32 SwiGLU -> FP16
;         - Eliminates 128 prefill DQ QMDs + 64 intermediate 512x17408 FFN HBM2 round-trips!
;     2.  k_gemm_i8g64_rd32_h884_sm70         grid=(80,1,1), blk=256(8w), regs=192, smem=0xC400
;         - Direct QT_I8G64_RD32 (8,448 B / 32x256) fused prefill GEMM for 64x gdn_out / att_o
;         - Exact 24-inst/16-wt PRMT(+1024h)+HADD2(-1152h)+HMUL2(S) hidden 100% in STEP0 AUX
;
;   DECODE HBM2-SATURATED TRUE DOUBLE-BUFFERED X+W RD32 KERNELS (B=1..8, 4 CTAs/SM!):
;     3.  k_gemv_bn8_ffn_swiglu_vfp6_sm70     grid=(M/16,1,1), blk=256(8w), regs=64, smem=0x2400
;         - 64/64 (100%) Fused V100-FP6 ffn_gate + ffn_up + exact FP32 SwiGLU -> FP16
;         - Zero-hole Split-Lane BM=16 + true 1-SB-ahead X (R56..59) & W prefetch
;     4.  k_gemv_bn8_hmma_vfp6_db_sm70        grid=(M_eff/32,sk,1), blk=256(8w), regs=64, smem=0x2400
;         - True double-buffered X+W V100-FP6 RD32 decode GEMV (M_active, sk, out_flag=0/1/2)
;     5a. k_gemv_bn8_hmma_i8g64_8w_sm70       grid=(M_eff/32,sk,1), blk=256(8w), regs=64, smem=0x2400
;         - True double-buffered X+W 8-warp INT8 g=64 decode GEMV (out_proj/o_proj/lm_head)
;     5b. k_lmhead_b8_hmma_i8g64_8w_sm70      grid=(grid_x,1,1), blk=256(8w), regs=64, smem=0x2A00
;         - Persistent 8-warp INT8 g=64 LM-Head + fused Verify Argmax / Draft Top-16 / optional
;           FP32 logits + c0[0x1b8] M_active (FR-Spec 64K/32K & full 124,160 Verify!)
;     6.  k_gemv_bn8_vfp6_bm32_multi_sm70    grid=(M_tot/32,1,1), blk=256(8w), regs=64, smem=0x2400
;         - True double-buffered X+W BM=32 1/2/3-way fused VFP6 decode GEMV (GDN QKV+gate & Full Attn Q+K+V)
;     7.  k_gemv_bn8_i8g64_16w_sm70          grid=(M/32,1,1), blk=512(16w), regs=64, smem=0x4800
;         - 16-warp BM=32 K_STEP=512 INT8 g=64 decode GEMV (2 CTAs/SM = 32 warps/SM on 64x gdn_out/att_o)
; ============================================================================

%ifndef R128
%assign _df_r 128
%rep 127
    %xdefine R%[_df_r] _df_r
    %assign _df_r (_df_r + 1)
%endrep
%endif

%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_NEG_INF
%define F32_NEG_INF             0xff800000
%endif
%ifndef F32_NEG_LOG2E
%define F32_NEG_LOG2E           0xbfb8aa3b
%endif
%ifndef LOP3_AB_OR_C
%define LOP3_AB_OR_C            0xea
%endif

%define DF_F32_ZERO             0x00000000
%define DF_F32_ONE              0x3f800000
%define DF_F32_POS_INF          0x7f800000
%define DF_F32_NEG_INF          0xff800000
%define DF_F32_NEG_LOG2E        0xbfb8aa3b
%define DF_F16X2_1024           0x64006400      ; {+1024.0h, +1024.0h}
%define DF_F16X2_NEG_1152       0xe480e480      ; {-1152.0h, -1152.0h}
%define DF_REUSE_C              (1 << 60)
%define DF_STAGE_STRIDE         0x6100

%macro DF_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

global k_gemm_vfp6_rd32_h884_sm70
global k_gemm_vfp6_rd32_swiglu_h884_sm70
global k_gemm_i8g64_rd32_h884_sm70
global k_gemv_bn8_ffn_swiglu_vfp6_sm70
global k_gemv_bn8_hmma_vfp6_db_sm70
global k_gemv_bn8_hmma_i8g64_8w_sm70
global k_lmhead_b8_hmma_i8g64_8w_sm70
global k_gemv_bn8_vfp6_bm32_multi_sm70
global k_gemv_bn8_i8g64_16w_sm70

; ============================================================================
; SECTION 0: VERIFIED VOLTA SM70 OPCODE EXTENSIONS & SHARED MATH HELPERS
; ============================================================================

; Native Volta SM70 HMMA.884.F16.F16.STEP0/1 (A.ROW x B.COL -> FP16x2 accum in D/C)
%macro DF_S_HMMA_884_F16_RC 6-7 PRED_PT
    dq (0x0236 | (((%7) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000000000400 | (((%1) & 1) << 15) | ((%5) & 255) | (%6))
%endmacro

%macro DF_S_BAR_SYNC_DEFER 0-1 CTRL_ALU(5)
    dq 0x0000000000007b1d
    dq (0x0000000000010000 | (%1))
%endmacro

%macro DF_S_LDG_E_128_CG 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001e4d00 | (%4))
%endmacro

%macro DF_S_CS2R_SRZ 2-3 PRED_PT
    dq (0x0805 | (((%3) & 15) << 12) | (((%1) & 255) << 16))
    dq (0x000000000001ff00 | (%2))
%endmacro

%macro DF_S_P2R 4-5 PRED_PT
    dq (0x0803 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (%4)
%endmacro

%macro DF_S_R2P 3-4 PRED_PT
    dq (0x0804 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 0xffffffff) << 32))
    dq (%3)
%endmacro

%macro DF_S_IADD3_CARRY_R 6-7 PRED_PT
    dq (0x0210 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000007f1e000 | (((%2) & 7) << 17) | ((%5) & 255) | (%6))
%endmacro

%macro DF_S_IADD3_X_I 6-7 PRED_PT
    dq (0x0810 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000007fe400 | (((%5) & 7) << 23) | ((%4) & 255) | (%6))
%endmacro

%macro DF_S_ATOMG_ADD_GPU 4-5 PRED_PT
    dq (0x03a8 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000001f41ff | (%4))
%endmacro

%macro DF_S_LDG_E_128_STRONG_GPU 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f4d00 | (%4))
%endmacro

%macro DF_S_STG_E_STRONG_GPU 3-4 PRED_PT
    dq (0x0386 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 255) << 32))
    dq (0x0000000000114900 | (%3))
%endmacro

%macro DF_S_MEMBAR_ALL_GPU 1-2 PRED_PT
    dq (0x0992 | (((%2) & 15) << 12))
    dq (0x000000000000a000 | (%1))
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.COL macro (decode GEMV/LM-head)
%macro DF_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Self-inverse RD32 lane->slot involution: slot(l) = ((l&8)<<1) | ((l&16)>>1) | (l&7)
%macro DF_CALC_SLOT 5
    S_LOP3_I            %3, %2, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 16, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      %4, RZ, 31, %4, CTRL_ALU(1)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(4)
    S_LOP3_R            %1, %3, %4, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6)
%endmacro

; Zero R0..R63 via 32x CS2R R(2k), SRZ
%macro DF_ZERO_ACC_64 0
    %assign _dfz 0
    %rep 32
        DF_S_CS2R_SRZ   _dfz, CTRL_ALU(2)
        %assign _dfz (_dfz + 2)
    %endrep
%endmacro

; Pack 4 FP32 regs (f0..f3) -> 2 FP16x2 regs (h01, h23); Phase-2B: F2F stall==4!
%macro DF_PACK4_F16 10
    S_F2F_F16_F32       %5, %1, CTRL_WR(0, 4)
    S_F2F_F16_F32       %6, %2, CTRL_WR(1, 4)
    S_F2F_F16_F32       %7, %3, CTRL_WR(2, 4)
    S_F2F_F16_F32       %8, %4, CTRL_WR(3, 4)
    S_PRMT_I            %9,  %5, 0x5410, %6, CTRL_WAIT(3, 1)
    S_PRMT_I            %10, %7, 0x5410, %8, CTRL_WAIT(12, 8)
%endmacro

; Exact 4x FP32 SiLU(g)*u -> 2 FP16x2 regs; Phase-2B: F2F stall==4!
%macro DF_SWIGLU_PACK4_F16 14
    S_FMUL_I            %9,  %1, DF_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %10, %2, DF_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %11, %3, DF_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %12, %4, DF_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, %9,  %9,  CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, %10, %10, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, %11, %11, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, %12, %12, CTRL_WR(3, 4)
    S_FADD_I            %9,  %9,  DF_F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            %10, %10, DF_F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            %11, %11, DF_F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            %12, %12, DF_F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, %9,  %9,  CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, %10, %10, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, %11, %11, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, %12, %12, CTRL_WR(3, 4)
    S_FMUL_R            %1,  %1,  %5, CTRL_ALU(1)
    S_FMUL_R            %2,  %2,  %6, CTRL_ALU(1)
    S_FMUL_R            %3,  %3,  %7, CTRL_ALU(1)
    S_FMUL_R            %4,  %4,  %8, CTRL_ALU(6)
    S_FMUL_R            %1,  %1,  %9,  CTRL_WAIT(1, 1)
    S_FMUL_R            %2,  %2,  %10, CTRL_WAIT(2, 1)
    S_FMUL_R            %3,  %3,  %11, CTRL_WAIT(4, 1)
    S_FMUL_R            %4,  %4,  %12, CTRL_WAIT(8, 6)
    DF_PACK4_F16        %1, %2, %3, %4, %9, %10, %11, %12, %13, %14
%endmacro

%macro DF_EXACT_DIV_U32 6
    S_I2F_S32           %5, %2, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_F2I_S32_RN        %1, %5, CTRL_WR(0, 4)
    S_IMAD_R            %5, %1, %3, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_GT, P6, %5, %2, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P6
    S_IADD3_I           %6, %1, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            %5, %6, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P6, %5, %2, CTRL_YLD(13)
    S_SEL_R             %1, %6, %1, P6, CTRL_ALU(6)
%endmacro

%macro DF_RCP_U32 2
    S_I2F_S32           %1, %2, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %1, %1, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
%endmacro

; Exact integer ceil(num / den) for 0 < den <= 4096, 0 <= num < 2^22
%macro DF_CEIL_DIV_U32 7
    S_IADD3_R           %4, %2, %3, RZ, CTRL_ALU(6)
    S_IADD3_I           %4, %4, -1, RZ, CTRL_ALU(6)
    S_IADD3_I           %5, %4, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            %5, %5, 0xcb400000, CTRL_ALU(6)
    S_IADD3_I           %6, %3, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            %6, %6, 0xcb400000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %6, %6, CTRL_WR(0, 4)
    S_FMUL_R            %5, %5, %6, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        %1, %5, CTRL_WR(1, 4)
    S_IMAD_R            %7, %1, %3, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GT, P3, %7, %4, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P3
    S_IADD3_I           %5, %1, 1,  RZ, CTRL_ALU(6)
    S_IMAD_R            %7, %5, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P3, %7, %4, CTRL_YLD(13)
    S_SEL_R             %1, %5, %1, P3, CTRL_ALU(6)
%endmacro

; Warp argmax across 32 lanes (all lanes must be active)
%macro DF_WARP_ARGMAX 5
    %assign _df_am (1 << ((%5) - 1))
    %rep %5
        S_SHFL_BFLY     %3, %1, _df_am, CTRL_WR(0, 1)
        S_SHFL_BFLY     %4, %2, _df_am, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P3, %3, %1, CTRL_WAIT_YLD(3, 13)
        S_SEL_R         %1, %3, %1, P3, CTRL_ALU(1)
        S_SEL_R         %2, %4, %2, P3, CTRL_ALU(6)
        %assign _df_am (_df_am >> 1)
    %endrep
%endmacro

; Warp argmin across 32 lanes (all lanes must be active)
%macro DF_WARP_ARGMIN 5
    %assign _df_an (1 << ((%5) - 1))
    %rep %5
        S_SHFL_BFLY     %3, %1, _df_an, CTRL_WR(0, 1)
        S_SHFL_BFLY     %4, %2, _df_an, CTRL_WR(1, 4)
        S_FSETP_R       CMP_LT, P3, %3, %1, CTRL_WAIT_YLD(3, 13)
        S_SEL_R         %1, %3, %1, P3, CTRL_ALU(1)
        S_SEL_R         %2, %4, %2, P3, CTRL_ALU(6)
        %assign _df_an (_df_an >> 1)
    %endrep
%endmacro

; ============================================================================
; SECTION 1: PREFILL FUSED 256x128 HMMA.884.F16.F16 RD32 INFRASTRUCTURE
;   Exact 1-way (0 bank conflict) SMEM_B bijection for QT_VFP6_RD32 & QT_I8G64_RD32:
;     warp = tid>>5, lane = tid&31, sub_tile = warp&1, half = (warp>>1)&1, row5 = warp>>2
;     sts_slot = (row5<<5) | (lane&16) | ((lane&7)<<1) | ((lane&8)>>3)
;     sts_B0_rd32 = 0x4080 + sub_tile*0x200 + half*0x1040 + sts_slot*8
; ============================================================================

%macro DF_PRECOMP_SMEM_256x128 1
    ; --- 1. SMEM_A sts_A0 (R156), row_g (R160), k_chunk (R161) ---
    S_LOP3_I            R161, R147, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R168, R147, 2, CTRL_ALU(6)
    S_LOP3_I            R169, R168, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R170, R168, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R171, R168, 2, CTRL_ALU(6)
    S_LOP3_I            R170, R170, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R171, R171, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R172, R168, 0x39, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R173, R168, 0x3c, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R160, R170, 4, R172, CTRL_ALU(1)
    S_IMAD_I            R174, R169, 2, R173, CTRL_ALU(6)
    S_IMAD_I            R160, R171, 2, R160, CTRL_ALU(1)
    S_IADD3_R           R174, R174, R170, RZ, CTRL_ALU(6)
    S_SHL_I             R174, R174, 3, CTRL_ALU(6)
    S_IMAD_I            R156, R161, 0x1020, R174, CTRL_ALU(1)

    ; --- 2. RD32 1-way (0 bank conflict!) sts_B0_rd32 (R157) ---
    S_SHF_R_U32_I       R168, R147, 5, CTRL_ALU(1)                  ; warp (0..7)
    S_LOP3_I            R169, R147, 31, LOP3_AND, CTRL_ALU(6)       ; slot = lane (0..31)
    S_LOP3_I            R170, R168, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0..1)
    S_SHF_R_U32_I       R171, R168, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R172, R168, 2, CTRL_ALU(1)                  ; row5 (0..1)
    S_LOP3_I            R173, R169, 16, LOP3_AND, CTRL_ALU(1)       ; slot & 16
    S_LOP3_I            R174, R169, 7, LOP3_AND, CTRL_ALU(1)        ; slot & 7
    S_LOP3_I            R175, R169, 8, LOP3_AND, CTRL_ALU(6)        ; slot & 8
    S_LOP3_I            R171, R171, 1, LOP3_AND, CTRL_ALU(1)        ; half (0..1)
    S_SHF_R_U32_2R      R172, RZ, 27, R172, CTRL_ALU(1)             ; row5 << 5
    S_SHF_R_U32_2R      R174, RZ, 31, R174, CTRL_ALU(1)             ; (slot & 7) << 1
    S_SHF_R_U32_I       R175, R175, 3, CTRL_ALU(4)                  ; (slot & 8) >> 3
    S_LOP3_R            R172, R172, R173, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R174, R174, R175, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R175, R172, R174, LOP3_OR, CTRL_ALU(6)      ; sts_slot (0..63)
    S_SHL_I             R175, R175, 3, CTRL_ALU(6)                  ; sts_slot * 8
    S_IMAD_I            R157, R170, 0x200, R175, CTRL_ALU(6)
    S_IMAD_I            R157, R171, 0x1040, R157, CTRL_ALU(6)
    S_IADD3_I           R157, R157, 0x4080, RZ, CTRL_ALU(1)         ; sts_B0_rd32

    ; --- 3. SMEM LDS offsets: lds_A0 (R158), lds_B0 (R159) ---
    S_SHF_R_U32_I       R170, R147, 6, CTRL_ALU(1)                  ; warp_n (0..3)
    S_SHF_R_U32_I       R171, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R172, R147, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_LOP3_I            R171, R171, 1, LOP3_AND, CTRL_ALU(1)        ; warp_m (0..1)
    S_SHF_R_U32_I       R173, R172, 1, CTRL_ALU(1)
    S_LOP3_I            R174, R172, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R175, R172, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R176, R173, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R177, R173, 12, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R174, R174, R176, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R175, R175, R177, LOP3_OR, CTRL_ALU(6)
    S_SHL_I             R174, R174, 4, CTRL_ALU(1)
    S_SHL_I             R175, R175, 4, CTRL_ALU(6)
    S_IMAD_I            R158, R170, 0x200, R174, CTRL_ALU(1)        ; lds_A0
%if %1 == 0
    S_IMAD_I            R159, R171, 0x200, R175, CTRL_ALU(6)        ; single 256x128: wm*0x200
%else
    S_IMAD_I            R159, R171, 0x100, R175, CTRL_ALU(6)        ; dual 256x(64+64): wm*0x100
%endif
    S_IADD3_I           R159, R159, 0x4080, RZ, CTRL_ALU(6)         ; lds_B0
%endmacro

; Unpack 16 VFP6 E2M3 weights (R80=lo4_0, R81=lo4_1, R82=hi2, R83=sc_u16) -> R84..R91 FP16x2
; Exact Distance-8 non-FTZ HMUL2 (0.0 error across all 64 codes incl. e=0 subnormals!)
; Used in Stage-0 Prologue & Half-N Helper (waits bar 1 on first PRMT if %1 != 0)
%macro DF_P0_UNPACK_VFP6_16 1
    S_PRMT_I            R92, R83, 0x1010, RZ, CTRL_WAIT(%1, 1)      ; S_eff FP16x2
    ; Half 0 (k = 0..7): R80 + R82 -> R84..R87
    S_SHF_R_U32_2R      R168, RZ, 28, R80, CTRL_ALU(1)
    S_SHF_R_U32_2R      R169, RZ, 24, R80, CTRL_ALU(1)
    S_SHF_R_U32_I       R170, R80, 4,      CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 31, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R172, RZ, 30, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 29, R82, CTRL_ALU(1)
    S_LOP3_I            R174, R80,  0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R168, R168, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R169, R169, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R170, R170, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R84, R82,  0x80808080, R174, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R85, R171, 0x80808080, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R86, R172, 0x80808080, R169, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R87, R173, 0x80808080, R170, LOP3_AB_OR_C, CTRL_ALU(3)
    S_HMUL2_R           R84, R84, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R85, R85, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R86, R86, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R87, R87, R92, CTRL_ALU(1)
    ; Half 1 (k = 8..15): R81 + R82 -> R88..R91
    S_SHF_R_U32_2R      R168, RZ, 28, R81, CTRL_ALU(1)
    S_SHF_R_U32_2R      R169, RZ, 24, R81, CTRL_ALU(1)
    S_SHF_R_U32_I       R170, R81, 4,      CTRL_ALU(1)
    S_SHF_R_U32_2R      R175, RZ, 28, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 27, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R172, RZ, 26, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 25, R82, CTRL_ALU(1)
    S_LOP3_I            R174, R81,  0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R168, R168, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R169, R169, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R170, R170, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R88, R175, 0x80808080, R174, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R89, R171, 0x80808080, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R90, R172, 0x80808080, R169, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R91, R173, 0x80808080, R170, LOP3_AB_OR_C, CTRL_ALU(3)
    S_HMUL2_R           R88, R88, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R89, R89, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R90, R90, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R91, R91, R92, CTRL_ALU(9)                  ; all R84..R91 >= 9c -> STS.64!
%endmacro

; Unpack 16 INT8 g=64 weights (R80..R83 = q8[0..3], R92 = sc_u16, R138=+1024h, R145=-1152h) -> R84..R91 FP16x2
%macro DF_P0_UNPACK_I8G64_16 1
    S_PRMT_I            R92, R92, 0x1010, RZ, CTRL_WAIT(%1, 1)      ; S_h2
    S_PRMT_I            R84, R80, 0x5150, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R85, R80, 0x5352, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R86, R81, 0x5150, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R87, R81, 0x5352, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R88, R82, 0x5150, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R89, R82, 0x5352, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R90, R83, 0x5150, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R91, R83, 0x5352, R138, CTRL_ALU(1)         ; R84..R87 >= 6c, R91 -> 6c below!
    S_HADD2_R           R84, R84, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R85, R85, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R86, R86, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R87, R87, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R88, R88, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R89, R89, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R90, R90, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R91, R91, R145, CTRL_ALU(2)                 ; R84..R91 >= 9c -> HMUL2!
    S_HMUL2_R           R84, R84, R92,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R85, R85, R92,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R86, R86, R92,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R87, R87, R92,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R88, R88, R92,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R89, R89, R92,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R90, R90, R92,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R91, R91, R92,  CTRL_ALU(9)                 ; all R84..R91 >= 9c -> STS.64!
%endmacro

; Advance RD32 W walking pointers from k_idx (R136) -> k_idx + 1 (after bar 5 wait!)
; Args: %1 = fmt (0 = VFP6_RD32, 1 = I8G64_RD32)
%macro DF_ADVANCE_WPTR_RD32 1
    S_LOP3_I            R168, R136, 7, LOP3_AND, CTRL_WAIT(32, 1)   ; sub = k_idx & 7 (wait bar 5!)
    S_LOP3_I            R169, R136, 1, LOP3_AND, CTRL_ALU(6)        ; odd = k_idx & 1
    S_ISETP_U32_I       CMP_EQ, P1, R168, 7, CTRL_ALU(1)            ; P1 = (sub == 7)
    S_ISETP_U32_I       CMP_NE, P2, R169, 0, CTRL_ALU(1)            ; P2 = (odd != 0)
%if %1 == 0
    S_MOV_I             R170, 1024, CTRL_ALU(1)
    S_MOV_I             R171, 64,   CTRL_ALU(1)
    S_MOV_I             R172, 6208, CTRL_ALU(6)
    S_SEL_I             R170, R170, 768, P1, CTRL_ALU(1)            ; step_lh (768 or 1024)
    S_SEL_I             R171, R171, 0,   P2, CTRL_ALU(6)            ; step_sc_in (0 or 64)
    S_SEL_R             R171, R172, R171, P1, CTRL_ALU(1)           ; step_sc (0, 64, or 6208)
    S_IADD3_I           R136, R136, 1, RZ, CTRL_ALU(6)              ; k_idx++
    S_IMAD_WIDE_U32_R   R130, R139, R170, R130, CTRL_ALU(1)         ; lo4_ptr += step_lh
    S_IMAD_WIDE_U32_R   R132, R139, R170, R132, CTRL_ALU(1)         ; hi2_ptr += step_lh
    S_IMAD_WIDE_U32_R   R182, R139, R171, R182, CTRL_ALU(6)         ; sc_ptr  += step_sc
%else
    S_MOV_I             R170, 1280, CTRL_ALU(1)
    S_MOV_I             R171, 64,   CTRL_ALU(1)
    S_MOV_I             R172, 8256, CTRL_ALU(6)
    S_SEL_I             R170, R170, 1024, P1, CTRL_ALU(1)           ; step_q8 (1024 or 1280)
    S_SEL_I             R171, R171, 0,    P2, CTRL_ALU(6)           ; step_sc_in (0 or 64)
    S_SEL_R             R171, R172, R171, P1, CTRL_ALU(1)           ; step_sc (0, 64, or 8256)
    S_IADD3_I           R136, R136, 1, RZ, CTRL_ALU(6)              ; k_idx++
    S_IMAD_WIDE_U32_R   R130, R139, R170, R130, CTRL_ALU(1)         ; q8_ptr += step_q8
    S_IMAD_WIDE_U32_R   R132, R139, R171, R132, CTRL_ALU(6)         ; sc_ptr += step_sc
%endif
%endmacro

; Stage-0 Prologue for 256x128 RD32 (fmt: 0=VFP6, 1=I8G64; B1_OFF: 0x100 single, 0x200 dual)
%macro DF_PROLOGUE_STAGE0_256x128 2
    DF_S_R2P            R137, 0x78, CTRL_YLD(12)
    ; Zero OOB X staging registers once (predicated LDG inside K-loop keeps them 0 forever!)
    S_MOV_I             R64, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R65, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R66, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R67, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R68, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R69, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R70, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R71, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R72, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R73, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R74, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R75, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R76, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R77, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R78, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R79, 0, CTRL_ALU(6), PRED_NP6

    ; Walk single X pointer R128:R129 across X0..X3 -> bar 0
    DF_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    DF_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    DF_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    DF_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    DF_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT_YLD(32, 12)
    DF_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(6)

    ; Issue L1-cached RD32 W loads (bar 1, rd=5), advance W ptrs, store X, unpack W, store W!
%if %1 == 0
    S_LDG_E_64          R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E             R82, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E_U16         R83, R182, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_ADVANCE_WPTR_RD32 0
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    DF_P0_UNPACK_VFP6_16 2
%else
    S_LDG_E_128         R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E_U16         R92, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_ADVANCE_WPTR_RD32 1
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    DF_P0_UNPACK_I8G64_16 2
%endif
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_I             R144, DF_STAGE_STRIDE, CTRL_ALU(6)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_ALU(1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(1)
    S_LDS_128           R96,  R142, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R104, R143, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R100, R142, 0x100, CTRL_WR(2, 1)
    S_LDS_128           R108, R143, (%2),  CTRL_WR(2, 2)
%endmacro

; Warp-Gated Half-N Helper Loop (warps 4..7 when bn*256 + 128 >= B: loads SMEM, skips 256 HMMAs!)
; Args: %1 = fmt (0=VFP6, 1=I8G64), %2 = label
%macro DF_KLOOP_HELPER_256x128 2
%2:
    DF_S_R2P            R137, 0x78, CTRL_YLD(12)
    S_ISUB_R            R144, RZ, R144, CTRL_ALU(1)
    DF_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    DF_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    DF_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    DF_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    DF_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT_YLD(32, 12)
    DF_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(6)
%if %1 == 0
    S_LDG_E_64          R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E             R82, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E_U16         R83, R182, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_ADVANCE_WPTR_RD32 0
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    DF_P0_UNPACK_VFP6_16 0
%else
    S_LDG_E_128         R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E_U16         R92, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_ADVANCE_WPTR_RD32 1
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    DF_P0_UNPACK_I8G64_16 0
%endif
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(1)
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

%macro DF_BRANCH_DEAD_HALF_N 1
    S_ISETP_U32_I       CMP_GE, P2, R147, 128, CTRL_YLD(13)
    S_BRA               %%df_not_dead_half, PRED_NP2, CTRL_ALU(5)
    S_LOP3_I            R168, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R168, R168, 8, CTRL_ALU(6)
    S_IADD3_I           R168, R168, 128, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R168, R149, CTRL_YLD(13)
    S_BRA               %1, PRED_P0, CTRL_ALU(5)
%%df_not_dead_half:
%endmacro

; Native Volta HMMA.884.F16.F16 256x128 K-loop (V100-FP6 E2M3 RD32)
%macro DF_KLOOP_256x128_VFP6 2
%2:
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    DF_S_R2P            R137, 0x78, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISUB_R            R144, RZ, R144, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x810, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x410, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x910, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x410 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDG_E_64          R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDG_E             R82, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDG_E_U16         R83, R182, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,  R142, 0x1020, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x820,  CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x1120, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x820 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT(32, 2)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_I            R168, R136, 7, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_I            R169, R136, 1, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_EQ, P3, R168, 7, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_NE, P4, R169, 0, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_MOV_I             R170, 1024, CTRL_ALU(1)
    S_MOV_I             R171, 64,   CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SEL_I             R170, R170, 768, P3, CTRL_ALU(1)
    S_SEL_I             R171, R171, 0,   P4, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_MOV_I             R172, 6208, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SEL_R             R171, R172, R171, P3, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R136, R136,  1, RZ, CTRL_ALU(1)
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R130, R139, R170, R130, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x1830, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0xc30,  CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x1930, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0xc30 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R132, R139, R170, R132, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R182, R139, R171, R182, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_PRMT_I            R92, R83, 0x1010, RZ, CTRL_WAIT(2, 2)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R168, RZ, 28, R80, CTRL_ALU(1)
    S_SHF_R_U32_2R      R169, RZ, 24, R80, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R170, R80, 4,      CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 31, R82, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R172, RZ, 30, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 29, R82, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_I            R174, R80,  0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R168, R168, 0x0f000f00, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_I            R169, R169, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R170, R170, 0x0f000f00, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R84, R82,  0x80808080, R174, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R85, R171, 0x80808080, R168, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R86, R172, 0x80808080, R169, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R87, R173, 0x80808080, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R84, R84, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R85, R85, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,  R142, 0x2040, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1040, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x2140, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1040 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R86, R86, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R87, R87, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R168, RZ, 28, R81, CTRL_ALU(1)
    S_SHF_R_U32_2R      R169, RZ, 24, R81, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R170, R81, 4,      CTRL_ALU(1)
    S_SHF_R_U32_2R      R175, RZ, 28, R82, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R171, RZ, 27, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R172, RZ, 26, R82, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R173, RZ, 25, R82, CTRL_ALU(1)
    S_LOP3_I            R174, R81,  0x0f000f00, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_I            R168, R168, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R169, R169, 0x0f000f00, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_I            R170, R170, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R88, R175, 0x80808080, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R89, R171, 0x80808080, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R90, R172, 0x80808080, R169, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R91, R173, 0x80808080, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R88, R88, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R89, R89, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x2850, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1450, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x2950, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1450 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R90, R90, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R91, R91, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,  R142, 0x3060, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1860, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x3160, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1860 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 2)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x3870, CTRL_WR_RD_WAIT(3, 5, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1c70, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x3970, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1c70 + %1), CTRL_WR_RD_WAIT(3, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISUB_R            R142, R142, R144, CTRL_ALU(1)
    S_ISUB_R            R143, R143, R144, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_BAR_SYNC_DEFER CTRL_ALU(5)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,  R142, 0x0,   CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x0,   CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x100, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x0 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(2, 0, 7, 4, 0)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

; Native Volta HMMA.884.F16.F16 256x128 K-loop (INT8 g=64 RD32)
%macro DF_KLOOP_256x128_I8G64 2
%2:
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    DF_S_R2P            R137, 0x78, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISUB_R            R144, RZ, R144, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x810, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x410, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x910, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x410 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDG_E_128         R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDG_E_U16         R92, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT(32, 2)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,  R142, 0x1020, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x820,  CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x1120, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x820 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_I            R168, R136, 7, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_I            R169, R136, 1, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_EQ, P3, R168, 7, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_NE, P4, R169, 0, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_MOV_I             R170, 1280, CTRL_ALU(1)
    S_MOV_I             R171, 64,   CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SEL_I             R170, R170, 1024, P3, CTRL_ALU(1)
    S_SEL_I             R171, R171, 0,    P4, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_MOV_I             R172, 8256, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SEL_R             R171, R172, R171, P3, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R136, R136,  1, RZ, CTRL_ALU(1)
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R130, R139, R170, R130, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R132, R139, R171, R132, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x1830, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0xc30,  CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x1930, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0xc30 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_PRMT_I            R92, R92, 0x1010, RZ, CTRL_WAIT(2, 2)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_PRMT_I            R84, R80, 0x5150, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R85, R80, 0x5352, R138, (CTRL_ALU(2) | DF_REUSE_C)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_PRMT_I            R86, R81, 0x5150, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R87, R81, 0x5352, R138, (CTRL_ALU(2) | DF_REUSE_C)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_PRMT_I            R88, R82, 0x5150, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R89, R82, 0x5352, R138, (CTRL_ALU(2) | DF_REUSE_C)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_PRMT_I            R90, R83, 0x5150, R138, (CTRL_ALU(1) | DF_REUSE_C)
    S_PRMT_I            R91, R83, 0x5352, R138, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_HADD2_R           R84, R84, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R85, R85, R145, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_HADD2_R           R86, R86, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R87, R87, R145, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_HADD2_R           R88, R88, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R89, R89, R145, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_HADD2_R           R90, R90, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R91, R91, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,  R142, 0x2040, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1040, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x2140, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1040 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R84, R84, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R85, R85, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R86, R86, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R87, R87, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R88, R88, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R89, R89, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R90, R90, R92, (CTRL_ALU(2) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R91, R91, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x2850, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1450, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x2950, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1450 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,  R142, 0x3060, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1860, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x3160, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1860 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 2)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x3870, CTRL_WR_RD_WAIT(3, 5, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1c70, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x3970, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1c70 + %1), CTRL_WR_RD_WAIT(3, 5, 0, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISUB_R            R142, R142, R144, CTRL_ALU(1)
    S_ISUB_R            R143, R143, R144, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_BAR_SYNC_DEFER CTRL_ALU(5)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,  R142, 0x0,   CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x0,   CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x100, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x0 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(2, 0, 7, 4, 0)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

; Final-stage Drain Tail for 256x128 HMMA.884.F16.F16
%macro DF_TAIL_256x128 1
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x810, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x410, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x910, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x410 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x1020, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x820, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x1120, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x820 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x1830, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0xc30, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x1930, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0xc30 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x2040, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1040, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x2140, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1040 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x2850, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1450, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x2950, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1450 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x3060, CTRL_WR_WAIT(2, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1860, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x3160, CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1860 + %1), CTRL_WR(2, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    DF_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x3870, CTRL_WR_WAIT(3, 16, 2)
    DF_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1c70, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x3970, CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1c70 + %1), CTRL_WR(3, 2)
    DF_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, CTRL_ALU(4)
    DF_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, CTRL_ALU(6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_WAIT(28, 10)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; ============================================================================
; SECTION 2: 1-WAY (0 BANK CONFLICT) h884 256x128 EPILOGUES, HSK & SP-TP
; ============================================================================

%macro DF_EP_STAGE_PRECOMP_256x128 1
    S_SHF_R_U32_I       R71, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R70, R147, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R72, R71, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R73, R71, 1, CTRL_ALU(1)
    S_LOP3_I            R74, R71, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R73, R73, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R75, R70, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R76, R70, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R77, R70, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R78, R70, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R168, R70, 4, CTRL_ALU(6)
    S_LOP3_I            R76, R76, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R77, R77, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R78, R78, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R168, R168, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R169, R73, 64, R75, CTRL_ALU(1)
    S_IMAD_I            R170, R76, 4,  R75, CTRL_ALU(1)
%if %1 == 0
    S_IMAD_I            R171, R74, 16, RZ,  CTRL_ALU(6)
%else
    S_IMAD_I            R171, R74, 8,  RZ,  CTRL_ALU(6)
%endif
    S_IMAD_I            R169, R76, 2,  R169, CTRL_ALU(1)
    S_IMAD_I            R170, R77, 8,  R170, CTRL_ALU(1)
    S_IMAD_I            R171, R78, 2,  R171, CTRL_ALU(6)
    S_IMAD_I            R169, R77, 8,  R169, CTRL_ALU(6)
    S_IMAD_I            R169, R168, 16, R169, CTRL_ALU(6)
    S_SHL_I             R169, R169, 8, CTRL_ALU(6)
    %assign _dfi 0
    %rep 8
        %if %1 == 0
            %assign _dfd (((_dfi >> 2) & 1)*8 + ((_dfi >> 1) & 1)*4 + (_dfi & 1))
        %else
            %assign _dfd (((_dfi >> 2) & 1)*16 + ((_dfi >> 1) & 1)*4 + (_dfi & 1))
        %endif
        S_IADD3_I       R172, R171, _dfd, RZ, CTRL_ALU(6)
        S_LOP3_R        R172, R172, R170, LOP3_XOR, CTRL_ALU(6)
        S_IMAD_I        (R112 + _dfi), R172, 8, R169, CTRL_ALU(1)
        %assign _dfi (_dfi + 1)
    %endrep
    S_SHL_I             R172, R71, 12, CTRL_ALU(6)
    %assign _dfh 0
    %rep 2
        %assign _dfm 0
        %rep 4
            %assign _dfsw ((_dfm & 1) | ((_dfm & 2) << 1) | (_dfh << 3))
            S_LOP3_I    R173, R70, _dfsw, LOP3_XOR, CTRL_ALU(6)
            S_IADD3_I   R174, R172, ((_dfh*8 + _dfm) * 256), RZ, CTRL_ALU(6)
            S_IMAD_I    (R120 + _dfh*4 + _dfm), R173, 8, R174, CTRL_ALU(1)
            %assign _dfm (_dfm + 1)
        %endrep
        %assign _dfh (_dfh + 1)
    %endrep
    S_IMAD_I            R79, R71, 16, R67, CTRL_ALU(6)
%endmacro

%macro DF_EP_EMIT_32_STS64 0
    %assign _dfi 0
    %rep 8
        %assign _dfr5 ((_dfi >> 2) & 1)
        %assign _dfr1 ((_dfi >> 1) & 1)
        %assign _dfr4 (_dfi & 1)
        %assign _dfr3 0
        %rep 2
            %assign _dfr2 0
            %rep 2
                %assign _dfreg ((_dfr5 << 5) | (_dfr4 << 4) | (_dfr3 << 3) | (_dfr2 << 2) | (_dfr1 << 1))
                %assign _dfimm ((_dfr3 * 32 + _dfr2 * 4) * 256)
                %if _dfi == 7 && _dfr3 == 1 && _dfr2 == 1
                    S_STS_64 (R112 + _dfi), _dfimm, _dfreg, CTRL_RD(5, 2), PRED_P0
                %else
                    S_STS_64 (R112 + _dfi), _dfimm, _dfreg, CTRL_RD(5, 1), PRED_P0
                %endif
                %assign _dfr2 (_dfr2 + 1)
            %endrep
            %assign _dfr3 (_dfr3 + 1)
        %endrep
        %assign _dfi (_dfi + 1)
    %endrep
%endmacro

%macro DF_EPILOGUE_FP32_256x128 3
    DF_EP_STAGE_PRECOMP_256x128 %1
    S_SHL_I             R168, R70, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R168, 1, R64, CTRL_ALU(1)
    %assign _dfp 0
    %rep 2
        %if _dfp == 0
            S_ISETP_U32_I CMP_EQ, P0, R72, _dfp, CTRL_YLD(13)
        %else
            S_ISETP_U32_I CMP_EQ, P0, R72, _dfp, CTRL_WAIT_YLD(32, 13)
        %endif
        DF_EP_EMIT_32_STS64
        S_BAR_SYNC      CTRL_WAIT(32, 6)
        %assign _dfg 0
        %rep 4
            %assign _dfh (_dfg >> 1)
            %assign _dfm4 ((_dfg & 1) * 4)
            %assign _dflb (R120 + _dfh * 4)
            %if _dfg > 0
                S_LDS_64 R96,  (_dflb + 0), (_dfm4 * 256), CTRL_WR_WAIT(0, 32, 1)
            %else
                S_LDS_64 R96,  (_dflb + 0), (_dfm4 * 256), CTRL_WR(0, 1)
            %endif
            S_LDS_64    R100, (_dflb + 1), (_dfm4 * 256), CTRL_WR(0, 1)
            S_LDS_64    R104, (_dflb + 2), (_dfm4 * 256), CTRL_WR(1, 1)
            S_LDS_64    R108, (_dflb + 3), (_dfm4 * 256), CTRL_WR(1, 2)
            S_IADD3_I   R168, R79, (_dfp*128 + _dfh*8 + _dfm4 + 0), RZ, CTRL_ALU(1)
            S_IADD3_I   R169, R79, (_dfp*128 + _dfh*8 + _dfm4 + 1), RZ, CTRL_ALU(1)
            S_IADD3_I   R170, R79, (_dfp*128 + _dfh*8 + _dfm4 + 2), RZ, CTRL_ALU(1)
            S_IADD3_I   R171, R79, (_dfp*128 + _dfh*8 + _dfm4 + 3), RZ, CTRL_ALU(6)
            S_ISETP_U32_R CMP_LT, P0, R168, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P1, R169, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P2, R170, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P3, R171, R68, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R128, R168, R66, R64, CTRL_WAIT(32, 1)
            S_IMAD_WIDE_U32_R R130, R169, R66, R64, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R132, R170, R66, R64, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R134, R171, R66, R64, CTRL_ALU(6)
            S_F16_TO_F32_H1 R99,  R97,  CTRL_WAIT(3, 1)
            S_F16_TO_F32_H0 R98,  R97,  CTRL_ALU(1)
            S_F16_TO_F32_H1 R97,  R96,  CTRL_ALU(1)
            S_F16_TO_F32_H0 R96,  R96,  CTRL_ALU(1)
            S_F16_TO_F32_H1 R103, R101, CTRL_ALU(1)
            S_F16_TO_F32_H0 R102, R101, CTRL_ALU(1)
            S_F16_TO_F32_H1 R101, R100, CTRL_ALU(1)
            S_F16_TO_F32_H0 R100, R100, CTRL_ALU(1)
            S_F16_TO_F32_H1 R107, R105, CTRL_ALU(1)
            S_F16_TO_F32_H0 R106, R105, CTRL_ALU(1)
            S_F16_TO_F32_H1 R105, R104, CTRL_ALU(1)
            S_F16_TO_F32_H0 R104, R104, CTRL_ALU(1)
            S_F16_TO_F32_H1 R111, R109, CTRL_ALU(1)
            S_F16_TO_F32_H0 R110, R109, CTRL_ALU(1)
            S_F16_TO_F32_H1 R109, R108, CTRL_ALU(1)
            S_F16_TO_F32_H0 R108, R108, CTRL_ALU(9)
            %if %2 != 0
                S_BRA   .%3_st_%[_dfp]_%[_dfg], PRED_NP5, CTRL_ALU(5)
                S_LDG_E_128 R80, R128, 0, CTRL_WR(2, 1), PRED_P0
                S_LDG_E_128 R84, R130, 0, CTRL_WR(2, 1), PRED_P1
                S_LDG_E_128 R88, R132, 0, CTRL_WR(3, 1), PRED_P2
                S_LDG_E_128 R92, R134, 0, CTRL_WR(3, 2), PRED_P3
                S_FADD_R R96,  R96,  R80, CTRL_WAIT(4, 1), PRED_P0
                S_FADD_R R97,  R97,  R81, CTRL_ALU(1), PRED_P0
                S_FADD_R R98,  R98,  R82, CTRL_ALU(1), PRED_P0
                S_FADD_R R99,  R99,  R83, CTRL_ALU(1), PRED_P0
                S_FADD_R R100, R100, R84, CTRL_ALU(1), PRED_P1
                S_FADD_R R101, R101, R85, CTRL_ALU(1), PRED_P1
                S_FADD_R R102, R102, R86, CTRL_ALU(1), PRED_P1
                S_FADD_R R103, R103, R87, CTRL_ALU(1), PRED_P1
                S_FADD_R R104, R104, R88, CTRL_WAIT(8, 1), PRED_P2
                S_FADD_R R105, R105, R89, CTRL_ALU(1), PRED_P2
                S_FADD_R R106, R106, R90, CTRL_ALU(1), PRED_P2
                S_FADD_R R107, R107, R91, CTRL_ALU(1), PRED_P2
                S_FADD_R R108, R108, R92, CTRL_ALU(1), PRED_P3
                S_FADD_R R109, R109, R93, CTRL_ALU(1), PRED_P3
                S_FADD_R R110, R110, R94, CTRL_ALU(1), PRED_P3
                S_FADD_R R111, R111, R95, CTRL_ALU(6), PRED_P3
.%3_st_%[_dfp]_%[_dfg]:
            %endif
            %if _dfg == 3 && _dfp == 0
                S_BAR_SYNC CTRL_ALU(6)
            %endif
            S_STG_E_128 R128, 0, R96,  CTRL_RD(5, 1), PRED_P0
            S_STG_E_128 R130, 0, R100, CTRL_RD(5, 1), PRED_P1
            S_STG_E_128 R132, 0, R104, CTRL_RD(5, 1), PRED_P2
            S_STG_E_128 R134, 0, R108, CTRL_RD(5, 2), PRED_P3
            %assign _dfg (_dfg + 1)
        %endrep
        %assign _dfp (_dfp + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

%macro DF_EPILOGUE_FP16_256x128 0
    DF_EP_STAGE_PRECOMP_256x128 0
    S_SHL_I             R168, R70, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R168, 1, R64, CTRL_ALU(1)
    %assign _dfp 0
    %rep 2
        %if _dfp == 0
            S_ISETP_U32_I CMP_EQ, P0, R72, _dfp, CTRL_YLD(13)
        %else
            S_ISETP_U32_I CMP_EQ, P0, R72, _dfp, CTRL_WAIT_YLD(32, 13)
        %endif
        DF_EP_EMIT_32_STS64
        S_BAR_SYNC      CTRL_WAIT(32, 6)
        %assign _dfg 0
        %rep 4
            %assign _dfh (_dfg >> 1)
            %assign _dfm4 ((_dfg & 1) * 4)
            %assign _dflb (R120 + _dfh * 4)
            %if _dfg > 0
                S_LDS_64 R96,  (_dflb + 0), (_dfm4 * 256), CTRL_WR_WAIT(0, 32, 1)
            %else
                S_LDS_64 R96,  (_dflb + 0), (_dfm4 * 256), CTRL_WR(0, 1)
            %endif
            S_LDS_64    R98,  (_dflb + 1), (_dfm4 * 256), CTRL_WR(0, 1)
            S_LDS_64    R100, (_dflb + 2), (_dfm4 * 256), CTRL_WR(1, 1)
            S_LDS_64    R102, (_dflb + 3), (_dfm4 * 256), CTRL_WR(1, 2)
            S_IADD3_I   R168, R79, (_dfp*128 + _dfh*8 + _dfm4 + 0), RZ, CTRL_ALU(1)
            S_IADD3_I   R169, R79, (_dfp*128 + _dfh*8 + _dfm4 + 1), RZ, CTRL_ALU(1)
            S_IADD3_I   R170, R79, (_dfp*128 + _dfh*8 + _dfm4 + 2), RZ, CTRL_ALU(1)
            S_IADD3_I   R171, R79, (_dfp*128 + _dfh*8 + _dfm4 + 3), RZ, CTRL_ALU(6)
            S_ISETP_U32_R CMP_LT, P0, R168, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P1, R169, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P2, R170, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P3, R171, R68, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R128, R168, R66, R64, CTRL_WAIT(32, 1)
            S_IMAD_WIDE_U32_R R130, R169, R66, R64, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R132, R170, R66, R64, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R134, R171, R66, R64, CTRL_ALU(6)
            %if _dfg == 3 && _dfp == 0
                S_BAR_SYNC CTRL_WAIT(3, 6)
            %else
                S_NOP   CTRL_WAIT(3, 1)
            %endif
            S_STG_E_64  R128, 0, R96,  CTRL_RD(5, 1), PRED_P0
            S_STG_E_64  R130, 0, R98,  CTRL_RD(5, 1), PRED_P1
            S_STG_E_64  R132, 0, R100, CTRL_RD(5, 1), PRED_P2
            S_STG_E_64  R134, 0, R102, CTRL_RD(5, 2), PRED_P3
            %assign _dfg (_dfg + 1)
        %endrep
        %assign _dfp (_dfp + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

%macro DF_EPILOGUE_DUAL_SWIGLU_256x64 0
    %assign _dfg 0
    %rep 16
        S_F16_TO_F32_H0 R80, (_dfg*2 + 0),  CTRL_ALU(1)
        S_F16_TO_F32_H1 R81, (_dfg*2 + 0),  CTRL_ALU(1)
        S_F16_TO_F32_H0 R82, (_dfg*2 + 1),  CTRL_ALU(1)
        S_F16_TO_F32_H1 R83, (_dfg*2 + 1),  CTRL_ALU(1)
        S_F16_TO_F32_H0 R84, (_dfg*2 + 32), CTRL_ALU(1)
        S_F16_TO_F32_H1 R85, (_dfg*2 + 32), CTRL_ALU(1)
        S_F16_TO_F32_H0 R86, (_dfg*2 + 33), CTRL_ALU(1)
        S_F16_TO_F32_H1 R87, (_dfg*2 + 33), CTRL_ALU(9)
        DF_SWIGLU_PACK4_F16 R80, R81, R82, R83, R84, R85, R86, R87, R88, R89, R90, R91, (_dfg*2 + 0), (_dfg*2 + 1)
        %assign _dfg (_dfg + 1)
    %endrep
    S_SHF_R_U32_I       R71, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R70, R147, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R72, R71, 1, CTRL_ALU(1)
    S_LOP3_I            R73, R71, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R75, R70, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R76, R70, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R77, R70, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R78, R70, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R168, R70, 4, CTRL_ALU(6)
    S_LOP3_I            R76, R76, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R77, R77, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R78, R78, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R168, R168, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R169, R72, 64, R75, CTRL_ALU(1)
    S_IMAD_I            R170, R76, 4,  R75, CTRL_ALU(1)
    S_IMAD_I            R171, R73, 8,  RZ,  CTRL_ALU(6)
    S_IMAD_I            R169, R76, 2,  R169, CTRL_ALU(1)
    S_IMAD_I            R170, R77, 8,  R170, CTRL_ALU(1)
    S_IMAD_I            R171, R78, 2,  R171, CTRL_ALU(6)
    S_IMAD_I            R169, R77, 8,  R169, CTRL_ALU(6)
    S_IMAD_I            R169, R168, 16, R169, CTRL_ALU(6)
    S_SHL_I             R169, R169, 7, CTRL_ALU(6)
    %assign _dfi 0
    %rep 4
        %assign _dfd (((_dfi >> 1) & 1)*4 + (_dfi & 1))
        S_IADD3_I       R172, R171, _dfd, RZ, CTRL_ALU(6)
        S_LOP3_R        R172, R172, R170, LOP3_XOR, CTRL_ALU(6)
        S_IMAD_I        (R112 + _dfi), R172, 8, R169, CTRL_ALU(1)
        %assign _dfi (_dfi + 1)
    %endrep
    %assign _dfi 0
    %rep 4
        %assign _dfr1 ((_dfi >> 1) & 1)
        %assign _dfr4 (_dfi & 1)
        %assign _dfr3 0
        %rep 2
            %assign _dfr2 0
            %rep 2
                %assign _dfreg ((_dfr4 << 4) | (_dfr3 << 3) | (_dfr2 << 2) | (_dfr1 << 1))
                %assign _dfimm ((_dfr3 * 32 + _dfr2 * 4) * 128)
                %if _dfi == 3 && _dfr3 == 1 && _dfr2 == 1
                    S_STS_64 (R112 + _dfi), _dfimm, _dfreg, CTRL_RD(5, 2)
                %else
                    S_STS_64 (R112 + _dfi), _dfimm, _dfreg, CTRL_RD(5, 1)
                %endif
                %assign _dfr2 (_dfr2 + 1)
            %endrep
            %assign _dfr3 (_dfr3 + 1)
        %endrep
        %assign _dfi (_dfi + 1)
    %endrep
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R168, R70, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R169, R70, 4, CTRL_ALU(6)
    S_SHL_I             R170, R71, 12, CTRL_ALU(1)
    S_SHL_I             R171, R169, 7, CTRL_ALU(6)
    S_IADD3_R           R170, R170, R171, RZ, CTRL_ALU(6)
    %assign _dfqb 0
    %rep 2
        %assign _dfkb 0
        %rep 2
            S_LOP3_I    R172, R169, ((_dfqb << 3) | (_dfkb << 2)), LOP3_OR, CTRL_ALU(6)
            S_LOP3_R    R172, R168, R172, LOP3_XOR, CTRL_ALU(6)
            S_IMAD_I    (R120 + _dfqb*2 + _dfkb), R172, 8, R170, CTRL_ALU(6)
            %if (_dfqb*8 + _dfkb*2) > 0
                S_IADD3_I (R120 + _dfqb*2 + _dfkb), (R120 + _dfqb*2 + _dfkb), ((_dfqb*8 + _dfkb*2) * 128), RZ, CTRL_ALU(1)
            %endif
            %assign _dfkb (_dfkb + 1)
        %endrep
        %assign _dfqb (_dfqb + 1)
    %endrep
    S_SHL_I             R168, R168, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R168, 1, R64, CTRL_ALU(1)
    S_IMAD_I            R79, R71, 32, R67, CTRL_ALU(6)
    S_IADD3_R           R79, R79, R169, RZ, CTRL_ALU(6)
    %assign _dfq 0
    %rep 4
        %assign _dfqb (_dfq & 1)
        %assign _dfq2 ((_dfq >> 1) * 16 * 128)
        %assign _dfl0 (R120 + _dfqb*2 + 0)
        %assign _dfl1 (R120 + _dfqb*2 + 1)
        %if _dfq > 0
            S_LDS_64    R96,  _dfl0, (_dfq2 + 0),   CTRL_WR_WAIT(0, 32, 1)
        %else
            S_LDS_64    R96,  _dfl0, (_dfq2 + 0),   CTRL_WR(0, 1)
        %endif
        S_LDS_64        R98,  _dfl1, (_dfq2 + 0),   CTRL_WR(0, 1)
        S_LDS_64        R100, _dfl0, (_dfq2 + 512), CTRL_WR(1, 1)
        S_LDS_64        R102, _dfl1, (_dfq2 + 512), CTRL_WR(1, 2)
        S_IADD3_I       R168, R79, (_dfq*8 + 0), RZ, CTRL_ALU(1)
        S_IADD3_I       R169, R79, (_dfq*8 + 2), RZ, CTRL_ALU(1)
        S_IADD3_I       R170, R79, (_dfq*8 + 4), RZ, CTRL_ALU(1)
        S_IADD3_I       R171, R79, (_dfq*8 + 6), RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LT, P0, R168, R68, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P1, R169, R68, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P2, R170, R68, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P3, R171, R68, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R112, R168, R66, R64, CTRL_WAIT(32, 1)
        S_IMAD_WIDE_U32_R R114, R169, R66, R64, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R116, R170, R66, R64, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R118, R171, R66, R64, CTRL_ALU(6)
        S_NOP           CTRL_WAIT(3, 1)
        S_STG_E_64      R112, 0, R96,  CTRL_RD(5, 1), PRED_P0
        S_STG_E_64      R114, 0, R98,  CTRL_RD(5, 1), PRED_P1
        S_STG_E_64      R116, 0, R100, CTRL_RD(5, 1), PRED_P2
        S_STG_E_64      R118, 0, R102, CTRL_RD(5, 2), PRED_P3
        %assign _dfq (_dfq + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

%macro DF_SK_COMPUTE_CTAS 0
    DF_RCP_U32          R110, R166
    S_IMAD_R            R111, R104, R105, RZ, CTRL_ALU(6)
    S_IADD3_R           R112, R111, R105, RZ, CTRL_ALU(1)
    S_IADD3_I           R111, R111, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            R111, R111, R109, RZ, CTRL_ALU(1)
    S_IMAD_R            R112, R112, R109, RZ, CTRL_ALU(6)
    S_IADD3_I           R111, R111, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R112, R112, -1, RZ, CTRL_ALU(6)
    DF_EXACT_DIV_U32    R106, R111, R166, R110, R113, R114
    DF_EXACT_DIV_U32    R107, R112, R166, R110, R113, R114
    S_ISUB_R            R108, R107, R106, CTRL_ALU(6)
    S_IADD3_I           R108, R108, 1, RZ, CTRL_ALU(6)
%endmacro

%macro DF_SK_ATOMIC_ARRIVE 1
    S_NOP               CTRL_WAIT(32, 1)
    DF_S_MEMBAR_ALL_GPU CTRL_ALU(5)
    S_ERRBAR            CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R147, 0, CTRL_YLD(13)
    S_MOV_I             R98, 1, CTRL_ALU(6)
    DF_S_ATOMG_ADD_GPU  R99, R96, R98, CTRL_WR(0, 4), PRED_P1
    S_MOV_I             R100, 0, CTRL_WAIT(1, 6)
    S_STS               R100, 0, R99, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS               R99, R100, 0, CTRL_WR(0, 4)
    S_IADD3_I           R99, R99, 1, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_EQ, P0, R99, R108, CTRL_YLD(13)
    S_BRA               %1, PRED_NP0, CTRL_ALU(5)
    DF_S_STG_E_STRONG_GPU R96, RZ, CTRL_RD(5, 2), PRED_P1
    S_CCTL_IVALL        CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

%macro DF_SP_INIT 4
    S_MOV_R             R179, R168, CTRL_ALU(1)
    S_MOV_C0            R180, %3, CTRL_ALU(1)
    S_MOV_I             R178, 0, CTRL_ALU(1)
    S_MOV_I             R181, 0, CTRL_ALU(1)
    S_MOV_C0            R170, %1, CTRL_ALU(1)
    S_MOV_C0            R171, (%1 + 4), CTRL_ALU(1)
    S_MOV_C0            R172, 0x178, CTRL_ALU(1)
    S_MOV_C0            R173, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R174, R170, R171, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R175, R172, R173, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R174, 0, CTRL_YLD(13)
    S_BRA               .%4_off, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R175, 0, CTRL_YLD(13)
    S_BRA               .%4_off, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R151, 2, CTRL_YLD(13)
    S_BRA               .%4_off, PRED_P0, CTRL_ALU(5)
    S_LDG_E             R174, R172, 60, CTRL_WR_RD_WAIT(0, 5, 0, 2)
    S_MOV_C0            R175, %2, CTRL_ALU(6)
    S_MOV_I             R178, 1, CTRL_WAIT(33, 6)
    S_IMAD_I            R181, R174, 127, R175, CTRL_ALU(6)
.%4_off:
%endmacro

%macro DF_SP_WAIT_AG 2
    S_LOP3_I            R170, R178, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .%2_done, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R147, 0, CTRL_YLD(13)
    S_BRA               .%2_bar, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R170, %1, CTRL_ALU(1)
    S_MOV_C0            R171, (%1 + 4), CTRL_ALU(6)
.%2_spin:
    S_LDG_E_STRONG_SYS  R172, R170, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R172, R181, CTRL_WAIT_YLD(1, 13)
    S_BRA               .%2_bar, PRED_NP1, CTRL_ALU(5)
    %rep 16
        S_NOP           CTRL_YLD(15)
    %endrep
    S_BRA               .%2_spin, PRED_PT, CTRL_ALU(5)
.%2_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_CCTL_IVALL        CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LOP3_I            R178, R178, 2, LOP3_OR, CTRL_ALU(6)
.%2_done:
%endmacro

%macro DF_LOAD_BATCH_B 5
    S_MOV_C0            %3, 0x178, CTRL_ALU(1)
    S_MOV_C0            %4, 0x17c, CTRL_ALU(1)
    S_MOV_C0            %1, %2,    CTRL_ALU(6)
    S_LOP3_R            %5, %3, %4, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, %5, 0, CTRL_YLD(13)
    S_LDG_E             %1, %3, 16, CTRL_WR(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)
%endmacro

; Resolve 1/2/3-way CTA-fused segment for homogeneous RD32 single GEMM
%macro DF_RESOLVE_SEG_SINGLE 0
    S_MOV_C0            R172, 0x160, CTRL_ALU(1)
    S_MOV_C0            R173, 0x164, CTRL_ALU(1)
    S_MOV_C0            R170, 0x168, CTRL_ALU(1)
    S_MOV_C0            R171, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R76,  0x180, CTRL_ALU(1)
    S_MOV_C0            R174, 0x190, CTRL_ALU(1)
    S_MOV_C0            R77,  0x1b0, CTRL_ALU(1)
    S_MOV_C0            R78,  0x1b4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R174, 0, CTRL_YLD(13)
    S_SEL_R             R174, R174, R76, P0, CTRL_ALU(1)
    S_MOV_R             R175, R168, CTRL_ALU(1)

    S_ISETP_U32_I       CMP_NE, P0, R77, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R168, R77, CTRL_ALU(1)
    S_MOV_I             R82, 1, CTRL_YLD(13)
    S_SEL_R             R80, R82, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R81, R82, RZ, P1, CTRL_ALU(6)
    S_LOP3_R            R80, R80, R81, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R80, 0, CTRL_YLD(13)

    S_MOV_C0            R83, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R84, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R85, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R86, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R87, 0x1c8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R87, 0, CTRL_YLD(13)
    S_SEL_R             R87, R87, R76, P0, CTRL_ALU(1)
    S_ISUB_R            R88, R168, R77, CTRL_ALU(6)
    S_SEL_R             R170, R83, R170, P2, CTRL_ALU(1)
    S_SEL_R             R171, R84, R171, P2, CTRL_ALU(1)
    S_SEL_R             R172, R85, R172, P2, CTRL_ALU(1)
    S_SEL_R             R173, R86, R173, P2, CTRL_ALU(1)
    S_SEL_R             R174, R87, R174, P2, CTRL_ALU(1)
    S_SEL_R             R175, R88, R175, P2, CTRL_ALU(1)

    S_ISETP_U32_I       CMP_NE, P0, R78, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R168, R78, CTRL_YLD(13)
    S_SEL_R             R80, R82, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R81, R82, RZ, P1, CTRL_ALU(6)
    S_LOP3_R            R80, R80, R81, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R80, 0, CTRL_YLD(13)

    S_MOV_C0            R83, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R84, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R85, 0x1d8, CTRL_ALU(1)
    S_MOV_C0            R86, 0x1dc, CTRL_ALU(1)
    S_MOV_C0            R87, 0x1e0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R87, 0, CTRL_YLD(13)
    S_SEL_R             R87, R87, R76, P0, CTRL_ALU(1)
    S_ISUB_R            R88, R168, R78, CTRL_ALU(6)
    S_SEL_R             R170, R83, R170, P3, CTRL_ALU(1)
    S_SEL_R             R171, R84, R171, P3, CTRL_ALU(1)
    S_SEL_R             R172, R85, R172, P3, CTRL_ALU(1)
    S_SEL_R             R173, R86, R173, P3, CTRL_ALU(1)
    S_SEL_R             R174, R87, R174, P3, CTRL_ALU(1)
    S_SEL_R             R175, R88, R175, P3, CTRL_ALU(1)
%endmacro

; Setup X & RD32 W walking pointers for Single 256x128 (fmt: 0=VFP6_RD32, 1=I8G64_RD32)
%macro DF_SETUP_XW_SINGLE_RD32 1
    DF_ZERO_ACC_64
%if %1 == 1
    S_MOV_I             R138, DF_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R145, DF_F16X2_NEG_1152, CTRL_ALU(1)
%endif
    S_MOV_I             R139, 1, CTRL_ALU(1)
    S_MOV_R             R140, R156, CTRL_ALU(1)                     ; sts_A0
    S_MOV_R             R141, R157, CTRL_ALU(1)                     ; sts_B0_rd32
    S_MOV_R             R142, R158, CTRL_ALU(1)                     ; lds_A0
    S_MOV_R             R143, R159, CTRL_ALU(1)                     ; lds_B0
    S_MOV_R             R136, R97,  CTRL_ALU(1)                     ; k_idx = k_start
    S_IADD3_I           R146, R98, -1, RZ, CTRL_ALU(1)              ; k_rem = k_len - 1

    ; X bounds predicates P3..P6 -> R137 byte 0
    S_IMAD_I            R101, R96, 256, R160, CTRL_ALU(6)
    S_IADD3_I           R102, R101, 64,  RZ, CTRL_ALU(1)
    S_IADD3_I           R103, R101, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R104, R101, 192, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R101, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R102, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R103, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, R104, R149, CTRL_YLD(13)
    DF_S_P2R            R137, RZ, 0x78, CTRL_ALU(6)

    ; Walking X ptr R128:R129
    S_MOV_C0            R128, 0x170, CTRL_ALU(1)
    S_MOV_C0            R129, 0x174, CTRL_ALU(1)
    S_SHL_I             R105, R97, 6, CTRL_ALU(1)
    S_SHL_I             R106, R161, 4, CTRL_ALU(6)
    S_IADD3_R           R105, R105, R106, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R128, R101, R100, R128, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R105, 1,    R128, CTRL_ALU(1)
    S_SHL_I             R134, R100, 6, CTRL_ALU(6)
    S_IMAD_I            R106, R134, 3, RZ, CTRL_ALU(6)
    S_MOV_I             R107, 64, CTRL_ALU(6)
    S_ISUB_R            R135, R107, R106, CTRL_ALU(1)

    ; RD32 tile addressing: warp = tid>>5, slot = tid&31, sub_tile = warp&1, half = (warp>>1)&1, row5 = warp>>2
    S_SHF_R_U32_I       R108, R147, 5, CTRL_ALU(1)                  ; warp (0..7)
    S_LOP3_I            R109, R147, 31, LOP3_AND, CTRL_ALU(1)       ; slot (0..31)
    S_SHF_R_U32_I       R110, R99, 3, CTRL_ALU(1)                   ; n_sb = K_tiles >> 3
    S_SHF_R_U32_I       R111, R97, 3, CTRL_ALU(1)                   ; sb_start = k_start >> 3
    S_LOP3_I            R112, R97, 7, LOP3_AND, CTRL_ALU(6)         ; sub_start = k_start & 7
    S_LOP3_I            R113, R108, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0..1)
    S_SHF_R_U32_I       R114, R108, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R115, R108, 2, CTRL_ALU(1)                  ; row5 (0..1)
    S_SHF_R_U32_I       R116, R112, 1, CTRL_ALU(6)                  ; grp_start = sub_start >> 1
    S_LOP3_I            R114, R114, 1, LOP3_AND, CTRL_ALU(1)        ; half (0..1)
    ; bm32 = bm_local*4 + sub_tile*2 + row5
    S_IMAD_I            R117, R113, 2, R115, CTRL_ALU(6)
    S_IMAD_I            R117, R175, 4, R117, CTRL_ALU(6)            ; bm32
    S_IMAD_R            R118, R117, R110, R111, CTRL_ALU(6)         ; tile_idx = bm32 * n_sb + sb_start
%if %1 == 0
    ; VFP6_RD32 (6400 B/tile): lo4(R130:131), hi2(R132:133), sc(R182:183)
    S_IMAD_WIDE_U32_I   R120, R118, 6400, R170, CTRL_ALU(1)         ; tile_base
    S_SHF_R_U32_2R      R122, RZ, 28, R109, CTRL_ALU(1)             ; slot * 16
    S_SHF_R_U32_2R      R123, RZ, 29, R109, CTRL_ALU(1)             ; slot * 8
    S_SHF_R_U32_2R      R124, RZ, 31, R109, CTRL_ALU(1)             ; slot * 2
    S_SHF_R_U32_2R      R125, RZ, 29, R114, CTRL_ALU(1)             ; half * 8
    S_SHF_R_U32_2R      R126, RZ, 30, R114, CTRL_ALU(6)             ; half * 4
    S_IADD3_R           R122, R122, R125, RZ, CTRL_ALU(1)           ; slot*16 + half*8
    S_IADD3_R           R123, R123, R126, RZ, CTRL_ALU(6)           ; slot*8  + half*4
    S_IMAD_I            R122, R112, 768, R122, CTRL_ALU(1)          ; lo4_off
    S_IMAD_I            R123, R112, 768, R123, CTRL_ALU(1)          ; hi2_off - 512
    S_IMAD_I            R124, R116, 64,  R124, CTRL_ALU(6)          ; sc_off - 6144
    S_IADD3_I           R123, R123, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R124, R124, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R122, 1, R120, CTRL_ALU(1)            ; lo4_ptr
    S_IMAD_WIDE_U32_I   R132, R123, 1, R120, CTRL_ALU(1)            ; hi2_ptr
    S_IMAD_WIDE_U32_I   R182, R124, 1, R120, CTRL_ALU(6)            ; sc_ptr
%else
    ; I8G64_RD32 (8448 B/tile): q8(R130:131), sc(R132:133)
    S_IMAD_WIDE_U32_I   R120, R118, 8448, R170, CTRL_ALU(1)         ; tile_base
    S_SHF_R_U32_2R      R122, RZ, 27, R109, CTRL_ALU(1)             ; slot * 32
    S_SHF_R_U32_2R      R124, RZ, 31, R109, CTRL_ALU(1)             ; slot * 2
    S_SHF_R_U32_2R      R125, RZ, 28, R114, CTRL_ALU(6)             ; half * 16
    S_IADD3_R           R122, R122, R125, RZ, CTRL_ALU(6)           ; slot*32 + half*16
    S_IMAD_I            R122, R112, 1024, R122, CTRL_ALU(1)         ; q8_off
    S_IMAD_I            R124, R116, 64,   R124, CTRL_ALU(6)         ; sc_off - 8192
    S_IADD3_I           R124, R124, 8192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R122, 1, R120, CTRL_ALU(1)            ; q8_ptr
    S_IMAD_WIDE_U32_I   R132, R124, 1, R120, CTRL_ALU(6)            ; sc_ptr
%endif
%endmacro

; Setup X & VFP6_RD32 W walking pointers for Dual 256x(64 gate + 64 up) SwiGLU
%macro DF_SETUP_XW_DUAL_VFP6 0
    DF_ZERO_ACC_64
    S_MOV_I             R139, 1, CTRL_ALU(1)
    S_MOV_R             R140, R156, CTRL_ALU(1)
    S_MOV_R             R141, R157, CTRL_ALU(1)
    S_MOV_R             R142, R158, CTRL_ALU(1)
    S_MOV_R             R143, R159, CTRL_ALU(1)
    S_MOV_R             R136, R97,  CTRL_ALU(1)                     ; k_idx = k_start
    S_IADD3_I           R146, R98, -1, RZ, CTRL_ALU(1)              ; k_rem = k_len - 1

    ; X bounds predicates P3..P6 -> R137 byte 0
    S_IMAD_I            R101, R96, 256, R160, CTRL_ALU(6)
    S_IADD3_I           R102, R101, 64,  RZ, CTRL_ALU(1)
    S_IADD3_I           R103, R101, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R104, R101, 192, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R101, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R102, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R103, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, R104, R149, CTRL_YLD(13)
    DF_S_P2R            R137, RZ, 0x78, CTRL_ALU(6)

    ; Walking X ptr R128:R129
    S_MOV_C0            R128, 0x170, CTRL_ALU(1)
    S_MOV_C0            R129, 0x174, CTRL_ALU(1)
    S_SHL_I             R105, R97, 6, CTRL_ALU(1)
    S_SHL_I             R106, R161, 4, CTRL_ALU(6)
    S_IADD3_R           R105, R105, R106, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R128, R101, R100, R128, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R105, 1,    R128, CTRL_ALU(1)
    S_SHL_I             R134, R100, 6, CTRL_ALU(6)
    S_IMAD_I            R106, R134, 3, RZ, CTRL_ALU(6)
    S_MOV_I             R107, 64, CTRL_ALU(6)
    S_ISUB_R            R135, R107, R106, CTRL_ALU(1)

    ; RD32 tile addressing: sub_tile==0 -> W_gate_va(0x168), sub_tile==1 -> W_up_va(0x190)
    S_SHF_R_U32_I       R108, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R109, R147, 31, LOP3_AND, CTRL_ALU(1)       ; slot
    S_SHF_R_U32_I       R110, R152, 3, CTRL_ALU(1)                  ; n_sb = K_tiles >> 3
    S_SHF_R_U32_I       R111, R97,  3, CTRL_ALU(1)                  ; sb_start
    S_LOP3_I            R112, R97,  7, LOP3_AND, CTRL_ALU(6)        ; sub_start
    S_LOP3_I            R113, R108, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0=gate, 1=up)
    S_SHF_R_U32_I       R114, R108, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R115, R108, 2, CTRL_ALU(1)                  ; row5 (0..1)
    S_SHF_R_U32_I       R116, R112, 1, CTRL_ALU(6)                  ; grp_start
    S_ISETP_U32_I       CMP_EQ, P0, R113, 0, CTRL_ALU(1)            ; P0 = (sub_tile == 0)
    S_LOP3_I            R114, R114, 1, LOP3_AND, CTRL_ALU(1)        ; half
    S_MOV_C0            R120, 0x168, CTRL_ALU(1)                    ; W_gate_va
    S_MOV_C0            R121, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R122, 0x190, CTRL_ALU(1)                    ; W_up_va
    S_MOV_C0            R123, 0x194, CTRL_ALU(6)
    S_SEL_R             R120, R120, R122, P0, CTRL_ALU(1)
    S_SEL_R             R121, R121, R123, P0, CTRL_ALU(1)
    ; bm32 = bm*2 + row5
    S_IMAD_I            R117, R99,  2, R115, CTRL_ALU(6)
    S_IMAD_R            R118, R117, R110, R111, CTRL_ALU(6)         ; tile_idx
    S_IMAD_WIDE_U32_I   R120, R118, 6400, R120, CTRL_ALU(1)         ; tile_base
    S_SHF_R_U32_2R      R122, RZ, 28, R109, CTRL_ALU(1)             ; slot * 16
    S_SHF_R_U32_2R      R123, RZ, 29, R109, CTRL_ALU(1)             ; slot * 8
    S_SHF_R_U32_2R      R124, RZ, 31, R109, CTRL_ALU(1)             ; slot * 2
    S_SHF_R_U32_2R      R125, RZ, 29, R114, CTRL_ALU(1)             ; half * 8
    S_SHF_R_U32_2R      R126, RZ, 30, R114, CTRL_ALU(6)             ; half * 4
    S_IADD3_R           R122, R122, R125, RZ, CTRL_ALU(1)
    S_IADD3_R           R123, R123, R126, RZ, CTRL_ALU(6)
    S_IMAD_I            R122, R112, 768, R122, CTRL_ALU(1)
    S_IMAD_I            R123, R112, 768, R123, CTRL_ALU(1)
    S_IMAD_I            R124, R116, 64,  R124, CTRL_ALU(6)
    S_IADD3_I           R123, R123, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R124, R124, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R122, 1, R120, CTRL_ALU(1)            ; lo4_ptr
    S_IMAD_WIDE_U32_I   R132, R123, 1, R120, CTRL_ALU(1)            ; hi2_ptr
    S_IMAD_WIDE_U32_I   R182, R124, 1, R120, CTRL_ALU(6)            ; sc_ptr
%endmacro

%macro DF_DIRECT_EPILOGUE_SINGLE 2
    S_MOV_C0            R101, 0x18c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P6, R101, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R101, 1, CTRL_YLD(13)
    S_SHL_I             R67, R96, 8, CTRL_ALU(1)
    S_MOV_R             R68, R149, CTRL_ALU(1)
    S_BRA               .%1_epf16, PRED_P6, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R64, R175, 512, R172, CTRL_ALU(1)
    S_SHL_I             R66, R174, 2, CTRL_ALU(6)
    DF_EPILOGUE_FP32_256x128 0, 1, %1_ep32
    S_BRA               %2, PRED_PT, CTRL_ALU(5)
.%1_epf16:
    S_IMAD_WIDE_U32_I   R64, R175, 256, R172, CTRL_ALU(1)
    S_SHL_I             R66, R174, 1, CTRL_ALU(6)
    DF_EPILOGUE_FP16_256x128
    S_BRA               %2, PRED_PT, CTRL_ALU(5)
%endmacro

%macro DF_SK_REDUCE_SINGLE 1
    S_MOV_R             R136, R106, CTRL_ALU(1)
    S_MOV_R             R137, R107, CTRL_ALU(1)
    S_SHF_R_U32_I       R168, R167, 16, CTRL_ALU(6)
    DF_RESOLVE_SEG_SINGLE
    S_LOP3_I            R128, R167, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R129, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R130, 0x198, CTRL_ALU(1)
    S_MOV_C0            R131, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R132, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R133, 0x1a4, CTRL_ALU(6)
    S_SHF_R_U32_I       R134, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R135, R147, 31, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R138, R128, 8, CTRL_ALU(6)
    S_ISUB_R            R139, R149, R138, CTRL_ALU(6)
    S_MOV_I             R127, 256, CTRL_ALU(6)
    S_IMIN_U32_R        R139, R139, R127, CTRL_ALU(1)
    S_SHL_I             R123, R134, 5, CTRL_ALU(6)
    S_IADD3_I           R122, R123, 32, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R122, R122, R139, CTRL_ALU(6)
    S_LOP3_R            R126, R132, R133, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R126, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R129, 0, CTRL_YLD(13)
    S_MOV_I             R125, 1, CTRL_ALU(6)
    S_SEL_R             R126, R125, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R127, R125, RZ, P1, CTRL_ALU(6)
    S_LOP3_R            R126, R126, R127, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R126, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R129, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R129, 2, CTRL_YLD(13)
    S_IMAD_I            R124, R175, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R124, R135, 4, R124, CTRL_ALU(6)
    S_SHL_I             R125, R124, 1, CTRL_ALU(1)
    S_SHL_I             R126, R124, 2, CTRL_ALU(6)
    S_SEL_R             R125, R125, R126, P6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R140, R125, 1, R172, CTRL_ALU(1)
    S_SHL_I             R125, R174, 1, CTRL_ALU(1)
    S_SHL_I             R126, R174, 2, CTRL_ALU(6)
    S_SEL_R             R142, R125, R126, P6, CTRL_ALU(6)
    S_SHL_I             R127, R135, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R144, R163, 131072, R132, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R144, R127, 1, R144, CTRL_ALU(1)
    S_IADD3_I           R136, R136, 1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R182, R136, 131072, R130, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R182, R127, 1, R182, CTRL_ALU(1)
    S_ISUB_R            R137, R137, R136, CTRL_ALU(6)
    S_IADD3_I           R137, R137, 1, RZ, CTRL_ALU(6)

.%1_row8_lp:
    S_IADD3_I           R108, R123, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R108, R122, CTRL_YLD(13)
    S_BRA               .%1_row_lp, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R100, R138, R123, RZ, CTRL_ALU(6)
    S_IADD3_I           R101, R100, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R102, R100, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R103, R100, 3, RZ, CTRL_ALU(1)
    S_IADD3_I           R104, R100, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R105, R100, 5, RZ, CTRL_ALU(1)
    S_IADD3_I           R106, R100, 6, RZ, CTRL_ALU(1)
    S_IADD3_I           R107, R100, 7, RZ, CTRL_ALU(6)
    %assign _dfr 0
    %rep 8
        S_IMAD_WIDE_U32_R R%[64+_dfr*2], R%[100+_dfr], R142, R140, CTRL_ALU(1)
        %assign _dfr (_dfr + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R112, R123, 512, R144, CTRL_ALU(6)
    S_MOV_I             R117, 1, CTRL_ALU(6)
    %assign _dfr 0
    %rep 8
        S_IMAD_WIDE_U32_I R%[80+_dfr*2], R117, _dfr*512, R112, CTRL_ALU(1)
        %assign _dfr (_dfr + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _dfr 0
    %rep 8
        S_SEL_R         R%[80+_dfr*2],   R%[64+_dfr*2],   R%[80+_dfr*2],   P4, CTRL_ALU(1)
        S_SEL_R         R%[80+_dfr*2+1], R%[64+_dfr*2+1], R%[80+_dfr*2+1], P4, CTRL_ALU(1)
        %assign _dfr (_dfr + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R114, R123, 512, R182, CTRL_ALU(6)
    S_MOV_I             R116, 0, CTRL_ALU(6)
    %assign _dfr 0
    %rep 8
        %if _dfr == 7
            DF_S_LDG_E_128_STRONG_GPU R%[_dfr*4], R%[80+_dfr*2], 0, CTRL_WR(0, 2)
        %else
            DF_S_LDG_E_128_STRONG_GPU R%[_dfr*4], R%[80+_dfr*2], 0, CTRL_WR(0, 1)
        %endif
        %assign _dfr (_dfr + 1)
    %endrep
.%1_p8_lp:
    %assign _dfr 0
    %rep 8
        %if _dfr == 7
            DF_S_LDG_E_128_STRONG_GPU R%[32+_dfr*4], R114, _dfr*512, CTRL_WR_RD_WAIT(1, 5, 0, 2)
        %else
            DF_S_LDG_E_128_STRONG_GPU R%[32+_dfr*4], R114, _dfr*512, CTRL_WR_RD_WAIT(1, 5, 0, 1)
        %endif
        %assign _dfr (_dfr + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R114, R117, 131072, R114, CTRL_WAIT(32, 1)
    S_IADD3_I           R116, R116, 1, RZ, CTRL_ALU(1)
    S_FADD_R            R0, R0, R32, CTRL_WAIT(3, 1)
    %assign _dfj 1
    %rep 31
        %if _dfj == 31
            S_FADD_R    R%[_dfj], R%[_dfj], R%[32+_dfj], CTRL_ALU(6)
        %else
            S_FADD_R    R%[_dfj], R%[_dfj], R%[32+_dfj], CTRL_ALU(1)
        %endif
        %assign _dfj (_dfj + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R116, R137, CTRL_YLD(13)
    S_BRA               .%1_p8_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .%1_wr8_f16, PRED_P6, CTRL_ALU(5)
    S_BRA               .%1_wr8_f32, PRED_NP5, CTRL_ALU(5)
    %assign _dfr 0
    %rep 8
        %if _dfr == 7
            S_LDG_E_128 R%[32+_dfr*4], R%[64+_dfr*2], 0, CTRL_WR(0, 2)
        %else
            S_LDG_E_128 R%[32+_dfr*4], R%[64+_dfr*2], 0, CTRL_WR(0, 1)
        %endif
        %assign _dfr (_dfr + 1)
    %endrep
    S_FADD_R            R0, R0, R32, CTRL_WAIT(1, 1)
    %assign _dfj 1
    %rep 31
        %if _dfj == 31
            S_FADD_R    R%[_dfj], R%[_dfj], R%[32+_dfj], CTRL_ALU(8)
        %else
            S_FADD_R    R%[_dfj], R%[_dfj], R%[32+_dfj], CTRL_ALU(1)
        %endif
        %assign _dfj (_dfj + 1)
    %endrep
.%1_wr8_f32:
    %assign _dfr 0
    %rep 8
        %if _dfr == 7
            S_STG_E_128 R%[64+_dfr*2], 0, R%[_dfr*4], CTRL_RD(5, 2)
        %else
            S_STG_E_128 R%[64+_dfr*2], 0, R%[_dfr*4], CTRL_RD(5, 1)
        %endif
        %assign _dfr (_dfr + 1)
    %endrep
    S_BRA               .%1_r8_nxt, PRED_PT, CTRL_ALU(5)
.%1_wr8_f16:
    %assign _dfr 0
    %rep 8
        DF_PACK4_F16    R%[_dfr*4], R%[_dfr*4+1], R%[_dfr*4+2], R%[_dfr*4+3], R32, R33, R34, R35, R%[40+_dfr*2], R%[40+_dfr*2+1]
        %assign _dfr (_dfr + 1)
    %endrep
    %assign _dfr 0
    %rep 8
        %if _dfr == 7
            S_STG_E_64  R%[64+_dfr*2], 0, R%[40+_dfr*2], CTRL_RD(5, 2)
        %else
            S_STG_E_64  R%[64+_dfr*2], 0, R%[40+_dfr*2], CTRL_RD(5, 1)
        %endif
        %assign _dfr (_dfr + 1)
    %endrep
.%1_r8_nxt:
    S_IADD3_I           R123, R123, 8, RZ, CTRL_WAIT(32, 6)
    S_BRA               .%1_row8_lp, PRED_PT, CTRL_ALU(5)

.%1_row_lp:
    S_ISETP_U32_R       CMP_GE, P0, R123, R122, CTRL_YLD(13)
    S_BRA               .%1_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R110, R138, R123, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R108, R110, R142, R140, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R112, R123, 512, R144, CTRL_ALU(6)
    S_SEL_R             R112, R108, R112, P4, CTRL_ALU(1)
    S_SEL_R             R113, R109, R113, P4, CTRL_ALU(6)
    DF_S_LDG_E_128_STRONG_GPU R0, R112, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R114, R123, 512, R182, CTRL_ALU(1)
    S_MOV_I             R116, 0, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
.%1_peer_lp:
    S_ISETP_U32_R       CMP_GE, P0, R116, R137, CTRL_YLD(13)
    S_BRA               .%1_peer_dn, PRED_P0, CTRL_ALU(5)
    DF_S_LDG_E_128_STRONG_GPU R4, R114, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2)
    S_MOV_I             R117, 1, CTRL_WAIT(32, 6)
    S_IMAD_WIDE_U32_I   R114, R117, 131072, R114, CTRL_ALU(1)
    S_IADD3_I           R116, R116, 1, RZ, CTRL_ALU(1)
    S_FADD_R            R0, R0, R4, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R5, CTRL_ALU(1)
    S_FADD_R            R2, R2, R6, CTRL_ALU(1)
    S_FADD_R            R3, R3, R7, CTRL_ALU(6)
    S_BRA               .%1_peer_lp, PRED_PT, CTRL_ALU(5)
.%1_peer_dn:
    S_BRA               .%1_wr_f16, PRED_P6, CTRL_ALU(5)
    S_BRA               .%1_wr_f32, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R4, R108, 0, CTRL_WR(0, 2)
    S_FADD_R            R0, R0, R4, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R5, CTRL_ALU(1)
    S_FADD_R            R2, R2, R6, CTRL_ALU(1)
    S_FADD_R            R3, R3, R7, CTRL_ALU(8)
.%1_wr_f32:
    S_STG_E_128         R108, 0, R0, CTRL_RD(5, 2)
    S_BRA               .%1_row_nxt, PRED_PT, CTRL_ALU(5)
.%1_wr_f16:
    DF_PACK4_F16        R0, R1, R2, R3, R4, R5, R6, R7, R8, R9
    S_STG_E_64          R108, 0, R8, CTRL_RD(5, 2)
.%1_row_nxt:
    S_IADD3_I           R123, R123, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .%1_row_lp, PRED_PT, CTRL_ALU(5)
.%1_done:
%endmacro

%macro DF_SK_REDUCE_DUAL 1
    S_MOV_R             R132, R106, CTRL_ALU(1)
    S_MOV_R             R133, R107, CTRL_ALU(1)
    S_LOP3_I            R124, R167, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R125, R167, 16, CTRL_ALU(1)
    S_MOV_C0            R126, 0x198, CTRL_ALU(1)
    S_MOV_C0            R127, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R128, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R129, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R136, 0x160, CTRL_ALU(1)
    S_MOV_C0            R137, 0x164, CTRL_ALU(1)
    S_MOV_C0            R138, 0x180, CTRL_ALU(1)
    S_MOV_C0            R139, 0x18c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R139, 0, CTRL_YLD(13)
    S_SEL_R             R138, R139, R138, P0, CTRL_ALU(6)
    S_SHL_I             R138, R138, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R130, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R131, R147, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R122, R131, 4, CTRL_ALU(1)
    S_LOP3_I            R123, R131, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R134, R124, 8, CTRL_ALU(6)
    S_ISUB_R            R135, R149, R134, CTRL_ALU(6)
    S_MOV_I             R121, 256, CTRL_ALU(6)
    S_IMIN_U32_R        R135, R135, R121, CTRL_ALU(1)
    S_IMAD_I            R120, R125, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R120, R123, 8, R120, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R136, R120, 1, R136, CTRL_ALU(1)
    S_SHL_I             R121, R123, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R140, R163, 131072, R128, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R140, R121, 1, R140, CTRL_ALU(1)
    S_IADD3_I           R132, R132, 1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R142, R132, 131072, R126, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R142, R121, 1, R142, CTRL_ALU(1)
    S_ISUB_R            R133, R133, R132, CTRL_ALU(6)
    S_IADD3_I           R133, R133, 1, RZ, CTRL_ALU(1)
    S_IMAD_I            R119, R130, 32, R122, CTRL_ALU(1)
    S_MOV_I             R118, 0, CTRL_ALU(6)

.%1_row4_lp:
    S_IADD3_I           R104, R118, 4, RZ, CTRL_ALU(1)
    S_LOP3_I            R105, R119, 1, LOP3_OR, CTRL_ALU(6)
    S_IADD3_I           R105, R105, 6, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R104, 16, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R105, R135, CTRL_YLD(13)
    S_BRA               .%1_row_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .%1_row_lp, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R108, R119, 512, R140, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R110, R119, 512, R142, CTRL_ALU(1)
    S_MOV_I             R112, 0, CTRL_ALU(1)
    S_MOV_I             R113, 1, CTRL_ALU(6)
    %assign _dfr 0
    %rep 4
        DF_S_LDG_E_128_STRONG_GPU R%[_dfr*4],    R108, _dfr*1024, CTRL_WR(0, 1)
        %if _dfr == 3
            DF_S_LDG_E_128_STRONG_GPU R%[16+_dfr*4], R108, _dfr*1024 + 256, CTRL_WR(0, 2)
        %else
            DF_S_LDG_E_128_STRONG_GPU R%[16+_dfr*4], R108, _dfr*1024 + 256, CTRL_WR(0, 1)
        %endif
        %assign _dfr (_dfr + 1)
    %endrep
.%1_p4_lp:
    %assign _dfr 0
    %rep 4
        DF_S_LDG_E_128_STRONG_GPU R%[32+_dfr*4], R110, _dfr*1024, CTRL_WR_RD_WAIT(1, 5, 0, 1)
        %if _dfr == 3
            DF_S_LDG_E_128_STRONG_GPU R%[48+_dfr*4], R110, _dfr*1024 + 256, CTRL_WR_RD_WAIT(1, 5, 0, 2)
        %else
            DF_S_LDG_E_128_STRONG_GPU R%[48+_dfr*4], R110, _dfr*1024 + 256, CTRL_WR_RD_WAIT(1, 5, 0, 1)
        %endif
        %assign _dfr (_dfr + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R110, R113, 131072, R110, CTRL_WAIT(32, 1)
    S_IADD3_I           R112, R112, 1, RZ, CTRL_ALU(1)
    S_FADD_R            R0, R0, R32, CTRL_WAIT(3, 1)
    %assign _dfj 1
    %rep 31
        %if _dfj == 31
            S_FADD_R    R%[_dfj], R%[_dfj], R%[32+_dfj], CTRL_ALU(6)
        %else
            S_FADD_R    R%[_dfj], R%[_dfj], R%[32+_dfj], CTRL_ALU(1)
        %endif
        %assign _dfj (_dfj + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R112, R133, CTRL_YLD(13)
    S_BRA               .%1_p4_lp, PRED_P0, CTRL_ALU(5)
    %assign _dfj 0
    %rep 16
        %if _dfj == 15
            S_FMUL_I    R%[32+_dfj], R%[_dfj], DF_F32_NEG_LOG2E, CTRL_ALU(6)
        %else
            S_FMUL_I    R%[32+_dfj], R%[_dfj], DF_F32_NEG_LOG2E, CTRL_ALU(1)
        %endif
        %assign _dfj (_dfj + 1)
    %endrep
    S_MUFU              MUFU_EX2, R32, R32, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R33, R33, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R34, R34, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(3, 4)
    %assign _dfj 4
    %rep 12
        %assign _dfb (_dfj & 3)
        S_FADD_I        R%[32+_dfj-4], R%[32+_dfj-4], DF_F32_ONE, CTRL_WAIT(1 << _dfb, 1)
        S_MUFU          MUFU_EX2, R%[32+_dfj], R%[32+_dfj], CTRL_WR(_dfb, 2)
        %assign _dfj (_dfj + 1)
    %endrep
    S_FADD_I            R44, R44, DF_F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R45, R45, DF_F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R46, R46, DF_F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R47, R47, DF_F32_ONE, CTRL_WAIT(8, 6)
    %assign _dfj 0
    %rep 16
        S_FMUL_R        R%[_dfj], R%[_dfj], R%[16+_dfj], CTRL_ALU(1)
        %assign _dfj (_dfj + 1)
    %endrep
    S_MUFU              MUFU_RCP, R32, R32, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R33, R33, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R34, R34, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R35, R35, CTRL_WR(3, 4)
    %assign _dfj 4
    %rep 12
        %assign _dfb (_dfj & 3)
        S_FMUL_R        R%[32+_dfj-4], R%[_dfj-4], R%[32+_dfj-4], CTRL_WAIT(1 << _dfb, 1)
        S_MUFU          MUFU_RCP, R%[32+_dfj], R%[32+_dfj], CTRL_WR(_dfb, 2)
        %assign _dfj (_dfj + 1)
    %endrep
    S_FMUL_R            R44, R12, R44, CTRL_WAIT(1, 1)
    S_FMUL_R            R45, R13, R45, CTRL_WAIT(2, 1)
    S_FMUL_R            R46, R14, R46, CTRL_WAIT(4, 1)
    S_FMUL_R            R47, R15, R47, CTRL_WAIT(8, 6)
    %assign _dfg 0
    %rep 4
        S_F2F_F16_F32   R%[32+_dfg*4+0], R%[32+_dfg*4+0], CTRL_WR(0, 4)
        S_F2F_F16_F32   R%[32+_dfg*4+1], R%[32+_dfg*4+1], CTRL_WR(1, 4)
        S_F2F_F16_F32   R%[32+_dfg*4+2], R%[32+_dfg*4+2], CTRL_WR(2, 4)
        S_F2F_F16_F32   R%[32+_dfg*4+3], R%[32+_dfg*4+3], CTRL_WR(3, 4)
        S_PRMT_I        R%[64+_dfg*2+0], R%[32+_dfg*4+0], 0x5410, R%[32+_dfg*4+1], CTRL_WAIT(3, 1)
        S_PRMT_I        R%[64+_dfg*2+1], R%[32+_dfg*4+2], 0x5410, R%[32+_dfg*4+3], CTRL_WAIT(12, 6)
        %assign _dfg (_dfg + 1)
    %endrep
    S_IADD3_R           R90, R134, R119, RZ, CTRL_ALU(6)
    S_IADD3_I           R91, R90, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R92, R90, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R93, R90, 6, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R80, R90, R138, R136, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R82, R91, R138, R136, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R84, R92, R138, R136, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R86, R93, R138, R136, CTRL_ALU(6)
    S_STG_E_64          R80, 0, R64, CTRL_RD(5, 1)
    S_STG_E_64          R82, 0, R66, CTRL_RD(5, 1)
    S_STG_E_64          R84, 0, R68, CTRL_RD(5, 1)
    S_STG_E_64          R86, 0, R70, CTRL_RD(5, 2)
    S_IADD3_I           R119, R119, 8, RZ, CTRL_WAIT(32, 1)
    S_IADD3_I           R118, R118, 4, RZ, CTRL_ALU(6)
    S_BRA               .%1_row4_lp, PRED_PT, CTRL_ALU(5)

.%1_row_lp:
    S_ISETP_U32_I       CMP_GE, P0, R118, 16, CTRL_YLD(13)
    S_BRA               .%1_done, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P5, R119, R135, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R108, R119, 512, R140, CTRL_ALU(6)
    DF_S_LDG_E_128_STRONG_GPU R0, R108, 0,   CTRL_WR(0, 1), PRED_P5
    DF_S_LDG_E_128_STRONG_GPU R4, R108, 256, CTRL_WR(1, 2), PRED_P5
    S_IMAD_WIDE_U32_I   R110, R119, 512, R142, CTRL_ALU(1)
    S_MOV_I             R112, 0, CTRL_ALU(1)
    S_MOV_I             R113, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 1)
.%1_peer_lp:
    S_ISETP_U32_R       CMP_GE, P0, R112, R133, CTRL_YLD(13)
    S_BRA               .%1_peer_dn, PRED_P0, CTRL_ALU(5)
    DF_S_LDG_E_128_STRONG_GPU R8,  R110, 0,   CTRL_WR_RD_WAIT(0, 5, 0, 1), PRED_P5
    DF_S_LDG_E_128_STRONG_GPU R12, R110, 256, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P5
    S_IMAD_WIDE_U32_I   R110, R113, 131072, R110, CTRL_WAIT(32, 1)
    S_IADD3_I           R112, R112, 1, RZ, CTRL_ALU(1)
    S_FADD_R            R0, R0, R8,  CTRL_WAIT(1, 1), PRED_P5
    S_FADD_R            R1, R1, R9,  CTRL_ALU(1), PRED_P5
    S_FADD_R            R2, R2, R10, CTRL_ALU(1), PRED_P5
    S_FADD_R            R3, R3, R11, CTRL_ALU(1), PRED_P5
    S_FADD_R            R4, R4, R12, CTRL_WAIT(2, 1), PRED_P5
    S_FADD_R            R5, R5, R13, CTRL_ALU(1), PRED_P5
    S_FADD_R            R6, R6, R14, CTRL_ALU(1), PRED_P5
    S_FADD_R            R7, R7, R15, CTRL_ALU(6), PRED_P5
    S_BRA               .%1_peer_lp, PRED_PT, CTRL_ALU(5)
.%1_peer_dn:
    DF_SWIGLU_PACK4_F16 R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11, R16, R17
    S_IADD3_R           R106, R134, R119, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R104, R106, R138, R136, CTRL_ALU(6)
    S_STG_E_64          R104, 0, R16, CTRL_RD(5, 2), PRED_P5
    S_IADD3_I           R119, R119, 2, RZ, CTRL_WAIT(32, 1)
    S_IADD3_I           R118, R118, 1, RZ, CTRL_ALU(6)
    S_BRA               .%1_row_lp, PRED_PT, CTRL_ALU(5)
.%1_done:
%endmacro

; ============================================================================
; INSTANTIATE PREFILL KERNELS 1 & 2 (SINGLE / 2-WAY / 3-WAY CTA-FUSED HSK!)
;   Args: %1=sym, %2=fmt (0=VFP6, 1=I8G64), %3=kloop_macro, %4=lbl_prefix
;   Drop-in cbuf0 ABI to k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70 (0x160..0x1f4)
; ============================================================================
%macro DF_DEFINE_SINGLE_HSK 4
align 256
%1:
    S_S2R               R147, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R150, SR_CTAID_X, CTRL_WR(1, 1)
    DF_LOAD_BATCH_B     R149, 0x1e4, R168, R169, R170
    S_ISETP_U32_I       CMP_EQ, P0, R149, 0, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    DF_PRECOMP_SMEM_256x128 0

    S_MOV_C0            R168, 0x180, CTRL_ALU(1)
    S_MOV_C0            R169, 0x184, CTRL_ALU(6)
    S_SHF_R_U32_I       R168, R168, 7, CTRL_ALU(1)                  ; M_tiles = M / 128
    S_SHF_R_U32_I       R152, R169, 5, CTRL_ALU(1)                  ; K_tiles = K / 32
    S_IADD3_I           R151, R149, 255, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R151, R151, 8, CTRL_ALU(6)                  ; N_tiles = ceil(B/256)

    DF_SP_INIT          0x1e8, 0x1f0, 0x1f4, %4_spi

    S_IMAD_R            R170, R179, R151, RZ, CTRL_ALU(6)
    S_MOV_I             R171, 80, CTRL_ALU(6)
    DF_RCP_U32          R172, R171
    DF_EXACT_DIV_U32    R173, R170, R171, R172, R174, R175
    S_IMAD_I            R153, R173, 80, RZ, CTRL_ALU(6)
    S_ISUB_R            R162, R170, R153, CTRL_ALU(1)

    ; ==================== PHASE 1: DP WAVES ====================
    S_MOV_R             R154, R150, CTRL_ALU(6)
.%4_dp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R153, CTRL_YLD(13)
    S_BRA               .%4_sk_init, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .%4_dp_sp, PRED_P0, CTRL_ALU(5)

    DF_RCP_U32          R170, R151
    DF_EXACT_DIV_U32    R168, R154, R151, R170, R171, R172
    S_IMAD_R            R169, R168, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R169, R154, R169, CTRL_ALU(6)
    S_BRA               .%4_dp_dec_ok, PRED_PT, CTRL_ALU(5)

.%4_dp_sp:
    ; Compressed RD32 (<= 1.03 B/wt): even CTAs warm L2 at t=0; odd CTAs wait AG then hit L2!
    S_SHF_R_U32_I       R168, R154, 1, CTRL_ALU(1)
    S_LOP3_I            R169, R154, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R169, 0, CTRL_ALU(1)
    S_LOP3_R            R169, R169, R180, LOP3_XOR, CTRL_YLD(13)
    S_BRA               .%4_dp_dec_ok, PRED_P1, CTRL_ALU(5)
    DF_SP_WAIT_AG       0x1e8, %4_dp_ag

.%4_dp_dec_ok:
    S_IMAD_I            R167, R168, 65536, R169, CTRL_ALU(1)
    DF_RESOLVE_SEG_SINGLE
    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(1)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R97, 0, CTRL_ALU(1)
    S_MOV_R             R98, R152, CTRL_ALU(1)
    S_MOV_R             R99, R152, CTRL_ALU(6)
    S_MOV_I             R165, 0x80000000, CTRL_ALU(1)
    S_BRA               .%4_run_body, PRED_PT, CTRL_ALU(5)

.%4_dp_after_ep:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R154, R154, 80, RZ, CTRL_ALU(6)
    S_BRA               .%4_dp_lp, PRED_PT, CTRL_ALU(5)

    ; ==================== PHASE 2: STREAM-K ====================
.%4_sk_init:
    S_ISETP_U32_I       CMP_EQ, P0, R162, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_R            R166, R162, R152, RZ, CTRL_ALU(6)
    S_MOV_I             R168, 80, CTRL_ALU(6)
    S_IMIN_U32_R        R164, R166, R168, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R150, R164, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    DF_RCP_U32          R170, R164
    S_IMAD_R            R171, R150, R166, RZ, CTRL_ALU(1)
    S_IADD3_I           R172, R150, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            R172, R172, R166, RZ, CTRL_ALU(6)
    DF_EXACT_DIV_U32    R154, R171, R164, R170, R173, R174
    DF_EXACT_DIV_U32    R155, R172, R164, R170, R173, R174

.%4_sk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R155, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_WAIT(32, 4)
    DF_RCP_U32          R170, R152
    DF_EXACT_DIV_U32    R163, R154, R152, R170, R171, R172
    S_IMAD_R            R173, R163, R152, RZ, CTRL_ALU(6)
    S_ISUB_R            R97, R154, R173, CTRL_ALU(1)
    S_IADD3_R           R174, R173, R152, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R165, R155, R174, CTRL_ALU(6)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(1)
    S_IADD3_R           R175, R153, R163, RZ, CTRL_ALU(1)
    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .%4_sk_sp, PRED_P0, CTRL_ALU(5)
    DF_RCP_U32          R170, R151
    DF_EXACT_DIV_U32    R168, R175, R151, R170, R171, R172
    S_IMAD_R            R169, R168, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R169, R175, R169, CTRL_ALU(6)
    S_BRA               .%4_sk_dec_ok, PRED_PT, CTRL_ALU(5)

.%4_sk_sp:
    S_SHF_R_U32_I       R168, R175, 1, CTRL_ALU(1)
    S_LOP3_I            R169, R175, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R169, 0, CTRL_ALU(1)
    S_LOP3_R            R169, R169, R180, LOP3_XOR, CTRL_YLD(13)
    S_BRA               .%4_sk_dec_ok, PRED_P1, CTRL_ALU(5)
    DF_SP_WAIT_AG       0x1e8, %4_sk_ag

.%4_sk_dec_ok:
    S_IMAD_I            R167, R168, 65536, R169, CTRL_ALU(1)
    S_MOV_R             R112, R97, CTRL_ALU(1)
    S_MOV_R             R113, R98, CTRL_ALU(6)
    DF_RESOLVE_SEG_SINGLE
    S_MOV_R             R97, R112, CTRL_ALU(1)
    S_MOV_R             R98, R113, CTRL_ALU(1)
    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(1)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_MOV_R             R99, R152, CTRL_ALU(6)

.%4_run_body:
    DF_SETUP_XW_SINGLE_RD32 %2
    DF_PROLOGUE_STAGE0_256x128 %2, 0x100
    DF_BRANCH_DEAD_HALF_N .%4_hlp_chk
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%4_tail, PRED_NP0, CTRL_ALU(5)
    %3                  0x100, .%4_klp
.%4_tail:
    DF_TAIL_256x128     0x100
    S_BRA               .%4_after_tail, PRED_PT, CTRL_ALU(5)
.%4_hlp_chk:
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%4_hlp_end, PRED_NP0, CTRL_ALU(5)
    DF_KLOOP_HELPER_256x128 %2, .%4_hlp
.%4_hlp_end:
    S_BAR_SYNC          CTRL_WAIT(4, 6)
.%4_after_tail:

    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .%4_ep_direct, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P0, R98, R152, CTRL_YLD(13)
    S_BRA               .%4_ep_direct, PRED_P0, CTRL_ALU(5)

    S_IMAD_R            R101, R163, R152, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R154, R101, CTRL_ALU(1)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R72, 0x198, CTRL_ALU(1)
    S_MOV_C0            R73, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R74, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R75, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R102, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R103, R74, R75, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R103, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R102, 0, CTRL_YLD(13)
    S_MOV_I             R104, 1, CTRL_ALU(6)
    S_SEL_R             R105, R104, RZ, P1, CTRL_ALU(1)
    S_SEL_R             R106, R104, RZ, P2, CTRL_ALU(1)
    S_SEL_R             R107, R104, RZ, P3, CTRL_ALU(6)
    S_LOP3_R            R106, R106, R107, LOP3_AND, CTRL_ALU(6)
    S_ISUB_R            R105, R104, R105, CTRL_ALU(6)
    S_LOP3_R            R106, R106, R105, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R106, 0, CTRL_YLD(13)
    S_BRA               .%4_sk_dirhead, PRED_P4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R72, R150, 131072, R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R163, 131072, R74, CTRL_ALU(6)
    S_SEL_R             R64, R72, R74, P1, CTRL_ALU(1)
    S_SEL_R             R65, R73, R75, P1, CTRL_ALU(1)
    S_MOV_I             R66, 512, CTRL_ALU(1)
    S_MOV_I             R67, 0, CTRL_ALU(1)
    S_SHL_I             R68, R96, 8, CTRL_ALU(6)
    S_ISUB_R            R68, R149, R68, CTRL_ALU(6)
    S_BRA               .%4_sk_ep32, PRED_PT, CTRL_ALU(5)

.%4_sk_dirhead:
    S_SHF_R_U32_I       R168, R167, 16, CTRL_ALU(6)
    DF_RESOLVE_SEG_SINGLE
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R175, 512, R172, CTRL_ALU(1)
    S_SHL_I             R66, R174, 2, CTRL_ALU(1)
    S_SHL_I             R67, R96, 8, CTRL_ALU(1)
    S_MOV_R             R68, R149, CTRL_ALU(6)

.%4_sk_ep32:
    DF_EPILOGUE_FP32_256x128 0, 0, %4_skp
    S_MOV_R             R104, R163, CTRL_ALU(1)
    S_MOV_R             R105, R152, CTRL_ALU(1)
    S_MOV_R             R109, R164, CTRL_ALU(6)
    DF_SK_COMPUTE_CTAS
    S_MOV_C0            R96, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R97, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R163, 4, R96, CTRL_ALU(6)
    DF_SK_ATOMIC_ARRIVE .%4_sk_next
    DF_SK_REDUCE_SINGLE %4_red

.%4_sk_next:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_R             R154, R165, CTRL_ALU(6)
    S_BRA               .%4_sk_lp, PRED_PT, CTRL_ALU(5)

.%4_ep_direct:
    S_SHF_R_U32_I       R168, R167, 16, CTRL_ALU(6)
    DF_RESOLVE_SEG_SINGLE
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    DF_DIRECT_EPILOGUE_SINGLE %4_dir, .%4_dir_done
.%4_dir_done:
    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .%4_dp_after_ep, PRED_P0, CTRL_ALU(5)
    S_BRA               .%4_sk_next, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256
%endmacro

; 1. k_gemm_vfp6_rd32_h884_sm70 (Fused V100-FP6 E2M3 Prefill 256x128 HSK h884)
DF_DEFINE_SINGLE_HSK k_gemm_vfp6_rd32_h884_sm70,  0, DF_KLOOP_256x128_VFP6,  dfv6s

; 2. k_gemm_i8g64_rd32_h884_sm70 (Fused INT8 g=64 Prefill 256x128 HSK h884)
DF_DEFINE_SINGLE_HSK k_gemm_i8g64_rd32_h884_sm70, 1, DF_KLOOP_256x128_I8G64, dfi8s

; ============================================================================
; 1b. k_gemm_vfp6_rd32_swiglu_h884_sm70 (Fused V100-FP6 Dual-GEMM + SwiGLU HSK)
;     Drop-in cbuf0 ABI to k_dual_gemm_q5k_soa16_256x128_8w_hsk_h884_swiglu_sm70
;     grid=(80,1,1), blk=256 (8w), regs=192 (MaxR<=R183), smem=0xC400 (0x11)
; ============================================================================
align 256
k_gemm_vfp6_rd32_swiglu_h884_sm70:
    S_S2R               R147, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R150, SR_CTAID_X, CTRL_WR(1, 1)
    DF_LOAD_BATCH_B     R149, 0x1bc, R168, R169, R170
    S_ISETP_U32_I       CMP_EQ, P0, R149, 0, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    DF_PRECOMP_SMEM_256x128 1

    S_MOV_C0            R168, 0x180, CTRL_ALU(1)
    S_MOV_C0            R169, 0x184, CTRL_ALU(6)
    S_SHF_R_U32_I       R168, R168, 6, CTRL_ALU(1)                  ; M_tiles = M / 64
    S_SHF_R_U32_I       R152, R169, 5, CTRL_ALU(1)                  ; K_tiles = K / 32
    S_IADD3_I           R151, R149, 255, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R151, R151, 8, CTRL_ALU(6)                  ; N_tiles = ceil(B/256)

    DF_SP_INIT          0x1c0, 0x1c8, 0x1cc, dfv6d_spi

    S_IMAD_R            R170, R179, R151, RZ, CTRL_ALU(6)
    S_MOV_I             R171, 80, CTRL_ALU(6)
    DF_RCP_U32          R172, R171
    DF_EXACT_DIV_U32    R173, R170, R171, R172, R174, R175
    S_IMAD_I            R153, R173, 80, RZ, CTRL_ALU(6)
    S_ISUB_R            R162, R170, R153, CTRL_ALU(1)

    ; ==================== PHASE 1: DP WAVES ====================
    S_MOV_R             R154, R150, CTRL_ALU(6)
.dfv6d_dp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R153, CTRL_YLD(13)
    S_BRA               .dfv6d_sk_init, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .dfv6d_dp_sp, PRED_P0, CTRL_ALU(5)

    DF_RCP_U32          R170, R151
    DF_EXACT_DIV_U32    R99, R154, R151, R170, R171, R172
    S_IMAD_R            R96, R99, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R96, R154, R96, CTRL_ALU(6)
    S_BRA               .dfv6d_dp_dec_ok, PRED_PT, CTRL_ALU(5)

.dfv6d_dp_sp:
    S_SHF_R_U32_I       R99, R154, 1, CTRL_ALU(1)
    S_LOP3_I            R96, R154, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R96, 0, CTRL_ALU(1)
    S_LOP3_R            R96, R96, R180, LOP3_XOR, CTRL_YLD(13)
    S_BRA               .dfv6d_dp_dec_ok, PRED_P1, CTRL_ALU(5)
    DF_SP_WAIT_AG       0x1c0, dfv6d_dp_ag

.dfv6d_dp_dec_ok:
    S_IMAD_I            R167, R99, 65536, R96, CTRL_ALU(1)
    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(1)
    S_MOV_I             R97, 0, CTRL_ALU(1)
    S_MOV_R             R98, R152, CTRL_ALU(1)
    S_MOV_I             R165, 0x80000000, CTRL_ALU(6)
    S_BRA               .dfv6d_run_body, PRED_PT, CTRL_ALU(5)

.dfv6d_dp_after_ep:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R154, R154, 80, RZ, CTRL_ALU(6)
    S_BRA               .dfv6d_dp_lp, PRED_PT, CTRL_ALU(5)

    ; ==================== PHASE 2: STREAM-K ====================
.dfv6d_sk_init:
    S_ISETP_U32_I       CMP_EQ, P0, R162, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_R            R166, R162, R152, RZ, CTRL_ALU(6)
    S_MOV_I             R168, 80, CTRL_ALU(6)
    S_IMIN_U32_R        R164, R166, R168, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R150, R164, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    DF_RCP_U32          R170, R164
    S_IMAD_R            R171, R150, R166, RZ, CTRL_ALU(1)
    S_IADD3_I           R172, R150, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            R172, R172, R166, RZ, CTRL_ALU(6)
    DF_EXACT_DIV_U32    R154, R171, R164, R170, R173, R174
    DF_EXACT_DIV_U32    R155, R172, R164, R170, R173, R174

.dfv6d_sk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R155, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_WAIT(32, 4)
    DF_RCP_U32          R170, R152
    DF_EXACT_DIV_U32    R163, R154, R152, R170, R171, R172
    S_IMAD_R            R173, R163, R152, RZ, CTRL_ALU(6)
    S_ISUB_R            R97, R154, R173, CTRL_ALU(1)
    S_IADD3_R           R174, R173, R152, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R165, R155, R174, CTRL_ALU(6)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(1)
    S_IADD3_R           R175, R153, R163, RZ, CTRL_ALU(1)
    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .dfv6d_sk_sp, PRED_P0, CTRL_ALU(5)
    DF_RCP_U32          R170, R151
    DF_EXACT_DIV_U32    R99, R175, R151, R170, R171, R172
    S_IMAD_R            R96, R99, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R96, R175, R96, CTRL_ALU(6)
    S_BRA               .dfv6d_sk_dec_ok, PRED_PT, CTRL_ALU(5)

.dfv6d_sk_sp:
    S_SHF_R_U32_I       R99, R175, 1, CTRL_ALU(1)
    S_LOP3_I            R96, R175, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R96, 0, CTRL_ALU(1)
    S_LOP3_R            R96, R96, R180, LOP3_XOR, CTRL_YLD(13)
    S_BRA               .dfv6d_sk_dec_ok, PRED_P1, CTRL_ALU(5)
    DF_SP_WAIT_AG       0x1c0, dfv6d_sk_ag

.dfv6d_sk_dec_ok:
    S_IMAD_I            R167, R99, 65536, R96, CTRL_ALU(1)
    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(6)

.dfv6d_run_body:
    DF_SETUP_XW_DUAL_VFP6
    DF_PROLOGUE_STAGE0_256x128 0, 0x200
    DF_BRANCH_DEAD_HALF_N .dfv6d_hlp_chk
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .dfv6d_tail, PRED_NP0, CTRL_ALU(5)
    DF_KLOOP_256x128_VFP6 0x200, .dfv6d_klp
.dfv6d_tail:
    DF_TAIL_256x128     0x200
    S_BRA               .dfv6d_after_tail, PRED_PT, CTRL_ALU(5)
.dfv6d_hlp_chk:
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .dfv6d_hlp_end, PRED_NP0, CTRL_ALU(5)
    DF_KLOOP_HELPER_256x128 0, .dfv6d_hlp
.dfv6d_hlp_end:
    S_BAR_SYNC          CTRL_WAIT(4, 6)
.dfv6d_after_tail:

    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .dfv6d_ep_direct, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P1, R98, R152, CTRL_YLD(13)
    S_BRA               .dfv6d_ep_direct, PRED_P1, CTRL_ALU(5)

    S_IMAD_R            R101, R163, R152, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R154, R101, CTRL_ALU(1)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R72, 0x198, CTRL_ALU(1)
    S_MOV_C0            R73, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R74, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R75, 0x1a4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R72, R150, 131072, R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R163, 131072, R74, CTRL_ALU(6)
    S_SEL_R             R64, R72, R74, P1, CTRL_ALU(1)
    S_SEL_R             R65, R73, R75, P1, CTRL_ALU(1)
    S_MOV_I             R66, 512, CTRL_ALU(1)
    S_MOV_I             R67, 0, CTRL_ALU(1)
    S_SHL_I             R68, R96, 8, CTRL_ALU(6)
    S_ISUB_R            R68, R149, R68, CTRL_ALU(6)
    DF_EPILOGUE_FP32_256x128 1, 0, dfv6d_skp

    S_MOV_R             R104, R163, CTRL_ALU(1)
    S_MOV_R             R105, R152, CTRL_ALU(1)
    S_MOV_R             R109, R164, CTRL_ALU(6)
    DF_SK_COMPUTE_CTAS
    S_MOV_C0            R96, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R97, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R163, 4, R96, CTRL_ALU(6)
    DF_SK_ATOMIC_ARRIVE .dfv6d_sk_next
    DF_SK_REDUCE_DUAL   dfv6d_red

.dfv6d_sk_next:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_R             R154, R165, CTRL_ALU(6)
    S_BRA               .dfv6d_sk_lp, PRED_PT, CTRL_ALU(5)

.dfv6d_ep_direct:
    S_MOV_C0            R64, 0x160, CTRL_ALU(1)
    S_MOV_C0            R65, 0x164, CTRL_ALU(1)
    S_MOV_C0            R66, 0x180, CTRL_ALU(1)
    S_MOV_C0            R69, 0x18c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R69, 0, CTRL_YLD(13)
    S_SEL_R             R66, R69, R66, P2, CTRL_ALU(1)
    S_SHF_R_U32_I       R99, R167, 16, CTRL_ALU(1)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R99, 128, R64, CTRL_ALU(1)
    S_SHL_I             R66, R66, 1, CTRL_ALU(1)
    S_SHL_I             R67, R96, 8, CTRL_ALU(1)
    S_MOV_R             R68, R149, CTRL_ALU(6)
    DF_EPILOGUE_DUAL_SWIGLU_256x64
    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .dfv6d_dp_after_ep, PRED_P0, CTRL_ALU(5)
    S_BRA               .dfv6d_sk_next, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256

; ============================================================================
; SECTION 3: DECODE TRUE DOUBLE-BUFFERED X+W RD32 KERNELS (B=1..8, regs=64!)
;   Dedicated 128-bit X prefetch bundle in R56..R59 (bar 4, PRED_P1 where
;   P1 = P0 && (sb_next < sb_end) via predicated @P0 ISETP.LT.U32.AND!).
;   Reloads tid/lane via S2R in epilogue -> MaxR <= R61 (4 CTAs/SM = 32w/SM)!
; ============================================================================

; Exact 18.5-inst Distance-8 non-FTZ VFP6 unpack -> R32..R35 (8 FP16x2 weights)
; Preserves %1, %2, %4, R16..R24, R56..R61. Clobbers R15 (half==1), R25..R35.
%macro DF_VFP6_UNPACK_TO_R32 5
    S_SHF_R_U32_2R      R25, RZ, 28, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 24, %1, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, %1, 4,      CTRL_ALU(1)
    %if %3 == 0
        S_SHF_R_U32_2R  R28, RZ, 31, %2, CTRL_ALU(1)
        S_SHF_R_U32_2R  R29, RZ, 30, %2, CTRL_ALU(1)
        S_SHF_R_U32_2R  R30, RZ, 29, %2, CTRL_ALU(1)
    %else
        S_SHF_R_U32_2R  R15, RZ, 28, %2, CTRL_ALU(1)
        S_SHF_R_U32_2R  R28, RZ, 27, %2, CTRL_ALU(1)
        S_SHF_R_U32_2R  R29, RZ, 26, %2, CTRL_ALU(1)
        S_SHF_R_U32_2R  R30, RZ, 25, %2, CTRL_ALU(1)
    %endif
    S_LOP3_I            R31, %1,  0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    %if %3 == 0
        S_LOP3_3I       R32, %2,  0x80808080, R31, LOP3_AB_OR_C, CTRL_WAIT(%5, 1)
    %else
        S_LOP3_3I       R32, R15, 0x80808080, R31, LOP3_AB_OR_C, CTRL_WAIT(%5, 1)
    %endif
    S_LOP3_3I           R33, R28, 0x80808080, R25, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R29, 0x80808080, R26, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R30, 0x80808080, R27, LOP3_AB_OR_C, CTRL_ALU(3)
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(9)
%endmacro

; Exact 12-inst/8-wt INT8 g=64 unpack -> R32..R35 (R24=+1024h, R31=-1152h -> R56..R59 FREE!)
%macro DF_I8G64_UNPACK_TO_R32 4
    S_PRMT_I            R32, %1, 0x5150, R24, (CTRL_WAIT(%4, 1) | DF_REUSE_C)
    S_PRMT_I            R33, %1, 0x5352, R24, (CTRL_ALU(1)      | DF_REUSE_C)
    S_PRMT_I            R34, %2, 0x5150, R24, (CTRL_ALU(1)      | DF_REUSE_C)
    S_PRMT_I            R35, %2, 0x5352, R24, CTRL_ALU(3)
    S_HADD2_R           R32, R32, R31, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, R31, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, R31, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, R31, CTRL_ALU(6)
    S_HMUL2_R           R32, R32, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %3,  CTRL_ALU(9)
%endmacro

; Shared 8-Warp RD32 BN=8 Setup with M_active & P0/P1=(tok<B) for true DB X prefetch
; Args: %1=label_prefix, %2=tile_bytes (6400 for VFP6, 8448 for I8G64)
%macro DF_BN8_RD32_SETUP_8W 2
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)
    %assign _dfz 0
    %rep 8
        S_MOV_I         _dfz, DF_F32_ZERO, CTRL_ALU(1)
        %assign _dfz (_dfz + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)
    S_MOV_C0            R17, 0x194, CTRL_ALU(6)
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R17, R16, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(12)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SEL_R             R17, R17, R16, P3, CTRL_ALU(6)
    S_SEL_R             R16, R17, R16, P4, CTRL_WAIT(15, 6)
    S_SHF_R_U32_2R      R18, RZ, 27, R8, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)
    S_SHF_R_U32_I       R55, R12, 8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .%1_nosk, PRED_P2, CTRL_ALU(5)
    DF_CEIL_DIV_U32     R19, R55, R13, R16, R17, R18, R20
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)
.%1_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)
.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)           ; P0 = (tok < B)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)           ; P1 = (tok < B) (keeps False if !P0!)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R16, R8, R55, R53, CTRL_ALU(6)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, %2, R40, CTRL_ALU(6)
    S_LOP3_I            R18, R58, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)
%endmacro

; Shared 8-Warp K-Reduction & Output Epilogue with M_active guard & S2R tid/lane reload
%macro DF_BN8_8W_KRED_EPILOGUE 1
    S_BAR_SYNC          CTRL_WAIT(31, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(1, 2)
    S_SHF_R_U32_I       R10, R57, 5,  CTRL_WAIT(3, 1)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R10, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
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
    S_MOV_C0            R24, 0x198, CTRL_ALU(1)
    S_MOV_C0            R28, 0x194, CTRL_ALU(6)
    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R28, R20, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(12)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2
    S_SEL_R             R28, R28, R20, P4, CTRL_ALU(6)
    S_SEL_R             R20, R28, R20, P5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R26, R20, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_SHL_I             R27, R58, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R10, 144, R27, CTRL_ALU(6)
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
    DF_PAD_256
%endmacro

; ============================================================================
; 3. k_gemv_bn8_ffn_swiglu_vfp6_sm70 (64/64 Fused V100-FP6 FFN Gate+Up+SwiGLU!)
;    Drop-in cbuf0 ABI to k_gemv_bn8_hmma_ffn_swiglu_q5k_rd32_sm70 (0x160..0x1a4)
;    grid=(M/16, 1, 1) [544 CTAs = 97.1% wave], blk=256 (8w), regs=64 (MaxR<=R61),
;    smem=0x2400 (0x11 64 KiB carveout, 4 CTAs/SM).
; ============================================================================
align 256
k_gemv_bn8_ffn_swiglu_vfp6_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)              ; tile_id (0..M/16-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)
    %assign _dfz 0
    %rep 8
        S_MOV_I         _dfz, DF_F32_ZERO, CTRL_ALU(1)
        %assign _dfz (_dfz + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (5120)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 28, R8, CTRL_WAIT(23, 6)           ; tile_id*16 (wait S2R 0..2 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)           ; tile_id*16 >= M?
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)            ; B == 0? (P3 -> EXIT >= 14c!)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)

    S_SHF_R_U32_I       R54, R12, 8, CTRL_ALU(1)                    ; n_sb = K / 256
    S_MOV_I             R53, 0, CTRL_ALU(1)                         ; sb = 0
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)                    ; warp_id (0..7)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)         ; c32 (0..31)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)           ; P0 = (tok < B)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)           ; P1 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)                     ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(1)               ; x_ptr
    ; s_x_st (R48)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(1)
    ; Pre-swizzled X LDS base (R49)
    S_LOP3_I            R18, R58, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)

    ; Zero-hole Split-Lane BM=16: P5 = ((lane & 8) == 0), src_slot = (half<<4)|((lane&16)>>1)|(lane&7)
    S_LOP3_I            R20, R58, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R58, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R58, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R8,  1,  LOP3_AND, CTRL_ALU(1)         ; half (0..1)
    S_SHF_R_U32_I       R23, R8,  1,  CTRL_ALU(4)                   ; bm = tile_id >> 1
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)             ; P5 = (lane & 8) == 0 -> w0!
    S_SHF_R_U32_I       R24, R24, 1,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(1)               ; half << 4
    S_IMAD_R            R16, R23, R54, RZ, CTRL_ALU(4)              ; bm * n_sb
    S_LOP3_R            R28, R21, R24, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R28, R28, R22, LOP3_OR, CTRL_ALU(1)         ; src_slot (0..15 or 16..31)

    ; Select tile_base = (P5 ? w0_va : w1_va) + (bm * n_sb) * 6400
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)                     ; w0_va
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                     ; w1_va
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(6)
    S_SEL_R             R40, R20, R22, P5, CTRL_ALU(1)
    S_SEL_R             R41, R21, R23, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 6400, R40, CTRL_ALU(6)            ; tile_base

    ; Rolling VFP6 pointers: lo4(R40:41), hi2(R44:45), sc(R46:47)
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)                    ; grp = warp_id >> 1
    S_SHF_R_U32_2R      R25, RZ, 28, R28, CTRL_ALU(1)               ; src_slot * 16
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)               ; src_slot * 8
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(4)               ; src_slot * 2
    S_IMAD_I            R25, R17, 768, R25, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 768, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1, R40, CTRL_ALU(1)               ; hi2_ptr
    S_IMAD_WIDE_U32_I   R46, R27, 1, R40, CTRL_ALU(1)               ; sc_ptr
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)               ; lo4_ptr

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .fsv6_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (bar 3) + SB 0 X (bar 4 -> dedicated R56..R59!)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 2), PRED_P0

.fsv6_klp:
    ; 1. Wait X (bar 4), zero OOB under !P0, STS.128 -> SMEM[R48], advance x_ptr, ONE BAR.SYNC!
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R59, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R56, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)

    ; 2. LDS X chunk 0, wait W (bar 3), snapshot W, prefetch BOTH next SB W (bar 3) & next SB X (bar 4)!
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R60, R12, CTRL_ALU(1)                       ; hi2_0 (chunks 0, 1)
    S_MOV_R             R61, R13, CTRL_ALU(1)                       ; hi2_1 (chunks 2, 3)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)           ; S_eff FP16x2
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)           ; P6 = (sb_next < n_sb)
    S_ISETP_U32_R       CMP_LT, P1, R53, R54, CTRL_ALU(1), PRED_P0  ; P1 = P0 && (sb_next < n_sb)!
    S_IMAD_WIDE_U32_I   R40, R55, 6400, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 6400, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 6400, R46, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 1), PRED_P1         ; TRUE 1-SB-AHEAD X PREFETCH!

    ; --- Chunks 0..3 overlapped 100% with next SB W + X HBM2/L2 loads! ---
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    DF_VFP6_UNPACK_TO_R32 R36, R60, 0, R14, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    DF_VFP6_UNPACK_TO_R32 R37, R60, 1, R14, 0
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    DF_VFP6_UNPACK_TO_R32 R38, R61, 0, R14, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    DF_VFP6_UNPACK_TO_R32 R39, R61, 1, R14, 2
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .fsv6_klp, PRED_P6, CTRL_WAIT(2, 5)

.fsv6_ep:
    S_BAR_SYNC          CTRL_WAIT(31, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(1, 2)
    S_SHF_R_U32_I       R17, R57, 5,  CTRL_WAIT(3, 1)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(1)
    S_IMAD_I            R15, R17, 1152, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R11, 144, R15, CTRL_ALU(6)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out_f16_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R21, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)                     ; swap_gu
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)                     ; B_imm
    S_LOP3_R            R20, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R20, 0, CTRL_YLD(13)
    S_LDG_E             R24, R18, 16, CTRL_WR(1, 2), PRED_P1
    S_SHF_R_U32_I       R10, R57, 5, CTRL_WAIT(3, 6)                ; b = warp_id (0..7)
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R28, R58, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R10, 144, R28, CTRL_ALU(6)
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

    ; Exchange w1 (lanes 16..31) -> R32 of lanes 0..15 via SHFL.BFLY 16 (all 32 lanes active!)
    S_SHFL_BFLY         R32, R30, 16, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P4, R22, 0, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R33, R32, R30, P4, CTRL_ALU(1)              ; gate
    S_SEL_R             R34, R30, R32, P4, CTRL_ALU(6)              ; up

    ; Exact FP32 SiLU(gate) * up -> FP16 (bit-exact with Q22!)
    S_FMUL_I            R31, R33, DF_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(0, 4)
    S_FADD_I            R31, R31, DF_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(0, 4)
    S_FMUL_R            R33, R33, R31, CTRL_WAIT(1, 6)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R33, CTRL_WR(3, 4)

    ; Coalesced 32B store by lanes 0..15 guarded by (lane < 16) && (out_row < M)!
    S_IMAD_I            R26, R8, 16, R58, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P2, R58, 16, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P2, R26, R21, CTRL_ALU(1), PRED_P2
    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_YLD(12)              ; P2 >= 12c!
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256

; ============================================================================
; 4. k_gemv_bn8_hmma_vfp6_db_sm70 (True Double-Buffered X+W V100-FP6 GEMV)
;    Drop-in cbuf0 ABI to k_gemv_bn8_hmma_vfp6_sm70 (0x160..0x198)
;    grid=(M_eff/32, split_k, 1), blk=256 (8w), regs=64 (MaxR<=R61), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_hmma_vfp6_db_sm70:
    DF_BN8_RD32_SETUP_8W vfp6db, 6400
    DF_CALC_SLOT        R28, R58, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 28, R28, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(4)
    S_IMAD_I            R25, R17, 768, R25, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 768, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R27, 1, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .vfp6db_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 2), PRED_P0

.vfp6db_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R59, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R56, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R60, R12, CTRL_ALU(1)
    S_MOV_R             R61, R13, CTRL_ALU(1)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R53, R54, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R40, R55, 6400, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 6400, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 6400, R46, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 1), PRED_P1

    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    DF_VFP6_UNPACK_TO_R32 R36, R60, 0, R14, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    DF_VFP6_UNPACK_TO_R32 R37, R60, 1, R14, 0
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    DF_VFP6_UNPACK_TO_R32 R38, R61, 0, R14, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    DF_VFP6_UNPACK_TO_R32 R39, R61, 1, R14, 2
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .vfp6db_klp, PRED_P6, CTRL_WAIT(2, 5)

.vfp6db_ep:
    DF_BN8_8W_KRED_EPILOGUE vfp6db

; ============================================================================
; 5a. k_gemv_bn8_hmma_i8g64_8w_sm70 (True Double-Buffered X+W 8-Warp I8G64 GEMV)
;     Drop-in cbuf0 ABI to k_gemv_bn8_hmma_i8g64_sm70 (0x160..0x198, M_active!)
;     grid=(M_eff/32, split_k, 1), blk=256 (8w), regs=64 (MaxR<=R59), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_hmma_i8g64_8w_sm70:
    DF_BN8_RD32_SETUP_8W i8g64_8w, 8448
    DF_CALC_SLOT        R28, R58, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)
    S_IMAD_I            R25, R17, 1024, R25, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,   R27, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)
    S_MOV_I             R24, DF_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R31, DF_F16X2_NEG_1152, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .i8g64_8w_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1)
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R30, R44, 0,  CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0,  CTRL_WR(4, 2), PRED_P0

.i8g64_8w_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R59, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R56, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R25, R12, CTRL_ALU(1)
    S_MOV_R             R26, R13, CTRL_ALU(1)
    S_MOV_R             R27, R14, CTRL_ALU(1)
    S_MOV_R             R28, R15, CTRL_ALU(1)
    S_PRMT_I            R29, R30, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R53, R54, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R40, R55, 8448, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 8448, R44, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R30, R44, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128         R56, R42, 0,  CTRL_WR(4, 1), PRED_P1

    S_LOP3_I            R46, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R46, 0, CTRL_WR(2, 1)
    DF_I8G64_UNPACK_TO_R32 R36, R37, R29, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R47, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R47, 0, CTRL_WR_WAIT(0, 2, 1)
    DF_I8G64_UNPACK_TO_R32 R38, R39, R29, 0
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R46, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R46, 0, CTRL_WR_WAIT(2, 2, 1)
    DF_I8G64_UNPACK_TO_R32 R25, R26, R29, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    DF_I8G64_UNPACK_TO_R32 R27, R28, R29, 2
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .i8g64_8w_klp, PRED_P6, CTRL_WAIT(2, 5)

.i8g64_8w_ep:
    DF_BN8_8W_KRED_EPILOGUE i8g64_8w

; ============================================================================
; 5b. k_lmhead_b8_hmma_i8g64_8w_sm70 (Persistent 8-Warp I8G64 LM-Head!)
;     Drop-in cbuf0 ABI to Q22 k_lmhead_b8_hmma_q6k_rd32_sm70 (0x160..0x1b4)
;     + optional c0[0x1b8] u32 M_active (0 -> full M; 32768 -> FR-Spec 64K!)
;     grid=(grid_x, 1, 1) [320 verify/prefill, 240 draft], blk=256 (8w),
;     regs=64 (MaxR<=R60), smem=0x2A00 (0x11 64 KiB carveout, 4 CTAs/SM!).
; ============================================================================
align 256
k_lmhead_b8_hmma_i8g64_8w_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)

    S_MOV_C0            R10, 0x180, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)                     ; M
    S_MOV_C0            R13, 0x198, CTRL_ALU(1)                     ; grid_x
    S_MOV_C0            R16, 0x1b8, CTRL_ALU(6)                     ; M_active (0 -> full M)
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R16, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R16, R12, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(12)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    ; M_eff (R12) = (M_active != 0 && M_active < M) ? M_active : M
    S_SEL_R             R16, R16, R12, P3, CTRL_ALU(6)
    S_SEL_R             R12, R16, R12, P4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(23, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)

    ; Init persistent SMEM[0x2400..0x28AF]
    S_ISETP_U32_I       CMP_LT, P1, R57, 128, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R57, 8,   CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R57, 0,   CTRL_ALU(1)
    S_SHF_R_U32_2R      R16, RZ, 30, R57, CTRL_ALU(1)
    S_MOV_I             R18, DF_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R20, RZ, 27, R8,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R21, RZ, 27, R13, CTRL_ALU(6)
    S_STS               R16, 0x2400, R18, CTRL_RD(5, 1), PRED_P1
    S_STS               R16, 0x2600, R19, CTRL_RD(5, 1), PRED_P1
    S_STS               R16, 0x2860, R18, CTRL_RD(5, 1), PRED_P2
    S_STS               R16, 0x2880, R19, CTRL_RD(5, 1), PRED_P2
    S_STS               RZ,  0x28a0, R20, CTRL_RD(5, 1), PRED_P3    ; row_tile
    S_STS               RZ,  0x28a4, R21, CTRL_RD(5, 1), PRED_P3    ; row_stride
    S_STS               RZ,  0x28a8, R14, CTRL_RD(5, 1), PRED_P3    ; B
    S_STS               RZ,  0x28ac, R12, CTRL_RD(5, 2), PRED_P3    ; M_eff

    ; Precompute persistent R48 (s_x_st), R49 (s_x_ld), R55=1
    S_SHF_R_U32_I       R17, R57, 5, CTRL_WAIT(32, 1)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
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
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; ==================== Persistent Row-Tile Loop (K = 5120 = 20 SBs) ====================
.lmi8_rowlp:
    S_LDS               R10, RZ, 0x28a0, CTRL_WR(0, 1)              ; row_tile
    S_LDS               R11, RZ, 0x28ac, CTRL_WR(0, 1)              ; M_eff
    S_LDS               R14, RZ, 0x28a8, CTRL_WR(0, 2)              ; B
    S_ISETP_U32_R       CMP_GE, P2, R10, R11, CTRL_WAIT_YLD(1, 13)
    S_BRA               .lmi8_final, PRED_P2, CTRL_ALU(5)

    %assign _dfz 0
    %rep 8
        S_MOV_I         _dfz, DF_F32_ZERO, CTRL_ALU(1)
        %assign _dfz (_dfz + 1)
    %endrep
    S_MOV_I             R53, 0,  CTRL_ALU(1)
    S_MOV_I             R54, 20, CTRL_ALU(1)
    S_S2R               R57, SR_TID_X,  CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID, CTRL_WR(1, 2)
    S_SHF_R_U32_I       R17, R57, 5,  CTRL_WAIT(3, 1)               ; warp_id (0..7)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(1)         ; c32 (0..31)
    S_SHF_R_U32_I       R19, R10, 5,  CTRL_ALU(4)                   ; bm = row_tile >> 5
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)           ; P0 = (tok < B)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)           ; P1 = (tok < B)
    S_SHL_I             R22, R18, 3, CTRL_ALU(1)
    S_IMAD_I            R19, R19, 20, RZ, CTRL_ALU(1)               ; bm * 20 (n_sb=20)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)                     ; w_i8g64_va
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)                     ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(4)
    S_IMAD_I            R21, R17, 5120, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R19, 8448, R40, CTRL_ALU(4)            ; tile_base
    S_IMAD_WIDE_U32_I   R42, R21, 2,    R42, CTRL_ALU(6)            ; x_ptr
    DF_CALC_SLOT        R28, R58, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)                    ; grp = warp_id >> 1
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(1)               ; slot * 32
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)               ; slot * 2
    S_IMAD_I            R25, R17, 1024, R25, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,   R27, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)               ; sc_ptr
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)               ; q8_ptr
    S_MOV_I             R24, DF_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R31, DF_F16X2_NEG_1152, CTRL_YLD(12)

    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1)
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R30, R44, 0,  CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0,  CTRL_WR(4, 2), PRED_P0

.lmi8_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R59, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R56, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R25, R12, CTRL_ALU(1)
    S_MOV_R             R26, R13, CTRL_ALU(1)
    S_MOV_R             R27, R14, CTRL_ALU(1)
    S_MOV_R             R28, R15, CTRL_ALU(1)
    S_PRMT_I            R29, R30, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R53, R54, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R40, R55, 8448, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 8448, R44, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R30, R44, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128         R56, R42, 0,  CTRL_WR(4, 1), PRED_P1

    S_LOP3_I            R46, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R46, 0, CTRL_WR(2, 1)
    DF_I8G64_UNPACK_TO_R32 R36, R37, R29, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R47, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R47, 0, CTRL_WR_WAIT(0, 2, 1)
    DF_I8G64_UNPACK_TO_R32 R38, R39, R29, 0
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R46, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R46, 0, CTRL_WR_WAIT(2, 2, 1)
    DF_I8G64_UNPACK_TO_R32 R25, R26, R29, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    DF_I8G64_UNPACK_TO_R32 R27, R28, R29, 2
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .lmi8_klp, PRED_P6, CTRL_WAIT(2, 5)

    ; ==================== 8-Warp Single-Pass K-Reduction + Argmax / Top-16 / Logits ====================
    ; Preserves R48, R49, R55 across persistent row-tiles!
.lmi8_ep:
    S_BAR_SYNC          CTRL_WAIT(31, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(1, 2)
    S_SHF_R_U32_I       R34, R57, 5,  CTRL_WAIT(3, 1)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(1)
    S_IMAD_I            R15, R34, 1152, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R11, 144, R15, CTRL_ALU(6)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_LDS               R59, RZ, 0x28a0, CTRL_WR(0, 1)              ; row_tile
    S_LDS               R60, RZ, 0x28a8, CTRL_WR(0, 1)              ; B
    S_LDS               R54, RZ, 0x28ac, CTRL_WR(0, 2)              ; M_eff
    S_ISETP_U32_R       CMP_GE, P0, R34, R60, CTRL_WAIT_YLD(1, 13)
    S_BRA               .lmi8_rownxt, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R28, R58, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R34, 144, R28, CTRL_ALU(6)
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
    S_FADD_R            R30, R30, R35, CTRL_ALU(6)

    S_MOV_C0            R10, 0x188, CTRL_ALU(1)                     ; logits_out_va
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)                     ; out_pair_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a8, CTRL_ALU(1)                     ; top16_val_va
    S_MOV_C0            R15, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R37, 0x194, CTRL_ALU(6)                     ; vocab_off
    S_LOP3_R            R40, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R41, R12, R13, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R39, R14, R15, LOP3_OR, CTRL_ALU(1)
    S_IADD3_R           R38, R59, R58, RZ, CTRL_ALU(6)
    S_IADD3_R           R36, R38, R37, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R38, R54, CTRL_YLD(13)
    S_SEL_I             R30, R30, DF_F32_NEG_INF, P1, CTRL_ALU(6)

    ; Output A: Optional [B, M_eff] FP32 logits
    S_ISETP_U32_I       CMP_EQ, P0, R40, 0, CTRL_YLD(13)
    S_BRA               .lmi8_ep_am, PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R12, R34, R54, R38, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 4, R10, CTRL_ALU(6)
    S_STG_E             R10, 0, R30, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(32, 1)

.lmi8_ep_am:
    ; Output B: Optional Verify Argmax update
    S_ISETP_U32_I       CMP_EQ, P0, R41, 0, CTRL_YLD(13)
    S_BRA               .lmi8_ep_t16, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R16, R30, CTRL_ALU(1)
    S_MOV_R             R17, R36, CTRL_ALU(6)
    DF_WARP_ARGMAX      R16, R17, R18, R19, 5
    S_ISETP_U32_I       CMP_NE, P2, R58, 0, CTRL_YLD(13)
    S_BRA               .lmi8_ep_t16, PRED_P2, CTRL_ALU(5)
    S_SHL_I             R20, R34, 2, CTRL_ALU(6)
    S_LDS               R21, R20, 0x2860, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P3, R16, R21, CTRL_WAIT_YLD(1, 13)
    S_STS               R20, 0x2860, R16, CTRL_RD(5, 1), PRED_P3
    S_STS               R20, 0x2880, R17, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)

.lmi8_ep_t16:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Output C: Optional Draft Top-16 merge (100% warp-uniform loop -> 0 Volta ITS hazards!)
    S_ISETP_U32_I       CMP_EQ, P0, R39, 0, CTRL_YLD(13)
    S_BRA               .lmi8_rownxt, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P4, R58, 16, CTRL_YLD(13)
    S_SHL_I             R22, R34, 6, CTRL_ALU(1)
    S_SHL_I             R23, R58, 2, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R23, RZ, CTRL_ALU(6)
    S_MOV_I             R20, DF_F32_POS_INF, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(6)
    S_LDS               R20, R22, 0x2400, CTRL_WR(0, 1), PRED_P4
    S_LDS               R21, R22, 0x2600, CTRL_WR(1, 4), PRED_P4
    S_NOP               CTRL_WAIT(3, 1)

.lmi8_t16_lp:
    S_MOV_R             R24, R20, CTRL_ALU(1)
    S_MOV_R             R25, R58, CTRL_ALU(6)
    DF_WARP_ARGMIN      R24, R25, R16, R17, 5
    S_SHFL_IDX          R24, R24, 0, CTRL_WR(0, 1)
    S_SHFL_IDX          R25, R25, 0, CTRL_WR(1, 2)
    S_MOV_R             R26, R30, CTRL_WAIT(3, 1)
    S_MOV_R             R27, R58, CTRL_ALU(6)
    DF_WARP_ARGMAX      R26, R27, R16, R17, 5
    S_SHFL_IDX          R26, R26, 0, CTRL_WR(0, 1)
    S_SHFL_IDX          R27, R27, 0, CTRL_WR(1, 2)
    S_FSETP_R           CMP_GT, P0, R26, R24, CTRL_WAIT_YLD(3, 13)
    S_BRA               .lmi8_t16_wb, PRED_NP0, CTRL_ALU(5)
    S_IADD3_R           R28, R59, R27, RZ, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P1, R58, R25, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_NE, P2, R58, R27, CTRL_ALU(6)
    S_IADD3_R           R28, R28, R37, RZ, CTRL_ALU(6)
    S_SEL_R             R20, R26, R20, P1, CTRL_ALU(1)
    S_SEL_R             R21, R28, R21, P1, CTRL_ALU(1)
    S_SEL_I             R30, R30, DF_F32_NEG_INF, P2, CTRL_ALU(6)
    S_BRA               .lmi8_t16_lp, PRED_PT, CTRL_ALU(5)

.lmi8_t16_wb:
    S_STS               R22, 0x2400, R20, CTRL_RD(5, 1), PRED_P4
    S_STS               R22, 0x2600, R21, CTRL_RD(5, 2), PRED_P4
    S_NOP               CTRL_WAIT(32, 1)

.lmi8_rownxt:
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R57, 0, CTRL_YLD(13)
    S_LDS               R10, RZ, 0x28a0, CTRL_WR(0, 1), PRED_P3
    S_LDS               R11, RZ, 0x28a4, CTRL_WR(0, 2), PRED_P3
    S_IADD3_R           R10, R10, R11, RZ, CTRL_WAIT(1, 6), PRED_P3
    S_STS               RZ, 0x28a0, R10, CTRL_RD(5, 2), PRED_P3
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .lmi8_rowlp, PRED_PT, CTRL_ALU(5)

.lmi8_final:
    S_BAR_SYNC          CTRL_ALU(6)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R59, SR_CTAID_X, CTRL_WR(1, 1)
    S_LDS               R60, RZ, 0x28a8, CTRL_WR(2, 1)
    S_MOV_C0            R54, 0x198, CTRL_ALU(1)
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R15, 0x1b4, CTRL_ALU(6)
    S_LOP3_R            R16, R10, R11, LOP3_OR, CTRL_WAIT(7, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_BRA               .lmi8_fin_t16, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P1, R57, R60, CTRL_YLD(13)
    S_BRA               .lmi8_fin_t16, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R18, R57, 2, CTRL_ALU(6)
    S_LDS               R20, R18, 0x2860, CTRL_WR(0, 1)
    S_LDS               R21, R18, 0x2880, CTRL_WR(0, 2)
    S_IMAD_R            R19, R57, R54, R59, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R19, 8, R10, CTRL_ALU(6)
    S_STG_E_64          R10, 0, R20, CTRL_RD_WAIT(5, 1, 2)

.lmi8_fin_t16:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_LOP3_R            R16, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R17, R57, 4, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 15, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P1, R17, R60, CTRL_YLD(13)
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
    DF_PAD_256

; ============================================================================
; 6. k_gemv_bn8_vfp6_bm32_multi_sm70 (True Double-Buffered BM=32 1/2/3-Way VFP6!)
;    100% contiguous 512B lo4 + 256B hi2 + 64B sc coalescing (0 split-cacheline waste!),
;    1x X read across 2-way GDN (gdn_qkv+gdn_gate -> 256 CTAs, -48 QMDs) and
;    3-way Full Attn (att_q+att_k+att_v -> 224 CTAs, -64 QMDs),
;    grid=(M_total/32, 1, 1), blk=256 (8w), regs=64 (MaxR<=R61), smem=0x2400 (0x11 64 KiB).
;
;    cbuf0 ABI:
;      0x160 u64 Y0_va        0x168 u64 W0_va       0x170 u64 x_f16_va
;      0x178 u64 state_va     0x180 u32 M_total     0x184 u32 K (mult of 256)
;      0x188 u32 ldY0 (0->M)  0x18c u32 out_flag    0x190 u32 bm_split1 (M0/32; 0=1-way)
;      0x194 u32 bm_split2    0x198 u32 B_imm
;      0x1a0 u64 W1_va        0x1a8 u64 Y1_va       0x1b0 u32 ldY1   0x1b4 u32 ldY2
;      0x1b8 u64 W2_va        0x1c0 u64 Y2_va
; ============================================================================
align 256
k_gemv_bn8_vfp6_bm32_multi_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)              ; bm_glob (0..M_total/32-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)
    %assign _dfz 0
    %rep 8
        S_MOV_I         _dfz, DF_F32_ZERO, CTRL_ALU(1)
        %assign _dfz (_dfz + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 256)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M_total
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 27, R8, CTRL_WAIT(23, 6)           ; bm_glob*32 (wait S2R 0..2 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)

    S_SHF_R_U32_I       R54, R12, 8, CTRL_ALU(1)                    ; n_sb = K / 256
    S_MOV_I             R53, 0, CTRL_ALU(1)                         ; sb = 0

    ; 1/2/3-way projection select -> R40:41 = W_cur_va, R26 = local_bm
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)                     ; W0_va
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; bm_split1
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                     ; bm_split2
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                     ; W1_va
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(6)
    S_MOV_R             R26, R8, CTRL_ALU(1)                        ; local_bm = bm_glob
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R8, R20, CTRL_ALU(1), PRED_P2
    S_IADD3_I_NEGC      R27, R8, 0, R20, CTRL_YLD(12)
    S_SEL_R             R40, R22, R40, P2, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P2, CTRL_ALU(1)
    S_SEL_R             R26, R27, R26, P2, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1b8, CTRL_ALU(1)                     ; W2_va
    S_MOV_C0            R23, 0x1bc, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P3, R8, R21, CTRL_ALU(1), PRED_P3
    S_IADD3_I_NEGC      R27, R8, 0, R21, CTRL_YLD(12)
    S_SEL_R             R40, R22, R40, P3, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P3, CTRL_ALU(1)
    S_SEL_R             R26, R27, R26, P3, CTRL_ALU(6)

    ; X pointers & 0-bank-conflict SMEM addresses (EXACT match to k_gemv_bn8_hmma_vfp6_db_sm70!)
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)                    ; warp_id (0..7)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)         ; c32 (0..31)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)           ; P0 = (tok < B)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)           ; P1 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)                     ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(1)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(1)
    S_LOP3_I            R18, R58, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R25, R21, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R25, R25, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R25, RZ, 28, R25, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R25, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)

    ; Weight tile base + 100% contiguous 32-lane RD32 pointers!
    S_IMAD_R            R16, R26, R54, RZ, CTRL_ALU(6)              ; local_bm * n_sb
    S_IMAD_WIDE_U32_I   R40, R16, 6400, R40, CTRL_ALU(6)            ; tile_base
    DF_CALC_SLOT        R28, R58, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 28, R28, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(4)
    S_IMAD_I            R25, R17, 768, R25, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 768, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1, R40, CTRL_ALU(1)               ; hi2_ptr
    S_IMAD_WIDE_U32_I   R46, R27, 1, R40, CTRL_ALU(1)               ; sc_ptr
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)               ; lo4_ptr

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .bm32m_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 2), PRED_P0

.bm32m_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R59, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R56, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R60, R12, CTRL_ALU(1)
    S_MOV_R             R61, R13, CTRL_ALU(1)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R53, R54, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R40, R55, 6400, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 6400, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 6400, R46, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 1), PRED_P1

    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    DF_VFP6_UNPACK_TO_R32 R36, R60, 0, R14, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    DF_VFP6_UNPACK_TO_R32 R37, R60, 1, R14, 0
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    DF_VFP6_UNPACK_TO_R32 R38, R61, 0, R14, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    DF_VFP6_UNPACK_TO_R32 R39, R61, 1, R14, 2
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .bm32m_klp, PRED_P6, CTRL_WAIT(2, 5)

.bm32m_ep:
    S_BAR_SYNC          CTRL_WAIT(31, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(1, 2)
    S_SHF_R_U32_I       R10, R57, 5,  CTRL_WAIT(3, 1)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R10, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)                     ; out_flag
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; Y0_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R25, 0x188, CTRL_ALU(1)                     ; ldY0
    S_MOV_C0            R28, 0x180, CTRL_ALU(6)                     ; M_total
    S_LOP3_R            R20, R18, R19, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R20, 0, CTRL_YLD(12)
    S_LDG_E             R24, R18, 16, CTRL_WR(1, 2), PRED_P1
    S_SEL_R             R25, R25, R28, P3, CTRL_WAIT(1, 6)          ; wait S2R(0)
    S_MOV_R             R26, R8, CTRL_ALU(1)                        ; local_bm = bm_glob
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; bm_split1
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                     ; bm_split2
    S_MOV_C0            R34, 0x1a8, CTRL_ALU(1)                     ; Y1_va
    S_MOV_C0            R35, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b0, CTRL_ALU(6)                     ; ldY1
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R8, R20, CTRL_ALU(1), PRED_P2
    S_IADD3_I_NEGC      R39, R8, 0, R20, CTRL_YLD(12)
    S_SEL_R             R16, R34, R16, P2, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P2, CTRL_ALU(1)
    S_SEL_R             R25, R38, R25, P2, CTRL_ALU(1)
    S_SEL_R             R26, R39, R26, P2, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1c0, CTRL_ALU(1)                     ; Y2_va
    S_MOV_C0            R35, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b4, CTRL_ALU(6)                     ; ldY2
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P3, R8, R21, CTRL_ALU(1), PRED_P3
    S_IADD3_I_NEGC      R39, R8, 0, R21, CTRL_YLD(12)
    S_SEL_R             R16, R34, R16, P3, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P3, CTRL_ALU(1)
    S_SEL_R             R25, R38, R25, P3, CTRL_ALU(1)
    S_SEL_R             R26, R39, R26, P3, CTRL_WAIT(2, 6)          ; wait B load bar 1

    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R28, R58, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R10, 144, R28, CTRL_ALU(6)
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

    ; Coalesced 32-lane store (128 B F32 or 64 B F16 per warp!)
    S_IMAD_I            R26, R26, 32, R58, CTRL_ALU(6)              ; row = local_bm*32 + lane
    S_IMAD_R            R31, R10, R25, R26, CTRL_ALU(6)             ; b * ldY_cur + row
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .bm32m_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.bm32m_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256

; ============================================================================
; Shared 16-Warp (512-Thread, 2 CTAs/SM = 32 warps/SM!) BM=32 K_STEP=512 Epilogue
;   16 warps x 1152 B = 18,432 B = 0x4800 exact (fits 2 CTAs/SM in 64 KiB carveout!)
; ============================================================================
%macro DF_BN8_16W_KRED_EPILOGUE 1
    S_BAR_SYNC          CTRL_WAIT(31, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(1, 2)
    S_SHF_R_U32_I       R10, R57, 5,  CTRL_WAIT(3, 1)               ; warp_id (0..15)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R10, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)                     ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)                     ; out_flag
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)                     ; B_imm
    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(12)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2
    S_SEL_R             R21, R21, R20, P3, CTRL_WAIT(5, 6)          ; wait S2R(0) + B(bar 2)
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R10, R24, CTRL_YLD(13)          ; warps >= B (incl. 8..15) exit!
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R26, R20, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; Sum warps 0..7 -> R30
    S_SHL_I             R27, R58, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R10, 144, R27, CTRL_ALU(6)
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

    ; Sum warps 8..15 (+0x2400) -> R31, then R30 += R31!
    S_LDS               R31, R27, 0x2400, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x2880, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x2d00, CTRL_WR(0, 1)
    S_LDS               R34, R27, 0x3180, CTRL_WR(0, 1)
    S_LDS               R35, R27, 0x3600, CTRL_WR(1, 1)
    S_LDS               R36, R27, 0x3a80, CTRL_WR(1, 1)
    S_LDS               R38, R27, 0x3f00, CTRL_WR(1, 1)
    S_LDS               R39, R27, 0x4380, CTRL_WR(1, 2)
    S_FADD_R            R31, R31, R32, CTRL_WAIT(1, 1)
    S_FADD_R            R33, R33, R34, CTRL_ALU(1)
    S_FADD_R            R35, R35, R36, CTRL_WAIT(2, 1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R31, R31, R33, CTRL_ALU(1)
    S_FADD_R            R35, R35, R38, CTRL_ALU(6)
    S_FADD_R            R31, R31, R35, CTRL_ALU(6)
    S_FADD_R            R30, R30, R31, CTRL_ALU(6)

    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .%1_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.%1_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256
%endmacro

; ============================================================================
; Shared 16-Warp (512-Thread) BM=32 K_STEP=512 Setup Macro
;   Warps 0..7 -> even SB (+0x0000 SMEM), Warps 8..15 -> odd SB (+0x1000 SMEM)
;   Double-buffer toggle = 0x2000; 1x X read/CTA, 100% contiguous 32-row loads!
; ============================================================================
%macro DF_BN8_RD32_SETUP_16W 2
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..511)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)              ; bm (0..M/32-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)              ; lane (0..31)
    %assign _dfz 0
    %rep 8
        S_MOV_I         _dfz, DF_F32_ZERO, CTRL_ALU(1)
        %assign _dfz (_dfz + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 512)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R18, RZ, 27, R8, CTRL_WAIT(23, 6)           ; bm*32 (wait S2R 0..2 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)

    S_SHF_R_U32_I       R15, R12, 8, CTRL_ALU(1)                    ; n_sb   = K / 256
    S_SHF_R_U32_I       R54, R12, 9, CTRL_ALU(1)                    ; n_pair = K / 512
    S_MOV_I             R53, 0, CTRL_ALU(1)                         ; pair = 0
    S_SHF_R_U32_I       R16, R57, 5, CTRL_ALU(1)                    ; warp_id (0..15)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)         ; c32 (0..31)
    S_LOP3_I            R17, R16, 7,  LOP3_AND, CTRL_ALU(1)         ; w_loc = warp_id & 7 (0..7)
    S_SHF_R_U32_I       R25, R16, 3,  CTRL_ALU(6)                   ; w_half = warp_id >> 3 (0 or 1)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)           ; P0 = (w_loc < B)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)           ; P1 = (w_loc < B)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
    ; x_ptr = x_f16_va + (w_loc * K + w_half * 256 + c32 * 8) * 2
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(1)                    ; c32 * 8
    S_SHL_I             R21, R25, 8, CTRL_ALU(6)                    ; w_half * 256
    S_IADD3_R           R22, R22, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(1)
    ; s_x_st (R48) + (w_half << 12)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7, CTRL_ALU(1)
    S_SHL_I             R27, R25, 12, CTRL_ALU(6)                   ; w_half * 0x1000
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)
    S_LOP3_R            R48, R48, R27, LOP3_OR, CTRL_ALU(1)
    ; tile_base = w_va + (bm * n_sb + w_half) * TILE_BYTES
    S_IMAD_R            R16, R8, R15, R25, CTRL_ALU(1)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, %2, R40, CTRL_ALU(1)
    ; s_x_ld (R49) + (w_half << 12)
    S_LOP3_I            R18, R58, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R27, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)
%endmacro

; ============================================================================
; 7. k_gemv_bn8_i8g64_16w_sm70 (16-Warp 512-Thr BM=32 K_STEP=512 INT8 g=64!)
;    On M=5120 (48x gdn_out + 16x att_o): grid=(160,1,1) = EXACT 2.00 CTAs/SM = 32w/SM!,
;    100% contiguous 1024B/64B loads, 6 BAR.SYNCs/layer, MaxR=R59 (regs=64), smem=0x4800!
; ============================================================================
align 256
k_gemv_bn8_i8g64_16w_sm70:
    DF_BN8_RD32_SETUP_16W i8g64_16w, 8448
    DF_CALC_SLOT        R28, R58, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)
    S_IMAD_I            R25, R17, 1024, R25, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,   R27, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)
    S_MOV_I             R24, DF_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R31, DF_F16X2_NEG_1152, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .i8g64_16w_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1)
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R30, R44, 0,  CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0,  CTRL_WR(4, 2), PRED_P0

.i8g64_16w_klp:
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R59, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R56, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 1024, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x2000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R25, R12, CTRL_ALU(1)
    S_MOV_R             R26, R13, CTRL_ALU(1)
    S_MOV_R             R27, R14, CTRL_ALU(1)
    S_MOV_R             R28, R15, CTRL_ALU(1)
    S_PRMT_I            R29, R30, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R53, R54, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R40, R55, 16896, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, 16896, R44, CTRL_YLD(11)
    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R30, R44, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128         R56, R42, 0,  CTRL_WR(4, 1), PRED_P1

    S_LOP3_I            R46, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R46, 0, CTRL_WR(2, 1)
    DF_I8G64_UNPACK_TO_R32 R36, R37, R29, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R47, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R47, 0, CTRL_WR_WAIT(0, 2, 1)
    DF_I8G64_UNPACK_TO_R32 R38, R39, R29, 0
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R46, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R46, 0, CTRL_WR_WAIT(2, 2, 1)
    DF_I8G64_UNPACK_TO_R32 R25, R26, R29, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R49, R49, 0x2000, LOP3_XOR, CTRL_ALU(1)
    DF_I8G64_UNPACK_TO_R32 R27, R28, R29, 2
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .i8g64_16w_klp, PRED_P6, CTRL_WAIT(2, 5)

.i8g64_16w_ep:
    DF_BN8_16W_KRED_EPILOGUE i8g64_16w
