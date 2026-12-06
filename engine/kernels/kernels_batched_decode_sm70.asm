; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; kernels_batched_decode_sm70.asm - PR #4 (Q26) Native BN=16 & BN=32 Volta SM70
;   HMMA.884 Decode/Verify GEMM Suite for V100-FP6 (E2M3) & INT8 (g=64).
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100: Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; Eliminates the 97 ms K > 8 verify cliff for M8-SAM Phase-B (K in [8..32])
; and powers B = 2..16 continuous parallel trajectory batching (Q27b) as well
; as Asymmetric Silicon-Lottery TP=2 (--tp-asym) with arbitrary multiple-of-32
; per-rank row counts M_loc and FR-Spec M_active early-exit.
;
; Four Standalone, Co-Include-Safe Volta SM70 SASS Kernels (ZERO spills,
; weights read ONCE from HBM2 per superblock & unpacked ONCE per 8-K chunk):
;   1. k_gemv_bn16_hmma_vfp6_sm70
;      - grid=(M_eff/32, split_k, 1), block=256 (8w), regs=64 (MaxR<=R61),
;        smem=0x4000 (16 KiB -> 4 CTAs/SM = 50.0% occupancy @ 0x11 carveout)
;      - QT_VFP6_RD32 = 120 (6,400 B / [32x256] tile); B in [1..16]; 2x unpack reuse
;   2. k_gemv_bn16_hmma_i8g64_sm70
;      - grid=(M_eff/32, split_k, 1), block=256 (8w), regs=64 (MaxR<=R60),
;        smem=0x4000 (16 KiB -> 4 CTAs/SM = 50.0% occupancy @ 0x11 carveout)
;      - QT_I8G64_RD32 = 121 (8,448 B / [32x256] tile); B in [1..16]; 2x unpack reuse
;   3. k_gemv_bn32_hmma_vfp6_sm70
;      - grid=(M_eff/32, split_k, 1), block=256 (8w), regs=80 (MaxR<=R77),
;        smem=0x4000 (16 KiB -> 3 CTAs/SM = 37.5% occupancy @ 0x11 carveout)
;      - QT_VFP6_RD32 = 120; B in [1..32]; 4x unpack reuse; 0 spills
;      - Justification for regs=80 (<=96): holding all 32 FP32 accumulators in
;        R0..R31 achieves 37.5% occupancy (>>25% floor) with 16 KiB SMEM and
;        zero spills, strictly beating 64-reg SMEM accumulator spilling (which
;        requires >=32 KiB SMEM -> 25% occupancy plus 50c/SB HMMA drain stalls).
;   4. k_gemv_bn32_hmma_i8g64_sm70
;      - grid=(M_eff/32, split_k, 1), block=256 (8w), regs=80 (MaxR<=R76),
;        smem=0x4000 (16 KiB -> 3 CTAs/SM = 37.5% occupancy @ 0x11 carveout)
;      - QT_I8G64_RD32 = 121; B in [1..32]; 4x unpack reuse; 0 spills
;
; Shared cbuf0 ABI (100% drop-in compatible with Q21/Q22/DIAMOND emit_bn8_gemm):
;   0x160 u64 out_va          [B, out_stride] (or [split_k, B, out_stride] FP32 if split_k>1)
;   0x168 u64 w_va            QT_VFP6_RD32 or QT_I8G64_RD32 weight slab
;   0x170 u64 x_f16_va        [B, K] FP16 activations
;   0x178 u64 state_va        Optional ACT_STATE_OFF (!=0 overrides B = [+16])
;   0x180 u32 M               Full local output rows (arbitrary multiple of 32)
;   0x184 u32 K               Input columns (multiple of 256)
;   0x188 u32 out_stride      Output row stride in elements (0 -> M_eff)
;   0x18c u32 out_flag        0=FP32 write, 1=FP32 accum (out+=acc), 2=FP16 write (split_k==1)
;   0x190 u32 split_k         Split-K factor (>= 1; <=1 treated as 1)
;   0x194 u32 M_active        Active rows (0 -> M; clamps <= M; FR-Spec early exit)
;   0x198 u32 B_imm           Immediate active batch B (used when state_va == 0)
; ============================================================================

; Guarded shared constants (100% standalone AND co-include safe)
%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef LOP3_AND
%define LOP3_AND                0xc0
%endif
%ifndef LOP3_OR
%define LOP3_OR                 0xfc
%endif
%ifndef LOP3_XOR
%define LOP3_XOR                0x3c
%endif
%ifndef LOP3_AB_OR_C
%define LOP3_AB_OR_C            0xea
%endif

; Q26-local constants (100% Q26_-prefixed -> zero macro/constant collisions)
%define Q26_F16X2_1024          0x64006400      ; {+1024.0h, +1024.0h}
%define Q26_F16X2_NEG_1152      0xe480e480      ; {-1152.0h, -1152.0h}
%define Q26_REUSE_C             (1 << 60)

%macro Q26_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

global k_gemv_bn16_hmma_vfp6_sm70
global k_gemv_bn16_hmma_i8g64_sm70
global k_gemv_bn32_hmma_vfp6_sm70
global k_gemv_bn32_hmma_i8g64_sm70

; ============================================================================
; SHARED Q26 HELPER MACROS (100% Q26_-prefixed, 0 bank conflicts!)
; ============================================================================

; 4-step Volta HMMA.884.F32.F32.ROW.COL macro (100% .reuse on A & B!)
; Args: %1=C_base (8-aligned), %2=A_pair, %3=B_pair, %4=step0_ctrl, %5=step3_ctrl
%macro Q26_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Self-inverse RD32 lane->slot involution: slot(l) = ((l&8)<<1) | ((l&16)>>1) | (l&7)
%macro Q26_CALC_SLOT 5
    S_LOP3_I            %3, %2, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 16, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      %4, RZ, 31, %4, CTRL_ALU(1)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(4)
    S_LOP3_R            %1, %3, %4, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6)
%endmacro

; Exact integer ceil(num / den) for 0 < den <= 4096, 0 <= num < 2^22
; Args: %1=dst, %2=num_reg, %3=den_reg, %4=t1, %5=t2, %6=t3, %7=t4
%macro Q26_CEIL_DIV_U32 7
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
    S_ISETP_U32_R       CMP_GT, P4, %7, %4, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P4
    S_IADD3_I           %5, %1, 1,  RZ, CTRL_ALU(6)
    S_IMAD_R            %7, %5, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, %7, %4, CTRL_YLD(13)
    S_SEL_R             %1, %5, %1, P4, CTRL_ALU(6)
%endmacro

; Exact 18.5-inst V100-FP6 (E2M3) Distance-8 unpack into R32..R35 using 7 temps!
; For half==1, places (hi2 << 4) directly into R32 (eliminates 8th temp reg!).
; Uses non-FTZ HMUL2 (hi=0) -> 0.000000e+00 error across all 64 E2M3 codes incl. e=0!
; Args: %1=R_lo4, %2=R_hi2, %3=half(0|1), %4=R_S_eff, %5=T0, %6=T1, %7=T2, %8=T3, %9=T4, %10=T5, %11=T6
%macro Q26_VFP6_UNPACK_TO_R32 11
    S_SHF_R_U32_2R      %5, RZ, 28, %1, CTRL_ALU(1)         ; lo4 << 4 (pair 1)
    S_SHF_R_U32_2R      %6, RZ, 24, %1, CTRL_ALU(1)         ; lo4 << 8 (pair 2)
    S_SHF_R_U32_I       %7, %1, 4,      CTRL_ALU(1)         ; lo4 >> 4 (pair 3)
    %if %3 == 0
        S_SHF_R_U32_2R  %8,  RZ, 31, %2, CTRL_ALU(1)        ; hi2 << 1 (k=1)
        S_SHF_R_U32_2R  %9,  RZ, 30, %2, CTRL_ALU(1)        ; hi2 << 2 (k=2)
        S_SHF_R_U32_2R  %10, RZ, 29, %2, CTRL_ALU(1)        ; hi2 << 3 (k=3)
    %else
        S_SHF_R_U32_2R  R32, RZ, 28, %2, CTRL_ALU(1)        ; hi2 << 4 (k=4) -> R32!
        S_SHF_R_U32_2R  %8,  RZ, 27, %2, CTRL_ALU(1)        ; hi2 << 5 (k=5)
        S_SHF_R_U32_2R  %9,  RZ, 26, %2, CTRL_ALU(1)        ; hi2 << 6 (k=6)
        S_SHF_R_U32_2R  %10, RZ, 25, %2, CTRL_ALU(1)        ; hi2 << 7 (k=7)
    %endif
    S_LOP3_I            %11, %1, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5,  %5, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %6,  %6, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %7,  %7, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    %if %3 == 0
        S_LOP3_3I       R32, %2,  0x80808080, %11, LOP3_AB_OR_C, CTRL_ALU(1)
    %else
        S_LOP3_3I       R32, R32, 0x80808080, %11, LOP3_AB_OR_C, CTRL_ALU(1)
    %endif
    S_LOP3_3I           R33, %8,  0x80808080, %5,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, %9,  0x80808080, %6,  LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, %10, 0x80808080, %7,  LOP3_AB_OR_C, CTRL_ALU(3) ; INT->H16 = 6c!
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B) ; non-FTZ HMUL2!
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(9)                  ; all R32..R35 >= 9c!
%endmacro

; Exact 12-inst/8-wt INT8 (g=64, FP16) unpack into R32..R35 (0 temp regs!)
; Args: %1=q_lo, %2=q_hi, %3=S_h2, %4=R_1024, %5=R_neg1152
%macro Q26_I8G64_UNPACK_TO_R32 5
    S_PRMT_I            R32, %1, 0x5150, %4, (CTRL_ALU(1) | Q26_REUSE_C)
    S_PRMT_I            R33, %1, 0x5352, %4, (CTRL_ALU(1) | Q26_REUSE_C)
    S_PRMT_I            R34, %2, 0x5150, %4, (CTRL_ALU(1) | Q26_REUSE_C)
    S_PRMT_I            R35, %2, 0x5352, %4, CTRL_ALU(3)            ; INT->H16 = 6c!
    S_HADD2_R           R32, R32, %5, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, %5, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, %5, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, %5, CTRL_ALU(6)                   ; HADD2->HMUL2 = 9c!
    S_HMUL2_R           R32, R32, %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %3, CTRL_ALU(9)                   ; HMUL2->HMMA >= 9c!
%endmacro

; ============================================================================
; SHARED MULTI-PASS 8-WARP K-REDUCTION & OUTPUT EPILOGUE (BN=16 OR BN=32)
;   Uses ONLY registers R32..R61 (NEVER touches accumulators R0..R31!).
;   Reuses SMEM[0..0x23FF] (9 KiB <= 16 KiB) per 8-token group with 0-way
;   bank-conflict-free STS.64 / LDS!
;   Uniform CTA-wide early exit when (g * 8) >= B; non-active threads inside a
;   partially-filled group branch around STG and participate cleanly in BAR.SYNC
;   (zero warp divergence deadlock!).
;   Args: %1=label_prefix, %2=BN_MAX (16 or 32)
; ============================================================================
%macro Q26_MULTIPASS_EPILOGUE 2
    ; Ensure all warps done with X SMEM & drain W(bar 3) + HMMA(bar 1, bar 5) (>= 25c!)
    S_BAR_SYNC          CTRL_WAIT(42, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    ; Re-read tid, lane, bm, sk into R32..R36 (0 persistent regs needed in K-loop!)
    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R33, SR_LANEID,  CTRL_WR(1, 1)
    S_S2R               R35, SR_CTAID_X, CTRL_WR(2, 1)      ; bm
    S_S2R               R36, SR_CTAID_Y, CTRL_WR(3, 1)      ; sk

    ; Load cbuf0 output parameters into R38..R44, R56..R59
    S_MOV_C0            R38, 0x160, CTRL_ALU(1)             ; out_va lo
    S_MOV_C0            R39, 0x164, CTRL_ALU(1)             ; out_va hi
    S_MOV_C0            R56, 0x178, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R57, 0x17c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R40, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R41, 0x188, CTRL_ALU(1)             ; out_stride
    S_MOV_C0            R42, 0x18c, CTRL_ALU(1)             ; out_flag
    S_MOV_C0            R43, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R44, 0x198, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R58, 0x194, CTRL_ALU(6)             ; M_active

    S_LOP3_R            R59, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R58, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R58, R40, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R59, 0, CTRL_YLD(12)
    S_LDG_E             R44, R56, 16, CTRL_WR(4, 2), PRED_P2 ; B = state[+16] (bar 4)
    ; M_eff (R40) = (M_active != 0 && M_active < M) ? M_active : M
    S_SEL_R             R58, R58, R40, P4, CTRL_ALU(6)
    S_SEL_R             R40, R58, R40, P5, CTRL_WAIT(15, 6) ; wait S2R bars 0..3!

    ; Compute warp_id (R34), s_st_off (R37), m (R45), s_ld_base (R46) ONCE!
    S_SHF_R_U32_I       R34, R32, 5,  CTRL_ALU(1)           ; warp_id (0..7)
    S_LOP3_I            R48, R33, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R49, R33, 4,  CTRL_ALU(1)
    S_LOP3_I            R50, R33, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R51, R33, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R48, R49, 4,  R48, CTRL_ALU(1)      ; tok_base
    S_IMAD_I            R50, R50, 2,  R51, CTRL_ALU(6)      ; m_base
    S_IMAD_I            R37, R34, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R48, R48, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R50, R50, 2,    CTRL_ALU(6)
    S_IADD3_R           R37, R37, R48,  RZ, CTRL_ALU(6)
    S_IADD3_R           R37, R37, R50,  RZ, CTRL_ALU(1)     ; s_st_off (R37)
    S_IMAD_I            R45, R35, 32,   R33, CTRL_ALU(1)    ; m = bm*32 + lane
    S_SHL_I             R46, R33, 2,    CTRL_ALU(6)
    S_IMAD_I            R46, R34, 144,  R46, CTRL_ALU(1)    ; s_ld_base = warp*144 + lane*4

    ; Finalize out_stride (R41) & clamp B (R44 <= %2) after waiting B bar 4 (mask 16)
    S_ISETP_U32_I       CMP_NE, P3, R41, 0, CTRL_WAIT_YLD(16, 13)
    S_SEL_R             R41, R41, R40, P3, CTRL_ALU(1)      ; out_stride = nz ? out_stride : M_eff
    S_ISETP_U32_I       CMP_LE, P2, R44, %2, CTRL_YLD(13)
    S_SEL_I             R44, R44, %2, P2, CTRL_ALU(6)       ; B = min(B, BN_MAX)
    S_ISETP_U32_I       CMP_EQ, P2, R44, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; --- Pass 0: Group 0 (R0..R7, tokens 0..7) ---
    S_STS_64            R37, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R6, CTRL_RD(5, 2)
    S_MOV_I             R60, 0, CTRL_ALU(6)                 ; group g = 0
    S_BRA               .%1_ep_red, PRED_PT, CTRL_ALU(5)

.%1_ep_p1:
    ; --- Pass 1: Group 1 (R8..R15, tokens 8..15); uniform CTA exit if B <= 8! ---
    S_ISETP_U32_I       CMP_LE, P2, R44, 8, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_STS_64            R37, 0,   R8,  CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R12, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R10, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R14, CTRL_RD(5, 2)
    S_MOV_I             R60, 1, CTRL_ALU(6)                 ; group g = 1
    S_BRA               .%1_ep_red, PRED_PT, CTRL_ALU(5)

%if %2 == 32
.%1_ep_p2:
    ; --- Pass 2: Group 2 (R16..R23, tokens 16..23); uniform CTA exit if B <= 16! ---
    S_ISETP_U32_I       CMP_LE, P2, R44, 16, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_STS_64            R37, 0,   R16, CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R20, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R18, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R22, CTRL_RD(5, 2)
    S_MOV_I             R60, 2, CTRL_ALU(6)                 ; group g = 2
    S_BRA               .%1_ep_red, PRED_PT, CTRL_ALU(5)

.%1_ep_p3:
    ; --- Pass 3: Group 3 (R24..R31, tokens 24..31); uniform CTA exit if B <= 24! ---
    S_ISETP_U32_I       CMP_LE, P2, R44, 24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_STS_64            R37, 0,   R24, CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R28, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R26, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R30, CTRL_RD(5, 2)
    S_MOV_I             R60, 3, CTRL_ALU(6)                 ; group g = 3
%endif

.%1_ep_red:
    ; Shared 8-warp K-reduction + split_k/FP32/accum/FP16 store for group g (R60)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IMAD_I            R47, R60, 8, R34, CTRL_ALU(6)       ; tok = g*8 + warp_id
    S_ISETP_U32_R       CMP_GE, P2, R47, R44, CTRL_ALU(1)   ; tok >= B?
    S_ISETP_U32_R       CMP_GE, P3, R45, R40, CTRL_YLD(12)  ; m >= M_eff?
    S_BRA               .%1_ep_next, PRED_P2, CTRL_ALU(5)
    S_BRA               .%1_ep_next, PRED_P3, CTRL_ALU(5)

    S_LDS               R48, R46, 0x0000, CTRL_WR(0, 1)
    S_LDS               R49, R46, 0x0480, CTRL_WR(0, 1)
    S_LDS               R50, R46, 0x0900, CTRL_WR(0, 1)
    S_LDS               R51, R46, 0x0d80, CTRL_WR(0, 1)
    S_LDS               R52, R46, 0x1200, CTRL_WR(1, 1)
    S_LDS               R53, R46, 0x1680, CTRL_WR(1, 1)
    S_LDS               R54, R46, 0x1b00, CTRL_WR(1, 1)
    S_LDS               R55, R46, 0x1f80, CTRL_WR(1, 2)
    S_FADD_R            R48, R48, R49, CTRL_WAIT(1, 1)
    S_FADD_R            R50, R50, R51, CTRL_ALU(1)
    S_FADD_R            R52, R52, R53, CTRL_WAIT(2, 1)
    S_FADD_R            R54, R54, R55, CTRL_ALU(6)
    S_FADD_R            R48, R48, R50, CTRL_ALU(1)
    S_FADD_R            R52, R52, R54, CTRL_ALU(6)
    S_FADD_R            R48, R48, R52, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GT, P4, R43, 1, CTRL_YLD(13)
    S_BRA               .%1_p_dir, PRED_NP4, CTRL_ALU(5)
    ; Split-K FP32 output: out[(sk * B + tok) * out_stride + m]
    ; Parity check: R36(E), R58(E), R45(O) -> 2E+1O; R47(O), R41(O), R58(E) -> 2O+1E!
    S_IMAD_R            R58, R44, R41, RZ,  CTRL_ALU(6)     ; B * out_stride
    S_IMAD_R            R58, R36, R58, R45, CTRL_ALU(6)     ; sk*(B*out_stride) + m
    S_IMAD_R            R58, R47, R41, R58, CTRL_ALU(6)     ; + tok*out_stride
    S_IMAD_WIDE_U32_I   R56, R58, 4,   R38, CTRL_ALU(6)
    S_STG_E             R56, 0,   R48, CTRL_RD(5, 2)
    S_BRA               .%1_ep_next, PRED_PT, CTRL_WAIT(32, 5)

.%1_p_dir:
    ; Direct output: out[tok * out_stride + m]
    ; Parity check: R47(O), R41(O), R45(O) -> split into 2 ops to keep 0 bank notes!
    S_IMAD_R            R58, R47, R41, RZ,  CTRL_ALU(6)     ; tok * out_stride
    S_IADD3_R           R58, R58, R45, RZ,  CTRL_ALU(1)     ; + m
    S_ISETP_U32_I       CMP_EQ, P4, R42, 2, CTRL_YLD(13)
    S_BRA               .%1_p_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R56, R58, 4, R38, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R42, 0, CTRL_YLD(13)
    S_LDG_E             R59, R56, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R48, R48, R59, CTRL_ALU(6), PRED_P5
    S_STG_E             R56, 0, R48, CTRL_RD(5, 2)
    S_BRA               .%1_ep_next, PRED_PT, CTRL_WAIT(32, 5)

.%1_p_f16:
    S_IMAD_WIDE_U32_I   R56, R58, 2, R38, CTRL_ALU(6)
    S_F2F_F16_F32       R48, R48, CTRL_WR(3, 4)             ; Phase-2B strict stall >= 4!
    S_STG_E_U16         R56, 0, R48, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)

.%1_ep_next:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R60, 0, CTRL_ALU(1)
%if %2 == 32
    S_ISETP_U32_I       CMP_EQ, P3, R60, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R60, 2, CTRL_YLD(12)
    S_BRA               .%1_ep_p1, PRED_P2, CTRL_ALU(5)
    S_BRA               .%1_ep_p2, PRED_P3, CTRL_ALU(5)
    S_BRA               .%1_ep_p3, PRED_P4, CTRL_ALU(5)
%else
    S_NOP               CTRL_YLD(11)                        ; P2 >= 12c!
    S_BRA               .%1_ep_p1, PRED_P2, CTRL_ALU(5)
%endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    Q26_PAD_256
%endmacro

; ============================================================================
; SHARED BN=16 SETUP MACRO (8-warp RD32, double-buffered X SMEM 0x4000, MaxR<=R61)
;   Args: %1=label_prefix, %2=tile_bytes (6400 or 8448),
;         %3=R_xptr_lo (even), %4=R_sbrem, %5=R_sxst, %6=R_sxld, %7=R_one (odd)
;   Outputs:
;     R0..R15 = 0.0f
;     R40:41  = tile_base = w_va + (bm*n_sb + sb_start)*tile_bytes
;     %3:%3+1 = x_ptr_g0  = x_f16_va + (warp_id*K + sb_start*256 + lane*8)*2
;     %4      = sb_rem    = (sb_end > sb_start) ? (sb_end - sb_start) : 0
;     %5      = s_x_st    (buf 0, group 0; group 1 is +0x1000; flip ^= 0x2000)
;     %6      = s_x_ld    (buf 0, group 0, c=0; group 1 is +0x1000; flip ^= 0x2000)
;     %7      = 1         (odd const for 64-bit IMAD.WIDE increments)
;     R17     = warp_id (0..7), R18 = lane (0..31)
;     P0      = (warp_id < B), P1 = (warp_id + 8 < B)
; ============================================================================
%macro Q26_BN16_SETUP_8W 7
    S_S2R               R26, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R28, SR_CTAID_X, CTRL_WR(1, 1)      ; bm (EVEN)
    S_S2R               R29, SR_CTAID_Y, CTRL_WR(2, 1)      ; sk (ODD)
    S_S2R               R18, SR_LANEID,  CTRL_WR(3, 1)      ; lane (EVEN)

    %assign _q16z 0
    %rep 16
        S_MOV_I         _q16z, F32_ZERO, CTRL_ALU(1)
        %assign _q16z (_q16z + 1)
    %endrep

    S_MOV_C0            R30, 0x178, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R20, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R21, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R22, 0x198, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R23, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R24, 0x194, CTRL_ALU(6)             ; M_active

    S_LOP3_R            R25, R30, R31, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R24, R23, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(12)
    S_LDG_E             R22, R30, 16, CTRL_WR(4, 2), PRED_P2 ; B = state[+16] (bar 4)
    S_SEL_R             R24, R24, R23, P3, CTRL_ALU(6)
    S_SEL_R             R23, R24, R23, P4, CTRL_WAIT(15, 6) ; M_eff, wait S2R(0..3)!
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(6)       ; bm * 32
    S_ISETP_U32_R       CMP_GE, P3, R25, R23, CTRL_YLD(13)  ; M_active CTA early exit!
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P2, R22, 0, CTRL_WAIT_YLD(16, 13) ; wait B bar 4!
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R22, 16, CTRL_YLD(13)
    S_SEL_I             R22, R22, 16, P2, CTRL_ALU(6)       ; clamp B <= 16

    ; Split-K superblock range [R30=sb_start, R31=sb_end)
    S_SHF_R_U32_I       R27, R20, 8, CTRL_ALU(1)            ; n_sb = K / 256 (ODD!)
    S_ISETP_U32_I       CMP_LE, P2, R21, 1, CTRL_ALU(1)
    S_MOV_I             R23, 1, CTRL_YLD(13)
    S_SEL_R             R21, R23, R21, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R21, 1, CTRL_YLD(13)
    S_BRA               .%1_nosk, PRED_P2, CTRL_ALU(5)

    Q26_CEIL_DIV_U32    R25, R27, R21, R23, R24, R30, R31
    S_IMAD_R            R30, R29, R25, RZ, CTRL_ALU(6)      ; sb_start = sk * per_split
    S_IADD3_R           R31, R30, R25, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R31, R31, R27, CTRL_ALU(6)          ; sb_end = min(sb_start+per, n_sb)
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)
.%1_nosk:
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_R             R31, R27, CTRL_ALU(6)
.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; sb_rem (%4) = (sb_end > sb_start) ? (sb_end - sb_start) : 0
    S_ISETP_U32_R       CMP_GT, P2, R31, R30, CTRL_ALU(1)
    S_ISUB_R            R25, R31, R30, CTRL_YLD(12)
    S_SEL_I             %4, R25, 0, P2, CTRL_ALU(1)

    ; warp_id (R17) = tid >> 5; P0 = (warp_id < B), P1 = (warp_id + 8 < B)
    S_SHF_R_U32_I       R17, R26, 5, CTRL_ALU(6)
    S_IADD3_I           R23, R17, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R22, CTRL_ALU(1)   ; P0 = tok_g0 < B
    S_ISETP_U32_R       CMP_LT, P1, R23, R22, CTRL_ALU(1)   ; P1 = tok_g1 < B

    ; x_ptr_g0 (%3:%3+1) = x_f16_va + (warp_id*K + sb_start*256 + lane*8)*2
    S_MOV_C0            %3,     0x170, CTRL_ALU(1)
    S_MOV_C0            (%3+1), 0x174, CTRL_ALU(1)
    S_SHL_I             R24, R30, 8, CTRL_ALU(1)            ; sb_start * 256
    S_SHL_I             R25, R18, 3, CTRL_ALU(6)            ; lane * 8
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)      ; sb_start*256 + lane*8 (EVEN)
    ; Parity: R17(O), R20(E), R24(E) -> 1O+2E = 0 bank notes!
    S_IMAD_R            R24, R17, R20, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %3,  R24, 2,   %3,  CTRL_ALU(1)

    ; s_x_st (%5) = (lane>>3)*1024 + warp_id*128 + (((lane&7) ^ warp_id) << 4)
    S_SHF_R_U32_I       R24, R18, 3, CTRL_ALU(1)            ; chunk64_x
    S_LOP3_I            R25, R18, 7, LOP3_AND, CTRL_ALU(6)  ; c8_x
    S_LOP3_R            R25, R25, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R24, R24, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R25, R25, 4,  CTRL_ALU(6)
    S_IADD3_R           %5,  R24, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           %5,  %5,  R25, RZ, CTRL_ALU(1)

    ; tile_base (R40:41) = w_va + (bm*n_sb + sb_start) * tile_bytes
    ; Parity: R28(E), R27(O), R30(E) -> 2E+1O = 0 bank notes!
    S_IMAD_R            R24, R28, R27, R30, CTRL_ALU(6)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R24, %2, R40, CTRL_ALU(1)

    ; Pre-swizzled 0-way X LDS base (%6) for (buf=0, g=0, c=0)
    S_LOP3_I            R24, R18, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R18, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)            ; chunk64 (0..3)
    S_LOP3_I            R21, R17, 1, LOP3_AND, CTRL_ALU(6)  ; half32 (0..1)
    S_IMAD_I            R24, R25, 4, R24, CTRL_ALU(1)       ; x_row (0..7)
    S_SHL_I             R21, R21, 2, CTRL_ALU(6)            ; h4 (0 or 4)
    S_SHL_I             %6,  R23, 10, CTRL_ALU(1)           ; chunk64 * 1024
    S_LOP3_I            R25, R24, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R25, R25, R21, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R25, RZ, 28, R25, CTRL_ALU(1)       ; swz_x << 4
    S_IMAD_I            %6,  R24, 128, %6, CTRL_ALU(6)
    S_LOP3_R            %6,  %6,  R25, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             %7,  1, CTRL_ALU(1)                 ; R_one (ODD!)
%endmacro

; ============================================================================
; 1. k_gemv_bn16_hmma_vfp6_sm70 (V100-FP6 E2M3 BN=16 RD32 HMMA.884 GEMM)
;    grid = (M_eff/32, split_k, 1), block = 256 (8w), regs = 64 (MaxR = R61),
;    smem = 0x4000 (16 KiB double-buffered X -> 4 CTAs/SM = 50% occupancy!)
;    Weights loaded ONCE from HBM2 per SB & unpacked ONCE per chunk (2x reuse!)
; ============================================================================
align 256
k_gemv_bn16_hmma_vfp6_sm70:
    Q26_BN16_SETUP_8W bn16vfp6, 6400, R54, R51, R58, R59, R61

    ; Rolling pointers from tile_base (R40:41):
    ;   lo4_ptr (R40:41) = tile + warp_id*768 + slot*16
    ;   hi2_ptr (R42:43) = tile + warp_id*768 + 512 + slot*8
    ;   sc_ptr  (R52:53) = tile + 6144 + (warp_id>>1)*64 + slot*2
    Q26_CALC_SLOT       R28, R18, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)            ; grp = warp_id >> 1
    S_SHF_R_U32_2R      R25, RZ, 28, R28, CTRL_ALU(1)       ; slot * 16
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)       ; slot * 8
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(4)       ; slot * 2
    S_IMAD_I            R25, R17, 768, R25, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 768, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R26, 1, R40, CTRL_ALU(1)       ; hi2_ptr
    S_IMAD_WIDE_U32_I   R52, R27, 1, R40, CTRL_ALU(1)       ; sc_ptr
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)       ; lo4_ptr

    S_ISETP_U32_I       CMP_EQ, P2, R51, 0, CTRL_YLD(13)
    S_BRA               .bn16vfp6_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (bar 3) + X_g0, X_g1 (bar 4)
    S_LDG_E_128_EF      R44, R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R48, R42, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R50, R52, 0, CTRL_WR(3, 1)
    S_MOV_C0            R28, 0x184, CTRL_ALU(6)             ; K
    S_IMAD_WIDE_U32_I   R26, R28, 16, R54, CTRL_ALU(6)      ; x_ptr_g1 = x_ptr_g0 + 8*K*2
    S_LDG_E_128         R16, R54, 0, CTRL_WR(4, 1), PRED_P0 ; X_g0 (bar 4)
    S_LDG_E_128         R20, R26, 0, CTRL_WR(4, 2), PRED_P1 ; X_g1 (bar 4)

.bn16vfp6_klp:
    ; 1. Store X_g0 & X_g1 -> double-buffered SMEM (0x4000), ONE BAR.SYNC / SB!
    S_NOP               CTRL_WAIT_YLD(16, 1)                ; wait X bar 4 (releases R26:27, R54:55!)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R20, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R21, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R22, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R23, 0, CTRL_ALU(6), PRED_NP1
    S_STS_128           R58, 0,      R16, CTRL_RD(5, 1)
    S_STS_128           R58, 0x1000, R20, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R54, R61, 512, R54, CTRL_ALU(1)     ; x_ptr_g0 += 512
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R58, R58, 0x2000, LOP3_XOR, CTRL_ALU(1)

    ; 2. Wait W (bar 3 = mask 8), snapshot -> cur regs, prefetch NEXT SB W!
    S_LDS_128           R16, R59, 0,      CTRL_WR(0, 1)     ; X_g0 chunk 0 (bar 0)
    S_LDS_128           R20, R59, 0x1000, CTRL_WR(2, 1)     ; X_g1 chunk 0 (bar 2)
    S_MOV_R             R36, R44, CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R45, CTRL_ALU(1)
    S_MOV_R             R38, R46, CTRL_ALU(1)
    S_MOV_R             R39, R47, CTRL_ALU(1)
    S_MOV_R             R56, R48, CTRL_ALU(1)               ; cur hi2_0
    S_MOV_R             R57, R49, CTRL_ALU(1)               ; cur hi2_1
    S_PRMT_I            R24, R50, 0x1010, RZ, CTRL_ALU(1)   ; S_eff FP16x2
    S_IADD3_I           R51, R51, -1, RZ, CTRL_ALU(4)       ; sb_rem--
    S_ISETP_U32_I       CMP_GT, P6, R51, 0, CTRL_ALU(1)     ; P6 = more SBs?
    S_IMAD_WIDE_U32_I   R40, R61, 6400, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R61, 6400, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R61, 6400, R52, CTRL_YLD(11)   ; P6 >= 12c!
    S_LDG_E_128_EF      R44, R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R48, R42, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R50, R52, 0, CTRL_WR(3, 1), PRED_P6

    ; --- Chunk 0: unpack W ONCE -> feed BOTH C0 (0..7) & C1 (8..15)! ---
    Q26_VFP6_UNPACK_TO_R32 R36, R56, 0, R24, R25, R26, R27, R28, R29, R30, R31
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 1 ---
    S_LOP3_I            R60, R59, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    Q26_VFP6_UNPACK_TO_R32 R37, R56, 1, R24, R25, R26, R27, R28, R29, R30, R31
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 2 ---
    S_LOP3_I            R60, R59, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    Q26_VFP6_UNPACK_TO_R32 R38, R57, 0, R24, R25, R26, R27, R28, R29, R30, R31
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 3 (flip X load buf R59 ^= 0x2000!) ---
    S_LOP3_I            R60, R59, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    S_LOP3_I            R59, R59, 0x2000, LOP3_XOR, CTRL_ALU(1)
    Q26_VFP6_UNPACK_TO_R32 R39, R57, 1, R24, R25, R26, R27, R28, R29, R30, R31
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    S_BRA               .bn16vfp6_ep, PRED_NP6, CTRL_WAIT(34, 5)
    S_MOV_C0            R28, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R28, 16, R54, CTRL_ALU(6)
    S_LDG_E_128         R16, R54, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R20, R26, 0, CTRL_WR(4, 2), PRED_P1
    S_BRA               .bn16vfp6_klp, PRED_PT, CTRL_ALU(5)

.bn16vfp6_ep:
    Q26_MULTIPASS_EPILOGUE bn16vfp6, 16

; ============================================================================
; 2. k_gemv_bn16_hmma_i8g64_sm70 (INT8 g=64 BN=16 RD32 HMMA.884 GEMM)
;    grid = (M_eff/32, split_k, 1), block = 256 (8w), regs = 64 (MaxR = R60),
;    smem = 0x4000 (16 KiB double-buffered X -> 4 CTAs/SM = 50% occupancy!)
; ============================================================================
align 256
k_gemv_bn16_hmma_i8g64_sm70:
    Q26_BN16_SETUP_8W bn16i8, 8448, R50, R52, R53, R54, R55
    S_MOV_I             R56, Q26_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R57, Q26_F16X2_NEG_1152, CTRL_ALU(1)

    ; Rolling pointers from tile_base (R40:41):
    ;   q8_ptr (R40:41) = tile + warp_id*1024 + slot*32
    ;   sc_ptr (R42:43) = tile + 8192 + (warp_id>>1)*64 + slot*2
    Q26_CALC_SLOT       R28, R18, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)            ; grp = warp_id >> 1
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(1)       ; slot * 32
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)       ; slot * 2
    S_IMAD_I            R25, R17, 1024, R25, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,   R27, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R27, 1, R40, CTRL_ALU(1)       ; sc_ptr
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)       ; q8_ptr

    S_ISETP_U32_I       CMP_EQ, P2, R52, 0, CTRL_YLD(13)
    S_BRA               .bn16i8_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (bar 3) + X_g0, X_g1 (bar 4)
    S_LDG_E_128_EF      R28, R40, 0,  CTRL_WR(3, 1)
    S_LDG_E_128_EF      R44, R40, 16, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R48, R42, 0,  CTRL_WR(3, 1)
    S_MOV_C0            R60, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R60, 16, R50, CTRL_ALU(6)      ; x_ptr_g1
    S_LDG_E_128         R16, R50, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R20, R58, 0, CTRL_WR(4, 2), PRED_P1

.bn16i8_klp:
    ; 1. Store X_g0 & X_g1 -> double-buffered SMEM (0x4000), ONE BAR.SYNC / SB!
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R20, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R21, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R22, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R23, 0, CTRL_ALU(6), PRED_NP1
    S_STS_128           R53, 0,      R16, CTRL_RD(5, 1)
    S_STS_128           R53, 0x1000, R20, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R50, R55, 512, R50, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R53, R53, 0x2000, LOP3_XOR, CTRL_ALU(1)

    ; 2. Wait W (bar 3 = mask 8), snapshot -> cur regs, prefetch NEXT SB W!
    S_LDS_128           R16, R54, 0,      CTRL_WR(0, 1)
    S_LDS_128           R20, R54, 0x1000, CTRL_WR(2, 1)
    S_MOV_R             R36, R28, CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R29, CTRL_ALU(1)
    S_MOV_R             R38, R30, CTRL_ALU(1)
    S_MOV_R             R39, R31, CTRL_ALU(1)
    S_MOV_R             R24, R44, CTRL_ALU(1)
    S_MOV_R             R25, R45, CTRL_ALU(1)
    S_MOV_R             R26, R46, CTRL_ALU(1)
    S_MOV_R             R27, R47, CTRL_ALU(1)
    S_PRMT_I            R49, R48, 0x1010, RZ, CTRL_ALU(1)   ; S_h2
    S_IADD3_I           R52, R52, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P6, R52, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 8448, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R55, 8448, R42, CTRL_YLD(11)   ; P6 >= 12c!
    S_LDG_E_128_EF      R28, R40, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128_EF      R44, R40, 16, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R48, R42, 0,  CTRL_WR(3, 1), PRED_P6

    ; --- Chunk 0 (q8[0..1] in R36..37) ---
    Q26_I8G64_UNPACK_TO_R32 R36, R37, R49, R56, R57
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 1 (q8[2..3] in R38..39) ---
    S_LOP3_I            R60, R54, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    Q26_I8G64_UNPACK_TO_R32 R38, R39, R49, R56, R57
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 2 (q8[4..5] in R24..25) ---
    S_LOP3_I            R60, R54, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    Q26_I8G64_UNPACK_TO_R32 R24, R25, R49, R56, R57
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 3 (q8[6..7] in R26..27; flip X load buf R54 ^= 0x2000!) ---
    S_LOP3_I            R60, R54, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    S_LOP3_I            R54, R54, 0x2000, LOP3_XOR, CTRL_ALU(1)
    Q26_I8G64_UNPACK_TO_R32 R26, R27, R49, R56, R57
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    S_BRA               .bn16i8_ep, PRED_NP6, CTRL_WAIT(34, 5)
    S_MOV_C0            R60, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R60, 16, R50, CTRL_ALU(6)
    S_LDG_E_128         R16, R50, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R20, R58, 0, CTRL_WR(4, 2), PRED_P1
    S_BRA               .bn16i8_klp, PRED_PT, CTRL_ALU(5)

.bn16i8_ep:
    Q26_MULTIPASS_EPILOGUE bn16i8, 16

; ============================================================================
; SHARED BN=32 SETUP MACRO (8-warp RD32, 16 KiB X SMEM 0x4000, MaxR <= R77)
;   Args: %1=label_prefix, %2=tile_bytes (6400 or 8448),
;         %3=R_tbase_lo (even), %4=R_xptr_lo (even),
;         %5=R_sbrem, %6=R_sxst, %7=R_sxld, %8=R_one (odd)
;   Outputs:
;     R0..R31 = 0.0f (all 32 accumulators live in registers -> 0 spills!)
;     %3:%3+1 = tile_base
;     %4:%4+1 = x_ptr_g0
;     %5      = sb_rem, %6 = s_x_st, %7 = s_x_ld, %8 = 1 (odd)
;     R37     = warp_id (0..7), R38 = lane (0..31)
;     P0..P3  = (warp_id + {0,8,16,24} < B)
; ============================================================================
%macro Q26_BN32_SETUP_8W 8
    S_S2R               R36, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R44, SR_CTAID_X, CTRL_WR(1, 1)      ; bm (EVEN)
    S_S2R               R45, SR_CTAID_Y, CTRL_WR(2, 1)      ; sk (ODD)
    S_S2R               R38, SR_LANEID,  CTRL_WR(3, 1)      ; lane (EVEN)

    %assign _q32z 0
    %rep 32
        S_MOV_I         _q32z, F32_ZERO, CTRL_ALU(1)
        %assign _q32z (_q32z + 1)
    %endrep

    S_MOV_C0            R46, 0x178, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R47, 0x17c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R40, 0x184, CTRL_ALU(1)             ; K (EVEN)
    S_MOV_C0            R41, 0x190, CTRL_ALU(1)             ; split_k (ODD)
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)             ; B_imm (EVEN)
    S_MOV_C0            R43, 0x180, CTRL_ALU(1)             ; M (ODD)
    S_MOV_C0            R48, 0x194, CTRL_ALU(6)             ; M_active

    S_LOP3_R            R49, R46, R47, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R48, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R48, R43, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R49, 0, CTRL_YLD(12)
    S_LDG_E             R42, R46, 16, CTRL_WR(4, 2), PRED_P2 ; B = state[+16] (bar 4)
    S_SEL_R             R48, R48, R43, P3, CTRL_ALU(6)
    S_SEL_R             R43, R48, R43, P4, CTRL_WAIT(15, 6) ; M_eff, wait S2R(0..3)!
    S_SHF_R_U32_2R      R49, RZ, 27, R44, CTRL_ALU(6)       ; bm * 32
    S_ISETP_U32_R       CMP_GE, P3, R49, R43, CTRL_YLD(13)  ; M_active CTA early exit!
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P2, R42, 0, CTRL_WAIT_YLD(16, 13) ; wait B bar 4!
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R42, 32, CTRL_YLD(13)
    S_SEL_I             R42, R42, 32, P2, CTRL_ALU(6)       ; clamp B <= 32

    ; Split-K superblock range [R50=sb_start, R51=sb_end)
    S_SHF_R_U32_I       R39, R40, 8, CTRL_ALU(1)            ; n_sb = K / 256 (ODD!)
    S_ISETP_U32_I       CMP_LE, P2, R41, 1, CTRL_ALU(1)
    S_MOV_I             R43, 1, CTRL_YLD(13)
    S_SEL_R             R41, R43, R41, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R41, 1, CTRL_YLD(13)
    S_BRA               .%1_nosk, PRED_P2, CTRL_ALU(5)

    Q26_CEIL_DIV_U32    R49, R39, R41, R43, R48, R50, R51
    S_IMAD_R            R50, R45, R49, RZ, CTRL_ALU(6)      ; sb_start
    S_IADD3_R           R51, R50, R49, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R51, R51, R39, CTRL_ALU(6)          ; sb_end
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)
.%1_nosk:
    S_MOV_I             R50, 0, CTRL_ALU(1)
    S_MOV_R             R51, R39, CTRL_ALU(6)
.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; sb_rem (%5) = (sb_end > sb_start) ? (sb_end - sb_start) : 0
    S_ISETP_U32_R       CMP_GT, P4, R51, R50, CTRL_ALU(1)
    S_ISUB_R            R49, R51, R50, CTRL_YLD(12)
    S_SEL_I             %5, R49, 0, P4, CTRL_ALU(1)

    ; warp_id (R37) = tid >> 5; P0..P3 = (warp_id + {0,8,16,24} < B)
    S_SHF_R_U32_I       R37, R36, 5, CTRL_ALU(6)
    S_IADD3_I           R43, R37, 8,  RZ, CTRL_ALU(1)
    S_IADD3_I           R48, R37, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R49, R37, 24, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R37, R42, CTRL_ALU(1)   ; tok_g0 < B
    S_ISETP_U32_R       CMP_LT, P1, R43, R42, CTRL_ALU(1)   ; tok_g1 < B
    S_ISETP_U32_R       CMP_LT, P2, R48, R42, CTRL_ALU(1)   ; tok_g2 < B
    S_ISETP_U32_R       CMP_LT, P3, R49, R42, CTRL_ALU(1)   ; tok_g3 < B

    ; x_ptr_g0 (%4:%4+1) = x_f16_va + (warp_id*K + sb_start*256 + lane*8)*2
    S_MOV_C0            %4,     0x170, CTRL_ALU(1)
    S_MOV_C0            (%4+1), 0x174, CTRL_ALU(1)
    S_SHL_I             R48, R50, 8, CTRL_ALU(1)            ; sb_start * 256
    S_SHL_I             R49, R38, 3, CTRL_ALU(6)            ; lane * 8
    S_IADD3_R           R48, R48, R49, RZ, CTRL_ALU(6)      ; EVEN
    ; Parity: R37(O), R40(E), R48(E) -> 1O+2E = 0 bank notes!
    S_IMAD_R            R48, R37, R40, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %4,  R48, 2,   %4,  CTRL_ALU(1)

    ; s_x_st (%6) = (lane>>3)*1024 + warp_id*128 + (((lane&7) ^ warp_id) << 4)
    S_SHF_R_U32_I       R48, R38, 3, CTRL_ALU(1)
    S_LOP3_I            R49, R38, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R37, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R48, R48, 10, CTRL_ALU(1)
    S_SHL_I             R43, R37, 7,  CTRL_ALU(6)
    S_SHL_I             R49, R49, 4,  CTRL_ALU(6)
    S_IADD3_R           %6,  R48, R43, RZ, CTRL_ALU(6)
    S_IADD3_R           %6,  %6,  R49, RZ, CTRL_ALU(1)

    ; tile_base (%3:%3+1) = w_va + (bm*n_sb + sb_start) * tile_bytes
    ; Parity: R44(E), R39(O), R50(E) -> 2E+1O = 0 bank notes!
    S_IMAD_R            R48, R44, R39, R50, CTRL_ALU(6)
    S_MOV_C0            %3,     0x168, CTRL_ALU(1)
    S_MOV_C0            (%3+1), 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %3, R48, %2, %3, CTRL_ALU(1)

    ; Pre-swizzled 0-way X LDS base (%7) for (g=0, c=0)
    S_LOP3_I            R48, R38, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R49, R38, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R37, 1, CTRL_ALU(1)
    S_LOP3_I            R41, R37, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R48, R49, 4, R48, CTRL_ALU(1)
    S_SHL_I             R41, R41, 2, CTRL_ALU(6)
    S_SHL_I             %7,  R43, 10, CTRL_ALU(1)
    S_LOP3_I            R49, R48, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R41, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R49, RZ, 28, R49, CTRL_ALU(1)
    S_IMAD_I            %7,  R48, 128, %7, CTRL_ALU(6)
    S_LOP3_R            %7,  %7,  R49, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             %8,  1, CTRL_ALU(1)
%endmacro

; Shared BN=32 4-group HMMA chunk body:
;   - Interleaves C0/C1 and C2/C3 (>=16c spacing between same-accumulator HMMAs!)
;   - Hardware WR=1 scoreboard tracks HMMA accumulator writeback (matching ptxas SM70!)
;   - Hardware RD=5 scoreboard tracks HMMA source reads before LDS.128 / unpack overwrites!
%macro Q26_BN32_HMMA_4GRP 1
    Q26_HMMA_RC4        0,  36, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8,  40, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0,  38, 34, CTRL_WAIT(2, 2), CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_LDS_128           R36, %1, 0x2000, CTRL_WR_WAIT(0, 32, 1) ; prefetch X_g2 -> R36..39 (after RD bar 5!)
    Q26_HMMA_RC4        8,  42, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_LDS_128           R40, %1, 0x3000, CTRL_WR_WAIT(2, 32, 1) ; prefetch X_g3 -> R40..43 (after RD bar 5!)
    Q26_HMMA_RC4        16, 36, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        24, 40, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        16, 38, 34, CTRL_WAIT(2, 2), CTRL_WR_RD_WAIT(1, 5, 0, 2)
    Q26_HMMA_RC4        24, 42, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)
%endmacro

; ============================================================================
; 3. k_gemv_bn32_hmma_vfp6_sm70 (V100-FP6 E2M3 BN=32 RD32 HMMA.884 GEMM)
;    grid = (M_eff/32, split_k, 1), block = 256 (8w), regs = 80 (MaxR = R77),
;    smem = 0x4000 (16 KiB single-buffered X -> 3 CTAs/SM = 37.5% occupancy!)
; ============================================================================
align 256
k_gemv_bn32_hmma_vfp6_sm70:
    Q26_BN32_SETUP_8W bn32vfp6, 6400, R66, R72, R74, R75, R76, R77

    ; Rolling pointers from tile_base (R66:67):
    Q26_CALC_SLOT       R61, R38, R58, R59, R60
    S_SHF_R_U32_I       R62, R37, 1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R58, RZ, 28, R61, CTRL_ALU(1)
    S_SHF_R_U32_2R      R59, RZ, 29, R61, CTRL_ALU(1)
    S_SHF_R_U32_2R      R60, RZ, 31, R61, CTRL_ALU(4)
    S_IMAD_I            R58, R37, 768, R58, CTRL_ALU(1)
    S_IMAD_I            R59, R37, 768, R59, CTRL_ALU(1)
    S_IMAD_I            R60, R62, 64,  R60, CTRL_ALU(6)
    S_IADD3_I           R59, R59, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R60, R60, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R68, R59, 1, R66, CTRL_ALU(1)       ; hi2_ptr
    S_IMAD_WIDE_U32_I   R70, R60, 1, R66, CTRL_ALU(1)       ; sc_ptr
    S_IMAD_WIDE_U32_I   R66, R58, 1, R66, CTRL_ALU(6)       ; lo4_ptr

    S_ISETP_U32_I       CMP_EQ, P4, R74, 0, CTRL_YLD(13)
    S_BRA               .bn32vfp6_ep, PRED_P4, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (bar 3) + X_g0, X_g1 (bar 4)
    S_LDG_E_128_EF      R48, R66, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R52, R68, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R54, R70, 0, CTRL_WR(3, 1)
    S_MOV_C0            R62, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R62, 16, R72, CTRL_ALU(6)      ; x_ptr_g1
    S_LDG_E_128         R36, R72, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R58, 0, CTRL_WR(4, 2), PRED_P1

.bn32vfp6_klp:
    ; 1. Store X_g0, X_g1 -> SMEM[0x0000..0x1FFF], issue X_g2, X_g3 LDGs (bar 4)
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R37, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R38, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R39, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R43, 0, CTRL_ALU(6), PRED_NP1
    S_STS_128           R75, 0x0000, R36, CTRL_RD(5, 1)
    S_STS_128           R75, 0x1000, R40, CTRL_RD(5, 1)
    S_MOV_C0            R62, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R62, 32, R72, CTRL_ALU(1)      ; x_ptr_g2 = x_ptr_g0 + 16*K*2
    S_IMAD_WIDE_U32_I   R60, R62, 48, R72, CTRL_WAIT(32, 6) ; x_ptr_g3; wait STS bar 5!
    S_LDG_E_128         R36, R58, 0, CTRL_WR(4, 1), PRED_P2
    S_LDG_E_128         R40, R60, 0, CTRL_WR(4, 1), PRED_P3

    ; 2. Behind X_g2/g3 L2 latency: wait W (bar 3), snapshot cur W, prefetch NEXT SB W!
    S_MOV_R             R44, R48, CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R45, R49, CTRL_ALU(1)
    S_MOV_R             R46, R50, CTRL_ALU(1)
    S_MOV_R             R47, R51, CTRL_ALU(1)
    S_MOV_R             R56, R52, CTRL_ALU(1)
    S_MOV_R             R57, R53, CTRL_ALU(1)
    S_PRMT_I            R55, R54, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R74, R74, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P6, R74, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R66, R77, 6400, R66, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R68, R77, 6400, R68, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R70, R77, 6400, R70, CTRL_YLD(11)   ; P6 >= 12c!
    S_LDG_E_128_EF      R48, R66, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R52, R68, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R54, R70, 0, CTRL_WR(3, 1), PRED_P6

    ; 3. Store X_g2, X_g3 -> SMEM[0x2000..0x3FFF], advance x_ptr_g0, BAR.SYNC!
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R37, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R38, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R39, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R43, 0, CTRL_ALU(6), PRED_NP3
    S_STS_128           R75, 0x2000, R36, CTRL_RD(5, 1)
    S_STS_128           R75, 0x3000, R40, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R72, R77, 512, R72, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; --- Chunk 0 (lo4[0], hi2_0, half=0 -> 4x reuse across C0..C3!) ---
    S_LDS_128           R36, R76, 0x0000, CTRL_WR(0, 1)
    S_LDS_128           R40, R76, 0x1000, CTRL_WR(2, 1)
    Q26_VFP6_UNPACK_TO_R32 R44, R56, 0, R55, R58, R59, R60, R61, R62, R63, R64
    Q26_BN32_HMMA_4GRP  R76

    ; --- Chunk 1 (lo4[1], hi2_0, half=1) ---
    S_LOP3_I            R65, R76, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R65, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R65, 0x1000, CTRL_WR(2, 1)
    Q26_VFP6_UNPACK_TO_R32 R45, R56, 1, R55, R58, R59, R60, R61, R62, R63, R64
    Q26_BN32_HMMA_4GRP  R65

    ; --- Chunk 2 (lo4[2], hi2_1, half=0) ---
    S_LOP3_I            R65, R76, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R65, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R65, 0x1000, CTRL_WR(2, 1)
    Q26_VFP6_UNPACK_TO_R32 R46, R57, 0, R55, R58, R59, R60, R61, R62, R63, R64
    Q26_BN32_HMMA_4GRP  R65

    ; --- Chunk 3 (lo4[3], hi2_1, half=1) ---
    S_LOP3_I            R65, R76, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R65, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R65, 0x1000, CTRL_WR(2, 1)
    Q26_VFP6_UNPACK_TO_R32 R47, R57, 1, R55, R58, R59, R60, R61, R62, R63, R64
    Q26_BN32_HMMA_4GRP  R65

    S_BRA               .bn32vfp6_ep, PRED_NP6, CTRL_WAIT(34, 5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_C0            R62, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R62, 16, R72, CTRL_ALU(6)
    S_LDG_E_128         R36, R72, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R58, 0, CTRL_WR(4, 2), PRED_P1
    S_BRA               .bn32vfp6_klp, PRED_PT, CTRL_ALU(5)

.bn32vfp6_ep:
    Q26_MULTIPASS_EPILOGUE bn32vfp6, 32

; ============================================================================
; 4. k_gemv_bn32_hmma_i8g64_sm70 (INT8 g=64 BN=32 RD32 HMMA.884 GEMM)
;    grid = (M_eff/32, split_k, 1), block = 256 (8w), regs = 80 (MaxR = R76),
;    smem = 0x4000 (16 KiB single-buffered X -> 3 CTAs/SM = 37.5% occupancy!)
; ============================================================================
align 256
k_gemv_bn32_hmma_i8g64_sm70:
    Q26_BN32_SETUP_8W bn32i8, 8448, R62, R66, R68, R69, R70, R71
    S_MOV_I             R72, Q26_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R73, Q26_F16X2_NEG_1152, CTRL_ALU(1)

    ; Rolling pointers from tile_base (R62:63):
    Q26_CALC_SLOT       R56, R38, R52, R53, R54
    S_SHF_R_U32_I       R57, R37, 1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R52, RZ, 27, R56, CTRL_ALU(1)
    S_SHF_R_U32_2R      R54, RZ, 31, R56, CTRL_ALU(5)
    S_IMAD_I            R52, R37, 1024, R52, CTRL_ALU(1)
    S_IMAD_I            R54, R57, 64,   R54, CTRL_ALU(6)
    S_IADD3_I           R54, R54, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R54, 1, R62, CTRL_ALU(1)       ; sc_ptr
    S_IMAD_WIDE_U32_I   R62, R52, 1, R62, CTRL_ALU(6)       ; q8_ptr

    S_ISETP_U32_I       CMP_EQ, P4, R68, 0, CTRL_YLD(13)
    S_BRA               .bn32i8_ep, PRED_P4, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (bar 3) + X_g0, X_g1 (bar 4)
    S_LDG_E_128_EF      R52, R62, 0,  CTRL_WR(3, 1)
    S_LDG_E_128_EF      R56, R62, 16, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R60, R64, 0,  CTRL_WR(3, 1)
    S_MOV_C0            R76, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R74, R76, 16, R66, CTRL_ALU(6)      ; x_ptr_g1
    S_LDG_E_128         R36, R66, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R74, 0, CTRL_WR(4, 2), PRED_P1

.bn32i8_klp:
    ; 1. Store X_g0, X_g1 -> SMEM[0x0000..0x1FFF], issue X_g2, X_g3 LDGs (bar 4)
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R37, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R38, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R39, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R43, 0, CTRL_ALU(6), PRED_NP1
    S_STS_128           R69, 0x0000, R36, CTRL_RD(5, 1)
    S_STS_128           R69, 0x1000, R40, CTRL_RD(5, 1)
    S_MOV_C0            R44, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R74, R44, 32, R66, CTRL_ALU(1)      ; x_ptr_g2
    S_IMAD_WIDE_U32_I   R76, R44, 48, R66, CTRL_WAIT(32, 6) ; x_ptr_g3; wait STS bar 5!
    S_LDG_E_128         R36, R74, 0, CTRL_WR(4, 1), PRED_P2
    S_LDG_E_128         R40, R76, 0, CTRL_WR(4, 1), PRED_P3

    ; 2. Behind X_g2/g3 L2 latency: wait W (bar 3), snapshot cur W, prefetch NEXT SB W!
    S_MOV_R             R44, R52, CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R45, R53, CTRL_ALU(1)
    S_MOV_R             R46, R54, CTRL_ALU(1)
    S_MOV_R             R47, R55, CTRL_ALU(1)
    S_MOV_R             R48, R56, CTRL_ALU(1)
    S_MOV_R             R49, R57, CTRL_ALU(1)
    S_MOV_R             R50, R58, CTRL_ALU(1)
    S_MOV_R             R51, R59, CTRL_ALU(1)
    S_PRMT_I            R61, R60, 0x1010, RZ, CTRL_ALU(1)
    S_IADD3_I           R68, R68, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P6, R68, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R71, 8448, R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R64, R71, 8448, R64, CTRL_YLD(11)   ; P6 >= 12c!
    S_LDG_E_128_EF      R52, R62, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128_EF      R56, R62, 16, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R60, R64, 0,  CTRL_WR(3, 1), PRED_P6

    ; 3. Store X_g2, X_g3 -> SMEM[0x2000..0x3FFF], advance x_ptr_g0, BAR.SYNC!
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R37, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R38, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R39, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R43, 0, CTRL_ALU(6), PRED_NP3
    S_STS_128           R69, 0x2000, R36, CTRL_RD(5, 1)
    S_STS_128           R69, 0x3000, R40, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R66, R71, 512, R66, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; --- Chunk 0 (q8[0..1] in R44..45) ---
    S_LDS_128           R36, R70, 0x0000, CTRL_WR(0, 1)
    S_LDS_128           R40, R70, 0x1000, CTRL_WR(2, 1)
    Q26_I8G64_UNPACK_TO_R32 R44, R45, R61, R72, R73
    Q26_BN32_HMMA_4GRP  R70

    ; --- Chunk 1 (q8[2..3] in R46..47) ---
    S_LOP3_I            R76, R70, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R76, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R76, 0x1000, CTRL_WR(2, 1)
    Q26_I8G64_UNPACK_TO_R32 R46, R47, R61, R72, R73
    Q26_BN32_HMMA_4GRP  R76

    ; --- Chunk 2 (q8[4..5] in R48..49) ---
    S_LOP3_I            R76, R70, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R76, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R76, 0x1000, CTRL_WR(2, 1)
    Q26_I8G64_UNPACK_TO_R32 R48, R49, R61, R72, R73
    Q26_BN32_HMMA_4GRP  R76

    ; --- Chunk 3 (q8[6..7] in R50..51) ---
    S_LOP3_I            R76, R70, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R76, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R76, 0x1000, CTRL_WR(2, 1)
    Q26_I8G64_UNPACK_TO_R32 R50, R51, R61, R72, R73
    Q26_BN32_HMMA_4GRP  R76

    S_BRA               .bn32i8_ep, PRED_NP6, CTRL_WAIT(34, 5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_C0            R76, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R74, R76, 16, R66, CTRL_ALU(6)
    S_LDG_E_128         R36, R66, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R74, 0, CTRL_WR(4, 2), PRED_P1
    S_BRA               .bn32i8_klp, PRED_PT, CTRL_ALU(5)

.bn32i8_ep:
    Q26_MULTIPASS_EPILOGUE bn32i8, 32
