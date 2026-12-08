; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_diamond_v3_fast_sm70.asm - Diamond v3 Fused INT3 g=128 Prefill Suite
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100: Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero cuBLAS. Zero libc. Zero libcuda.so.
;
; Two strictly tail-appended 256(N)x128(M) 8-warp HMMA.884.F16.F16 HSK kernels
; (0 edits to prior 196 kernels / 102,048 slots / 1,632,768 B .rodata prefix):
;
;   1. k_gemm_i3g128_rd32_h884_sm70          grid=(80,1,1), blk=256(8w), regs=192, smem=0xC400
;      - Direct QT_I3G128_RD32 (3,200 B / [32x256], g=128) fused prefill GEMM.
;      - Drop-in cbuf0 ABI to k_gemm_vfp6_rd32_h884_sm70 (0x160..0x1f4):
;        1/2/3-way CTA fusion, out_flag=0/1/2, SP-TP 2x L2-lockstep, deterministic
;        atomicAdd Stream-K reduction, and warp-gated half-N helper (B <= 128).
;
;   2. k_gemm_i3g128_rd32_swiglu_h884_sm70   grid=(80,1,1), blk=256(8w), regs=192, smem=0xC400
;      - Direct QT_I3G128_RD32 fused Dual-GEMM 256x(64 gate + 64 up) + exact
;        FP32 SiLU(gate)*up -> FP16.
;      - Drop-in cbuf0 ABI to k_gemm_vfp6_rd32_swiglu_h884_sm70 (0x160..0x1cc).
;
; Exact zero-XU offset-binary unpack (bit-identical to k_dq_i3g128_f16_sm70):
;   * 10 B/thread per K=32 tile: lo2 (4 B LDG.E), hi1 (4 B LDG.E), sc (2 B LDG.E.U16).
;   * Branchless half selection via PRMT(hi1, R148, RZ) where
;       R148 = 0x7270 (half=0: w0..w15) or 0x7371 (half=1: w16..w31).
;   * q in [0..7] -> (0x6400 | q) + (-1028.0h = 0xE404) -> non-FTZ HMUL2 by S_h2.
;   * All 48 unpack instructions hidden inside existing HMMA.884 STEP0 AUX slots
;     with 0 extra loop cycles; MaxR = R183 (<= 190 under regs=192).
;
; Reuses shared DF_* (kernels_diamond_fast_sm70.asm), DV3_* (kernels_diamond_v3_sm70.asm),
; and S_PRMT_R (kernels_decode_rd32_sm70.asm) macros included earlier in kernels_all_q38.asm.
; ============================================================================

global k_gemm_i3g128_rd32_h884_sm70
global k_gemm_i3g128_rd32_swiglu_h884_sm70

; Unpack 16 QT_I3G128_RD32 weights (R80=lo2, R82=hi1, R83=sc_u16) -> R84..R91 FP16x2
; Persistent inputs: R138 = 0x64006400 (+1024.0h), R145 = 0xe404e404 (-1028.0h),
;                    R148 = 0x7270 (half=0) | 0x7371 (half=1).
; Scratch: R168..R175, R92 (S_h2). Arg %1 = scoreboard barrier mask (2 in prologue, 0 in helper).
%macro DV3F_P0_UNPACK_I3G128_16 1
    S_PRMT_I            R92,  R83, 0x1010, RZ, CTRL_WAIT(%1, 1)         ; S_h2 = {sc, sc}
    S_PRMT_R            R82,  R82, R148,   RZ, CTRL_ALU(1)              ; {0, odd_hi8, 0, even_hi8}
    ; 7 shifts for lo2 (p=1..7; p=0 uses R80 unshifted)
    S_SHF_R_U32_I       R168, R80, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R169, R80, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R170, R80, 6,  CTRL_ALU(1)
    S_SHF_R_U32_I       R171, R80, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R172, R80, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R173, R80, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R174, R80, 14, CTRL_ALU(1)
    ; 8 LOP3 mask + bias (+1024.0h in R138); gap from SHF = 7c >= 4c
    S_LOP3_3I           R175, R80,  0x00030003, R138, LOP3_AB_OR_C, (CTRL_ALU(1) | DF_REUSE_C)
    S_LOP3_3I           R168, R168, 0x00030003, R138, LOP3_AB_OR_C, (CTRL_ALU(1) | DF_REUSE_C)
    S_LOP3_3I           R169, R169, 0x00030003, R138, LOP3_AB_OR_C, (CTRL_ALU(1) | DF_REUSE_C)
    S_LOP3_3I           R170, R170, 0x00030003, R138, LOP3_AB_OR_C, (CTRL_ALU(1) | DF_REUSE_C)
    S_LOP3_3I           R171, R171, 0x00030003, R138, LOP3_AB_OR_C, (CTRL_ALU(1) | DF_REUSE_C)
    S_LOP3_3I           R172, R172, 0x00030003, R138, LOP3_AB_OR_C, (CTRL_ALU(1) | DF_REUSE_C)
    S_LOP3_3I           R173, R173, 0x00030003, R138, LOP3_AB_OR_C, (CTRL_ALU(1) | DF_REUSE_C)
    S_LOP3_3I           R174, R174, 0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    ; 7 shifts for hi1 MSB plane (p=0..7 except p=2 unshifted); gap from PRMT R82 = 16c >= 4c
    S_SHF_R_U32_2R      R84, RZ, 30, R82, CTRL_ALU(1)                   ; p=0: h << 2
    S_SHF_R_U32_2R      R85, RZ, 31, R82, CTRL_ALU(1)                   ; p=1: h << 1
    S_SHF_R_U32_I       R87, R82, 1,      CTRL_ALU(1)                   ; p=3: h >> 1
    S_SHF_R_U32_I       R88, R82, 2,      CTRL_ALU(1)                   ; p=4: h >> 2
    S_SHF_R_U32_I       R89, R82, 3,      CTRL_ALU(1)                   ; p=5: h >> 3
    S_SHF_R_U32_I       R90, R82, 4,      CTRL_ALU(1)                   ; p=6: h >> 4
    S_SHF_R_U32_I       R91, R82, 5,      CTRL_ALU(1)                   ; p=7: h >> 5
    ; 8 LOP3 merge bit-2 MSB into R84..R91; gap from hi1 SHF >= 7c >= 4c
    S_LOP3_3I           R84, R84, 0x00040004, R175, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R85, R85, 0x00040004, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R86, R82, 0x00040004, R169, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R87, R87, 0x00040004, R170, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R88, R88, 0x00040004, R171, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R89, R89, 0x00040004, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R90, R90, 0x00040004, R173, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R91, R91, 0x00040004, R174, LOP3_AB_OR_C, CTRL_ALU(1) ; 8c -> HADD2 (>= 6c!)
    ; 8 HADD2 subtract 1028.0h -> exact FP16(q - 4) in [-4..+3]
    S_HADD2_R           R84, R84, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R85, R85, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R86, R86, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R87, R87, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R88, R88, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R89, R89, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R90, R90, R145, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R91, R91, R145, CTRL_ALU(2)                     ; 9c -> HMUL2 (>= 9c!)
    ; 8 non-FTZ HMUL2 by S_h2 (preserves IEEE-754 FP16 subnormals bit-for-bit!)
    S_HMUL2_R           R84, R84, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R85, R85, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R86, R86, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R87, R87, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R88, R88, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R89, R89, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R90, R90, R92, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R91, R91, R92, CTRL_ALU(9)                      ; all R84..R91 >= 9c -> STS.64!
%endmacro

; Advance QT_I3G128_RD32 walking pointers from k_idx (R136) -> k_idx + 1 (after bar 5 wait!)
;   sub = k_idx & 7, sub4 = k_idx & 3:
;   * lo2_ptr & hi1_ptr: +384 B (sub < 7), +512 B (sub == 7). Check: 7*384 + 512 = 3200 B.
;   * sc_ptr (g=128):    +0 B (sub in {0,1,2,4,5,6}), +64 B (sub == 3), +3136 B (sub == 7).
;                        Check: 64 + 3136 = 3200 B.
%macro DV3F_ADVANCE_WPTR_I3G128 0
    S_LOP3_I            R168, R136, 7, LOP3_AND, CTRL_WAIT(32, 1)       ; sub  = k_idx & 7 (wait bar 5!)
    S_LOP3_I            R169, R136, 3, LOP3_AND, CTRL_ALU(6)            ; sub4 = k_idx & 3
    S_ISETP_U32_I       CMP_EQ, P1, R168, 7, CTRL_ALU(1)                ; P1 = (sub == 7)
    S_ISETP_U32_I       CMP_EQ, P2, R169, 3, CTRL_ALU(1)                ; P2 = (sub4 == 3)
    S_MOV_I             R170, 512,  CTRL_ALU(1)
    S_MOV_I             R171, 64,   CTRL_ALU(1)
    S_MOV_I             R172, 3136, CTRL_ALU(6)
    S_SEL_I             R170, R170, 384, P1, CTRL_ALU(1)                ; step_lh (384 or 512)
    S_SEL_I             R171, R171, 0,   P2, CTRL_ALU(6)                ; step_sc_in (0 or 64)
    S_SEL_R             R171, R172, R171, P1, CTRL_ALU(1)               ; step_sc (0, 64, or 3136)
    S_IADD3_I           R136, R136, 1, RZ, CTRL_ALU(6)                  ; k_idx++
    S_IMAD_WIDE_U32_R   R130, R139, R170, R130, CTRL_ALU(1)             ; lo2_ptr += step_lh
    S_IMAD_WIDE_U32_R   R132, R139, R170, R132, CTRL_ALU(1)             ; hi1_ptr += step_lh
    S_IMAD_WIDE_U32_R   R182, R139, R171, R182, CTRL_ALU(6)             ; sc_ptr  += step_sc
%endmacro

; Stage-0 Prologue for 256x128 QT_I3G128_RD32 (Arg %1 = B1_OFF: 0x100 single, 0x200 dual)
%macro DV3F_PROLOGUE_STAGE0_I3G128 1
    DF_S_R2P            R137, 0x78, CTRL_YLD(12)
    ; Zero OOB X staging registers once (predicated LDG inside K-loop keeps them 0)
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

    ; Issue L1-cached QT_I3G128_RD32 W loads (10 B/thread, bar 1, rd=5)
    S_LDG_E             R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E             R82, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E_U16         R83, R182, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DV3F_ADVANCE_WPTR_I3G128
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    DV3F_P0_UNPACK_I3G128_16 2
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
    S_LDS_128           R108, R143, (%1),  CTRL_WR(2, 2)
%endmacro

; Warp-Gated Half-N Helper Loop (warps 4..7 when bn*256 + 128 >= B: fills SMEM, skips 256 HMMAs!)
; Arg %1 = loop label
%macro DV3F_KLOOP_HELPER_I3G128 1
%1:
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
    S_LDG_E             R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E             R82, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_LDG_E_U16         R83, R182, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    DV3F_ADVANCE_WPTR_I3G128
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 7, 1)         ; wait bar 0|1|2
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    DV3F_P0_UNPACK_I3G128_16 0                                          ; bar 1 already waited above
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(1)
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %1, PRED_P0, CTRL_ALU(5)
%endmacro

; Native Volta HMMA.884.F16.F16 256x128 K-loop (QT_I3G128_RD32, g=128, 3,200 B/tile)
; All 48 zero-XU unpack instructions hidden inside STEP0 AUX slots (k-step 2..5, 0 extra cycles!).
; Args: %1 = B1_OFF (0x100 single, 0x200 dual), %2 = loop label
%macro DV3F_KLOOP_256x128_I3G128 2
%2:
    ; --- k-step 0 (ping R96..111; LDS pong k=1; issue W & X LDGs for next stage) ---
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
    S_LDG_E             R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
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

    ; --- k-step 1 (pong R112..127; LDS ping k=2; advance X & I3G128 W ptrs) ---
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
    S_LOP3_I            R169, R136, 3, LOP3_AND, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    DF_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_EQ, P3, R168, 7, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_EQ, P4, R169, 3, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_MOV_I             R170, 512, CTRL_ALU(1)
    S_MOV_I             R171, 64,  CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SEL_I             R170, R170, 384, P3, CTRL_ALU(1)
    S_SEL_I             R171, R171, 0,   P4, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_MOV_I             R172, 3136, CTRL_ALU(2)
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

    ; --- k-step 2 (ping R96..111; LDS pong k=3; finish W ptrs; wait bar 1 & start unpack) ---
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
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_PRMT_I            R92, R83, 0x1010, RZ, CTRL_WAIT(2, 1)
    S_PRMT_R            R82, R82, R148,   RZ, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R168, R80, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R169, R80, 4, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R170, R80, 6, CTRL_ALU(1)
    S_SHF_R_U32_I       R171, R80, 8, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R172, R80, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R173, R80, 12, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R174, R80, 14, CTRL_ALU(1)
    S_LOP3_3I           R175, R80,  0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R168, 0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R169, R169, 0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)

    ; --- k-step 3 (pong R112..127; LDS ping k=4; continue I3G128 unpack) ---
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
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R170, R170, 0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R171, R171, 0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R172, 0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R173, R173, 0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R174, R174, 0x00030003, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_2R      R84, RZ, 30, R82, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R85, RZ, 31, R82, CTRL_ALU(1)
    S_SHF_R_U32_I       R87, R82, 1, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R88, R82, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R89, R82, 3, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R90, R82, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R91, R82, 5, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R84, R84, 0x00040004, R175, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R85, R85, 0x00040004, R168, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R86, R82, 0x00040004, R169, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R87, R87, 0x00040004, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R88, R88, 0x00040004, R171, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R89, R89, 0x00040004, R172, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R90, R90, 0x00040004, R173, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R91, R91, 0x00040004, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HADD2_R           R84, R84, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HADD2_R           R85, R85, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)

    ; --- k-step 4 (ping R96..111; LDS pong k=5; HADD2 R86..R91 + HMUL2 R84..R89) ---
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
    S_HADD2_R           R86, R86, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HADD2_R           R87, R87, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HADD2_R           R88, R88, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HADD2_R           R89, R89, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HADD2_R           R90, R90, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HADD2_R           R91, R91, R145, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R84, R84, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R85, R85, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    DF_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R86, R86, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R87, R87, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R88, R88, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R89, R89, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)

    ; --- k-step 5 (pong R112..127; LDS ping k=6; HMUL2 R90..R91 + STS X0..X3) ---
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
    DF_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R90, R90, R92, CTRL_ALU(2)
    DF_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    DF_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMUL2_R           R91, R91, R92, CTRL_ALU(2)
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

    ; --- k-step 6 (ping R96..111; LDS pong k=7; STS W R84..R91; toggle stage + BAR.SYNC.DEFER) ---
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

    ; --- k-step 7 (pong R112..127; LDS ping k=0 of next stage; loop branch) ---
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

; Setup X & QT_I3G128_RD32 walking pointers for Single / 2-way / 3-way 256x128 GEMM
%macro DV3F_SETUP_XW_SINGLE_I3G128 0
    DF_ZERO_ACC_64
    S_MOV_I             R138, DV3_F16X2_1024, CTRL_ALU(1)               ; {+1024.0h, +1024.0h}
    S_MOV_I             R145, DV3_F16X2_NEG_1028, CTRL_ALU(1)           ; {-1028.0h, -1028.0h}
    S_MOV_I             R139, 1, CTRL_ALU(1)
    S_MOV_R             R140, R156, CTRL_ALU(1)                         ; sts_A0
    S_MOV_R             R141, R157, CTRL_ALU(1)                         ; sts_B0_rd32
    S_MOV_R             R142, R158, CTRL_ALU(1)                         ; lds_A0
    S_MOV_R             R143, R159, CTRL_ALU(1)                         ; lds_B0
    S_MOV_R             R136, R97,  CTRL_ALU(1)                         ; k_idx = k_start
    S_IADD3_I           R146, R98, -1, RZ, CTRL_ALU(1)                  ; k_rem = k_len - 1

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

    ; QT_I3G128_RD32 (3,200 B/tile, g=128) tile addressing:
    ;   warp = tid>>5, slot = tid&31, sub_tile = warp&1, half = (warp>>1)&1, row5 = warp>>2
    S_SHF_R_U32_I       R108, R147, 5, CTRL_ALU(1)                      ; warp (0..7)
    S_LOP3_I            R109, R147, 31, LOP3_AND, CTRL_ALU(1)           ; slot (0..31)
    S_SHF_R_U32_I       R110, R99, 3, CTRL_ALU(1)                       ; n_sb = K_tiles >> 3
    S_SHF_R_U32_I       R111, R97, 3, CTRL_ALU(1)                       ; sb_start = k_start >> 3
    S_LOP3_I            R112, R97, 7, LOP3_AND, CTRL_ALU(6)             ; sub_start = k_start & 7
    S_LOP3_I            R113, R108, 1, LOP3_AND, CTRL_ALU(1)            ; sub_tile (0..1)
    S_SHF_R_U32_I       R114, R108, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R115, R108, 2, CTRL_ALU(1)                      ; row5 (0..1)
    S_SHF_R_U32_I       R116, R112, 2, CTRL_ALU(6)                      ; grp_start = sub_start >> 2 (g=128)
    S_LOP3_I            R114, R114, 1, LOP3_AND, CTRL_ALU(6)            ; half (0..1)
    S_IMAD_I            R148, R114, 0x0101, RZ, CTRL_ALU(1)             ; 0x0000 or 0x0101
    ; bm32 = bm_local*4 + sub_tile*2 + row5
    S_IMAD_I            R117, R113, 2, R115, CTRL_ALU(6)
    S_IADD3_I           R148, R148, 0x7270, RZ, CTRL_ALU(1)             ; hi_prmt: 0x7270 (h=0) / 0x7371 (h=1)
    S_IMAD_I            R117, R175, 4, R117, CTRL_ALU(6)                ; bm32
    S_IMAD_R            R118, R117, R110, R111, CTRL_ALU(6)             ; tile_idx = bm32 * n_sb + sb_start
    S_IMAD_WIDE_U32_I   R120, R118, DV3_I3_TILE_BYTES, R170, CTRL_ALU(1) ; tile_base (3,200 B/tile)
    S_SHF_R_U32_2R      R122, RZ, 29, R109, CTRL_ALU(1)                 ; slot * 8 (lo2)
    S_SHF_R_U32_2R      R123, RZ, 30, R109, CTRL_ALU(1)                 ; slot * 4 (hi1)
    S_SHF_R_U32_2R      R124, RZ, 31, R109, CTRL_ALU(1)                 ; slot * 2 (sc)
    S_SHF_R_U32_2R      R125, RZ, 30, R114, CTRL_ALU(6)                 ; half * 4 (lo2_lo / lo2_hi)
    S_IADD3_R           R122, R122, R125, RZ, CTRL_ALU(6)               ; slot*8 + half*4
    S_IMAD_I            R122, R112, 384, R122, CTRL_ALU(1)              ; lo2_off
    S_IMAD_I            R123, R112, 384, R123, CTRL_ALU(1)              ; hi1_off - 256
    S_IMAD_I            R124, R116, 64,  R124, CTRL_ALU(6)              ; sc_off - 3072
    S_IADD3_I           R123, R123, 256,  RZ, CTRL_ALU(1)               ; hi1_off
    S_IADD3_I           R124, R124, 3072, RZ, CTRL_ALU(6)               ; sc_off
    S_IMAD_WIDE_U32_I   R130, R122, 1, R120, CTRL_ALU(1)                ; lo2_ptr (R130:131)
    S_IMAD_WIDE_U32_I   R132, R123, 1, R120, CTRL_ALU(1)                ; hi1_ptr (R132:133)
    S_IMAD_WIDE_U32_I   R182, R124, 1, R120, CTRL_ALU(6)                ; sc_ptr  (R182:183)
%endmacro

; Setup X & QT_I3G128_RD32 walking pointers for Dual 256x(64 gate + 64 up) SwiGLU
%macro DV3F_SETUP_XW_DUAL_I3G128 0
    DF_ZERO_ACC_64
    S_MOV_I             R138, DV3_F16X2_1024, CTRL_ALU(1)               ; {+1024.0h, +1024.0h}
    S_MOV_I             R145, DV3_F16X2_NEG_1028, CTRL_ALU(1)           ; {-1028.0h, -1028.0h}
    S_MOV_I             R139, 1, CTRL_ALU(1)
    S_MOV_R             R140, R156, CTRL_ALU(1)
    S_MOV_R             R141, R157, CTRL_ALU(1)
    S_MOV_R             R142, R158, CTRL_ALU(1)
    S_MOV_R             R143, R159, CTRL_ALU(1)
    S_MOV_R             R136, R97,  CTRL_ALU(1)                         ; k_idx = k_start
    S_IADD3_I           R146, R98, -1, RZ, CTRL_ALU(1)                  ; k_rem = k_len - 1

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

    ; QT_I3G128_RD32 tile addressing: sub_tile==0 -> W_gate_va(0x168), sub_tile==1 -> W_up_va(0x190)
    S_SHF_R_U32_I       R108, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R109, R147, 31, LOP3_AND, CTRL_ALU(1)           ; slot
    S_SHF_R_U32_I       R110, R152, 3, CTRL_ALU(1)                      ; n_sb = K_tiles >> 3
    S_SHF_R_U32_I       R111, R97,  3, CTRL_ALU(1)                      ; sb_start
    S_LOP3_I            R112, R97,  7, LOP3_AND, CTRL_ALU(6)            ; sub_start
    S_LOP3_I            R113, R108, 1, LOP3_AND, CTRL_ALU(1)            ; sub_tile (0=gate, 1=up)
    S_SHF_R_U32_I       R114, R108, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R115, R108, 2, CTRL_ALU(1)                      ; row5 (0..1)
    S_SHF_R_U32_I       R116, R112, 2, CTRL_ALU(6)                      ; grp_start = sub_start >> 2 (g=128)
    S_ISETP_U32_I       CMP_EQ, P0, R113, 0, CTRL_ALU(1)                ; P0 = (sub_tile == 0)
    S_LOP3_I            R114, R114, 1, LOP3_AND, CTRL_ALU(1)            ; half (0..1)
    S_MOV_C0            R120, 0x168, CTRL_ALU(1)                        ; W_gate_va
    S_MOV_C0            R121, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R122, 0x190, CTRL_ALU(1)                        ; W_up_va
    S_MOV_C0            R123, 0x194, CTRL_ALU(6)
    S_SEL_R             R120, R120, R122, P0, CTRL_ALU(1)
    S_SEL_R             R121, R121, R123, P0, CTRL_ALU(1)
    S_IMAD_I            R148, R114, 0x0101, RZ, CTRL_ALU(1)             ; 0x0000 or 0x0101
    ; bm32 = bm*2 + row5
    S_IMAD_I            R117, R99,  2, R115, CTRL_ALU(6)
    S_IADD3_I           R148, R148, 0x7270, RZ, CTRL_ALU(1)             ; hi_prmt: 0x7270 (h=0) / 0x7371 (h=1)
    S_IMAD_R            R118, R117, R110, R111, CTRL_ALU(6)             ; tile_idx
    S_IMAD_WIDE_U32_I   R120, R118, DV3_I3_TILE_BYTES, R120, CTRL_ALU(1) ; tile_base (3,200 B/tile)
    S_SHF_R_U32_2R      R122, RZ, 29, R109, CTRL_ALU(1)                 ; slot * 8 (lo2)
    S_SHF_R_U32_2R      R123, RZ, 30, R109, CTRL_ALU(1)                 ; slot * 4 (hi1)
    S_SHF_R_U32_2R      R124, RZ, 31, R109, CTRL_ALU(1)                 ; slot * 2 (sc)
    S_SHF_R_U32_2R      R125, RZ, 30, R114, CTRL_ALU(6)                 ; half * 4 (lo2_lo / lo2_hi)
    S_IADD3_R           R122, R122, R125, RZ, CTRL_ALU(6)               ; slot*8 + half*4
    S_IMAD_I            R122, R112, 384, R122, CTRL_ALU(1)              ; lo2_off
    S_IMAD_I            R123, R112, 384, R123, CTRL_ALU(1)              ; hi1_off - 256
    S_IMAD_I            R124, R116, 64,  R124, CTRL_ALU(6)              ; sc_off - 3072
    S_IADD3_I           R123, R123, 256,  RZ, CTRL_ALU(1)               ; hi1_off
    S_IADD3_I           R124, R124, 3072, RZ, CTRL_ALU(6)               ; sc_off
    S_IMAD_WIDE_U32_I   R130, R122, 1, R120, CTRL_ALU(1)                ; lo2_ptr (R130:131)
    S_IMAD_WIDE_U32_I   R132, R123, 1, R120, CTRL_ALU(1)                ; hi1_ptr (R132:133)
    S_IMAD_WIDE_U32_I   R182, R124, 1, R120, CTRL_ALU(6)                ; sc_ptr  (R182:183)
%endmacro

; ============================================================================
; 1. k_gemm_i3g128_rd32_h884_sm70 (Fused INT3 g=128 Prefill 256x128 HSK h884)
;    grid=(80,1,1), blk=256 (8w), regs=192 (MaxR<=R183), smem=0xC400
; ============================================================================
align 256
k_gemm_i3g128_rd32_h884_sm70:
    S_S2R               R147, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R150, SR_CTAID_X, CTRL_WR(1, 1)
    DF_LOAD_BATCH_B     R149, 0x1e4, R168, R169, R170
    S_ISETP_U32_I       CMP_EQ, P0, R149, 0, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    DF_PRECOMP_SMEM_256x128 0

    S_MOV_C0            R168, 0x180, CTRL_ALU(1)
    S_MOV_C0            R169, 0x184, CTRL_ALU(6)
    S_SHF_R_U32_I       R168, R168, 7, CTRL_ALU(1)                      ; M_tiles = M / 128
    S_SHF_R_U32_I       R152, R169, 5, CTRL_ALU(1)                      ; K_tiles = K / 32
    S_IADD3_I           R151, R149, 255, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R151, R151, 8, CTRL_ALU(6)                      ; N_tiles = ceil(B/256)

    DF_SP_INIT          0x1e8, 0x1f0, 0x1f4, dv3fs_spi

    S_IMAD_R            R170, R179, R151, RZ, CTRL_ALU(6)
    S_MOV_I             R171, 80, CTRL_ALU(6)
    DF_RCP_U32          R172, R171
    DF_EXACT_DIV_U32    R173, R170, R171, R172, R174, R175
    S_IMAD_I            R153, R173, 80, RZ, CTRL_ALU(6)
    S_ISUB_R            R162, R170, R153, CTRL_ALU(1)

    ; ==================== PHASE 1: DP WAVES ====================
    S_MOV_R             R154, R150, CTRL_ALU(6)
.dv3fs_dp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R153, CTRL_YLD(13)
    S_BRA               .dv3fs_sk_init, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .dv3fs_dp_sp, PRED_P0, CTRL_ALU(5)

    DF_RCP_U32          R170, R151
    DF_EXACT_DIV_U32    R168, R154, R151, R170, R171, R172
    S_IMAD_R            R169, R168, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R169, R154, R169, CTRL_ALU(6)
    S_BRA               .dv3fs_dp_dec_ok, PRED_PT, CTRL_ALU(5)

.dv3fs_dp_sp:
    ; Compressed RD32 (0.391 B/wt): even CTAs warm L2 first; odd CTAs wait AG then hit L2
    S_SHF_R_U32_I       R168, R154, 1, CTRL_ALU(1)
    S_LOP3_I            R169, R154, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R169, 0, CTRL_ALU(1)
    S_LOP3_R            R169, R169, R180, LOP3_XOR, CTRL_YLD(13)
    S_BRA               .dv3fs_dp_dec_ok, PRED_P1, CTRL_ALU(5)
    DF_SP_WAIT_AG       0x1e8, dv3fs_dp_ag

.dv3fs_dp_dec_ok:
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
    S_BRA               .dv3fs_run_body, PRED_PT, CTRL_ALU(5)

.dv3fs_dp_after_ep:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R154, R154, 80, RZ, CTRL_ALU(6)
    S_BRA               .dv3fs_dp_lp, PRED_PT, CTRL_ALU(5)

    ; ==================== PHASE 2: STREAM-K ====================
.dv3fs_sk_init:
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

.dv3fs_sk_lp:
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
    S_BRA               .dv3fs_sk_sp, PRED_P0, CTRL_ALU(5)
    DF_RCP_U32          R170, R151
    DF_EXACT_DIV_U32    R168, R175, R151, R170, R171, R172
    S_IMAD_R            R169, R168, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R169, R175, R169, CTRL_ALU(6)
    S_BRA               .dv3fs_sk_dec_ok, PRED_PT, CTRL_ALU(5)

.dv3fs_sk_sp:
    S_SHF_R_U32_I       R168, R175, 1, CTRL_ALU(1)
    S_LOP3_I            R169, R175, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R169, 0, CTRL_ALU(1)
    S_LOP3_R            R169, R169, R180, LOP3_XOR, CTRL_YLD(13)
    S_BRA               .dv3fs_sk_dec_ok, PRED_P1, CTRL_ALU(5)
    DF_SP_WAIT_AG       0x1e8, dv3fs_sk_ag

.dv3fs_sk_dec_ok:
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

.dv3fs_run_body:
    DV3F_SETUP_XW_SINGLE_I3G128
    DV3F_PROLOGUE_STAGE0_I3G128 0x100
    DF_BRANCH_DEAD_HALF_N .dv3fs_hlp_chk
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .dv3fs_tail, PRED_NP0, CTRL_ALU(5)
    DV3F_KLOOP_256x128_I3G128 0x100, .dv3fs_klp
.dv3fs_tail:
    DF_TAIL_256x128     0x100
    S_BRA               .dv3fs_after_tail, PRED_PT, CTRL_ALU(5)
.dv3fs_hlp_chk:
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .dv3fs_hlp_end, PRED_NP0, CTRL_ALU(5)
    DV3F_KLOOP_HELPER_I3G128 .dv3fs_hlp
.dv3fs_hlp_end:
    S_BAR_SYNC          CTRL_WAIT(4, 6)
.dv3fs_after_tail:

    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .dv3fs_ep_direct, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P0, R98, R152, CTRL_YLD(13)
    S_BRA               .dv3fs_ep_direct, PRED_P0, CTRL_ALU(5)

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
    S_BRA               .dv3fs_sk_dirhead, PRED_P4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R72, R150, 131072, R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R163, 131072, R74, CTRL_ALU(6)
    S_SEL_R             R64, R72, R74, P1, CTRL_ALU(1)
    S_SEL_R             R65, R73, R75, P1, CTRL_ALU(1)
    S_MOV_I             R66, 512, CTRL_ALU(1)
    S_MOV_I             R67, 0, CTRL_ALU(1)
    S_SHL_I             R68, R96, 8, CTRL_ALU(6)
    S_ISUB_R            R68, R149, R68, CTRL_ALU(6)
    S_BRA               .dv3fs_sk_ep32, PRED_PT, CTRL_ALU(5)

.dv3fs_sk_dirhead:
    S_SHF_R_U32_I       R168, R167, 16, CTRL_ALU(6)
    DF_RESOLVE_SEG_SINGLE
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R175, 512, R172, CTRL_ALU(1)
    S_SHL_I             R66, R174, 2, CTRL_ALU(1)
    S_SHL_I             R67, R96, 8, CTRL_ALU(1)
    S_MOV_R             R68, R149, CTRL_ALU(6)

.dv3fs_sk_ep32:
    DF_EPILOGUE_FP32_256x128 0, 0, dv3fs_skp
    S_MOV_R             R104, R163, CTRL_ALU(1)
    S_MOV_R             R105, R152, CTRL_ALU(1)
    S_MOV_R             R109, R164, CTRL_ALU(6)
    DF_SK_COMPUTE_CTAS
    S_MOV_C0            R96, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R97, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R163, 4, R96, CTRL_ALU(6)
    DF_SK_ATOMIC_ARRIVE .dv3fs_sk_next
    DF_SK_REDUCE_SINGLE dv3fs_red

.dv3fs_sk_next:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_R             R154, R165, CTRL_ALU(6)
    S_BRA               .dv3fs_sk_lp, PRED_PT, CTRL_ALU(5)

.dv3fs_ep_direct:
    S_SHF_R_U32_I       R168, R167, 16, CTRL_ALU(6)
    DF_RESOLVE_SEG_SINGLE
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    DF_DIRECT_EPILOGUE_SINGLE dv3fs_dir, .dv3fs_dir_done
.dv3fs_dir_done:
    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .dv3fs_dp_after_ep, PRED_P0, CTRL_ALU(5)
    S_BRA               .dv3fs_sk_next, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256

; ============================================================================
; 2. k_gemm_i3g128_rd32_swiglu_h884_sm70 (Fused INT3 g=128 Dual-GEMM + SwiGLU HSK)
;    grid=(80,1,1), blk=256 (8w), regs=192 (MaxR<=R183), smem=0xC400
; ============================================================================
align 256
k_gemm_i3g128_rd32_swiglu_h884_sm70:
    S_S2R               R147, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R150, SR_CTAID_X, CTRL_WR(1, 1)
    DF_LOAD_BATCH_B     R149, 0x1bc, R168, R169, R170
    S_ISETP_U32_I       CMP_EQ, P0, R149, 0, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    DF_PRECOMP_SMEM_256x128 1

    S_MOV_C0            R168, 0x180, CTRL_ALU(1)
    S_MOV_C0            R169, 0x184, CTRL_ALU(6)
    S_SHF_R_U32_I       R168, R168, 6, CTRL_ALU(1)                      ; M_tiles = M / 64
    S_SHF_R_U32_I       R152, R169, 5, CTRL_ALU(1)                      ; K_tiles = K / 32
    S_IADD3_I           R151, R149, 255, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R151, R151, 8, CTRL_ALU(6)                      ; N_tiles = ceil(B/256)

    DF_SP_INIT          0x1c0, 0x1c8, 0x1cc, dv3fd_spi

    S_IMAD_R            R170, R179, R151, RZ, CTRL_ALU(6)
    S_MOV_I             R171, 80, CTRL_ALU(6)
    DF_RCP_U32          R172, R171
    DF_EXACT_DIV_U32    R173, R170, R171, R172, R174, R175
    S_IMAD_I            R153, R173, 80, RZ, CTRL_ALU(6)
    S_ISUB_R            R162, R170, R153, CTRL_ALU(1)

    ; ==================== PHASE 1: DP WAVES ====================
    S_MOV_R             R154, R150, CTRL_ALU(6)
.dv3fd_dp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R153, CTRL_YLD(13)
    S_BRA               .dv3fd_sk_init, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .dv3fd_dp_sp, PRED_P0, CTRL_ALU(5)

    DF_RCP_U32          R170, R151
    DF_EXACT_DIV_U32    R99, R154, R151, R170, R171, R172
    S_IMAD_R            R96, R99, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R96, R154, R96, CTRL_ALU(6)
    S_BRA               .dv3fd_dp_dec_ok, PRED_PT, CTRL_ALU(5)

.dv3fd_dp_sp:
    S_SHF_R_U32_I       R99, R154, 1, CTRL_ALU(1)
    S_LOP3_I            R96, R154, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R96, 0, CTRL_ALU(1)
    S_LOP3_R            R96, R96, R180, LOP3_XOR, CTRL_YLD(13)
    S_BRA               .dv3fd_dp_dec_ok, PRED_P1, CTRL_ALU(5)
    DF_SP_WAIT_AG       0x1c0, dv3fd_dp_ag

.dv3fd_dp_dec_ok:
    S_IMAD_I            R167, R99, 65536, R96, CTRL_ALU(1)
    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(1)
    S_MOV_I             R97, 0, CTRL_ALU(1)
    S_MOV_R             R98, R152, CTRL_ALU(1)
    S_MOV_I             R165, 0x80000000, CTRL_ALU(6)
    S_BRA               .dv3fd_run_body, PRED_PT, CTRL_ALU(5)

.dv3fd_dp_after_ep:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R154, R154, 80, RZ, CTRL_ALU(6)
    S_BRA               .dv3fd_dp_lp, PRED_PT, CTRL_ALU(5)

    ; ==================== PHASE 2: STREAM-K ====================
.dv3fd_sk_init:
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

.dv3fd_sk_lp:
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
    S_BRA               .dv3fd_sk_sp, PRED_P0, CTRL_ALU(5)
    DF_RCP_U32          R170, R151
    DF_EXACT_DIV_U32    R99, R175, R151, R170, R171, R172
    S_IMAD_R            R96, R99, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R96, R175, R96, CTRL_ALU(6)
    S_BRA               .dv3fd_sk_dec_ok, PRED_PT, CTRL_ALU(5)

.dv3fd_sk_sp:
    S_SHF_R_U32_I       R99, R175, 1, CTRL_ALU(1)
    S_LOP3_I            R96, R175, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R96, 0, CTRL_ALU(1)
    S_LOP3_R            R96, R96, R180, LOP3_XOR, CTRL_YLD(13)
    S_BRA               .dv3fd_sk_dec_ok, PRED_P1, CTRL_ALU(5)
    DF_SP_WAIT_AG       0x1c0, dv3fd_sk_ag

.dv3fd_sk_dec_ok:
    S_IMAD_I            R167, R99, 65536, R96, CTRL_ALU(1)
    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(6)

.dv3fd_run_body:
    DV3F_SETUP_XW_DUAL_I3G128
    DV3F_PROLOGUE_STAGE0_I3G128 0x200
    DF_BRANCH_DEAD_HALF_N .dv3fd_hlp_chk
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .dv3fd_tail, PRED_NP0, CTRL_ALU(5)
    DV3F_KLOOP_256x128_I3G128 0x200, .dv3fd_klp
.dv3fd_tail:
    DF_TAIL_256x128     0x200
    S_BRA               .dv3fd_after_tail, PRED_PT, CTRL_ALU(5)
.dv3fd_hlp_chk:
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .dv3fd_hlp_end, PRED_NP0, CTRL_ALU(5)
    DV3F_KLOOP_HELPER_I3G128 .dv3fd_hlp
.dv3fd_hlp_end:
    S_BAR_SYNC          CTRL_WAIT(4, 6)
.dv3fd_after_tail:

    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .dv3fd_ep_direct, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P1, R98, R152, CTRL_YLD(13)
    S_BRA               .dv3fd_ep_direct, PRED_P1, CTRL_ALU(5)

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
    DF_EPILOGUE_FP32_256x128 1, 0, dv3fd_skp

    S_MOV_R             R104, R163, CTRL_ALU(1)
    S_MOV_R             R105, R152, CTRL_ALU(1)
    S_MOV_R             R109, R164, CTRL_ALU(6)
    DF_SK_COMPUTE_CTAS
    S_MOV_C0            R96, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R97, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R163, 4, R96, CTRL_ALU(6)
    DF_SK_ATOMIC_ARRIVE .dv3fd_sk_next
    DF_SK_REDUCE_DUAL   dv3fd_red

.dv3fd_sk_next:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_R             R154, R165, CTRL_ALU(6)
    S_BRA               .dv3fd_sk_lp, PRED_PT, CTRL_ALU(5)

.dv3fd_ep_direct:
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
    S_BRA               .dv3fd_dp_after_ep, PRED_P0, CTRL_ALU(5)
    S_BRA               .dv3fd_sk_next, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256
