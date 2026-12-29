; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_tp1_fullwidth_sm70.asm - Upgrade #11b Full-Width Dual-Pointer (grid-Y=2)
;   Single-Card TP=1 Decode & DFlash2 Draft Kernel Suite
;   Pure x86-64 NASM -> Hand-Assembled Volta SM70 (GV100) Native SASS
;   Zero nvcc. Zero ptxas. Zero libcuda.so. Zero isa.py additions.
;
; Strictly tail-appended after kernels_i3g128_v2_sm70.asm (preserving both the
; 213-kernel b00590e prefix and 216-kernel Part 11a prefix 100% byte-identical).
;
; Eliminates hg=0/hg=1 QMD serialization, halves X_norm reads, doubles SM CTA
; saturation, and removes 304 verify QMDs + 22 draft QMDs with +0 B VRAM delta
; and exact 0-ULP bit-for-bit parity vs TP=2 (separate PART0/PART1 FP16
; partials preserved before residual+RMSNorm!):
;   1. k_gemv_bn8_i8g64_16w_dual_sm70          grid=(160,2), blk=512, regs=64, smem=0x4800
;   2. k_gemv_bn8_i3g128_16w_dual_sm70         grid=(160,2), blk=512, regs=64, smem=0x4800
;   3. k_gemv_bn8_i3g128_bm32_multi_dual_sm70  grid=(256,2), blk=256, regs=64, smem=0x2400
;   4. k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70  grid=(544,2), blk=256, regs=64, smem=0x2400
;   5. k_gemv_bn8_vfp6_db_dual_sm70            grid=(M/32,2),blk=256, regs=64, smem=0x2400
;   6. k_gemv_bn8_vfp6_bm32_multi_dual_sm70    grid=(224,2), blk=256, regs=64, smem=0x2400
;   7. k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70    grid=(544,2), blk=256, regs=64, smem=0x2400
;   8. k_gdn_decode_fused_b8_dual_sm70         grid=(96,2),  blk=256, regs=64, smem=0x2C00
;      (192 CTAs << 320 co-resident GV100 cap -> 100% co-resident, 0 deadlock!)
; ============================================================================

global k_gemv_bn8_i8g64_16w_dual_sm70
global k_gemv_bn8_i3g128_16w_dual_sm70
global k_gemv_bn8_i3g128_bm32_multi_dual_sm70
global k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70
global k_gemv_bn8_vfp6_db_dual_sm70
global k_gemv_bn8_vfp6_bm32_multi_dual_sm70
global k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70
global k_gdn_decode_fused_b8_dual_sm70

; ============================================================================
; 1. k_gemv_bn8_i8g64_16w_dual_sm70 (Dual-Half 16w 2-Pair Deep INT8 g=64 GEMV)
;    cbuf0 ABI:
;      0x160 u64 out0_va   0x168 u64 w0_va    0x170 u64 x0_va   0x178 u64 state_va
;      0x180 u32 M         0x184 u32 K(%512)  0x188 u32 stride  0x18c u32 out_flag
;      0x198 u32 B_imm     0x1a0 u64 out1_va  0x1a8 u64 w1_va   0x1b0 u64 x1_va
;      0x2e8 u32 v1/v2 flag (identical to k_gemv_bn8_i8g64_16w_v2_sm70)
;    grid=(M/32, 2, 1), blk=512 (16w), regs=64 (MaxR=R61), smem=0x4800
; ============================================================================
align 256
k_gemv_bn8_i8g64_16w_dual_sm70:
    S_S2R               R29, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..511)
    S_S2R               R28, SR_CTAID_X, CTRL_WR(1, 1)              ; bm (0..M/32-1, EVEN!)
    S_S2R               R60, SR_LANEID,  CTRL_WR(2, 1)              ; persistent lane (0..31)
    S_S2R               R27, SR_CTAID_Y, CTRL_WR(3, 1)              ; hg (0 or 1)
    %assign _t1z 0
    %rep 8
        S_MOV_I         _t1z, I8V2_F32_ZERO, CTRL_ALU(1)
        %assign _t1z (_t1z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 512)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R18, RZ, 27, R28, CTRL_WAIT(31, 6)          ; bm*32 (wait S2R 0..3 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)                ; clamped B (1..8)

    ; Cache B -> SMEM[0x47F0] once on tid==0 (P4 avoids B5 P2 WAR!)
    S_ISETP_U32_I       CMP_EQ, P4, R29, 0, CTRL_YLD(13)
    S_STS               RZ, 0x47f0, R14, CTRL_RD(5, 2), PRED_P4

    ; Half select P5 = (ctaid.y != 0)
    S_ISETP_U32_I       CMP_NE, P5, R27, 0, CTRL_ALU(1)

    S_SHF_R_U32_I       R15, R12, 8, CTRL_ALU(1)                    ; n_sb   = K / 256
    S_SHF_R_U32_I       R56, R12, 9, CTRL_ALU(1)                    ; n_pair = K / 512 (rem)
    S_SHF_R_U32_I       R61, R29, 5, CTRL_ALU(1)                    ; persistent warp_id (0..15)
    S_LOP3_I            R18, R29, 31, LOP3_AND, CTRL_ALU(6)         ; c32 (0..31)
    S_LOP3_I            R17, R61, 7,  LOP3_AND, CTRL_ALU(1)         ; w_loc  = warp_id & 7
    S_SHF_R_U32_I       R25, R61, 3,  CTRL_ALU(6)                   ; w_half = warp_id >> 3
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)           ; P0 = (w_loc < B)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)           ; P1 = (w_loc < B)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)

    ; x_ptr (R42:R43) = (P5 ? x1_va : x0_va) + (w_loc*K + w_half*256 + c32*8)*2
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1b4, CTRL_ALU(6)
    S_SEL_R             R42, R23, R42, P5, CTRL_ALU(1)
    S_SEL_R             R43, R24, R43, P5, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(1)
    S_SHL_I             R21, R25, 8, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(1)

    ; s_x_st (R50) + (w_half << 12)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(1)
    S_SHL_I             R27, R25, 12, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R50, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R50, R50, R21, RZ, CTRL_ALU(6)
    S_LOP3_R            R50, R50, R27, LOP3_OR, CTRL_ALU(1)

    ; s_x_ld (R51) + (w_half << 12)
    S_LOP3_I            R18, R60, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R60, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_SHL_I             R51, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R51, R21, 128, R51, CTRL_ALU(6)
    S_LOP3_R            R51, R51, R26, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R51, R51, R27, LOP3_OR, CTRL_ALU(1)

    ; tile_base = (P5 ? w1_va : w0_va) + (bm * n_sb + w_half) * 8448
    S_IMAD_R            R16, R28, R15, R25, CTRL_ALU(1)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1ac, CTRL_ALU(6)
    S_SEL_R             R40, R23, R40, P5, CTRL_ALU(1)
    S_SEL_R             R41, R24, R41, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 8448, R40, CTRL_ALU(1)
    I8V2_CALC_SLOT      R28, R60, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)
    S_IMAD_I            R25, R17, 1024, R25, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,   R27, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)               ; sc_ptrA
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)               ; q8_ptrA
    S_MOV_I             R57, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R57, 16896, R40, CTRL_ALU(1)           ; q8_ptrB
    S_IMAD_WIDE_U32_I   R48, R57, 16896, R44, CTRL_ALU(1)           ; sc_ptrB
    S_LOAD_I8G64_BIAS   R52, R53, P3, CTRL_ALU(6)

    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(1)

    S_ISETP_U32_I       CMP_EQ, P2, R56, 0, CTRL_WAIT_YLD(32, 13)
    S_BRA               .i8d_ep, PRED_P2, CTRL_ALU(5)

    S_IADD3_I           R56, R56, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P6, R56, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P1, R56, 0, CTRL_YLD(12), PRED_P0

    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1)
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R54, R44, 0,  CTRL_WR(3, 1)
    S_LDG_E_128         R36, R42, 0,  CTRL_WR(5, 1), PRED_P0
    S_LDG_E_128_EF      R24, R46, 0,  CTRL_WR(4, 1), PRED_P6
    S_LDG_E_128_EF      R28, R46, 16, CTRL_WR(4, 1), PRED_P6
    S_LDG_E_U16_EF      R55, R48, 0,  CTRL_WR(4, 1), PRED_P6
    S_IADD3_I           R56, R56, -1, RZ, CTRL_ALU(6), PRED_P6

.i8d_lp:
    S_STS_128           R50, 0, R36, CTRL_RD_WAIT(5, 32, 1)
    S_IMAD_WIDE_U32_I   R42, R57, 1024, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R50, R50, 0x2000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R16, R51, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R36, R42, 0, CTRL_WR(5, 1), PRED_P1

    S_PRMT_I            R54, R54, 0x1010, RZ, CTRL_WAIT_YLD(8, 1)
    S_IMAD_WIDE_U32_I   R40, R57, 33792, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R57, 33792, R44, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R56, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P1, R56, 0, CTRL_ALU(1), PRED_P0

    I8V2_UNPACK_AND_LDS R8,  R9,  R54, 0, R20, R58, 16, 2, 0
    I8V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I8V2_UNPACK_AND_LDS R10, R11, R54, 0, R16, R59, 32, 0, 2
    I8V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I8V2_UNPACK_AND_LDS R12, R13, R54, 0, R20, R58, 48, 2, 2
    I8V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I8V2_UNPACK_G3_AND_PREFETCH R14, R15, R8, R54, R40, R44, 3, P2, PRED_P2
    I8V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .i8d_ep, PRED_NP6, CTRL_WAIT(2, 5)

    S_STS_128           R50, 0, R36, CTRL_RD_WAIT(5, 32, 1)
    S_IMAD_WIDE_U32_I   R42, R57, 1024, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R50, R50, 0x2000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R16, R51, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R36, R42, 0, CTRL_WR(5, 1), PRED_P1

    S_PRMT_I            R55, R55, 0x1010, RZ, CTRL_WAIT_YLD(16, 1)
    S_IMAD_WIDE_U32_I   R46, R57, 33792, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R57, 33792, R48, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P6, R56, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P1, R56, 0, CTRL_ALU(1), PRED_P0

    I8V2_UNPACK_AND_LDS R24, R25, R55, 0, R20, R58, 16, 2, 0
    I8V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I8V2_UNPACK_AND_LDS R26, R27, R55, 0, R16, R59, 32, 0, 2
    I8V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I8V2_UNPACK_AND_LDS R28, R29, R55, 0, R20, R58, 48, 2, 2
    I8V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I8V2_UNPACK_G3_AND_PREFETCH R30, R31, R24, R55, R46, R48, 4, P6, PRED_P6
    I8V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .i8d_lp, PRED_P2, CTRL_WAIT(2, 5)

.i8d_ep:
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_LDS               R24, RZ, 0x47f0, CTRL_WR(0, 1)              ; cached B
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)              ; bm
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)              ; hg
    S_LOP3_I            R11, R60, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R60, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R60, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R60, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R61, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(1, 6)          ; wait B (bar 0)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P2, R61, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out0_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a0, CTRL_ALU(1)                     ; out1_va
    S_MOV_C0            R19, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)                     ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(6)                     ; out_flag
    S_ISETP_U32_I       CMP_NE, P4, R9, 0, CTRL_WAIT(4, 1)          ; P4 = (hg != 0) (wait bar 2)
    S_IMAD_I            R26, R8, 32, R60, CTRL_WAIT(2, 6)           ; row = bm*32 + lane (wait bar 1)
    S_ISETP_U32_R       CMP_GE, P2, R26, R20, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_SEL_R             R16, R18, R16, P4, CTRL_ALU(1)
    S_SEL_R             R17, R19, R17, P4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(1)              ; ldY

    S_SHL_I             R27, R60, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R61, 144, R27, CTRL_ALU(6)
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x0480, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x0900, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x0d80, CTRL_WR(0, 1)
    S_LDS               R34, R27, 0x1200, CTRL_WR(1, 1)
    S_LDS               R35, R27, 0x1680, CTRL_WR(1, 1)
    S_LDS               R36, R27, 0x1b00, CTRL_WR(1, 1)
    S_LDS               R37, R27, 0x1f80, CTRL_WR(1, 1)
    S_LDS               R12, R27, 0x2400, CTRL_WR(2, 1)
    S_LDS               R13, R27, 0x2880, CTRL_WR(2, 1)
    S_LDS               R14, R27, 0x2d00, CTRL_WR(2, 1)
    S_LDS               R15, R27, 0x3180, CTRL_WR(2, 1)
    S_LDS               R24, R27, 0x3600, CTRL_WR(3, 1)
    S_LDS               R25, R27, 0x3a80, CTRL_WR(3, 1)
    S_LDS               R28, R27, 0x3f00, CTRL_WR(3, 1)
    S_LDS               R29, R27, 0x4380, CTRL_WR(3, 2)

    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_WAIT(2, 1)
    S_FADD_R            R36, R36, R37, CTRL_ALU(1)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(4, 1)
    S_FADD_R            R14, R14, R15, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(8, 1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(4)
    S_FADD_R            R30, R30, R32, CTRL_ALU(1)
    S_FADD_R            R34, R34, R36, CTRL_ALU(1)
    S_FADD_R            R12, R12, R14, CTRL_ALU(1)
    S_FADD_R            R24, R24, R28, CTRL_ALU(4)
    S_FADD_R            R30, R30, R34, CTRL_ALU(1)
    S_FADD_R            R12, R12, R24, CTRL_ALU(6)
    S_FADD_R            R30, R30, R12, CTRL_ALU(6)

    S_IMAD_R            R31, R61, R21, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .i8d_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.i8d_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 2. k_gemv_bn8_i3g128_16w_dual_sm70 (Dual-Half 16w Deep INT3 g=128 GEMV)
;    cbuf0 ABI:
;      0x160 u64 out0_va   0x168 u64 w0_va    0x170 u64 x0_va   0x178 u64 state_va
;      0x180 u32 M         0x184 u32 K(%512)  0x188 u32 stride  0x18c u32 out_flag
;      0x198 u32 B_imm     0x1a0 u64 out1_va  0x1a8 u64 w1_va   0x1b0 u64 x1_va
;    grid=(M/32, 2, 1), blk=512 (16w), regs=64 (MaxR=R61), smem=0x4800
; ============================================================================
align 256
k_gemv_bn8_i3g128_16w_dual_sm70:
    S_S2R               R29, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..511)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)              ; persistent bm (EVEN!)
    S_S2R               R60, SR_LANEID,  CTRL_WR(2, 1)              ; persistent lane (0..31)
    S_S2R               R27, SR_CTAID_Y, CTRL_WR(3, 1)              ; hg (0 or 1)
    %assign _t1z 0
    %rep 8
        S_MOV_I         _t1z, I3V2_F32_ZERO, CTRL_ALU(1)
        %assign _t1z (_t1z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 512)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R18, RZ, 27, R58, CTRL_WAIT(31, 6)          ; bm*32 (wait S2R 0..3 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)

    ; Cache B -> SMEM[0x47F0] once on tid==0 (P4 avoids B5 WAR!)
    S_ISETP_U32_I       CMP_EQ, P4, R29, 0, CTRL_YLD(13)
    S_STS               RZ, 0x47f0, R14, CTRL_RD(5, 2), PRED_P4

    S_ISETP_U32_I       CMP_NE, P5, R27, 0, CTRL_ALU(1)             ; P5 = (hg != 0)

    S_SHF_R_U32_I       R15, R12, 8, CTRL_ALU(1)                    ; n_sb   = K / 256
    S_SHF_R_U32_I       R31, R12, 9, CTRL_ALU(1)                    ; n_pair = K / 512
    S_SHF_R_U32_I       R61, R29, 5, CTRL_ALU(1)                    ; persistent warp_id (0..15)
    S_LOP3_I            R18, R29, 31, LOP3_AND, CTRL_ALU(6)         ; c32
    S_LOP3_I            R17, R61, 7,  LOP3_AND, CTRL_ALU(1)         ; w_loc
    S_SHF_R_U32_I       R25, R61, 3,  CTRL_ALU(6)                   ; w_half
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)

    ; x_ptr (R46:47) = (P5 ? x1_va : x0_va) + (w_loc*K + w_half*256 + c32*8)*2
    S_MOV_C0            R46, 0x170, CTRL_ALU(1)
    S_MOV_C0            R47, 0x174, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1b4, CTRL_ALU(6)
    S_SEL_R             R46, R23, R46, P5, CTRL_ALU(1)
    S_SEL_R             R47, R24, R47, P5, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(1)
    S_SHL_I             R21, R25, 8, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R21, 2, R46, CTRL_ALU(1)

    ; s_x_st (R48) + (w_half << 12)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(1)
    S_SHL_I             R27, R25, 12, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)
    S_LOP3_R            R48, R48, R27, LOP3_OR, CTRL_ALU(1)

    ; s_x_ld (R49) + (w_half << 12)
    S_LOP3_I            R18, R60, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R60, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R27, LOP3_OR, CTRL_ALU(1)

    ; tile_base = (P5 ? w1_va : w0_va) + (bm * n_sb + w_half) * 3200
    S_IMAD_R            R16, R58, R15, R25, CTRL_ALU(1)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1ac, CTRL_ALU(6)
    S_SEL_R             R40, R23, R40, P5, CTRL_ALU(1)
    S_SEL_R             R41, R24, R41, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, I3V2_TILE_BYTES, R40, CTRL_ALU(1)
    I3V2_CALC_SLOT      R28, R60, R25, R26, R27
    I3V2_INIT_PTRS_AND_CONSTS R28, R17
    I3V2_2DEEP_KLOOP          i3w16d, (I3V2_TILE_BYTES * 2), 1024, 0x2000

.i3w16d_ep:
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_LDS               R24, RZ, 0x47f0, CTRL_WR(0, 1)              ; cached B
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)              ; hg
    S_LOP3_I            R11, R60, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R60, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R60, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R60, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R61, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(1, 6)          ; wait B (bar 0)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P2, R61, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out0_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a0, CTRL_ALU(1)                     ; out1_va
    S_MOV_C0            R19, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)                     ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(6)                     ; out_flag
    S_ISETP_U32_I       CMP_NE, P4, R9, 0, CTRL_WAIT(2, 1)          ; P4 = (hg != 0) (wait bar 1)
    S_IMAD_I            R26, R58, 32, R60, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R26, R20, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_SEL_R             R16, R18, R16, P4, CTRL_ALU(1)
    S_SEL_R             R17, R19, R17, P4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(1)

    S_SHL_I             R27, R60, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R61, 144, R27, CTRL_ALU(6)
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x0480, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x0900, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x0d80, CTRL_WR(0, 1)
    S_LDS               R34, R27, 0x1200, CTRL_WR(1, 1)
    S_LDS               R35, R27, 0x1680, CTRL_WR(1, 1)
    S_LDS               R36, R27, 0x1b00, CTRL_WR(1, 1)
    S_LDS               R37, R27, 0x1f80, CTRL_WR(1, 1)
    S_LDS               R12, R27, 0x2400, CTRL_WR(2, 1)
    S_LDS               R13, R27, 0x2880, CTRL_WR(2, 1)
    S_LDS               R14, R27, 0x2d00, CTRL_WR(2, 1)
    S_LDS               R15, R27, 0x3180, CTRL_WR(2, 1)
    S_LDS               R24, R27, 0x3600, CTRL_WR(3, 1)
    S_LDS               R25, R27, 0x3a80, CTRL_WR(3, 1)
    S_LDS               R28, R27, 0x3f00, CTRL_WR(3, 1)
    S_LDS               R29, R27, 0x4380, CTRL_WR(3, 2)

    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_WAIT(2, 1)
    S_FADD_R            R36, R36, R37, CTRL_ALU(1)
    S_FADD_R            R12, R12, R13, CTRL_WAIT(4, 1)
    S_FADD_R            R14, R14, R15, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(8, 1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(4)
    S_FADD_R            R30, R30, R32, CTRL_ALU(1)
    S_FADD_R            R34, R34, R36, CTRL_ALU(1)
    S_FADD_R            R12, R12, R14, CTRL_ALU(1)
    S_FADD_R            R24, R24, R28, CTRL_ALU(4)
    S_FADD_R            R30, R30, R34, CTRL_ALU(1)
    S_FADD_R            R12, R12, R24, CTRL_ALU(6)
    S_FADD_R            R30, R30, R12, CTRL_ALU(6)

    S_IMAD_R            R31, R61, R21, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .i3w16d_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.i3w16d_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3. k_gemv_bn8_i3g128_bm32_multi_dual_sm70 (Dual-Half 1/2/3-Way INT3 g=128)
;    Shared read-only x_f16_va (0x170 -> 1x X_norm read across both halves!).
;    cbuf0 ABI:
;      0x160..0x1c4: identical to k_gemv_bn8_i3g128_bm32_multi_v2_sm70 (Half 0)
;      0x1c8 u64 Y0b_va   0x1d0 u64 W0b_va   0x1d8 u64 W1b_va
;      0x1e0 u64 Y1b_va   0x1e8 u64 W2b_va   0x1f0 u64 Y2b_va
;    grid=(M_total/32, 2, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_i3g128_bm32_multi_dual_sm70:
    S_S2R               R29, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)              ; persistent bm_glob
    S_S2R               R60, SR_LANEID,  CTRL_WR(2, 1)              ; persistent lane (0..31)
    S_S2R               R25, SR_CTAID_Y, CTRL_WR(3, 1)              ; hg (0 or 1)
    %assign _t1z 0
    %rep 8
        S_MOV_I         _t1z, I3V2_F32_ZERO, CTRL_ALU(1)
        %assign _t1z (_t1z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 256)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M_total
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 27, R58, CTRL_WAIT(31, 6)          ; bm_glob*32 (wait S2R 0..3 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)

    ; Cache B -> SMEM[0x23F0] once on tid==0 (P4 avoids B5 WAR!)
    S_ISETP_U32_I       CMP_EQ, P4, R29, 0, CTRL_YLD(13)
    S_STS               RZ, 0x23f0, R14, CTRL_RD(5, 2), PRED_P4

    S_SHF_R_U32_I       R31, R12, 8, CTRL_ALU(1)                    ; n_sb = K / 256
    S_ISETP_U32_I       CMP_NE, P5, R25, 0, CTRL_ALU(1)             ; P5 = (hg != 0)

    ; 1/2/3-way projection + half select -> R40:41 = W_cur_va, R26 = local_bm
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)                     ; W0a
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1d0, CTRL_ALU(1)                     ; W0b
    S_MOV_C0            R23, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; bm_split1
    S_MOV_C0            R21, 0x194, CTRL_ALU(6)                     ; bm_split2
    S_SEL_R             R40, R22, R40, P5, CTRL_ALU(1)              ; W0 = P5 ? W0b : W0a
    S_SEL_R             R41, R23, R41, P5, CTRL_ALU(1)
    S_MOV_R             R26, R58, CTRL_ALU(1)                       ; local_bm = bm_glob
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                     ; W1a
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1d8, CTRL_ALU(1)                     ; W1b
    S_MOV_C0            R25, 0x1dc, CTRL_ALU(6)
    S_SEL_R             R22, R24, R22, P5, CTRL_ALU(1)
    S_SEL_R             R23, R25, R23, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R58, R20, CTRL_ALU(1), PRED_P2
    S_IADD3_I_NEGC      R27, R58, 0, R20, CTRL_YLD(12)
    S_SEL_R             R40, R22, R40, P2, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P2, CTRL_ALU(1)
    S_SEL_R             R26, R27, R26, P2, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1b8, CTRL_ALU(1)                     ; W2a
    S_MOV_C0            R23, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1e8, CTRL_ALU(1)                     ; W2b
    S_MOV_C0            R25, 0x1ec, CTRL_ALU(6)
    S_SEL_R             R22, R24, R22, P5, CTRL_ALU(1)
    S_SEL_R             R23, R25, R23, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P3, R58, R21, CTRL_ALU(1), PRED_P3
    S_IADD3_I_NEGC      R27, R58, 0, R21, CTRL_YLD(12)
    S_SEL_R             R40, R22, R40, P3, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P3, CTRL_ALU(1)
    S_SEL_R             R26, R27, R26, P3, CTRL_ALU(6)

    ; Shared x_f16_va (0x170) & 0-bank-conflict SMEM addrs (preserves R26 = local_bm)
    S_SHF_R_U32_I       R61, R29, 5, CTRL_ALU(1)
    S_LOP3_I            R18, R29, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R61, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R61, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
    S_MOV_C0            R46, 0x170, CTRL_ALU(1)
    S_MOV_C0            R47, 0x174, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)
    S_IMAD_R            R21, R61, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R21, 2, R46, CTRL_ALU(1)
    S_LOP3_R            R21, R20, R61, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R61, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(1)
    S_LOP3_I            R18, R60, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R60, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R61, 1, CTRL_ALU(1)
    S_LOP3_I            R24, R61, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R25, R21, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R25, R25, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R25, RZ, 28, R25, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R25, LOP3_OR, CTRL_ALU(1)

    S_IMAD_R            R16, R26, R31, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, I3V2_TILE_BYTES, R40, CTRL_ALU(6)
    I3V2_CALC_SLOT      R28, R60, R25, R26, R27
    I3V2_INIT_PTRS_AND_CONSTS R28, R61
    I3V2_2DEEP_KLOOP          i3md, I3V2_TILE_BYTES, 512, 0x1000

.i3md_ep:
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_LDS               R24, RZ, 0x23f0, CTRL_WR(0, 1)              ; cached B
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)              ; hg
    S_LOP3_I            R11, R60, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R60, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R60, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R60, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R61, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(1, 6)          ; wait B (bar 0)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P0, R61, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_NE, P5, R9, 0, CTRL_WAIT(2, 1)          ; P5 = (hg != 0) (wait bar 1)
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)                     ; out_flag
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; Y0a
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1c8, CTRL_ALU(1)                     ; Y0b
    S_MOV_C0            R35, 0x1cc, CTRL_ALU(1)
    S_MOV_C0            R25, 0x188, CTRL_ALU(1)                     ; ldY0
    S_MOV_C0            R28, 0x180, CTRL_ALU(6)                     ; M_total
    S_SEL_R             R16, R34, R16, P5, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_YLD(13)
    S_SEL_R             R25, R25, R28, P3, CTRL_ALU(1)
    S_MOV_R             R26, R58, CTRL_ALU(1)
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; bm_split1
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                     ; bm_split2
    S_MOV_C0            R34, 0x1a8, CTRL_ALU(1)                     ; Y1a
    S_MOV_C0            R35, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R36, 0x1e0, CTRL_ALU(1)                     ; Y1b
    S_MOV_C0            R37, 0x1e4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b0, CTRL_ALU(6)                     ; ldY1
    S_SEL_R             R34, R36, R34, P5, CTRL_ALU(1)
    S_SEL_R             R35, R37, R35, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R58, R20, CTRL_ALU(1), PRED_P2
    S_IADD3_I_NEGC      R39, R58, 0, R20, CTRL_YLD(12)
    S_SEL_R             R16, R34, R16, P2, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P2, CTRL_ALU(1)
    S_SEL_R             R25, R38, R25, P2, CTRL_ALU(1)
    S_SEL_R             R26, R39, R26, P2, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1c0, CTRL_ALU(1)                     ; Y2a
    S_MOV_C0            R35, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R36, 0x1f0, CTRL_ALU(1)                     ; Y2b
    S_MOV_C0            R37, 0x1f4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b4, CTRL_ALU(6)                     ; ldY2
    S_SEL_R             R34, R36, R34, P5, CTRL_ALU(1)
    S_SEL_R             R35, R37, R35, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P3, R58, R21, CTRL_ALU(1), PRED_P3
    S_IADD3_I_NEGC      R39, R58, 0, R21, CTRL_YLD(12)
    S_SEL_R             R16, R34, R16, P3, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P3, CTRL_ALU(1)
    S_SEL_R             R25, R38, R25, P3, CTRL_ALU(1)
    S_SEL_R             R26, R39, R26, P3, CTRL_ALU(1)

    S_SHL_I             R28, R60, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R61, 144, R28, CTRL_ALU(6)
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

    S_IMAD_I            R26, R26, 32, R60, CTRL_ALU(6)
    S_IMAD_R            R31, R61, R25, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .i3md_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.i3md_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 4. k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70 (Dual-Half Split-Lane INT3 SwiGLU)
;    Shared read-only x_f16_va (0x170 -> 1x X_norm read across both halves!).
;    cbuf0 ABI:
;      0x160..0x1a4: identical to k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70 (Half 0)
;      0x1a8 u64 out1_va   0x1b0 u64 w0b_va   0x1b8 u64 w1b_va
;    grid=(M/16, 2, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70:
    S_S2R               R29, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R60, SR_LANEID,  CTRL_WR(2, 1)
    S_S2R               R25, SR_CTAID_Y, CTRL_WR(3, 1)              ; hg (0 or 1)
    %assign _t1z 0
    %rep 8
        S_MOV_I         _t1z, I3V2_F32_ZERO, CTRL_ALU(1)
        %assign _t1z (_t1z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 28, R58, CTRL_WAIT(31, 6)
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)

    ; Cache B -> SMEM[0x23F0] once on tid==0 (P4 avoids B5 WAR!)
    S_ISETP_U32_I       CMP_EQ, P4, R29, 0, CTRL_YLD(13)
    S_STS               RZ, 0x23f0, R14, CTRL_RD(5, 2), PRED_P4

    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_ALU(1)             ; P3 = (hg != 0)

    S_SHF_R_U32_I       R31, R12, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R61, R29, 5, CTRL_ALU(1)
    S_LOP3_I            R18, R29, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R61, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R61, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)

    ; Shared x_f16_va (0x170)
    S_MOV_C0            R46, 0x170, CTRL_ALU(1)
    S_MOV_C0            R47, 0x174, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)
    S_IMAD_R            R21, R61, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R21, 2, R46, CTRL_ALU(1)

    ; s_x_st (R48)
    S_LOP3_R            R21, R20, R61, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R61, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(1)

    ; s_x_ld (R49)
    S_LOP3_I            R18, R60, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R60, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R61, 1, CTRL_ALU(1)
    S_LOP3_I            R24, R61, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)

    ; Split-Lane BM=16: P5 = ((lane & 8) == 0)
    S_LOP3_I            R20, R60, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R60, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R60, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R58, 1,  CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R24, 1,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(1)
    S_IMAD_R            R16, R23, R31, RZ, CTRL_ALU(4)
    S_LOP3_R            R28, R21, R24, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R28, R28, R22, LOP3_OR, CTRL_ALU(1)

    ; Select w0=(P3?w0b:w0a), w1=(P3?w1b:w1a), then tile_base=(P5?w0:w1) + bm*n_sb*3200
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)                     ; w0a
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1b0, CTRL_ALU(1)                     ; w0b
    S_MOV_C0            R23, 0x1b4, CTRL_ALU(6)
    S_SEL_R             R20, R22, R20, P3, CTRL_ALU(1)
    S_SEL_R             R21, R23, R21, P3, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                     ; w1a
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1b8, CTRL_ALU(1)                     ; w1b
    S_MOV_C0            R25, 0x1bc, CTRL_ALU(6)
    S_SEL_R             R22, R24, R22, P3, CTRL_ALU(1)
    S_SEL_R             R23, R25, R23, P3, CTRL_ALU(6)
    S_SEL_R             R40, R20, R22, P5, CTRL_ALU(1)
    S_SEL_R             R41, R21, R23, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, I3V2_TILE_BYTES, R40, CTRL_ALU(6)

    I3V2_INIT_PTRS_AND_CONSTS R28, R61
    I3V2_2DEEP_KLOOP          fsi3d, I3V2_TILE_BYTES, 512, 0x1000

.fsi3d_ep:
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_LDS               R24, RZ, 0x23f0, CTRL_WR(0, 1)              ; cached B
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)              ; hg
    S_LOP3_I            R11, R60, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R60, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R60, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R60, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R61, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(1, 6)          ; wait B (bar 0)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P0, R61, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out0_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a8, CTRL_ALU(1)                     ; out1_va
    S_MOV_C0            R19, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R21, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R22, 0x188, CTRL_ALU(6)                     ; swap_gu
    S_ISETP_U32_I       CMP_NE, P3, R9, 0, CTRL_WAIT_YLD(2, 13)     ; P3 = (hg != 0)
    S_SEL_R             R16, R18, R16, P3, CTRL_ALU(1)
    S_SEL_R             R17, R19, R17, P3, CTRL_ALU(1)

    S_SHL_I             R28, R60, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R61, 144, R28, CTRL_ALU(6)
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

    S_SHFL_BFLY         R32, R30, 16, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P4, R22, 0, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R33, R32, R30, P4, CTRL_ALU(1)
    S_SEL_R             R34, R30, R32, P4, CTRL_ALU(6)

    S_FMUL_I            R31, R33, I3V2_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(0, 4)
    S_FADD_I            R31, R31, I3V2_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(0, 4)
    S_FMUL_R            R33, R33, R31, CTRL_WAIT(1, 6)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R33, CTRL_WR(3, 4)

    S_IMAD_I            R26, R58, 16, R60, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P2, R60, 16, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P2, R26, R21, CTRL_ALU(1), PRED_P2
    S_IMAD_R            R31, R61, R21, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_YLD(12)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 5. k_gemv_bn8_vfp6_db_dual_sm70 (Dual-Half True-DB V100-FP6 GEMV, split_k=1)
;    Accelerates L48..63 ffn_down + S2 draft fc/5l_kv/qkv_fused/o_proj/ffn_down!
;    cbuf0 ABI:
;      0x160 u64 out0_va   0x168 u64 w0_va    0x170 u64 x0_va   0x178 u64 state_va
;      0x180 u32 M         0x184 u32 K(%256)  0x188 u32 stride  0x18c u32 out_flag
;      0x194 u32 m_active  0x198 u32 B_imm
;      0x1a0 u64 out1_va   0x1a8 u64 w1_va    0x1b0 u64 x1_va
;    grid=(M/32, 2, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_vfp6_db_dual_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)              ; hg (0 or 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)
    %assign _t1z 0
    %rep 8
        S_MOV_I         _t1z, DF_F32_ZERO, CTRL_ALU(1)
        %assign _t1z (_t1z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R17, 0x194, CTRL_ALU(6)                     ; M_active
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R17, R16, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(12)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SEL_R             R17, R17, R16, P3, CTRL_ALU(6)
    S_SEL_R             R16, R17, R16, P4, CTRL_WAIT(15, 6)         ; wait S2R 0..3
    S_SHF_R_U32_2R      R18, RZ, 27, R8, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)

    ; Cache B -> SMEM[0x23F0] once on tid==0 (P4 avoids B5 WAR!)
    S_ISETP_U32_I       CMP_EQ, P4, R57, 0, CTRL_YLD(13)
    S_STS               RZ, 0x23f0, R14, CTRL_RD(5, 2), PRED_P4

    S_ISETP_U32_I       CMP_NE, P5, R9, 0, CTRL_ALU(1)              ; P5 = (hg != 0)
    S_SHF_R_U32_I       R54, R12, 8, CTRL_ALU(1)                    ; n_sb = K / 256
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)

    ; x_ptr (R42:43) = (P5 ? x1_va : x0_va) + (w*K + c32*8)*2
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1b4, CTRL_ALU(6)
    S_SEL_R             R42, R23, R42, P5, CTRL_ALU(1)
    S_SEL_R             R43, R24, R43, P5, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(1)

    ; s_x_st (R48)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(1)

    ; tile_base (R40:41) = (P5 ? w1_va : w0_va) + (bm * n_sb) * 6400
    S_IMAD_R            R16, R8, R54, RZ, CTRL_ALU(1)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1ac, CTRL_ALU(6)
    S_SEL_R             R40, R23, R40, P5, CTRL_ALU(1)
    S_SEL_R             R41, R24, R41, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 6400, R40, CTRL_ALU(1)

    ; s_x_ld (R49)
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

    ; Rolling VFP6 RD32 pointers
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

    ; Pre-zero X staging regs R56..R59 ONCE (wait cached-B STS bar 5!)
    S_MOV_I             R56, 0, CTRL_ALU(1)
    S_MOV_I             R57, 0, CTRL_ALU(1)
    S_MOV_I             R58, 0, CTRL_ALU(1)
    S_MOV_I             R59, 0, CTRL_ALU(1)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_WAIT_YLD(32, 13)
    S_BRA               .vfp6d_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 2), PRED_P0

.vfp6d_klp:
    S_STS_128           R48, 0, R56, CTRL_RD_WAIT(5, 16, 1)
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

    S_BRA               .vfp6d_klp, PRED_P6, CTRL_WAIT(2, 5)

.vfp6d_ep:
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(1, 1)
    S_LDS               R24, RZ, 0x23f0, CTRL_WR(2, 1)              ; cached B
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(3, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(4, 2)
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
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(28, 6)         ; wait B(2) + ctaid.x/y(3,4)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P2, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out0_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a0, CTRL_ALU(1)                     ; out1_va
    S_MOV_C0            R19, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)                     ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)                     ; out_flag
    S_MOV_C0            R28, 0x194, CTRL_ALU(6)                     ; M_active
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R28, R20, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R9, 0, CTRL_ALU(1)              ; P2 = (hg != 0)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(12)
    S_SEL_R             R28, R28, R20, P4, CTRL_ALU(6)
    S_SEL_R             R20, R28, R20, P5, CTRL_ALU(6)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(1)
    S_SEL_R             R16, R18, R16, P2, CTRL_ALU(1)
    S_SEL_R             R17, R19, R17, P2, CTRL_ALU(1)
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

    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .vfp6d_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.vfp6d_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 6. k_gemv_bn8_vfp6_bm32_multi_dual_sm70 (Dual-Half 1/2/3-Way VFP6 GEMV)
;    Shared read-only x_f16_va (0x170 -> 1x X_norm read across both halves!).
;    cbuf0 ABI:
;      0x160..0x1c4: identical to k_gemv_bn8_vfp6_bm32_multi_sm70 (Half 0)
;      0x1c8 u64 Y0b_va   0x1d0 u64 W0b_va   0x1d8 u64 W1b_va
;      0x1e0 u64 Y1b_va   0x1e8 u64 W2b_va   0x1f0 u64 Y2b_va
;    grid=(M_total/32, 2, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_vfp6_bm32_multi_dual_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(3, 1)              ; hg (0 or 1)
    %assign _t1z 0
    %rep 8
        S_MOV_I         _t1z, DF_F32_ZERO, CTRL_ALU(1)
        %assign _t1z (_t1z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 27, R8, CTRL_WAIT(31, 6)
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)

    S_ISETP_U32_I       CMP_EQ, P4, R57, 0, CTRL_YLD(13)
    S_STS               RZ, 0x23f0, R14, CTRL_RD(5, 2), PRED_P4

    S_SHF_R_U32_I       R54, R12, 8, CTRL_ALU(1)
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R9, 0, CTRL_ALU(1)              ; P5 = (hg != 0)

    ; 1/2/3-way projection + half select -> R40:41 = W_cur_va, R26 = local_bm
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)                     ; W0a
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1d0, CTRL_ALU(1)                     ; W0b
    S_MOV_C0            R23, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; bm_split1
    S_MOV_C0            R21, 0x194, CTRL_ALU(6)                     ; bm_split2
    S_SEL_R             R40, R22, R40, P5, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P5, CTRL_ALU(1)
    S_MOV_R             R26, R8, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                     ; W1a
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1d8, CTRL_ALU(1)                     ; W1b
    S_MOV_C0            R25, 0x1dc, CTRL_ALU(6)
    S_SEL_R             R22, R24, R22, P5, CTRL_ALU(1)
    S_SEL_R             R23, R25, R23, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R8, R20, CTRL_ALU(1), PRED_P2
    S_IADD3_I_NEGC      R27, R8, 0, R20, CTRL_YLD(12)
    S_SEL_R             R40, R22, R40, P2, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P2, CTRL_ALU(1)
    S_SEL_R             R26, R27, R26, P2, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1b8, CTRL_ALU(1)                     ; W2a
    S_MOV_C0            R23, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1e8, CTRL_ALU(1)                     ; W2b
    S_MOV_C0            R25, 0x1ec, CTRL_ALU(6)
    S_SEL_R             R22, R24, R22, P5, CTRL_ALU(1)
    S_SEL_R             R23, R25, R23, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P3, R8, R21, CTRL_ALU(1), PRED_P3
    S_IADD3_I_NEGC      R27, R8, 0, R21, CTRL_YLD(12)
    S_SEL_R             R40, R22, R40, P3, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P3, CTRL_ALU(1)
    S_SEL_R             R26, R27, R26, P3, CTRL_ALU(6)

    ; Shared x_f16_va (0x170) & SMEM addrs (preserves R26)
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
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

    S_IMAD_R            R16, R26, R54, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 6400, R40, CTRL_ALU(6)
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

    S_MOV_I             R56, 0, CTRL_ALU(1)
    S_MOV_I             R57, 0, CTRL_ALU(1)
    S_MOV_I             R58, 0, CTRL_ALU(1)
    S_MOV_I             R59, 0, CTRL_ALU(1)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_WAIT_YLD(32, 13)
    S_BRA               .vfp6md_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 2), PRED_P0

.vfp6md_klp:
    S_STS_128           R48, 0, R56, CTRL_RD_WAIT(5, 16, 1)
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

    S_BRA               .vfp6md_klp, PRED_P6, CTRL_WAIT(2, 5)

.vfp6md_ep:
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(1, 1)
    S_LDS               R24, RZ, 0x23f0, CTRL_WR(2, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(3, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(4, 2)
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
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(28, 6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P0, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_NE, P5, R9, 0, CTRL_ALU(1)              ; P5 = (hg != 0)
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)                     ; out_flag
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; Y0a
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1c8, CTRL_ALU(1)                     ; Y0b
    S_MOV_C0            R35, 0x1cc, CTRL_ALU(1)
    S_MOV_C0            R25, 0x188, CTRL_ALU(1)                     ; ldY0
    S_MOV_C0            R28, 0x180, CTRL_ALU(6)                     ; M_total
    S_SEL_R             R16, R34, R16, P5, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_YLD(13)
    S_SEL_R             R25, R25, R28, P3, CTRL_ALU(1)
    S_MOV_R             R26, R8, CTRL_ALU(1)
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; bm_split1
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                     ; bm_split2
    S_MOV_C0            R34, 0x1a8, CTRL_ALU(1)                     ; Y1a
    S_MOV_C0            R35, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R36, 0x1e0, CTRL_ALU(1)                     ; Y1b
    S_MOV_C0            R37, 0x1e4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b0, CTRL_ALU(6)                     ; ldY1
    S_SEL_R             R34, R36, R34, P5, CTRL_ALU(1)
    S_SEL_R             R35, R37, R35, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R8, R20, CTRL_ALU(1), PRED_P2
    S_IADD3_I_NEGC      R39, R8, 0, R20, CTRL_YLD(12)
    S_SEL_R             R16, R34, R16, P2, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P2, CTRL_ALU(1)
    S_SEL_R             R25, R38, R25, P2, CTRL_ALU(1)
    S_SEL_R             R26, R39, R26, P2, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1c0, CTRL_ALU(1)                     ; Y2a
    S_MOV_C0            R35, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R36, 0x1f0, CTRL_ALU(1)                     ; Y2b
    S_MOV_C0            R37, 0x1f4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b4, CTRL_ALU(6)                     ; ldY2
    S_SEL_R             R34, R36, R34, P5, CTRL_ALU(1)
    S_SEL_R             R35, R37, R35, P5, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P3, R8, R21, CTRL_ALU(1), PRED_P3
    S_IADD3_I_NEGC      R39, R8, 0, R21, CTRL_YLD(12)
    S_SEL_R             R16, R34, R16, P3, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P3, CTRL_ALU(1)
    S_SEL_R             R25, R38, R25, P3, CTRL_ALU(1)
    S_SEL_R             R26, R39, R26, P3, CTRL_ALU(1)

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

    S_IMAD_I            R26, R26, 32, R58, CTRL_ALU(6)
    S_IMAD_R            R31, R10, R25, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .vfp6md_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.vfp6md_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 7. k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70 (Dual-Half Split-Lane VFP6 SwiGLU)
;    Accelerates S2 draft 5x VFP6 FFN SwiGLU + pure-VFP6 target FFN layers!
;    Shared read-only x_f16_va (0x170 -> 1x X_norm read across both halves!).
;    cbuf0 ABI:
;      0x160..0x1a4: identical to k_gemv_bn8_ffn_swiglu_vfp6_sm70 (Half 0)
;      0x1a8 u64 out1_va   0x1b0 u64 w0b_va   0x1b8 u64 w1b_va
;    grid=(M/16, 2, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(3, 1)              ; hg (0 or 1)
    %assign _t1z 0
    %rep 8
        S_MOV_I         _t1z, DF_F32_ZERO, CTRL_ALU(1)
        %assign _t1z (_t1z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 28, R8, CTRL_WAIT(31, 6)
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)

    S_ISETP_U32_I       CMP_EQ, P4, R57, 0, CTRL_YLD(13)
    S_STS               RZ, 0x23f0, R14, CTRL_RD(5, 2), PRED_P4

    S_ISETP_U32_I       CMP_NE, P3, R9, 0, CTRL_ALU(1)              ; P3 = (hg != 0)
    S_SHF_R_U32_I       R54, R12, 8, CTRL_ALU(1)
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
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
    S_LOP3_I            R26, R21, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)

    ; Split-Lane BM=16
    S_LOP3_I            R20, R58, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R58, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R58, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R8,  1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R8,  1,  CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R24, 1,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(1)
    S_IMAD_R            R16, R23, R54, RZ, CTRL_ALU(4)
    S_LOP3_R            R28, R21, R24, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R28, R28, R22, LOP3_OR, CTRL_ALU(1)

    ; Select w0=(P3?w0b:w0a), w1=(P3?w1b:w1a), tile_base=(P5?w0:w1) + bm*n_sb*6400
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1b4, CTRL_ALU(6)
    S_SEL_R             R20, R22, R20, P3, CTRL_ALU(1)
    S_SEL_R             R21, R23, R21, P3, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R25, 0x1bc, CTRL_ALU(6)
    S_SEL_R             R22, R24, R22, P3, CTRL_ALU(1)
    S_SEL_R             R23, R25, R23, P3, CTRL_ALU(6)
    S_SEL_R             R40, R20, R22, P5, CTRL_ALU(1)
    S_SEL_R             R41, R21, R23, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 6400, R40, CTRL_ALU(6)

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

    S_MOV_I             R56, 0, CTRL_ALU(1)
    S_MOV_I             R57, 0, CTRL_ALU(1)
    S_MOV_I             R58, 0, CTRL_ALU(1)
    S_MOV_I             R59, 0, CTRL_ALU(1)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_WAIT_YLD(32, 13)
    S_BRA               .fsv6d_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 2), PRED_P0

.fsv6d_klp:
    S_STS_128           R48, 0, R56, CTRL_RD_WAIT(5, 16, 1)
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

    S_BRA               .fsv6d_klp, PRED_P6, CTRL_WAIT(2, 5)

.fsv6d_ep:
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(1, 1)
    S_LDS               R24, RZ, 0x23f0, CTRL_WR(2, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(3, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(4, 2)
    S_SHF_R_U32_I       R10, R57, 5,  CTRL_WAIT(3, 1)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R10, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(28, 6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P0, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out0_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a8, CTRL_ALU(1)                     ; out1_va
    S_MOV_C0            R19, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R21, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R22, 0x188, CTRL_ALU(6)                     ; swap_gu
    S_ISETP_U32_I       CMP_NE, P3, R9, 0, CTRL_YLD(13)
    S_SEL_R             R16, R18, R16, P3, CTRL_ALU(1)
    S_SEL_R             R17, R19, R17, P3, CTRL_ALU(1)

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

    S_SHFL_BFLY         R32, R30, 16, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P4, R22, 0, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R33, R32, R30, P4, CTRL_ALU(1)
    S_SEL_R             R34, R30, R32, P4, CTRL_ALU(6)

    S_FMUL_I            R31, R33, DF_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(0, 4)
    S_FADD_I            R31, R31, DF_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(0, 4)
    S_FMUL_R            R33, R33, R31, CTRL_WAIT(1, 6)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R33, CTRL_WR(3, 4)

    S_IMAD_I            R26, R8, 16, R58, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P2, R58, 16, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P2, R26, R21, CTRL_ALU(1), PRED_P2
    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_YLD(12)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 8. k_gdn_decode_fused_b8_dual_sm70 (Dual-Half 48-V-Head Fused GDN Decode!)
;    Runs BOTH TP=1 halves concurrently: grid=(96, 2, 1) = 192 CTAs << 320
;    co-resident GV100 cap (80 SMs x 4 CTAs/SM @ regs=64, smem=0x2C00 -> 100%
;    co-resident, 0 deadlock risk, 100% 80/80 SM saturation vs 2x 80+16 tail!).
;    0-ULP bit-for-bit identical to 2x k_gdn_decode_fused_b8_sm70 in BOTH
;    normal decode (spec_mode=0) AND DFlash2 Mechanism-D verify (spec_mode=1)!
;
;    cbuf0 ABI (shared across both halves):
;      0x160 u64 desc_va      ([2, 16] u64 = 256 B; half hg at desc_va + hg*128)
;      0x168 u64 x_f16_va     (shared read-only TP1_XNORM_OFF [B, 5120] f16)
;      0x170 u64 state_va     (shared [+16]=B, [+20]=call_seq, [+24]=parity, [+32]=prev_a, [+36]=curr_slot)
;      0x178 u32 gdn_layer_id (0..47)
;
;    Per-half 128 B descriptor preloaded at Stage 0 into unused SMEM tail
;    [0x2B00..0x2B7F] (disjoint from s_q..s_beta [0x0000..0x283F]!):
;      0x2B00 out_f16_va   0x2B08 qkv_in_va   0x2B10 z_f32_va    0x2B18 w_alpha_va
;      0x2B20 w_beta_va    0x2B28 conv_w_va   0x2B30 acoef_va    0x2B38 dt_va
;      0x2B40 ssm_norm_va  0x2B48 conv_st0_va 0x2B50 conv_st1_va 0x2B58 ssm_state_va
;      0x2B60 qk_buf_va    0x2B68 sync_va     0x2B70 kv_post_va  0x2B78 gb_log_va
; ============================================================================
align 256
k_gdn_decode_fused_b8_dual_sm70:
    ; ---- Stage 0: Setup Persistent Regs (R52..R61) & Preload 128B Desc -> SMEM[0x2B00] ----
    S_S2R               R52, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R0,  SR_CTAID_X, CTRL_WR(1, 1)      ; cta (0..95)
    S_S2R               R54, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    S_S2R               R1,  SR_CTAID_Y, CTRL_WR(3, 1)      ; hg (0 or 1)

    S_MOV_C0            R2, 0x170, CTRL_ALU(1)              ; state_va lo
    S_MOV_C0            R3, 0x174, CTRL_ALU(1)              ; state_va hi
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; desc_va lo
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)              ; desc_va hi
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)              ; gdn_layer_id (0..47)
    S_MOV_I             R61, 1, CTRL_WAIT(15, 6)            ; wait S2R 0..3; R61 = const 1

    ; Lanes tid < 8 load 128 B descriptor from desc_va + hg*128 -> SMEM[0x2B00..0x2B7F]
    S_ISETP_U32_I       CMP_LT, P0, R52, 8, CTRL_ALU(1)     ; P0 = (tid < 8)
    S_SHL_I             R7, R52, 4, CTRL_ALU(4)             ; tid * 16 (SMEM off, >=4c before IMAD!)
    S_IMAD_I            R12, R1, 128, R7, CTRL_ALU(6)       ; hg*128 + tid*16
    S_IMAD_WIDE_U32_I   R4, R12, 1, R4, CTRL_ALU(6)         ; &desc[hg, tid*16]
    S_LDG_E_128_NC      R8,  R4, 0,  CTRL_WR(4, 1), PRED_P0 ; 128B L1-const coalesced desc load!
    S_LDG_E_64          R58, R2, 16, CTRL_WR(3, 1)          ; R58=B, R59=call_seq (bar 3)

    S_SHF_R_U32_I       R53, R52, 5, CTRL_ALU(1)            ; w = tid >> 5 (0..7)
    S_SHF_R_U32_I       R55, R0,  2, CTRL_ALU(1)            ; vh = cta >> 2 (0..23)
    S_LOP3_I            R56, R0,  3, LOP3_AND, CTRL_ALU(6)  ; sub = cta & 3 (0..3)
    S_LOP3_I            R57, R55, 7, LOP3_AND, CTRL_ALU(1)  ; kh = vh & 7 (0..7)

    S_STS_128           R7, 0x2b00, R8, CTRL_RD_WAIT(5, 16, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(40, 6)                    ; wait state(3) + STS(5) + CTA sync!

    ; Exit if B == 0; clamp B <= 8
    S_ISETP_U32_I       CMP_EQ, P0, R58, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R58, 8, CTRL_YLD(13)
    S_SEL_I             R58, R58, 8, P0, CTRL_ALU(1)

    ; spec_mode (R60) = (kv_post_va != 0) ? 1 : 0; epoch1 (R59) = call_seq*96 + layer*2 + 1
    S_LDS_64            R4, RZ, 0x2b70, CTRL_WR(0, 2)       ; kv_post_va (bar 0)
    S_IMAD_I            R59, R59, 96, RZ, CTRL_ALU(6)
    S_IMAD_I            R59, R6,  2, R59, CTRL_ALU(1)
    S_LOP3_R            R4, R4, R5, LOP3_OR, CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_NE, P0, R4, 0, CTRL_YLD(13)
    S_SEL_I             R60, R61, 0, P0, CTRL_ALU(1)
    S_IADD3_I           R59, R59, 1, RZ, CTRL_ALU(6)

    ; ========================================================================
    ; STAGE 1A: 4-Way K-Split FP16 W_alpha + W_beta Dot Products
    ; ========================================================================
    S_ISETP_U32_R       CMP_GE, P0, R53, R58, CTRL_YLD(13)
    S_BRA               .gdnd_s1a_done, PRED_P0, CTRL_ALU(5)

    S_LDS_64            R4, RZ, 0x2b18, CTRL_WR(0, 1)       ; w_alpha_f16_va (bar 0)
    S_LDS_64            R6, RZ, 0x2b20, CTRL_WR(0, 1)       ; w_beta_f16_va  (bar 0)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)              ; shared x_f16_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)

    S_IMAD_I            R14, R56, 1280, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R54, 4, R14, CTRL_ALU(6)
    S_IMAD_I            R15, R55, 5120, R14, CTRL_ALU(1)
    S_IMAD_I            R14, R53, 5120, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R15, 2, R4, CTRL_WAIT(1, 1)    ; wait LDS(0)
    S_IMAD_WIDE_U32_I   R6,  R15, 2, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 2, R8, CTRL_ALU(1)

    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R12, 0, CTRL_ALU(6)

.gdnd_ab_lp:
    S_LDG_E_64          R16, R8, 0, CTRL_WR(0, 1)
    S_LDG_E_64_EF       R18, R4, 0, CTRL_WR(1, 1)
    S_LDG_E_64_EF       R20, R6, 0, CTRL_WR(2, 2)

    S_F16_TO_F32_H0     R24, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R26, R16, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R17, CTRL_ALU(1)
    S_F16_TO_F32_H1     R30, R17, CTRL_ALU(1)
    S_F16_TO_F32_H0     R25, R18, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R29, R18, CTRL_ALU(1)
    S_F16_TO_F32_H0     R11, R19, CTRL_ALU(1)
    S_F16_TO_F32_H1     R15, R19, CTRL_ALU(1)
    S_F16_TO_F32_H0     R27, R20, CTRL_WAIT(4, 1)
    S_F16_TO_F32_H1     R31, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R13, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R21, CTRL_ALU(9)

    S_FFMA_R            R36, R24, R25, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R26, R29, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R24, R27, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R26, R31, R39, CTRL_ALU(4)
    S_FFMA_R            R36, R28, R11, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R30, R15, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R28, R13, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R30, R23, R39, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R4,  R61, 256, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R61, 256, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 256, R8, CTRL_ALU(1)
    S_IADD3_I           R12, R12, 1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R12, 10, CTRL_YLD(13)
    S_BRA               .gdnd_ab_lp, PRED_P1, CTRL_ALU(5)

    S_FADD_R            R34, R36, R37, CTRL_ALU(1)
    S_FADD_R            R35, R38, R39, CTRL_ALU(6)
    %assign _gdndsh 16
    %rep 5
        S_SHFL_BFLY     R20, R34, _gdndsh, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R35, _gdndsh, CTRL_WR(1, 4)
        S_FADD_R        R34, R34, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R35, R35, R21, CTRL_WAIT(2, 6)
        %assign _gdndsh (_gdndsh >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P1, R54, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s1a_done, PRED_P1, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x2b68, CTRL_WR(0, 1)       ; sync_va (bar 0)
    S_IMAD_I            R12, R55, 8, R53, CTRL_ALU(6)
    S_IMAD_I            R12, R12, 4, R56, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4,  CTRL_WAIT(1, 6)
    S_STG_E             R4, 0x0400, R34, CTRL_RD(5, 1)
    S_STG_E             R4, 0x1000, R35, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdnd_s1a_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; ========================================================================
    ; STAGE 1B: Unique Producer (vh < 8 && sub == 0)
    ; ========================================================================
    S_SHF_R_U32_I       R0, R55, 3, CTRL_ALU(6)
    S_LOP3_R            R0, R0, R56, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s1b_sig, PRED_P0, CTRL_ALU(5)

    S_SHF_R_U32_I       R29, R52, 7, CTRL_ALU(1)
    S_LOP3_I            R28, R52, 127, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R15, R29, 1024, R28, CTRL_ALU(6)
    S_IMAD_I            R15, R57, 128,  R15, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P3, R29, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R54, 0, CTRL_ALU(1)
    S_LOP3_R            R10, R60, R29, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R10, 0, CTRL_ALU(1)
    S_SHL_I             R30, R53, 2, CTRL_ALU(1)
    S_SHL_I             R31, R29, 4, CTRL_ALU(1)
    S_MOV_I             R11, F32_ONE, CTRL_ALU(1)
    S_MOV_I             R12, F32_INV_SQRT128, CTRL_YLD(13)
    S_SEL_R             R11, R11, R12, P3, CTRL_ALU(1)

    S_LDS_64            R0, RZ, 0x2b28, CTRL_WR(0, 2)       ; conv_w_t_va (bar 0)
    S_IMAD_WIDE_U32_I   R0, R15, 4, R0, CTRL_WAIT(1, 6)
    S_LDG_E             R16, R0, 0,     CTRL_WR(0, 1)
    S_LDG_E             R18, R0, 20480, CTRL_WR(0, 1)
    S_LDG_E             R20, R0, 40960, CTRL_WR(0, 1)
    S_LDG_E             R22, R0, 61440, CTRL_WR(0, 2)       ; bar 0 LIVE!

    S_MOV_C0            R2, 0x170, CTRL_ALU(1)              ; shared state_va
    S_MOV_C0            R3, 0x174, CTRL_ALU(1)
    S_LDS_64            R6, RZ, 0x2b48, CTRL_WR(1, 1)       ; conv_st0_va (bar 1)
    S_LDS_64            R8, RZ, 0x2b50, CTRL_WR(1, 2)       ; conv_st1/hist (bar 1)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_WAIT(2, 1)     ; wait bar 1!
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)

    S_ISETP_U32_I       CMP_NE, P4, R60, 0, CTRL_YLD(13)
    S_BRA               .gdnd_qk_spec, PRED_P4, CTRL_ALU(5)

    S_LDG_E             R10, R2, 24, CTRL_WR(2, 2)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_EQ, P1, R10, 0, CTRL_YLD(13)
    S_SEL_R             R4, R6, R8, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R9, P1, CTRL_ALU(1)
    S_SEL_R             R8, R8, R6, P1, CTRL_ALU(1)
    S_SEL_R             R9, R9, R7, P1, CTRL_ALU(6)
    S_BRA               .gdnd_qk_ld_h, PRED_PT, CTRL_ALU(5)

.gdnd_qk_spec:
    S_LDG_E_64          R32, R2, 32, CTRL_WR(2, 1)
    S_LDS_64            R12, RZ, 0x2b70, CTRL_WR(1, 2)      ; kv_post_va (bar 1)
    S_ISETP_U32_I       CMP_EQ, P1, R32, 0, CTRL_WAIT_YLD(4, 13)
    S_IMAD_WIDE_U32_I   R4, R32, 20480, R8, CTRL_ALU(6)
    S_SEL_R             R4, R6, R4, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R5, P1, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R33, R33, 15, CTRL_ALU(6)
    S_IMAD_I            R33, R57, 128, R33, CTRL_ALU(6)
    S_IADD3_R           R33, R33, R28, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R33, 4, R12, CTRL_WAIT(2, 6)   ; wait bar 1!

.gdnd_qk_ld_h:
    S_LDG_E             R17, R4, 0,     CTRL_WR(1, 1)
    S_LDG_E             R19, R4, 20480, CTRL_WR(1, 1)
    S_LDG_E             R21, R4, 40960, CTRL_WR(1, 2)
    S_WARPSYNC_ALL      CTRL_WAIT(3, 6)                     ; wait conv_w(0) + h0..2(1)

    S_BRA               .gdnd_qk_h_ok, PRED_NP4, CTRL_ALU(5)
    S_STG_E             R6, 0,     R17, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R6, 20480, R19, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R6, 40960, R21, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R8, 0,     R17, CTRL_RD(5, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(5, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R8, R61, 61440, R8, CTRL_WAIT(32, 1)

.gdnd_qk_h_ok:
    S_LDS_64            R4, RZ, 0x2b60, CTRL_WR(0, 1)       ; qk_buf_va (bar 0)
    S_LDS_64            R6, RZ, 0x2b08, CTRL_WR(0, 1)       ; qkv_in_va (bar 0)
    S_IMAD_I            R14, R29, 8192, R28, CTRL_ALU(6)
    S_IMAD_I            R14, R57, 1024, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4, CTRL_WAIT(1, 1)    ; wait bar 0
    S_IMAD_WIDE_U32_I   R6,  R15, 4, R6, CTRL_ALU(1)
    S_MOV_I             R2,  0, CTRL_ALU(6)

.gdnd_qk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R2, R58, CTRL_YLD(13)
    S_BRA               .gdnd_qk_end, PRED_P0, CTRL_ALU(5)

    S_LDG_E             R23, R6, 0, CTRL_WR(4, 1)
    S_FMUL_R            R24, R16, R17, CTRL_ALU(6)
    S_FFMA_R            R24, R18, R19, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R20, R21, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R22, R23, R24, CTRL_WAIT(16, 6)
    S_STG_E             R8, 0, R23, CTRL_RD(5, 1), PRED_P4

    S_MOV_R             R17, R19, CTRL_ALU(1)
    S_MOV_R             R19, R21, CTRL_ALU(1)
    S_MOV_R             R21, R23, CTRL_ALU(1)

    S_FMUL_I            R25, R24, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(2, 4)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(2, 4)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(4, 6)

    S_FMUL_R            R25, R24, R24, CTRL_ALU(6)
    Q23_WARP_SUM_F32    R25, R26, 0
    S_STS               R30, 0, R25, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R32, R31, 0, CTRL_WR(0, 2)
    S_BAR_SYNC          CTRL_WAIT(1, 6)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)
    S_FADD_I            R32, R32, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R32, R32, CTRL_WR(0, 4)
    S_FMUL_R            R32, R32, R11, CTRL_WAIT(1, 6)
    S_FMUL_R            R24, R24, R32, CTRL_ALU(6)

    S_STG_E             R4,  0, R24, CTRL_RD(5, 1)
    S_STG_E             R12, 0, R24, CTRL_RD(5, 2), PRED_P5
    S_IMAD_WIDE_U32_I   R4,  R61, 512,   R4,  CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R6,  R61, 20480, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 20480, R8,  CTRL_ALU(1), PRED_P4
    S_IMAD_WIDE_U32_I   R12, R61, 16384, R12, CTRL_ALU(1), PRED_P5
    S_IADD3_I           R2,  R2,  1,     RZ,  CTRL_ALU(6)
    S_BRA               .gdnd_qk_lp, PRED_PT, CTRL_ALU(5)

.gdnd_qk_end:
    S_BRA               .gdnd_s1b_sig, PRED_P4, CTRL_ALU(5)
    S_STG_E             R8, 0,     R17, CTRL_RD(5, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(5, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(5, 2)

.gdnd_s1b_sig:
    Q23_MEMBAR_ALL_GPU  CTRL_WAIT(32, 6)
    S_ERRBAR            CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s1c_start, PRED_P0, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x2b68, CTRL_WR(0, 1)       ; sync_va (bar 0)
    S_IMAD_I            R6, R55, 4, R56, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R6,  4, R4,  CTRL_WAIT(1, 6)
    Q23_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    Q23_STG_E_STRONG_GPU R4, R59, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdnd_s1c_start:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; ========================================================================
    ; STAGE 1C: Overlapped S Prefetch (bars 0,1) + V Conv4 + Wait flag1 + Kahan
    ; ========================================================================
    S_LDS_64            R50, RZ, 0x2b58, CTRL_WR(0, 1)      ; ssm_state_va (bar 0)
    S_IMAD_I            R0, R55, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R56, 32,  R0, CTRL_ALU(6)
    S_IMAD_I            R0, R53, 4,   R1, CTRL_ALU(6)
    S_SHL_I             R0, R0,  7,   CTRL_ALU(6)
    S_IMAD_I            R0, R54, 4,   R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R0, 4, R50, CTRL_WAIT(1, 6)    ; wait LDS(0)
    S_LDG_E_128         R32, R50, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R50, 512,  CTRL_WR(0, 1)
    S_LDG_E_128         R40, R50, 1024, CTRL_WR(1, 1)
    S_LDG_E_128         R44, R50, 1536, CTRL_WR(1, 2)       ; bars 0, 1 LIVE!

    ; 1C-2: Warp 0 V Conv4 (ONLY bars 2,3,4,5 — NEVER touch bars 0,1!)
    S_ISETP_U32_I       CMP_NE, P0, R53, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s1c_wait, PRED_P0, CTRL_ALU(5)

    S_LDS_64            R0, RZ, 0x2b28, CTRL_WR(2, 1)       ; conv_w_t_va (bar 2)
    S_IMAD_I            R15, R55, 128, RZ,   CTRL_ALU(1)
    S_IMAD_I            R14, R56, 32,  R54,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R14, RZ,   CTRL_ALU(6)
    S_IADD3_I           R26, R15, 2048, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R0, R26, 4, R0, CTRL_WAIT(4, 6)     ; wait bar 2
    S_LDG_E             R16, R0, 0,     CTRL_WR(2, 1)
    S_LDG_E             R18, R0, 20480, CTRL_WR(2, 1)
    S_LDG_E             R20, R0, 40960, CTRL_WR(2, 1)
    S_LDG_E             R22, R0, 61440, CTRL_WR(2, 2)       ; bar 2 LIVE!

    S_MOV_C0            R2, 0x170, CTRL_ALU(1)              ; shared state_va
    S_MOV_C0            R3, 0x174, CTRL_ALU(1)
    S_LDS_64            R6, RZ, 0x2b48, CTRL_WR(3, 1)       ; conv_st0 (bar 3)
    S_LDS_64            R8, RZ, 0x2b50, CTRL_WR(3, 2)       ; conv_st1/hist (bar 3)
    S_IMAD_WIDE_U32_I   R6, R26, 4, R6, CTRL_WAIT(8, 1)     ; wait bar 3!
    S_IMAD_WIDE_U32_I   R8, R26, 4, R8, CTRL_ALU(1)

    S_ISETP_U32_I       CMP_NE, P4, R60, 0, CTRL_YLD(13)
    S_BRA               .gdnd_v_spec, PRED_P4, CTRL_ALU(5)

    S_LDG_E             R10, R2, 24, CTRL_WR(4, 2)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_WAIT(16, 6)
    S_ISETP_U32_I       CMP_EQ, P1, R10, 0, CTRL_YLD(13)
    S_SEL_R             R4, R6, R8, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R9, P1, CTRL_ALU(1)
    S_SEL_R             R8, R8, R6, P1, CTRL_ALU(1)
    S_SEL_R             R9, R9, R7, P1, CTRL_ALU(6)
    S_BRA               .gdnd_v_ld_h, PRED_PT, CTRL_ALU(5)

.gdnd_v_spec:
    S_LDG_E_64          R28, R2, 32, CTRL_WR(4, 1)
    S_LDS_64            R10, RZ, 0x2b70, CTRL_WR(3, 2)      ; kv_post_va (bar 3)
    S_ISETP_U32_I       CMP_EQ, P1, R28, 0, CTRL_WAIT_YLD(16, 13)
    S_IMAD_WIDE_U32_I   R4, R28, 20480, R8, CTRL_ALU(6)
    S_SEL_R             R4, R6, R4, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R5, P1, CTRL_ALU(1)
    S_LOP3_I            R29, R29, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R29, R29, 15, CTRL_ALU(6)
    S_IADD3_I           R29, R29, 1024, RZ, CTRL_ALU(6)
    S_IADD3_R           R29, R29, R15,  RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R29, 4, R10, CTRL_WAIT(8, 6)   ; wait bar 3!

.gdnd_v_ld_h:
    S_LDG_E             R17, R4, 0,     CTRL_WR(3, 1)
    S_LDG_E             R19, R4, 20480, CTRL_WR(3, 1)
    S_LDG_E             R21, R4, 40960, CTRL_WR(3, 2)
    S_WARPSYNC_ALL      CTRL_WAIT(12, 6)                    ; wait w(2) + h0..2(3)

    S_BRA               .gdnd_v_h_ok, PRED_NP4, CTRL_ALU(5)
    S_STG_E             R6, 0,     R17, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R6, 20480, R19, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R6, 40960, R21, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R8, 0,     R17, CTRL_RD(5, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(5, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R8, R61, 61440, R8, CTRL_WAIT(32, 1)

.gdnd_v_h_ok:
    S_LDS_64            R6, RZ, 0x2b08, CTRL_WR(2, 1)       ; qkv_in_va (bar 2)
    S_SHL_I             R27, R54, 2, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 0x2000, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R26, 4, R6, CTRL_WAIT(4, 1)     ; wait bar 2
    S_MOV_I             R2, 0, CTRL_ALU(6)

.gdnd_v_lp:
    S_ISETP_U32_R       CMP_GE, P0, R2, R58, CTRL_YLD(13)
    S_BRA               .gdnd_v_end, PRED_P0, CTRL_ALU(5)

    S_LDG_E             R23, R6, 0, CTRL_WR(4, 1)
    S_FMUL_R            R24, R16, R17, CTRL_ALU(6)
    S_FFMA_R            R24, R18, R19, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R20, R21, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R22, R23, R24, CTRL_WAIT(16, 6)
    S_STG_E             R8,  0, R23, CTRL_RD(5, 1), PRED_P4

    S_FMUL_I            R25, R24, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(2, 4)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(2, 4)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(4, 6)

    S_STS               R27, 0, R24, CTRL_RD(5, 1)
    S_STG_E             R10, 0, R24, CTRL_RD(5, 2), PRED_P4

    S_MOV_R             R17, R19, CTRL_WAIT(32, 1)
    S_MOV_R             R19, R21, CTRL_ALU(1)
    S_MOV_R             R21, R23, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R61, 20480, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 20480, R8,  CTRL_ALU(1), PRED_P4
    S_IMAD_WIDE_U32_I   R10, R61, 16384, R10, CTRL_ALU(1), PRED_P4
    S_IADD3_I           R27, R27, 128,   RZ,  CTRL_ALU(1)
    S_IADD3_I           R2,  R2,  1,     RZ,  CTRL_ALU(6)
    S_BRA               .gdnd_v_lp, PRED_PT, CTRL_ALU(5)

.gdnd_v_end:
    S_BRA               .gdnd_s1c_wait, PRED_P4, CTRL_ALU(5)
    S_STG_E             R8, 0,     R17, CTRL_RD(5, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(5, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdnd_s1c_wait:
    ; 1C-3: tid == 0 waits flag1 (bars 0, 1 STILL LIVE!)
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s1c_f1ok, PRED_P0, CTRL_ALU(5)

    S_LDS_64            R4, RZ, 0x2b68, CTRL_WR(2, 2)       ; sync_va (bar 2)
    S_IMAD_WIDE_U32_I   R6, R57, 16, R4, CTRL_WAIT(4, 1)    ; wait bar 2!
    S_IMAD_WIDE_U32_I   R4, R55, 16, R4, CTRL_ALU(6)

.gdnd_f1_spin:
    Q23_LDG_E_128_STRONG_GPU R8,  R4, 0, CTRL_WR(2, 1)
    Q23_LDG_E_128_STRONG_GPU R12, R6, 0, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMIN_U32_R        R8,  R8,  R9,  CTRL_ALU(6)
    S_IMIN_U32_R        R10, R10, R11, CTRL_ALU(6)
    S_IMIN_U32_R        R8,  R8,  R10, CTRL_ALU(6)
    S_IMIN_U32_R        R8,  R8,  R12, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R8, R59, CTRL_YLD(13)
    S_BRA               .gdnd_s1c_f1ok, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .gdnd_f1_spin, PRED_PT, CTRL_ALU(5)

.gdnd_s1c_f1ok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(3, 6)                     ; wait S[4][4] (bars 0+1) + sync!

    ; 1C-4: Warps w < B load Q/K_post -> SMEM + Kahan gates
    S_ISETP_U32_R       CMP_GE, P0, R53, R58, CTRL_YLD(13)
    S_BRA               .gdnd_s1c_done, PRED_P0, CTRL_ALU(5)

    S_LDS_64            R4, RZ, 0x2b60, CTRL_WR(0, 1)       ; qk_buf_va (bar 0)
    S_IMAD_I            R0, R57, 8, R53, CTRL_ALU(6)
    S_SHL_I             R0, R0,  7, CTRL_ALU(6)
    S_IMAD_I            R0, R54, 4, R0,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0,  4, R4,  CTRL_WAIT(1, 6)
    Q23_LDG_E_128_STRONG_GPU R8,  R4, 0,     CTRL_WR(0, 1)
    Q23_LDG_E_128_STRONG_GPU R12, R4, 32768, CTRL_WR(1, 2)

    S_SHL_I             R1, R53, 9,  CTRL_ALU(6)
    S_IMAD_I            R1, R54, 16, R1, CTRL_ALU(6)
    S_STS_128           R1, 0x0000, R8,  CTRL_RD_WAIT(5, 1, 1)
    S_STS_128           R1, 0x1000, R12, CTRL_RD_WAIT(5, 2, 2)
    S_NOP               CTRL_WAIT(32, 1)

    S_ISETP_U32_I       CMP_NE, P1, R54, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s1c_done, PRED_P1, CTRL_ALU(5)

    S_LDS_64            R4, RZ, 0x2b68, CTRL_WR(0, 1)       ; sync_va (bar 0)
    S_LDS_64            R6, RZ, 0x2b30, CTRL_WR(0, 1)       ; acoef_va (bar 0)
    S_LDS_64            R8, RZ, 0x2b38, CTRL_WR(0, 1)       ; dt_va (bar 0)
    S_IMAD_I            R0, R55, 8,  R53, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0,  16, R4,  CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R6, R55, 4,  R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R55, 4,  R8,  CTRL_ALU(6)

    Q23_LDG_E_128_STRONG_GPU R16, R4, 0x0400, CTRL_WR(0, 1)
    Q23_LDG_E_128_STRONG_GPU R20, R4, 0x1000, CTRL_WR(1, 1)
    S_LDG_E             R24, R6, 0, CTRL_WR(4, 1)
    S_LDG_E             R25, R8, 0, CTRL_WR(4, 2)

    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_WAIT(16, 6)

    Q23_KAHAN_GATES     R16, R20, R24, R25, R12, R26, R27, R0, R1, R2, R3
    S_SHL_I             R0, R53, 2, CTRL_ALU(6)
    S_STS               R0, 0x2800, R26, CTRL_RD(5, 1)
    S_STS               R0, 0x2820, R27, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

    S_ISETP_U32_I       CMP_EQ, P2, R60, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s1c_done, PRED_P2, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P2, R56, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s1c_done, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)              ; shared state_va
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_LDS_64            R6, RZ, 0x2b78, CTRL_WR(1, 5)       ; gb_log_va (bar 1; R5 >=6c!)
    S_LDG_E             R8, R4, 36, CTRL_WR(0, 2)           ; curr_slot (bar 0)
    S_LOP3_I            R8, R8, 1, LOP3_AND, CTRL_WAIT(3, 6) ; wait bar 0 + bar 1!
    S_IMAD_I            R9, R8,  384, RZ,  CTRL_ALU(6)
    S_IMAD_I            R9, R53, 48,  R9,  CTRL_ALU(6)
    S_IADD3_R           R9, R9,  R55, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R9,  4,   R6,  CTRL_ALU(6)
    S_STG_E             R6, 0,  R26, CTRL_RD(5, 1)
    S_STG_E             R6, 96, R27, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdnd_s1c_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; STAGE 2: Unified Delta128 Recurrence (S[4][4] hot in R32..R47!)
    ; ========================================================================
    S_ISETP_U32_I       CMP_EQ, P2, R54, 0, CTRL_ALU(1)
    S_MOV_I             R14, 1, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(1)
    S_MOV_R             R17, R58, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P0, R60, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s2_lp, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R4, 0x170, CTRL_ALU(1)              ; shared state_va
    S_MOV_C0            R5, 0x174, CTRL_ALU(6)
    S_LDG_E_64          R10, R4, 32, CTRL_WR(0, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_WAIT_YLD(1, 13)
    S_BRA               .gdnd_s2_lp, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R14, 0,   CTRL_ALU(1)
    S_MOV_R             R17, R10, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R11, R11, 1, LOP3_XOR, CTRL_ALU(1)

    S_LDS_64            R4, RZ, 0x2b70, CTRL_WR(0, 1)       ; kv_post_va (bar 0)
    S_LDS_64            R8, RZ, 0x2b78, CTRL_WR(0, 4)       ; gb_log_va  (bar 0)

    S_SHL_I             R15, R11, 15, CTRL_ALU(6)
    S_IMAD_I            R16, R57, 128, R15, CTRL_ALU(1)
    S_IADD3_I           R20, R15, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R54, 4,   R16, CTRL_ALU(1)
    S_IMAD_I            R21, R55, 128, R20, CTRL_ALU(6)
    S_IMAD_I            R21, R56, 32,  R21, CTRL_ALU(6)
    S_IMAD_I            R21, R53, 4,   R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R21, 4,   R4,  CTRL_WAIT(1, 1) ; wait bar 0
    S_IMAD_WIDE_U32_I   R4,  R16, 4,   R4,  CTRL_ALU(1)
    S_IMAD_I            R22, R11, 384, R55, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R22, 4,   R8,  CTRL_ALU(6)

.gdnd_s2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R13, R17, CTRL_YLD(13)
    S_BRA               .gdnd_s2_ph_end, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_EQ, P4, R14, 1, CTRL_YLD(13)
    S_BRA               .gdnd_s2_ld_smem, PRED_P4, CTRL_ALU(5)

    S_LDG_E_128         R24, R4, 0,  CTRL_WR(1, 1)
    S_LDG_E_128         R28, R6, 0,  CTRL_WR(2, 1)
    S_LDG_E             R18, R8, 0,  CTRL_WR(3, 1)
    S_LDG_E             R19, R8, 96, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(14, 1)
    S_IMAD_WIDE_U32_I   R4, R61, 16384, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R61, 16384, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R61, 192,   R8, CTRL_ALU(1)
    S_BRA               .gdnd_s2_step, PRED_PT, CTRL_ALU(5)

.gdnd_s2_ld_smem:
    S_SHL_I             R10, R13, 9,  CTRL_ALU(1)
    S_SHL_I             R11, R13, 7,  CTRL_ALU(1)
    S_SHL_I             R12, R13, 2,  CTRL_ALU(6)
    S_IMAD_I            R10, R54, 16, R10, CTRL_ALU(1)
    S_IMAD_I            R11, R53, 16, R11, CTRL_ALU(6)
    S_LDS_128           R24, R10, 0x1000, CTRL_WR(1, 1)
    S_LDS_128           R28, R11, 0x2000, CTRL_WR(2, 1)
    S_LDS               R18, R12, 0x2800, CTRL_WR(3, 1)
    S_LDS               R19, R12, 0x2820, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(14, 1)

.gdnd_s2_step:
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_ALU(1)
    %assign _gdndsr 32
    %rep 15
        S_FMUL_R        _gdndsr, _gdndsr, R18, CTRL_ALU(1)
        %assign _gdndsr (_gdndsr + 1)
    %endrep
    S_FMUL_R            R47, R47, R18, CTRL_ALU(4)

.gdnd_s2_dot:
    S_FMUL_R            R0,  R32, R24, CTRL_ALU(1)
    S_FMUL_R            R2,  R36, R24, CTRL_ALU(1)
    S_FMUL_R            R20, R40, R24, CTRL_ALU(1)
    S_FMUL_R            R48, R44, R24, CTRL_ALU(1)
    S_FMUL_R            R1,  R35, R27, CTRL_ALU(1)
    S_FMUL_R            R3,  R39, R27, CTRL_ALU(1)
    S_FMUL_R            R21, R43, R27, CTRL_ALU(1)
    S_FMUL_R            R49, R47, R27, CTRL_ALU(1)
    S_FFMA_R            R0,  R33, R25, R0,  CTRL_ALU(1)
    S_FFMA_R            R2,  R37, R25, R2,  CTRL_ALU(1)
    S_FFMA_R            R20, R41, R25, R20, CTRL_ALU(1)
    S_FFMA_R            R48, R45, R25, R48, CTRL_ALU(1)
    S_FFMA_R            R1,  R34, R26, R1,  CTRL_ALU(1)
    S_FFMA_R            R3,  R38, R26, R3,  CTRL_ALU(1)
    S_FFMA_R            R21, R42, R26, R21, CTRL_ALU(1)
    S_FFMA_R            R49, R46, R26, R49, CTRL_ALU(6)

    S_FADD_R            R0, R0,  R1,  CTRL_ALU(1)
    S_FADD_R            R1, R2,  R3,  CTRL_ALU(1)
    S_FADD_R            R2, R20, R21, CTRL_ALU(1)
    S_FADD_R            R3, R48, R49, CTRL_ALU(6)

    %assign _gdndws 16
    %rep 5
        S_SHFL_BFLY     R15, R0, _gdndws, CTRL_WR(0, 1)
        S_SHFL_BFLY     R16, R1, _gdndws, CTRL_WR(1, 1)
        S_SHFL_BFLY     R22, R2, _gdndws, CTRL_WR(2, 1)
        S_SHFL_BFLY     R23, R3, _gdndws, CTRL_WR(3, 2)
        S_FADD_R        R0, R0, R15, CTRL_WAIT(1, 1)
        S_FADD_R        R1, R1, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R2, R2, R22, CTRL_WAIT(4, 1)
        S_FADD_R        R3, R3, R23, CTRL_WAIT(8, 6)
        %assign _gdndws (_gdndws >> 1)
    %endrep

    S_BRA               .gdnd_s2_st_y, PRED_P5, CTRL_ALU(5)

    S_FSUB_R            R0, R28, R0, CTRL_ALU(1)
    S_FSUB_R            R1, R29, R1, CTRL_ALU(1)
    S_FSUB_R            R2, R30, R2, CTRL_ALU(1)
    S_FSUB_R            R3, R31, R3, CTRL_ALU(6)
    S_FMUL_R            R0, R0, R19, CTRL_ALU(1)
    S_FMUL_R            R1, R1, R19, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R19, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R19, CTRL_ALU(6)

    S_MOV_R             R15, R0, CTRL_ALU(1)
    S_MOV_R             R16, R1, CTRL_ALU(1)
    S_MOV_R             R23, R2, CTRL_ALU(1)
    S_MOV_R             R22, R3, CTRL_ALU(6)

    S_FFMA_R            R32, R15, R24, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R0,  R25, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R15, R26, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R0,  R27, R35, CTRL_ALU(1)
    S_FFMA_R            R36, R1,  R24, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R16, R25, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R1,  R26, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R16, R27, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R23, R24, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R2,  R25, R41, CTRL_ALU(1)
    S_FFMA_R            R42, R23, R26, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R2,  R27, R43, CTRL_ALU(1)
    S_FFMA_R            R44, R3,  R24, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R22, R25, R45, CTRL_ALU(1)
    S_FFMA_R            R46, R3,  R26, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R22, R27, R47, CTRL_ALU(6)

    S_BRA               .gdnd_s2_nxt, PRED_NP4, CTRL_ALU(5)

    S_LDS_128           R24, R10, 0x0000, CTRL_WR(1, 2)
    S_ISETP_U32_I       CMP_EQ, P5, RZ, 0, CTRL_WAIT_YLD(2, 13)
    S_BRA               .gdnd_s2_dot, PRED_PT, CTRL_ALU(5)

.gdnd_s2_st_y:
    S_STS_128           R11, 0x2400, R0, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.gdnd_s2_nxt:
    S_IADD3_I           R13, R13, 1, RZ, CTRL_ALU(6)
    S_BRA               .gdnd_s2_lp, PRED_PT, CTRL_ALU(5)

.gdnd_s2_ph_end:
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_ALU(1)
    S_LOP3_R            R0, R14, R60, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s3_start, PRED_P1, CTRL_ALU(5)
    S_STG_E_128         R50, 0,    R32, CTRL_RD(5, 1)
    S_STG_E_128         R50, 512,  R36, CTRL_RD(5, 1)
    S_STG_E_128         R50, 1024, R40, CTRL_RD(5, 1)
    S_STG_E_128         R50, 1536, R44, CTRL_RD(5, 2)
    S_BRA               .gdnd_s3_start, PRED_NP0, CTRL_ALU(5)
    S_MOV_I             R14, 1,   CTRL_WAIT(32, 1)
    S_MOV_I             R13, 0,   CTRL_ALU(1)
    S_MOV_R             R17, R58, CTRL_ALU(6)
    S_BRA               .gdnd_s2_lp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; STAGE 3: Overlapped RMSNorm(128) * SiLU(z) -> FP16 out_f16
    ; ========================================================================
.gdnd_s3_start:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_ISETP_U32_R       CMP_GE, P3, R53, R58, CTRL_YLD(13)
    S_BRA               .gdnd_s3_sig, PRED_P3, CTRL_ALU(5)

    S_SHL_I             R0, R53, 7, CTRL_ALU(6)
    S_IMAD_I            R0, R54, 4, R0, CTRL_ALU(6)
    S_LDS               R20, R0, 0x2400, CTRL_WR(0, 4)
    S_FMUL_R            R21, R20, R20, CTRL_WAIT(1, 6)
    Q23_WARP_SUM_F32    R21, R22, 0

    S_ISETP_U32_I       CMP_NE, P0, R54, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s3_sig, PRED_P0, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x2b68, CTRL_WR(0, 1)       ; sync_va (bar 0)
    S_IMAD_I            R0, R55, 8, R53, CTRL_ALU(6)
    S_IMAD_I            R0, R0,  4, R56, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0,  4, R4,  CTRL_WAIT(1, 6)
    S_STG_E             R4, 0x1C00, R21, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdnd_s3_sig:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q23_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_IADD3_I           R59, R59, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s3_ovl, PRED_P0, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x2b68, CTRL_WR(0, 1)       ; sync_va (bar 0)
    S_IMAD_I            R6, R55, 4, R56, CTRL_ALU(6)
    S_IADD3_I           R6, R6, 128, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R6, 4, R4, CTRL_WAIT(1, 6)
    Q23_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    Q23_STG_E_STRONG_GPU R4, R59, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdnd_s3_ovl:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    S_BRA               .gdnd_s3_wait, PRED_P3, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x2b10, CTRL_WR(0, 1)       ; z_f32_va (bar 0)
    S_LDS_64            R6, RZ, 0x2b40, CTRL_WR(0, 1)       ; ssm_norm_va (bar 0)
    S_IMAD_I            R24, R53, 3072, RZ, CTRL_ALU(1)
    S_IMAD_I            R25, R55, 128,  RZ, CTRL_ALU(1)
    S_IMAD_I            R26, R56, 32,   R54, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R25,  RZ, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R26,  RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R24, 4, R4, CTRL_WAIT(1, 1)     ; wait bar 0!
    S_IMAD_WIDE_U32_I   R6, R26, 4, R6, CTRL_ALU(6)
    S_LDG_E             R21, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_NC          R22, R6, 0, CTRL_WR(1, 2)           ; bar 1 LIVE!

    S_FMUL_I            R23, R21, F32_NEG_LOG2E, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_EX2, R23, R23, CTRL_WR(2, 4)
    S_FADD_I            R23, R23, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R23, R23, CTRL_WR(2, 4)
    S_FMUL_R            R21, R21, R23, CTRL_WAIT(4, 6)

.gdnd_s3_wait:
    ; tid == 0 spins on flag2 (bar 1 ssm_norm STILL LIVE -> use bar 3!)
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .gdnd_s3_f2ok, PRED_P0, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x2b68, CTRL_WR(3, 2)       ; sync_va (bar 3!)
    S_IMAD_WIDE_U32_I   R4, R55, 16, R4, CTRL_WAIT(8, 6)

.gdnd_f2_spin:
    Q23_LDG_E_128_STRONG_GPU R8, R4, 0x200, CTRL_WR(3, 2)
    S_NOP               CTRL_WAIT(8, 1)
    S_IMIN_U32_R        R8,  R8,  R9,  CTRL_ALU(6)
    S_IMIN_U32_R        R10, R10, R11, CTRL_ALU(6)
    S_IMIN_U32_R        R8,  R8,  R10, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R8, R59, CTRL_YLD(13)
    S_BRA               .gdnd_s3_f2ok, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .gdnd_f2_spin, PRED_PT, CTRL_ALU(5)

.gdnd_s3_f2ok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_LDS_64            R4, RZ, 0x2b68, CTRL_WR(0, 1)       ; sync_va (bar 0; bar 1 LIVE!)
    S_IMAD_I            R0, R55, 8, R53, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0, 16, R4,  CTRL_WAIT(1, 6)
    Q23_LDG_E_128_STRONG_GPU R0, R4, 0x1C00, CTRL_WR(0, 2)

    S_FADD_R            R0, R0, R1, CTRL_WAIT(1, 1)
    S_FADD_R            R2, R2, R3, CTRL_ALU(6)
    S_FADD_R            R0, R0, R2, CTRL_ALU(6)
    S_FMUL_I            R0, R0, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R0, R0, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)

    S_FMUL_R            R20, R20, R0,  CTRL_WAIT(3, 6)      ; wait rms(0) + ssm_norm(1)
    S_FMUL_R            R20, R20, R22, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R21, CTRL_ALU(6)
    S_F2F_F16_F32       R20, R20, CTRL_WR(0, 1)             ; bar 0 LIVE!

    S_LDS_64            R4, RZ, 0x2b00, CTRL_WR(2, 2)       ; out_f16_va (bar 2!)
    S_IMAD_WIDE_U32_I   R4, R24, 2, R4, CTRL_WAIT(4, 6)     ; wait bar 2!
    S_STG_E_U16         R4, 0, R20, CTRL_RD_WAIT(5, 1, 2)   ; wait F2F (bar 0)!
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
