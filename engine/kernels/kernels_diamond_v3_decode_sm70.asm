; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_diamond_v3_decode_sm70.asm - Diamond v3 Fused B<=8 Decode SM70 Suite
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100: Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; Strictly tail-appended companion to kernels_diamond_v3_sm70.asm (100%
; DV3D_-prefixed local macros; reuses verified DV3_I3_TILE_BYTES=3200,
; DV3_I3G128_UNPACK_TO_R32 non-FTZ exact offset-binary magic-bias unpack,
; DF_HMMA_RC4, DF_CALC_SLOT, DF_BN8_RD32_SETUP_16W, and DF_BN8_16W_KRED_EPILOGUE).
;
; Three appended B<=8 decode & DFlash2 verify QT_I3G128_RD32 kernels (+0 B VRAM):
;   1. k_gemv_bn8_ffn_swiglu_i3g128_sm70
;        grid=(M/16, 1, 1), blk=256 (8w), regs=64 (MaxR=R59), smem=0x2400 (4 CTAs/SM)
;        Drop-in cbuf0 ABI (0x160..0x1a4) to k_gemv_bn8_ffn_swiglu_vfp6_sm70.
;        Zero-hole Split-Lane BM=16 (gate+up+exact FP32 SwiGLU -> FP16),
;        100% sector-coalesced (lo2 128B, hi1 64B, scale 32B per weight half),
;        true 1-SB-ahead X + W double-buffering.
;   2. k_gemv_bn8_i3g128_bm32_multi_sm70
;        grid=(M_tot/32, 1, 1), blk=256 (8w), regs=64 (MaxR=R59), smem=0x2400 (4 CTAs/SM)
;        Drop-in cbuf0 ABI (0x160..0x1c4) to k_gemv_bn8_vfp6_bm32_multi_sm70.
;        1/2/3-way CTA-fused BM=32 decode GEMV (GDN QKV+gate & Full-Attn Q+K+V),
;        out_flag=0 (F32) / 1 (F32 add) / 2 (F16), bit-exact vs 8w single GEMV.
;   3. k_gemv_bn8_i3g128_16w_sm70
;        grid=(M/32, 1, 1), blk=512 (16w), regs=64 (MaxR=R59), smem=0x4800 (2 CTAs/SM)
;        Drop-in cbuf0 ABI (0x160..0x198) to k_gemv_bn8_i8g64_16w_sm70.
;        16-warp BM=32 K_STEP=512 (2 SBs/iter -> 32 warps/SM on 160-CTA M=5120),
;        requires K % 512 == 0 and split_k == 1, out_flag=0/1/2.
; ============================================================================

global k_gemv_bn8_ffn_swiglu_i3g128_sm70
global k_gemv_bn8_i3g128_bm32_multi_sm70
global k_gemv_bn8_i3g128_16w_sm70

; ============================================================================
; Shared rolling QT_I3G128_RD32 pointer setup & magic-bias constant load
;   Inputs:  R40:41 = tile_base (64-bit VA), %1 = slot (0..31), %2 = sub (0..7)
;   Outputs: R40:41 = lo2_ptr, R12:13 = hi1_ptr, R44:45 = sc_ptr,
;            R24 = +1024.0h x2, R31 = -1028.0h x2
;   Clobbers: R25, R26, R27, R29
; ============================================================================
%macro DV3D_I3G128_INIT_PTRS 2
    S_SHF_R_U32_I       R29, %2, 2, CTRL_ALU(1)                     ; grp = sub >> 2 (g=128)
    S_SHF_R_U32_2R      R25, RZ, 29, %1, CTRL_ALU(1)                ; slot * 8 (lo2)
    S_SHF_R_U32_2R      R26, RZ, 30, %1, CTRL_ALU(1)                ; slot * 4 (hi1)
    S_SHF_R_U32_2R      R27, RZ, 31, %1, CTRL_ALU(5)                ; slot * 2 (sc)
    S_IMAD_I            R25, %2, 384, R25, CTRL_ALU(1)              ; sub*384 + slot*8
    S_IMAD_I            R26, %2, 384, R26, CTRL_ALU(1)              ; sub*384 + slot*4
    S_IMAD_I            R27, R29, 64, R27, CTRL_ALU(6)              ; grp*64  + slot*2
    S_IADD3_I           R26, R26, 256,  RZ, CTRL_ALU(1)             ; +256 (hi1 plane)
    S_IADD3_I           R27, R27, 3072, RZ, CTRL_ALU(6)             ; +3072 (scales)
    S_IMAD_WIDE_U32_I   R12, R26, 1, R40, CTRL_ALU(1)               ; hi1_ptr (R12:13)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)               ; sc_ptr  (R44:45)
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)               ; lo2_ptr (R40:41)
    S_MOV_I             R24, DV3_F16X2_1024, CTRL_ALU(1)
    S_MOV_I             R31, DV3_F16X2_NEG_1028, CTRL_ALU(6)
%endmacro

; ============================================================================
; Shared true 1-SB-ahead double-buffered X + W QT_I3G128_RD32 HMMA.884 K-loop
;   Args: %1 = label prefix, %2 = w_stride (bytes), %3 = x_stride (bytes),
;         %4 = smem_toggle (0x1000 for 8w, 0x2000 for 16w)
;   Live-in: R0..R7=0, R40:41=lo2_ptr, R12:13=hi1_ptr, R44:45=sc_ptr,
;            R42:43=x_ptr, R48=s_x_st, R49=s_x_ld, R53=0, R54=n_iter, R55=1,
;            R24=+1024.0hx2, R31=-1028.0hx2, P0=(tok<B)
;   Max register: R59 (R56..R59 hold prefetched X).
; ============================================================================
%macro DV3D_I3G128_DB_KLOOP 4
    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .%1_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch iter-0 W (bar 3) + iter-0 X (bar 4 -> R56..R59)
    S_LDG_E_64_EF       R8,  R40, 0, CTRL_WR(3, 1)                  ; R8:9 = next lo2
    S_LDG_E_EF          R10, R12, 0, CTRL_WR(3, 1)                  ; R10  = next hi1
    S_LDG_E_U16_EF      R30, R44, 0, CTRL_WR(3, 1)                  ; R30  = next scale
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 2), PRED_P0         ; X[iter 0]

.%1_klp:
    ; 1. Wait X (bar 4), zero OOB under !P0, STS.128 -> SMEM[R48], advance x_ptr, BAR.SYNC
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R59, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R56, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, %3, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, %4, LOP3_XOR, CTRL_ALU(1)

    ; 2. LDS X chunk 0, wait W (bar 3), snapshot cur W, prefetch NEXT iter W + X
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)               ; cur lo2_lo
    S_MOV_R             R37, R9,  CTRL_ALU(1)                       ; cur lo2_hi
    S_MOV_R             R38, R10, CTRL_ALU(1)                       ; cur hi1
    S_PRMT_I            R29, R30, 0x1010, RZ, CTRL_ALU(1)           ; cur S_h2
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R53, R54, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R40, R55, %2, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R55, %2, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, %2, R44, CTRL_YLD(10)             ; P6=14c, P1=13c before LDG
    S_LDG_E_64_EF       R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R10, R12, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R30, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 1), PRED_P1

    ; 3. Four 8-weight chunks overlapped with next-iter W + X HBM2/L2 loads
    S_LOP3_I            R46, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R46, 0, CTRL_WR(2, 1)
    DV3_I3G128_UNPACK_TO_R32 R36, R38, 0, R29, R24, R31, R25, R26, R27, R28, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R47, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R47, 0, CTRL_WR_WAIT(0, 2, 1)
    DV3_I3G128_UNPACK_TO_R32 R36, R38, 1, R29, R24, R31, R25, R26, R27, R28, 0
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R46, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R46, 0, CTRL_WR_WAIT(2, 2, 1)
    DV3_I3G128_UNPACK_TO_R32 R37, R38, 2, R29, R24, R31, R25, R26, R27, R28, 0
    DF_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_LOP3_I            R49, R49, %4, LOP3_XOR, CTRL_ALU(1)
    DV3_I3G128_UNPACK_TO_R32 R37, R38, 3, R29, R24, R31, R25, R26, R27, R28, 2
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .%1_klp, PRED_P6, CTRL_WAIT(2, 5)
%endmacro

; ============================================================================
; 1. k_gemv_bn8_ffn_swiglu_i3g128_sm70 (Split-Lane BM=16 Fused FFN SwiGLU)
;    cbuf0 ABI (matches k_gemv_bn8_ffn_swiglu_vfp6_sm70):
;      0x160 u64 out_f16_va   0x168 u64 w0_va        0x170 u64 x_f16_va
;      0x178 u64 state_va     0x180 u32 M            0x184 u32 K (mult of 256)
;      0x188 u32 swap_gu      0x198 u32 B_imm        0x1a0 u64 w1_va
;    grid=(M/16, 1, 1), blk=256 (8w), regs=64 (MaxR=R59), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_ffn_swiglu_i3g128_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)              ; tile_id (0..M/16-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)
    %assign _dv3dz 0
    %rep 8
        S_MOV_I         _dv3dz, DF_F32_ZERO, CTRL_ALU(1)
        %assign _dv3dz (_dv3dz + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 256)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 28, R8, CTRL_WAIT(23, 6)           ; tile_id*16 (wait S2R 0..2 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)           ; tile_id*16 >= M?
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)            ; B == 0? (P3 -> EXIT >= 14c)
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
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)             ; P5 = (lane & 8) == 0 -> w0
    S_SHF_R_U32_I       R24, R24, 1,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(1)               ; half << 4
    S_IMAD_R            R16, R23, R54, RZ, CTRL_ALU(4)              ; bm * n_sb
    S_LOP3_R            R28, R21, R24, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R28, R28, R22, LOP3_OR, CTRL_ALU(1)         ; src_slot (0..15 or 16..31)

    ; Select tile_base = (P5 ? w0_va : w1_va) + (bm * n_sb) * 3200
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)                     ; w0_va
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                     ; w1_va
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(6)
    S_SEL_R             R40, R20, R22, P5, CTRL_ALU(1)
    S_SEL_R             R41, R21, R23, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, DV3_I3_TILE_BYTES, R40, CTRL_ALU(6)

    DV3D_I3G128_INIT_PTRS R28, R17
    DV3D_I3G128_DB_KLOOP  fsi3, DV3_I3_TILE_BYTES, 512, 0x1000

.fsi3_ep:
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

    ; Exchange w1 (lanes 16..31) -> R32 of lanes 0..15 via SHFL.BFLY 16 (all 32 lanes active)
    S_SHFL_BFLY         R32, R30, 16, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P4, R22, 0, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R33, R32, R30, P4, CTRL_ALU(1)              ; gate
    S_SEL_R             R34, R30, R32, P4, CTRL_ALU(6)              ; up

    ; Exact FP32 SiLU(gate) * up -> FP16 (matches k_gemv_bn8_ffn_swiglu_vfp6_sm70)
    S_FMUL_I            R31, R33, DF_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(0, 4)
    S_FADD_I            R31, R31, DF_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(0, 4)
    S_FMUL_R            R33, R33, R31, CTRL_WAIT(1, 6)
    S_FMUL_R            R33, R33, R34, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R33, CTRL_WR(3, 4)

    ; Coalesced 32B store by lanes 0..15 guarded by (lane < 16) && (out_row < M)
    S_IMAD_I            R26, R8, 16, R58, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P2, R58, 16, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P2, R26, R21, CTRL_ALU(1), PRED_P2
    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_YLD(12)              ; P2 >= 19c before STG
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256

; ============================================================================
; 2. k_gemv_bn8_i3g128_bm32_multi_sm70 (1/2/3-Way Fused BM=32 Decode GEMV)
;    cbuf0 ABI (matches k_gemv_bn8_vfp6_bm32_multi_sm70):
;      0x160 u64 Y0_va        0x168 u64 W0_va        0x170 u64 x_f16_va
;      0x178 u64 state_va     0x180 u32 M_total      0x184 u32 K (mult of 256)
;      0x188 u32 ldY0 (0->M)  0x18c u32 out_flag     0x190 u32 bm_split1 (0=1-way)
;      0x194 u32 bm_split2    0x198 u32 B_imm
;      0x1a0 u64 W1_va        0x1a8 u64 Y1_va        0x1b0 u32 ldY1   0x1b4 u32 ldY2
;      0x1b8 u64 W2_va        0x1c0 u64 Y2_va
;    grid=(M_total/32, 1, 1), blk=256 (8w), regs=64 (MaxR=R59), smem=0x2400
; ============================================================================
align 256
k_gemv_bn8_i3g128_bm32_multi_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)              ; bm_glob (0..M_total/32-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)
    %assign _dv3dz 0
    %rep 8
        S_MOV_I         _dv3dz, DF_F32_ZERO, CTRL_ALU(1)
        %assign _dv3dz (_dv3dz + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 256)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M_total
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 27, R8, CTRL_WAIT(23, 6)           ; bm_glob*32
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

    ; X pointers & 0-bank-conflict SMEM addresses (preserves R26 = local_bm)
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

    ; Weight tile base + contiguous 32-lane RD32 INT3 g=128 pointers
    S_IMAD_R            R16, R26, R54, RZ, CTRL_ALU(6)              ; local_bm * n_sb
    S_IMAD_WIDE_U32_I   R40, R16, DV3_I3_TILE_BYTES, R40, CTRL_ALU(6)
    DF_CALC_SLOT        R28, R58, R25, R26, R27
    DV3D_I3G128_INIT_PTRS R28, R17
    DV3D_I3G128_DB_KLOOP  i3m, DV3_I3_TILE_BYTES, 512, 0x1000

.i3m_ep:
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

    ; Coalesced 32-lane store (128 B F32 or 64 B F16 per warp)
    S_IMAD_I            R26, R26, 32, R58, CTRL_ALU(6)              ; row = local_bm*32 + lane
    S_IMAD_R            R31, R10, R25, R26, CTRL_ALU(6)             ; b * ldY_cur + row
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .i3m_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.i3m_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DF_PAD_256

; ============================================================================
; 3. k_gemv_bn8_i3g128_16w_sm70 (16-Warp 512-Thr BM=32 K_STEP=512 INT3 g=128)
;    On M=5120 (ffn_down K=8704 = 17*512): grid=(160,1,1) = 2 CTAs/SM = 32w/SM!
;    Warps 0..7 process even SB (2*t), warps 8..15 process odd SB (2*t+1),
;    stride = 2 * 3200 = 6400 B/iter, x_stride = 1024 B/iter, toggle = 0x2000.
;    cbuf0 ABI (matches k_gemv_bn8_i8g64_16w_sm70):
;      0x160 u64 out_va       0x168 u64 w_va         0x170 u64 x_f16_va
;      0x178 u64 state_va     0x180 u32 M            0x184 u32 K (mult of 512)
;      0x188 u32 out_stride   0x18c u32 out_flag     0x198 u32 B_imm
;    grid=(M/32, 1, 1), blk=512 (16w), regs=64 (MaxR=R59), smem=0x4800
; ============================================================================
align 256
k_gemv_bn8_i3g128_16w_sm70:
    DF_BN8_RD32_SETUP_16W i3g128_16w, DV3_I3_TILE_BYTES
    DF_CALC_SLOT          R28, R58, R25, R26, R27
    DV3D_I3G128_INIT_PTRS R28, R17
    DV3D_I3G128_DB_KLOOP  i3g128_16w, (DV3_I3_TILE_BYTES * 2), 1024, 0x2000

.i3g128_16w_ep:
    DF_BN8_16W_KRED_EPILOGUE i3g128_16w
