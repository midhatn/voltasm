; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_diamond_v3_sm70.asm - Diamond v3 INT3 g=128 & INT4 g=64 SM70 Suite
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100: Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; Clean-room hybrid companion to V100-FP6 (E2M3 g=64) & I8G64 RD32 tiles:
;
;   QT_I3G128_RD32 (qtype=124) — 3,200 B per [32 rows x 256 K] = 3.125 bpw:
;     * 128B-aligned (3200 = 25 * 128), exact half of V100-FP6's 6,400 B tile!
;     * 8 sub-tiles (sub = warp_id in 0..7, 384 B each = 3 * 128B sectors):
;         - [sub*384 + 0   .. +255]: lo2[32 slots][8 B] (2 x u32, LDG.E.64)
;             lo2_lo (w0..w15), lo2_hi (w16..w31):
;             low 16b  = 8 even 2-bit codes (q & 3) at bits [2*k+1 : 2*k]
;             high 16b = 8 odd  2-bit codes (q & 3) at bits [16+2*k+1 : 16+2*k]
;         - [sub*384 + 256 .. +383]: hi1[32 slots][4 B] (1 x u32, LDG.E)
;             low 16b  = 16 even MSB bits ((q >> 2) & 1) at bit p (0..15)
;             high 16b = 16 odd  MSB bits ((q >> 2) & 1) at bit 16+p (0..15)
;     * [3072 .. 3199]: scales[2 groups][32 slots] IEEE-754 FP16 (u16, g=128)
;         grp = sub >> 2 (0 for K=0..127, 1 for K=128..255).
;     * Zero-XU exact offset-binary magic-bias unpack (q in [0..7] -> q - 4):
;         (0x6400 | q) + (-1028.0h = 0xE404) -> exact FP16(q - 4) in [-4..+3]
;         non-FTZ HMUL2 by S_h2 -> exact IEEE FP16 (preserves subnormals!).
;
;   QT_I4G64_RD32 (qtype=125) — 4,352 B per [32 rows x 256 K] = 4.250 bpw:
;     * 256B-aligned (4352 = 17 * 256), matches 675.4 MB token_embd footprint.
;     * 8 sub-tiles (sub in 0..7, 512 B each):
;         - [sub*512 + slot*16 + chunk*4]: q4 u32 (8 weights per chunk 0..3):
;             low 16b  = 4 even nibbles w0,w2,w4,w6 at bits [4*k+3 : 4*k]
;             high 16b = 4 odd  nibbles w1,w3,w5,w7 at bits [16+4*k+3 : 16+4*k]
;     * [4096 .. 4351]: scales[4 groups][32 slots] IEEE-754 FP16 (u16, g=64).
;     * Zero-XU exact offset-binary unpack: (0x6400 | q) + (-1032.0h = 0xE408).
;
; Five appended kernels (0 edits to existing 174 kernels):
;   1. k_dq_i3g128_f16_sm70            grid=(M/32, n_sb, 1),     blk=256, regs=64, smem=0x4000
;   2. k_gemv_bn8_hmma_i3g128_sm70     grid=(M_eff/32, sk, 1),   blk=256, regs=64, smem=0x2400
;   3. k_gemv_bn16_hmma_i3g128_sm70    grid=(M_eff/32, sk, 1),   blk=256, regs=64, smem=0x4000
;   4. k_gemv_bn32_hmma_i3g128_sm70    grid=(M_eff/32, sk, 1),   blk=256, regs=80, smem=0x4000
;   5. k_embed_i4g64_batch_q38         grid=(5, B, 1),           blk=128, regs=48, smem=0x400
; ============================================================================

%define DV3_I3_TILE_BYTES       3200
%define DV3_I4_TILE_BYTES       4352
%define DV3_F16X2_1024          0x64006400      ; {+1024.0h, +1024.0h}
%define DV3_F16X2_NEG_1028      0xe404e404      ; {-1028.0h, -1028.0h} -> q - 4
%define DV3_F16X2_NEG_1032      0xe408e408      ; {-1032.0h, -1032.0h} -> q - 8

global k_dq_i3g128_f16_sm70
global k_gemv_bn8_hmma_i3g128_sm70
global k_gemv_bn16_hmma_i3g128_sm70
global k_gemv_bn32_hmma_i3g128_sm70
global k_embed_i4g64_batch_q38

; ============================================================================
; Zero-XU INT3 g=128 Unpack Macro: 8 weights -> R32..R35 (4 x FP16x2, >= 9c!)
;   Args:
;     %1  lo2_reg        (lo2_lo for chunk 0/1, lo2_hi for chunk 2/3)
;     %2  hi1_reg        (32-bit MSB plane for all 32 weights in sub-tile)
;     %3  chunk          (compile-time 0, 1, 2, or 3)
;     %4  sc_h2_reg      (FP16x2 broadcast of IEEE FP16 group scale)
;     %5  bias_reg       (0x64006400 = +1024.0h)
;     %6  neg_bias_reg   (0xe404e404 = -1028.0h)
;     %7..%10 t0..t3     (4 distinct scratch regs, disjoint from %1..%6, R32..R35)
;     %11 wait_r32_mask  (scoreboard barrier mask waited before writing R32..R35)
;   All SM70 RAW latencies exact: SHF->LOP3 >= 4c, LOP3->HADD2 = 6c,
;   HADD2->HMUL2 = 9c, HMUL2->consumer >= 9c. Zero XU, zero LUT, non-FTZ HMUL2.
; ============================================================================
%macro DV3_I3G128_UNPACK_TO_R32 11
    %assign _dv3_lh ((%3) & 1)
    %if _dv3_lh == 0
        S_SHF_R_U32_I   %8,  %1, 2,  CTRL_ALU(1)
        S_SHF_R_U32_I   %9,  %1, 4,  CTRL_ALU(1)
        S_SHF_R_U32_I   %10, %1, 6,  CTRL_ALU(2)
        S_LOP3_3I       %7,  %1,  0x00030003, %5, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       %8,  %8,  0x00030003, %5, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       %9,  %9,  0x00030003, %5, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       %10, %10, 0x00030003, %5, LOP3_AB_OR_C, CTRL_ALU(1)
    %else
        S_SHF_R_U32_I   %7,  %1, 8,  CTRL_ALU(1)
        S_SHF_R_U32_I   %8,  %1, 10, CTRL_ALU(1)
        S_SHF_R_U32_I   %9,  %1, 12, CTRL_ALU(1)
        S_SHF_R_U32_I   %10, %1, 14, CTRL_ALU(1)
        S_LOP3_3I       %7,  %7,  0x00030003, %5, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       %8,  %8,  0x00030003, %5, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       %9,  %9,  0x00030003, %5, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       %10, %10, 0x00030003, %5, LOP3_AB_OR_C, CTRL_ALU(1)
    %endif
    %if (%3) == 0
        S_SHF_R_U32_2R  R32, RZ, 30, %2, CTRL_WAIT(%11, 1)  ; p=0: hi1 << 2
        S_SHF_R_U32_2R  R33, RZ, 31, %2, CTRL_ALU(1)        ; p=1: hi1 << 1
        S_SHF_R_U32_I   R35, %2, 1,      CTRL_ALU(2)        ; p=3: hi1 >> 1 (p=2 unshifted)
        S_LOP3_3I       R32, R32, 0x00040004, %7,  LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R33, R33, 0x00040004, %8,  LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R34, %2,  0x00040004, %9,  LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R35, R35, 0x00040004, %10, LOP3_AB_OR_C, CTRL_ALU(3) ; INT->FP16x2 = 6c
    %else
        %assign _dv3_s0 ((%3) * 4 - 2)
        S_SHF_R_U32_I   R32, %2, (_dv3_s0 + 0), CTRL_WAIT(%11, 1)
        S_SHF_R_U32_I   R33, %2, (_dv3_s0 + 1), CTRL_ALU(1)
        S_SHF_R_U32_I   R34, %2, (_dv3_s0 + 2), CTRL_ALU(1)
        S_SHF_R_U32_I   R35, %2, (_dv3_s0 + 3), CTRL_ALU(1)
        S_LOP3_3I       R32, R32, 0x00040004, %7,  LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R33, R33, 0x00040004, %8,  LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R34, R34, 0x00040004, %9,  LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R35, R35, 0x00040004, %10, LOP3_AB_OR_C, CTRL_ALU(3) ; INT->FP16x2 = 6c
    %endif
    S_HADD2_R           R32, R32, %6, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, %6, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, %6, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, %6, CTRL_ALU(6)           ; FP16x2->FP16x2 = 9c
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B) ; non-FTZ exact!
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(9)           ; HMUL2->use >= 9c
%endmacro

; ============================================================================
; 1. k_dq_i3g128_f16_sm70 (Prefill Stage-1 Dequant: QT_I3G128_RD32 -> [M, K] FP16)
;    Drop-in ABI to k_dq_vfp6_f16_sm70 / k_dq_i8g64_f16_sm70:
;    grid = (M/32, n_sb, 1), block = 256 (8w), regs = 64, smem = 0x4000
;    c0[0x160] u64 out_f16_va, c0[0x168] u64 src_i3g128_va,
;    c0[0x170] u32 n_sb,       c0[0x174] u32 M_tiles (M/32)
; ============================================================================
align 256
k_dq_i3g128_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)       ; sb
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)       ; slot = lane (0..31)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_i3g128_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; n_sb
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)              ; M / 32
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(1)             ; sub = warp_id (0..7)
    S_MOV_I             R56, DV3_F16X2_1024, CTRL_ALU(1)
    S_MOV_I             R60, DV3_F16X2_NEG_1028, CTRL_ALU(1)
    S_IMAD_R            R10, R1, R8, R3, CTRL_ALU(6)        ; bm * n_sb + sb
    S_IMAD_WIDE_U32_I   R6,  R10, DV3_I3_TILE_BYTES, R6, CTRL_ALU(6) ; tile_base
    S_SHF_R_U32_I       R11, R42, 2, CTRL_ALU(1)            ; grp = sub >> 2 (0 or 1, g=128!)
    S_SHF_R_U32_2R      R12, RZ, 29, R2, CTRL_ALU(1)        ; lane * 8 (lo2)
    S_SHF_R_U32_2R      R13, RZ, 30, R2, CTRL_ALU(1)        ; lane * 4 (hi1)
    S_SHF_R_U32_2R      R14, RZ, 31, R2, CTRL_ALU(5)        ; lane * 2 (scale)
    S_IMAD_I            R12, R42, 384, R12, CTRL_ALU(1)     ; sub*384 + lane*8
    S_IMAD_I            R13, R42, 384, R13, CTRL_ALU(1)     ; sub*384 + lane*4
    S_IMAD_I            R14, R11, 64,  R14, CTRL_ALU(6)     ; grp*64  + lane*2
    S_IADD3_I           R13, R13, 256,  RZ, CTRL_ALU(1)     ; +256 (hi1 plane)
    S_IADD3_I           R14, R14, 3072, RZ, CTRL_ALU(6)     ; +3072 (scales)
    S_IMAD_WIDE_U32_I   R10, R12, 1, R6, CTRL_ALU(1)        ; lo2_ptr
    S_IMAD_WIDE_U32_I   R16, R13, 1, R6, CTRL_ALU(1)        ; hi1_ptr
    S_IMAD_WIDE_U32_I   R18, R14, 1, R6, CTRL_ALU(6)        ; sc_ptr
    S_LDG_E_64_EF       R36, R10, 0, CTRL_WR(0, 1)          ; R36:37 = lo2
    S_LDG_E_EF          R38, R16, 0, CTRL_WR(0, 1)          ; R38    = hi1
    S_LDG_E_U16_EF      R14, R18, 0, CTRL_WR(0, 1)          ; R14    = u16 scale

    ; SMEM store base: w_row_slot(lane)*512 + sub*64
    DIA_CALC_WROW       R20, R2, R21, R22, R23
    S_SHF_R_U32_2R      R21, RZ, 26, R42, CTRL_ALU(6)       ; sub * 64
    S_IMAD_I            R44, R20, 512, R21, CTRL_ALU(1)
    S_PRMT_I            R14, R14, 0x1010, RZ, CTRL_WAIT(1, 6) ; wait bar 0 -> S_h2

    DV3_I3G128_UNPACK_TO_R32 R36, R38, 0, R14, R56, R60, R24, R25, R26, R27, 0
    S_STS_128           R44, 0,  R32, CTRL_RD(5, 2)
    DV3_I3G128_UNPACK_TO_R32 R36, R38, 1, R14, R56, R60, R24, R25, R26, R27, 32
    S_STS_128           R44, 16, R32, CTRL_RD(5, 2)
    DV3_I3G128_UNPACK_TO_R32 R37, R38, 2, R14, R56, R60, R24, R25, R26, R27, 32
    S_STS_128           R44, 32, R32, CTRL_RD(5, 2)
    DV3_I3G128_UNPACK_TO_R32 R37, R38, 3, R14, R56, R60, R24, R25, R26, R27, 32
    S_STS_128           R44, 48, R32, CTRL_RD(5, 2)

    DIA_DQ_RD32_PHASE2_STG

; ============================================================================
; 2. k_gemv_bn8_hmma_i3g128_sm70 (Double-Buffered X+W 8-Warp INT3 g=128 GEMV)
;    Drop-in cbuf0 ABI to k_gemv_bn8_hmma_vfp6_db_sm70 / i8g64_8w (0x160..0x198)
;    Handles B=1 decode AND B=1..8 DFlash2 speculative verify + split_k!
;    grid = (M_eff/32, split_k, 1), blk = 256 (8w), regs = 64 (MaxR<=R59), smem = 0x2400
; ============================================================================
align 256
k_gemv_bn8_hmma_i3g128_sm70:
    DF_BN8_RD32_SETUP_8W i3g128_8w, DV3_I3_TILE_BYTES
    DF_CALC_SLOT        R28, R58, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 2, CTRL_ALU(1)            ; grp = warp_id >> 2 (g=128!)
    S_SHF_R_U32_2R      R25, RZ, 29, R28, CTRL_ALU(1)       ; slot * 8 (lo2)
    S_SHF_R_U32_2R      R26, RZ, 30, R28, CTRL_ALU(1)       ; slot * 4 (hi1)
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)       ; slot * 2 (sc)
    S_IMAD_I            R25, R17, 384, R25, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 384, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 256,  RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 3072, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R26, 1, R40, CTRL_ALU(1)       ; hi1_ptr (R12:13)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)       ; sc_ptr  (R44:45)
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)       ; lo2_ptr (R40:41)
    S_MOV_I             R24, DV3_F16X2_1024, CTRL_ALU(1)
    S_MOV_I             R31, DV3_F16X2_NEG_1028, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .i3g128_8w_ep, PRED_P2, CTRL_ALU(5)

    S_LDG_E_64_EF       R8,  R40, 0, CTRL_WR(3, 1)          ; R8:9 = next lo2
    S_LDG_E_EF          R10, R12, 0, CTRL_WR(3, 1)          ; R10  = next hi1
    S_LDG_E_U16_EF      R30, R44, 0, CTRL_WR(3, 1)          ; R30  = next scale
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 2), PRED_P0 ; X[sb 0]

.i3g128_8w_klp:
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
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)       ; cur lo2_lo
    S_MOV_R             R37, R9,  CTRL_ALU(1)               ; cur lo2_hi
    S_MOV_R             R38, R10, CTRL_ALU(1)               ; cur hi1
    S_PRMT_I            R29, R30, 0x1010, RZ, CTRL_ALU(1)   ; cur S_h2
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R53, R54, CTRL_ALU(1), PRED_P0
    S_IMAD_WIDE_U32_I   R40, R55, DV3_I3_TILE_BYTES, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R55, DV3_I3_TILE_BYTES, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, DV3_I3_TILE_BYTES, R44, CTRL_YLD(10) ; P6/P1 >= 12c!
    S_LDG_E_64_EF       R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R10, R12, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R30, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128         R56, R42, 0, CTRL_WR(4, 1), PRED_P1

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

    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    DV3_I3G128_UNPACK_TO_R32 R37, R38, 3, R29, R24, R31, R25, R26, R27, R28, 2
    DF_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DF_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .i3g128_8w_klp, PRED_P6, CTRL_WAIT(2, 5)

.i3g128_8w_ep:
    DF_BN8_8W_KRED_EPILOGUE i3g128_8w

; ============================================================================
; 3. k_gemv_bn16_hmma_i3g128_sm70 (INT3 g=128 BN=16 RD32 HMMA.884 GEMM)
;    Drop-in cbuf0 ABI to k_gemv_bn16_hmma_i8g64_sm70 (B=1..16 continuous batch!)
;    grid = (M_eff/32, split_k, 1), blk = 256 (8w), regs = 64 (MaxR=R60), smem = 0x4000
; ============================================================================
align 256
k_gemv_bn16_hmma_i3g128_sm70:
    Q26_BN16_SETUP_8W bn16i3, DV3_I3_TILE_BYTES, R50, R52, R53, R54, R55
    S_MOV_I             R56, DV3_F16X2_1024, CTRL_ALU(1)
    S_MOV_I             R57, DV3_F16X2_NEG_1028, CTRL_ALU(1)

    ; Rolling pointers from tile_base (R40:41):
    Q26_CALC_SLOT       R28, R18, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 2, CTRL_ALU(1)            ; grp = warp_id >> 2 (g=128!)
    S_SHF_R_U32_2R      R25, RZ, 29, R28, CTRL_ALU(1)       ; slot * 8 (lo2)
    S_SHF_R_U32_2R      R26, RZ, 30, R28, CTRL_ALU(1)       ; slot * 4 (hi1)
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)       ; slot * 2 (sc)
    S_IMAD_I            R25, R17, 384, R25, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 384, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 256,  RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 3072, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1, R40, CTRL_ALU(1)       ; hi1_ptr (R44:45)
    S_IMAD_WIDE_U32_I   R42, R27, 1, R40, CTRL_ALU(1)       ; sc_ptr  (R42:43)
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)       ; lo2_ptr (R40:41)

    S_ISETP_U32_I       CMP_EQ, P2, R52, 0, CTRL_YLD(13)
    S_BRA               .bn16i3_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (bar 3) + X_g0, X_g1 (bar 4)
    S_LDG_E_64_EF       R28, R40, 0, CTRL_WR(3, 1)          ; R28:29 = lo2
    S_LDG_E_EF          R30, R44, 0, CTRL_WR(3, 1)          ; R30    = hi1
    S_LDG_E_U16_EF      R48, R42, 0, CTRL_WR(3, 1)          ; R48    = sc
    S_MOV_C0            R60, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R60, 16, R50, CTRL_ALU(6)      ; x_ptr_g1
    S_LDG_E_128         R16, R50, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R20, R58, 0, CTRL_WR(4, 2), PRED_P1

.bn16i3_klp:
    ; 1. Store X_g0 & X_g1 -> double-buffered SMEM (0x4000)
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
    S_MOV_R             R36, R28, CTRL_WAIT_YLD(8, 1)       ; cur lo2_lo
    S_MOV_R             R37, R29, CTRL_ALU(1)               ; cur lo2_hi
    S_MOV_R             R38, R30, CTRL_ALU(1)               ; cur hi1
    S_PRMT_I            R49, R48, 0x1010, RZ, CTRL_ALU(1)   ; cur S_h2
    S_IADD3_I           R52, R52, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P6, R52, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, DV3_I3_TILE_BYTES, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R55, DV3_I3_TILE_BYTES, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R55, DV3_I3_TILE_BYTES, R42, CTRL_YLD(10) ; P6 >= 12c!
    S_LDG_E_64_EF       R28, R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R30, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R48, R42, 0, CTRL_WR(3, 1), PRED_P6

    ; --- Chunk 0 ---
    DV3_I3G128_UNPACK_TO_R32 R36, R38, 0, R49, R56, R57, R24, R25, R26, R27, 0
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 1 ---
    S_LOP3_I            R60, R54, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    DV3_I3G128_UNPACK_TO_R32 R36, R38, 1, R49, R56, R57, R24, R25, R26, R27, 0
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 2 ---
    S_LOP3_I            R60, R54, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    DV3_I3G128_UNPACK_TO_R32 R37, R38, 2, R49, R56, R57, R24, R25, R26, R27, 0
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; --- Chunk 3 (flip X load buf R54 ^= 0x2000) ---
    S_LOP3_I            R60, R54, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(2, 1)
    S_LOP3_I            R54, R54, 0x2000, LOP3_XOR, CTRL_ALU(1)
    DV3_I3G128_UNPACK_TO_R32 R37, R38, 3, R49, R56, R57, R24, R25, R26, R27, 0
    Q26_HMMA_RC4        0, 16, 32, CTRL_WAIT(3, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
    Q26_HMMA_RC4        8, 22, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    S_BRA               .bn16i3_ep, PRED_NP6, CTRL_WAIT(34, 5)
    S_MOV_C0            R60, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R60, 16, R50, CTRL_ALU(6)
    S_LDG_E_128         R16, R50, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R20, R58, 0, CTRL_WR(4, 2), PRED_P1
    S_BRA               .bn16i3_klp, PRED_PT, CTRL_ALU(5)

.bn16i3_ep:
    Q26_MULTIPASS_EPILOGUE bn16i3, 16

; ============================================================================
; 4. k_gemv_bn32_hmma_i3g128_sm70 (INT3 g=128 BN=32 RD32 HMMA.884 GEMM)
;    Drop-in cbuf0 ABI to k_gemv_bn32_hmma_i8g64_sm70 (B=17..32 Sarathi batch!)
;    grid = (M_eff/32, split_k, 1), blk = 256 (8w), regs = 80 (MaxR=R77), smem = 0x4000
; ============================================================================
align 256
k_gemv_bn32_hmma_i3g128_sm70:
    Q26_BN32_SETUP_8W bn32i3, DV3_I3_TILE_BYTES, R62, R66, R68, R69, R70, R71
    S_MOV_I             R72, DV3_F16X2_1024, CTRL_ALU(1)
    S_MOV_I             R73, DV3_F16X2_NEG_1028, CTRL_ALU(1)

    ; Rolling pointers from tile_base (R62:63):
    Q26_CALC_SLOT       R55, R38, R52, R53, R54
    S_SHF_R_U32_I       R58, R37, 2, CTRL_ALU(1)            ; grp = warp_id >> 2 (g=128!)
    S_SHF_R_U32_2R      R52, RZ, 29, R55, CTRL_ALU(1)       ; slot * 8 (lo2)
    S_SHF_R_U32_2R      R53, RZ, 30, R55, CTRL_ALU(1)       ; slot * 4 (hi1)
    S_SHF_R_U32_2R      R54, RZ, 31, R55, CTRL_ALU(5)       ; slot * 2 (sc)
    S_IMAD_I            R52, R37, 384, R52, CTRL_ALU(1)
    S_IMAD_I            R53, R37, 384, R53, CTRL_ALU(1)
    S_IMAD_I            R54, R58, 64,  R54, CTRL_ALU(6)
    S_IADD3_I           R53, R53, 256,  RZ, CTRL_ALU(1)
    S_IADD3_I           R54, R54, 3072, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R53, 1, R62, CTRL_ALU(1)       ; hi1_ptr (R56:57)
    S_IMAD_WIDE_U32_I   R64, R54, 1, R62, CTRL_ALU(1)       ; sc_ptr  (R64:65)
    S_IMAD_WIDE_U32_I   R62, R52, 1, R62, CTRL_ALU(6)       ; lo2_ptr (R62:63)

    S_ISETP_U32_I       CMP_EQ, P4, R68, 0, CTRL_YLD(13)
    S_BRA               .bn32i3_ep, PRED_P4, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (bar 3) + X_g0, X_g1 (bar 4)
    S_LDG_E_64_EF       R52, R62, 0, CTRL_WR(3, 1)          ; R52:53 = lo2
    S_LDG_E_EF          R54, R56, 0, CTRL_WR(3, 1)          ; R54    = hi1
    S_LDG_E_U16_EF      R60, R64, 0, CTRL_WR(3, 1)          ; R60    = sc
    S_MOV_C0            R76, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R74, R76, 16, R66, CTRL_ALU(6)      ; x_ptr_g1
    S_LDG_E_128         R36, R66, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R74, 0, CTRL_WR(4, 2), PRED_P1

.bn32i3_klp:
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

    ; 2. Wait W (bar 3), snapshot cur W, prefetch NEXT SB W!
    S_MOV_R             R44, R52, CTRL_WAIT_YLD(8, 1)       ; cur lo2_lo
    S_MOV_R             R45, R53, CTRL_ALU(1)               ; cur lo2_hi
    S_MOV_R             R46, R54, CTRL_ALU(1)               ; cur hi1
    S_PRMT_I            R61, R60, 0x1010, RZ, CTRL_ALU(1)   ; cur S_h2
    S_IADD3_I           R68, R68, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P6, R68, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R71, DV3_I3_TILE_BYTES, R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R71, DV3_I3_TILE_BYTES, R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R64, R71, DV3_I3_TILE_BYTES, R64, CTRL_YLD(10) ; P6 >= 12c!
    S_LDG_E_64_EF       R52, R62, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R54, R56, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R60, R64, 0, CTRL_WR(3, 1), PRED_P6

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

    ; --- Chunk 0 ---
    S_LDS_128           R36, R70, 0x0000, CTRL_WR(0, 1)
    S_LDS_128           R40, R70, 0x1000, CTRL_WR(2, 1)
    DV3_I3G128_UNPACK_TO_R32 R44, R46, 0, R61, R72, R73, R48, R49, R50, R51, 0
    Q26_BN32_HMMA_4GRP  R70

    ; --- Chunk 1 ---
    S_LOP3_I            R76, R70, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R76, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R76, 0x1000, CTRL_WR(2, 1)
    DV3_I3G128_UNPACK_TO_R32 R44, R46, 1, R61, R72, R73, R48, R49, R50, R51, 0
    Q26_BN32_HMMA_4GRP  R76

    ; --- Chunk 2 ---
    S_LOP3_I            R76, R70, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R76, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R76, 0x1000, CTRL_WR(2, 1)
    DV3_I3G128_UNPACK_TO_R32 R45, R46, 2, R61, R72, R73, R48, R49, R50, R51, 0
    Q26_BN32_HMMA_4GRP  R76

    ; --- Chunk 3 ---
    S_LOP3_I            R76, R70, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R36, R76, 0x0000, CTRL_WR_WAIT(0, 32, 1)
    S_LDS_128           R40, R76, 0x1000, CTRL_WR(2, 1)
    DV3_I3G128_UNPACK_TO_R32 R45, R46, 3, R61, R72, R73, R48, R49, R50, R51, 0
    Q26_BN32_HMMA_4GRP  R76

    S_BRA               .bn32i3_ep, PRED_NP6, CTRL_WAIT(34, 5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_C0            R76, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R74, R76, 16, R66, CTRL_ALU(6)
    S_LDG_E_128         R36, R66, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R40, R74, 0, CTRL_WR(4, 2), PRED_P1
    S_BRA               .bn32i3_klp, PRED_PT, CTRL_ALU(5)

.bn32i3_ep:
    Q26_MULTIPASS_EPILOGUE bn32i3, 32

; ============================================================================
; 5. k_embed_i4g64_batch_q38 (Diamond v3 QT_I4G64_RD32 Token Embedding Gather)
;    Drop-in cbuf0 ABI identical to k_embed_i8g64_batch_q38 (supports HBM2 &
;    --embed-host pinned sysmem seamlessly; 675.4 MB total vs 1,311.1 MB I8G64).
;    grid = (5, B, 1), block = 128 (4w = 4 SBs/CTA -> 20 SBs = 5120 dims),
;    regs = 48 (max <= R39), smem = 0x400.
; ============================================================================
align 256
k_embed_i4g64_batch_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; sb_blk (0..4)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; tok_b  (0..B-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane   (0..31)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f32_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; embd_va (QT_I4G64_RD32)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; tok_ids_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; B
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)             ; start_pos
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; call_seq
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; conv_parity
    S_MOV_C0            R18, 0x190, CTRL_ALU(6)             ; ce_call_seq

    S_LOP3_3R           R14, R0, R1, R2, LOP3_OR3, CTRL_WAIT(15, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_YLD(13)
    S_STG_E             R10, 0,  R13, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 16, R12, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 20, R16, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 24, R17, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 60, R18, CTRL_RD(5, 2), PRED_P0

    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 4)           ; tok_id (bar 0)

    S_SHF_R_U32_I       R15, R0, 5, CTRL_ALU(6)             ; warp (0..3)
    S_IMAD_I            R15, R1, 4, R15, CTRL_ALU(6)        ; sb_local (0..19)

    ; Wait tok_id (bar 0) + state STG (bar 5) = mask 33!
    S_SHF_R_U32_I       R19, R14, 5, CTRL_WAIT(33, 1)       ; mt = tok_id >> 5
    S_LOP3_I            R20, R14, 31, LOP3_AND, CTRL_ALU(6) ; local_row = tok_id & 31
    DIA_CALC_WROW       R21, R20, R22, R23, R24             ; slot = w_row_slot(local_row)
    S_IMAD_I            R19, R19, 20, R15, CTRL_ALU(6)      ; tile_idx = mt*20 + sb_local
    S_IMAD_WIDE_U32_I   R6,  R19, DV3_I4_TILE_BYTES, R6, CTRL_ALU(6) ; tile_base

    ; sub = lane >> 2 (0..7), chunk = lane & 3 (0..3), grp = sub >> 1 (0..3)
    S_SHF_R_U32_I       R22, R3,  2, CTRL_ALU(1)            ; sub (0..7)
    S_LOP3_I            R23, R3,  3, LOP3_AND, CTRL_ALU(4)  ; chunk (0..3)
    S_SHF_R_U32_I       R24, R22, 1, CTRL_ALU(1)            ; grp (0..3)
    S_SHF_R_U32_2R      R25, RZ, 23, R22, CTRL_ALU(1)       ; sub * 512
    S_SHF_R_U32_2R      R26, RZ, 28, R21, CTRL_ALU(1)       ; slot * 16
    S_SHF_R_U32_2R      R27, RZ, 30, R23, CTRL_ALU(4)       ; chunk * 4
    S_IADD3_R           R25, R25, R26, R27, CTRL_ALU(6)     ; q4_off
    S_SHF_R_U32_2R      R28, RZ, 26, R24, CTRL_ALU(1)       ; grp * 64
    S_SHF_R_U32_2R      R29, RZ, 31, R21, CTRL_ALU(4)       ; slot * 2
    S_IADD3_R           R28, R28, R29, RZ,  CTRL_ALU(4)
    S_IADD3_I           R28, R28, 4096, RZ, CTRL_ALU(6)     ; sc_off
    S_IMAD_WIDE_U32_I   R10, R25, 1, R6, CTRL_ALU(1)        ; &q4[sub, slot, chunk]
    S_IMAD_WIDE_U32_I   R12, R28, 1, R6, CTRL_ALU(6)        ; &scales[grp, slot]
    S_LDG_E             R16, R10, 0, CTRL_WR(0, 1)          ; R16 = 8x 4-bit (bar 0)
    S_LDG_E_U16         R18, R12, 0, CTRL_WR(1, 2)          ; R18 = u16 FP16 scale (bar 1)

    ; Output ptr (R4:5) = out_f32_va + (tok_b*5120 + sb_local*256 + lane*8) * 4
    S_IMAD_I            R19, R2,  5120, RZ,  CTRL_ALU(6)
    S_IMAD_I            R19, R15, 256,  R19, CTRL_ALU(6)
    S_IMAD_I            R19, R3,  8,    R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R19, 4,    R4,  CTRL_ALU(1)

    ; Exact INT4 g=64 zero-XU unpack: (0x6400 | q) - 1032.0h = q - 8 in [-8..+7]
    S_MOV_I             R20, DV3_F16X2_1024, CTRL_ALU(1)
    S_MOV_I             R21, DV3_F16X2_NEG_1032, CTRL_ALU(4)
    S_PRMT_I            R22, R18, 0x1010, RZ, CTRL_WAIT(2, 1) ; wait scale bar 1 -> S_h2
    S_SHF_R_U32_I       R25, R16, 4,  CTRL_WAIT(1, 1)         ; wait q4 bar 0 (w2,w3)
    S_SHF_R_U32_I       R26, R16, 8,  CTRL_ALU(1)             ; (w4,w5)
    S_SHF_R_U32_I       R27, R16, 12, CTRL_ALU(2)             ; (w6,w7)
    S_LOP3_3I           R24, R16, 0x000f000f, R20, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x000f000f, R20, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x000f000f, R20, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x000f000f, R20, LOP3_AB_OR_C, CTRL_ALU(3) ; INT->FP16x2 = 6c
    S_HADD2_R           R24, R24, R21, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R25, R25, R21, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R26, R26, R21, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R27, R27, R21, CTRL_ALU(6)            ; HADD2->HMUL2 = 9c
    S_HMUL2_R           R24, R24, R22, (CTRL_ALU(1) | CTRL_REUSE_B) ; non-FTZ exact!
    S_HMUL2_R           R25, R25, R22, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R26, R26, R22, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R27, R27, R22, CTRL_ALU(9)            ; HMUL2->HADD2.F32 >= 9c

    ; Convert 4 x FP16x2 -> 8 x FP32 into aligned R32..R35 & R36..R39
    S_F16_TO_F32_H0     R32, R24, CTRL_ALU(1)
    S_F16_TO_F32_H1     R33, R24, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R25, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R25, CTRL_ALU(1)
    S_F16_TO_F32_H0     R36, R26, CTRL_ALU(1)
    S_F16_TO_F32_H1     R37, R26, CTRL_ALU(1)
    S_F16_TO_F32_H0     R38, R27, CTRL_ALU(1)
    S_F16_TO_F32_H1     R39, R27, CTRL_ALU(9)                 ; HADD2.F32 -> STG >= 9c
    S_STG_E_128         R4, 0,  R32, CTRL_RD(5, 1)
    S_STG_E_128         R4, 16, R36, CTRL_RD(5, 2)            ; arm-window >= 2c!
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    DIA_PAD_256
