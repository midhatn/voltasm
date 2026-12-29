; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_i3g128_v2_sm70.asm - Upgrade #11a Deep Register-Pipelined &
;   Shiftless-lo2 QT_I3G128_RD32 B<=8 Decode GEMV Suite
;   Pure x86-64 NASM -> Hand-Assembled Volta SM70 (GV100) Native SASS
;   Zero nvcc. Zero ptxas. Zero libcuda.so. Zero isa.py additions.
;
; Strictly tail-appended after kernels_i8g64_16w_v2_sm70.asm (preserving the
; 213-kernel / 1,823,232 B b00590e .rodata prefix 100% byte-identical).
;
; Three drop-in cbuf0 ABI replacements for kernels_diamond_v3_decode_sm70.asm
; targeting all 320 QT_I3G128_RD32 decode QMDs (7.7005 GB = 64.6% of Diamond v3
; weights, measured 50.5-65.0% HBM2 RO peak -> +4.24 ms S1 / +5.10 ms S2v gap):
;   1. k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70
;        grid=(M/16, 1, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
;        Drop-in ABI (0x160..0x1a4) to k_gemv_bn8_ffn_swiglu_i3g128_sm70.
;   2. k_gemv_bn8_i3g128_bm32_multi_v2_sm70
;        grid=(M_total/32, 1, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
;        Drop-in ABI (0x160..0x1c4) to k_gemv_bn8_i3g128_bm32_multi_sm70.
;   3. k_gemv_bn8_i3g128_16w_v2_sm70
;        grid=(M/32, 1, 1), blk=512 (16w), regs=64 (MaxR=R61), smem=0x4800
;        Drop-in ABI (0x160..0x198) to k_gemv_bn8_i3g128_16w_sm70.
;
; Key GV100 microarchitectural optimizations vs legacy DV3D_I3G128_DB_KLOOP:
;   1. 2-SB (8w) / 2-pair (16w) deep ping-pong W prefetch: prologue launches
;      BOTH W(0) (bar 3 -> R8..R11) and W(1) (bar 4 -> R12..R15), doubling
;      outstanding HBM2 bytes in flight (1.02 -> 2.05 MiB GPU-wide, matching
;      VFP6), with W(k+2) tucked into Chunk 3 HADD2/HMUL2 shadows BEFORE the
;      trailing 8x HMMA and BEFORE BAR.SYNC!
;   2. Single rolling pointer set (R40:41 lo2, R42:43 hi1, R44:45 sc) with
;      MIO read-barrier rd_bar=5 (drained jointly with X bar 5 at STS.128 ->
;      0 MIO addr WAR, saving 6 GPRs vs dual pointer sets!).
;   3. 4-base shiftless lo2 FP16 magic-bias unpack (R50..R53 = +1024/+256/+64/+16,
;      R54..R57 = -1028/-260/-68/-20): cuts 12 SHF instructions/SB (-34% total
;      INT32 pipe load), zero intra-INT32 stalls, 0-ULP bit-exact incl. FP16
;      subnormal scales (non-FTZ HMUL2) and exact +0.0 for q=4!
;   4. Eliminates 3x MOV_R W staging copies/SB, 4x MOV 0 X zeroing/SB (pre-zeroed
;      once in prologue), 21c/SB pre-unpack LOP3+LDS stalls (tucked into
;      HADD2/HMUL2 shadows), and dead 25c epilogue NOPs + 2nd global B load
;      (B cached in disjoint SMEM padding tail 0x23F0 for 8w / 0x47F0 for 16w;
;      persistent lane=R60, warp_id=R61, ctaid_x=R58 -> 0 epilogue S2R reloads!).
;   5. Resource budget: < 540 slots/kernel (inner loop ~275 slots << 768 L0I$),
;      MaxR = R61 (regs=64 GV100 reserved-register rule), 0 spills, 0 hazards/
;      warnings/notes, 0 SMEM bank conflicts, +0 B VRAM delta.
; ============================================================================

%ifndef I3V2_F32_ZERO
%define I3V2_F32_ZERO           0x00000000
%endif
%ifndef I3V2_F32_ONE
%define I3V2_F32_ONE            0x3f800000
%endif
%ifndef I3V2_F32_NEG_LOG2E
%define I3V2_F32_NEG_LOG2E      0xbfb8aa3b
%endif
%ifndef I3V2_TILE_BYTES
%define I3V2_TILE_BYTES         3200
%endif
%ifndef I3V2_REUSE_C
%define I3V2_REUSE_C            (1 << 60)
%endif

; 4-base shiftless lo2 IEEE-754 FP16x2 magic constants (exact 0-ULP q - 4):
;   p=0 (bits [1:0], hi1@2): +1024.0h (0x6400) + (-1028.0h = 0xe404)
;   p=1 (bits [3:2], hi1@4):  +256.0h (0x5c00) + ( -260.0h = 0xdc10)
;   p=2 (bits [5:4], hi1@6):   +64.0h (0x5400) + (  -68.0h = 0xd440)
;   p=3 (bits [7:6], hi1@8):   +16.0h (0x4c00) + (  -20.0h = 0xcd00)
%define I3V2_BASE0              0x64006400
%define I3V2_BASE1              0x5c005c00
%define I3V2_BASE2              0x54005400
%define I3V2_BASE3              0x4c004c00
%define I3V2_NEG0               0xe404e404
%define I3V2_NEG1               0xdc10dc10
%define I3V2_NEG2               0xd440d440
%define I3V2_NEG3               0xcd00cd00

global k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70
global k_gemv_bn8_i3g128_bm32_multi_v2_sm70
global k_gemv_bn8_i3g128_16w_v2_sm70

; Self-inverse RD32 lane->slot involution: slot(l) = ((l&8)<<1) | ((l&16)>>1) | (l&7)
%macro I3V2_CALC_SLOT 5
    S_LOP3_I            %3, %2, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 16, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      %4, RZ, 31, %4, CTRL_ALU(1)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(4)
    S_LOP3_R            %1, %3, %4, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6)
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.COL macro
%macro I3V2_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Shared rolling QT_I3G128_RD32 pointer setup & 4-base constant load
;   Inputs:  R40:41 = tile_base (64-bit VA), %1 = slot (0..31), %2 = sub (0..7)
;   Outputs: R40:41 = lo2_ptr, R42:43 = hi1_ptr, R44:45 = sc_ptr,
;            R50..R53 = bases (+1024/+256/+64/+16), R54..R57 = negs (-1028/-260/-68/-20),
;            R30 = const 1, R36..R39 = 0 (pre-zeroed X staging!)
;   Clobbers: R24..R29
%macro I3V2_INIT_PTRS_AND_CONSTS 2
    S_SHF_R_U32_I       R29, %2, 2, CTRL_ALU(1)                     ; grp = sub >> 2 (g=128)
    S_SHF_R_U32_2R      R25, RZ, 29, %1, CTRL_ALU(1)                ; slot * 8 (lo2)
    S_SHF_R_U32_2R      R26, RZ, 30, %1, CTRL_ALU(1)                ; slot * 4 (hi1)
    S_SHF_R_U32_2R      R27, RZ, 31, %1, CTRL_ALU(5)                ; slot * 2 (sc)
    S_IMAD_I            R25, %2, 384, R25, CTRL_ALU(1)              ; sub*384 + slot*8
    S_IMAD_I            R26, %2, 384, R26, CTRL_ALU(1)              ; sub*384 + slot*4
    S_IMAD_I            R27, R29, 64, R27, CTRL_ALU(6)              ; grp*64  + slot*2
    S_IADD3_I           R26, R26, 256,  RZ, CTRL_ALU(1)             ; +256 (hi1 plane)
    S_IADD3_I           R27, R27, 3072, RZ, CTRL_ALU(6)             ; +3072 (scales)
    S_IMAD_WIDE_U32_I   R42, R26, 1, R40, CTRL_ALU(1)               ; hi1_ptr (R42:43)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)               ; sc_ptr  (R44:45)
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)               ; lo2_ptr (R40:41)
    S_MOV_I             R30, 1, CTRL_ALU(1)
    S_MOV_I             R50, I3V2_BASE0, CTRL_ALU(1)
    S_MOV_I             R51, I3V2_BASE1, CTRL_ALU(1)
    S_MOV_I             R52, I3V2_BASE2, CTRL_ALU(1)
    S_MOV_I             R53, I3V2_BASE3, CTRL_ALU(1)
    S_MOV_I             R54, I3V2_NEG0,  CTRL_ALU(1)
    S_MOV_I             R55, I3V2_NEG1,  CTRL_ALU(1)
    S_MOV_I             R56, I3V2_NEG2,  CTRL_ALU(1)
    S_MOV_I             R57, I3V2_NEG3,  CTRL_ALU(1)
    ; Pre-zero X staging regs R36..R39 ONCE for !P0 warps (0 MOVs inside K-loop!)
    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(1)
%endmacro

; ----------------------------------------------------------------------------
; 4-Base Shiftless lo2 Unpack (Chunks 0, 1, 2) + Tucked Next-Chunk LOP3 & LDS!
;   Args: %1=lo2_reg, %2=hi1_reg, %3=chunk (0, 1, or 2), %4=sc_h2_reg,
;         %5=lds_dst (16 or 20), %6=lds_xor_imm (16, 32, or 48),
;         %7=lds_wr_bar (0 or 2), %8=lds_wait_mask (0 or 2),
;         %9=lds_addr_reg (R29 for wr=2, R59 for wr=0 -> 0 MIO addr WAR!)
;   Outputs: R32..R35 = 4 x FP16x2 scaled weights (R32/R33 >= 9c ready for HMMA)
; ----------------------------------------------------------------------------
%macro I3V2_UNPACK_AND_LDS 9
    %if (%3) == 0
        ; Chunk 0: p = 0..3 (lo2 unshifted; hi1 << 2,3,4,5)
        S_SHF_R_U32_2R  R32, RZ, 30, %2, CTRL_ALU(1)
        S_SHF_R_U32_2R  R33, RZ, 29, %2, CTRL_ALU(1)
        S_SHF_R_U32_2R  R34, RZ, 28, %2, CTRL_ALU(1)
        S_SHF_R_U32_2R  R35, RZ, 27, %2, CTRL_ALU(1)
        S_LOP3_3I       R24, %1, 0x00030003, R50, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R25, %1, 0x000c000c, R51, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R26, %1, 0x00300030, R52, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R27, %1, 0x00c000c0, R53, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R32, R32, 0x00040004, R24, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R33, R33, 0x00100010, R25, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R34, R34, 0x00400040, R26, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R35, R35, 0x01000100, R27, LOP3_AB_OR_C, CTRL_ALU(3)
    %elif (%3) == 1
        ; Chunk 1: p = 4..7 (lo2 >> 8 once into R28; hi1 >> 2, >> 1, unshifted, << 1)
        S_SHF_R_U32_I   R28, %1, 8,      CTRL_ALU(1)
        S_SHF_R_U32_I   R32, %2, 2,      CTRL_ALU(1)
        S_SHF_R_U32_I   R33, %2, 1,      CTRL_ALU(1)
        S_SHF_R_U32_2R  R35, RZ, 31, %2, CTRL_ALU(1)
        S_LOP3_3I       R24, R28, 0x00030003, R50, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R25, R28, 0x000c000c, R51, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R26, R28, 0x00300030, R52, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R27, R28, 0x00c000c0, R53, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R32, R32, 0x00040004, R24, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R33, R33, 0x00100010, R25, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R34, %2,  0x00400040, R26, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R35, R35, 0x01000100, R27, LOP3_AB_OR_C, CTRL_ALU(3)
    %else
        ; Chunk 2: p = 8..11 (lo2_hi unshifted; hi1 >> 6,5,4,3)
        S_SHF_R_U32_I   R32, %2, 6, CTRL_ALU(1)
        S_SHF_R_U32_I   R33, %2, 5, CTRL_ALU(1)
        S_SHF_R_U32_I   R34, %2, 4, CTRL_ALU(1)
        S_SHF_R_U32_I   R35, %2, 3, CTRL_ALU(1)
        S_LOP3_3I       R24, %1, 0x00030003, R50, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R25, %1, 0x000c000c, R51, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R26, %1, 0x00300030, R52, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R27, %1, 0x00c000c0, R53, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R32, R32, 0x00040004, R24, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R33, R33, 0x00100010, R25, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R34, R34, 0x00400040, R26, LOP3_AB_OR_C, CTRL_ALU(1)
        S_LOP3_3I       R35, R35, 0x01000100, R27, LOP3_AB_OR_C, CTRL_ALU(3)
    %endif
    S_HADD2_R           R32, R32, R54, CTRL_ALU(1)
    S_HADD2_R           R33, R33, R55, CTRL_ALU(1)
    S_HADD2_R           R34, R34, R56, CTRL_ALU(1)
    S_HADD2_R           R35, R35, R57, CTRL_ALU(1)
    ; Tuck next-chunk X SMEM addr into HADD2->HMUL2 shadow (age >= 9c before LDS!)
    S_LOP3_I            %9,  R49, %6, LOP3_XOR, CTRL_ALU(5)         ; completes >=9c HADD2!
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(1)
    S_LDS_128           %5,  %9,  0,  CTRL_WR_WAIT(%7, %8, 6)       ; tucked in HMUL2->HMMA shadow!
%endmacro

; ----------------------------------------------------------------------------
; Chunk-3 Shiftless Unpack + Overlapped W(k+2) Prefetch Tucked in Shadows!
;   Args: %1=lo2_hi_reg, %2=hi1_reg, %3=w_buf_base (R8 or R12), %4=sc_reg (R11 or R15),
;         %5=w_bar (3 or 4), %6=pred_next (PRED_P2 or PRED_P6), %7=smem_toggle (0x1000 or 0x2000)
;   Uses single rolling pointers R40:41 (lo2), R42:43 (hi1), R44:45 (sc) with rd_bar=5!
; ----------------------------------------------------------------------------
%macro I3V2_UNPACK_C3_AND_PREFETCH 7
    ; Chunk 3: p = 12..15 (lo2_hi >> 8 -> R28; hi1 >> 10,9,8,7)
    S_SHF_R_U32_I       R28, %1, 8,  CTRL_ALU(1)                    ; %3..%3+1 (lo2) now DEAD!
    S_SHF_R_U32_I       R32, %2, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, %2, 9,  CTRL_ALU(1)
    S_SHF_R_U32_I       R34, %2, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, %2, 7,  CTRL_ALU(1)                    ; %2 (hi1) now DEAD!
    S_LOP3_3I           R24, R28, 0x00030003, R50, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R28, 0x000c000c, R51, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R28, 0x00300030, R52, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R28, 0x00c000c0, R53, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R32, R32, 0x00040004, R24, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x00100010, R25, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x00400040, R26, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R35, 0x01000100, R27, LOP3_AB_OR_C, CTRL_ALU(3)
    S_HADD2_R           R32, R32, R54, CTRL_ALU(1)
    S_HADD2_R           R33, R33, R55, CTRL_ALU(1)
    S_HADD2_R           R34, R34, R56, CTRL_ALU(1)
    S_HADD2_R           R35, R35, R57, CTRL_ALU(1)
    ; Tuck W(k+2) lo2 + hi1 LDGs (wr=%5, rd=5) + s_x_ld toggle into HADD2->HMUL2 shadow!
    S_LDG_E_64_EF       (%3+0), R40, 0, CTRL_WR_RD_WAIT(%5, 5, 0, 1), %6
    S_LDG_E_EF          (%3+2), R42, 0, CTRL_WR_RD_WAIT(%5, 5, 0, 1), %6
    S_LOP3_I            R49, R49, %7, LOP3_XOR, CTRL_ALU(4)         ; completes >=9c HADD2!
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(1)                   ; %4 (sc) now DEAD!
    ; Tuck W(k+2) scale LDG (wr=%5, rd=5) + rem-- into HMUL2->HMMA shadow!
    S_LDG_E_U16_EF      %4,  R44, 0, CTRL_WR_RD_WAIT(%5, 5, 0, 1), %6
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(5), %6           ; completes >=9c HMUL2!
%endmacro

; ----------------------------------------------------------------------------
; Shared 2x-Unrolled 2-Deep Ping-Pong QT_I3G128_RD32 HMMA.884 K-Loop
;   Args: %1 = label prefix, %2 = w_stride (3200 for 8w, 6400 for 16w),
;         %3 = x_stride (512 for 8w, 1024 for 16w),
;         %4 = smem_toggle (0x1000 for 8w, 0x2000 for 16w)
;   Live-in: R0..R7=0, R30=1, R31=n_iter, R36..R39=0,
;            R40:41=lo2_ptr, R42:43=hi1_ptr, R44:45=sc_ptr, R46:47=x_ptr,
;            R48=s_x_st, R49=s_x_ld, R50..R53=bases, R54..R57=negs,
;            R58=ctaid_x, R60=lane, R61=warp_id, P0=(tok<B), P1=(tok<B)
;   Barriers: bar 0=LDS ping, bar 1=HMMA, bar 2=LDS pong,
;             bar 3=W bufA, bar 4=W bufB, bar 5=X LDG wr & W-addr/STS rd
; ----------------------------------------------------------------------------
%macro I3V2_2DEEP_KLOOP 4
    ; Wait cached-B STS (bar 5) & guard n_iter == 0
    S_ISETP_U32_I       CMP_EQ, P2, R31, 0, CTRL_WAIT_YLD(32, 13)
    S_BRA               .%1_ep, PRED_P2, CTRL_ALU(5)

    ; ---- Prologue: Fire W(0) (bar 3), advance ptrs, fire W(1) (bar 4) & X(0) (bar 5) ----
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)               ; rem = n_iter - 1
    S_ISETP_U32_I       CMP_GT, P6, R31, 0, CTRL_ALU(1)             ; P6 = (n_iter > 1)
    S_ISETP_U32_I       CMP_GT, P1, R31, 0, CTRL_YLD(12), PRED_P0   ; P1 = P0 && P6

    S_LDG_E_64_EF       R8,  R40, 0, CTRL_WR_RD_WAIT(3, 5, 0, 1)    ; W(0) lo2 -> bufA (bar 3)
    S_LDG_E_EF          R10, R42, 0, CTRL_WR_RD_WAIT(3, 5, 0, 1)    ; W(0) hi1 -> bufA (bar 3)
    S_LDG_E_U16_EF      R11, R44, 0, CTRL_WR_RD_WAIT(3, 5, 0, 2)    ; W(0) sc  -> R11  (arm>=2c!)
    ; Wait bar 5 (W(0) addr-read done in ~6c; W(0) stays in flight on bar 3!), advance ptrs to iter 1!
    S_IMAD_WIDE_U32_I   R40, R30, %2, R40, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R42, R30, %2, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R44, R30, %2, R44, CTRL_ALU(6)              ; >=6c before LDG addr use!
    S_LDG_E_64_EF       R12, R40, 0, CTRL_WR_RD_WAIT(4, 5, 0, 1), PRED_P6 ; W(1) lo2 -> bufB (bar 4)
    S_LDG_E_EF          R14, R42, 0, CTRL_WR_RD_WAIT(4, 5, 0, 1), PRED_P6 ; W(1) hi1 -> bufB (bar 4)
    S_LDG_E_U16_EF      R15, R44, 0, CTRL_WR_RD_WAIT(4, 5, 0, 1), PRED_P6 ; W(1) sc  -> R15  (bar 4)
    S_LDG_E_128         R36, R46, 0, CTRL_WR(5, 2), PRED_P0         ; X(0) -> R36..39 (bar 5, arm>=2c!)
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6), PRED_P6      ; rem = max(0, n_iter - 2)

.%1_lp:
    ; ==================== HALF A: consume bufA (R8..R11, bar 3) ====================
    ; Wait bar 5 (drains BOTH X(2k) write AND W(2k+1) addr-read!) -> STS X(2k) -> advance ALL ptrs!
    S_STS_128           R48, 0, R36, CTRL_RD_WAIT(5, 32, 1)
    S_IMAD_WIDE_U32_I   R40, R30, %2, R40, CTRL_ALU(1)              ; lo2_ptr -> iter 2k+2 (0 WAR!)
    S_IMAD_WIDE_U32_I   R42, R30, %2, R42, CTRL_ALU(1)              ; hi1_ptr -> iter 2k+2 (0 WAR!)
    S_IMAD_WIDE_U32_I   R44, R30, %2, R44, CTRL_ALU(1)              ; sc_ptr  -> iter 2k+2 (0 WAR!)
    S_IMAD_WIDE_U32_I   R46, R30, %3, R46, CTRL_ALU(1)              ; x_ptr   -> iter 2k+1 (0 WAR!)
    S_BAR_SYNC          CTRL_WAIT(32, 6)                            ; wait STS (bar 5) + sync CTA!
    S_LOP3_I            R48, R48, %4, LOP3_XOR, CTRL_ALU(1)         ; toggle s_x_st

    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)                  ; X_g0 -> R16..19 (bar 0)
    S_LDG_E_128         R36, R46, 0, CTRL_WR(5, 1), PRED_P1         ; X(2k+1) -> R36..39 (bar 5)

    ; Wait ONLY W(2k) (bar 3 = mask 8); broadcast scA & compute P2=(rem>0)
    S_PRMT_I            R11, R11, 0x1010, RZ, CTRL_WAIT_YLD(8, 1)   ; scA f16x2 (bar 3 waited!)
    S_ISETP_U32_I       CMP_GT, P2, R31, 0, CTRL_ALU(1)             ; P2 = next even iter exists?
    S_ISETP_U32_I       CMP_GT, P1, R31, 0, CTRL_ALU(1), PRED_P0    ; P1 = P0 && P2 (for Half B X!)

    ; Chunks 0, 1, 2 (shiftless lo2 + tucked LOP3/LDS; ping-pong R29/R59 -> 0 MIO addr WAR!)
    I3V2_UNPACK_AND_LDS R8,  R10, 0, R11, R20, 16, 2, 0, R29
    I3V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I3V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I3V2_UNPACK_AND_LDS R8,  R10, 1, R11, R16, 32, 0, 2, R59
    I3V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    I3V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I3V2_UNPACK_AND_LDS R9,  R10, 2, R11, R20, 48, 2, 2, R29
    I3V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I3V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Chunk 3 + tucked W(2k+2) prefetch -> bufA (bar 3, rd_bar 5, PRED_P2)
    I3V2_UNPACK_C3_AND_PREFETCH R9, R10, R8, R11, 3, PRED_P2, %4
    I3V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
    I3V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Exit cleanly on odd n_iter (wait HMMA bar 1)
    S_BRA               .%1_ep, PRED_NP6, CTRL_WAIT(2, 5)

    ; ==================== HALF B: consume bufB (R12..R15, bar 4) ====================
    ; Wait bar 5 (drains BOTH X(2k+1) write AND W(2k+2) addr-read!) -> STS X(2k+1) -> advance ALL ptrs!
    S_STS_128           R48, 0, R36, CTRL_RD_WAIT(5, 32, 1)
    S_IMAD_WIDE_U32_I   R40, R30, %2, R40, CTRL_ALU(1)              ; lo2_ptr -> iter 2k+3 (0 WAR!)
    S_IMAD_WIDE_U32_I   R42, R30, %2, R42, CTRL_ALU(1)              ; hi1_ptr -> iter 2k+3 (0 WAR!)
    S_IMAD_WIDE_U32_I   R44, R30, %2, R44, CTRL_ALU(1)              ; sc_ptr  -> iter 2k+3 (0 WAR!)
    S_IMAD_WIDE_U32_I   R46, R30, %3, R46, CTRL_ALU(1)              ; x_ptr   -> iter 2k+2 (0 WAR!)
    S_BAR_SYNC          CTRL_WAIT(32, 6)                            ; wait STS (bar 5) + sync CTA!
    S_LOP3_I            R48, R48, %4, LOP3_XOR, CTRL_ALU(1)         ; toggle s_x_st

    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)                  ; X_g0 -> R16..19 (bar 0)
    S_LDG_E_128         R36, R46, 0, CTRL_WR(5, 1), PRED_P1         ; X(2k+2) -> R36..39 (bar 5)

    ; Wait ONLY W(2k+1) (bar 4 = mask 16); broadcast scB & compute P6=(rem>0)
    S_PRMT_I            R15, R15, 0x1010, RZ, CTRL_WAIT_YLD(16, 1)  ; scB f16x2 (bar 4 waited!)
    S_ISETP_U32_I       CMP_GT, P6, R31, 0, CTRL_ALU(1)             ; P6 = next odd iter exists?
    S_ISETP_U32_I       CMP_GT, P1, R31, 0, CTRL_ALU(1), PRED_P0    ; P1 = P0 && P6 (for Half A X!)

    ; Chunks 0, 1, 2 (shiftless lo2 + tucked LOP3/LDS; ping-pong R29/R59 -> 0 MIO addr WAR!)
    I3V2_UNPACK_AND_LDS R12, R14, 0, R15, R20, 16, 2, 0, R29
    I3V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I3V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I3V2_UNPACK_AND_LDS R12, R14, 1, R15, R16, 32, 0, 2, R59
    I3V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    I3V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    I3V2_UNPACK_AND_LDS R13, R14, 2, R15, R20, 48, 2, 2, R29
    I3V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I3V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Chunk 3 + tucked W(2k+3) prefetch -> bufB (bar 4, rd_bar 5, PRED_P6)
    I3V2_UNPACK_C3_AND_PREFETCH R13, R14, R12, R15, 4, PRED_P6, %4
    I3V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
    I3V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Loop back to Half A iff P2 (W(2k+2) & X(2k+2) were prefetched!)
    S_BRA               .%1_lp, PRED_P2, CTRL_WAIT(2, 5)
%endmacro

; ============================================================================
; 1. k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70 (Split-Lane BM=16 Fused FFN SwiGLU)
;    cbuf0 ABI (identical to k_gemv_bn8_ffn_swiglu_i3g128_sm70):
;      0x160 u64 out_f16_va   0x168 u64 w0_va        0x170 u64 x_f16_va
;      0x178 u64 state_va     0x180 u32 M            0x184 u32 K (mult of 256)
;      0x188 u32 swap_gu      0x198 u32 B_imm        0x1a0 u64 w1_va
;    grid=(M/16, 1, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
;    SMEM[0x23F0] holds cached clamped B (disjoint from K-loop [0..0x1FFF] and
;    8w epilogue staging [0..0x23EF]!).
; ============================================================================
align 256
k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70:
    S_S2R               R29, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)              ; persistent tile_id
    S_S2R               R60, SR_LANEID,  CTRL_WR(2, 1)              ; persistent lane (0..31)
    %assign _i3z 0
    %rep 8
        S_MOV_I         _i3z, I3V2_F32_ZERO, CTRL_ALU(1)
        %assign _i3z (_i3z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 256)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 28, R58, CTRL_WAIT(23, 6)          ; tile_id*16 (wait S2R 0..2 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)                ; clamped B (1..8)

    ; Cache B -> SMEM[0x23F0] once on tid==0 (disjoint from [0..0x1FFF] & [0..0x23EF]!)
    S_ISETP_U32_I       CMP_EQ, P4, R29, 0, CTRL_YLD(13)
    S_STS               RZ, 0x23f0, R14, CTRL_RD(5, 2), PRED_P4

    S_SHF_R_U32_I       R31, R12, 8, CTRL_ALU(1)                    ; n_sb = K / 256
    S_SHF_R_U32_I       R61, R29, 5, CTRL_ALU(1)                    ; persistent warp_id (0..7)
    S_LOP3_I            R18, R29, 31, LOP3_AND, CTRL_ALU(6)         ; c32 (0..31)
    S_ISETP_U32_R       CMP_LT, P0, R61, R14, CTRL_ALU(1)           ; P0 = (tok < B)
    S_ISETP_U32_R       CMP_LT, P1, R61, R14, CTRL_ALU(1)           ; P1 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)

    ; x_ptr (R46:47)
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

    ; Zero-hole Split-Lane BM=16: P5 = ((lane & 8) == 0), src_slot = (half<<4)|((lane&16)>>1)|(lane&7)
    S_LOP3_I            R20, R60, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R60, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R60, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R58, 1,  LOP3_AND, CTRL_ALU(1)         ; half (0..1)
    S_SHF_R_U32_I       R23, R58, 1,  CTRL_ALU(4)                   ; bm = tile_id >> 1
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)             ; P5 -> w0
    S_SHF_R_U32_I       R24, R24, 1,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(1)               ; half << 4
    S_IMAD_R            R16, R23, R31, RZ, CTRL_ALU(4)              ; bm * n_sb
    S_LOP3_R            R28, R21, R24, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R28, R28, R22, LOP3_OR, CTRL_ALU(1)         ; src_slot (0..31)

    ; tile_base = (P5 ? w0_va : w1_va) + (bm * n_sb) * 3200
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)                     ; w0_va
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                     ; w1_va
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(6)
    S_SEL_R             R40, R20, R22, P5, CTRL_ALU(1)
    S_SEL_R             R41, R21, R23, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, I3V2_TILE_BYTES, R40, CTRL_ALU(6)

    I3V2_INIT_PTRS_AND_CONSTS R28, R61
    I3V2_2DEEP_KLOOP          fsi3v2, I3V2_TILE_BYTES, 512, 0x1000

.fsi3v2_ep:
    ; Fast 8w SwiGLU Epilogue (0 dead NOPs, 0 2nd global B load, 0 S2R reloads!)
    S_BAR_SYNC          CTRL_WAIT(63, 6)                            ; drain bars 0..5 + sync!
    S_LDS               R24, RZ, 0x23f0, CTRL_WR(0, 1)              ; cached B from SMEM[0x23F0]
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
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(1, 6)          ; wait B LDS (bar 0 -> R24)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P0, R61, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out_f16_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R21, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)                     ; swap_gu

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

    ; Exchange w1 (lanes 16..31) -> R32 of lanes 0..15 via SHFL.BFLY 16
    S_SHFL_BFLY         R32, R30, 16, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P4, R22, 0, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R33, R32, R30, P4, CTRL_ALU(1)              ; gate
    S_SEL_R             R34, R30, R32, P4, CTRL_ALU(6)              ; up

    ; Exact FP32 SiLU(gate) * up -> FP16 (0-ULP bit-exact vs legacy!)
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
; 2. k_gemv_bn8_i3g128_bm32_multi_v2_sm70 (1/2/3-Way Fused BM=32 Decode GEMV)
;    cbuf0 ABI (identical to k_gemv_bn8_i3g128_bm32_multi_sm70):
;      0x160 u64 Y0_va        0x168 u64 W0_va        0x170 u64 x_f16_va
;      0x178 u64 state_va     0x180 u32 M_total      0x184 u32 K (mult of 256)
;      0x188 u32 ldY0 (0->M)  0x18c u32 out_flag     0x190 u32 bm_split1 (0=1-way)
;      0x194 u32 bm_split2    0x198 u32 B_imm
;      0x1a0 u64 W1_va        0x1a8 u64 Y1_va        0x1b0 u32 ldY1   0x1b4 u32 ldY2
;      0x1b8 u64 W2_va        0x1c0 u64 Y2_va
;    grid=(M_total/32, 1, 1), blk=256 (8w), regs=64 (MaxR=R61), smem=0x2400
;    SMEM[0x23F0] holds cached clamped B (disjoint from [0..0x1FFF] & [0..0x23EF]!).
; ============================================================================
align 256
k_gemv_bn8_i3g128_bm32_multi_v2_sm70:
    S_S2R               R29, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)              ; persistent bm_glob
    S_S2R               R60, SR_LANEID,  CTRL_WR(2, 1)              ; persistent lane (0..31)
    %assign _i3z 0
    %rep 8
        S_MOV_I         _i3z, I3V2_F32_ZERO, CTRL_ALU(1)
        %assign _i3z (_i3z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 256)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M_total
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R17, RZ, 27, R58, CTRL_WAIT(23, 6)          ; bm_glob*32
    S_ISETP_U32_R       CMP_GE, P3, R17, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)

    ; Cache B -> SMEM[0x23F0] once on tid==0 (disjoint from [0..0x1FFF] & [0..0x23EF]!)
    S_ISETP_U32_I       CMP_EQ, P4, R29, 0, CTRL_YLD(13)
    S_STS               RZ, 0x23f0, R14, CTRL_RD(5, 2), PRED_P4

    S_SHF_R_U32_I       R31, R12, 8, CTRL_ALU(1)                    ; n_sb = K / 256

    ; 1/2/3-way projection select -> R40:41 = W_cur_va, R26 = local_bm
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)                     ; W0_va
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; bm_split1
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                     ; bm_split2
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                     ; W1_va
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(6)
    S_MOV_R             R26, R58, CTRL_ALU(1)                       ; local_bm = bm_glob
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R58, R20, CTRL_ALU(1), PRED_P2
    S_IADD3_I_NEGC      R27, R58, 0, R20, CTRL_YLD(12)
    S_SEL_R             R40, R22, R40, P2, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P2, CTRL_ALU(1)
    S_SEL_R             R26, R27, R26, P2, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1b8, CTRL_ALU(1)                     ; W2_va
    S_MOV_C0            R23, 0x1bc, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P3, R58, R21, CTRL_ALU(1), PRED_P3
    S_IADD3_I_NEGC      R27, R58, 0, R21, CTRL_YLD(12)
    S_SEL_R             R40, R22, R40, P3, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P3, CTRL_ALU(1)
    S_SEL_R             R26, R27, R26, P3, CTRL_ALU(6)

    ; X pointers & 0-bank-conflict SMEM addrs (preserves R26 = local_bm)
    S_SHF_R_U32_I       R61, R29, 5, CTRL_ALU(1)                    ; persistent warp_id (0..7)
    S_LOP3_I            R18, R29, 31, LOP3_AND, CTRL_ALU(6)         ; c32 (0..31)
    S_ISETP_U32_R       CMP_LT, P0, R61, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R61, R14, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)
    S_MOV_C0            R46, 0x170, CTRL_ALU(1)                     ; x_f16_va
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

    ; Weight tile base + contiguous 32-lane RD32 INT3 g=128 pointers
    S_IMAD_R            R16, R26, R31, RZ, CTRL_ALU(6)              ; local_bm * n_sb
    S_IMAD_WIDE_U32_I   R40, R16, I3V2_TILE_BYTES, R40, CTRL_ALU(6)
    I3V2_CALC_SLOT      R28, R60, R25, R26, R27
    I3V2_INIT_PTRS_AND_CONSTS R28, R61
    I3V2_2DEEP_KLOOP          i3mv2, I3V2_TILE_BYTES, 512, 0x1000

.i3mv2_ep:
    ; Fast 8w Multi-Proj Epilogue (0 dead NOPs, 0 2nd global B load, 0 S2R reloads!)
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_LDS               R24, RZ, 0x23f0, CTRL_WR(0, 1)              ; cached B from SMEM[0x23F0]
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
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(1, 6)          ; wait B LDS (bar 0 -> R24)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P0, R61, R24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)                     ; out_flag
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; Y0_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R25, 0x188, CTRL_ALU(1)                     ; ldY0
    S_MOV_C0            R28, 0x180, CTRL_ALU(6)                     ; M_total
    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_YLD(13)
    S_SEL_R             R25, R25, R28, P3, CTRL_ALU(1)
    S_MOV_R             R26, R58, CTRL_ALU(1)                       ; local_bm = bm_glob
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; bm_split1
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                     ; bm_split2
    S_MOV_C0            R34, 0x1a8, CTRL_ALU(1)                     ; Y1_va
    S_MOV_C0            R35, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b0, CTRL_ALU(6)                     ; ldY1
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R58, R20, CTRL_ALU(1), PRED_P2
    S_IADD3_I_NEGC      R39, R58, 0, R20, CTRL_YLD(12)
    S_SEL_R             R16, R34, R16, P2, CTRL_ALU(1)
    S_SEL_R             R17, R35, R17, P2, CTRL_ALU(1)
    S_SEL_R             R25, R38, R25, P2, CTRL_ALU(1)
    S_SEL_R             R26, R39, R26, P2, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1c0, CTRL_ALU(1)                     ; Y2_va
    S_MOV_C0            R35, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b4, CTRL_ALU(6)                     ; ldY2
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

    S_IMAD_I            R26, R26, 32, R60, CTRL_ALU(6)              ; row = local_bm*32 + lane
    S_IMAD_R            R31, R61, R25, R26, CTRL_ALU(6)             ; b * ldY_cur + row
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .i3mv2_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.i3mv2_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3. k_gemv_bn8_i3g128_16w_v2_sm70 (16-Warp 512-Thr BM=32 K_STEP=512 INT3 g=128)
;    cbuf0 ABI (identical to k_gemv_bn8_i3g128_16w_sm70):
;      0x160 u64 out_va       0x168 u64 w_va         0x170 u64 x_f16_va
;      0x178 u64 state_va     0x180 u32 M            0x184 u32 K (mult of 512)
;      0x188 u32 out_stride   0x18c u32 out_flag     0x198 u32 B_imm
;    grid=(M/32, 1, 1), blk=512 (16w), regs=64 (MaxR=R61), smem=0x4800
;    SMEM[0x47F0] holds cached clamped B (disjoint from K-loop [0..0x3FFF] and
;    16w epilogue staging [0..0x47EF]!). Handles both even & odd n_pair (e.g.
;    L0..47 ffn_down K=8704 -> n_pair=17!).
; ============================================================================
align 256
k_gemv_bn8_i3g128_16w_v2_sm70:
    S_S2R               R29, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..511)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)              ; persistent bm (EVEN reg!)
    S_S2R               R60, SR_LANEID,  CTRL_WR(2, 1)              ; persistent lane (0..31)
    %assign _i3z 0
    %rep 8
        S_MOV_I         _i3z, I3V2_F32_ZERO, CTRL_ALU(1)
        %assign _i3z (_i3z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 512)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R18, RZ, 27, R58, CTRL_WAIT(23, 6)          ; bm*32
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)

    ; Cache B -> SMEM[0x47F0] once on tid==0 (disjoint from [0..0x3FFF] & [0..0x47EF]!)
    S_ISETP_U32_I       CMP_EQ, P4, R29, 0, CTRL_YLD(13)
    S_STS               RZ, 0x47f0, R14, CTRL_RD(5, 2), PRED_P4

    S_SHF_R_U32_I       R15, R12, 8, CTRL_ALU(1)                    ; n_sb   = K / 256
    S_SHF_R_U32_I       R31, R12, 9, CTRL_ALU(1)                    ; n_pair = K / 512
    S_SHF_R_U32_I       R61, R29, 5, CTRL_ALU(1)                    ; persistent warp_id (0..15)
    S_LOP3_I            R18, R29, 31, LOP3_AND, CTRL_ALU(6)         ; c32 (0..31)
    S_LOP3_I            R17, R61, 7,  LOP3_AND, CTRL_ALU(1)         ; w_loc  = warp_id & 7 (0..7)
    S_SHF_R_U32_I       R25, R61, 3,  CTRL_ALU(6)                   ; w_half = warp_id >> 3 (0 or 1)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)           ; P0 = (w_loc < B)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)           ; P1 = (w_loc < B)
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)

    ; x_ptr (R46:47) = x_f16_va + (w_loc*K + w_half*256 + c32*8)*2
    S_MOV_C0            R46, 0x170, CTRL_ALU(1)
    S_MOV_C0            R47, 0x174, CTRL_ALU(1)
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

    ; tile_base = w_va + (bm * n_sb + w_half) * 3200
    S_IMAD_R            R16, R58, R15, R25, CTRL_ALU(1)             ; E, O, O -> 0 bank conflict!
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, I3V2_TILE_BYTES, R40, CTRL_ALU(1)
    I3V2_CALC_SLOT      R28, R60, R25, R26, R27
    I3V2_INIT_PTRS_AND_CONSTS R28, R17
    I3V2_2DEEP_KLOOP          i3w16v2, (I3V2_TILE_BYTES * 2), 1024, 0x2000

.i3w16v2_ep:
    ; Fast 16w K-Reduction Epilogue (0 dead NOPs, 0 2nd global B load, 0 S2R reloads,
    ; 4-bar overlapped 16x LDS, exact 0-ULP (w0..7)+(w8..15) summation order!)
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_LDS               R24, RZ, 0x47f0, CTRL_WR(0, 1)              ; cached B from SMEM[0x47F0]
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
    S_IADD3_R           R15, R15, R13, RZ, CTRL_WAIT(1, 6)          ; wait B LDS (bar 0 -> R24)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_R       CMP_GE, P2, R61, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)                     ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(6)                     ; out_flag
    S_IMAD_I            R26, R58, 32, R60, CTRL_ALU(6)              ; row = bm*32 + lane
    S_ISETP_U32_R       CMP_GE, P2, R26, R20, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(1)              ; ldY

    ; Issue ALL 16 S_LDS back-to-back across 4 bars (0..3 -> 100% overlapped MIO!)
    S_SHL_I             R27, R60, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R61, 144, R27, CTRL_ALU(6)
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)             ; w0
    S_LDS               R31, R27, 0x0480, CTRL_WR(0, 1)             ; w1
    S_LDS               R32, R27, 0x0900, CTRL_WR(0, 1)             ; w2
    S_LDS               R33, R27, 0x0d80, CTRL_WR(0, 1)             ; w3
    S_LDS               R34, R27, 0x1200, CTRL_WR(1, 1)             ; w4
    S_LDS               R35, R27, 0x1680, CTRL_WR(1, 1)             ; w5
    S_LDS               R36, R27, 0x1b00, CTRL_WR(1, 1)             ; w6
    S_LDS               R37, R27, 0x1f80, CTRL_WR(1, 1)             ; w7
    S_LDS               R12, R27, 0x2400, CTRL_WR(2, 1)             ; w8
    S_LDS               R13, R27, 0x2880, CTRL_WR(2, 1)             ; w9
    S_LDS               R14, R27, 0x2d00, CTRL_WR(2, 1)             ; w10
    S_LDS               R15, R27, 0x3180, CTRL_WR(2, 1)             ; w11
    S_LDS               R24, R27, 0x3600, CTRL_WR(3, 1)             ; w12
    S_LDS               R25, R27, 0x3a80, CTRL_WR(3, 1)             ; w13
    S_LDS               R28, R27, 0x3f00, CTRL_WR(3, 1)             ; w14
    S_LDS               R29, R27, 0x4380, CTRL_WR(3, 2)             ; w15

    ; Exact 0-ULP summation tree matching k_gemv_bn8_i3g128_16w_sm70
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
    S_BRA               .i3w16v2_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.i3w16v2_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
