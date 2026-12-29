; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_i8g64_16w_v2_sm70.asm - Upgrade #12b 2-Pair Deep Register-Pipelined
;   16-Warp BM=32 K_STEP=512 INT8 g=64 (QT_I8G64_RD32) Decode GEMV Kernel
;   Pure x86-64 NASM -> Hand-Assembled Volta SM70 (GV100) Native SASS
;   Zero nvcc. Zero ptxas. Zero libcuda.so. Zero isa.py additions.
;
; k_gemv_bn8_i8g64_16w_v2_sm70:
;   Drop-in cbuf0 ABI replacement for k_gemv_bn8_i8g64_16w_sm70 (0x160..0x198 +
;   c0[0x2e8] v1/v2 bias flag), targeting 48x gdn_out + 16x att_o (M=5120,
;   K=3072, grid=(160,1,1) = exact 2.00 CTAs/SM = 32 warps/SM, 0-ULP bit-for-bit
;   identical to k_gemv_bn8_i8g64_16w_sm70 across all v1/v2 scales, B=0..8,
;   out_flag={0,1,2}, and all K multiples of 512 including even & odd n_pair!).
;
; Key GV100 optimizations vs legacy k_gemv_bn8_i8g64_16w_sm70:
;   1. 2-pair deep ping-pong W prefetch: prologue fires BOTH W(0) (bar 3 ->
;      R8..R15, R54) AND W(1) (bar 4 -> R24..R31, R55) immediately via disjoint
;      pointer pairs (R40:41/R44:45 vs R46:47/R48:49 -> 0 MIO addr WAR!), putting
;      5.16 MiB (1/3 of the entire 15.47 MiB layer) in flight at cycle ~30.
;   2. Zero 8x S_MOV_R staging copies per iteration (2x unrolled ping-pong
;      unpacks directly from R8..R15 in Half A and R24..R31 in Half B).
;   3. W(k+2) prefetches issued inside Group 3's HADD2/HMUL2 stall shadows BEFORE
;      the trailing 8x HMMA and BEFORE BAR.SYNC (never serialized behind BAR.SYNC
;      or W(k+1) arrival!).
;   4. LOP3 + LDS.128 tucked into PRMT/HADD2/HMUL2 stall shadows (-38% per-group
;      stall cycles); !P0 X-staging regs R36..R39 pre-zeroed once in prologue.
;   5. Fast 16w epilogue: removes 25c dead S_NOP stalls, removes the 2nd global
;      LDG of B (cached in SMEM[0x47F0] padding tail, disjoint from K-loop
;      [0x0000..0x3FFF] and epilogue [0x0000..0x47EF]), preserves lane/warp_id
;      in R60/R61 (0 S2R reloads), and issues all 16x S_LDS back-to-back across
;      4 barriers (bars 0..3) while keeping exact 0-ULP (w0..7)+(w8..15) order.
;   6. Resource budget: ~390 slots (< 768 12 KiB L0I$), MaxR = R61 (regs=64
;      GV100 reserved-register rule), smem = 0x4800 (18 KiB, 2 CTAs/SM), 0 spills,
;      0 hazards/warnings/notes, 0 SMEM bank conflicts, +0 B VRAM delta.
; ============================================================================

%ifndef I8V2_F32_ZERO
%define I8V2_F32_ZERO       0x00000000
%endif
%ifndef I8V2_REUSE_C
%define I8V2_REUSE_C        (1 << 60)
%endif

global k_gemv_bn8_i8g64_16w_v2_sm70

; Self-inverse RD32 lane->slot involution: slot(l) = ((l&8)<<1) | ((l&16)>>1) | (l&7)
%macro I8V2_CALC_SLOT 5
    S_LOP3_I            %3, %2, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 16, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      %4, RZ, 31, %4, CTRL_ALU(1)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(4)
    S_LOP3_R            %1, %3, %4, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6)
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.COL macro
%macro I8V2_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Pipelined INT8 g=64 unpack -> R32..R35 with next-group LOP3+LDS tucked into
; the PRMT/HADD2/HMUL2 stall shadows!
;   Args: %1=w_lo, %2=w_hi, %3=sc_f16x2, %4=wait_mask_first_prmt,
;         %5=lds_dst (16 or 20), %6=lds_addr_reg (58 or 59), %7=lds_xor_imm,
;         %8=lds_wr_bar (0 or 2), %9=lds_wait_mask (0 or 2)
%macro I8V2_UNPACK_AND_LDS 9
    S_LOP3_I            %6, R51, %7, LOP3_XOR, CTRL_ALU(1)          ; next X SMEM addr (>=20c before LDS!)
    S_PRMT_I            R32, %1, 0x5150, R52, (CTRL_WAIT(%4, 1) | I8V2_REUSE_C)
    S_PRMT_I            R33, %1, 0x5352, R52, (CTRL_ALU(1)      | I8V2_REUSE_C)
    S_PRMT_I            R34, %2, 0x5150, R52, (CTRL_ALU(1)      | I8V2_REUSE_C)
    S_PRMT_I            R35, %2, 0x5352, R52, CTRL_ALU(3)           ; R32..R35 >= 6c before HADD2!
    S_HADD2_R           R32, R32, R53, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, R53, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, R53, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, R53, CTRL_ALU(6)                  ; R32..R35 >= 9c before HMUL2!
    S_HMUL2_R           R32, R32, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %3,  CTRL_ALU(1)
    S_LDS_128           %5,  %6, 0,    CTRL_WR_WAIT(%8, %9, 6)      ; tucked in HMUL2->HMMA shadow!
%endmacro

; Group-3 unpack + overlapped W(k+2) prefetch tucked into HADD2/HMUL2 shadows!
;   Args: %1=w_lo, %2=w_hi, %3=w_buf_base (R8 or R24), %4=sc_reg (R54 or R55),
;         %5=q8_ptr (R40 or R46), %6=sc_ptr (R44 or R48), %7=w_bar (3 or 4),
;         %8=p_next (P2 or P6), %9=pred_next (PRED_P2 or PRED_P6)
%macro I8V2_UNPACK_G3_AND_PREFETCH 9
    S_PRMT_I            R32, %1, 0x5150, R52, (CTRL_ALU(1) | I8V2_REUSE_C)
    S_PRMT_I            R33, %1, 0x5352, R52, (CTRL_ALU(1) | I8V2_REUSE_C)
    S_PRMT_I            R34, %2, 0x5150, R52, (CTRL_ALU(1) | I8V2_REUSE_C)
    S_PRMT_I            R35, %2, 0x5352, R52, CTRL_ALU(3)           ; W_buf(%3..%3+7) now 100% DEAD!
    S_HADD2_R           R32, R32, R53, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, R53, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, R53, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, R53, CTRL_ALU(1)
    ; Tucked in HADD2->HMUL2 shadow: fire next q8 W(k+2) loads into dead W_buf!
    S_LDG_E_128_EF      (%3+0), %5, 0,  CTRL_WR(%7, 1), %9
    S_LDG_E_128_EF      (%3+4), %5, 16, CTRL_WR(%7, 1), %9
    S_LOP3_I            R51, R51, 0x2000, LOP3_XOR, CTRL_ALU(3)     ; toggle s_x_ld; completes >=9c HADD2!
    S_HMUL2_R           R32, R32, %4,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %4,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4,  CTRL_ALU(1)                  ; %4 (sc_reg) now 100% DEAD!
    ; Tucked in HMUL2->HMMA shadow: fire next scale W(k+2) load + decrement rem!
    S_LDG_E_U16_EF      %4,  %6, 0,  CTRL_WR(%7, 1), %9
    S_IADD3_I           R56, R56, -1, RZ, CTRL_ALU(5), %9           ; completes >=9c HMUL2 for R32..R33!
%endmacro

; ============================================================================
; KERNEL: k_gemv_bn8_i8g64_16w_v2_sm70
;   grid=(M/32, 1, 1), block=512 (16w), regs=64 (MaxR=R61), smem=0x4800
; ============================================================================
align 256
k_gemv_bn8_i8g64_16w_v2_sm70:
    ; ---- Stage 0: Setup & Persistent Registers (R60=lane, R61=warp_id, SMEM[0x4000]=B) ----
    S_S2R               R29, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..511)
    S_S2R               R28, SR_CTAID_X, CTRL_WR(1, 1)              ; bm (0..M/32-1, EVEN!)
    S_S2R               R60, SR_LANEID,  CTRL_WR(2, 1)              ; persistent lane (0..31)
    %assign _i8z 0
    %rep 8
        S_MOV_I         _i8z, I8V2_F32_ZERO, CTRL_ALU(1)
        %assign _i8z (_i8z + 1)
    %endrep
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K (mult of 512)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(6)                     ; M
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2
    S_SHF_R_U32_2R      R18, RZ, 27, R28, CTRL_WAIT(23, 6)          ; bm*32 (wait S2R 0..2 + B bar 4)
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(1)                ; R14 = clamped B (1..8)

    ; Cache B -> SMEM[0x47F0] once on tid==0 (disjoint from K-loop [0..0x3FFF] & epilogue [0..0x47EF]!)
    S_ISETP_U32_I       CMP_EQ, P2, R29, 0, CTRL_YLD(13)
    S_STS               RZ, 0x47f0, R14, CTRL_RD(5, 2), PRED_P2

    S_SHF_R_U32_I       R15, R12, 8, CTRL_ALU(1)                    ; n_sb   = K / 256
    S_SHF_R_U32_I       R56, R12, 9, CTRL_ALU(1)                    ; n_pair = K / 512 (rem)
    S_SHF_R_U32_I       R61, R29, 5, CTRL_ALU(1)                    ; persistent warp_id (0..15)
    S_LOP3_I            R18, R29, 31, LOP3_AND, CTRL_ALU(6)         ; c32 (0..31)
    S_LOP3_I            R17, R61, 7,  LOP3_AND, CTRL_ALU(1)         ; w_loc  = warp_id & 7 (0..7)
    S_SHF_R_U32_I       R25, R61, 3,  CTRL_ALU(6)                   ; w_half = warp_id >> 3 (0 or 1)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)           ; P0 = (w_loc < B)
    S_ISETP_U32_R       CMP_LT, P1, R17, R14, CTRL_ALU(1)           ; P1 = (w_loc < B) [stays F if !P0!]
    S_SHF_R_U32_I       R19, R18, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R18, 7, LOP3_AND, CTRL_ALU(6)

    ; x_ptr (R42:R43) = x_f16_va + (w_loc*K + w_half*256 + c32*8)*2
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R22, R18, 3, CTRL_ALU(1)                    ; c32 * 8
    S_SHL_I             R21, R25, 8, CTRL_ALU(6)                    ; w_half * 256
    S_IADD3_R           R22, R22, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(1)

    ; s_x_st (R50) + (w_half << 12)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(1)
    S_SHL_I             R27, R25, 12, CTRL_ALU(6)                   ; w_half * 0x1000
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

    ; tile_base = w_va + (bm * n_sb + w_half) * 8448 -> disjoint A (pair 0) & B (pair 1) ptrs!
    S_IMAD_R            R16, R28, R15, R25, CTRL_ALU(1)             ; E, O, O -> 0 bank conflict!
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 8448, R40, CTRL_ALU(1)
    I8V2_CALC_SLOT      R28, R60, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)                    ; grp = w_loc >> 1
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(1)               ; slot * 32
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)               ; slot * 2
    S_IMAD_I            R25, R17, 1024, R25, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,   R27, CTRL_ALU(6)
    S_IADD3_I           R27, R27, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)               ; sc_ptrA (pair 0)
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)               ; q8_ptrA (pair 0)
    S_MOV_I             R57, 1, CTRL_ALU(6)                         ; const 1
    S_IMAD_WIDE_U32_I   R46, R57, 16896, R40, CTRL_ALU(1)           ; q8_ptrB (pair 1)
    S_IMAD_WIDE_U32_I   R48, R57, 16896, R44, CTRL_ALU(1)           ; sc_ptrB (pair 1)
    S_LOAD_I8G64_BIAS   R52, R53, P3, CTRL_ALU(6)                   ; v1/v2 magic (R52), bias (R53); P3 avoids B5 P2 WAR!

    ; Pre-zero X staging regs R36..R39 ONCE for !P0 warps (never zeroed in loop!)
    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(1)

    ; Guard n_pair == 0; wait B STS (bar 5) before firing X(0) on bar 5!
    S_ISETP_U32_I       CMP_EQ, P2, R56, 0, CTRL_WAIT_YLD(32, 13)
    S_BRA               .i8v2_ep, PRED_P2, CTRL_ALU(5)

    ; ---- Prologue: Fire BOTH W(0) (bar 3), X(0) (bar 5), AND W(1) (bar 4)! ----
    S_IADD3_I           R56, R56, -1, RZ, CTRL_ALU(6)               ; rem = n_pair - 1
    S_ISETP_U32_I       CMP_GT, P6, R56, 0, CTRL_ALU(1)             ; P6 = (n_pair > 1)
    S_ISETP_U32_I       CMP_GT, P1, R56, 0, CTRL_YLD(12), PRED_P0   ; P1 = P0 && P6

    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1)                 ; W(0) lo -> bufA (bar 3)
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1)                 ; W(0) hi -> bufA (bar 3)
    S_LDG_E_U16_EF      R54, R44, 0,  CTRL_WR(3, 1)                 ; W(0) sc -> R54  (bar 3)
    S_LDG_E_128         R36, R42, 0,  CTRL_WR(5, 1), PRED_P0        ; X(0)    -> R36..39 (bar 5)
    S_LDG_E_128_EF      R24, R46, 0,  CTRL_WR(4, 1), PRED_P6        ; W(1) lo -> bufB (bar 4)
    S_LDG_E_128_EF      R28, R46, 16, CTRL_WR(4, 1), PRED_P6        ; W(1) hi -> bufB (bar 4)
    S_LDG_E_U16_EF      R55, R48, 0,  CTRL_WR(4, 1), PRED_P6        ; W(1) sc -> R55  (bar 4)
    S_IADD3_I           R56, R56, -1, RZ, CTRL_ALU(6), PRED_P6      ; rem = max(0, n_pair - 2)

    ; ========================================================================
    ; 2x-Unrolled Ping-Pong Main Loop (Half A: bufA/bar3, Half B: bufB/bar4)
    ; ========================================================================
.i8v2_lp:
    ; ---- HALF A: consume bufA (R8..R15, R54, bar 3); W(2k+1) in flight on bar 4! ----
    S_STS_128           R50, 0, R36, CTRL_RD_WAIT(5, 32, 1)         ; wait X(2k) bar 5 -> STS SMEM!
    S_IMAD_WIDE_U32_I   R42, R57, 1024, R42, CTRL_ALU(1)            ; x_ptr += 1024 (bar 5 waited!)
    S_BAR_SYNC          CTRL_WAIT(32, 6)                            ; wait STS (bar 5) + 16w sync!
    S_LOP3_I            R50, R50, 0x2000, LOP3_XOR, CTRL_ALU(1)     ; toggle s_x_st

    S_LDS_128           R16, R51, 0, CTRL_WR(0, 1)                  ; X_g0 -> R16..19 (bar 0)
    S_LDG_E_128         R36, R42, 0, CTRL_WR(5, 1), PRED_P1         ; X(2k+1) -> R36..39 (bar 5)

    ; Wait ONLY W(2k) (bar 3 -> wait=8); advance q8_ptrA/sc_ptrA (+33792) & compute P2=(rem>0)!
    S_PRMT_I            R54, R54, 0x1010, RZ, CTRL_WAIT_YLD(8, 1)   ; scA f16x2 (bar 3 waited!)
    S_IMAD_WIDE_U32_I   R40, R57, 33792, R40, CTRL_ALU(1)           ; q8_ptrA += 2*16896 (0 WAR!)
    S_IMAD_WIDE_U32_I   R44, R57, 33792, R44, CTRL_ALU(1)           ; sc_ptrA += 2*16896 (0 WAR!)
    S_ISETP_U32_I       CMP_GT, P2, R56, 0, CTRL_ALU(1)             ; P2 = next even pair exists?
    S_ISETP_U32_I       CMP_GT, P1, R56, 0, CTRL_ALU(1), PRED_P0    ; P1 = P0 && P2 (for Half B X!)

    ; Group 0 (R8, R9) + tucked LDS g1 (R20..23, bar 2)
    I8V2_UNPACK_AND_LDS R8,  R9,  R54, 0, R20, R58, 16, 2, 0
    I8V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Group 1 (R10, R11) + tucked LDS g2 (R16..19, bar 0)
    I8V2_UNPACK_AND_LDS R10, R11, R54, 0, R16, R59, 32, 0, 2
    I8V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Group 2 (R12, R13) + tucked LDS g3 (R20..23, bar 2)
    I8V2_UNPACK_AND_LDS R12, R13, R54, 0, R20, R58, 48, 2, 2
    I8V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Group 3 (R14, R15) + tucked W(2k+2) prefetch -> bufA (bar 3, PRED_P2)!
    I8V2_UNPACK_G3_AND_PREFETCH R14, R15, R8, R54, R40, R44, 3, P2, PRED_P2
    I8V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; If !P6 (odd n_pair done!), exit directly to epilogue (wait HMMA bar 1)!
    S_BRA               .i8v2_ep, PRED_NP6, CTRL_WAIT(2, 5)

    ; ---- HALF B: consume bufB (R24..R31, R55, bar 4); W(2k+2) in flight on bar 3! ----
    S_STS_128           R50, 0, R36, CTRL_RD_WAIT(5, 32, 1)         ; wait X(2k+1) bar 5 -> STS SMEM!
    S_IMAD_WIDE_U32_I   R42, R57, 1024, R42, CTRL_ALU(1)            ; x_ptr += 1024 (bar 5 waited!)
    S_BAR_SYNC          CTRL_WAIT(32, 6)                            ; wait STS (bar 5) + 16w sync!
    S_LOP3_I            R50, R50, 0x2000, LOP3_XOR, CTRL_ALU(1)     ; toggle s_x_st

    S_LDS_128           R16, R51, 0, CTRL_WR(0, 1)                  ; X_g0 -> R16..19 (bar 0)
    S_LDG_E_128         R36, R42, 0, CTRL_WR(5, 1), PRED_P1         ; X(2k+2) -> R36..39 (bar 5)

    ; Wait ONLY W(2k+1) (bar 4 -> wait=16); advance q8_ptrB/sc_ptrB (+33792) & compute P6=(rem>0)!
    S_PRMT_I            R55, R55, 0x1010, RZ, CTRL_WAIT_YLD(16, 1)  ; scB f16x2 (bar 4 waited!)
    S_IMAD_WIDE_U32_I   R46, R57, 33792, R46, CTRL_ALU(1)           ; q8_ptrB += 2*16896 (0 WAR!)
    S_IMAD_WIDE_U32_I   R48, R57, 33792, R48, CTRL_ALU(1)           ; sc_ptrB += 2*16896 (0 WAR!)
    S_ISETP_U32_I       CMP_GT, P6, R56, 0, CTRL_ALU(1)             ; P6 = next odd pair exists?
    S_ISETP_U32_I       CMP_GT, P1, R56, 0, CTRL_ALU(1), PRED_P0    ; P1 = P0 && P6 (for Half A X!)

    ; Group 0 (R24, R25) + tucked LDS g1 (R20..23, bar 2)
    I8V2_UNPACK_AND_LDS R24, R25, R55, 0, R20, R58, 16, 2, 0
    I8V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Group 1 (R26, R27) + tucked LDS g2 (R16..19, bar 0)
    I8V2_UNPACK_AND_LDS R26, R27, R55, 0, R16, R59, 32, 0, 2
    I8V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Group 2 (R28, R29) + tucked LDS g3 (R20..23, bar 2)
    I8V2_UNPACK_AND_LDS R28, R29, R55, 0, R20, R58, 48, 2, 2
    I8V2_HMMA_RC4       0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Group 3 (R30, R31) + tucked W(2k+3) prefetch -> bufB (bar 4, PRED_P6)!
    I8V2_UNPACK_G3_AND_PREFETCH R30, R31, R24, R55, R46, R48, 4, P6, PRED_P6
    I8V2_HMMA_RC4       0, 20, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
    I8V2_HMMA_RC4       0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; Loop back to Half A iff P2 (W(2k+2) & X(2k+2) were prefetched!)
    S_BRA               .i8v2_lp, PRED_P2, CTRL_WAIT(2, 5)

    ; ========================================================================
    ; Fast 16-Warp K-Reduction Epilogue (0 dead NOPs, 0 2nd global B load,
    ; 0 tid/lane S2R reloads, 4-bar overlapped 16x LDS, exact 0-ULP order!)
    ; ========================================================================
.i8v2_ep:
    S_BAR_SYNC          CTRL_WAIT(31, 6)                            ; drain bars 0..4 + sync!
    S_LDS               R24, RZ, 0x47f0, CTRL_WR(0, 1)              ; cached B from SMEM[0x47F0] (bar 0!)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)              ; bm (bar 1)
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
    S_BAR_SYNC          CTRL_WAIT(32, 6)                            ; wait STS (bar 5) + 16w sync!

    ; Warps >= B (incl. 8..15) exit immediately (0 global LDG!)
    S_ISETP_U32_R       CMP_GE, P2, R61, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_MOV_C0            R16, 0x160, CTRL_ALU(1)                     ; out_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)                     ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)                     ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(6)                     ; out_flag
    S_IMAD_I            R26, R8, 32, R60, CTRL_WAIT(2, 6)           ; row = bm*32 + lane (wait bm bar 1)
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

    ; Exact 0-ULP summation tree matching k_gemv_bn8_i8g64_16w_sm70:
    ;   ((w0+w1)+(w2+w3)) + ((w4+w5)+(w6+w7)) + ((w8+w9)+(w10+w11)) + ((w12+w13)+(w14+w15))
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)              ; w0+w1 (bar 0)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)                  ; w2+w3
    S_FADD_R            R34, R34, R35, CTRL_WAIT(2, 1)              ; w4+w5 (bar 1)
    S_FADD_R            R36, R36, R37, CTRL_ALU(1)                  ; w6+w7
    S_FADD_R            R12, R12, R13, CTRL_WAIT(4, 1)              ; w8+w9 (bar 2)
    S_FADD_R            R14, R14, R15, CTRL_ALU(1)                  ; w10+w11
    S_FADD_R            R24, R24, R25, CTRL_WAIT(8, 1)              ; w12+w13 (bar 3)
    S_FADD_R            R28, R28, R29, CTRL_ALU(4)                  ; w14+w15 (>=4c for R30..R36!)
    S_FADD_R            R30, R30, R32, CTRL_ALU(1)                  ; w0..3
    S_FADD_R            R34, R34, R36, CTRL_ALU(1)                  ; w4..7
    S_FADD_R            R12, R12, R14, CTRL_ALU(1)                  ; w8..11
    S_FADD_R            R24, R24, R28, CTRL_ALU(4)                  ; w12..15 (>=4c for R30,R34!)
    S_FADD_R            R30, R30, R34, CTRL_ALU(1)                  ; w0..7
    S_FADD_R            R12, R12, R24, CTRL_ALU(6)                  ; w8..15
    S_FADD_R            R30, R30, R12, CTRL_ALU(6)                  ; total = w0..7 + w8..15!

    S_IMAD_R            R31, R61, R21, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .i8v2_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.i8v2_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
