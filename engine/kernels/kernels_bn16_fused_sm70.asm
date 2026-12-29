; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_bn16_fused_sm70.asm - Pipelined BN=16 V100-FP6 (E2M3) RD32 GEMM,
;   Fused gate+up+SwiGLU -> FP16, and 1/2/3-Way BM=32 Multi-Projection GEMV
;   for NVIDIA Volta SM70 (GV100: Tesla V100).
;   Pure NASM -> Native Volta SM70 SASS Machine Code (zero nvcc/ptxas/libc).
;
; Three Standalone, Co-Include-Safe Volta SM70 Kernels (100% BN16F_-prefixed):
;
;   1. k_gemv_bn16_hmma_vfp6_pipe_sm70
;      - Drop-in pipelined replacement for k_gemv_bn16_hmma_vfp6_sm70.
;      - Eliminates the un-pipelined X_g0/X_g1 activation load stall (overlaps
;        1-SB-ahead X_g0, X_g1, and W .EF.SYS prefetch with all 4 HMMA.884
;        chunks) AND eliminates inter-chunk LDS/HMMA drain via ping-pong LDS
;        buffers (R16..R23 <-> R24..R31), CTRL_REUSE_B across C0/C1, rolling
;        x_ptr_g1 (R54:55), one-time prologue OOB zeroing, and trailing
;        epilogue BAR.SYNC elimination.
;      - Tile: QT_VFP6_RD32 = 120 (6,400 B per [32 x 256] tile, K % 256 == 0).
;      - Grid: (M_eff / 32, split_k, 1), Block: 256 (8 warps),
;        Regs: 80 (MaxR = R77 <= 77, +2 ITS = 80), SMEM: 0x4000 (16.00 KiB),
;        Occupancy: 3 CTAs/SM = 24 warps/SM (37.5%) under 0x11 64 KiB carveout.
;      - Exact cbuf0 ABI (0x160..0x198):
;          0x160 u64 out_va      [B, out_stride] (or [split_k, B, out_stride] FP32)
;          0x168 u64 w_va        QT_VFP6_RD32 weight slab
;          0x170 u64 x_f16_va    [B, K] FP16 activations
;          0x178 u64 state_va    optional ACT_STATE_OFF (!=0 overrides B=[+16])
;          0x180 u32 M           full local output rows (multiple of 32)
;          0x184 u32 K           input columns (multiple of 256; K<256 -> 0 SBs)
;          0x188 u32 out_stride  output row stride in elements (0 -> M_eff)
;          0x18c u32 out_flag    0=FP32 write, 1=FP32 accum, 2=FP16 write (sk==1)
;          0x190 u32 split_k     split-K factor (>=1; <=1 treated as 1)
;          0x194 u32 M_active    active rows (0 -> M; clamps <= M)
;          0x198 u32 B_imm       immediate active batch B (1..16; state_va==0)
;
;   2. k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70
;      - Fused gate_proj + up_proj + exact FP32 SiLU(gate)*up -> FP16 directly
;        in registers for B in [1..16] (reads X ONCE instead of twice; removes
;        separate up_proj + swiglu QMDs and intermediate FP32 HBM2 traffic).
;      - Zero-Hole Split-Lane BM=16 RD32 mapping: lanes (l&8)==0 load 16
;        contiguous slots of w0_va; lanes (l&8)!=0 load 16 contiguous slots of
;        w1_va. Shares the identical double-buffered X+W + ping-pong LDS K-loop.
;      - Exact FP32 SiLU(g)*u = (g * rcp(1 + exp2(g * -log2(e)))) * u -> FP16.
;      - Grid: (M / 16, 1, 1) [544 CTAs = 97.1% wave @ M=8704], Block: 256 (8w),
;        Regs: 80 (MaxR = R77 <= 77, +2 ITS = 80), SMEM: 0x4000 (16.00 KiB),
;        Occupancy: 3 CTAs/SM = 24 warps/SM (37.5%) under 0x11 64 KiB carveout.
;      - Exact drop-in cbuf0 ABI matching k_gemv_bn8_ffn_swiglu_vfp6_sm70:
;          0x160 u64 out_f16_va  [B, M] FP16 output (must NOT alias x_f16_va!)
;          0x168 u64 w0_va       gate_proj QT_VFP6_RD32 slab (when swap_gu==0)
;          0x170 u64 x_f16_va    [B, K] FP16 input activations
;          0x178 u64 state_va    optional ACT_STATE_OFF (!=0 overrides B=[+16])
;          0x180 u32 M           local FFN intermediate rows (8704, mult of 32)
;          0x184 u32 K           hidden dim (5120, multiple of 256; K<256 -> 0)
;          0x188 u32 swap_gu     0: w0=gate,w1=up; !=0: w0=up,w1=gate
;          0x198 u32 B_imm       immediate active batch B (1..16; state_va==0)
;          0x1a0 u64 w1_va       up_proj QT_VFP6_RD32 slab (when swap_gu==0)
;
;   3. k_gemv_bn16_vfp6_bm32_multi_sm70
;      - 1/2/3-way fused BM=32 V100-FP6 (QT_VFP6_RD32) pipelined GEMV for B<=16.
;      - 3-way FA (att_q 6144 + att_k 512 + att_v 512 = 7168 rows = 224 CTAs <=
;        240 CTAs/wave on 80 SMs) reads X ONCE in 1.0 wave and eliminates 32
;        QMDs/step + 32 tiny 16-CTA att_k/att_v waves. (GDN 2-way 256 CTAs > 240
;        spills into a 16-CTA tail wave and is intentionally kept unfused.)
;      - Grid: (M_total / 32, 1, 1), Block: 256 (8w), Regs: 80 (MaxR=R77),
;        SMEM: 0x4000 (16.00 KiB), 3 CTAs/SM under 0x11 carveout.
;      - Exact drop-in cbuf0 ABI matching k_gemv_bn8_vfp6_bm32_multi_sm70 (0x160..0x1c4).
;
;   4. k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70
;      - Register-tightened (MaxR = R61 <= 61, QMD regs = 64, +2 ITS = 64)
;        4-CTA/SM (320 CTAs/wave -> 2 waves 320+224 @ M=8704 vs 3 waves 240+240+64)
;        drop-in replacement for k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70.
;      - Keeps full double-buffered X_g0/X_g1 + double-buffered W prefetch,
;        packs (delta_sc<<16 | delta_hi2) into 1 reg + reloads K from c0[0x184],
;        and overlaps single-buffer X LDS behind the 25-cycle VFP6 unpack.
;      - 0 local spills, 0 SMEM bank conflicts, 0 hazards/notes, 0-ULP bit-exact.
;
; Hardware Invariants:
;   - Barriers 0..5 only (barrier 6 never used), zero XU/SFU barrier reuse.
;   - 0 SMEM bank conflicts (XOR-swizzled X, +16B padded 144B/tok epilogue).
;   - 0 register-bank parity notes (<= 2 same-parity sources per ALU op).
;   - Inner K-loop strictly < 768 slots (12 KiB L0I$ budget).
;   - Non-FTZ HMUL2 Distance-8 E2M3 unpack (0.0 error on all 64 FP6 codes).
; ============================================================================

%ifndef BN16F_MACROS_DEFINED
%define BN16F_MACROS_DEFINED

%define BN16F_F32_ZERO          0x00000000      ; +0.0f
%define BN16F_F32_ONE           0x3f800000      ; +1.0f
%define BN16F_F32_NEG_LOG2E     0xbfb8aa3b      ; -log2(e) = -1.44269504f

%macro BN16F_PAD_256 0
    %rep 16
        %if (($ - $$) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; ============================================================================
; SHARED BN16F_ HELPER MACROS (100% self-contained, zero external deps)
; ============================================================================

; 4-step Volta HMMA.884.F32.F32.ROW.COL with .reuse on A & B
; Args: %1=C_base (8-aligned), %2=A_pair, %3=B_pair, %4=step0_ctrl, %5=step3_ctrl
%macro BN16F_HMMA_RC4 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Self-inverse RD32 lane->slot involution: slot(l) = ((l&8)<<1) | ((l&16)>>1) | (l&7)
%macro BN16F_CALC_SLOT 5
    S_LOP3_I            %3, %2, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 16, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      %4, RZ, 31, %4, CTRL_ALU(1)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(4)
    S_LOP3_R            %1, %3, %4, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6)
%endmacro

; Exact integer ceil(num / den) for 0 < den <= 4096, 0 <= num < 2^22
; Uses scratch predicate P4; distinct XU barriers 0 and 1.
; Args: %1=dst, %2=num, %3=den, %4=t1, %5=t2, %6=t3, %7=t4
%macro BN16F_CEIL_DIV_U32 7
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

; Compact 4-temp (R72..R75) V100-FP6 (E2M3) Distance-8 unpack into R32..R35.
; Uses non-FTZ HMUL2 -> exact 0.0 error across all 64 E2M3 codes incl. e=0 & -0.0!
; Overlaps hi2 bitplane shifts BEFORE waiting %5 (prev chunk HMMA B-operand rd_bar).
; Args: %1=R_lo4, %2=R_hi2, %3=half(0|1), %4=R_S_eff, %5=wait_mask
%macro BN16F_VFP6_UNPACK_TO_R32 5
    %if %3 == 0
        S_SHF_R_U32_2R  R72, RZ, 31, %2, CTRL_ALU(1)            ; hi2 << 1 (k=1)
        S_SHF_R_U32_2R  R73, RZ, 30, %2, CTRL_ALU(1)            ; hi2 << 2 (k=2)
        S_SHF_R_U32_2R  R74, RZ, 29, %2, CTRL_ALU(1)            ; hi2 << 3 (k=3)
    %else
        S_SHF_R_U32_2R  R75, RZ, 28, %2, CTRL_ALU(1)            ; hi2 << 4 (k=4)
        S_SHF_R_U32_2R  R72, RZ, 27, %2, CTRL_ALU(1)            ; hi2 << 5 (k=5)
        S_SHF_R_U32_2R  R73, RZ, 26, %2, CTRL_ALU(1)            ; hi2 << 6 (k=6)
        S_SHF_R_U32_2R  R74, RZ, 25, %2, CTRL_ALU(1)            ; hi2 << 7 (k=7)
    %endif
    S_SHF_R_U32_2R      R33, RZ, 28, %1, CTRL_WAIT(%5, 1)       ; lo4 << 4 (pair 1)
    S_SHF_R_U32_2R      R34, RZ, 24, %1, CTRL_ALU(1)            ; lo4 << 8 (pair 2)
    S_SHF_R_U32_I       R35, %1, 4,      CTRL_ALU(1)            ; lo4 >> 4 (pair 3)
    S_LOP3_I            R32, %1,  0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    %if %3 == 0
        S_LOP3_3I       R32, %2,  0x80808080, R32, LOP3_AB_OR_C, CTRL_ALU(1)
    %else
        S_LOP3_3I       R32, R75, 0x80808080, R32, LOP3_AB_OR_C, CTRL_ALU(1)
    %endif
    S_LOP3_3I           R33, R72, 0x80808080, R33, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R73, 0x80808080, R34, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R74, 0x80808080, R35, LOP3_AB_OR_C, CTRL_ALU(3) ; INT->H16 = 6c
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B)           ; non-FTZ HMUL2
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(9)                            ; >= 9c -> HMMA
%endmacro

; Compute rolling VFP6 RD32 pointers from tile_base (R40:41), slot (%1), warp_id (R17):
;   lo4_ptr (R40:41) = tile + warp_id*768 + slot*16
;   hi2_ptr (R42:43) = tile + warp_id*768 + 512 + slot*8
;   sc_ptr  (R50:51) = tile + 6144 + (warp_id>>1)*64 + slot*2
%macro BN16F_VFP6_SETUP_PTRS 1
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)                ; grp = warp_id >> 1
    S_SHF_R_U32_2R      R25, RZ, 28, %1, CTRL_ALU(1)            ; slot * 16
    S_SHF_R_U32_2R      R26, RZ, 29, %1, CTRL_ALU(1)            ; slot * 8
    S_SHF_R_U32_2R      R27, RZ, 31, %1, CTRL_ALU(4)            ; slot * 2
    S_IMAD_I            R25, R17, 768, R25, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 768, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R26, 1, R40, CTRL_ALU(1)           ; hi2_ptr
    S_IMAD_WIDE_U32_I   R50, R27, 1, R40, CTRL_ALU(1)           ; sc_ptr
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)           ; lo4_ptr
%endmacro

; Compute pre-swizzled 0-way bank-conflict-free X SMEM offsets only.
; Inputs: R17=warp_id (O), R18=lane (E). Clobbers R21, R23, R24, R25.
; Outputs: R69=s_x_st (O), R70=s_x_ld (E), R71=1 (O).
%macro BN16F_SETUP_X_SMEM_OFFSETS 0
    ; s_x_st (R69) = (lane>>3)*1024 + warp_id*128 + (((lane&7) ^ warp_id) << 4)
    S_SHF_R_U32_I       R24, R18, 3, CTRL_ALU(1)                ; chunk64_x
    S_LOP3_I            R25, R18, 7, LOP3_AND, CTRL_ALU(6)      ; c8_x
    S_LOP3_R            R25, R25, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R24, R24, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R25, R25, 4,  CTRL_ALU(6)
    S_IADD3_R           R69, R24, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R69, R69, R25, RZ, CTRL_ALU(1)

    ; Pre-swizzled 0-way X LDS base (R70) for (buf=0, g=0, c=0)
    S_LOP3_I            R24, R18, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R18, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)                ; chunk64 (0..3)
    S_LOP3_I            R21, R17, 1, LOP3_AND, CTRL_ALU(6)      ; half32 (0..1)
    S_IMAD_I            R24, R25, 4, R24, CTRL_ALU(1)           ; x_row (0..7)
    S_SHL_I             R21, R21, 2, CTRL_ALU(6)                ; h4 (0 or 4)
    S_SHL_I             R70, R23, 10, CTRL_ALU(1)               ; chunk64 * 1024
    S_LOP3_I            R25, R24, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R25, R25, R21, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R25, RZ, 28, R25, CTRL_ALU(1)           ; swz_x << 4
    S_IMAD_I            R70, R24, 128, R70, CTRL_ALU(6)
    S_LOP3_R            R70, R70, R25, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R71, 1, CTRL_ALU(1)                     ; R_one (ODD)
%endmacro

; Compute pre-swizzled 0-way bank-conflict-free X SMEM offsets & rolling x_ptr_g0/g1.
; Inputs: R17=warp_id (O), R18=lane (E), R20=K (E), R22=B (E), R30=sb_start (E)
; Outputs:
;   P0 = P3 = (warp_id < B), P1 = P4 = (warp_id + 8 < B)
;   R52:53 = x_ptr_g0, R54:55 = x_ptr_g1 (= x_ptr_g0 + 8*K*2)
;   R69 = s_x_st, R70 = s_x_ld, R71 = 1 (odd const)
%macro BN16F_SETUP_X_SMEM_AND_PTRS 0
    S_IADD3_I           R23, R17, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R22, CTRL_ALU(1)       ; P0 = tok_g0 < B
    S_ISETP_U32_R       CMP_LT, P1, R23, R22, CTRL_ALU(1)       ; P1 = tok_g1 < B
    S_ISETP_U32_R       CMP_LT, P3, R17, R22, CTRL_ALU(1)       ; P3 init = P0
    S_ISETP_U32_R       CMP_LT, P4, R23, R22, CTRL_ALU(1)       ; P4 init = P1

    ; x_ptr_g0 (R52:53) = x_f16_va + (warp_id*K + sb_start*256 + lane*8)*2
    ; x_ptr_g1 (R54:55) = x_ptr_g0 + 8*K*2 (64-bit IMAD.WIDE, maintained rolling!)
    S_MOV_C0            R52, 0x170, CTRL_ALU(1)
    S_MOV_C0            R53, 0x174, CTRL_ALU(1)
    S_SHL_I             R24, R30, 8, CTRL_ALU(1)                ; sb_start * 256
    S_SHL_I             R25, R18, 3, CTRL_ALU(6)                ; lane * 8
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)          ; sb_start*256 + lane*8 (E)
    ; Parity: R17(O), R20(E), R24(E) -> 1O + 2E = 0 bank notes
    S_IMAD_R            R24, R17, R20, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R24, 2,   R52, CTRL_ALU(6)         ; x_ptr_g0
    S_IMAD_WIDE_U32_I   R54, R20, 16,  R52, CTRL_ALU(1)         ; x_ptr_g1

    BN16F_SETUP_X_SMEM_OFFSETS
%endmacro

; ============================================================================
; SHARED TRUE DOUBLE-BUFFERED X+W + PING-PONG LDS PIPELINED K-LOOP (MaxR=R77)
;   Barriers:
;     bar 0 (mask  1): LDS.128 bufA (R16..R23, addr R70 or R77)
;     bar 1 (mask  2): HMMA rd_bar for bufA + W (chunks 0, 2); wr_bar on chunk 3
;     bar 2 (mask  4): LDS.128 bufB (R24..R31, addr R76)
;     bar 3 (mask  8): LDG.E.*.EF next-SB W (R44..R49, R64; addr R40:41,R42:43,R50:51)
;     bar 4 (mask 16): LDG.E.128  next-SB X (R56..R63; addr R52:53, R54:55)
;     bar 5 (mask 32): STS.128 rd_bar (top of loop) & HMMA rd_bar for bufB + W (chunks 1, 3)
;   Args: %1 = label prefix (branches to .%1_ep when sb_rem == 0)
; ============================================================================
%macro BN16F_VFP6_PIPE_KLOOP 1
    S_ISETP_U32_I       CMP_EQ, P2, R68, 0, CTRL_YLD(13)
    S_BRA               .%1_ep, PRED_P2, CTRL_ALU(5)

    ; Zero OOB X prefetch staging registers ONCE (predicated LDG @P3/@P4 preserves 0!)
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R59, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R60, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R61, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R62, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R63, 0, CTRL_ALU(1), PRED_NP1

    ; Prologue: prefetch SB 0 W (bar 3) + SB 0 X_g0, X_g1 (bar 4)
    S_LDG_E_128_EF      R44, R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R48, R42, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R64, R50, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R56, R52, 0, CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R60, R54, 0, CTRL_WR(4, 2), PRED_P1

.%1_klp:
    ; 1. Wait X prefetch (bar 4 = mask 16), store X_g0 & X_g1 -> double-buffered SMEM (0x4000)
    S_STS_128           R69, 0,      R56, CTRL_RD_WAIT(5, 16, 1)
    S_STS_128           R69, 0x1000, R60, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R52, R71, 512, R52, CTRL_ALU(1)         ; x_ptr_g0 += 512 B
    S_IMAD_WIDE_U32_I   R54, R71, 512, R54, CTRL_ALU(1)         ; x_ptr_g1 += 512 B
    ; Drain STS src (bar 5) & prior-SB chunk-3 HMMA wr (bar 1); single BAR.SYNC / SB!
    S_BAR_SYNC          CTRL_WAIT(34, 6)
    S_LOP3_I            R69, R69, 0x2000, LOP3_XOR, CTRL_ALU(1) ; flip store SMEM bank

    ; 2. Launch chunk 0 LDS -> bufA (bar 0), wait W (bar 3 = mask 8), snapshot W,
    ;    prefetch BOTH next-SB W (bar 3) AND next-SB X_g0/X_g1 (bar 4) BEFORE chunk 0 HMMA!
    S_LDS_128           R16, R70, 0,      CTRL_WR(0, 1)         ; X_g0 chunk 0 -> bufA
    S_LDS_128           R20, R70, 0x1000, CTRL_WR(0, 1)         ; X_g1 chunk 0 -> bufA
    S_MOV_R             R36, R44, CTRL_WAIT_YLD(8, 1)           ; wait W bar 3
    S_MOV_R             R37, R45, CTRL_ALU(1)
    S_MOV_R             R38, R46, CTRL_ALU(1)
    S_MOV_R             R39, R47, CTRL_ALU(1)
    S_MOV_R             R66, R48, CTRL_ALU(1)                   ; cur hi2_0 (chunks 0, 1)
    S_MOV_R             R67, R49, CTRL_ALU(1)                   ; cur hi2_1 (chunks 2, 3)
    S_PRMT_I            R65, R64, 0x1010, RZ, CTRL_ALU(1)       ; cur S_eff FP16x2
    S_IADD3_I           R68, R68, -1, RZ, CTRL_ALU(4)           ; sb_rem--
    S_ISETP_U32_I       CMP_GT, P6, R68, 0, CTRL_ALU(1)         ; P6 = (sb_rem > 0)
    S_ISETP_U32_I       CMP_GT, P3, R68, 0, CTRL_ALU(1), PRED_P0 ; P3 = P0 && (sb_rem > 0)
    S_ISETP_U32_I       CMP_GT, P4, R68, 0, CTRL_ALU(1), PRED_P1 ; P4 = P1 && (sb_rem > 0)
    S_IMAD_WIDE_U32_I   R40, R71, 6400, R40, CTRL_ALU(1)        ; lo4_ptr += 6400
    S_IMAD_WIDE_U32_I   R42, R71, 6400, R42, CTRL_ALU(1)        ; hi2_ptr += 6400
    S_IMAD_WIDE_U32_I   R50, R71, 6400, R50, CTRL_YLD(7)        ; P6>=12c, P3/P4>=14c, addr>=9c
    S_LDG_E_128_EF      R44, R40, 0, CTRL_WR(3, 1), PRED_P6     ; next-SB lo4 (bar 3)
    S_LDG_E_64_EF       R48, R42, 0, CTRL_WR(3, 1), PRED_P6     ; next-SB hi2 (bar 3)
    S_LDG_E_U16_EF      R64, R50, 0, CTRL_WR(3, 1), PRED_P6     ; next-SB sc  (bar 3)
    S_LDG_E_128         R56, R52, 0, CTRL_WR(4, 1), PRED_P3     ; next-SB X_g0 (bar 4)
    S_LDG_E_128         R60, R54, 0, CTRL_WR(4, 1), PRED_P4     ; next-SB X_g1 (bar 4)

    ; --- Chunk 0: prefetch chunk 1 -> bufB (bar 2), compute on bufA (bar 0) ---
    S_LOP3_I            R76, R70, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R24, R76, 0,      CTRL_WR(2, 1)
    S_LDS_128           R28, R76, 0x1000, CTRL_WR(2, 1)
    BN16F_VFP6_UNPACK_TO_R32 R36, R66, 0, R65, 0
    BN16F_HMMA_RC4      0, 16, 32, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 20, 32, CTRL_ALU(2),     CTRL_ALU(2)
    BN16F_HMMA_RC4      0, 18, 34, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 22, 34, CTRL_ALU(2),     CTRL_RD(1, 2)

    ; --- Chunk 1: prefetch chunk 2 -> bufA (bar 0), compute on bufB (bar 2) ---
    S_LOP3_I            R77, R70, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R77, 0,      CTRL_WR_WAIT(0, 2, 1) ; wait bar 1 (bufA & W read)
    S_LDS_128           R20, R77, 0x1000, CTRL_WR(0, 1)
    BN16F_VFP6_UNPACK_TO_R32 R37, R66, 1, R65, 0
    BN16F_HMMA_RC4      0, 24, 32, CTRL_WAIT(4, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 28, 32, CTRL_ALU(2),     CTRL_ALU(2)
    BN16F_HMMA_RC4      0, 26, 34, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 30, 34, CTRL_ALU(2),     CTRL_RD(5, 2)

    ; --- Chunk 2: prefetch chunk 3 -> bufB (bar 2), compute on bufA (bar 0) ---
    S_LOP3_I            R76, R70, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R24, R76, 0,      CTRL_WR_WAIT(2, 32, 1) ; wait bar 5 (bufB & W read)
    S_LDS_128           R28, R76, 0x1000, CTRL_WR(2, 1)
    BN16F_VFP6_UNPACK_TO_R32 R38, R67, 0, R65, 0
    BN16F_HMMA_RC4      0, 16, 32, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 20, 32, CTRL_ALU(2),     CTRL_ALU(2)
    BN16F_HMMA_RC4      0, 18, 34, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 22, 34, CTRL_ALU(2),     CTRL_RD(1, 2)

    ; --- Chunk 3: flip load SMEM bank (R70 ^= 0x2000), compute on bufB (bar 2) ---
    S_LOP3_I            R70, R70, 0x2000, LOP3_XOR, CTRL_ALU(1)
    BN16F_VFP6_UNPACK_TO_R32 R39, R67, 1, R65, 2                ; wait bar 1 (W read)
    BN16F_HMMA_RC4      0, 24, 32, CTRL_WAIT(4, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 28, 32, CTRL_ALU(2),     CTRL_ALU(2)
    BN16F_HMMA_RC4      0, 26, 34, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 30, 34, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; Single back-edge branch (drains bar 5 so next-SB STS.128 starts clean)
    S_BRA               .%1_klp, PRED_P6, CTRL_WAIT(32, 5)
%endmacro

; Shared epilogue SMEM offset computation (+16B padded 144B/tok -> 0 bank conflicts).
; Uses R32=tid(E), R33=lane(O); outputs R34=warp_id(E), R37=s_st_off(O), R46=s_ld_base(E).
%macro BN16F_EP_SMEM_OFFSETS 0
    S_SHF_R_U32_I       R34, R32, 5,  CTRL_ALU(1)               ; warp_id (0..7)
    S_LOP3_I            R48, R33, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R49, R33, 4,  CTRL_ALU(1)
    S_LOP3_I            R50, R33, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R51, R33, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R48, R49, 4,  R48, CTRL_ALU(1)          ; tok_base (0,1,4,5)
    S_IMAD_I            R50, R50, 2,  R51, CTRL_ALU(6)          ; m_base
    S_IMAD_I            R37, R34, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R48, R48, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R50, R50, 2,    CTRL_ALU(6)
    S_IADD3_R           R37, R37, R48,  RZ, CTRL_ALU(6)
    S_IADD3_R           R37, R37, R50,  RZ, CTRL_ALU(1)         ; s_st_off
    S_SHL_I             R46, R33, 2,    CTRL_ALU(6)
    S_IMAD_I            R46, R34, 144,  R46, CTRL_ALU(1)        ; s_ld_base
%endmacro

; Shared 8-warp K-partial tree reduction from SMEM[R46 + w*1152] -> R48 (FP32)
%macro BN16F_EP_REDUCE_8W 0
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
%endmacro

; Compact R0..R61 (QMD regs=64) V100-FP6 (E2M3) Distance-8 unpack into R24..R27.
; Uses temps R58, R59, R61 (+ dead R28 when half==1); preserves R60 (s_ld_tmp).
; Args: %1=R_lo4, %2=R_hi2, %3=half(0|1), %4=R_S_eff, %5=wait_mask
%macro BN16F_VFP6_UNPACK_R64 5
    %if %3 == 0
        S_SHF_R_U32_2R  R58, RZ, 31, %2, CTRL_WAIT(%5, 1)       ; hi2 << 1 (k=1)
        S_SHF_R_U32_2R  R59, RZ, 30, %2, CTRL_ALU(1)            ; hi2 << 2 (k=2)
        S_SHF_R_U32_2R  R61, RZ, 29, %2, CTRL_ALU(1)            ; hi2 << 3 (k=3)
    %else
        S_SHF_R_U32_2R  R28, RZ, 28, %2, CTRL_WAIT(%5, 1)       ; hi2 << 4 (k=4; R28 dead!)
        S_SHF_R_U32_2R  R58, RZ, 27, %2, CTRL_ALU(1)            ; hi2 << 5 (k=5)
        S_SHF_R_U32_2R  R59, RZ, 26, %2, CTRL_ALU(1)            ; hi2 << 6 (k=6)
        S_SHF_R_U32_2R  R61, RZ, 25, %2, CTRL_ALU(1)            ; hi2 << 7 (k=7)
    %endif
    S_SHF_R_U32_2R      R25, RZ, 28, %1, CTRL_ALU(1)            ; lo4 << 4 (pair 1)
    S_SHF_R_U32_2R      R26, RZ, 24, %1, CTRL_ALU(1)            ; lo4 << 8 (pair 2)
    S_SHF_R_U32_I       R27, %1, 4,      CTRL_ALU(1)            ; lo4 >> 4 (pair 3)
    S_LOP3_I            R24, %1,  0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    %if %3 == 0
        S_LOP3_3I       R24, %2,  0x80808080, R24, LOP3_AB_OR_C, CTRL_ALU(1)
    %else
        S_LOP3_3I       R24, R28, 0x80808080, R24, LOP3_AB_OR_C, CTRL_ALU(1)
    %endif
    S_LOP3_3I           R25, R58, 0x80808080, R25, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R59, 0x80808080, R26, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R61, 0x80808080, R27, LOP3_AB_OR_C, CTRL_ALU(3) ; INT->H16 = 6c
    S_HMUL2_R           R24, R24, %4, (CTRL_ALU(1) | CTRL_REUSE_B)           ; non-FTZ HMUL2
    S_HMUL2_R           R25, R25, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R26, R26, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R27, R27, %4, CTRL_ALU(9)                            ; >= 9c -> HMMA
%endmacro

; ============================================================================
; R0..R61 (QMD regs=64, 4 CTAs/SM) DOUBLE-BUFFERED X+W PIPELINED K-LOOP
;   Register map (MaxR = R61 <= 61; +2 GV100 ITS regs = 64 -> 4 CTAs/SM):
;     R0..R15  : HMMA FP32 accumulators C0 (R0..7), C1 (R8..15)
;     R16..R23 : Active chunk X_g0 (R16..19) & X_g1 (R20..23) (LDS.128 bar 0)
;     R24..R27 : Unpacked active chunk W FP16x2 B-operand
;     R28..R31 : Current-SB W lo4 snapshot (R28 dead after chunk 0 -> unpack t3)
;     R32..R35 : Next-SB W lo4 prefetch (LDG.E.128.EF bar 3)
;     R36..R39 : Next-SB X_g0 prefetch (LDG.E.128 bar 4)
;     R40..R43 : Next-SB X_g1 prefetch (LDG.E.128 bar 4)
;     R44..R45 : Next-SB W hi2 prefetch (LDG.E.64.EF bar 3)
;     R46..R47 : Rolling 64-bit lo4_ptr (+= 6400/SB)
;     R48..R49 : Rolling 64-bit x_ptr_g0 (+= 512/SB)
;     R50..R51 : Current-SB W hi2 snapshot (ch0..1, ch2..3)
;     R52      : Next-SB W sc prefetch (LDG.E.U16.EF bar 3)
;     R53      : Current-SB S_eff FP16x2
;     R54      : sb_rem
;     R55      : s_x_st (SMEM store offset, ^= 0x2000)
;     R56      : s_x_ld (SMEM load base offset, ^= 0x2000)
;     R57      : w_delta_pack = ((sc_off - lo4_off) << 16) | (hi2_off - lo4_off)
;     R58..R61 : Temp 64-bit addr pairs (R58:59, R60:61 w/ rd=bar 2), unpack temps, R60=s_ld_tmp
;   Barriers (0..5 only):
;     bar 0 ( 1): LDS.128 active chunk X (R16..23)
;     bar 1 ( 2): HMMA rd_bar (chunks 0, 2); wr_bar on chunk 3
;     bar 2 ( 4): LDG rd_bar for temp 64-bit addr pairs (R58:59, R60:61)
;     bar 3 ( 8): LDG.E.*.EF next-SB W (R32..35, R44..45, R52)
;     bar 4 (16): LDG.E.128  next-SB X (R36..39, R40..43)
;     bar 5 (32): STS.128 rd_bar (top of loop) & HMMA rd_bar (chunks 1, 3)
;   Args: %1 = label prefix (branches to .%1_ep when sb_rem == 0)
; ============================================================================
%macro BN16F_VFP6_PIPE_KLOOP_R64 1
    S_ISETP_U32_I       CMP_EQ, P2, R54, 0, CTRL_YLD(13)
    S_BRA               .%1_ep, PRED_P2, CTRL_ALU(5)

    ; Zero OOB X prefetch staging registers ONCE (predicated LDG @P3/@P4 preserves 0!)
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R37, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R38, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R39, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R43, 0, CTRL_ALU(1), PRED_NP1

    ; Prologue: prefetch SB 0 W (bar 3) + SB 0 X_g0, X_g1 (bar 4)
    S_LOP3_I            R60, R57, 0xFFFF, LOP3_AND, CTRL_ALU(1) ; delta_hi2 (E)
    S_SHF_R_U32_I       R61, R57, 16, CTRL_ALU(6)               ; delta_sc  (O)
    S_IMAD_WIDE_U32_I   R58, R60, 1, R46, CTRL_ALU(1)           ; hi2_ptr = lo4_ptr + delta_hi2
    S_IMAD_WIDE_U32_I   R60, R61, 1, R46, CTRL_ALU(6)           ; sc_ptr  = lo4_ptr + delta_sc
    S_LDG_E_128_EF      R32, R46, 0, CTRL_WR(3, 1)              ; SB 0 lo4
    S_LDG_E_64_EF       R44, R58, 0, CTRL_WR_RD_WAIT(3, 2, 0, 1) ; SB 0 hi2 (rd=2)
    S_LDG_E_U16_EF      R52, R60, 0, CTRL_WR_RD_WAIT(3, 2, 0, 2) ; SB 0 sc  (rd=2)
    S_LDG_E_128         R36, R48, 0, CTRL_WR(4, 1), PRED_P0     ; SB 0 X_g0
    S_MOV_C0            R58, 0x184,  CTRL_WAIT(4, 6)            ; wait bar 2; reload K from c0
    S_IMAD_WIDE_U32_I   R58, R58, 16, R48, CTRL_ALU(6)          ; x_ptr_g1 = x_ptr_g0 + K*16
    S_LDG_E_128         R40, R58, 0, CTRL_WR_RD_WAIT(4, 2, 0, 2), PRED_P1 ; SB 0 X_g1 (rd=2)

.%1_klp:
    ; 1. Wait X prefetch (bar 4 = 16) + bar 2 (4, prologue rd), store X_g0 & X_g1 -> SMEM[R55]
    S_STS_128           R55, 0,      R36, CTRL_RD_WAIT(5, 20, 1)
    S_STS_128           R55, 0x1000, R40, CTRL_RD(5, 1)
    S_MOV_I             R58, 512, CTRL_ALU(6)                   ; 512 B stride (INT->IMAD 6c)
    S_IMAD_WIDE_U32_I   R48, R58, 1, R48, CTRL_ALU(1)           ; x_ptr_g0 += 512 B
    ; Drain STS src (bar 5 = 32) & prior-SB chunk-3 HMMA wr (bar 1 = 2) -> mask 34; 1 BAR.SYNC/SB!
    S_BAR_SYNC          CTRL_WAIT(34, 6)
    S_LOP3_I            R55, R55, 0x2000, LOP3_XOR, CTRL_ALU(1) ; flip store SMEM bank

    ; 2. Launch chunk 0 LDS -> R16..23 (bar 0), wait W (bar 3 = 8), snapshot W,
    ;    prefetch BOTH next-SB W (bar 3) AND next-SB X_g0/X_g1 (bar 4) BEFORE chunk 0 HMMA!
    S_LDS_128           R16, R56, 0,      CTRL_WR(0, 1)         ; X_g0 chunk 0
    S_LDS_128           R20, R56, 0x1000, CTRL_WR(0, 1)         ; X_g1 chunk 0
    S_MOV_R             R28, R32, CTRL_WAIT_YLD(8, 1)           ; wait W bar 3; snapshot lo4
    S_MOV_R             R29, R33, CTRL_ALU(1)
    S_MOV_R             R30, R34, CTRL_ALU(1)
    S_MOV_R             R31, R35, CTRL_ALU(1)
    S_MOV_R             R50, R44, CTRL_ALU(1)                   ; cur hi2_0 (chunks 0, 1)
    S_MOV_R             R51, R45, CTRL_ALU(1)                   ; cur hi2_1 (chunks 2, 3)
    S_PRMT_I            R53, R52, 0x1010, RZ, CTRL_ALU(1)       ; cur S_eff FP16x2
    S_IADD3_I           R54, R54, -1, RZ, CTRL_ALU(4)           ; sb_rem--
    S_ISETP_U32_I       CMP_GT, P6, R54, 0, CTRL_ALU(1)         ; P6 = (sb_rem > 0)
    S_ISETP_U32_I       CMP_GT, P3, R54, 0, CTRL_ALU(1), PRED_P0 ; P3 = P0 && (sb_rem > 0)
    S_ISETP_U32_I       CMP_GT, P4, R54, 0, CTRL_ALU(1), PRED_P1 ; P4 = P1 && (sb_rem > 0)
    S_MOV_I             R58, 6400, CTRL_ALU(1)                  ; tile stride (E)
    S_LOP3_I            R60, R57, 0xFFFF, LOP3_AND, CTRL_ALU(1) ; delta_hi2 (E)
    S_SHF_R_U32_I       R61, R57, 16, CTRL_ALU(6)               ; delta_sc  (O)
    S_IMAD_WIDE_U32_I   R46, R58, 1, R46, CTRL_ALU(6)           ; lo4_ptr += 6400
    S_IMAD_WIDE_U32_I   R58, R60, 1, R46, CTRL_ALU(1)           ; hi2_ptr = lo4_ptr + delta_hi2
    S_IMAD_WIDE_U32_I   R60, R61, 1, R46, CTRL_YLD(6)           ; sc_ptr  = lo4_ptr + delta_sc
    S_LDG_E_128_EF      R32, R46, 0, CTRL_WR(3, 1), PRED_P6             ; next-SB lo4 (bar 3)
    S_LDG_E_64_EF       R44, R58, 0, CTRL_WR_RD_WAIT(3, 2, 0, 1), PRED_P6 ; next-SB hi2 (wr=3, rd=2)
    S_LDG_E_U16_EF      R52, R60, 0, CTRL_WR_RD_WAIT(3, 2, 0, 2), PRED_P6 ; next-SB sc  (wr=3, rd=2)
    S_LDG_E_128         R36, R48, 0, CTRL_WR(4, 1), PRED_P3             ; next-SB X_g0 (bar 4)
    S_MOV_C0            R58, 0x184,  CTRL_WAIT(4, 6)                    ; wait bar 2; reload K from c0
    S_IMAD_WIDE_U32_I   R58, R58, 16, R48, CTRL_ALU(6)                  ; x_ptr_g1 = x_ptr_g0 + K*16
    S_LDG_E_128         R40, R58, 0, CTRL_WR_RD_WAIT(4, 2, 0, 2), PRED_P4 ; next-SB X_g1 (wr=4, rd=2)

    ; --- Chunk 0: wait bar 2 (x_ptr_g1 rd) & unpack R28 -> R24..27; LDS (bar 0) already landed! ---
    BN16F_VFP6_UNPACK_R64 R28, R50, 0, R53, 4
    BN16F_HMMA_RC4      0, 16, 24, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 20, 24, CTRL_ALU(2),     CTRL_ALU(2)
    BN16F_HMMA_RC4      0, 18, 26, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 22, 26, CTRL_ALU(2),     CTRL_RD(1, 2)

    ; --- Chunk 1: issue chunk 1 LDS (wait bar 1) overlapped behind 25-cycle VFP6 unpack! ---
    S_LOP3_I            R60, R56, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 2, 1) ; wait bar 1 (HMMA rd)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(0, 1)
    BN16F_VFP6_UNPACK_R64 R29, R50, 1, R53, 0
    BN16F_HMMA_RC4      0, 16, 24, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 20, 24, CTRL_ALU(2),     CTRL_ALU(2)
    BN16F_HMMA_RC4      0, 18, 26, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 22, 26, CTRL_ALU(2),     CTRL_RD(5, 2)

    ; --- Chunk 2: issue chunk 2 LDS (wait bar 5) overlapped behind 25-cycle VFP6 unpack! ---
    S_LOP3_I            R60, R56, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 32, 1) ; wait bar 5 (HMMA rd)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(0, 1)
    BN16F_VFP6_UNPACK_R64 R30, R51, 0, R53, 0
    BN16F_HMMA_RC4      0, 16, 24, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 20, 24, CTRL_ALU(2),     CTRL_ALU(2)
    BN16F_HMMA_RC4      0, 18, 26, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 22, 26, CTRL_ALU(2),     CTRL_RD(1, 2)

    ; --- Chunk 3: issue chunk 3 LDS (wait bar 1), flip R56 ^= 0x2000, unpack & HMMA! ---
    S_LOP3_I            R60, R56, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R60, 0,      CTRL_WR_WAIT(0, 2, 1) ; wait bar 1 (HMMA rd)
    S_LDS_128           R20, R60, 0x1000, CTRL_WR(0, 1)
    S_LOP3_I            R56, R56, 0x2000, LOP3_XOR, CTRL_ALU(1) ; flip load SMEM bank (R60 untouched)
    BN16F_VFP6_UNPACK_R64 R31, R51, 1, R53, 0
    BN16F_HMMA_RC4      0, 16, 24, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 20, 24, CTRL_ALU(2),     CTRL_ALU(2)
    BN16F_HMMA_RC4      0, 18, 26, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN16F_HMMA_RC4      8, 22, 26, CTRL_ALU(2),     CTRL_WR_RD_WAIT(1, 5, 0, 2)

    ; Single back-edge branch (drains bar 5 so next-SB STS.128 starts clean)
    S_BRA               .%1_klp, PRED_P6, CTRL_WAIT(32, 5)
%endmacro

%endif ; BN16F_MACROS_DEFINED

%ifndef BN16F_PART2_ONLY
%ifndef BN16F_PART3_ONLY
global k_gemv_bn16_hmma_vfp6_pipe_sm70
global k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70

; ============================================================================
; 1. k_gemv_bn16_hmma_vfp6_pipe_sm70
;    Pipelined V100-FP6 (E2M3) BN=16 RD32 HMMA.884 GEMM (drop-in ABI).
;    grid=(M_eff/32, split_k, 1), block=256 (8w), regs=80 (MaxR=R77), smem=0x4000
; ============================================================================
align 256
k_gemv_bn16_hmma_vfp6_pipe_sm70:
    S_S2R               R26, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R28, SR_CTAID_X, CTRL_WR(1, 1)          ; bm (E)
    S_S2R               R29, SR_CTAID_Y, CTRL_WR(2, 1)          ; sk (O)
    S_S2R               R18, SR_LANEID,  CTRL_WR(3, 1)          ; lane (E)

    %assign _bn16p_z 0
    %rep 16
        S_MOV_I         _bn16p_z, BN16F_F32_ZERO, CTRL_ALU(1)
        %assign _bn16p_z (_bn16p_z + 1)
    %endrep

    S_MOV_C0            R30, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R20, 0x184, CTRL_ALU(1)                 ; K
    S_MOV_C0            R21, 0x190, CTRL_ALU(1)                 ; split_k
    S_MOV_C0            R22, 0x198, CTRL_ALU(1)                 ; B_imm
    S_MOV_C0            R23, 0x180, CTRL_ALU(1)                 ; M
    S_MOV_C0            R24, 0x194, CTRL_ALU(6)                 ; M_active

    S_LOP3_R            R25, R30, R31, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R24, R23, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(12)
    S_LDG_E             R22, R30, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    S_SEL_R             R24, R24, R23, P3, CTRL_ALU(6)
    S_SEL_R             R23, R24, R23, P4, CTRL_WAIT(15, 6)     ; M_eff, wait S2R(0..3)
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(6)           ; bm * 32
    S_ISETP_U32_R       CMP_GE, P3, R25, R23, CTRL_YLD(13)      ; M_active early exit
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P2, R22, 0, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R22, 16, CTRL_YLD(13)
    S_SEL_I             R22, R22, 16, P2, CTRL_ALU(6)           ; clamp B <= 16

    ; Split-K superblock range [R30=sb_start, R31=sb_end)
    S_SHF_R_U32_I       R27, R20, 8, CTRL_ALU(1)                ; n_sb = K / 256 (O)
    S_ISETP_U32_I       CMP_LE, P2, R21, 1, CTRL_ALU(1)
    S_MOV_I             R23, 1, CTRL_YLD(13)
    S_SEL_R             R21, R23, R21, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R21, 1, CTRL_YLD(13)
    S_BRA               .bn16f_pipe_nosk, PRED_P2, CTRL_ALU(5)

    BN16F_CEIL_DIV_U32  R25, R27, R21, R23, R24, R30, R31
    S_IMAD_R            R30, R29, R25, RZ, CTRL_ALU(6)          ; sb_start = sk * per_split
    S_IADD3_R           R31, R30, R25, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R31, R31, R27, CTRL_ALU(6)              ; sb_end = min(end, n_sb)
    S_BRA               .bn16f_pipe_skok, PRED_PT, CTRL_ALU(5)
.bn16f_pipe_nosk:
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_R             R31, R27, CTRL_ALU(6)
.bn16f_pipe_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; sb_rem (R68) = (sb_end > sb_start) ? (sb_end - sb_start) : 0
    S_ISETP_U32_R       CMP_GT, P2, R31, R30, CTRL_ALU(1)
    S_ISUB_R            R25, R31, R30, CTRL_YLD(12)
    S_SEL_I             R68, R25, 0, P2, CTRL_ALU(1)

    ; warp_id (R17) = tid >> 5; set up X ptrs (R52:53, R54:55), P0/P1/P3/P4, SMEM (R69, R70)
    S_SHF_R_U32_I       R17, R26, 5, CTRL_ALU(6)
    BN16F_SETUP_X_SMEM_AND_PTRS

    ; tile_base (R40:41) = w_va + (bm*n_sb + sb_start) * 6400
    ; Parity: R28(E), R27(O), R30(E) -> 2E + 1O = 0 bank notes
    S_IMAD_R            R24, R28, R27, R30, CTRL_ALU(6)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R24, 6400, R40, CTRL_ALU(1)

    ; Rolling VFP6 RD32 pointers: lo4(R40:41), hi2(R42:43), sc(R50:51)
    BN16F_CALC_SLOT     R28, R18, R25, R26, R27
    BN16F_VFP6_SETUP_PTRS R28

    ; True double-buffered X+W + ping-pong LDS pipelined K-loop
    BN16F_VFP6_PIPE_KLOOP bn16f_pipe

.bn16f_pipe_ep:
    ; Drain all barriers (0..5) + satisfy >= 24c HMMA tensor-latency window before STS.64
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R33, SR_LANEID,  CTRL_WR(1, 1)
    S_S2R               R35, SR_CTAID_X, CTRL_WR(2, 1)          ; bm (O)
    S_S2R               R36, SR_CTAID_Y, CTRL_WR(3, 1)          ; sk (E)

    S_MOV_C0            R38, 0x160, CTRL_ALU(1)                 ; out_va lo
    S_MOV_C0            R39, 0x164, CTRL_ALU(1)                 ; out_va hi
    S_MOV_C0            R56, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R57, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R40, 0x180, CTRL_ALU(1)                 ; M (E)
    S_MOV_C0            R41, 0x188, CTRL_ALU(1)                 ; out_stride (O)
    S_MOV_C0            R42, 0x18c, CTRL_ALU(1)                 ; out_flag (E)
    S_MOV_C0            R43, 0x190, CTRL_ALU(1)                 ; split_k (O)
    S_MOV_C0            R44, 0x198, CTRL_ALU(1)                 ; B_imm (E)
    S_MOV_C0            R58, 0x194, CTRL_ALU(6)                 ; M_active (E)

    S_LOP3_R            R59, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R58, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R58, R40, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R59, 0, CTRL_YLD(12)
    S_LDG_E             R44, R56, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    S_SEL_R             R58, R58, R40, P4, CTRL_ALU(6)
    S_SEL_R             R40, R58, R40, P5, CTRL_WAIT(15, 6)     ; M_eff, wait S2R(0..3)

    BN16F_EP_SMEM_OFFSETS
    S_IMAD_I            R45, R35, 32, R33, CTRL_ALU(1)          ; m = bm*32 + lane (O)

    S_ISETP_U32_I       CMP_NE, P3, R41, 0, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_SEL_R             R41, R41, R40, P3, CTRL_ALU(1)          ; out_stride = nz ? out_stride : M_eff
    S_ISETP_U32_I       CMP_LE, P2, R44, 16, CTRL_YLD(13)
    S_SEL_I             R44, R44, 16, P2, CTRL_ALU(6)           ; clamp B <= 16
    S_ISETP_U32_I       CMP_EQ, P2, R44, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; --- Pass 0: Group 0 (R0..R7, tokens 0..7) ---
    S_STS_64            R37, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R6, CTRL_RD(5, 2)
    S_MOV_I             R60, 0, CTRL_ALU(6)                     ; group g = 0

.bn16f_pipe_ep_red:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IMAD_I            R47, R60, 8, R34, CTRL_ALU(6)           ; tok = g*8 + warp_id (O)
    S_ISETP_U32_R       CMP_GE, P2, R47, R44, CTRL_ALU(1)       ; tok >= B?
    S_ISETP_U32_R       CMP_GE, P3, R45, R40, CTRL_YLD(12)      ; m >= M_eff?
    S_BRA               .bn16f_pipe_ep_next, PRED_P2, CTRL_ALU(5)
    S_BRA               .bn16f_pipe_ep_next, PRED_P3, CTRL_ALU(5)

    BN16F_EP_REDUCE_8W

    S_ISETP_U32_I       CMP_GT, P4, R43, 1, CTRL_YLD(13)
    S_BRA               .bn16f_pipe_p_dir, PRED_NP4, CTRL_ALU(5)
    ; Split-K FP32 output: out[(sk * B + tok) * out_stride + m]
    ; Parity: R36(E), R58(E), R45(O) -> 2E+1O; R47(O), R41(O), R58(E) -> 2O+1E
    S_IMAD_R            R58, R44, R41, RZ,  CTRL_ALU(6)
    S_IMAD_R            R58, R36, R58, R45, CTRL_ALU(6)
    S_IMAD_R            R58, R47, R41, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R58, 4,   R38, CTRL_ALU(6)
    S_STG_E             R56, 0,   R48, CTRL_RD(5, 2)
    S_BRA               .bn16f_pipe_ep_next, PRED_PT, CTRL_WAIT(32, 5)

.bn16f_pipe_p_dir:
    ; Direct output: out[tok * out_stride + m] (split avoids 3-odd bank note)
    S_IMAD_R            R58, R47, R41, RZ,  CTRL_ALU(6)
    S_IADD3_R           R58, R58, R45, RZ,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R42, 2, CTRL_YLD(13)
    S_BRA               .bn16f_pipe_p_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R56, R58, 4, R38, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R42, 0, CTRL_YLD(13)
    S_LDG_E             R59, R56, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R48, R48, R59, CTRL_ALU(6), PRED_P5
    S_STG_E             R56, 0, R48, CTRL_RD(5, 2)
    S_BRA               .bn16f_pipe_ep_next, PRED_PT, CTRL_WAIT(32, 5)

.bn16f_pipe_p_f16:
    S_IMAD_WIDE_U32_I   R56, R58, 2, R38, CTRL_ALU(6)
    S_F2F_F16_F32       R48, R48, CTRL_WR(3, 4)                 ; XU F2F strict stall >= 4
    S_STG_E_U16         R56, 0, R48, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)

.bn16f_pipe_ep_next:
    ; Uniform CTA-wide early exit before inter-pass BAR.SYNC (saves 1 BAR.SYNC!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R60, 0, CTRL_ALU(1)         ; pass 1 already done?
    S_ISETP_U32_I       CMP_LE, P3, R44, 8, CTRL_YLD(12)        ; B <= 8 (no pass 1)?
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    ; --- Pass 1: Group 1 (R8..R15, tokens 8..15) ---
    S_BAR_SYNC          CTRL_ALU(6)
    S_STS_64            R37, 0,   R8,  CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R12, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R10, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R14, CTRL_RD(5, 2)
    S_MOV_I             R60, 1, CTRL_ALU(6)                     ; group g = 1
    S_BRA               .bn16f_pipe_ep_red, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    BN16F_PAD_256

; ============================================================================
; 2. k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70
;    Fused gate_proj + up_proj + exact FP32 SiLU(gate)*up -> FP16 for B <= 16.
;    Zero-Hole Split-Lane BM=16 RD32 (reads X ONCE, 0 FP32 intermediate traffic).
;    grid=(M/16, 1, 1), block=256 (8w), regs=80 (MaxR=R77), smem=0x4000
; ============================================================================
align 256
k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70:
    S_S2R               R26, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R28, SR_CTAID_X, CTRL_WR(1, 1)          ; tile_id (0..M/16-1) (E)
    S_S2R               R18, SR_LANEID,  CTRL_WR(2, 1)          ; lane (0..31) (E)

    %assign _bn16s_z 0
    %rep 16
        S_MOV_I         _bn16s_z, BN16F_F32_ZERO, CTRL_ALU(1)
        %assign _bn16s_z (_bn16s_z + 1)
    %endrep

    S_MOV_C0            R30, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R20, 0x184, CTRL_ALU(1)                 ; K (mult of 256)
    S_MOV_C0            R22, 0x198, CTRL_ALU(1)                 ; B_imm
    S_MOV_C0            R23, 0x180, CTRL_ALU(6)                 ; M (mult of 32)

    S_LOP3_R            R25, R30, R31, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_LDG_E             R22, R30, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    ; Wait S2R(0..2 = mask 7) + B(bar 4 = mask 16) -> mask 23
    S_SHF_R_U32_2R      R25, RZ, 28, R28, CTRL_WAIT(23, 6)      ; tile_id * 16
    S_ISETP_U32_R       CMP_GE, P3, R25, R23, CTRL_ALU(1)       ; tile_id*16 >= M?
    S_ISETP_U32_I       CMP_EQ, P2, R22, 0, CTRL_YLD(13)        ; B == 0? (P3->EXIT >= 14c)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R22, 16, CTRL_YLD(13)
    S_SEL_I             R22, R22, 16, P2, CTRL_ALU(6)           ; clamp B <= 16

    S_SHF_R_U32_I       R27, R20, 8, CTRL_ALU(1)                ; n_sb = K / 256 (O)
    S_MOV_I             R30, 0, CTRL_ALU(1)                     ; sb_start = 0 (E)
    S_SHF_R_U32_I       R17, R26, 5, CTRL_ALU(4)                ; warp_id (0..7) (O)
    S_MOV_R             R68, R27, CTRL_ALU(1)                   ; sb_rem = n_sb (R27 gap=6c)

    ; Set up X ptrs (R52:53, R54:55 using R20=K!), P0/P1/P3/P4, SMEM (R69, R70, R71=1)
    BN16F_SETUP_X_SMEM_AND_PTRS

    ; Zero-Hole Split-Lane BM=16:
    ;   P5       = ((lane & 8) == 0)  -> True: w0_va, False: w1_va
    ;   src_slot = ((tile_id & 1) << 4) | ((lane & 16) >> 1) | (lane & 7)
    S_LOP3_I            R20, R18, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R18, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R18, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R28, 1,  LOP3_AND, CTRL_ALU(1)     ; half = tile_id & 1
    S_SHF_R_U32_I       R23, R28, 1,  CTRL_ALU(4)               ; bm = tile_id >> 1
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)         ; P5 = (lane & 8) == 0
    S_SHF_R_U32_I       R24, R24, 1,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(1)           ; half << 4
    S_IMAD_R            R16, R23, R27, RZ, CTRL_ALU(4)          ; bm * n_sb
    S_LOP3_R            R28, R21, R24, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R28, R28, R22, LOP3_OR, CTRL_ALU(1)     ; src_slot (0..15 or 16..31)

    ; Select tile_base = (P5 ? w0_va : w1_va) + (bm * n_sb) * 6400
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)                 ; w0_va lo
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)                 ; w0_va hi
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                 ; w1_va lo
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(6)                 ; w1_va hi (P5 >= 20c)
    S_SEL_R             R40, R20, R22, P5, CTRL_ALU(1)
    S_SEL_R             R41, R21, R23, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 6400, R40, CTRL_ALU(6)        ; tile_base

    ; Rolling VFP6 RD32 pointers: lo4(R40:41), hi2(R42:43), sc(R50:51)
    BN16F_VFP6_SETUP_PTRS R28

    ; Shared true double-buffered X+W + ping-pong LDS pipelined K-loop
    BN16F_VFP6_PIPE_KLOOP bn16f_swi

.bn16f_swi_ep:
    ; Drain all barriers (0..5) + satisfy >= 24c HMMA tensor-latency window before STS.64
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)          ; tid (E)
    S_S2R               R33, SR_LANEID,  CTRL_WR(1, 1)          ; lane (O)
    S_S2R               R35, SR_CTAID_X, CTRL_WR(2, 1)          ; tile_id (O)

    S_MOV_C0            R38, 0x160, CTRL_ALU(1)                 ; out_f16_va lo
    S_MOV_C0            R39, 0x164, CTRL_ALU(1)                 ; out_f16_va hi
    S_MOV_C0            R56, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R57, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R40, 0x180, CTRL_ALU(1)                 ; M (E)
    S_MOV_C0            R41, 0x188, CTRL_ALU(1)                 ; swap_gu (O)
    S_MOV_C0            R44, 0x198, CTRL_ALU(6)                 ; B_imm (E)

    S_LOP3_R            R59, R56, R57, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R59, 0, CTRL_YLD(13)
    S_LDG_E             R44, R56, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    ; Wait S2R(0..2 = mask 7) before offset math; wait B(bar 4 = mask 16) below
    S_NOP               CTRL_WAIT(7, 1)
    BN16F_EP_SMEM_OFFSETS
    S_IMAD_I            R42, R35, 16, R33, CTRL_ALU(1)          ; out_row = tile_id*16 + lane (E)

    S_ISETP_U32_I       CMP_LE, P2, R44, 16, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_SEL_I             R44, R44, 16, P2, CTRL_ALU(6)           ; clamp B <= 16
    S_ISETP_U32_I       CMP_EQ, P2, R44, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; --- Pass 0: Group 0 (R0..R7, tokens 0..7) ---
    S_STS_64            R37, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R6, CTRL_RD(5, 2)
    S_MOV_I             R60, 0, CTRL_ALU(6)                     ; group g = 0

.bn16f_swi_ep_red:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IMAD_I            R47, R60, 8, R34, CTRL_ALU(6)           ; tok = g*8 + warp_id (O, warp-uniform)
    S_ISETP_U32_R       CMP_GE, P2, R47, R44, CTRL_YLD(13)      ; tok >= B?
    S_BRA               .bn16f_swi_ep_next, PRED_P2, CTRL_ALU(5)

    ; All 32 lanes of active warp reduce w0 (lanes 0..15) and w1 (lanes 16..31)
    BN16F_EP_REDUCE_8W

    ; Exchange w1 (lanes 16..31) <-> w0 (lanes 0..15) via SHFL.BFLY 16 (all 32 lanes active!)
    S_SHFL_BFLY         R50, R48, 16, CTRL_WR(0, 4)             ; R48 gap from FADD = 6c >= 6c
    S_ISETP_U32_I       CMP_NE, P4, R41, 0, CTRL_WAIT_YLD(1, 13) ; wait SHFL bar 0; P4->SEL >= 6c
    S_SEL_R             R51, R50, R48, P4, CTRL_ALU(1)          ; gate = swap_gu ? w1 : w0
    S_SEL_R             R52, R48, R50, P4, CTRL_ALU(6)          ; up   = swap_gu ? w0 : w1

    ; Exact FP32 SiLU(gate) * up = (gate * rcp(1 + exp2(-gate * log2(e)))) * up -> FP16
    S_FMUL_I            R49, R51, BN16F_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R49, R49, CTRL_WR(0, 4)       ; bar 0 (cleared above)
    S_FADD_I            R49, R49, BN16F_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R49, R49, CTRL_WR(1, 4)       ; distinct bar 1
    S_FMUL_R            R51, R51, R49, CTRL_WAIT(2, 6)          ; gate * sigmoid(gate)
    S_FMUL_R            R51, R51, R52, CTRL_ALU(6)              ; silu(gate) * up
    S_F2F_F16_F32       R48, R51, CTRL_WR(2, 4)                 ; distinct bar 2, strict stall >= 4

    ; Coalesced 32-byte FP16 store by lanes 0..15 guarded by (lane < 16) && (out_row < M)
    S_ISETP_U32_I       CMP_LT, P2, R33, 16, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P2, R42, R40, CTRL_ALU(1), PRED_P2
    ; Parity: R47(O), R40(E), R42(E) -> 1O + 2E = 0 bank notes
    S_IMAD_R            R58, R47, R40, R42, CTRL_ALU(6)         ; tok * M + out_row
    ; Unconditionally drain bar 2 (F2F) here; P2->STG gap = 1 + 6 + 6 = 13c >= 12c
    S_IMAD_WIDE_U32_I   R56, R58, 2,   R38, CTRL_WAIT(4, 6)
    S_STG_E_U16         R56, 0,   R48, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.bn16f_swi_ep_next:
    ; Uniform CTA-wide early exit before inter-pass BAR.SYNC (saves 1 BAR.SYNC!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R60, 0, CTRL_ALU(1)         ; pass 1 already done?
    S_ISETP_U32_I       CMP_LE, P3, R44, 8, CTRL_YLD(12)        ; B <= 8 (no pass 1)?
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    ; --- Pass 1: Group 1 (R8..R15, tokens 8..15) ---
    S_BAR_SYNC          CTRL_ALU(6)
    S_STS_64            R37, 0,   R8,  CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R12, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R10, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R14, CTRL_RD(5, 2)
    S_MOV_I             R60, 1, CTRL_ALU(6)                     ; group g = 1
    S_BRA               .bn16f_swi_ep_red, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    BN16F_PAD_256
%endif ; !BN16F_PART3_ONLY
%endif ; !BN16F_PART2_ONLY

%ifndef BN16F_PART1_ONLY
%ifndef BN16F_PART3_ONLY
global k_gemv_bn16_vfp6_bm32_multi_sm70

; ============================================================================
; 3. k_gemv_bn16_vfp6_bm32_multi_sm70
;    1/2/3-Way Fused BM=32 V100-FP6 (QT_VFP6_RD32) Pipelined GEMV for B <= 16.
;    Drop-in cbuf0 ABI matching k_gemv_bn8_vfp6_bm32_multi_sm70 (0x160..0x1c4).
;    grid=(M_total/32, 1, 1), block=256 (8w), regs=80 (MaxR=R77), smem=0x4000
; ============================================================================
align 256
k_gemv_bn16_vfp6_bm32_multi_sm70:
    S_S2R               R26, SR_TID_X,   CTRL_WR(0, 1)          ; tid (E)
    S_S2R               R28, SR_CTAID_X, CTRL_WR(1, 1)          ; bm_glob (E)
    S_S2R               R18, SR_LANEID,  CTRL_WR(2, 1)          ; lane (E)

    %assign _bn16m_z 0
    %rep 16
        S_MOV_I         _bn16m_z, BN16F_F32_ZERO, CTRL_ALU(1)
        %assign _bn16m_z (_bn16m_z + 1)
    %endrep

    S_MOV_C0            R30, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R20, 0x184, CTRL_ALU(1)                 ; K (mult of 256) (E)
    S_MOV_C0            R22, 0x198, CTRL_ALU(1)                 ; B_imm (E)
    S_MOV_C0            R23, 0x180, CTRL_ALU(6)                 ; M_total (O)

    S_LOP3_R            R25, R30, R31, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_LDG_E             R22, R30, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    ; Wait S2R(0..2 = mask 7) + B(bar 4 = mask 16) -> mask 23
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_WAIT(23, 6)      ; bm_glob * 32
    S_ISETP_U32_R       CMP_GE, P3, R25, R23, CTRL_ALU(1)       ; bm_glob * 32 >= M_total?
    S_ISETP_U32_I       CMP_EQ, P2, R22, 0, CTRL_YLD(13)        ; B == 0?
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R22, 16, CTRL_YLD(13)
    S_SEL_I             R22, R22, 16, P2, CTRL_ALU(6)           ; clamp B <= 16

    S_SHF_R_U32_I       R27, R20, 8, CTRL_ALU(1)                ; n_sb = K / 256 (O)
    S_MOV_I             R30, 0, CTRL_ALU(1)                     ; sb_start = 0 (E)
    S_SHF_R_U32_I       R17, R26, 5, CTRL_ALU(4)                ; warp_id (O)
    S_MOV_R             R68, R27, CTRL_ALU(1)                   ; sb_rem = n_sb (E)

    ; Set up X ptrs (R52:53, R54:55), P0/P1/P3/P4, SMEM (R69, R70, R71=1)
    BN16F_SETUP_X_SMEM_AND_PTRS

    ; 1/2/3-way projection select -> R40:41 = W_cur_va, R24 = local_bm (uses P2, P5; preserves P0/P1/P3/P4!)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)                 ; W0_va lo (E)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)                 ; W0_va hi (O)
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                 ; bm_split1 (E)
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                 ; bm_split2 (O)
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                 ; W1_va lo (E)
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(1)                 ; W1_va hi (O)
    S_MOV_R             R24, R28,   CTRL_ALU(6)                 ; local_bm = bm_glob (E)
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R28, R20, CTRL_ALU(1), PRED_P2
    S_ISUB_R            R25, R28, R20, CTRL_YLD(12)             ; bm_glob - bm_split1 (O)
    S_SEL_R             R40, R22, R40, P2, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P2, CTRL_ALU(1)
    S_SEL_R             R24, R25, R24, P2, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1b8, CTRL_ALU(1)                 ; W2_va lo (E)
    S_MOV_C0            R23, 0x1bc, CTRL_ALU(1)                 ; W2_va hi (O)
    S_ISETP_U32_I       CMP_NE, P5, R21, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P5, R28, R21, CTRL_ALU(1), PRED_P5
    S_ISUB_R            R25, R28, R21, CTRL_YLD(12)             ; bm_glob - bm_split2 (O)
    S_SEL_R             R40, R22, R40, P5, CTRL_ALU(1)
    S_SEL_R             R41, R23, R41, P5, CTRL_ALU(1)
    S_SEL_R             R24, R25, R24, P5, CTRL_ALU(6)

    ; tile_base (R40:41) = W_cur_va + (local_bm * n_sb) * 6400
    S_IMAD_R            R24, R24, R27, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R24, 6400, R40, CTRL_ALU(6)

    ; Rolling VFP6 RD32 pointers: lo4(R40:41), hi2(R42:43), sc(R50:51)
    BN16F_CALC_SLOT     R28, R18, R25, R26, R27
    BN16F_VFP6_SETUP_PTRS R28

    ; Shared true double-buffered X+W + ping-pong LDS VFP6 K-loop (176 slots)
    BN16F_VFP6_PIPE_KLOOP bn16f_m32

.bn16f_m32_ep:
    ; Drain all barriers (0..5) + satisfy >= 24c HMMA tensor-latency window before STS.64
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)          ; tid (E)
    S_S2R               R33, SR_LANEID,  CTRL_WR(1, 1)          ; lane (O)
    S_S2R               R35, SR_CTAID_X, CTRL_WR(2, 1)          ; bm_glob (O)

    S_MOV_C0            R38, 0x160, CTRL_ALU(1)                 ; Y0_va lo (E)
    S_MOV_C0            R39, 0x164, CTRL_ALU(1)                 ; Y0_va hi (O)
    S_MOV_C0            R56, 0x178, CTRL_ALU(1)                 ; state_va lo (E)
    S_MOV_C0            R57, 0x17c, CTRL_ALU(1)                 ; state_va hi (O)
    S_MOV_C0            R40, 0x180, CTRL_ALU(1)                 ; M_total (E)
    S_MOV_C0            R41, 0x188, CTRL_ALU(1)                 ; ldY0 (O)
    S_MOV_C0            R42, 0x18c, CTRL_ALU(1)                 ; out_flag (E)
    S_MOV_C0            R44, 0x198, CTRL_ALU(6)                 ; B_imm (E)

    S_LOP3_R            R59, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R41, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R59, 0, CTRL_YLD(12)
    S_LDG_E             R44, R56, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    S_SEL_R             R41, R41, R40, P3, CTRL_WAIT(7, 6)      ; ldY0 = nz ? ldY0 : M_total; wait S2R(0..2)

    ; 1/2/3-way output select -> Y_cur_va (R38:39), ldY_cur (R41), local_bm (R43)
    S_MOV_R             R43, R35,   CTRL_ALU(1)                 ; local_bm = bm_glob (O)
    S_MOV_C0            R48, 0x190, CTRL_ALU(1)                 ; bm_split1 (E)
    S_MOV_C0            R49, 0x194, CTRL_ALU(1)                 ; bm_split2 (O)
    S_MOV_C0            R50, 0x1a8, CTRL_ALU(1)                 ; Y1_va lo (E)
    S_MOV_C0            R51, 0x1ac, CTRL_ALU(1)                 ; Y1_va hi (O)
    S_MOV_C0            R52, 0x1b0, CTRL_ALU(6)                 ; ldY1 (E)
    S_ISETP_U32_I       CMP_NE, P2, R48, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R35, R48, CTRL_ALU(1), PRED_P2
    S_ISUB_R            R53, R35, R48, CTRL_YLD(12)
    S_SEL_R             R38, R50, R38, P2, CTRL_ALU(1)
    S_SEL_R             R39, R51, R39, P2, CTRL_ALU(1)
    S_SEL_R             R41, R52, R41, P2, CTRL_ALU(1)
    S_SEL_R             R43, R53, R43, P2, CTRL_ALU(1)
    S_MOV_C0            R50, 0x1c0, CTRL_ALU(1)                 ; Y2_va lo (E)
    S_MOV_C0            R51, 0x1c4, CTRL_ALU(1)                 ; Y2_va hi (O)
    S_MOV_C0            R52, 0x1b4, CTRL_ALU(6)                 ; ldY2 (E)
    S_ISETP_U32_I       CMP_NE, P3, R49, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P3, R35, R49, CTRL_ALU(1), PRED_P3
    S_ISUB_R            R53, R35, R49, CTRL_YLD(12)
    S_SEL_R             R38, R50, R38, P3, CTRL_ALU(1)
    S_SEL_R             R39, R51, R39, P3, CTRL_ALU(1)
    S_SEL_R             R41, R52, R41, P3, CTRL_ALU(1)
    S_SEL_R             R43, R53, R43, P3, CTRL_ALU(6)

    BN16F_EP_SMEM_OFFSETS
    S_IMAD_I            R45, R43, 32, R33, CTRL_ALU(1)          ; local_row = local_bm*32 + lane (O)

    S_ISETP_U32_I       CMP_LE, P2, R44, 16, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_SEL_I             R44, R44, 16, P2, CTRL_ALU(6)           ; clamp B <= 16
    S_ISETP_U32_I       CMP_EQ, P2, R44, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; --- Pass 0: Group 0 (R0..R7, tokens 0..7) ---
    S_STS_64            R37, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R6, CTRL_RD(5, 2)
    S_MOV_I             R60, 0, CTRL_ALU(6)                     ; group g = 0

.bn16f_m32_ep_red:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IMAD_I            R47, R60, 8, R34, CTRL_ALU(6)           ; tok = g*8 + warp_id (O)
    S_ISETP_U32_R       CMP_GE, P2, R47, R44, CTRL_ALU(1)       ; tok >= B?
    S_ISETP_U32_R       CMP_GE, P3, R45, R41, CTRL_YLD(12)      ; local_row >= ldY_cur?
    S_BRA               .bn16f_m32_ep_next, PRED_P2, CTRL_ALU(5)
    S_BRA               .bn16f_m32_ep_next, PRED_P3, CTRL_ALU(5)

    BN16F_EP_REDUCE_8W

    ; Direct output: Y_cur[tok * ldY_cur + local_row] (split avoids 3-odd bank note on R47,R41,R45)
    S_IMAD_R            R58, R47, R41, RZ,  CTRL_ALU(6)
    S_IADD3_R           R58, R58, R45, RZ,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R42, 2, CTRL_YLD(13)
    S_BRA               .bn16f_m32_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R56, R58, 4, R38, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R42, 0, CTRL_YLD(13)
    S_LDG_E             R59, R56, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R48, R48, R59, CTRL_ALU(6), PRED_P5
    S_STG_E             R56, 0, R48, CTRL_RD(5, 2)
    S_BRA               .bn16f_m32_ep_next, PRED_PT, CTRL_WAIT(32, 5)

.bn16f_m32_f16:
    S_IMAD_WIDE_U32_I   R56, R58, 2, R38, CTRL_ALU(6)
    S_F2F_F16_F32       R48, R48, CTRL_WR(3, 4)                 ; XU F2F strict stall >= 4
    S_STG_E_U16         R56, 0, R48, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)

.bn16f_m32_ep_next:
    ; Uniform CTA-wide early exit before inter-pass BAR.SYNC (saves 1 BAR.SYNC!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R60, 0, CTRL_ALU(1)         ; pass 1 already done?
    S_ISETP_U32_I       CMP_LE, P3, R44, 8, CTRL_YLD(12)        ; B <= 8 (no pass 1)?
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    ; --- Pass 1: Group 1 (R8..R15, tokens 8..15) ---
    S_BAR_SYNC          CTRL_ALU(6)
    S_STS_64            R37, 0,   R8,  CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R12, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R10, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R14, CTRL_RD(5, 2)
    S_MOV_I             R60, 1, CTRL_ALU(6)                     ; group g = 1
    S_BRA               .bn16f_m32_ep_red, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    BN16F_PAD_256
%endif ; !BN16F_PART3_ONLY
%endif ; !BN16F_PART1_ONLY

%ifndef BN16F_PART1_ONLY
%ifndef BN16F_PART2_ONLY
global k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70

; ============================================================================
; 4. k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70
;    Register-tightened (MaxR=R61, QMD regs=64 -> 4 CTAs/SM = 320 CTAs/wave)
;    Fused gate_proj + up_proj + exact FP32 SiLU(gate)*up -> FP16 for B <= 16.
;    Zero-Hole Split-Lane BM=16 RD32 (reads X ONCE, 0 FP32 intermediate traffic).
;    grid=(M/16, 1, 1) [544 CTAs = 2 waves (320+224) @ M=8704], block=256 (8w),
;    regs=64 (MaxR=R61 <= 61, +2 ITS = 64), smem=0x4000 (4*16K = 64K <= 64K 0x11).
; ============================================================================
align 256
k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70:
    S_S2R               R26, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R28, SR_CTAID_X, CTRL_WR(1, 1)          ; tile_id (0..M/16-1) (E)
    S_S2R               R18, SR_LANEID,  CTRL_WR(2, 1)          ; lane (0..31) (E)

    %assign _bn16s64_z 0
    %rep 16
        S_MOV_I         _bn16s64_z, BN16F_F32_ZERO, CTRL_ALU(1)
        %assign _bn16s64_z (_bn16s64_z + 1)
    %endrep

    S_MOV_C0            R30, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R20, 0x184, CTRL_ALU(1)                 ; K (mult of 256)
    S_MOV_C0            R22, 0x198, CTRL_ALU(1)                 ; B_imm
    S_MOV_C0            R23, 0x180, CTRL_ALU(6)                 ; M (mult of 32)

    S_LOP3_R            R25, R30, R31, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_LDG_E             R22, R30, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    ; Wait S2R(0..2 = mask 7) + B(bar 4 = mask 16) -> mask 23
    S_SHF_R_U32_2R      R25, RZ, 28, R28, CTRL_WAIT(23, 6)      ; tile_id * 16
    S_ISETP_U32_R       CMP_GE, P3, R25, R23, CTRL_ALU(1)       ; tile_id*16 >= M?
    S_ISETP_U32_I       CMP_EQ, P2, R22, 0, CTRL_YLD(13)        ; B == 0? (P3->EXIT >= 14c)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R22, 16, CTRL_YLD(13)
    S_SEL_I             R22, R22, 16, P2, CTRL_ALU(6)           ; clamp B <= 16

    S_SHF_R_U32_I       R27, R20, 8, CTRL_ALU(1)                ; n_sb = K / 256 (O)
    S_SHF_R_U32_I       R17, R26, 5, CTRL_ALU(4)                ; warp_id (0..7) (O)
    S_MOV_R             R54, R27, CTRL_ALU(1)                   ; sb_rem = n_sb (E)

    ; P0 = P3 = (warp_id < B), P1 = P4 = (warp_id + 8 < B)
    S_IADD3_I           R23, R17, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R22, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R23, R22, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R17, R22, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R23, R22, CTRL_ALU(1)

    ; x_ptr_g0 (R48:49) = x_f16_va + (warp_id*K + lane*8)*2  (sb_start == 0)
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(1)
    S_SHL_I             R24, R18, 3, CTRL_ALU(6)                ; lane * 8 (E)
    ; Parity: R17(O), R20(E), R24(E) -> 1O + 2E = 0 bank notes
    S_IMAD_R            R24, R17, R20, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R24, 2,   R48, CTRL_ALU(1)         ; x_ptr_g0 (R48:49)

    ; Pre-swizzled 0-way bank-conflict-free X SMEM offsets: s_x_st (R55, O), s_x_ld (R56, E)
    S_SHF_R_U32_I       R24, R18, 3, CTRL_ALU(1)                ; chunk64_x
    S_LOP3_I            R25, R18, 7, LOP3_AND, CTRL_ALU(6)      ; c8_x
    S_LOP3_R            R25, R25, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R24, R24, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R25, R25, 4,  CTRL_ALU(6)
    S_IADD3_R           R55, R24, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R55, R55, R25, RZ, CTRL_ALU(1)

    S_LOP3_I            R24, R18, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R18, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1, CTRL_ALU(1)                ; chunk64 (0..3)
    S_LOP3_I            R21, R17, 1, LOP3_AND, CTRL_ALU(6)      ; half32 (0..1)
    S_IMAD_I            R24, R25, 4, R24, CTRL_ALU(1)           ; x_row (0..7)
    S_SHL_I             R21, R21, 2, CTRL_ALU(6)                ; h4 (0 or 4)
    S_SHL_I             R56, R23, 10, CTRL_ALU(1)               ; chunk64 * 1024
    S_LOP3_I            R25, R24, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R25, R25, R21, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R25, RZ, 28, R25, CTRL_ALU(1)           ; swz_x << 4
    S_IMAD_I            R56, R24, 128, R56, CTRL_ALU(6)
    S_LOP3_R            R56, R56, R25, LOP3_OR, CTRL_ALU(1)

    ; Zero-Hole Split-Lane BM=16:
    ;   P5       = ((lane & 8) == 0)  -> True: w0_va, False: w1_va
    ;   src_slot = ((tile_id & 1) << 4) | ((lane & 16) >> 1) | (lane & 7)
    S_LOP3_I            R20, R18, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R18, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R18, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R28, 1,  LOP3_AND, CTRL_ALU(1)     ; half = tile_id & 1
    S_SHF_R_U32_I       R23, R28, 1,  CTRL_ALU(4)               ; bm = tile_id >> 1
    S_ISETP_U32_I       CMP_EQ, P5, R20, 0, CTRL_ALU(1)         ; P5 = (lane & 8) == 0
    S_SHF_R_U32_I       R24, R24, 1,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R22, RZ, 28, R22, CTRL_ALU(1)           ; half << 4
    S_IMAD_R            R16, R23, R27, RZ, CTRL_ALU(4)          ; bm * n_sb
    S_LOP3_R            R28, R21, R24, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R28, R28, R22, LOP3_OR, CTRL_ALU(1)     ; src_slot (0..31) (E)

    ; Select tile_base (R46:47) = (P5 ? w0_va : w1_va) + (bm * n_sb) * 6400
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)                 ; w0_va lo
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)                 ; w0_va hi
    S_MOV_C0            R22, 0x1a0, CTRL_ALU(1)                 ; w1_va lo
    S_MOV_C0            R23, 0x1a4, CTRL_ALU(6)                 ; w1_va hi (P5 >= 20c)
    S_SEL_R             R46, R20, R22, P5, CTRL_ALU(1)
    S_SEL_R             R47, R21, R23, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R16, 6400, R46, CTRL_ALU(6)        ; tile_base (R46:47)

    ; Rolling lo4_ptr (R46:47) & packed positive offsets w_delta_pack (R57):
    ;   delta_hi2 = 512 - slot*8   (264..512)
    ;   delta_sc  = (6144 + (warp_id>>1)*64 + slot*2) - (warp_id*768 + slot*16) (526..6144)
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)                ; grp = warp_id >> 1 (O)
    S_SHF_R_U32_2R      R25, RZ, 28, R28, CTRL_ALU(1)           ; slot * 16 (O)
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)           ; slot * 8  (E)
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(6)           ; slot * 2  (O)
    S_IMAD_I            R25, R17, 768, R25, CTRL_ALU(1)         ; lo4_off (O)
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(1)         ; grp*64 + slot*2 (O)
    S_MOV_I             R24, 512, CTRL_ALU(6)                   ; 512 (E)
    S_IADD3_I           R27, R27, 6144, RZ, CTRL_ALU(1)         ; sc_off (O)
    S_ISUB_R            R26, R24, R26, CTRL_ALU(4)              ; delta_hi2 (E)
    S_ISUB_R            R27, R27, R25, CTRL_ALU(6)              ; delta_sc  (O)
    S_SHF_R_U32_2R      R27, RZ, 16, R27, CTRL_ALU(4)           ; delta_sc << 16 (O)
    S_LOP3_R            R57, R27, R26, LOP3_OR, CTRL_ALU(1)     ; w_delta_pack (O)
    S_IMAD_WIDE_U32_I   R46, R25, 1, R46, CTRL_ALU(6)           ; lo4_ptr = tile_base + lo4_off

    ; R0..R61 double-buffered X+W pipelined K-loop
    BN16F_VFP6_PIPE_KLOOP_R64 bn16f_swi64

.bn16f_swi64_ep:
    ; Drain all barriers (0..5) + satisfy >= 24c HMMA tensor-latency window before STS.64
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)          ; tid (E)
    S_S2R               R33, SR_LANEID,  CTRL_WR(1, 1)          ; lane (O)
    S_S2R               R35, SR_CTAID_X, CTRL_WR(2, 1)          ; tile_id (O)

    S_MOV_C0            R38, 0x160, CTRL_ALU(1)                 ; out_f16_va lo
    S_MOV_C0            R39, 0x164, CTRL_ALU(1)                 ; out_f16_va hi
    S_MOV_C0            R56, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R57, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R40, 0x180, CTRL_ALU(1)                 ; M (E)
    S_MOV_C0            R41, 0x188, CTRL_ALU(1)                 ; swap_gu (O)
    S_MOV_C0            R44, 0x198, CTRL_ALU(6)                 ; B_imm (E)

    S_LOP3_R            R59, R56, R57, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R59, 0, CTRL_YLD(13)
    S_LDG_E             R44, R56, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    ; Wait S2R(0..2 = mask 7) before offset math; wait B(bar 4 = mask 16) below
    S_NOP               CTRL_WAIT(7, 1)
    BN16F_EP_SMEM_OFFSETS
    S_IMAD_I            R42, R35, 16, R33, CTRL_ALU(1)          ; out_row = tile_id*16 + lane (E)

    S_ISETP_U32_I       CMP_LE, P2, R44, 16, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_SEL_I             R44, R44, 16, P2, CTRL_ALU(6)           ; clamp B <= 16
    S_ISETP_U32_I       CMP_EQ, P2, R44, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; --- Pass 0: Group 0 (R0..R7, tokens 0..7) ---
    S_STS_64            R37, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R6, CTRL_RD(5, 2)
    S_MOV_I             R60, 0, CTRL_ALU(6)                     ; group g = 0

.bn16f_swi64_ep_red:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IMAD_I            R47, R60, 8, R34, CTRL_ALU(6)           ; tok = g*8 + warp_id (O, warp-uniform)
    S_ISETP_U32_R       CMP_GE, P2, R47, R44, CTRL_YLD(13)      ; tok >= B?
    S_BRA               .bn16f_swi64_ep_next, PRED_P2, CTRL_ALU(5)

    ; All 32 lanes of active warp reduce w0 (lanes 0..15) and w1 (lanes 16..31)
    BN16F_EP_REDUCE_8W

    ; Exchange w1 (lanes 16..31) <-> w0 (lanes 0..15) via SHFL.BFLY 16 (all 32 lanes active!)
    S_SHFL_BFLY         R50, R48, 16, CTRL_WR(0, 4)             ; R48 gap from FADD = 6c >= 6c
    S_ISETP_U32_I       CMP_NE, P4, R41, 0, CTRL_WAIT_YLD(1, 13) ; wait SHFL bar 0; P4->SEL >= 6c
    S_SEL_R             R51, R50, R48, P4, CTRL_ALU(1)          ; gate = swap_gu ? w1 : w0
    S_SEL_R             R52, R48, R50, P4, CTRL_ALU(6)          ; up   = swap_gu ? w0 : w1

    ; Exact FP32 SiLU(gate) * up = (gate * rcp(1 + exp2(-gate * log2(e)))) * up -> FP16
    S_FMUL_I            R49, R51, BN16F_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R49, R49, CTRL_WR(0, 4)       ; bar 0 (cleared above)
    S_FADD_I            R49, R49, BN16F_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R49, R49, CTRL_WR(1, 4)       ; distinct bar 1
    S_FMUL_R            R51, R51, R49, CTRL_WAIT(2, 6)          ; gate * sigmoid(gate)
    S_FMUL_R            R51, R51, R52, CTRL_ALU(6)              ; silu(gate) * up
    S_F2F_F16_F32       R48, R51, CTRL_WR(2, 4)                 ; distinct bar 2, strict stall >= 4

    ; Coalesced 32-byte FP16 store by lanes 0..15 guarded by (lane < 16) && (out_row < M)
    S_ISETP_U32_I       CMP_LT, P2, R33, 16, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_LT, P2, R42, R40, CTRL_ALU(1), PRED_P2
    ; Parity: R47(O), R40(E), R42(E) -> 1O + 2E = 0 bank notes
    S_IMAD_R            R58, R47, R40, R42, CTRL_ALU(6)         ; tok * M + out_row
    ; Unconditionally drain bar 2 (F2F) here; P2->STG gap = 1 + 6 + 6 = 13c >= 12c
    S_IMAD_WIDE_U32_I   R56, R58, 2,   R38, CTRL_WAIT(4, 6)
    S_STG_E_U16         R56, 0,   R48, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.bn16f_swi64_ep_next:
    ; Uniform CTA-wide early exit before inter-pass BAR.SYNC (saves 1 BAR.SYNC!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R60, 0, CTRL_ALU(1)         ; pass 1 already done?
    S_ISETP_U32_I       CMP_LE, P3, R44, 8, CTRL_YLD(12)        ; B <= 8 (no pass 1)?
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    ; --- Pass 1: Group 1 (R8..R15, tokens 8..15) ---
    S_BAR_SYNC          CTRL_ALU(6)
    S_STS_64            R37, 0,   R8,  CTRL_RD(5, 1)
    S_STS_64            R37, 16,  R12, CTRL_RD(5, 1)
    S_STS_64            R37, 288, R10, CTRL_RD(5, 1)
    S_STS_64            R37, 304, R14, CTRL_RD(5, 2)
    S_MOV_I             R60, 1, CTRL_ALU(6)                     ; group g = 1
    S_BRA               .bn16f_swi64_ep_red, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    BN16F_PAD_256
%endif ; !BN16F_PART2_ONLY
%endif ; !BN16F_PART1_ONLY
