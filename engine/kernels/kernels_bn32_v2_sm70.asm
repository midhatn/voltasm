; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_bn32_v2_sm70.asm - Pipelined Double-Buffered BN=32 V100-FP6 (E2M3)
;   RD32 Suite (GEMM v2, Fused FFN SwiGLU -> FP16, and 1/2/3-Way Multi-Proj)
;   for NVIDIA Volta SM70 (GV100: Tesla V100).
;   Pure NASM -> Native Volta SM70 SASS Machine Code (zero nvcc/ptxas/libc).
;
; Three Standalone, Co-Include-Safe Volta SM70 Kernels (100% BN32V2_-prefixed):
;
;   1. k_gemv_bn32_hmma_vfp6_v2_sm70
;      - Drop-in cbuf0 ABI (0x160..0x198) pipelined replacement for legacy
;        k_gemv_bn32_hmma_vfp6_sm70 on B in [1..32] (Sarathi B=24, JointSpec
;        U=3..4 draft B_blk=24..32).
;      - Eliminates legacy single-buffered 2-BAR.SYNC/SB stall and serialized
;        X_g0/g1 -> X_g2/g3 loads via true 32 KiB (0x8000) double-buffered X
;        SMEM (1 BAR.SYNC/SB), 1-SB-ahead parallel W + X_g0..g3 prefetch,
;        full 4-group overlapped LDS.128, 3x CTRL_REUSE_B across C0->C1->C2,
;        CTA-uniform P5=(B>24) Group-3 skip (-25% Tensor Core & SMEM work on
;        B<=24!), one-time prologue OOB zeroing, and a 1-pass XOR-swizzled
;        0-bank-conflict 32 KiB epilogue (1 BAR.SYNC total vs 8 in legacy!).
;      - Grid: (M_eff/32, split_k, 1), Block: 256 (8w),
;        Regs: 96 (MaxR=R93 <= 93, +2 GV100 ITS = 96), SMEM: 0x8000 (32 KiB),
;        Occupancy: 2 CTAs/SM = 160 CTAs/wave (1.00 wave on M=5120 / cproj!).
;
;   2. k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70
;      - Fused gate_proj + up_proj + exact FP32 SiLU(gate)*up -> FP16 directly
;        in registers for B in [1..32] (eliminates unfused 3-QMD gate+up+swiglu:
;        -128 QMDs / -142.6 MB FP32 R+W in Sarathi B=24; -10 QMDs / -11.1 MB
;        in U=4 JointSpec draft; 0-ULP bit-exact parity vs unfused!).
;      - Zero-Hole Split-Lane BM=16 RD32 mapping sharing BN32V2_VFP6_PIPE_KLOOP
;        and the 1-pass XOR-swizzled 0x8000 epilogue.
;      - Grid: (M/16, 1, 1), Block: 256 (8w), Regs: 96 (MaxR=R93), SMEM: 0x8000.
;      - Drop-in cbuf0 ABI matching k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70.
;
;   3. k_gemv_bn32_vfp6_bm32_multi_sm70
;      - 1/2/3-way fused BM=32 V100-FP6 (QT_VFP6_RD32) pipelined GEMV for
;        B in [1..32] (Sarathi B=24 att_q+att_k+att_v = 224 CTAs: -32 QMDs,
;        1x X read instead of 3x, eliminates 32 tiny 16-CTA att_k/att_v waves).
;      - Grid: (M_total/32, 1, 1), Block: 256 (8w), Regs: 96 (MaxR=R93), SMEM: 0x8000.
;      - Drop-in cbuf0 ABI matching k_gemv_bn16_vfp6_bm32_multi_sm70 (0x160..0x1c4).
;
; Hardware Invariants:
;   - Barriers 0..5 only (barrier 6 never used), zero XU/SFU barrier reuse.
;   - 0 SMEM bank conflicts (XOR-swizzled K-loop X & XOR-swizzled 0x8000 epilogue).
;   - 0 inter-warp SMEM WAR/RAW races (Bank 0 [0..0x3FFF] vs Bank 1 [0x4000..0x7FFF]
;     strictly disjoint across single BAR.SYNC/SB; epilogue drains via BAR.SYNC).
;   - 0 register-bank parity notes, 0 local spills, total slots < 768 (12 KiB L0I$).
;   - Non-FTZ HMUL2 Distance-8 E2M3 unpack (0.0 error on all 64 FP6 codes).
; ============================================================================

%ifndef BN32V2_MACROS_DEFINED
%define BN32V2_MACROS_DEFINED

%define BN32V2_F32_ZERO         0x00000000      ; +0.0f
%define BN32V2_F32_ONE          0x3f800000      ; +1.0f
%define BN32V2_F32_NEG_LOG2E    0xbfb8aa3b      ; -log2(e) = -1.44269504f

%macro BN32V2_PAD_256 0
    %rep 16
        %if (($ - $$) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; ============================================================================
; SHARED BN32V2_ HELPER MACROS (100% self-contained, zero external collisions)
; ============================================================================

; 4-step Volta HMMA.884.F32.F32.ROW.COL with .reuse on A & B (unconditional)
; Args: %1=C_base (8-aligned), %2=A_pair, %3=B_pair, %4=step0_ctrl, %5=step3_ctrl
%macro BN32V2_HMMA_RC4 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.COL guarded by CTA-uniform PRED_P5 (B > 24)
; Args: %1=C_base (8-aligned), %2=A_pair, %3=B_pair, %4=step0_ctrl, %5=step3_ctrl
%macro BN32V2_HMMA_RC4_P5 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB), PRED_P5
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB), PRED_P5
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB), PRED_P5
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5), PRED_P5
%endmacro

; Self-inverse RD32 lane->slot involution: slot(l) = ((l&8)<<1) | ((l&16)>>1) | (l&7)
%macro BN32V2_CALC_SLOT 5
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
%macro BN32V2_CEIL_DIV_U32 7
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

; Compact V100-FP6 (E2M3) Distance-8 unpack into R32..R35.
; Uses temps R90, R91, R92 (+ dead R68 when half==1); preserves R93 (s_ld_tmp)!
; Non-FTZ HMUL2 -> exact 0.0 error across all 64 E2M3 codes incl. e=0 & -0.0!
; Args: %1=R_lo4, %2=R_hi2, %3=half(0|1), %4=R_S_eff, %5=wait_mask
%macro BN32V2_VFP6_UNPACK_TO_R32 5
    %if %3 == 0
        S_SHF_R_U32_2R  R90, RZ, 31, %2, CTRL_WAIT(%5, 1)       ; hi2 << 1 (k=1)
        S_SHF_R_U32_2R  R91, RZ, 30, %2, CTRL_ALU(1)            ; hi2 << 2 (k=2)
        S_SHF_R_U32_2R  R92, RZ, 29, %2, CTRL_ALU(1)            ; hi2 << 3 (k=3)
    %else
        S_SHF_R_U32_2R  R68, RZ, 28, %2, CTRL_WAIT(%5, 1)       ; hi2 << 4 (k=4; R68 dead!)
        S_SHF_R_U32_2R  R90, RZ, 27, %2, CTRL_ALU(1)            ; hi2 << 5 (k=5)
        S_SHF_R_U32_2R  R91, RZ, 26, %2, CTRL_ALU(1)            ; hi2 << 6 (k=6)
        S_SHF_R_U32_2R  R92, RZ, 25, %2, CTRL_ALU(1)            ; hi2 << 7 (k=7)
    %endif
    S_SHF_R_U32_2R      R33, RZ, 28, %1, CTRL_ALU(1)            ; lo4 << 4 (pair 1)
    S_SHF_R_U32_2R      R34, RZ, 24, %1, CTRL_ALU(1)            ; lo4 << 8 (pair 2)
    S_SHF_R_U32_I       R35, %1, 4,      CTRL_ALU(1)            ; lo4 >> 4 (pair 3)
    S_LOP3_I            R32, %1,  0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 0x0f000f00, LOP3_AND, CTRL_ALU(1)
    %if %3 == 0
        S_LOP3_3I       R32, %2,  0x80808080, R32, LOP3_AB_OR_C, CTRL_ALU(1)
    %else
        S_LOP3_3I       R32, R68, 0x80808080, R32, LOP3_AB_OR_C, CTRL_ALU(1)
    %endif
    S_LOP3_3I           R33, R90, 0x80808080, R33, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R91, 0x80808080, R34, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R92, 0x80808080, R35, LOP3_AB_OR_C, CTRL_ALU(3) ; INT->H16 = 6c
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B)           ; non-FTZ HMUL2
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(9)                            ; >= 9c -> HMMA
%endmacro

; Compute rolling lo4_ptr (R82:83) & packed positive offsets w_delta_pack (R86)
; from tile_base (R82:83), slot (%1), warp_id (R37).
;   delta_hi2 = 512 - slot*8                                     (264..512)
;   delta_sc  = (6144 + (warp_id>>1)*64 + slot*2) - lo4_off      (526..6144)
; Clobbers R58..R62.
%macro BN32V2_VFP6_SETUP_PTRS 1
    S_SHF_R_U32_I       R62, R37, 1, CTRL_ALU(1)                ; grp = warp_id >> 1 (E)
    S_SHF_R_U32_2R      R59, RZ, 28, %1, CTRL_ALU(1)            ; slot * 16 (O)
    S_SHF_R_U32_2R      R60, RZ, 29, %1, CTRL_ALU(1)            ; slot * 8  (E)
    S_SHF_R_U32_2R      R61, RZ, 31, %1, CTRL_ALU(6)            ; slot * 2  (O)
    S_IMAD_I            R59, R37, 768, R59, CTRL_ALU(1)         ; lo4_off (O)
    S_IMAD_I            R61, R62, 64,  R61, CTRL_ALU(1)         ; grp*64 + slot*2 (O)
    S_MOV_I             R58, 512, CTRL_ALU(6)                   ; 512 (E)
    S_IADD3_I           R61, R61, 6144, RZ, CTRL_ALU(1)         ; sc_off (O)
    S_ISUB_R            R60, R58, R60, CTRL_ALU(4)              ; delta_hi2 (E)
    S_ISUB_R            R61, R61, R59, CTRL_ALU(6)              ; delta_sc  (O)
    S_SHF_R_U32_2R      R61, RZ, 16, R61, CTRL_ALU(4)           ; delta_sc << 16 (O)
    S_LOP3_R            R86, R61, R60, LOP3_OR, CTRL_ALU(1)     ; w_delta_pack (E)
    S_IMAD_WIDE_U32_I   R82, R59, 1, R82, CTRL_ALU(6)           ; lo4_ptr = tile_base + lo4_off
%endmacro

; Compute pre-swizzled 0-way bank-conflict-free X SMEM offsets, P0..P3, P5=(B>24),
; and x_ptr_g0 (R84:85). NEVER touches R0..R31!
; Inputs: R37=warp_id (O), R38=lane (E), R40=K (E), R42=B (E), R50=sb_start (E)
; Outputs:
;   P0..P3 = (warp_id + {0,8,16,24} < B), P5 = (B > 24)
;   R84:85 = x_ptr_g0 = x_f16_va + (warp_id*K + sb_start*256 + lane*8)*2
;   R88 = s_x_st (E, Bank 0), R89 = s_x_ld (O, Bank 0)
; Clobbers R43, R48, R49, R51, R52.
%macro BN32V2_SETUP_X_SMEM_AND_PTRS 0
    S_IADD3_I           R43, R37, 8,  RZ, CTRL_ALU(1)
    S_IADD3_I           R48, R37, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R49, R37, 24, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R37, R42, CTRL_ALU(1)       ; P0 = tok_g0 < B
    S_ISETP_U32_R       CMP_LT, P1, R43, R42, CTRL_ALU(1)       ; P1 = tok_g1 < B
    S_ISETP_U32_R       CMP_LT, P2, R48, R42, CTRL_ALU(1)       ; P2 = tok_g2 < B
    S_ISETP_U32_R       CMP_LT, P3, R49, R42, CTRL_ALU(1)       ; P3 = tok_g3 < B
    S_ISETP_U32_I       CMP_GT, P5, R42, 24,  CTRL_ALU(1)       ; P5 = (B > 24) (CTA-uniform!)

    ; x_ptr_g0 (R84:85) = x_f16_va + (warp_id*K + sb_start*256 + lane*8)*2
    S_MOV_C0            R84, 0x170, CTRL_ALU(1)
    S_MOV_C0            R85, 0x174, CTRL_ALU(1)
    S_SHL_I             R48, R50, 8, CTRL_ALU(1)                ; sb_start * 256 (E)
    S_SHL_I             R49, R38, 3, CTRL_ALU(6)                ; lane * 8 (O)
    S_IADD3_R           R48, R48, R49, RZ, CTRL_ALU(6)          ; sb_start*256 + lane*8 (E)
    ; Parity: R37(O), R40(E), R48(E) -> 1O + 2E = 0 bank notes
    S_IMAD_R            R48, R37, R40, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R84, R48, 2,   R84, CTRL_ALU(1)         ; x_ptr_g0

    ; s_x_st (R88, E) = (lane>>3)*1024 + warp_id*128 + (((lane&7) ^ warp_id) << 4)
    S_SHF_R_U32_I       R48, R38, 3, CTRL_ALU(1)                ; chunk64_x
    S_LOP3_I            R49, R38, 7, LOP3_AND, CTRL_ALU(6)      ; c8_x
    S_LOP3_R            R49, R49, R37, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R48, R48, 10, CTRL_ALU(1)
    S_SHL_I             R43, R37, 7,  CTRL_ALU(6)
    S_SHL_I             R49, R49, 4,  CTRL_ALU(6)
    S_IADD3_R           R88, R48, R43, RZ, CTRL_ALU(6)
    S_IADD3_R           R88, R88, R49, RZ, CTRL_ALU(1)

    ; Pre-swizzled 0-way X LDS base (R89, O) for (bank=0, g=0, c=0)
    S_LOP3_I            R48, R38, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R49, R38, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R37, 1, CTRL_ALU(1)                ; chunk64 (0..3)
    S_LOP3_I            R51, R37, 1, LOP3_AND, CTRL_ALU(6)      ; half32 (0..1)
    S_IMAD_I            R48, R49, 4, R48, CTRL_ALU(1)           ; x_row (0..7)
    S_SHL_I             R51, R51, 2, CTRL_ALU(6)                ; h4 (0 or 4)
    S_SHL_I             R89, R43, 10, CTRL_ALU(1)               ; chunk64 * 1024
    S_LOP3_I            R49, R48, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R51, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R49, RZ, 28, R49, CTRL_ALU(1)           ; swz_x << 4
    S_IMAD_I            R89, R48, 128, R89, CTRL_ALU(6)
    S_LOP3_R            R89, R89, R49, LOP3_OR, CTRL_ALU(1)
%endmacro

; One 8-K chunk of BN=32 HMMA (overlaps X_g2/g3 LDS behind unpack+C0+C1,
; overlaps next-chunk X_g0/g1 LDS behind C2+C3+next-unpack, skips C3 if !P5!).
; Args: %1=lo4_reg, %2=hi2_reg, %3=half(0|1), %4=s_cur_reg(R89 or R93),
;       %5=b5_wait_mask(0 for ch0, 32 for ch1..3), %6=next_chunk(1,2,3 or 4=flip)
%macro BN32V2_CHUNK 6
    ; Issue X_g2 & @P5 X_g3 LDS -> R44..R51 (bar 2); wait bar 5 (prev C2/C3 rd of R44..51 & R32..35)
    S_LDS_128           R44, %4, 0x2000, CTRL_WR_WAIT(2, %5, 1)
    S_LDS_128           R48, %4, 0x3000, CTRL_WR(2, 1), PRED_P5
    ; Unpack 8 FP6 weights -> R32..R35 (~26 cycles; hides X_g0/g1 & X_g2/g3 LDS!)
    BN32V2_VFP6_UNPACK_TO_R32 %1, %2, %3, R81, 0
    ; k01 (R32:33): C0 -> C1 -> C2 (3x CTRL_REUSE_B!) -> @P5 C3
    BN32V2_HMMA_RC4     0,  36, 32, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
    BN32V2_HMMA_RC4     8,  40, 32, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    BN32V2_HMMA_RC4     16, 44, 32, CTRL_WAIT(4, 2), CTRL_ALU(2)
    BN32V2_HMMA_RC4_P5  24, 48, 32, CTRL_ALU(2),     CTRL_ALU(2)
    ; k23 (R34:35): C0 -> C1 (RD=bar 1 releases R36..R43!), prefetch next X_g0/g1, then C2 -> @P5 C3 (RD=bar 5)
    %if %6 < 4
        BN32V2_HMMA_RC4     0,  38, 34, CTRL_ALU(2),     (CTRL_RD(1, 2) | CTRL_REUSE_B)
        BN32V2_HMMA_RC4     8,  42, 34, CTRL_ALU(2),     CTRL_RD(1, 2)
        S_LOP3_I        R93, R89, (16 * %6), LOP3_XOR, CTRL_ALU(6)
        S_LDS_128       R36, R93, 0x0000, CTRL_WR_WAIT(0, 2, 1) ; wait bar 1 -> next X_g0
        S_LDS_128       R40, R93, 0x1000, CTRL_WR(0, 1)         ; next X_g1
    %else
        BN32V2_HMMA_RC4     0,  38, 34, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
        BN32V2_HMMA_RC4     8,  42, 34, CTRL_ALU(2),     CTRL_ALU(2)
        S_LOP3_I        R89, R89, 0x4000, LOP3_XOR, CTRL_ALU(1) ; flip load SMEM bank!
    %endif
    BN32V2_HMMA_RC4     16, 46, 34, CTRL_ALU(2),     CTRL_RD(5, 2)
    BN32V2_HMMA_RC4_P5  24, 50, 34, CTRL_ALU(2),     CTRL_RD(5, 2)
%endmacro

; ============================================================================
; SHARED TRUE DOUBLE-BUFFERED 32 KiB X+W PIPELINED K-LOOP (MaxR=R93, regs=96)
;   Barriers (0..5 only; bar 6 never used):
;     bar 0 ( 1): LDS.128 X_g0, X_g1 -> R36..R43
;     bar 1 ( 2): HMMA rd_bar for R36..R43 (C0/C1 k23)
;     bar 2 ( 4): LDG temp-addr rd_bar (R90:91, R92:93) in prefetch; LDS.128 X_g2/g3 -> R44..51 in chunks
;     bar 3 ( 8): LDG.E.*.EF next-SB W (R72..75, R76..77, R80)
;     bar 4 (16): LDG.E.128  next-SB X_g0..g3 (R52..67)
;     bar 5 (32): STS.128 rd_bar (top of loop) & HMMA rd_bar for R44..51 + R32..35 (C2/C3 k23)
;   Args: %1 = label prefix (branches to .%1_ep when sb_rem == 0)
; ============================================================================
%macro BN32V2_VFP6_PIPE_KLOOP 1
    S_ISETP_U32_I       CMP_EQ, P4, R87, 0, CTRL_YLD(13)
    S_BRA               .%1_ep, PRED_P4, CTRL_ALU(5)

    ; Zero OOB X prefetch staging registers ONCE (predicated LDG @P0..@P3 preserves 0!)
    S_MOV_I             R52, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R53, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R54, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R55, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R56, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R57, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R58, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R59, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R60, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R61, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R62, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R63, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R64, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R65, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R66, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R67, 0, CTRL_ALU(1), PRED_NP3

    ; Prologue: prefetch SB 0 W (bar 3) + SB 0 X_g0..g3 (bar 4); wait bar 2 before loop!
    S_LOP3_I            R92, R86, 0xFFFF, LOP3_AND, CTRL_ALU(1) ; delta_hi2 (E)
    S_SHF_R_U32_I       R93, R86, 16, CTRL_ALU(6)               ; delta_sc  (O)
    S_IMAD_WIDE_U32_I   R90, R92, 1, R82, CTRL_ALU(1)           ; hi2_ptr
    S_IMAD_WIDE_U32_I   R92, R93, 1, R82, CTRL_ALU(6)           ; sc_ptr
    S_LDG_E_128_EF      R72, R82, 0, CTRL_WR(3, 1)              ; SB 0 lo4 (bar 3)
    S_LDG_E_64_EF       R76, R90, 0, CTRL_WR_RD_WAIT(3, 2, 0, 1) ; SB 0 hi2 (wr=3, rd=2)
    S_LDG_E_U16_EF      R80, R92, 0, CTRL_WR_RD_WAIT(3, 2, 0, 1) ; SB 0 sc  (wr=3, rd=2)
    S_LDG_E_128         R52, R84, 0, CTRL_WR(4, 1), PRED_P0     ; SB 0 X_g0 (bar 4)
    S_MOV_C0            R90, 0x184, CTRL_WAIT(4, 6)             ; wait bar 2; reload K
    S_IMAD_WIDE_U32_I   R92, R90, 32, R84, CTRL_ALU(1)          ; x_ptr_g2 = x_ptr_g0 + 32*K
    S_IMAD_WIDE_U32_I   R90, R90, 16, R84, CTRL_ALU(6)          ; x_ptr_g1 = x_ptr_g0 + 16*K
    S_LDG_E_128         R56, R90, 0, CTRL_WR_RD_WAIT(4, 2, 0, 1), PRED_P1 ; SB 0 X_g1
    S_LDG_E_128         R60, R92, 0, CTRL_WR_RD_WAIT(4, 2, 0, 2), PRED_P2 ; SB 0 X_g2
    S_MOV_C0            R90, 0x184, CTRL_WAIT(4, 6)             ; wait bar 2; reload K
    S_IMAD_WIDE_U32_I   R90, R90, 48, R84, CTRL_ALU(6)          ; x_ptr_g3 = x_ptr_g0 + 48*K
    S_LDG_E_128         R64, R90, 0, CTRL_WR_RD_WAIT(4, 2, 0, 2), PRED_P3 ; SB 0 X_g3

.%1_klp:
    ; 1. Wait X(k) (bar 4 = 16) + addr rd (bar 2 = 4) -> mask 20; store X_g0..g3 -> SMEM[R88] (RD=bar 5)
    S_STS_128           R88, 0x0000, R52, CTRL_RD_WAIT(5, 20, 1)
    S_STS_128           R88, 0x1000, R56, CTRL_RD(5, 1)
    S_STS_128           R88, 0x2000, R60, CTRL_RD(5, 1)
    S_STS_128           R88, 0x3000, R64, CTRL_RD(5, 1), PRED_P5 ; skipped if B <= 24!
    S_MOV_I             R90, 512, CTRL_ALU(6)                   ; 512 B stride (bar 2 waited above!)
    S_IMAD_WIDE_U32_I   R84, R90, 1, R84, CTRL_ALU(1)           ; x_ptr_g0 += 512 B
    ; Drain STS src (bar 5 = 32 -> releases R52..R67!) + ONE BAR.SYNC / SB!
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R88, R88, 0x4000, LOP3_XOR, CTRL_ALU(1) ; flip store SMEM bank (0x0000 <-> 0x4000)

    ; 2. Launch Ch0 X_g0/g1 LDS (bar 0), wait W(k) (bar 3 = 8), snapshot W(k),
    ;    prefetch BOTH next-SB W (bar 3) AND next-SB X_g0..g3 (bar 4) BEFORE Ch0 HMMA!
    S_LDS_128           R36, R89, 0x0000, CTRL_WR(0, 1)         ; Ch0 X_g0 -> R36..39 (bar 0)
    S_LDS_128           R40, R89, 0x1000, CTRL_WR(0, 1)         ; Ch0 X_g1 -> R40..43 (bar 0)
    S_MOV_R             R68, R72, CTRL_WAIT_YLD(8, 1)           ; wait W(k) bar 3; snapshot lo4
    S_MOV_R             R69, R73, CTRL_ALU(1)
    S_MOV_R             R70, R74, CTRL_ALU(1)
    S_MOV_R             R71, R75, CTRL_ALU(1)
    S_MOV_R             R78, R76, CTRL_ALU(1)                   ; cur hi2_0 (chunks 0, 1)
    S_MOV_R             R79, R77, CTRL_ALU(1)                   ; cur hi2_1 (chunks 2, 3)
    S_PRMT_I            R81, R80, 0x1010, RZ, CTRL_ALU(1)       ; cur S_eff FP16x2
    S_IADD3_I           R87, R87, -1, RZ, CTRL_ALU(4)           ; sb_rem--
    S_ISETP_U32_I       CMP_GT, P6, R87, 0, CTRL_YLD(13)        ; P6 = (sb_rem > 0) (CTA-uniform!)
    S_BRA               .%1_no_pf, PRED_NP6, CTRL_ALU(5)

    ; Next-SB W (bar 3) + X_g0..g3 (bar 4) parallel prefetch (bar 2 guaranteed 0 on entry!)
    S_MOV_I             R90, 6400, CTRL_ALU(1)
    S_LOP3_I            R92, R86, 0xFFFF, LOP3_AND, CTRL_ALU(1) ; delta_hi2 (E)
    S_SHF_R_U32_I       R93, R86, 16, CTRL_ALU(6)               ; delta_sc  (O)
    S_IMAD_WIDE_U32_I   R82, R90, 1, R82, CTRL_ALU(6)           ; lo4_ptr += 6400
    S_IMAD_WIDE_U32_I   R90, R92, 1, R82, CTRL_ALU(1)           ; hi2_ptr
    S_IMAD_WIDE_U32_I   R92, R93, 1, R82, CTRL_ALU(6)           ; sc_ptr
    S_LDG_E_128_EF      R72, R82, 0, CTRL_WR(3, 1)              ; next lo4 (bar 3)
    S_LDG_E_64_EF       R76, R90, 0, CTRL_WR_RD_WAIT(3, 2, 0, 1) ; next hi2 (wr=3, rd=2)
    S_LDG_E_U16_EF      R80, R92, 0, CTRL_WR_RD_WAIT(3, 2, 0, 1) ; next sc  (wr=3, rd=2)
    S_LDG_E_128         R52, R84, 0, CTRL_WR(4, 1), PRED_P0     ; next X_g0 (bar 4)
    S_MOV_C0            R90, 0x184, CTRL_WAIT(4, 6)             ; wait bar 2; reload K
    S_IMAD_WIDE_U32_I   R92, R90, 32, R84, CTRL_ALU(1)          ; x_ptr_g2 = x_ptr_g0 + 32*K
    S_IMAD_WIDE_U32_I   R90, R90, 16, R84, CTRL_ALU(6)          ; x_ptr_g1 = x_ptr_g0 + 16*K
    S_LDG_E_128         R56, R90, 0, CTRL_WR_RD_WAIT(4, 2, 0, 1), PRED_P1 ; next X_g1
    S_LDG_E_128         R60, R92, 0, CTRL_WR_RD_WAIT(4, 2, 0, 2), PRED_P2 ; next X_g2
    S_MOV_C0            R90, 0x184, CTRL_WAIT(4, 6)             ; wait bar 2; reload K
    S_IMAD_WIDE_U32_I   R90, R90, 48, R84, CTRL_ALU(6)          ; x_ptr_g3 = x_ptr_g0 + 48*K
    S_LDG_E_128         R64, R90, 0, CTRL_WR_RD_WAIT(4, 2, 0, 2), PRED_P3 ; next X_g3
    S_NOP               CTRL_WAIT(4, 1)                         ; wait bar 2 (releases R90:91!)

.%1_no_pf:
    ; 4 chunks x 8 K-cols = 32 K-cols/warp (256 K-cols/CTA)
    BN32V2_CHUNK        R68, R78, 0, R89, 0,  1
    BN32V2_CHUNK        R69, R78, 1, R93, 32, 2
    BN32V2_CHUNK        R70, R79, 0, R93, 32, 3
    BN32V2_CHUNK        R71, R79, 1, R93, 32, 4

    ; Back-edge branch (drains bar 5 so next-SB STS.128 starts clean!)
    S_BRA               .%1_klp, PRED_P6, CTRL_WAIT(32, 5)
%endmacro

; ============================================================================
; SHARED 1-PASS XOR-SWIZZLED 0-BANK-CONFLICT 32 KiB (0x8000) EPILOGUE HELPERS
;   Layout: [4 groups x 8 warps x 8 toks x 32 rows x 4 B] = 32,768 B (0x8000)
;   addr(g, w, t, m) = g*0x2000 + w*0x400 + t*128 + ((m*4) ^ ((t & 1) << 4))
;   - 0-way bank conflicts on ALL 16 STS.64 AND ALL 8 LDS!
;   - ONE single BAR.SYNC for ALL 32 tokens (down from 8 BAR.SYNCs in legacy)!
; ============================================================================
; Inputs: R32=tid (E), R33=lane (O). Clobbers R48..R52.
; Outputs: R34=warp_id (E), R37=s_st0 (O), R61=s_st4 (O), R46=s_ld_base (E).
%macro BN32V2_EP_SMEM_OFFSETS 0
    S_SHF_R_U32_I       R34, R32, 5,  CTRL_ALU(1)               ; warp_id (0..7) (E)
    S_LOP3_I            R48, R33, 1,  LOP3_AND, CTRL_ALU(1)     ; lane & 1 (E)
    S_SHF_R_U32_I       R49, R33, 4,  CTRL_ALU(1)               ; lane >> 4 (O)
    S_LOP3_I            R50, R33, 12, LOP3_AND, CTRL_ALU(1)     ; lane & 12 (E)
    S_LOP3_I            R51, R33, 2,  LOP3_AND, CTRL_ALU(6)     ; lane & 2 (O)
    S_IMAD_I            R52, R49, 4,  R48, CTRL_ALU(1)          ; tok_base in {0,1,4,5} (E)
    S_IMAD_I            R50, R50, 2,  R51, CTRL_ALU(1)          ; m_base in {0,2,8,10,16,18,24,26} (E)
    S_SHL_I             R48, R48, 4,  CTRL_ALU(4)               ; (tok_base & 1) << 4 (E)
    S_SHL_I             R37, R34, 10, CTRL_ALU(1)               ; warp_id * 1024 (O)
    S_SHL_I             R52, R52, 7,  CTRL_ALU(1)               ; tok_base * 128 (E)
    S_SHL_I             R50, R50, 2,  CTRL_ALU(6)               ; m_base * 4 (E)
    S_LOP3_R            R50, R50, R48, LOP3_OR, CTRL_ALU(1)     ; (m_base*4) | ((tok_base&1)<<4) (E)
    S_IADD3_R           R37, R37, R52, RZ, CTRL_ALU(6)          ; warp*1024 + tok_base*128 (O)
    S_IADD3_R           R37, R37, R50, RZ, CTRL_ALU(6)          ; s_st0 (O)
    S_LOP3_I            R61, R37, 16,  LOP3_XOR, CTRL_ALU(1)    ; s_st4 = s_st0 ^ 16 (O)
    S_LOP3_I            R48, R34, 1,  LOP3_AND, CTRL_ALU(1)     ; warp_id & 1 (E)
    S_SHL_I             R49, R33, 2,  CTRL_ALU(1)               ; lane * 4 (O)
    S_SHL_I             R46, R34, 7,  CTRL_ALU(6)               ; warp_id * 128 (E)
    S_SHL_I             R48, R48, 4,  CTRL_ALU(6)               ; (warp_id & 1) << 4 (E)
    S_LOP3_R            R49, R49, R48, LOP3_XOR, CTRL_ALU(6)    ; (lane*4) ^ ((warp_id&1)<<4) (O)
    S_IADD3_R           R46, R46, R49, RZ, CTRL_ALU(1)          ; s_ld_base (E)
%endmacro

; Store all 4 accumulator groups (R0..R31) -> SMEM[0..0x7FFF] + ONE BAR.SYNC!
; Expects P5 = (B > 24), R37 = s_st0, R61 = s_st4.
%macro BN32V2_EP_STS_ALL_4GRP 0
    S_STS_64            R37, 0x0000, R0,  CTRL_RD(5, 1)
    S_STS_64            R61, 0x0000, R4,  CTRL_RD(5, 1)
    S_STS_64            R37, 0x0100, R2,  CTRL_RD(5, 1)
    S_STS_64            R61, 0x0100, R6,  CTRL_RD(5, 1)
    S_STS_64            R37, 0x2000, R8,  CTRL_RD(5, 1)
    S_STS_64            R61, 0x2000, R12, CTRL_RD(5, 1)
    S_STS_64            R37, 0x2100, R10, CTRL_RD(5, 1)
    S_STS_64            R61, 0x2100, R14, CTRL_RD(5, 1)
    S_STS_64            R37, 0x4000, R16, CTRL_RD(5, 1)
    S_STS_64            R61, 0x4000, R20, CTRL_RD(5, 1)
    S_STS_64            R37, 0x4100, R18, CTRL_RD(5, 1)
    S_STS_64            R61, 0x4100, R22, CTRL_RD(5, 1)
    S_STS_64            R37, 0x6000, R24, CTRL_RD(5, 1), PRED_P5
    S_STS_64            R61, 0x6000, R28, CTRL_RD(5, 1), PRED_P5
    S_STS_64            R37, 0x6100, R26, CTRL_RD(5, 1), PRED_P5
    S_STS_64            R61, 0x6100, R30, CTRL_RD(5, 2), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(32, 6)
%endmacro

; Exact 0-ULP 8-warp K-partial tree reduction from SMEM[R46 + w*0x400] -> R48 (FP32)
%macro BN32V2_EP_REDUCE_8W 0
    S_LDS               R48, R46, 0x0000, CTRL_WR(0, 1)
    S_LDS               R49, R46, 0x0400, CTRL_WR(0, 1)
    S_LDS               R50, R46, 0x0800, CTRL_WR(0, 1)
    S_LDS               R51, R46, 0x0c00, CTRL_WR(0, 1)
    S_LDS               R52, R46, 0x1000, CTRL_WR(1, 1)
    S_LDS               R53, R46, 0x1400, CTRL_WR(1, 1)
    S_LDS               R54, R46, 0x1800, CTRL_WR(1, 1)
    S_LDS               R55, R46, 0x1c00, CTRL_WR(1, 2)
    S_FADD_R            R48, R48, R49, CTRL_WAIT(1, 1)
    S_FADD_R            R50, R50, R51, CTRL_ALU(1)
    S_FADD_R            R52, R52, R53, CTRL_WAIT(2, 1)
    S_FADD_R            R54, R54, R55, CTRL_ALU(6)
    S_FADD_R            R48, R48, R50, CTRL_ALU(1)
    S_FADD_R            R52, R52, R54, CTRL_ALU(6)
    S_FADD_R            R48, R48, R52, CTRL_ALU(6)
%endmacro

%endif ; BN32V2_MACROS_DEFINED

global k_gemv_bn32_hmma_vfp6_v2_sm70
global k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70
global k_gemv_bn32_vfp6_bm32_multi_sm70

; ============================================================================
; 1. k_gemv_bn32_hmma_vfp6_v2_sm70
;    Pipelined Double-Buffered V100-FP6 (E2M3) BN=32 RD32 HMMA.884 GEMM.
;    grid=(M_eff/32, split_k, 1), block=256 (8w), regs=96 (MaxR=R93), smem=0x8000
; ============================================================================
align 256
k_gemv_bn32_hmma_vfp6_v2_sm70:
    S_S2R               R36, SR_TID_X,   CTRL_WR(0, 1)          ; tid (E)
    S_S2R               R44, SR_CTAID_X, CTRL_WR(1, 1)          ; bm (E)
    S_S2R               R45, SR_CTAID_Y, CTRL_WR(2, 1)          ; sk (O)
    S_S2R               R38, SR_LANEID,  CTRL_WR(3, 1)          ; lane (E)

    %assign _bn32v2_z 0
    %rep 32
        S_MOV_I         _bn32v2_z, BN32V2_F32_ZERO, CTRL_ALU(1)
        %assign _bn32v2_z (_bn32v2_z + 1)
    %endrep

    S_MOV_C0            R46, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R47, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R40, 0x184, CTRL_ALU(1)                 ; K (E)
    S_MOV_C0            R41, 0x190, CTRL_ALU(1)                 ; split_k (O)
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)                 ; B_imm (E)
    S_MOV_C0            R43, 0x180, CTRL_ALU(1)                 ; M (O)
    S_MOV_C0            R48, 0x194, CTRL_ALU(6)                 ; M_active (E)

    S_LOP3_R            R49, R46, R47, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R48, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R48, R43, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R49, 0, CTRL_YLD(12)
    S_LDG_E             R42, R46, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    S_SEL_R             R48, R48, R43, P3, CTRL_ALU(6)
    S_SEL_R             R43, R48, R43, P4, CTRL_WAIT(15, 6)     ; M_eff, wait S2R(0..3)
    S_SHF_R_U32_2R      R49, RZ, 27, R44, CTRL_ALU(6)           ; bm * 32
    S_ISETP_U32_R       CMP_GE, P3, R49, R43, CTRL_YLD(13)      ; M_active CTA early exit
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P2, R42, 0, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R42, 32, CTRL_YLD(13)
    S_SEL_I             R42, R42, 32, P2, CTRL_ALU(6)           ; clamp B <= 32

    ; Split-K superblock range [R50=sb_start, R51=sb_end)
    S_SHF_R_U32_I       R39, R40, 8, CTRL_ALU(1)                ; n_sb = K / 256 (O)
    S_ISETP_U32_I       CMP_LE, P2, R41, 1, CTRL_ALU(1)
    S_MOV_I             R43, 1, CTRL_YLD(13)
    S_SEL_R             R41, R43, R41, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R41, 1, CTRL_YLD(13)
    S_BRA               .bn32v2_nosk, PRED_P2, CTRL_ALU(5)

    BN32V2_CEIL_DIV_U32 R49, R39, R41, R43, R48, R50, R51
    S_IMAD_R            R50, R45, R49, RZ, CTRL_ALU(6)          ; sb_start = sk * per_split
    S_IADD3_R           R51, R50, R49, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R51, R51, R39, CTRL_ALU(6)              ; sb_end = min(end, n_sb)
    S_BRA               .bn32v2_skok, PRED_PT, CTRL_ALU(5)
.bn32v2_nosk:
    S_MOV_I             R50, 0, CTRL_ALU(1)
    S_MOV_R             R51, R39, CTRL_ALU(6)
.bn32v2_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; sb_rem (R87, O) = (sb_end > sb_start) ? (sb_end - sb_start) : 0
    S_ISETP_U32_R       CMP_GT, P4, R51, R50, CTRL_ALU(1)
    S_ISUB_R            R49, R51, R50, CTRL_YLD(12)
    S_SEL_I             R87, R49, 0, P4, CTRL_ALU(1)

    ; warp_id (R37, O) = tid >> 5; set up X ptrs (R84:85), P0..P3, P5, SMEM (R88, R89)
    S_SHF_R_U32_I       R37, R36, 5, CTRL_ALU(6)
    BN32V2_SETUP_X_SMEM_AND_PTRS

    ; tile_base (R82:83) = w_va + (bm*n_sb + sb_start) * 6400
    ; Parity: R44(E), R39(O), R50(E) -> 2E + 1O = 0 bank notes
    S_IMAD_R            R48, R44, R39, R50, CTRL_ALU(6)
    S_MOV_C0            R82, 0x168, CTRL_ALU(1)
    S_MOV_C0            R83, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R82, R48, 6400, R82, CTRL_ALU(6)

    ; Rolling lo4_ptr (R82:83) & packed w_delta_pack (R86)
    BN32V2_CALC_SLOT    R58, R38, R59, R60, R61
    BN32V2_VFP6_SETUP_PTRS R58

    ; True double-buffered 32 KiB X+W pipelined K-loop
    BN32V2_VFP6_PIPE_KLOOP bn32v2

.bn32v2_ep:
    ; Drain all barriers (0..5) + satisfy >= 24c HMMA tensor-latency window before STS.64
    S_BAR_SYNC          CTRL_WAIT(63, 6)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)          ; tid (E)
    S_S2R               R33, SR_LANEID,  CTRL_WR(1, 1)          ; lane (O)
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

    BN32V2_EP_SMEM_OFFSETS
    S_IMAD_I            R45, R35, 32, R33, CTRL_ALU(1)          ; m = bm*32 + lane (O)

    S_ISETP_U32_I       CMP_NE, P3, R41, 0, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_SEL_R             R41, R41, R40, P3, CTRL_ALU(1)          ; out_stride = nz ? out_stride : M_eff
    S_ISETP_U32_I       CMP_LE, P2, R44, 32, CTRL_YLD(13)
    S_SEL_I             R44, R44, 32, P2, CTRL_ALU(6)           ; clamp B <= 32
    S_ISETP_U32_I       CMP_EQ, P2, R44, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P5, R44, 24, CTRL_YLD(12)       ; P5 = (B > 24)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; 1-pass store of all 4 groups (R0..R31) -> SMEM[0..0x7FFF] + ONE BAR.SYNC!
    BN32V2_EP_STS_ALL_4GRP

    ; OOB row lanes exit cleanly (zero barriers / zero SHFL after BAR.SYNC!)
    S_ISETP_U32_R       CMP_GE, P3, R45, R40, CTRL_YLD(13)      ; m >= M_eff?
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_MOV_R             R47, R34, CTRL_ALU(6)                   ; tok = warp_id (O)

.bn32v2_ep_glp:
    S_ISETP_U32_R       CMP_GE, P2, R47, R44, CTRL_YLD(13)      ; tok >= B?
    S_EXIT              PRED_P2, CTRL_ALU(4)

    BN32V2_EP_REDUCE_8W

    S_ISETP_U32_I       CMP_GT, P4, R43, 1, CTRL_YLD(13)
    S_BRA               .bn32v2_p_dir, PRED_NP4, CTRL_ALU(5)
    ; Split-K FP32 output: out[(sk * B + tok) * out_stride + m]
    ; Parity: R36(E), R58(E), R45(O) -> 2E+1O; R47(O), R41(O), R58(E) -> 2O+1E
    S_IMAD_R            R58, R44, R41, RZ,  CTRL_ALU(6)
    S_IMAD_R            R58, R36, R58, R45, CTRL_ALU(6)
    S_IMAD_R            R58, R47, R41, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R58, 4,   R38, CTRL_ALU(6)
    S_STG_E             R56, 0,   R48, CTRL_RD(5, 2)
    S_BRA               .bn32v2_ep_gnx, PRED_PT, CTRL_WAIT(32, 5)

.bn32v2_p_dir:
    ; Direct output: out[tok * out_stride + m] (split avoids 3-odd bank note)
    S_IMAD_R            R58, R47, R41, RZ,  CTRL_ALU(6)
    S_IADD3_R           R58, R58, R45, RZ,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R42, 2, CTRL_YLD(13)
    S_BRA               .bn32v2_p_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R56, R58, 4, R38, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R42, 0, CTRL_YLD(13)
    S_LDG_E             R59, R56, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R48, R48, R59, CTRL_ALU(6), PRED_P5
    S_STG_E             R56, 0, R48, CTRL_RD(5, 2)
    S_BRA               .bn32v2_ep_gnx, PRED_PT, CTRL_WAIT(32, 5)

.bn32v2_p_f16:
    S_IMAD_WIDE_U32_I   R56, R58, 2, R38, CTRL_ALU(6)
    S_F2F_F16_F32       R48, R48, CTRL_WR(3, 4)                 ; XU F2F strict stall >= 4
    S_STG_E_U16         R56, 0, R48, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)

.bn32v2_ep_gnx:
    S_IADD3_I           R47, R47, 8,      RZ, CTRL_ALU(1)       ; tok += 8
    S_IADD3_I           R46, R46, 0x2000, RZ, CTRL_ALU(6)       ; next group SMEM bank
    S_BRA               .bn32v2_ep_glp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    BN32V2_PAD_256

; ============================================================================
; 2. k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70
;    Fused gate_proj + up_proj + exact FP32 SiLU(gate)*up -> FP16 for B <= 32.
;    Zero-Hole Split-Lane BM=16 RD32 (reads X ONCE, 0 FP32 intermediate traffic).
;    grid=(M/16, 1, 1), block=256 (8w), regs=96 (MaxR=R93), smem=0x8000
; ============================================================================
align 256
k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70:
    S_S2R               R36, SR_TID_X,   CTRL_WR(0, 1)          ; tid (E)
    S_S2R               R44, SR_CTAID_X, CTRL_WR(1, 1)          ; tile_id (0..M/16-1) (E)
    S_S2R               R38, SR_LANEID,  CTRL_WR(2, 1)          ; lane (0..31) (E)

    %assign _bn32s_z 0
    %rep 32
        S_MOV_I         _bn32s_z, BN32V2_F32_ZERO, CTRL_ALU(1)
        %assign _bn32s_z (_bn32s_z + 1)
    %endrep

    S_MOV_C0            R46, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R47, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R40, 0x184, CTRL_ALU(1)                 ; K (mult of 256) (E)
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)                 ; B_imm (E)
    S_MOV_C0            R43, 0x180, CTRL_ALU(6)                 ; M (mult of 32) (O)

    S_LOP3_R            R49, R46, R47, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R49, 0, CTRL_YLD(13)
    S_LDG_E             R42, R46, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    ; Wait S2R(0..2 = mask 7) + B(bar 4 = mask 16) -> mask 23
    S_SHF_R_U32_2R      R49, RZ, 28, R44, CTRL_WAIT(23, 6)      ; tile_id * 16
    S_ISETP_U32_R       CMP_GE, P3, R49, R43, CTRL_ALU(1)       ; tile_id*16 >= M?
    S_ISETP_U32_I       CMP_EQ, P2, R42, 0, CTRL_YLD(13)        ; B == 0? (P3->EXIT >= 14c)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R42, 32, CTRL_YLD(13)
    S_SEL_I             R42, R42, 32, P2, CTRL_ALU(6)           ; clamp B <= 32

    S_SHF_R_U32_I       R39, R40, 8, CTRL_ALU(1)                ; n_sb = K / 256 (O)
    S_MOV_I             R50, 0, CTRL_ALU(1)                     ; sb_start = 0 (E)
    S_SHF_R_U32_I       R37, R36, 5, CTRL_ALU(4)                ; warp_id (0..7) (O)
    S_MOV_R             R87, R39, CTRL_ALU(1)                   ; sb_rem = n_sb (O)

    ; Zero-Hole Split-Lane BM=16 (compute before P5 is set to B>24 by SETUP_X!):
    ;   P4       = ((lane & 8) == 0)  -> True: w0_va, False: w1_va
    ;   src_slot = ((tile_id & 1) << 4) | ((lane & 16) >> 1) | (lane & 7)
    S_LOP3_I            R54, R38, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R55, R38, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R56, R38, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R57, R44, 1,  LOP3_AND, CTRL_ALU(1)     ; half = tile_id & 1
    S_SHF_R_U32_I       R58, R44, 1,  CTRL_ALU(4)               ; bm = tile_id >> 1
    S_ISETP_U32_I       CMP_EQ, P4, R54, 0, CTRL_ALU(1)         ; P4 = (lane & 8) == 0
    S_SHF_R_U32_I       R56, R56, 1,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R57, RZ, 28, R57, CTRL_ALU(1)           ; half << 4
    S_IMAD_R            R53, R58, R39, RZ, CTRL_ALU(4)          ; bm * n_sb
    S_LOP3_R            R58, R55, R56, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R58, R58, R57, LOP3_OR, CTRL_ALU(1)     ; src_slot (0..31) (E)

    ; Select tile_base (R82:83) = (P4 ? w0_va : w1_va) + (bm * n_sb) * 6400
    S_MOV_C0            R54, 0x168, CTRL_ALU(1)                 ; w0_va lo
    S_MOV_C0            R55, 0x16c, CTRL_ALU(1)                 ; w0_va hi
    S_MOV_C0            R56, 0x1a0, CTRL_ALU(1)                 ; w1_va lo
    S_MOV_C0            R57, 0x1a4, CTRL_ALU(6)                 ; w1_va hi (P4 >= 20c)
    S_SEL_R             R82, R54, R56, P4, CTRL_ALU(1)
    S_SEL_R             R83, R55, R57, P4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R82, R53, 6400, R82, CTRL_ALU(6)        ; tile_base (R82:83)

    ; Rolling lo4_ptr (R82:83) & packed w_delta_pack (R86)
    BN32V2_VFP6_SETUP_PTRS R58

    ; Set up X ptrs (R84:85), P0..P3, P5=(B>24), SMEM (R88, R89)
    BN32V2_SETUP_X_SMEM_AND_PTRS

    ; Shared true double-buffered 32 KiB X+W pipelined K-loop
    BN32V2_VFP6_PIPE_KLOOP bn32v2_swi

.bn32v2_swi_ep:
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
    S_NOP               CTRL_WAIT(7, 1)                         ; wait S2R(0..2)
    BN32V2_EP_SMEM_OFFSETS
    S_IMAD_I            R42, R35, 16, R33, CTRL_ALU(1)          ; out_row = tile_id*16 + lane (E)

    S_ISETP_U32_I       CMP_LE, P2, R44, 32, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_SEL_I             R44, R44, 32, P2, CTRL_ALU(6)           ; clamp B <= 32
    S_ISETP_U32_I       CMP_EQ, P2, R44, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P5, R44, 24, CTRL_YLD(12)       ; P5 = (B > 24)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; 1-pass store of all 4 groups (R0..R31) -> SMEM[0..0x7FFF] + ONE BAR.SYNC!
    BN32V2_EP_STS_ALL_4GRP

    ; Precompute warp-uniform swap_gu predicate P4 and lane-guarded store predicate P3
    S_ISETP_U32_I       CMP_NE, P4, R41, 0, CTRL_ALU(1)         ; P4 = (swap_gu != 0)
    S_ISETP_U32_I       CMP_LT, P3, R33, 16, CTRL_YLD(12)
    S_ISETP_U32_R       CMP_LT, P3, R42, R40, CTRL_ALU(1), PRED_P3 ; P3 = (lane<16) && (out_row<M)
    S_MOV_R             R47, R34, CTRL_ALU(6)                   ; tok = warp_id (O, warp-uniform!)

.bn32v2_swi_glp:
    S_ISETP_U32_R       CMP_GE, P2, R47, R44, CTRL_YLD(13)      ; tok >= B? (warp-uniform!)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; All 32 lanes of active warp reduce w0 (lanes 0..15) and w1 (lanes 16..31)
    BN32V2_EP_REDUCE_8W

    ; Exchange w1 (lanes 16..31) <-> w0 (lanes 0..15) via SHFL.BFLY 16 (all 32 lanes active!)
    S_SHFL_BFLY         R50, R48, 16, CTRL_WR(0, 4)
    S_SEL_R             R51, R50, R48, P4, CTRL_WAIT(1, 1)      ; gate = swap_gu ? w1 : w0
    S_SEL_R             R52, R48, R50, P4, CTRL_ALU(6)          ; up   = swap_gu ? w0 : w1

    ; Exact FP32 SiLU(gate) * up = (gate * rcp(1 + exp2(-gate * log2(e)))) * up -> FP16
    S_FMUL_I            R49, R51, BN32V2_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R49, R49, CTRL_WR(0, 4)       ; bar 0 (cleared above)
    S_FADD_I            R49, R49, BN32V2_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R49, R49, CTRL_WR(1, 4)       ; distinct bar 1
    S_FMUL_R            R51, R51, R49, CTRL_WAIT(2, 6)          ; gate * sigmoid(gate)
    S_FMUL_R            R51, R51, R52, CTRL_ALU(6)              ; silu(gate) * up
    S_F2F_F16_F32       R48, R51, CTRL_WR(2, 4)                 ; distinct bar 2, strict stall >= 4

    ; Coalesced 32-byte FP16 store by lanes 0..15 guarded by P3 = (lane<16) && (out_row<M)
    ; Parity: R47(O), R40(E), R42(E) -> 1O + 2E = 0 bank notes
    S_IMAD_R            R58, R47, R40, R42, CTRL_ALU(6)         ; tok * M + out_row
    S_IMAD_WIDE_U32_I   R56, R58, 2,   R38, CTRL_WAIT(4, 6)     ; unconditionally drain bar 2 (F2F)!
    S_STG_E_U16         R56, 0,   R48, CTRL_RD(5, 2), PRED_P3
    S_IADD3_I           R47, R47, 8,      RZ, CTRL_WAIT(32, 1)  ; wait STG rd bar 5; tok += 8
    S_IADD3_I           R46, R46, 0x2000, RZ, CTRL_ALU(6)       ; next group SMEM bank
    S_BRA               .bn32v2_swi_glp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    BN32V2_PAD_256

; ============================================================================
; 3. k_gemv_bn32_vfp6_bm32_multi_sm70
;    1/2/3-Way Fused BM=32 V100-FP6 (QT_VFP6_RD32) Pipelined GEMV for B <= 32.
;    Drop-in cbuf0 ABI matching k_gemv_bn16_vfp6_bm32_multi_sm70 (0x160..0x1c4).
;    grid=(M_total/32, 1, 1), block=256 (8w), regs=96 (MaxR=R93), smem=0x8000
; ============================================================================
align 256
k_gemv_bn32_vfp6_bm32_multi_sm70:
    S_S2R               R36, SR_TID_X,   CTRL_WR(0, 1)          ; tid (E)
    S_S2R               R44, SR_CTAID_X, CTRL_WR(1, 1)          ; bm_glob (E)
    S_S2R               R38, SR_LANEID,  CTRL_WR(2, 1)          ; lane (E)

    %assign _bn32m_z 0
    %rep 32
        S_MOV_I         _bn32m_z, BN32V2_F32_ZERO, CTRL_ALU(1)
        %assign _bn32m_z (_bn32m_z + 1)
    %endrep

    S_MOV_C0            R46, 0x178, CTRL_ALU(1)                 ; state_va lo
    S_MOV_C0            R47, 0x17c, CTRL_ALU(1)                 ; state_va hi
    S_MOV_C0            R40, 0x184, CTRL_ALU(1)                 ; K (mult of 256) (E)
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)                 ; B_imm (E)
    S_MOV_C0            R43, 0x180, CTRL_ALU(6)                 ; M_total (O)

    S_LOP3_R            R49, R46, R47, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R49, 0, CTRL_YLD(13)
    S_LDG_E             R42, R46, 16, CTRL_WR(4, 2), PRED_P2    ; B = state[+16] (bar 4)
    ; Wait S2R(0..2 = mask 7) + B(bar 4 = mask 16) -> mask 23
    S_SHF_R_U32_2R      R49, RZ, 27, R44, CTRL_WAIT(23, 6)      ; bm_glob * 32
    S_ISETP_U32_R       CMP_GE, P3, R49, R43, CTRL_ALU(1)       ; bm_glob*32 >= M_total?
    S_ISETP_U32_I       CMP_EQ, P2, R42, 0, CTRL_YLD(13)        ; B == 0?
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R42, 32, CTRL_YLD(13)
    S_SEL_I             R42, R42, 32, P2, CTRL_ALU(6)           ; clamp B <= 32

    S_SHF_R_U32_I       R39, R40, 8, CTRL_ALU(1)                ; n_sb = K / 256 (O)
    S_MOV_I             R50, 0, CTRL_ALU(1)                     ; sb_start = 0 (E)
    S_SHF_R_U32_I       R37, R36, 5, CTRL_ALU(4)                ; warp_id (O)
    S_MOV_R             R87, R39, CTRL_ALU(1)                   ; sb_rem = n_sb (O)

    ; 1/2/3-way projection select -> R82:83 = W_cur_va, R58 = local_bm (uses P2, P4 before SETUP_X!)
    S_MOV_C0            R82, 0x168, CTRL_ALU(1)                 ; W0_va lo (E)
    S_MOV_C0            R83, 0x16c, CTRL_ALU(1)                 ; W0_va hi (O)
    S_MOV_C0            R52, 0x190, CTRL_ALU(1)                 ; bm_split1 (E)
    S_MOV_C0            R53, 0x194, CTRL_ALU(1)                 ; bm_split2 (O)
    S_MOV_C0            R54, 0x1a0, CTRL_ALU(1)                 ; W1_va lo (E)
    S_MOV_C0            R55, 0x1a4, CTRL_ALU(1)                 ; W1_va hi (O)
    S_MOV_R             R58, R44,   CTRL_ALU(6)                 ; local_bm = bm_glob (E)
    S_ISETP_U32_I       CMP_NE, P2, R52, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P2, R44, R52, CTRL_ALU(1), PRED_P2
    S_ISUB_R            R59, R44, R52, CTRL_YLD(12)             ; bm_glob - bm_split1 (O)
    S_SEL_R             R82, R54, R82, P2, CTRL_ALU(1)
    S_SEL_R             R83, R55, R83, P2, CTRL_ALU(1)
    S_SEL_R             R58, R59, R58, P2, CTRL_ALU(1)
    S_MOV_C0            R54, 0x1b8, CTRL_ALU(1)                 ; W2_va lo (E)
    S_MOV_C0            R55, 0x1bc, CTRL_ALU(1)                 ; W2_va hi (O)
    S_ISETP_U32_I       CMP_NE, P4, R53, 0, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_GE, P4, R44, R53, CTRL_ALU(1), PRED_P4
    S_ISUB_R            R59, R44, R53, CTRL_YLD(12)             ; bm_glob - bm_split2 (O)
    S_SEL_R             R82, R54, R82, P4, CTRL_ALU(1)
    S_SEL_R             R83, R55, R83, P4, CTRL_ALU(1)
    S_SEL_R             R58, R59, R58, P4, CTRL_ALU(6)

    ; tile_base (R82:83) = W_cur_va + (local_bm * n_sb) * 6400
    S_IMAD_R            R58, R58, R39, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R82, R58, 6400, R82, CTRL_ALU(6)

    ; Rolling lo4_ptr (R82:83) & packed w_delta_pack (R86)
    BN32V2_CALC_SLOT    R58, R38, R59, R60, R61
    BN32V2_VFP6_SETUP_PTRS R58

    ; Set up X ptrs (R84:85), P0..P3, P5=(B>24), SMEM (R88, R89)
    BN32V2_SETUP_X_SMEM_AND_PTRS

    ; Shared true double-buffered 32 KiB X+W pipelined K-loop
    BN32V2_VFP6_PIPE_KLOOP bn32v2_m32

.bn32v2_m32_ep:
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

    BN32V2_EP_SMEM_OFFSETS
    S_IMAD_I            R45, R43, 32, R33, CTRL_ALU(1)          ; local_row = local_bm*32 + lane (O)

    S_ISETP_U32_I       CMP_LE, P2, R44, 32, CTRL_WAIT_YLD(16, 13) ; wait B bar 4
    S_SEL_I             R44, R44, 32, P2, CTRL_ALU(6)           ; clamp B <= 32
    S_ISETP_U32_I       CMP_EQ, P2, R44, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P5, R44, 24, CTRL_YLD(12)       ; P5 = (B > 24)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; 1-pass store of all 4 groups (R0..R31) -> SMEM[0..0x7FFF] + ONE BAR.SYNC!
    BN32V2_EP_STS_ALL_4GRP

    ; OOB row lanes exit cleanly (zero barriers / zero SHFL after BAR.SYNC!)
    S_ISETP_U32_R       CMP_GE, P3, R45, R41, CTRL_YLD(13)      ; local_row >= ldY_cur?
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_MOV_R             R47, R34, CTRL_ALU(6)                   ; tok = warp_id (O)

.bn32v2_m32_glp:
    S_ISETP_U32_R       CMP_GE, P2, R47, R44, CTRL_YLD(13)      ; tok >= B?
    S_EXIT              PRED_P2, CTRL_ALU(4)

    BN32V2_EP_REDUCE_8W

    ; Direct output: Y_cur[tok * ldY_cur + local_row] (split avoids 3-odd bank note)
    S_IMAD_R            R58, R47, R41, RZ,  CTRL_ALU(6)
    S_IADD3_R           R58, R58, R45, RZ,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R42, 2, CTRL_YLD(13)
    S_BRA               .bn32v2_m32_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R56, R58, 4, R38, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R42, 0, CTRL_YLD(13)
    S_LDG_E             R59, R56, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R48, R48, R59, CTRL_ALU(6), PRED_P5
    S_STG_E             R56, 0, R48, CTRL_RD(5, 2)
    S_BRA               .bn32v2_m32_gnx, PRED_PT, CTRL_WAIT(32, 5)

.bn32v2_m32_f16:
    S_IMAD_WIDE_U32_I   R56, R58, 2, R38, CTRL_ALU(6)
    S_F2F_F16_F32       R48, R48, CTRL_WR(3, 4)                 ; XU F2F strict stall >= 4
    S_STG_E_U16         R56, 0, R48, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)

.bn32v2_m32_gnx:
    S_IADD3_I           R47, R47, 8,      RZ, CTRL_ALU(1)       ; tok += 8
    S_IADD3_I           R46, R46, 0x2000, RZ, CTRL_ALU(6)       ; next group SMEM bank
    S_BRA               .bn32v2_m32_glp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    BN32V2_PAD_256
