; ============================================================================
; kernels_tracka_fused_dq_sm70.asm - Track A Load-Time Repack + Fused
;   Zero-Contention Q5_K / Q6_K Dequant-in-GEMM Kernels for Volta SM70 (GV100)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; Architecture & Critical Audit Fixes Incorporated:
;   1. Method B (FP32 FFMA + 4-wide F2F.F16.F32 + PRMT, ZERO Tensor-pipe
;      contention, 0.000e+00 max error / 100% FP16 bit-exact vs k_dq_*_f16!):
;      - Q5_K_4K_F32 (4,096 B / 128x32 tile = 32 B/thread = 8 u32):
;          6+6+4 5-bit packing into W0..W5 + full FP32 sc_s=32*d*sc &
;          bias_s=fmaf(-32, d*sc, -dmin*m) (half=0 holds m0, half=1 holds m1;
;          exchanged via 2x SHFL.BFLY(1) + 4x SEL using persistent P5=(half==0)).
;      - Q6_K_4K_F32 (4,096 B / 128x32 tile = 32 B/thread = 8 u32):
;          5+5+5+1 6-bit packing into W0..W5 (q15 split 2+2+2 into bits [31:30]
;          of W0..W2 / W3..W5) + full FP32 sc_m0=64*d*sc0 & sc_m1=64*d*sc1
;          (0 SHFL needed! bias = FMUL_I(sc, -1.5f) -> FFMA(1+q/64, sc, bias)).
;      - Uses 4 distinct free XU barriers per 4-wide F2F batch ({0,3,4,5} in
;        Slice 1, {0,5}/{2,4} across boundary, {0,2,4,5} in Slice 2) with exact
;        8-cycle F2F spacing & >=16-cycle F2F->PRMT hiding (0 XU barrier reuse!).
;      - Out-of-line !P6 X-zeroing after epilogue keeps inner K-loop strictly
;        < 768 insts (724 insts = 11.31 KiB Q5K, 730 insts = 11.41 KiB Q6K
;        < 12.00 KiB Volta L0 I-Cache!) and max_R = R250 (regs=255, 2 CTAs/SM!).
;   2. Hoisted W LDG.E.128 to Slice 0 _ki==0 subtile (0,0) (cycles 1, 5) and
;      X LDG.E.128 to Slice 1 _ki==0 subtiles (0,0) & (0,2):
;      - Row m0 unpack starts at Slice 1 s=45/43 (342c/338c W HBM2 hiding for Method B;
;        380c for Method A) and Row m1 in Slice 2 (570c+ W HBM2 hiding!).
;      - W ptr advance (IMAD.WIDE += 4096) executes AFTER bar 0 wait (0 WAR!).
;   3. Dedicated non-interleaved TA_PROLOGUE_STAGE0_* macros with full explicit
;      CTRL_ALU(6)/CTRL_ALU(9) stalls and explicit bar 5 wait between m0's
;      STS.128 and m1's unpack into R192..R199.
;   4. Complete 8-kernel deliverable:
;      - Repack (load-time one-shot):
;          k_repack_q5k_4k_f32_sm70, k_repack_q6k_4k_f32_sm70,
;          k_repack_q5k_4k_f16_sm70
;      - Fused Method B (production):
;          k_gemm_q5k_4k_f32_128x128_4w_sm70, k_gemm_q5k_4k_f32_streamk_sm70,
;          k_gemm_q6k_4k_f32_128x128_4w_sm70, k_gemm_q6k_4k_f32_streamk_sm70
;      - Fused Method A (Stage 2A A/B microbench comparison):
;          k_gemm_q5k_4k_f16_streamk_sm70
; ============================================================================

global k_repack_q5k_4k_f32_sm70
global k_repack_q5k_q6fmt_4k_f32_sm70
global k_repack_q6k_4k_f32_sm70
global k_repack_q5k_4k_f16_sm70
global k_gemm_q5k_4k_f32_128x128_4w_sm70
global k_gemm_q5k_4k_f32_streamk_sm70
global k_gemm_q6k_4k_f32_128x128_4w_sm70
global k_gemm_q6k_4k_f32_streamk_sm70
global k_gemm_q5k_4k_f16_streamk_sm70

; ============================================================================
; SECTION 1: ONE-SHOT GPU LOAD-TIME REPACK KERNELS
;   Common launch config:
;     grid  = (M / 128, K / 32, 1)    (ctaid.x = bm, ctaid.y = kt)
;     block = 128                     (row_ld = tid >> 1, half = tid & 1)
;     regs  = 64                      (max GP reg <= R59 for Q5_K, <= R55 for Q6_K)
;     smem  = 0x400                   (0 SMEM used)
;   Common cbuf0 ABI:
;     0x160 u64 dst_4k_va   4,096 B/tile output buffer in weight slab
;     0x168 u64 src_raw_va  Raw GGUF tensor bytes in staging VRAM buffer
;     0x170 u32 K           Local K dimension (multiple of 256)
; ============================================================================

; Helper: insert width-bit field from src[src_bit..] into dst[dst_bit..]
; args: dst, src, src_bit, dst_bit, width, tmp
%macro TA_PACK_FIELD 6
    %assign _ta_mask (((1 << (%5)) - 1) << (%4))
    %if (%4) == (%3)
        S_LOP3_3I       %1, %2, _ta_mask, %1, LOP3_AB_OR_C, CTRL_ALU(6)
    %elif (%4) > (%3)
        S_SHF_R_U32_2R  %6, RZ, (32 - ((%4) - (%3))), %2, CTRL_ALU(6)
        S_LOP3_3I       %1, %6, _ta_mask, %1, LOP3_AB_OR_C, CTRL_ALU(6)
    %else
        S_SHF_R_U32_I   %6, %2, ((%3) - (%4)), CTRL_ALU(6)
        S_LOP3_3I       %1, %6, _ta_mask, %1, LOP3_AB_OR_C, CTRL_ALU(6)
    %endif
%endmacro

; Helper: decode one Q5_K row (m0 or m1) -> Wa, Wb, Wc + scale/bias
; args: sb_reg, wa, wb, wc, is_m1 (0/1), is_f32 (1=Method B, 0=Method A)
%macro TA_REPACK_Q5K_ROW 6
    ; blk_ptr (R20:R21) = src_raw_va (R6:R7) + sb_idx * 176 (16B aligned!)
    S_IMAD_WIDE_U32_I   R20, %1, 176, R6, CTRL_ALU(6)
    ; qh_ptr (R24:R25) = blk_ptr + half*16 (add +16 in LDG)
    S_SHL_I             R24, R13, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R24, 1, R20, CTRL_ALU(6)
    ; qs_ptr (R26:R27) = blk_ptr + chunk64*32 + half*16 (add +48 in LDG)
    S_SHL_I             R26, R22, 5, CTRL_ALU(1)
    S_SHL_I             R27, R13, 4, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R27, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R26, 1, R20, CTRL_ALU(6)

    ; 3x coalesced LDG.E.128: header(d|dmin, s0..s2), qh[16B], qs[16B]
    S_LDG_E_128_EF      R28, R20, 0,  CTRL_WR(0, 1)
    S_LDG_E_128_EF      R32, R24, 16, CTRL_WR(1, 1)
    S_LDG_E_128_EF      R36, R26, 48, CTRL_WR(2, 2)

    ; Decode d (R40) & dmin (R41) after waiting bar 0
    S_F16_TO_F32_H0     R40, R28, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R41, R28, CTRL_ALU(9)

    ; Exact branchless Q5_K scales[0..11] unpack for sub32 (P4=b0, P5=b1, P6=b2)
    ; P5 == (chunk64 & 1 != 0) -> if P5: use upper 16 bits of s0(R29), s1(R30), s2(R31)
    S_SHF_R_U32_I       R42, R29, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R30, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R31, 16, CTRL_ALU(6)
    S_SEL_R             R29, R42, R29, P5, CTRL_ALU(1)      ; w0
    S_SEL_R             R30, R43, R30, P5, CTRL_ALU(1)      ; w1
    S_SEL_R             R31, R44, R31, P5, CTRL_ALU(6)      ; w2

    ; Case chunk64 < 2 (!P6): R42=sc_lo, R43=m_lo, R44=sc_hi, R45=m_hi
    S_LOP3_I            R42, R29, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R43, R30, 63, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R29, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R30, 8,  CTRL_ALU(6)
    S_LOP3_I            R44, R44, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R45, R45, 63, LOP3_AND, CTRL_ALU(1)

    ; Case chunk64 >= 2 (P6): R46=sc_lo, R47=m_lo, R56=sc_hi, R57=m_hi
    S_LOP3_I            R46, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R58, R29, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R31, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R30, 2,  CTRL_ALU(6)
    S_LOP3_I            R58, R58, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R47, R47, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R46, R46, R58, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R47, R47, R59, LOP3_OR, CTRL_ALU(1)

    S_SHF_R_U32_I       R56, R31, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R58, R29, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R57, R31, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R30, 10, CTRL_ALU(6)
    S_LOP3_I            R56, R56, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R58, R58, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R57, R57, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R56, R56, R58, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R57, R57, R59, LOP3_OR, CTRL_ALU(6)

    ; Select chunk64 >= 2 (P6), then sub_hi (P4) -> R42=sc_u6, R43=m_u6
    S_SEL_R             R42, R46, R42, P6, CTRL_ALU(1)
    S_SEL_R             R43, R47, R43, P6, CTRL_ALU(1)
    S_SEL_R             R44, R56, R44, P6, CTRL_ALU(1)
    S_SEL_R             R45, R57, R45, P6, CTRL_ALU(6)
    S_SEL_R             R42, R44, R42, P4, CTRL_ALU(1)
    S_SEL_R             R43, R45, R43, P4, CTRL_ALU(6)

    ; Magic-float u6 -> FP32 scale = d*sc (R42), neg_min = -(dmin*m) (R43)
    S_LOP3_I            R42, R42, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R43, R43, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R42, R42, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R43, R43, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FMUL_R            R42, R42, R40, CTRL_ALU(1)          ; scale = d * sc
    S_FMUL_R            R43, R43, R41, CTRL_ALU(6)          ; min   = dmin * m
    S_FSUB_R            R43, RZ,  R43, CTRL_ALU(6)          ; neg_min = -min

%if %6 >= 1
  %if %6 == 2
    ; Method B (Q6-compatible 6-bit layout for zero-thrash unified Mixed Dual-GEMM):
    ;   sc_s = 64.0f * scale (R44), bias_s = fmaf(-64.0f, scale, neg_min) (R45) [0.000e+00 FP32 exact!]
    S_FMUL_I            R44, R42, 0x42800000, CTRL_ALU(1)
    S_FFMA_I            R45, R42, 0xc2800000, R43, CTRL_ALU(6)
  %else
    ; Method B: sc_s = 32.0f * scale (R44), bias_s = fmaf(-32.0f, scale, neg_min) (R45)
    S_FMUL_I            R44, R42, 0x42000000, CTRL_ALU(1)
    S_FFMA_I            R45, R42, 0xc2000000, R43, CTRL_ALU(6)
  %endif
    %if %5 == 0
        S_MOV_R         R54, R44, CTRL_ALU(1)
        S_MOV_R         R55, R45, CTRL_ALU(1)
    %else
        ; half==0 (P1=1) keeps m0's (R54, R55); half==1 (P1=0) stores m1's (R44, R45)
        S_SEL_R         R54, R54, R44, P1, CTRL_ALU(1)
        S_SEL_R         R55, R55, R45, P1, CTRL_ALU(1)
    %endif
%else
    ; Method A: half2(fp16(scale), fp16(16*scale + neg_min)) -> R54 (m0) or R55 (m1)
    S_FFMA_I            R43, R42, 0x41800000, R43, CTRL_ALU(6)
    S_F2F_F16_F32       R42, R42, CTRL_WR(3, 1)
    S_F2F_F16_F32       R43, R43, CTRL_WR(4, 4)
    %if %5 == 0
        S_PRMT_I        R54, R42, 0x5410, R43, CTRL_WAIT(24, 6)
    %else
        S_PRMT_I        R55, R42, 0x5410, R43, CTRL_WAIT(24, 6)
    %endif
%endif

    ; Wait bar 1|2 (R32..R35 = qh, R36..R39 = qs)
    ; Pre-shift qs right by 4 if P4 (is_hi), pre-shift qh right by sub32 (P4, P5, P6)
    S_SHF_R_U32_I       R44, R36, 4, CTRL_WAIT(6, 1)
    S_SHF_R_U32_I       R45, R37, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R38, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R39, 4, CTRL_ALU(6)
    S_SEL_R             R36, R44, R36, P4, CTRL_ALU(1)
    S_SEL_R             R37, R45, R37, P4, CTRL_ALU(1)
    S_SEL_R             R38, R46, R38, P4, CTRL_ALU(1)
    S_SEL_R             R39, R47, R39, P4, CTRL_ALU(1)

    ; qh >>= (P4 ? 1 : 0)
    S_SHF_R_U32_I       R44, R32, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 1, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P4, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P4, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P4, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P4, CTRL_ALU(6)
    ; qh >>= (P5 ? 2 : 0)
    S_SHF_R_U32_I       R44, R32, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 2, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P5, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P5, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P5, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P5, CTRL_ALU(6)
    ; qh >>= (P6 ? 4 : 0)
    S_SHF_R_U32_I       R44, R32, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 4, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P6, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P6, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P6, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P6, CTRL_ALU(6)

    ; Vectorized 4-byte merge -> R36..R39 hold 16 x 5-bit weights in bytes 0..3!
    S_LOP3_I            R36, R36, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R32, RZ, 28, R32, CTRL_ALU(1)       ; qh << 4
    S_SHF_R_U32_2R      R33, RZ, 28, R33, CTRL_ALU(1)
    S_SHF_R_U32_2R      R34, RZ, 28, R34, CTRL_ALU(1)
    S_SHF_R_U32_2R      R35, RZ, 28, R35, CTRL_ALU(6)
    S_LOP3_3I           R36, R32, 0x10101010, R36, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R37, R33, 0x10101010, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R38, R34, 0x10101010, R38, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R39, R35, 0x10101010, R39, LOP3_AB_OR_C, CTRL_ALU(6)

    ; Pack 16 x 5-bit weights from R36..R39 into Wa(%2), Wb(%3), Wc(%4)
    S_MOV_I             %2, 0, CTRL_ALU(1)
    S_MOV_I             %3, 0, CTRL_ALU(1)
    S_MOV_I             %4, 0, CTRL_ALU(6)
%if %6 == 2
    ; Method B Q6-compatible 5+5+5+1 6-bit packing (q in 0..31, bit 5 = 0; q15 split into [31:30]):
    TA_PACK_FIELD       %2, R36,  0,  0, 6, R44
    TA_PACK_FIELD       %2, R36,  8,  6, 6, R44
    TA_PACK_FIELD       %2, R36, 16, 12, 6, R44
    TA_PACK_FIELD       %2, R36, 24, 18, 6, R44
    TA_PACK_FIELD       %2, R37,  0, 24, 6, R44
    TA_PACK_FIELD       %2, R39, 24, 30, 2, R44
    TA_PACK_FIELD       %3, R37,  8,  0, 6, R44
    TA_PACK_FIELD       %3, R37, 16,  6, 6, R44
    TA_PACK_FIELD       %3, R37, 24, 12, 6, R44
    TA_PACK_FIELD       %3, R38,  0, 18, 6, R44
    TA_PACK_FIELD       %3, R38,  8, 24, 6, R44
    TA_PACK_FIELD       %3, R39, 26, 30, 2, R44
    TA_PACK_FIELD       %4, R38, 16,  0, 6, R44
    TA_PACK_FIELD       %4, R38, 24,  6, 6, R44
    TA_PACK_FIELD       %4, R39,  0, 12, 6, R44
    TA_PACK_FIELD       %4, R39,  8, 18, 6, R44
    TA_PACK_FIELD       %4, R39, 16, 24, 6, R44
    TA_PACK_FIELD       %4, R39, 28, 30, 2, R44
%elif %6 == 1
    ; Method B 6+6+4 packing:
    ;   Wa: q0..q5 at 0, 5, 10, 15, 20, 25
    TA_PACK_FIELD       %2, R36,  0,  0, 5, R44
    TA_PACK_FIELD       %2, R36,  8,  5, 5, R44
    TA_PACK_FIELD       %2, R36, 16, 10, 5, R44
    TA_PACK_FIELD       %2, R36, 24, 15, 5, R44
    TA_PACK_FIELD       %2, R37,  0, 20, 5, R44
    TA_PACK_FIELD       %2, R37,  8, 25, 5, R44
    ;   Wb: q6..q11 at 0, 5, 10, 15, 20, 25
    TA_PACK_FIELD       %3, R37, 16,  0, 5, R44
    TA_PACK_FIELD       %3, R37, 24,  5, 5, R44
    TA_PACK_FIELD       %3, R38,  0, 10, 5, R44
    TA_PACK_FIELD       %3, R38,  8, 15, 5, R44
    TA_PACK_FIELD       %3, R38, 16, 20, 5, R44
    TA_PACK_FIELD       %3, R38, 24, 25, 5, R44
    ;   Wc: q12..q15 at 3, 8, 13, 18 (q15 directly at [22:18]!)
    TA_PACK_FIELD       %4, R39,  0,  3, 5, R44
    TA_PACK_FIELD       %4, R39,  8,  8, 5, R44
    TA_PACK_FIELD       %4, R39, 16, 13, 5, R44
    TA_PACK_FIELD       %4, R39, 24, 18, 5, R44
%else
    ; Method A 3x5 half2 packing:
    ;   Wa: (q0,q1)@[0,16], (q2,q3)@[5,21], (q4,q5)@[10,26]
    TA_PACK_FIELD       %2, R36,  0,  0, 5, R44
    TA_PACK_FIELD       %2, R36,  8, 16, 5, R44
    TA_PACK_FIELD       %2, R36, 16,  5, 5, R44
    TA_PACK_FIELD       %2, R36, 24, 21, 5, R44
    TA_PACK_FIELD       %2, R37,  0, 10, 5, R44
    TA_PACK_FIELD       %2, R37,  8, 26, 5, R44
    ;   Wb: (q6,q7)@[0,16], (q8,q9)@[5,21], (q10,q11)@[10,26]
    TA_PACK_FIELD       %3, R37, 16,  0, 5, R44
    TA_PACK_FIELD       %3, R37, 24, 16, 5, R44
    TA_PACK_FIELD       %3, R38,  0,  5, 5, R44
    TA_PACK_FIELD       %3, R38,  8, 21, 5, R44
    TA_PACK_FIELD       %3, R38, 16, 10, 5, R44
    TA_PACK_FIELD       %3, R38, 24, 26, 5, R44
    ;   Wc: (q12,q13)@[0,16], (q14,q15)@[5,21]
    TA_PACK_FIELD       %4, R39,  0,  0, 5, R44
    TA_PACK_FIELD       %4, R39,  8, 16, 5, R44
    TA_PACK_FIELD       %4, R39, 16,  5, 5, R44
    TA_PACK_FIELD       %4, R39, 24, 21, 5, R44
%endif
%endmacro

%macro TA_DEFINE_REPACK_Q5K 2
align 256
%1:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; kt
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_4k_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_raw_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)              ; K

    S_SHF_R_U32_I       R9,  R8, 5, CTRL_WAIT(7, 1)         ; K_tiles = K >> 5
    S_SHF_R_U32_I       R10, R8, 8, CTRL_ALU(1)             ; K_sb    = K >> 8
    S_SHF_R_U32_I       R12, R0, 1, CTRL_ALU(1)             ; row_ld (0..63)
    S_LOP3_I            R13, R0, 1, LOP3_AND, CTRL_ALU(1)   ; half (0..1)
    S_SHF_R_U32_I       R16, R2, 3, CTRL_ALU(1)             ; sb_in_row = kt >> 3
    S_LOP3_I            R17, R2, 7, LOP3_AND, CTRL_ALU(6)   ; sub32 = kt & 7

    S_IMAD_R            R11, R1, R9, R2, CTRL_ALU(1)        ; tile_idx = bm*K_tiles + kt
    S_IMAD_I            R14, R1, 128, R12, CTRL_ALU(6)      ; m0 = bm*128 + row_ld
    S_IMAD_WIDE_U32_I   R4,  R11, 4096, R4, CTRL_ALU(1)
    S_IADD3_I           R15, R14, 64, RZ, CTRL_ALU(6)       ; m1 = m0 + 64
    S_IMAD_WIDE_U32_I   R4,  R0,  32,   R4, CTRL_ALU(1)     ; dst_ptr = dst + tile*4096 + tid*32
    S_IMAD_R            R18, R14, R10, R16, CTRL_ALU(1)     ; sb_idx_m0
    S_IMAD_R            R19, R15, R10, R16, CTRL_ALU(1)     ; sb_idx_m1
    S_SHF_R_U32_I       R22, R17, 1, CTRL_ALU(1)            ; chunk64 = sub32 >> 1
    S_LOP3_I            R23, R17, 1, LOP3_AND, CTRL_ALU(1)  ; b0 = sub32 & 1
    S_LOP3_I            R24, R17, 2, LOP3_AND, CTRL_ALU(1)  ; b1 = sub32 & 2
    S_LOP3_I            R25, R17, 4, LOP3_AND, CTRL_ALU(6)  ; b2 = sub32 & 4

    S_ISETP_U32_I       CMP_EQ, P1, R13, 0, CTRL_ALU(1)     ; P1 = (half == 0)
    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)     ; P4 = (sub32 & 1) != 0
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)     ; P5 = (sub32 & 2) != 0
    S_ISETP_U32_I       CMP_NE, P6, R25, 0, CTRL_YLD(13)    ; P6 = (sub32 & 4) != 0

    TA_REPACK_Q5K_ROW   R18, R48, R49, R50, 0, %2
    TA_REPACK_Q5K_ROW   R19, R51, R52, R53, 1, %2

    S_STG_E_128         R4, 0,  R48, CTRL_RD(5, 2)
    S_STG_E_128         R4, 16, R52, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

TA_DEFINE_REPACK_Q5K k_repack_q5k_4k_f32_sm70, 1
TA_DEFINE_REPACK_Q5K k_repack_q5k_q6fmt_4k_f32_sm70, 2
TA_DEFINE_REPACK_Q5K k_repack_q5k_4k_f16_sm70, 0

; Helper: decode one Q6_K row (m0 or m1) -> Wa, Wb, Wc + sc_s (64*d*sc)
; args: sb_reg, wa, wb, wc, sc_out_reg
%macro TA_REPACK_Q6K_ROW 5
    ; blk_ptr (R20:R21) = src_raw_va (R6:R7) + sb_idx * 210 (2-byte aligned!)
    S_IMAD_WIDE_U32_I   R20, %1, 210, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R26, 1, R20, CTRL_ALU(1)       ; &scales[sub16]
    S_IMAD_WIDE_U32_I   R40, R24, 1, R20, CTRL_ALU(1)       ; &ql[ql_off]
    S_IMAD_WIDE_U32_I   R42, R25, 1, R20, CTRL_ALU(6)       ; &qh[qh_off]

    ; Load d_f16 (R28) & sc_s8 (R29) on bar 0
    S_LDG_E_U16_EF      R28, R20, 208, CTRL_WR(0, 1)
    S_LDG_E_S8_EF       R29, R30, 0,   CTRL_WR(0, 1)

    ; Load 16B ql via 8x 2B-aligned U16 loads (bar 1) -> pack into R36..R39
    S_LDG_E_U16_EF      R36, R40,  0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R44, R40,  2, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R37, R40,  4, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R45, R40,  6, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R38, R40,  8, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R46, R40, 10, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R39, R40, 12, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R47, R40, 14, CTRL_WR(1, 2)

    S_PRMT_I            R36, R36, 0x5410, R44, CTRL_WAIT(2, 1)
    S_PRMT_I            R37, R37, 0x5410, R45, CTRL_ALU(1)
    S_PRMT_I            R38, R38, 0x5410, R46, CTRL_ALU(1)
    S_PRMT_I            R39, R39, 0x5410, R47, CTRL_ALU(1)

    ; Load 16B qh via 8x 2B-aligned U16 loads (bar 2) -> pack into R32..R35
    S_LDG_E_U16_EF      R32, R42,  0, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R44, R42,  2, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R33, R42,  4, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R45, R42,  6, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R34, R42,  8, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R46, R42, 10, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R35, R42, 12, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R47, R42, 14, CTRL_WR(2, 2)

    ; Compute sc_s = 64.0f * (d * float(sc_s8)) -> %5 (wait bar 0)
    S_F16_TO_F32_H0     R28, R28, CTRL_WAIT(1, 9)           ; d_f32 (>=9c HADD2.F32)
    S_LOP3_I            R29, R29, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R29, R29, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R29, R29, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R29, R29, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R29, R29, R28, CTRL_ALU(6)          ; d * sc
    S_FMUL_I            %5,  R29, 0x42800000, CTRL_ALU(1)   ; 64.0f * (d * sc)

    ; Pack qh into R32..R35 (wait bar 2)
    S_PRMT_I            R32, R32, 0x5410, R44, CTRL_WAIT(4, 1)
    S_PRMT_I            R33, R33, 0x5410, R45, CTRL_ALU(1)
    S_PRMT_I            R34, R34, 0x5410, R46, CTRL_ALU(1)
    S_PRMT_I            R35, R35, 0x5410, R47, CTRL_ALU(6)

    ; Pre-shift ql right by 4 if P1 ((grp>>1)!=0)
    S_SHF_R_U32_I       R44, R36, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R37, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R38, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R39, 4, CTRL_ALU(6)
    S_SEL_R             R36, R44, R36, P1, CTRL_ALU(1)
    S_SEL_R             R37, R45, R37, P1, CTRL_ALU(1)
    S_SEL_R             R38, R46, R38, P1, CTRL_ALU(1)
    S_SEL_R             R39, R47, R39, P1, CTRL_ALU(1)

    ; Pre-shift qh right by (P2 ? 2 : 0) + (P1 ? 4 : 0)
    S_SHF_R_U32_I       R44, R32, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 2, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P2, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P2, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P2, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P2, CTRL_ALU(6)

    S_SHF_R_U32_I       R44, R32, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 4, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P1, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P1, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P1, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P1, CTRL_ALU(6)

    ; Vectorized 4-byte merge -> R36..R39 hold 16 x 6-bit weights in bytes 0..3!
    S_LOP3_I            R36, R36, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R32, RZ, 28, R32, CTRL_ALU(1)
    S_SHF_R_U32_2R      R33, RZ, 28, R33, CTRL_ALU(1)
    S_SHF_R_U32_2R      R34, RZ, 28, R34, CTRL_ALU(1)
    S_SHF_R_U32_2R      R35, RZ, 28, R35, CTRL_ALU(6)
    S_LOP3_3I           R36, R32, 0x30303030, R36, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R37, R33, 0x30303030, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R38, R34, 0x30303030, R38, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R39, R35, 0x30303030, R39, LOP3_AB_OR_C, CTRL_ALU(6)

    ; Pack 5+5+5+1 6-bit weights into Wa(%2), Wb(%3), Wc(%4) (q15 in bits [31:30]!)
    S_MOV_I             %2, 0, CTRL_ALU(1)
    S_MOV_I             %3, 0, CTRL_ALU(1)
    S_MOV_I             %4, 0, CTRL_ALU(6)
    ; Wa: q0..q4 @ 0,6,12,18,24 + q15[1:0] @ 30
    TA_PACK_FIELD       %2, R36,  0,  0, 6, R44
    TA_PACK_FIELD       %2, R36,  8,  6, 6, R44
    TA_PACK_FIELD       %2, R36, 16, 12, 6, R44
    TA_PACK_FIELD       %2, R36, 24, 18, 6, R44
    TA_PACK_FIELD       %2, R37,  0, 24, 6, R44
    TA_PACK_FIELD       %2, R39, 24, 30, 2, R44
    ; Wb: q5..q9 @ 0,6,12,18,24 + q15[3:2] @ 30
    TA_PACK_FIELD       %3, R37,  8,  0, 6, R44
    TA_PACK_FIELD       %3, R37, 16,  6, 6, R44
    TA_PACK_FIELD       %3, R37, 24, 12, 6, R44
    TA_PACK_FIELD       %3, R38,  0, 18, 6, R44
    TA_PACK_FIELD       %3, R38,  8, 24, 6, R44
    TA_PACK_FIELD       %3, R39, 26, 30, 2, R44
    ; Wc: q10..q14 @ 0,6,12,18,24 + q15[5:4] @ 30
    TA_PACK_FIELD       %4, R38, 16,  0, 6, R44
    TA_PACK_FIELD       %4, R38, 24,  6, 6, R44
    TA_PACK_FIELD       %4, R39,  0, 12, 6, R44
    TA_PACK_FIELD       %4, R39,  8, 18, 6, R44
    TA_PACK_FIELD       %4, R39, 16, 24, 6, R44
    TA_PACK_FIELD       %4, R39, 28, 30, 2, R44
%endmacro

align 256
k_repack_q6k_4k_f32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)

    S_SHF_R_U32_I       R9,  R8, 5, CTRL_WAIT(7, 1)         ; K_tiles
    S_SHF_R_U32_I       R10, R8, 8, CTRL_ALU(1)             ; K_sb
    S_SHF_R_U32_I       R12, R0, 1, CTRL_ALU(1)             ; row_ld
    S_LOP3_I            R13, R0, 1, LOP3_AND, CTRL_ALU(1)   ; half
    S_SHF_R_U32_I       R16, R2, 3, CTRL_ALU(1)             ; sb_in_row
    S_LOP3_I            R17, R2, 7, LOP3_AND, CTRL_ALU(6)   ; sub32 (0..7)

    S_IMAD_R            R11, R1, R9, R2, CTRL_ALU(1)        ; tile_idx
    S_IMAD_I            R14, R1, 128, R12, CTRL_ALU(6)      ; m0
    S_IMAD_WIDE_U32_I   R4,  R11, 4096, R4, CTRL_ALU(1)
    S_IADD3_I           R15, R14, 64, RZ, CTRL_ALU(6)       ; m1
    S_IMAD_WIDE_U32_I   R4,  R0,  32,   R4, CTRL_ALU(1)
    S_IMAD_R            R18, R14, R10, R16, CTRL_ALU(1)     ; sb_idx_m0
    S_IMAD_R            R19, R15, R10, R16, CTRL_ALU(1)     ; sb_idx_m1

    ; Q6_K sub-block offsets: h = sub32 >> 2, grp = sub32 & 3
    S_SHF_R_U32_I       R22, R17, 2, CTRL_ALU(1)            ; h (0..1)
    S_LOP3_I            R23, R17, 3, LOP3_AND, CTRL_ALU(6)  ; grp (0..3)
    S_LOP3_I            R24, R23, 1, LOP3_AND, CTRL_ALU(1)  ; grp & 1
    S_LOP3_I            R25, R23, 2, LOP3_AND, CTRL_ALU(6)  ; grp & 2
    S_ISETP_U32_I       CMP_NE, P2, R24, 0, CTRL_ALU(1)     ; P2 = (grp & 1 != 0)
    S_ISETP_U32_I       CMP_NE, P1, R25, 0, CTRL_YLD(13)    ; P1 = (grp & 2 != 0)

    ; ql_off (R24) = h*64 + (grp&1)*32 + half*16
    S_SHL_I             R27, R13, 4, CTRL_ALU(1)            ; half * 16
    S_SHL_I             R24, R24, 5, CTRL_ALU(6)            ; (grp&1) * 32
    S_IMAD_I            R24, R22, 64, R24, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R27, RZ, CTRL_ALU(1)
    ; qh_off (R25) = 128 + h*32 + half*16
    S_IMAD_I            R25, R22, 32, R27, CTRL_ALU(6)
    S_IADD3_I           R25, R25, 128, RZ, CTRL_ALU(1)
    ; sc_off (R26) = 192 + sub32*2 + half
    S_IMAD_I            R26, R17, 2, R13, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 192, RZ, CTRL_ALU(6)

    TA_REPACK_Q6K_ROW   R18, R48, R49, R50, R54
    TA_REPACK_Q6K_ROW   R19, R51, R52, R53, R55

    S_STG_E_128         R4, 0,  R48, CTRL_RD(5, 2)
    S_STG_E_128         R4, 16, R52, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; VERIFIED ZERO-HAZARD INTERLEAVED SLOT TABLES (Q5F32 / Q6F32 / Q5F16)
; ============================================================================

; --- Verified ptxas-strict zero-hazard slot table: Q5F32 (153 ops) ---
%macro TA_OP_Q5F32_S1_45 0
    S_SHFL_BFLY         R198, R206, 1, CTRL_WR_WAIT(0, 1, 1) ; c=91 (SHFL0)
%endmacro
%macro TA_OP_Q5F32_S1_46 0
    S_SHFL_BFLY         R199, R207, 1, CTRL_WR(3, 1) ; c=93 (SHFL1)
%endmacro
%macro TA_OP_Q5F32_S1_47 0
    S_SHF_R_U32_2R      R192, RZ, 14, R200, CTRL_ALU(1) ; c=95 (P0_S0)
%endmacro
%macro TA_OP_Q5F32_S1_48 0
    S_SHF_R_U32_2R      R193, RZ, 19, R200, CTRL_ALU(1) ; c=97 (P0_S1)
%endmacro
%macro TA_OP_Q5F32_S1_49 0
    S_SHF_R_U32_2R      R194, RZ, 24, R200, CTRL_ALU(1) ; c=99 (P1_S0)
%endmacro
%macro TA_OP_Q5F32_S1_50 0
    S_SHF_R_U32_2R      R195, RZ, 29, R200, CTRL_ALU(1) ; c=101 (P1_S1)
%endmacro
%macro TA_OP_Q5F32_S1_51 0
    S_LOP3_3I           R192, R192, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=103 (P0_L0)
%endmacro
%macro TA_OP_Q5F32_S1_53 0
    S_LOP3_3I           R193, R193, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=107 (P0_L1)
%endmacro
%macro TA_OP_Q5F32_S1_54 0
    S_SEL_R             R227, R206, R198, P5, CTRL_WAIT(9, 1) ; c=109 (SEL0)
%endmacro
%macro TA_OP_Q5F32_S1_55 0
    S_SEL_R             R206, R198, R206, P5, CTRL_ALU(1) ; c=111 (SEL1)
%endmacro
%macro TA_OP_Q5F32_S1_57 0
    S_SEL_R             R198, R207, R199, P5, CTRL_ALU(1) ; c=115 (SEL2)
%endmacro
%macro TA_OP_Q5F32_S1_58 0
    S_LOP3_3I           R194, R194, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=117 (P1_L0)
%endmacro
%macro TA_OP_Q5F32_S1_59 0
    S_LOP3_3I           R195, R195, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=119 (P1_L1)
%endmacro
%macro TA_OP_Q5F32_S1_60 0
    S_FFMA_R            R192, R192, R227, R198, CTRL_ALU(1) ; c=121 (P0_M0)
%endmacro
%macro TA_OP_Q5F32_S1_61 0
    S_FFMA_R            R193, R193, R227, R198, CTRL_ALU(1) ; c=123 (P0_M1)
%endmacro
%macro TA_OP_Q5F32_S1_62 0
    S_FFMA_R            R194, R194, R227, R198, CTRL_ALU(1) ; c=125 (P1_M0)
%endmacro
%macro TA_OP_Q5F32_S1_63 0
    S_F2F_F16_F32       R192, R192, CTRL_WR(0, 1) ; c=127 (P0_C0)
%endmacro
%macro TA_OP_Q5F32_S1_64 0
    S_FFMA_R            R195, R195, R227, R198, CTRL_ALU(1) ; c=129 (P1_M1)
%endmacro
%macro TA_OP_Q5F32_S1_65 0
    S_SEL_R             R207, R199, R207, P5, CTRL_ALU(1) ; c=131 (SEL3)
%endmacro
%macro TA_OP_Q5F32_S1_66 0
    S_SHF_R_U32_I       R196, R200, 2, CTRL_ALU(1) ; c=133 (P2_S0)
%endmacro
%macro TA_OP_Q5F32_S1_67 0
    S_F2F_F16_F32       R193, R193, CTRL_WR(3, 1) ; c=135 (P0_C1)
%endmacro
%macro TA_OP_Q5F32_S1_68 0
    S_SHF_R_U32_I       R197, R200, 7, CTRL_ALU(1) ; c=137 (P2_S1)
%endmacro
%macro TA_OP_Q5F32_S1_69 0
    S_SHF_R_U32_2R      R199, RZ, 14, R201, CTRL_ALU(1) ; c=139 (P3_S0)
%endmacro
%macro TA_OP_Q5F32_S1_70 0
    S_SHF_R_U32_2R      R200, RZ, 19, R201, CTRL_ALU(1) ; c=141 (P3_S1)
%endmacro
%macro TA_OP_Q5F32_S1_71 0
    S_F2F_F16_F32       R194, R194, CTRL_WR(4, 1) ; c=143 (P1_C0)
%endmacro
%macro TA_OP_Q5F32_S1_72 0
    S_LOP3_3I           R196, R196, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=145 (P2_L0)
%endmacro
%macro TA_OP_Q5F32_S1_73 0
    S_LOP3_3I           R197, R197, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=147 (P2_L1)
%endmacro
%macro TA_OP_Q5F32_S1_74 0
    S_LOP3_3I           R199, R199, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=149 (P3_L0)
%endmacro
%macro TA_OP_Q5F32_S1_75 0
    S_F2F_F16_F32       R195, R195, CTRL_WR(5, 1) ; c=151 (P1_C1)
%endmacro
%macro TA_OP_Q5F32_S1_76 0
    S_PRMT_I            R192, R192, 0x5410, R193, CTRL_WAIT(9, 1) ; c=153 (P0_P)
%endmacro
%macro TA_OP_Q5F32_S1_77 0
    S_LOP3_3I           R200, R200, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=155 (P3_L1)
%endmacro
%macro TA_OP_Q5F32_S1_78 0
    S_FFMA_R            R196, R196, R227, R198, CTRL_ALU(1) ; c=157 (P2_M0)
%endmacro
%macro TA_OP_Q5F32_S1_79 0
    S_FFMA_R            R197, R197, R227, R198, CTRL_ALU(1) ; c=159 (P2_M1)
%endmacro
%macro TA_OP_Q5F32_S1_80 0
    S_FFMA_R            R199, R199, R227, R198, CTRL_ALU(1) ; c=161 (P3_M0)
%endmacro
%macro TA_OP_Q5F32_S1_81 0
    S_F2F_F16_F32       R196, R196, CTRL_WR(0, 1) ; c=163 (P2_C0)
%endmacro
%macro TA_OP_Q5F32_S1_82 0
    S_FFMA_R            R200, R200, R227, R198, CTRL_ALU(1) ; c=165 (P3_M1)
%endmacro
%macro TA_OP_Q5F32_S1_83 0
    S_PRMT_I            R193, R194, 0x5410, R195, CTRL_WAIT(48, 1) ; c=167 (P1_P)
%endmacro
%macro TA_OP_Q5F32_S1_84 0
    S_IMAD_WIDE_U32_I   R224, R244, 4096, R224, CTRL_ALU(1) ; c=169 (W_ADV)
%endmacro
%macro TA_OP_Q5F32_S1_85 0
    S_F2F_F16_F32       R197, R197, CTRL_WR(3, 1) ; c=171 (P2_C1)
%endmacro
%macro TA_OP_Q5F32_S1_89 0
    S_F2F_F16_F32       R199, R199, CTRL_WR(4, 1) ; c=179 (P3_C0)
%endmacro
%macro TA_OP_Q5F32_S1_93 0
    S_F2F_F16_F32       R200, R200, CTRL_WR(5, 1) ; c=187 (P3_C1)
%endmacro
%macro TA_OP_Q5F32_S1_94 0
    S_PRMT_I            R194, R196, 0x5410, R197, CTRL_WAIT(9, 1) ; c=189 (P2_P)
%endmacro
%macro TA_OP_Q5F32_S1_95 0
    S_SHF_R_U32_2R      R196, RZ, 24, R201, CTRL_ALU(1) ; c=191 (P4_S0)
%endmacro
%macro TA_OP_Q5F32_S1_96 0
    S_SHF_R_U32_2R      R197, RZ, 29, R201, CTRL_ALU(1) ; c=193 (P4_S1)
%endmacro
%macro TA_OP_Q5F32_S1_97 0
    S_LOP3_3I           R196, R196, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=195 (P4_L0)
%endmacro
%macro TA_OP_Q5F32_S1_98 0
    S_LOP3_3I           R197, R197, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=197 (P4_L1)
%endmacro
%macro TA_OP_Q5F32_S1_100 0
    S_FFMA_R            R196, R196, R227, R198, CTRL_ALU(1) ; c=201 (P4_M0)
%endmacro
%macro TA_OP_Q5F32_S1_101 0
    S_PRMT_I            R195, R199, 0x5410, R200, CTRL_WAIT(48, 1) ; c=203 (P3_P)
%endmacro
%macro TA_OP_Q5F32_S1_102 0
    S_SHF_R_U32_I       R199, R201, 2, CTRL_ALU(1) ; c=205 (P5_S0)
%endmacro
%macro TA_OP_Q5F32_S1_103 0
    S_F2F_F16_F32       R196, R196, CTRL_WR(0, 1) ; c=207 (P4_C0)
%endmacro
%macro TA_OP_Q5F32_S1_104 0
    S_SHF_R_U32_I       R201, R201, 7, CTRL_ALU(1) ; c=209 (P5_S1)
%endmacro
%macro TA_OP_Q5F32_S1_105 0
    S_LOP3_3I           R199, R199, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=211 (P5_L0)
%endmacro
%macro TA_OP_Q5F32_S1_106 0
    S_LOP3_3I           R201, R201, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=213 (P5_L1)
%endmacro
%macro TA_OP_Q5F32_S1_107 0
    S_FFMA_R            R197, R197, R227, R198, CTRL_ALU(1) ; c=215 (P4_M1)
%endmacro
%macro TA_OP_Q5F32_S1_108 0
    S_FFMA_R            R199, R199, R227, R198, CTRL_ALU(1) ; c=217 (P5_M0)
%endmacro
%macro TA_OP_Q5F32_S1_109 0
    S_FFMA_R            R201, R201, R227, R198, CTRL_ALU(1) ; c=219 (P5_M1)
%endmacro
%macro TA_OP_Q5F32_S1_110 0
    S_F2F_F16_F32       R197, R197, CTRL_WR(3, 1) ; c=221 (P4_C1)
%endmacro
%macro TA_OP_Q5F32_S1_111 0
    S_SHF_R_U32_2R      R200, RZ, 17, R202, CTRL_ALU(1) ; c=223 (P6_S0)
%endmacro
%macro TA_OP_Q5F32_S1_113 0
    S_LOP3_3I           R200, R200, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=227 (P6_L0)
%endmacro
%macro TA_OP_Q5F32_S1_114 0
    S_F2F_F16_F32       R199, R199, CTRL_WR(4, 1) ; c=229 (P5_C0)
%endmacro
%macro TA_OP_Q5F32_S1_116 0
    S_FFMA_R            R200, R200, R227, R198, CTRL_ALU(1) ; c=233 (P6_M0)
%endmacro
%macro TA_OP_Q5F32_S1_118 0
    S_F2F_F16_F32       R201, R201, CTRL_WR(5, 1) ; c=237 (P5_C1)
%endmacro
%macro TA_OP_Q5F32_S1_119 0
    S_PRMT_I            R196, R196, 0x5410, R197, CTRL_WAIT(9, 1) ; c=239 (P4_P)
%endmacro
%macro TA_OP_Q5F32_S1_122 0
    S_F2F_F16_F32       R200, R200, CTRL_WR(0, 1) ; c=245 (P6_C0)
%endmacro
%macro TA_OP_Q5F32_S1_126 0
    S_PRMT_I            R197, R199, 0x5410, R201, CTRL_WAIT(48, 1) ; c=253 (P5_P)
%endmacro
%macro TA_OP_Q5F32_S2_0 0
    S_SHF_R_U32_2R      R199, RZ, 22, R202, CTRL_ALU(1) ; c=257 (P6_S1)
%endmacro
%macro TA_OP_Q5F32_S2_1 0
    S_SHF_R_U32_2R      R201, RZ, 27, R202, CTRL_ALU(1) ; c=259 (P7_S0)
%endmacro
%macro TA_OP_Q5F32_S2_2 0
    S_LOP3_3I           R199, R199, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=261 (P6_L1)
%endmacro
%macro TA_OP_Q5F32_S2_3 0
    S_LOP3_3I           R201, R201, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=263 (P7_L0)
%endmacro
%macro TA_OP_Q5F32_S2_5 0
    S_FFMA_R            R199, R199, R227, R198, CTRL_ALU(1) ; c=267 (P6_M1)
%endmacro
%macro TA_OP_Q5F32_S2_6 0
    S_LOP3_3I           R202, R202, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=269 (P7_L1)
%endmacro
%macro TA_OP_Q5F32_S2_7 0
    S_FFMA_R            R201, R201, R227, R198, CTRL_ALU(1) ; c=271 (P7_M0)
%endmacro
%macro TA_OP_Q5F32_S2_8 0
    S_F2F_F16_F32       R199, R199, CTRL_WR(2, 1) ; c=273 (P6_C1)
%endmacro
%macro TA_OP_Q5F32_S2_9 0
    S_FFMA_R            R202, R202, R227, R198, CTRL_ALU(1) ; c=275 (P7_M1)
%endmacro
%macro TA_OP_Q5F32_S2_10 0
    S_STS_128           R232, 0x0000, R192, CTRL_RD(5, 1) ; c=277 (M0_STS0)
%endmacro
%macro TA_OP_Q5F32_S2_13 0
    S_F2F_F16_F32       R201, R201, CTRL_WR(4, 1) ; c=283 (P7_C0)
%endmacro
%macro TA_OP_Q5F32_S2_16 0
    S_PRMT_I            R198, R200, 0x5410, R199, CTRL_WAIT(5, 1) ; c=289 (P6_P)
%endmacro
%macro TA_OP_Q5F32_S2_17 0
    S_F2F_F16_F32       R202, R202, CTRL_WR(0, 1) ; c=291 (P7_C1)
%endmacro
%macro TA_OP_Q5F32_S2_25 0
    S_PRMT_I            R199, R201, 0x5410, R202, CTRL_WAIT(17, 1) ; c=307 (P7_P)
%endmacro
%macro TA_OP_Q5F32_S2_29 0
    S_STS_128           R233, 0x0000, R196, CTRL_RD(5, 1) ; c=315 (M0_STS1)
%endmacro
%macro TA_OP_Q5F32_S2_31 0
    S_SHF_R_U32_2R      R200, RZ, 14, R203, CTRL_WAIT(32, 1) ; c=319 (B0_S0)
%endmacro
%macro TA_OP_Q5F32_S2_32 0
    S_SHF_R_U32_2R      R201, RZ, 19, R203, CTRL_ALU(1) ; c=321 (B0_S1)
%endmacro
%macro TA_OP_Q5F32_S2_33 0
    S_SHF_R_U32_2R      R202, RZ, 24, R203, CTRL_ALU(1) ; c=323 (B0_S2)
%endmacro
%macro TA_OP_Q5F32_S2_34 0
    S_SHF_R_U32_2R      R227, RZ, 29, R203, CTRL_ALU(1) ; c=325 (B0_S3)
%endmacro
%macro TA_OP_Q5F32_S2_35 0
    S_LOP3_3I           R200, R200, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=327 (B0_L0)
%endmacro
%macro TA_OP_Q5F32_S2_37 0
    S_LOP3_3I           R201, R201, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=331 (B0_L1)
%endmacro
%macro TA_OP_Q5F32_S2_38 0
    S_LOP3_3I           R202, R202, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=333 (B0_L2)
%endmacro
%macro TA_OP_Q5F32_S2_39 0
    S_LOP3_3I           R227, R227, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=335 (B0_L3)
%endmacro
%macro TA_OP_Q5F32_S2_40 0
    S_FFMA_R            R200, R200, R206, R207, CTRL_ALU(1) ; c=337 (B0_M0)
%endmacro
%macro TA_OP_Q5F32_S2_41 0
    S_FFMA_R            R201, R201, R206, R207, CTRL_ALU(1) ; c=339 (B0_M1)
%endmacro
%macro TA_OP_Q5F32_S2_42 0
    S_FFMA_R            R202, R202, R206, R207, CTRL_ALU(1) ; c=341 (B0_M2)
%endmacro
%macro TA_OP_Q5F32_S2_43 0
    S_F2F_F16_F32       R200, R200, CTRL_WR(0, 1) ; c=343 (B0_C0)
%endmacro
%macro TA_OP_Q5F32_S2_45 0
    S_FFMA_R            R227, R227, R206, R207, CTRL_ALU(1) ; c=347 (B0_M3)
%endmacro
%macro TA_OP_Q5F32_S2_46 0
    S_SHF_R_U32_I       R194, R203, 2, CTRL_ALU(1) ; c=349 (B1_S0)
%endmacro
%macro TA_OP_Q5F32_S2_47 0
    S_F2F_F16_F32       R201, R201, CTRL_WR(2, 1) ; c=351 (B0_C1)
%endmacro
%macro TA_OP_Q5F32_S2_48 0
    S_SHF_R_U32_I       R195, R203, 7, CTRL_ALU(1) ; c=353 (B1_S1)
%endmacro
%macro TA_OP_Q5F32_S2_49 0
    S_SHF_R_U32_2R      R196, RZ, 14, R204, CTRL_ALU(1) ; c=355 (B1_S2)
%endmacro
%macro TA_OP_Q5F32_S2_50 0
    S_SHF_R_U32_2R      R197, RZ, 19, R204, CTRL_ALU(1) ; c=357 (B1_S3)
%endmacro
%macro TA_OP_Q5F32_S2_51 0
    S_F2F_F16_F32       R202, R202, CTRL_WR(4, 1) ; c=359 (B0_C2)
%endmacro
%macro TA_OP_Q5F32_S2_53 0
    S_LOP3_3I           R194, R194, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=363 (B1_L0)
%endmacro
%macro TA_OP_Q5F32_S2_54 0
    S_LOP3_3I           R195, R195, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=365 (B1_L1)
%endmacro
%macro TA_OP_Q5F32_S2_55 0
    S_F2F_F16_F32       R227, R227, CTRL_WR(5, 1) ; c=367 (B0_C3)
%endmacro
%macro TA_OP_Q5F32_S2_57 0
    S_PRMT_I            R192, R200, 0x5410, R201, CTRL_WAIT(5, 1) ; c=371 (B0_P0)
%endmacro
%macro TA_OP_Q5F32_S2_58 0
    S_LOP3_3I           R196, R196, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=373 (B1_L2)
%endmacro
%macro TA_OP_Q5F32_S2_59 0
    S_LOP3_3I           R197, R197, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=375 (B1_L3)
%endmacro
%macro TA_OP_Q5F32_S2_60 0
    S_FFMA_R            R194, R194, R206, R207, CTRL_ALU(1) ; c=377 (B1_M0)
%endmacro
%macro TA_OP_Q5F32_S2_61 0
    S_FFMA_R            R195, R195, R206, R207, CTRL_ALU(1) ; c=379 (B1_M1)
%endmacro
%macro TA_OP_Q5F32_S2_62 0
    S_FFMA_R            R196, R196, R206, R207, CTRL_ALU(1) ; c=381 (B1_M2)
%endmacro
%macro TA_OP_Q5F32_S2_63 0
    S_F2F_F16_F32       R194, R194, CTRL_WR(0, 1) ; c=383 (B1_C0)
%endmacro
%macro TA_OP_Q5F32_S2_64 0
    S_PRMT_I            R193, R202, 0x5410, R227, CTRL_WAIT(48, 1) ; c=385 (B0_P1)
%endmacro
%macro TA_OP_Q5F32_S2_65 0
    S_FFMA_R            R197, R197, R206, R207, CTRL_ALU(1) ; c=387 (B1_M3)
%endmacro
%macro TA_OP_Q5F32_S2_66 0
    S_SHF_R_U32_2R      R200, RZ, 24, R204, CTRL_ALU(1) ; c=389 (B2_S0)
%endmacro
%macro TA_OP_Q5F32_S2_67 0
    S_F2F_F16_F32       R195, R195, CTRL_WR(2, 1) ; c=391 (B1_C1)
%endmacro
%macro TA_OP_Q5F32_S2_68 0
    S_SHF_R_U32_2R      R201, RZ, 29, R204, CTRL_ALU(1) ; c=393 (B2_S1)
%endmacro
%macro TA_OP_Q5F32_S2_69 0
    S_SHF_R_U32_I       R202, R204, 2, CTRL_ALU(1) ; c=395 (B2_S2)
%endmacro
%macro TA_OP_Q5F32_S2_70 0
    S_SHF_R_U32_I       R227, R204, 7, CTRL_ALU(1) ; c=397 (B2_S3)
%endmacro
%macro TA_OP_Q5F32_S2_71 0
    S_F2F_F16_F32       R196, R196, CTRL_WR(4, 1) ; c=399 (B1_C2)
%endmacro
%macro TA_OP_Q5F32_S2_72 0
    S_LOP3_3I           R200, R200, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=401 (B2_L0)
%endmacro
%macro TA_OP_Q5F32_S2_73 0
    S_LOP3_3I           R201, R201, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=403 (B2_L1)
%endmacro
%macro TA_OP_Q5F32_S2_74 0
    S_LOP3_3I           R202, R202, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=405 (B2_L2)
%endmacro
%macro TA_OP_Q5F32_S2_75 0
    S_F2F_F16_F32       R197, R197, CTRL_WR(5, 1) ; c=407 (B1_C3)
%endmacro
%macro TA_OP_Q5F32_S2_76 0
    S_PRMT_I            R194, R194, 0x5410, R195, CTRL_WAIT(5, 1) ; c=409 (B1_P0)
%endmacro
%macro TA_OP_Q5F32_S2_77 0
    S_LOP3_3I           R227, R227, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=411 (B2_L3)
%endmacro
%macro TA_OP_Q5F32_S2_78 0
    S_FFMA_R            R200, R200, R206, R207, CTRL_ALU(1) ; c=413 (B2_M0)
%endmacro
%macro TA_OP_Q5F32_S2_79 0
    S_FFMA_R            R201, R201, R206, R207, CTRL_ALU(1) ; c=415 (B2_M1)
%endmacro
%macro TA_OP_Q5F32_S2_80 0
    S_FFMA_R            R202, R202, R206, R207, CTRL_ALU(1) ; c=417 (B2_M2)
%endmacro
%macro TA_OP_Q5F32_S2_81 0
    S_F2F_F16_F32       R200, R200, CTRL_WR(0, 1) ; c=419 (B2_C0)
%endmacro
%macro TA_OP_Q5F32_S2_82 0
    S_FFMA_R            R227, R227, R206, R207, CTRL_ALU(1) ; c=421 (B2_M3)
%endmacro
%macro TA_OP_Q5F32_S2_83 0
    S_PRMT_I            R195, R196, 0x5410, R197, CTRL_WAIT(48, 1) ; c=423 (B1_P1)
%endmacro
%macro TA_OP_Q5F32_S2_84 0
    S_SHF_R_U32_2R      R198, RZ, 17, R205, CTRL_ALU(1) ; c=425 (B3_S0)
%endmacro
%macro TA_OP_Q5F32_S2_85 0
    S_F2F_F16_F32       R201, R201, CTRL_WR(2, 1) ; c=427 (B2_C1)
%endmacro
%macro TA_OP_Q5F32_S2_86 0
    S_SHF_R_U32_2R      R199, RZ, 22, R205, CTRL_ALU(1) ; c=429 (B3_S1)
%endmacro
%macro TA_OP_Q5F32_S2_87 0
    S_SHF_R_U32_2R      R203, RZ, 27, R205, CTRL_ALU(1) ; c=431 (B3_S2)
%endmacro
%macro TA_OP_Q5F32_S2_88 0
    S_LOP3_3I           R198, R198, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=433 (B3_L0)
%endmacro
%macro TA_OP_Q5F32_S2_89 0
    S_F2F_F16_F32       R202, R202, CTRL_WR(4, 1) ; c=435 (B2_C2)
%endmacro
%macro TA_OP_Q5F32_S2_90 0
    S_LOP3_3I           R199, R199, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=437 (B3_L1)
%endmacro
%macro TA_OP_Q5F32_S2_91 0
    S_LOP3_3I           R203, R203, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=439 (B3_L2)
%endmacro
%macro TA_OP_Q5F32_S2_92 0
    S_LOP3_3I           R204, R205, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=441 (B3_L3)
%endmacro
%macro TA_OP_Q5F32_S2_93 0
    S_F2F_F16_F32       R227, R227, CTRL_WR(5, 1) ; c=443 (B2_C3)
%endmacro
%macro TA_OP_Q5F32_S2_94 0
    S_PRMT_I            R196, R200, 0x5410, R201, CTRL_WAIT(5, 1) ; c=445 (B2_P0)
%endmacro
%macro TA_OP_Q5F32_S2_95 0
    S_FFMA_R            R198, R198, R206, R207, CTRL_ALU(1) ; c=447 (B3_M0)
%endmacro
%macro TA_OP_Q5F32_S2_96 0
    S_FFMA_R            R199, R199, R206, R207, CTRL_ALU(1) ; c=449 (B3_M1)
%endmacro
%macro TA_OP_Q5F32_S2_97 0
    S_FFMA_R            R203, R203, R206, R207, CTRL_ALU(1) ; c=451 (B3_M2)
%endmacro
%macro TA_OP_Q5F32_S2_98 0
    S_F2F_F16_F32       R198, R198, CTRL_WR(0, 1) ; c=453 (B3_C0)
%endmacro
%macro TA_OP_Q5F32_S2_99 0
    S_FFMA_R            R204, R204, R206, R207, CTRL_ALU(1) ; c=455 (B3_M3)
%endmacro
%macro TA_OP_Q5F32_S2_101 0
    S_PRMT_I            R197, R202, 0x5410, R227, CTRL_WAIT(48, 1) ; c=459 (B2_P1)
%endmacro
%macro TA_OP_Q5F32_S2_102 0
    S_F2F_F16_F32       R199, R199, CTRL_WR(2, 1) ; c=461 (B3_C1)
%endmacro
%macro TA_OP_Q5F32_S2_106 0
    S_F2F_F16_F32       R203, R203, CTRL_WR(4, 1) ; c=469 (B3_C2)
%endmacro
%macro TA_OP_Q5F32_S2_110 0
    S_F2F_F16_F32       R204, R204, CTRL_WR(5, 1) ; c=477 (B3_C3)
%endmacro
%macro TA_OP_Q5F32_S2_111 0
    S_PRMT_I            R198, R198, 0x5410, R199, CTRL_WAIT(5, 1) ; c=479 (B3_P0)
%endmacro
%macro TA_OP_Q5F32_S2_118 0
    S_PRMT_I            R199, R203, 0x5410, R204, CTRL_WAIT(48, 1) ; c=493 (B3_P1)
%endmacro
%macro TA_OP_Q5F32_S2_119 0
    S_STS_128           R232, 0x1000, R192, CTRL_RD(5, 1) ; c=495 (M1_STS0)
%endmacro
%macro TA_OP_Q5F32_S2_122 0
    S_STS_128           R233, 0x1000, R196, CTRL_RD(5, 1) ; c=501 (M1_STS1)
%endmacro

; --- Verified ptxas-strict zero-hazard slot table: Q6F32 (159 ops) ---
%macro TA_OP_Q6F32_S1_43 0
    S_FMUL_I            R227, R206, 0xbfc00000, CTRL_WAIT(1, 1) ; c=87 (FMUL0)
%endmacro
%macro TA_OP_Q6F32_S1_45 0
    S_SHF_R_U32_2R      R192, RZ, 15, R200, CTRL_ALU(1) ; c=91 (P0_S0)
%endmacro
%macro TA_OP_Q6F32_S1_46 0
    S_SHF_R_U32_2R      R193, RZ, 21, R200, CTRL_ALU(1) ; c=93 (P0_S1)
%endmacro
%macro TA_OP_Q6F32_S1_47 0
    S_LOP3_3I           R192, R192, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=95 (P0_L0)
%endmacro
%macro TA_OP_Q6F32_S1_48 0
    S_LOP3_3I           R193, R193, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=97 (P0_L1)
%endmacro
%macro TA_OP_Q6F32_S1_49 0
    S_SHF_R_U32_2R      R194, RZ, 27, R200, CTRL_ALU(1) ; c=99 (P1_S0)
%endmacro
%macro TA_OP_Q6F32_S1_50 0
    S_SHF_R_U32_I       R195, R200, 1, CTRL_ALU(1) ; c=101 (P1_S1)
%endmacro
%macro TA_OP_Q6F32_S1_51 0
    S_FFMA_R            R192, R192, R206, R227, CTRL_ALU(1) ; c=103 (P0_M0)
%endmacro
%macro TA_OP_Q6F32_S1_53 0
    S_FFMA_R            R193, R193, R206, R227, CTRL_ALU(1) ; c=107 (P0_M1)
%endmacro
%macro TA_OP_Q6F32_S1_54 0
    S_F2F_F16_F32       R192, R192, CTRL_WR(0, 1) ; c=109 (P0_C0)
%endmacro
%macro TA_OP_Q6F32_S1_55 0
    S_LOP3_3I           R194, R194, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=111 (P1_L0)
%endmacro
%macro TA_OP_Q6F32_S1_57 0
    S_LOP3_3I           R195, R195, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=115 (P1_L1)
%endmacro
%macro TA_OP_Q6F32_S1_58 0
    S_F2F_F16_F32       R193, R193, CTRL_WR(3, 1) ; c=117 (P0_C1)
%endmacro
%macro TA_OP_Q6F32_S1_59 0
    S_FFMA_R            R194, R194, R206, R227, CTRL_ALU(1) ; c=119 (P1_M0)
%endmacro
%macro TA_OP_Q6F32_S1_60 0
    S_FFMA_R            R195, R195, R206, R227, CTRL_ALU(1) ; c=121 (P1_M1)
%endmacro
%macro TA_OP_Q6F32_S1_61 0
    S_SHF_R_U32_I       R196, R200, 7, CTRL_ALU(1) ; c=123 (P2_S0)
%endmacro
%macro TA_OP_Q6F32_S1_62 0
    S_F2F_F16_F32       R194, R194, CTRL_WR(4, 1) ; c=125 (P1_C0)
%endmacro
%macro TA_OP_Q6F32_S1_63 0
    S_SHF_R_U32_2R      R197, RZ, 15, R201, CTRL_ALU(1) ; c=127 (P2_S1)
%endmacro
%macro TA_OP_Q6F32_S1_64 0
    S_LOP3_3I           R196, R196, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=129 (P2_L0)
%endmacro
%macro TA_OP_Q6F32_S1_65 0
    S_LOP3_3I           R197, R197, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=131 (P2_L1)
%endmacro
%macro TA_OP_Q6F32_S1_66 0
    S_F2F_F16_F32       R195, R195, CTRL_WR(5, 1) ; c=133 (P1_C1)
%endmacro
%macro TA_OP_Q6F32_S1_67 0
    S_PRMT_I            R192, R192, 0x5410, R193, CTRL_WAIT(9, 1) ; c=135 (P0_P)
%endmacro
%macro TA_OP_Q6F32_S1_68 0
    S_SHF_R_U32_I       R198, R200, 13, CTRL_ALU(1) ; c=137 (Q15_S0)
%endmacro
%macro TA_OP_Q6F32_S1_69 0
    S_SHF_R_U32_2R      R199, RZ, 21, R201, CTRL_ALU(1) ; c=139 (P3_S0)
%endmacro
%macro TA_OP_Q6F32_S1_70 0
    S_SHF_R_U32_2R      R200, RZ, 27, R201, CTRL_ALU(1) ; c=141 (P3_S1)
%endmacro
%macro TA_OP_Q6F32_S1_71 0
    S_FFMA_R            R196, R196, R206, R227, CTRL_ALU(1) ; c=143 (P2_M0)
%endmacro
%macro TA_OP_Q6F32_S1_72 0
    S_FFMA_R            R197, R197, R206, R227, CTRL_ALU(1) ; c=145 (P2_M1)
%endmacro
%macro TA_OP_Q6F32_S1_73 0
    S_LOP3_3I           R199, R199, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=147 (P3_L0)
%endmacro
%macro TA_OP_Q6F32_S1_74 0
    S_F2F_F16_F32       R196, R196, CTRL_WR(0, 1) ; c=149 (P2_C0)
%endmacro
%macro TA_OP_Q6F32_S1_75 0
    S_PRMT_I            R193, R194, 0x5410, R195, CTRL_WAIT(48, 1) ; c=151 (P1_P)
%endmacro
%macro TA_OP_Q6F32_S1_76 0
    S_LOP3_3I           R200, R200, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=153 (P3_L1)
%endmacro
%macro TA_OP_Q6F32_S1_77 0
    S_FFMA_R            R199, R199, R206, R227, CTRL_ALU(1) ; c=155 (P3_M0)
%endmacro
%macro TA_OP_Q6F32_S1_78 0
    S_F2F_F16_F32       R197, R197, CTRL_WR(3, 1) ; c=157 (P2_C1)
%endmacro
%macro TA_OP_Q6F32_S1_79 0
    S_FFMA_R            R200, R200, R206, R227, CTRL_ALU(1) ; c=159 (P3_M1)
%endmacro
%macro TA_OP_Q6F32_S1_80 0
    S_LOP3_3I           R198, R198, 0x00060000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=161 (Q15_L0)
%endmacro
%macro TA_OP_Q6F32_S1_81 0
    S_IMAD_WIDE_U32_I   R224, R244, 4096, R224, CTRL_ALU(1) ; c=163 (W_ADV)
%endmacro
%macro TA_OP_Q6F32_S1_82 0
    S_F2F_F16_F32       R199, R199, CTRL_WR(4, 1) ; c=165 (P3_C0)
%endmacro
%macro TA_OP_Q6F32_S1_86 0
    S_F2F_F16_F32       R200, R200, CTRL_WR(5, 1) ; c=173 (P3_C1)
%endmacro
%macro TA_OP_Q6F32_S1_87 0
    S_PRMT_I            R194, R196, 0x5410, R197, CTRL_WAIT(9, 1) ; c=175 (P2_P)
%endmacro
%macro TA_OP_Q6F32_S1_88 0
    S_SHF_R_U32_I       R196, R201, 1, CTRL_ALU(1) ; c=177 (P4_S0)
%endmacro
%macro TA_OP_Q6F32_S1_89 0
    S_SHF_R_U32_I       R197, R201, 7, CTRL_ALU(1) ; c=179 (P4_S1)
%endmacro
%macro TA_OP_Q6F32_S1_90 0
    S_SHF_R_U32_I       R201, R201, 11, CTRL_ALU(1) ; c=181 (Q15_S1)
%endmacro
%macro TA_OP_Q6F32_S1_91 0
    S_LOP3_3I           R196, R196, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=183 (P4_L0)
%endmacro
%macro TA_OP_Q6F32_S1_92 0
    S_LOP3_3I           R198, R201, 0x00180000, R198, LOP3_AB_OR_C, CTRL_ALU(1) ; c=185 (Q15_L1)
%endmacro
%macro TA_OP_Q6F32_S1_93 0
    S_LOP3_3I           R197, R197, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=187 (P4_L1)
%endmacro
%macro TA_OP_Q6F32_S1_94 0
    S_PRMT_I            R195, R199, 0x5410, R200, CTRL_WAIT(48, 1) ; c=189 (P3_P)
%endmacro
%macro TA_OP_Q6F32_S1_95 0
    S_SHF_R_U32_2R      R199, RZ, 15, R202, CTRL_ALU(1) ; c=191 (P5_S0)
%endmacro
%macro TA_OP_Q6F32_S1_96 0
    S_SHF_R_U32_2R      R201, RZ, 21, R202, CTRL_ALU(1) ; c=193 (P5_S1)
%endmacro
%macro TA_OP_Q6F32_S1_97 0
    S_LOP3_3I           R199, R199, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=195 (P5_L0)
%endmacro
%macro TA_OP_Q6F32_S1_98 0
    S_LOP3_3I           R201, R201, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=197 (P5_L1)
%endmacro
%macro TA_OP_Q6F32_S1_99 0
    S_FFMA_R            R196, R196, R206, R227, CTRL_ALU(1) ; c=199 (P4_M0)
%endmacro
%macro TA_OP_Q6F32_S1_100 0
    S_FFMA_R            R199, R199, R206, R227, CTRL_ALU(1) ; c=201 (P5_M0)
%endmacro
%macro TA_OP_Q6F32_S1_101 0
    S_FFMA_R            R201, R201, R206, R227, CTRL_ALU(1) ; c=203 (P5_M1)
%endmacro
%macro TA_OP_Q6F32_S1_102 0
    S_F2F_F16_F32       R196, R196, CTRL_WR(0, 1) ; c=205 (P4_C0)
%endmacro
%macro TA_OP_Q6F32_S1_103 0
    S_FFMA_R            R197, R197, R206, R227, CTRL_ALU(1) ; c=207 (P4_M1)
%endmacro
%macro TA_OP_Q6F32_S1_104 0
    S_SHF_R_U32_2R      R200, RZ, 27, R202, CTRL_ALU(1) ; c=209 (P6_S0)
%endmacro
%macro TA_OP_Q6F32_S1_106 0
    S_F2F_F16_F32       R197, R197, CTRL_WR(3, 1) ; c=213 (P4_C1)
%endmacro
%macro TA_OP_Q6F32_S1_107 0
    S_LOP3_3I           R200, R200, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=215 (P6_L0)
%endmacro
%macro TA_OP_Q6F32_S1_110 0
    S_F2F_F16_F32       R199, R199, CTRL_WR(4, 1) ; c=221 (P5_C0)
%endmacro
%macro TA_OP_Q6F32_S1_111 0
    S_FFMA_R            R200, R200, R206, R227, CTRL_ALU(1) ; c=223 (P6_M0)
%endmacro
%macro TA_OP_Q6F32_S1_114 0
    S_F2F_F16_F32       R201, R201, CTRL_WR(5, 1) ; c=229 (P5_C1)
%endmacro
%macro TA_OP_Q6F32_S1_115 0
    S_PRMT_I            R196, R196, 0x5410, R197, CTRL_WAIT(9, 1) ; c=231 (P4_P)
%endmacro
%macro TA_OP_Q6F32_S1_118 0
    S_F2F_F16_F32       R200, R200, CTRL_WR(0, 1) ; c=237 (P6_C0)
%endmacro
%macro TA_OP_Q6F32_S1_122 0
    S_PRMT_I            R197, R199, 0x5410, R201, CTRL_WAIT(48, 1) ; c=245 (P5_P)
%endmacro
%macro TA_OP_Q6F32_S1_123 0
    S_SHF_R_U32_I       R199, R202, 1, CTRL_ALU(1) ; c=247 (P6_S1)
%endmacro
%macro TA_OP_Q6F32_S1_124 0
    S_SHF_R_U32_I       R201, R202, 7, CTRL_ALU(1) ; c=249 (P7_S0)
%endmacro
%macro TA_OP_Q6F32_S1_125 0
    S_LOP3_3I           R199, R199, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=251 (P6_L1)
%endmacro
%macro TA_OP_Q6F32_S1_126 0
    S_SHF_R_U32_I       R202, R202, 9, CTRL_ALU(1) ; c=253 (Q15_S2)
%endmacro
%macro TA_OP_Q6F32_S2_0 0
    S_FFMA_R            R199, R199, R206, R227, CTRL_ALU(1) ; c=257 (P6_M1)
%endmacro
%macro TA_OP_Q6F32_S2_1 0
    S_LOP3_3I           R201, R201, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=259 (P7_L0)
%endmacro
%macro TA_OP_Q6F32_S2_2 0
    S_LOP3_3I           R202, R202, 0x00600000, R198, LOP3_AB_OR_C, CTRL_ALU(1) ; c=261 (Q15_L2)
%endmacro
%macro TA_OP_Q6F32_S2_3 0
    S_F2F_F16_F32       R199, R199, CTRL_WR(2, 1) ; c=263 (P6_C1)
%endmacro
%macro TA_OP_Q6F32_S2_5 0
    S_FFMA_R            R201, R201, R206, R227, CTRL_ALU(1) ; c=267 (P7_M0)
%endmacro
%macro TA_OP_Q6F32_S2_6 0
    S_FFMA_R            R202, R202, R206, R227, CTRL_ALU(1) ; c=269 (P7_M1)
%endmacro
%macro TA_OP_Q6F32_S2_7 0
    S_STS_128           R232, 0x0000, R192, CTRL_RD(5, 1) ; c=271 (M0_STS0)
%endmacro
%macro TA_OP_Q6F32_S2_8 0
    S_F2F_F16_F32       R201, R201, CTRL_WR(4, 1) ; c=273 (P7_C0)
%endmacro
%macro TA_OP_Q6F32_S2_11 0
    S_PRMT_I            R198, R200, 0x5410, R199, CTRL_WAIT(5, 1) ; c=279 (P6_P)
%endmacro
%macro TA_OP_Q6F32_S2_13 0
    S_F2F_F16_F32       R202, R202, CTRL_WR(0, 1) ; c=283 (P7_C1)
%endmacro
%macro TA_OP_Q6F32_S2_21 0
    S_PRMT_I            R199, R201, 0x5410, R202, CTRL_WAIT(17, 1) ; c=299 (P7_P)
%endmacro
%macro TA_OP_Q6F32_S2_25 0
    S_STS_128           R233, 0x0000, R196, CTRL_RD(5, 1) ; c=307 (M0_STS1)
%endmacro
%macro TA_OP_Q6F32_S2_27 0
    S_FMUL_I            R206, R207, 0xbfc00000, CTRL_WAIT(32, 1) ; c=311 (FMUL1)
%endmacro
%macro TA_OP_Q6F32_S2_29 0
    S_SHF_R_U32_2R      R192, RZ, 15, R203, CTRL_ALU(1) ; c=315 (B0_S0)
%endmacro
%macro TA_OP_Q6F32_S2_30 0
    S_SHF_R_U32_2R      R193, RZ, 21, R203, CTRL_ALU(1) ; c=317 (B0_S1)
%endmacro
%macro TA_OP_Q6F32_S2_31 0
    S_SHF_R_U32_2R      R194, RZ, 27, R203, CTRL_ALU(1) ; c=319 (B0_S2)
%endmacro
%macro TA_OP_Q6F32_S2_32 0
    S_SHF_R_U32_I       R195, R203, 1, CTRL_ALU(1) ; c=321 (B0_S3)
%endmacro
%macro TA_OP_Q6F32_S2_33 0
    S_LOP3_3I           R192, R192, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=323 (B0_L0)
%endmacro
%macro TA_OP_Q6F32_S2_34 0
    S_LOP3_3I           R193, R193, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=325 (B0_L1)
%endmacro
%macro TA_OP_Q6F32_S2_35 0
    S_LOP3_3I           R194, R194, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=327 (B0_L2)
%endmacro
%macro TA_OP_Q6F32_S2_37 0
    S_LOP3_3I           R195, R195, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=331 (B0_L3)
%endmacro
%macro TA_OP_Q6F32_S2_38 0
    S_FFMA_R            R192, R192, R207, R206, CTRL_ALU(1) ; c=333 (B0_M0)
%endmacro
%macro TA_OP_Q6F32_S2_39 0
    S_FFMA_R            R193, R193, R207, R206, CTRL_ALU(1) ; c=335 (B0_M1)
%endmacro
%macro TA_OP_Q6F32_S2_40 0
    S_FFMA_R            R194, R194, R207, R206, CTRL_ALU(1) ; c=337 (B0_M2)
%endmacro
%macro TA_OP_Q6F32_S2_41 0
    S_F2F_F16_F32       R192, R192, CTRL_WR(0, 1) ; c=339 (B0_C0)
%endmacro
%macro TA_OP_Q6F32_S2_42 0
    S_FFMA_R            R195, R195, R207, R206, CTRL_ALU(1) ; c=341 (B0_M3)
%endmacro
%macro TA_OP_Q6F32_S2_43 0
    S_SHF_R_U32_I       R200, R203, 7, CTRL_ALU(1) ; c=343 (B1_S0)
%endmacro
%macro TA_OP_Q6F32_S2_45 0
    S_F2F_F16_F32       R193, R193, CTRL_WR(2, 1) ; c=347 (B0_C1)
%endmacro
%macro TA_OP_Q6F32_S2_46 0
    S_SHF_R_U32_2R      R201, RZ, 15, R204, CTRL_ALU(1) ; c=349 (B1_S1)
%endmacro
%macro TA_OP_Q6F32_S2_47 0
    S_SHF_R_U32_2R      R202, RZ, 21, R204, CTRL_ALU(1) ; c=351 (B1_S2)
%endmacro
%macro TA_OP_Q6F32_S2_48 0
    S_SHF_R_U32_2R      R196, RZ, 27, R204, CTRL_ALU(1) ; c=353 (B1_S3)
%endmacro
%macro TA_OP_Q6F32_S2_49 0
    S_F2F_F16_F32       R194, R194, CTRL_WR(4, 1) ; c=355 (B0_C2)
%endmacro
%macro TA_OP_Q6F32_S2_50 0
    S_LOP3_3I           R200, R200, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=357 (B1_L0)
%endmacro
%macro TA_OP_Q6F32_S2_51 0
    S_LOP3_3I           R201, R201, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=359 (B1_L1)
%endmacro
%macro TA_OP_Q6F32_S2_53 0
    S_F2F_F16_F32       R195, R195, CTRL_WR(5, 1) ; c=363 (B0_C3)
%endmacro
%macro TA_OP_Q6F32_S2_54 0
    S_PRMT_I            R192, R192, 0x5410, R193, CTRL_WAIT(5, 1) ; c=365 (B0_P0)
%endmacro
%macro TA_OP_Q6F32_S2_55 0
    S_LOP3_3I           R202, R202, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=367 (B1_L2)
%endmacro
%macro TA_OP_Q6F32_S2_57 0
    S_LOP3_3I           R196, R196, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=371 (B1_L3)
%endmacro
%macro TA_OP_Q6F32_S2_58 0
    S_SHF_R_U32_I       R227, R203, 13, CTRL_ALU(1) ; c=373 (MQ15_S0)
%endmacro
%macro TA_OP_Q6F32_S2_59 0
    S_FFMA_R            R200, R200, R207, R206, CTRL_ALU(1) ; c=375 (B1_M0)
%endmacro
%macro TA_OP_Q6F32_S2_60 0
    S_FFMA_R            R201, R201, R207, R206, CTRL_ALU(1) ; c=377 (B1_M1)
%endmacro
%macro TA_OP_Q6F32_S2_61 0
    S_PRMT_I            R193, R194, 0x5410, R195, CTRL_WAIT(48, 1) ; c=379 (B0_P1)
%endmacro
%macro TA_OP_Q6F32_S2_62 0
    S_F2F_F16_F32       R200, R200, CTRL_WR(0, 1) ; c=381 (B1_C0)
%endmacro
%macro TA_OP_Q6F32_S2_63 0
    S_FFMA_R            R202, R202, R207, R206, CTRL_ALU(1) ; c=383 (B1_M2)
%endmacro
%macro TA_OP_Q6F32_S2_64 0
    S_FFMA_R            R196, R196, R207, R206, CTRL_ALU(1) ; c=385 (B1_M3)
%endmacro
%macro TA_OP_Q6F32_S2_65 0
    S_LOP3_3I           R227, R227, 0x00060000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=387 (MQ15_L0)
%endmacro
%macro TA_OP_Q6F32_S2_66 0
    S_F2F_F16_F32       R201, R201, CTRL_WR(2, 1) ; c=389 (B1_C1)
%endmacro
%macro TA_OP_Q6F32_S2_67 0
    S_SHF_R_U32_I       R199, R204, 11, CTRL_ALU(1) ; c=391 (MQ15_S1)
%endmacro
%macro TA_OP_Q6F32_S2_69 0
    S_LOP3_3I           R227, R199, 0x00180000, R227, LOP3_AB_OR_C, CTRL_ALU(1) ; c=395 (MQ15_L1)
%endmacro
%macro TA_OP_Q6F32_S2_70 0
    S_F2F_F16_F32       R202, R202, CTRL_WR(4, 1) ; c=397 (B1_C2)
%endmacro
%macro TA_OP_Q6F32_S2_71 0
    S_SHF_R_U32_I       R197, R204, 1, CTRL_ALU(1) ; c=399 (B2_S0)
%endmacro
%macro TA_OP_Q6F32_S2_72 0
    S_SHF_R_U32_I       R198, R204, 7, CTRL_ALU(1) ; c=401 (B2_S1)
%endmacro
%macro TA_OP_Q6F32_S2_73 0
    S_SHF_R_U32_2R      R199, RZ, 15, R205, CTRL_ALU(1) ; c=403 (B2_S2)
%endmacro
%macro TA_OP_Q6F32_S2_74 0
    S_F2F_F16_F32       R196, R196, CTRL_WR(5, 1) ; c=405 (B1_C3)
%endmacro
%macro TA_OP_Q6F32_S2_75 0
    S_PRMT_I            R194, R200, 0x5410, R201, CTRL_WAIT(5, 1) ; c=407 (B1_P0)
%endmacro
%macro TA_OP_Q6F32_S2_76 0
    S_SHF_R_U32_2R      R203, RZ, 21, R205, CTRL_ALU(1) ; c=409 (B2_S3)
%endmacro
%macro TA_OP_Q6F32_S2_77 0
    S_LOP3_3I           R197, R197, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=411 (B2_L0)
%endmacro
%macro TA_OP_Q6F32_S2_78 0
    S_LOP3_3I           R198, R198, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=413 (B2_L1)
%endmacro
%macro TA_OP_Q6F32_S2_79 0
    S_LOP3_3I           R199, R199, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=415 (B2_L2)
%endmacro
%macro TA_OP_Q6F32_S2_80 0
    S_LOP3_3I           R203, R203, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=417 (B2_L3)
%endmacro
%macro TA_OP_Q6F32_S2_81 0
    S_FFMA_R            R197, R197, R207, R206, CTRL_ALU(1) ; c=419 (B2_M0)
%endmacro
%macro TA_OP_Q6F32_S2_82 0
    S_PRMT_I            R195, R202, 0x5410, R196, CTRL_WAIT(48, 1) ; c=421 (B1_P1)
%endmacro
%macro TA_OP_Q6F32_S2_83 0
    S_FFMA_R            R198, R198, R207, R206, CTRL_ALU(1) ; c=423 (B2_M1)
%endmacro
%macro TA_OP_Q6F32_S2_84 0
    S_F2F_F16_F32       R197, R197, CTRL_WR(0, 1) ; c=425 (B2_C0)
%endmacro
%macro TA_OP_Q6F32_S2_85 0
    S_FFMA_R            R199, R199, R207, R206, CTRL_ALU(1) ; c=427 (B2_M2)
%endmacro
%macro TA_OP_Q6F32_S2_86 0
    S_FFMA_R            R203, R203, R207, R206, CTRL_ALU(1) ; c=429 (B2_M3)
%endmacro
%macro TA_OP_Q6F32_S2_87 0
    S_SHF_R_U32_2R      R200, RZ, 27, R205, CTRL_ALU(1) ; c=431 (B3_S0)
%endmacro
%macro TA_OP_Q6F32_S2_88 0
    S_F2F_F16_F32       R198, R198, CTRL_WR(2, 1) ; c=433 (B2_C1)
%endmacro
%macro TA_OP_Q6F32_S2_89 0
    S_SHF_R_U32_I       R201, R205, 1, CTRL_ALU(1) ; c=435 (B3_S1)
%endmacro
%macro TA_OP_Q6F32_S2_90 0
    S_SHF_R_U32_I       R202, R205, 7, CTRL_ALU(1) ; c=437 (B3_S2)
%endmacro
%macro TA_OP_Q6F32_S2_91 0
    S_SHF_R_U32_I       R204, R205, 9, CTRL_ALU(1) ; c=439 (B3_S3)
%endmacro
%macro TA_OP_Q6F32_S2_92 0
    S_F2F_F16_F32       R199, R199, CTRL_WR(4, 1) ; c=441 (B2_C2)
%endmacro
%macro TA_OP_Q6F32_S2_93 0
    S_LOP3_3I           R200, R200, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=443 (B3_L0)
%endmacro
%macro TA_OP_Q6F32_S2_94 0
    S_LOP3_3I           R201, R201, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=445 (B3_L1)
%endmacro
%macro TA_OP_Q6F32_S2_95 0
    S_LOP3_3I           R202, R202, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=447 (B3_L2)
%endmacro
%macro TA_OP_Q6F32_S2_96 0
    S_F2F_F16_F32       R203, R203, CTRL_WR(5, 1) ; c=449 (B2_C3)
%endmacro
%macro TA_OP_Q6F32_S2_97 0
    S_PRMT_I            R196, R197, 0x5410, R198, CTRL_WAIT(5, 1) ; c=451 (B2_P0)
%endmacro
%macro TA_OP_Q6F32_S2_98 0
    S_LOP3_3I           R204, R204, 0x00600000, R227, LOP3_AB_OR_C, CTRL_ALU(1) ; c=453 (B3_L3)
%endmacro
%macro TA_OP_Q6F32_S2_99 0
    S_FFMA_R            R200, R200, R207, R206, CTRL_ALU(1) ; c=455 (B3_M0)
%endmacro
%macro TA_OP_Q6F32_S2_100 0
    S_FFMA_R            R201, R201, R207, R206, CTRL_ALU(1) ; c=457 (B3_M1)
%endmacro
%macro TA_OP_Q6F32_S2_101 0
    S_FFMA_R            R202, R202, R207, R206, CTRL_ALU(1) ; c=459 (B3_M2)
%endmacro
%macro TA_OP_Q6F32_S2_102 0
    S_F2F_F16_F32       R200, R200, CTRL_WR(0, 1) ; c=461 (B3_C0)
%endmacro
%macro TA_OP_Q6F32_S2_103 0
    S_FFMA_R            R204, R204, R207, R206, CTRL_ALU(1) ; c=463 (B3_M3)
%endmacro
%macro TA_OP_Q6F32_S2_104 0
    S_PRMT_I            R197, R199, 0x5410, R203, CTRL_WAIT(48, 1) ; c=465 (B2_P1)
%endmacro
%macro TA_OP_Q6F32_S2_106 0
    S_F2F_F16_F32       R201, R201, CTRL_WR(2, 1) ; c=469 (B3_C1)
%endmacro
%macro TA_OP_Q6F32_S2_110 0
    S_F2F_F16_F32       R202, R202, CTRL_WR(4, 1) ; c=477 (B3_C2)
%endmacro
%macro TA_OP_Q6F32_S2_114 0
    S_F2F_F16_F32       R204, R204, CTRL_WR(5, 1) ; c=485 (B3_C3)
%endmacro
%macro TA_OP_Q6F32_S2_115 0
    S_PRMT_I            R198, R200, 0x5410, R201, CTRL_WAIT(5, 1) ; c=487 (B3_P0)
%endmacro
%macro TA_OP_Q6F32_S2_122 0
    S_PRMT_I            R199, R202, 0x5410, R204, CTRL_WAIT(48, 1) ; c=501 (B3_P1)
%endmacro
%macro TA_OP_Q6F32_S2_123 0
    S_STS_128           R232, 0x1000, R192, CTRL_RD(5, 1) ; c=503 (M1_STS0)
%endmacro
%macro TA_OP_Q6F32_S2_126 0
    S_STS_128           R233, 0x1000, R196, CTRL_RD(5, 1) ; c=509 (M1_STS1)
%endmacro

; --- Verified ptxas-strict zero-hazard slot table: Q5F16 (67 ops) ---
%macro TA_OP_Q5F16_S1_64 0
    S_LOP3_3I           R192, R200, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_WAIT(1, 1) ; c=129 (M0_L0)
%endmacro
%macro TA_OP_Q5F16_S1_65 0
    S_SHF_R_U32_I       R193, R200, 5, CTRL_ALU(1) ; c=131 (M0_S1)
%endmacro
%macro TA_OP_Q5F16_S1_66 0
    S_SHF_R_U32_I       R194, R200, 10, CTRL_ALU(1) ; c=133 (M0_S2)
%endmacro
%macro TA_OP_Q5F16_S1_67 0
    S_SHF_R_U32_I       R196, R201, 5, CTRL_ALU(1) ; c=135 (M0_S4)
%endmacro
%macro TA_OP_Q5F16_S1_68 0
    S_SHF_R_U32_I       R197, R201, 10, CTRL_ALU(1) ; c=137 (M0_S5)
%endmacro
%macro TA_OP_Q5F16_S1_69 0
    S_SHF_R_U32_I       R199, R202, 5, CTRL_ALU(1) ; c=139 (M0_S7)
%endmacro
%macro TA_OP_Q5F16_S1_70 0
    S_LOP3_3I           R195, R201, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=141 (M0_L3)
%endmacro
%macro TA_OP_Q5F16_S1_71 0
    S_LOP3_3I           R193, R193, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=143 (M0_L1)
%endmacro
%macro TA_OP_Q5F16_S1_72 0
    S_LOP3_3I           R194, R194, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=145 (M0_L2)
%endmacro
%macro TA_OP_Q5F16_S1_73 0
    S_LOP3_3I           R198, R202, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=147 (M0_L6)
%endmacro
%macro TA_OP_Q5F16_S1_74 0
    S_LOP3_3I           R196, R196, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=149 (M0_L4)
%endmacro
%macro TA_OP_Q5F16_S1_75 0
    S_LOP3_3I           R197, R197, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=151 (M0_L5)
%endmacro
%macro TA_OP_Q5F16_S1_76 0
    S_LOP3_3I           R199, R199, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=153 (M0_L7)
%endmacro
%macro TA_OP_Q5F16_S1_77 0
    S_PRMT_I            R200, R206, 0x1010, RZ, CTRL_ALU(1) ; c=155 (M0_PR_SC)
%endmacro
%macro TA_OP_Q5F16_S1_78 0
    S_PRMT_I            R201, R206, 0x3232, RZ, CTRL_ALU(1) ; c=157 (M0_PR_MID)
%endmacro
%macro TA_OP_Q5F16_S1_79 0
    S_HADD2_R           R192, R192, R227, CTRL_ALU(1) ; c=159 (M0_HA0)
%endmacro
%macro TA_OP_Q5F16_S1_80 0
    S_HADD2_R           R193, R193, R227, CTRL_ALU(1) ; c=161 (M0_HA1)
%endmacro
%macro TA_OP_Q5F16_S1_81 0
    S_HADD2_R           R194, R194, R227, CTRL_ALU(1) ; c=163 (M0_HA2)
%endmacro
%macro TA_OP_Q5F16_S1_82 0
    S_HADD2_R           R195, R195, R227, CTRL_ALU(1) ; c=165 (M0_HA3)
%endmacro
%macro TA_OP_Q5F16_S1_83 0
    S_HADD2_R           R196, R196, R227, CTRL_ALU(1) ; c=167 (M0_HA4)
%endmacro
%macro TA_OP_Q5F16_S1_84 0
    S_HADD2_R           R197, R197, R227, CTRL_ALU(1) ; c=169 (M0_HA5)
%endmacro
%macro TA_OP_Q5F16_S1_85 0
    S_HADD2_R           R198, R198, R227, CTRL_ALU(1) ; c=171 (M0_HA6)
%endmacro
%macro TA_OP_Q5F16_S1_86 0
    S_HADD2_R           R199, R199, R227, CTRL_ALU(1) ; c=173 (M0_HA7)
%endmacro
%macro TA_OP_Q5F16_S1_87 0
    S_HFMA2_R           R192, R192, R200, R201, CTRL_ALU(1) ; c=175 (M0_HF0)
%endmacro
%macro TA_OP_Q5F16_S1_88 0
    S_HFMA2_R           R193, R193, R200, R201, CTRL_ALU(1) ; c=177 (M0_HF1)
%endmacro
%macro TA_OP_Q5F16_S1_89 0
    S_HFMA2_R           R194, R194, R200, R201, CTRL_ALU(1) ; c=179 (M0_HF2)
%endmacro
%macro TA_OP_Q5F16_S1_90 0
    S_HFMA2_R           R195, R195, R200, R201, CTRL_ALU(1) ; c=181 (M0_HF3)
%endmacro
%macro TA_OP_Q5F16_S1_91 0
    S_HFMA2_R           R196, R196, R200, R201, CTRL_ALU(1) ; c=183 (M0_HF4)
%endmacro
%macro TA_OP_Q5F16_S1_92 0
    S_HFMA2_R           R197, R197, R200, R201, CTRL_ALU(1) ; c=185 (M0_HF5)
%endmacro
%macro TA_OP_Q5F16_S1_93 0
    S_HFMA2_R           R198, R198, R200, R201, CTRL_ALU(1) ; c=187 (M0_HF6)
%endmacro
%macro TA_OP_Q5F16_S1_94 0
    S_HFMA2_R           R199, R199, R200, R201, CTRL_ALU(1) ; c=189 (M0_HF7)
%endmacro
%macro TA_OP_Q5F16_S1_95 0
    S_STS_128           R232, 0x0000, R192, CTRL_RD(5, 1) ; c=191 (M0_STS0)
%endmacro
%macro TA_OP_Q5F16_S1_96 0
    S_IMAD_WIDE_U32_I   R224, R244, 4096, R224, CTRL_ALU(1) ; c=193 (W_ADV)
%endmacro
%macro TA_OP_Q5F16_S1_98 0
    S_STS_128           R233, 0x0000, R196, CTRL_RD(5, 1) ; c=197 (M0_STS1)
%endmacro
%macro TA_OP_Q5F16_S2_64 0
    S_LOP3_3I           R192, R203, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_WAIT(32, 1) ; c=385 (M1_L0)
%endmacro
%macro TA_OP_Q5F16_S2_65 0
    S_SHF_R_U32_I       R193, R203, 5, CTRL_ALU(1) ; c=387 (M1_S1)
%endmacro
%macro TA_OP_Q5F16_S2_66 0
    S_SHF_R_U32_I       R194, R203, 10, CTRL_ALU(1) ; c=389 (M1_S2)
%endmacro
%macro TA_OP_Q5F16_S2_67 0
    S_SHF_R_U32_I       R196, R204, 5, CTRL_ALU(1) ; c=391 (M1_S4)
%endmacro
%macro TA_OP_Q5F16_S2_68 0
    S_SHF_R_U32_I       R197, R204, 10, CTRL_ALU(1) ; c=393 (M1_S5)
%endmacro
%macro TA_OP_Q5F16_S2_69 0
    S_SHF_R_U32_I       R199, R205, 5, CTRL_ALU(1) ; c=395 (M1_S7)
%endmacro
%macro TA_OP_Q5F16_S2_70 0
    S_LOP3_3I           R195, R204, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=397 (M1_L3)
%endmacro
%macro TA_OP_Q5F16_S2_71 0
    S_LOP3_3I           R193, R193, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=399 (M1_L1)
%endmacro
%macro TA_OP_Q5F16_S2_72 0
    S_LOP3_3I           R194, R194, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=401 (M1_L2)
%endmacro
%macro TA_OP_Q5F16_S2_73 0
    S_LOP3_3I           R198, R205, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=403 (M1_L6)
%endmacro
%macro TA_OP_Q5F16_S2_74 0
    S_LOP3_3I           R196, R196, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=405 (M1_L4)
%endmacro
%macro TA_OP_Q5F16_S2_75 0
    S_LOP3_3I           R197, R197, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=407 (M1_L5)
%endmacro
%macro TA_OP_Q5F16_S2_76 0
    S_LOP3_3I           R199, R199, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1) ; c=409 (M1_L7)
%endmacro
%macro TA_OP_Q5F16_S2_77 0
    S_PRMT_I            R200, R207, 0x1010, RZ, CTRL_ALU(1) ; c=411 (M1_PR_SC)
%endmacro
%macro TA_OP_Q5F16_S2_78 0
    S_PRMT_I            R201, R207, 0x3232, RZ, CTRL_ALU(1) ; c=413 (M1_PR_MID)
%endmacro
%macro TA_OP_Q5F16_S2_79 0
    S_HADD2_R           R192, R192, R227, CTRL_ALU(1) ; c=415 (M1_HA0)
%endmacro
%macro TA_OP_Q5F16_S2_80 0
    S_HADD2_R           R193, R193, R227, CTRL_ALU(1) ; c=417 (M1_HA1)
%endmacro
%macro TA_OP_Q5F16_S2_81 0
    S_HADD2_R           R194, R194, R227, CTRL_ALU(1) ; c=419 (M1_HA2)
%endmacro
%macro TA_OP_Q5F16_S2_82 0
    S_HADD2_R           R195, R195, R227, CTRL_ALU(1) ; c=421 (M1_HA3)
%endmacro
%macro TA_OP_Q5F16_S2_83 0
    S_HADD2_R           R196, R196, R227, CTRL_ALU(1) ; c=423 (M1_HA4)
%endmacro
%macro TA_OP_Q5F16_S2_84 0
    S_HADD2_R           R197, R197, R227, CTRL_ALU(1) ; c=425 (M1_HA5)
%endmacro
%macro TA_OP_Q5F16_S2_85 0
    S_HADD2_R           R198, R198, R227, CTRL_ALU(1) ; c=427 (M1_HA6)
%endmacro
%macro TA_OP_Q5F16_S2_86 0
    S_HADD2_R           R199, R199, R227, CTRL_ALU(1) ; c=429 (M1_HA7)
%endmacro
%macro TA_OP_Q5F16_S2_87 0
    S_HFMA2_R           R192, R192, R200, R201, CTRL_ALU(1) ; c=431 (M1_HF0)
%endmacro
%macro TA_OP_Q5F16_S2_88 0
    S_HFMA2_R           R193, R193, R200, R201, CTRL_ALU(1) ; c=433 (M1_HF1)
%endmacro
%macro TA_OP_Q5F16_S2_89 0
    S_HFMA2_R           R194, R194, R200, R201, CTRL_ALU(1) ; c=435 (M1_HF2)
%endmacro
%macro TA_OP_Q5F16_S2_90 0
    S_HFMA2_R           R195, R195, R200, R201, CTRL_ALU(1) ; c=437 (M1_HF3)
%endmacro
%macro TA_OP_Q5F16_S2_91 0
    S_HFMA2_R           R196, R196, R200, R201, CTRL_ALU(1) ; c=439 (M1_HF4)
%endmacro
%macro TA_OP_Q5F16_S2_92 0
    S_HFMA2_R           R197, R197, R200, R201, CTRL_ALU(1) ; c=441 (M1_HF5)
%endmacro
%macro TA_OP_Q5F16_S2_93 0
    S_HFMA2_R           R198, R198, R200, R201, CTRL_ALU(1) ; c=443 (M1_HF6)
%endmacro
%macro TA_OP_Q5F16_S2_94 0
    S_HFMA2_R           R199, R199, R200, R201, CTRL_ALU(1) ; c=445 (M1_HF7)
%endmacro
%macro TA_OP_Q5F16_S2_95 0
    S_STS_128           R232, 0x1000, R192, CTRL_RD(5, 1) ; c=447 (M1_STS0)
%endmacro
%macro TA_OP_Q5F16_S2_98 0
    S_STS_128           R233, 0x1000, R196, CTRL_RD(5, 1) ; c=453 (M1_STS1)
%endmacro


; ============================================================================
; SECTION 2: DEDICATED NON-INTERLEAVED STAGE-0 PROLOGUES
;   Full explicit CTRL_ALU(6)/CTRL_ALU(9) RAW stalls + explicit bar 5 wait
;   between Row m0 STS.128 and Row m1 unpack into R192..R199!
; ============================================================================

; Helper: non-interleaved 4-weight FP32 FFMA + F2F + PRMT -> 2 half2 regs
; args: f0, f1, f2, f3, sc_reg, bias_reg, out_p0, out_p1
%macro TA_P0_FFMA4_PACK 8
    S_FFMA_R            %1, %1, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %2, %2, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %3, %3, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %4, %4, %5, %6, CTRL_ALU(6)
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %7, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %8, %3, 0x5410, %4, CTRL_WAIT(12, 8)
%endmacro

; Helper: non-interleaved Q5_K_4K_F32 row unpack (Wa,Wb,Wc, sc, bias -> R192..R199)
; args: wa, wb, wc, sc_reg, bias_reg, s0, s1, s2, s3 (4 temp regs for B3)
%macro TA_P0_UNPACK_Q5F32_ROW 9
    ; Batch 0 (q0..q3 from Wa -> R192..R195 -> p0=R192, p1=R193)
    S_SHF_R_U32_2R      R192, RZ, 14, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R193, RZ, 19, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R194, RZ, 24, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R195, RZ, 29, %1, CTRL_ALU(6)
    S_LOP3_3I           R192, R192, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R193, R193, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R194, R194, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R195, R195, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(6)
    TA_P0_FFMA4_PACK    R192, R193, R194, R195, %4, %5, R192, R193
    ; Batch 1 (q4,q5 from Wa, q6,q7 from Wb -> R194..R197 -> p2=R194, p3=R195)
    S_SHF_R_U32_I       R194, %1, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R195, %1, 7,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R196, RZ, 14, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R197, RZ, 19, %2, CTRL_ALU(6)
    S_LOP3_3I           R194, R194, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R195, R195, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R196, R196, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R197, R197, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(6)
    TA_P0_FFMA4_PACK    R194, R195, R196, R197, %4, %5, R194, R195
    ; Batch 2 (q8..q11 from Wb -> R196, R197, R199, %6 -> p4=R196, p5=R197)
    S_SHF_R_U32_2R      R196, RZ, 24, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R197, RZ, 29, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R199, %2, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       %6,   %2, 7,  CTRL_ALU(6)
    S_LOP3_3I           R196, R196, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R197, R197, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R199, R199, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %6,   %6,   0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(6)
    TA_P0_FFMA4_PACK    R196, R197, R199, %6, %4, %5, R196, R197
    ; Batch 3 (q12..q15 from Wc -> %6, %7, %8, %9 -> p6=R198, p7=R199)
    S_SHF_R_U32_2R      %6, RZ, 17, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      %7, RZ, 22, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      %8, RZ, 27, %3, CTRL_ALU(6)
    S_LOP3_3I           %6, %6, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %7, %7, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %8, %8, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %9, %3, 0x007c0000, R226, LOP3_AB_OR_C, CTRL_ALU(6)
    TA_P0_FFMA4_PACK    %6, %7, %8, %9, %4, %5, R198, R199
%endmacro

; Helper: non-interleaved Q6_K_4K_F32 row unpack (Wa,Wb,Wc, sc -> R192..R199)
; args: wa, wb, wc, sc_reg, q15_reg, t0, t1, t2, t3, bias_reg
%macro TA_P0_UNPACK_Q6F32_ROW 10
    S_FMUL_I            %10, %4, 0xbfc00000, CTRL_ALU(6)
    S_SHF_R_U32_2R      R192, RZ, 15, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R193, RZ, 21, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R194, RZ, 27, %1, CTRL_ALU(1)
    S_SHF_R_U32_I       R195, %1, 1,  CTRL_ALU(6)
    S_LOP3_3I           R192, R192, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R193, R193, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R194, R194, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R195, R195, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(6)
    TA_P0_FFMA4_PACK    R192, R193, R194, R195, %4, %10, R192, R193
    S_SHF_R_U32_I       R194, %1, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       %5,   %1, 13, CTRL_ALU(1)
    S_SHF_R_U32_2R      R195, RZ, 15, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R196, RZ, 21, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R197, RZ, 27, %2, CTRL_ALU(6)
    S_LOP3_3I           R194, R194, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %5,   %5,   0x00060000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R195, R195, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R196, R196, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R197, R197, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(6)
    TA_P0_FFMA4_PACK    R194, R195, R196, R197, %4, %10, R194, R195
    S_SHF_R_U32_I       R196, %2, 1,  CTRL_ALU(1)
    S_SHF_R_U32_I       R197, %2, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       %6,   %2, 11, CTRL_ALU(1)
    S_SHF_R_U32_2R      R199, RZ, 15, %3, CTRL_ALU(6)
    S_LOP3_3I           %5,   %6, 0x00180000, %5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_2R      %6,   RZ, 21, %3, CTRL_ALU(1)
    S_LOP3_3I           R196, R196, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R197, R197, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R199, R199, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           %6,   %6,   0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(6)
    TA_P0_FFMA4_PACK    R196, R197, R199, %6, %4, %10, R196, R197
    S_SHF_R_U32_2R      %6, RZ, 27, %3, CTRL_ALU(1)
    S_SHF_R_U32_I       %7, %3, 1,  CTRL_ALU(1)
    S_SHF_R_U32_I       %8, %3, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       %9, %3, 9,  CTRL_ALU(6)
    S_LOP3_3I           %6, %6, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %7, %7, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %8, %8, 0x007e0000, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %9, %9, 0x00600000, %5,   LOP3_AB_OR_C, CTRL_ALU(6)
    TA_P0_FFMA4_PACK    %6, %7, %8, %9, %4, %10, R198, R199
%endmacro

; Helper: non-interleaved Q5_K_4K_F16 (Method A) row unpack (Wa,Wb,Wc, ScMid -> R192..R199)
%macro TA_P0_UNPACK_Q5F16_ROW 4
    S_LOP3_3I           R192, %1, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_I       R193, %1, 5,  CTRL_ALU(1)
    S_SHF_R_U32_I       R194, %1, 10, CTRL_ALU(1)
    S_LOP3_3I           R195, %2, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_I       R196, %2, 5,  CTRL_ALU(1)
    S_SHF_R_U32_I       R197, %2, 10, CTRL_ALU(1)
    S_LOP3_3I           R198, %3, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_I       R199, %3, 5,  CTRL_ALU(6)
    S_LOP3_3I           R193, R193, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R194, R194, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R196, R196, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R197, R197, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R199, R199, 0x001f001f, R226, LOP3_AB_OR_C, CTRL_ALU(1)
    S_PRMT_I            R200, %4, 0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            R201, %4, 0x3232, RZ, CTRL_ALU(6)
    %assign _k 0
    %rep 7
        S_HADD2_R       (192+_k), (192+_k), R227, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep
    S_HADD2_R           R199, R199, R227, CTRL_ALU(9)
    %assign _k 0
    %rep 7
        S_HFMA2_R       (192+_k), (192+_k), R200, R201, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep
    S_HFMA2_R           R199, R199, R200, R201, CTRL_ALU(8)
%endmacro

%macro TA_PROLOGUE_STAGE0 1
    S_LDG_E_128_NC      R200, R224, 0,  CTRL_WR(0, 1)
    S_LDG_E_128_NC      R204, R224, 16, CTRL_WR(0, 1)
    S_LDG_E_128_NC      R208, R228, 0,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128_NC      R212, R228, 16, CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128_NC      R216, R230, 0,  CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128_NC      R220, R230, 16, CTRL_WR(1, 2), PRED_P2

    S_IMAD_WIDE_U32_I   R224, R244, 4096, R224, CTRL_WAIT(3, 1)
    S_IMAD_WIDE_U32_I   R228, R244, 64,   R228, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R230, R244, 64,   R230, CTRL_ALU(1)

    S_BRA               %%p0_noz, PRED_P6, CTRL_ALU(5)
    S_MOV_I             R208, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R209, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R210, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R211, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R212, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R213, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R214, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R215, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R216, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R217, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R218, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R219, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R220, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R221, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R222, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R223, 0, CTRL_ALU(6), PRED_NP2
%%p0_noz:
    S_STS_128           R232, 0x2000, R208, CTRL_RD(5, 1)
    S_STS_128           R233, 0x2000, R212, CTRL_RD(5, 1)
    S_STS_128           R232, 0x3000, R216, CTRL_RD(5, 1)
    S_STS_128           R233, 0x3000, R220, CTRL_RD(5, 2)

%if %1 == 0
    S_SHFL_BFLY         R198, R206, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R199, R207, 1, CTRL_WR(3, 2)
    S_SEL_R             R227, R206, R198, P5, CTRL_WAIT(9, 1)
    S_SEL_R             R206, R198, R206, P5, CTRL_ALU(6)
    S_SEL_R             R198, R207, R199, P5, CTRL_ALU(1)
    S_SEL_R             R207, R199, R207, P5, CTRL_ALU(6)
    TA_P0_UNPACK_Q5F32_ROW R200, R201, R202, R227, R198, R200, R201, R199, R202
    S_STS_128           R232, 0x0000, R192, CTRL_RD(5, 1)
    S_STS_128           R233, 0x0000, R196, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    TA_P0_UNPACK_Q5F32_ROW R203, R204, R205, R206, R207, R200, R201, R202, R227
%elif %1 == 1
    TA_P0_UNPACK_Q6F32_ROW R200, R201, R202, R206, R198, R200, R201, R199, R202, R227
    S_STS_128           R232, 0x0000, R192, CTRL_RD(5, 1)
    S_STS_128           R233, 0x0000, R196, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    TA_P0_UNPACK_Q6F32_ROW R203, R204, R205, R207, R227, R200, R201, R202, R203, R206
%else
    TA_P0_UNPACK_Q5F16_ROW R200, R201, R202, R206
    S_STS_128           R232, 0x0000, R192, CTRL_RD(5, 1)
    S_STS_128           R233, 0x0000, R196, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    TA_P0_UNPACK_Q5F16_ROW R203, R204, R205, R207
%endif

    S_STS_128           R232, 0x1000, R192, CTRL_RD(5, 1)
    S_STS_128           R233, 0x1000, R196, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_LOP3_I            R232, R232, 0x4000, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R233, R233, 0x4000, LOP3_XOR, CTRL_ALU(1)

    S_LDS_128           R128, R234, 0x0000, CTRL_WR(2, 1)
    S_LDS_128           R132, R234, 0x0400, CTRL_WR(2, 1)
    S_LDS_128           R136, R234, 0x0800, CTRL_WR(2, 1)
    S_LDS_128           R140, R234, 0x0C00, CTRL_WR(2, 1)
    S_LDS_128           R144, R238, 0x0000, CTRL_WR(2, 1)
    S_LDS_128           R148, R238, 0x0400, CTRL_WR(2, 1)
    S_LDS_128           R152, R238, 0x0800, CTRL_WR(2, 1)
    S_LDS_128           R156, R238, 0x0C00, CTRL_WR(2, 2)
%endmacro

; ============================================================================
; SECTION 3: ZERO-CONTENTION INTERLEAVED K8 SLICE & BK=32 STAGE MACROS
; ============================================================================

; Helper: emit one HMMA 4-step subtile with optional interleaved aux ops in
;   slots (4*s+0 .. 4*s+3), preserving exact 2c HMMA cadence & CTRL_REUSE!
; args: acc, ax, bw, c0_wait_or_alu, c3_ctrl, fmt_tag, slice_id (0,1,2), subtile_idx (0..31),
;       lds_kind (0=none, 1=LDS, 2=W_LDG_PAIR, 3=X_LDG_P0_PAIR, 4=X_LDG_P2_PAIR),
;       lds_dst, lds_addr, lds_off, lds_ctrl
%macro TA_HMMA4_SUB 13
    %assign _sl0 ((%8) * 4 + 0)
    %assign _sl1 ((%8) * 4 + 1)
    %assign _sl2 ((%8) * 4 + 2)
    %assign _sl3 ((%8) * 4 + 3)

    ; --- STEP 0 (+ optional slot 0 op) ---
    %if (%9) != 0
        S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), (((%4) & ~0x00001e0000000000) | (1 << 41) | CTRL_REUSE_AB)
        %if (%9) == 1
            S_LDS_128       %10, %11, %12, %13
        %elif (%9) == 2
            S_LDG_E_128_NC  R200, R224, 0,  CTRL_WR(0, 1)
        %elif (%9) == 3
            S_LDG_E_128_NC  R208, R228, 0,  CTRL_WR(1, 1), PRED_P0
        %elif (%9) == 4
            S_LDG_E_128_NC  R216, R230, 0,  CTRL_WR(1, 1), PRED_P2
        %endif
    %elifmacro TA_OP_%6_S%7_%[_sl0] 0
        S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), (((%4) & ~0x00001e0000000000) | (1 << 41) | CTRL_REUSE_AB)
        TA_OP_%6_S%7_%[_sl0]
    %else
        S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    %endif

    ; --- STEP 1 (+ optional slot 1 op) ---
    %ifmacro TA_OP_%6_S%7_%[_sl1] 0
        S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(1) | CTRL_REUSE_AB)
        TA_OP_%6_S%7_%[_sl1]
    %else
        S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    %endif

    ; --- STEP 2 (+ optional slot 2 op) ---
    %if (%9) == 2
        S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(1) | CTRL_REUSE_AB)
        S_LDG_E_128_NC      R204, R224, 16, CTRL_WR(0, 1)
    %elif (%9) == 3
        S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(1) | CTRL_REUSE_AB)
        S_LDG_E_128_NC      R212, R228, 16, CTRL_WR(1, 1), PRED_P0
    %elif (%9) == 4
        S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(1) | CTRL_REUSE_AB)
        S_LDG_E_128_NC      R220, R230, 16, CTRL_WR(1, 1), PRED_P2
    %elifmacro TA_OP_%6_S%7_%[_sl2] 0
        S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(1) | CTRL_REUSE_AB)
        TA_OP_%6_S%7_%[_sl2]
    %else
        S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    %endif

    ; --- STEP 3 (+ optional slot 3 op) ---
    %ifmacro TA_OP_%6_S%7_%[_sl3] 0
        S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (((%5) & ~0x00001e0000000000) | (1 << 41))
        TA_OP_%6_S%7_%[_sl3]
    %else
        S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
    %endif
%endmacro

%macro TA_SLICE_K8 10
    %assign _ki 0
    %rep 2
        %assign _x0 (%1 +  0 + 2*_ki)
        %assign _x1 (%1 +  4 + 2*_ki)
        %assign _x2 (%1 +  8 + 2*_ki)
        %assign _x3 (%1 + 12 + 2*_ki)
        %assign _w0 (%2 +  0 + 2*_ki)
        %assign _w1 (%2 +  4 + 2*_ki)
        %assign _w2 (%2 +  8 + 2*_ki)
        %assign _w3 (%2 + 12 + 2*_ki)
        %assign _sb (_ki * 16)

        ; Subtile 0: (0,0) acc=0
        %if _ki == 0
            %if %10 == 0
                TA_HMMA4_SUB 0, _x0, _w0, CTRL_WAIT(%3, 2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+0), 2, 0, 0, 0, 0
            %elif %10 == 1
                TA_HMMA4_SUB 0, _x0, _w0, CTRL_WAIT(%3, 2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+0), 3, 0, 0, 0, 0
            %else
                TA_HMMA4_SUB 0, _x0, _w0, CTRL_WAIT(%3, 2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+0), 0, 0, 0, 0, 0
            %endif
        %else
            TA_HMMA4_SUB 0, _x0, _w0, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+0), 0, 0, 0, 0, 0
        %endif

        ; Subtile 1: (0,1) acc=8
        %if _ki == 0
            TA_HMMA4_SUB 8, _x0, _w1, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+1), 1, (%4+0), %6, 0x000, CTRL_WR_WAIT(%8, 16, 1)
        %else
            TA_HMMA4_SUB 8, _x0, _w1, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+1), 0, 0, 0, 0, 0
        %endif

        ; Subtile 2: (0,2) acc=16
        %if _ki == 0 && %10 == 1
            TA_HMMA4_SUB 16, _x0, _w2, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+2), 4, 0, 0, 0, 0
        %else
            TA_HMMA4_SUB 16, _x0, _w2, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+2), 0, 0, 0, 0, 0
        %endif

        ; Subtile 3: (0,3) acc=24
        %if _ki == 0
            TA_HMMA4_SUB 24, _x0, _w3, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_B), %9, %10, (_sb+3), 1, (%4+4), %6, 0x400, CTRL_WR(%8, 1)
        %else
            TA_HMMA4_SUB 24, _x0, _w3, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_B), %9, %10, (_sb+3), 0, 0, 0, 0, 0
        %endif

        ; Subtile 4: (1,3) acc=56
        TA_HMMA4_SUB 56, _x1, _w3, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+4), 0, 0, 0, 0, 0

        ; Subtile 5: (1,2) acc=48
        %if _ki == 0
            TA_HMMA4_SUB 48, _x1, _w2, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+5), 1, (%4+8), %6, 0x800, CTRL_WR(%8, 1)
        %else
            TA_HMMA4_SUB 48, _x1, _w2, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+5), 0, 0, 0, 0, 0
        %endif

        ; Subtile 6: (1,1) acc=40
        TA_HMMA4_SUB 40, _x1, _w1, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+6), 0, 0, 0, 0, 0

        ; Subtile 7: (1,0) acc=32
        %if _ki == 0
            TA_HMMA4_SUB 32, _x1, _w0, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_B), %9, %10, (_sb+7), 1, (%4+12), %6, 0xC00, CTRL_WR(%8, 1)
        %else
            TA_HMMA4_SUB 32, _x1, _w0, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_B), %9, %10, (_sb+7), 0, 0, 0, 0, 0
        %endif

        ; Subtile 8: (2,0) acc=64
        TA_HMMA4_SUB 64, _x2, _w0, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+8), 0, 0, 0, 0, 0

        ; Subtile 9: (2,1) acc=72
        %if _ki == 0
            TA_HMMA4_SUB 72, _x2, _w1, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+9), 1, (%5+0), %7, 0x000, CTRL_WR(%8, 1)
        %else
            TA_HMMA4_SUB 72, _x2, _w1, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+9), 0, 0, 0, 0, 0
        %endif

        ; Subtile 10: (2,2) acc=80
        TA_HMMA4_SUB 80, _x2, _w2, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+10), 0, 0, 0, 0, 0

        ; Subtile 11: (2,3) acc=88
        %if _ki == 0
            TA_HMMA4_SUB 88, _x2, _w3, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_B), %9, %10, (_sb+11), 1, (%5+4), %7, 0x400, CTRL_WR(%8, 1)
        %else
            TA_HMMA4_SUB 88, _x2, _w3, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_B), %9, %10, (_sb+11), 0, 0, 0, 0, 0
        %endif

        ; Subtile 12: (3,3) acc=120
        TA_HMMA4_SUB 120, _x3, _w3, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+12), 0, 0, 0, 0, 0

        ; Subtile 13: (3,2) acc=112
        %if _ki == 0
            TA_HMMA4_SUB 112, _x3, _w2, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+13), 1, (%5+8), %7, 0x800, CTRL_WR(%8, 1)
        %else
            TA_HMMA4_SUB 112, _x3, _w2, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+13), 0, 0, 0, 0, 0
        %endif

        ; Subtile 14: (3,1) acc=104
        %if _ki == 0
            TA_HMMA4_SUB 104, _x3, _w1, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+14), 1, (%5+12), %7, 0xC00, CTRL_WR(%8, 1)
        %else
            TA_HMMA4_SUB 104, _x3, _w1, CTRL_ALU(2), (CTRL_ALU(2)|CTRL_REUSE_A), %9, %10, (_sb+14), 0, 0, 0, 0, 0
        %endif

        ; Subtile 15: (3,0) acc=96
        %if _ki == 1
            TA_HMMA4_SUB 96, _x3, _w0, CTRL_ALU(2), CTRL_RD(4, 2), %9, %10, (_sb+15), 0, 0, 0, 0, 0
        %else
            TA_HMMA4_SUB 96, _x3, _w0, CTRL_ALU(2), CTRL_ALU(2), %9, %10, (_sb+15), 0, 0, 0, 0, 0
        %endif
        %assign _ki (_ki + 1)
    %endrep
%endmacro

%macro TA_BK32_STAGE_MAIN 3
    TA_SLICE_K8 128, 144, 4, 160, 176, R235, R239, 3, %1, 0
    TA_SLICE_K8 160, 176, 8, 128, 144, R236, R240, 2, %1, 1
    TA_SLICE_K8 128, 144, 4, 160, 176, R237, R241, 3, %1, 2
    S_BRA       %2, PRED_NP6, CTRL_ALU(5)
%3:
    Q5_SLICE_K8 160, 176, 8, 0, 0, 128, 144, R234, R238, 2, 4
%endmacro

%macro TA_EMIT_OOL_ZERO_X 2
%1:
    S_NOP               CTRL_WAIT(2, 1)
    S_MOV_I             R208, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R209, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R210, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R211, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R212, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R213, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R214, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R215, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R216, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R217, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R218, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R219, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R220, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R221, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R222, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R223, 0, CTRL_ALU(6), PRED_NP2
    S_BRA               %2, PRED_PT, CTRL_ALU(5)
%endmacro

; ============================================================================
; SECTION 4: FUSED 128x128_4w GEMM KERNEL GENERATOR
;   100% ABI-compatible with k_gemm_f16_128x128_4w_sm70!
;   grid = (ceil(B/128), M/128, 1) with swizzle_xy=1, block=128, regs=255, smem=0x8000
; ============================================================================
; args: sym_name, fmt_tag (Q5F32 / Q6F32), fmt_id (0 / 1)
%macro TA_DEFINE_GEMM_4W 3
align 256
%1:
    S_S2R               R128, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R129, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R130, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R131, SR_LANEID,  CTRL_WR(3, 1)

    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_C0            R132, 0x178, CTRL_ALU(1)
    S_MOV_C0            R133, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R143, 0x184, CTRL_ALU(1)
    S_MOV_C0            R140, 0x194, CTRL_ALU(6)
    S_LDG_E             R134, R132, 16, CTRL_WR(4, 1)
    S_MOV_I             R244, 1, CTRL_ALU(1)
    S_MOV_I             R226, F32_ONE, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R140, 0, CTRL_YLD(13)

    S_MOV_R             R140, R129, CTRL_WAIT(15, 6)
    S_SEL_R             R129, R130, R140, P1, CTRL_ALU(1)
    S_SEL_R             R130, R140, R130, P1, CTRL_ALU(6)

    S_SHF_R_U32_I       R141, R128, 1, CTRL_ALU(1)
    S_LOP3_I            R142, R128, 1, LOP3_AND, CTRL_ALU(6)
%if %3 == 0
    S_ISETP_U32_I       CMP_EQ, P5, R142, 0, CTRL_ALU(1)
%endif

    S_IMAD_I            R146, R130, 128, R141, CTRL_ALU(6)
    S_IADD3_I           R148, R146, 64, RZ, CTRL_ALU(6)

    S_IADD3_I           R149, R130, 1, RZ, CTRL_ALU(6)
    S_SHL_I             R149, R149, 7, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R146, R134, CTRL_WAIT(16, 1)
    S_ISETP_U32_R       CMP_LT, P2, R148, R134, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R149, R134, CTRL_YLD(13)

    ; Single 64-bit W_4K tile pointer: W_4k_va + (bm * (K>>5)) * 4096 + tid * 32
    S_MOV_C0            R224, 0x168, CTRL_ALU(1)
    S_MOV_C0            R225, 0x16c, CTRL_ALU(1)
    S_SHF_R_U32_I       R149, R143, 5, CTRL_ALU(6)
    S_IMAD_R            R149, R129, R149, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R224, R149, 4096, R224, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R224, R128, 32,   R224, CTRL_ALU(1)

    ; X pointers
    S_MOV_C0            R228, 0x170, CTRL_ALU(1)
    S_MOV_C0            R229, 0x174, CTRL_ALU(1)
    S_SHL_I             R149, R142, 4, CTRL_ALU(6)
    S_IMAD_R            R150, R146, R143, R149, CTRL_ALU(1)
    S_IMAD_R            R151, R148, R143, R149, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R230, R151, 2, R228, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R228, R150, 2, R228, CTRL_ALU(1)

    ; 0-way bank-conflict swizzle (R232..R241)
    S_SHF_R_U32_I       R152, R141, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R154, R141, 2, CTRL_ALU(1)
    S_SHL_I             R153, R142, 1, CTRL_ALU(6)
    S_LOP3_I            R154, R154, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R152, R152, R154, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R152, R152, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R152, R153, R152, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R152, R152, 4, CTRL_ALU(6)
    S_IMAD_I            R232, R141, 64, R152, CTRL_ALU(6)
    S_LOP3_I            R233, R232, 16, LOP3_XOR, CTRL_ALU(1)

    S_SHF_R_U32_I       R154, R128, 5, CTRL_ALU(6)
    S_LOP3_I            R155, R154, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R156, R154, 1, CTRL_ALU(6)

    S_LOP3_I            R157, R131, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R158, R131, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R159, R131, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R160, R131, 4, CTRL_ALU(6)
    S_LOP3_I            R158, R158, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R159, R159, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R160, R160, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R161, R160, 4, R157, CTRL_ALU(1)
    S_IMAD_I            R162, R160, 4, R157, CTRL_ALU(6)
    S_IMAD_I            R161, R158, 8, R161, CTRL_ALU(1)
    S_IMAD_I            R162, R159, 8, R162, CTRL_ALU(6)

    S_SHF_R_U32_I       R163, R161, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R164, R161, 2, CTRL_ALU(6)
    S_LOP3_I            R164, R164, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R163, R163, R164, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R163, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R163, R163, 4, CTRL_ALU(6)
    S_IMAD_I            R163, R161, 64, R163, CTRL_ALU(6)
    S_IMAD_I            R234, R156, 0x1000, R163, CTRL_ALU(6)
    S_IADD3_I           R234, R234, 0x2000, RZ, CTRL_ALU(6)
    S_LOP3_I            R235, R234, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R236, R234, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R237, R234, 48, LOP3_XOR, CTRL_ALU(1)

    S_SHF_R_U32_I       R163, R162, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R164, R162, 2, CTRL_ALU(6)
    S_LOP3_I            R164, R164, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R163, R163, R164, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R163, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R163, R163, 4, CTRL_ALU(6)
    S_IMAD_I            R163, R162, 64, R163, CTRL_ALU(6)
    S_IMAD_I            R238, R155, 0x1000, R163, CTRL_ALU(6)
    S_LOP3_I            R239, R238, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R240, R238, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R241, R238, 48, LOP3_XOR, CTRL_ALU(1)

    S_SHF_R_U32_I       R242, R143, 5, CTRL_ALU(6)
    S_IADD3_I           R242, R242, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R243, 0, CTRL_ALU(6)

    TA_PROLOGUE_STAGE0  %3

    S_ISETP_U32_R       CMP_LT, P3, R243, R242, CTRL_YLD(13)
    S_BRA               .g4w_tail, PRED_NP3, CTRL_ALU(5)

.g4w_lp:
    TA_BK32_STAGE_MAIN  %2, .g4w_zero_x, .g4w_s3
    S_IADD3_I           R243, R243, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R243, R242, CTRL_YLD(13)
    S_BRA               .g4w_lp, PRED_P3, CTRL_ALU(5)

.g4w_tail:
    Q5_BK32_STAGE       0, tail

    S_S2R               R128, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R129, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R130, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R131, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R136, 0x160, CTRL_ALU(1)
    S_MOV_C0            R137, 0x164, CTRL_ALU(1)
    S_MOV_C0            R138, 0x178, CTRL_ALU(1)
    S_MOV_C0            R139, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R140, 0x180, CTRL_ALU(1)
    S_MOV_C0            R141, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R147, 0x190, CTRL_ALU(1)
    S_MOV_C0            R148, 0x194, CTRL_ALU(6)
    S_LDG_E             R142, R138, 16, CTRL_WR(4, 1)

    S_ISETP_U32_I       CMP_NE, P4, R147, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R141, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R141, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R148, 0, CTRL_YLD(13)
    S_SEL_R             R140, R147, R140, P4, CTRL_ALU(1)

    S_MOV_R             R149, R129, CTRL_WAIT(15, 6)
    S_SEL_R             R129, R130, R149, P1, CTRL_ALU(1)
    S_SEL_R             R130, R149, R130, P1, CTRL_ALU(6)

    S_SHF_R_U32_I       R132, R128, 5, CTRL_ALU(6)
    S_LOP3_I            R133, R132, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R132, R132, 1, CTRL_ALU(6)

    S_LOP3_I            R134, R131, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R135, R131, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R143, R131, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R144, R131, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R145, R131, 4, CTRL_ALU(6)
    S_LOP3_I            R143, R143, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R144, R144, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R145, R145, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R134, R145, 4, R134, CTRL_ALU(1)
    S_IMAD_I            R135, R144, 8, R135, CTRL_ALU(6)
    S_IMAD_I            R134, R143, 8, R134, CTRL_ALU(6)

    S_IMAD_I            R146, R130, 128, R134, CTRL_ALU(1)
    S_IMAD_I            R145, R129, 128, R135, CTRL_ALU(6)
    S_IMAD_I            R146, R132, 64, R146, CTRL_ALU(1)
    S_IMAD_I            R145, R133, 64, R145, CTRL_ALU(6)
    S_BRA               .g4w_ep_f16, PRED_P6, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R136, R145, 4, R136, CTRL_WAIT(16, 6)

    EMIT_4W_EP_ROW %1_r0, 0,   0,  8, 16, 24
    EMIT_4W_EP_ROW %1_r1, 2,   2, 10, 18, 26
    EMIT_4W_EP_ROW %1_r2, 16, 32, 40, 48, 56
    EMIT_4W_EP_ROW %1_r3, 18, 34, 42, 50, 58
    EMIT_4W_EP_ROW %1_r4, 32, 64, 72, 80, 88
    EMIT_4W_EP_ROW %1_r5, 34, 66, 74, 82, 90
    EMIT_4W_EP_ROW %1_r6, 48, 96, 104, 112, 120
    EMIT_4W_EP_ROW %1_r7, 50, 98, 106, 114, 122

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.g4w_ep_f16:
    S_IMAD_WIDE_U32_I   R136, R145, 2, R136, CTRL_WAIT(16, 6)

    EMIT_4W_EP_ROW_F16  0,   0,  8, 16, 24
    EMIT_4W_EP_ROW_F16  2,   2, 10, 18, 26
    EMIT_4W_EP_ROW_F16  16, 32, 40, 48, 56
    EMIT_4W_EP_ROW_F16  18, 34, 42, 50, 58
    EMIT_4W_EP_ROW_F16  32, 64, 72, 80, 88
    EMIT_4W_EP_ROW_F16  34, 66, 74, 82, 90
    EMIT_4W_EP_ROW_F16  48, 96, 104, 112, 120
    EMIT_4W_EP_ROW_F16  50, 98, 106, 114, 122

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

    TA_EMIT_OOL_ZERO_X  .g4w_zero_x, .g4w_s3
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

; ============================================================================
; SECTION 5: FUSED STREAM-K 160-CTA GEMM KERNEL GENERATOR
;   100% ABI-compatible with k_gemm_f16_128x128_4w_streamk_sm70 + k_streamk_fixup_sm70!
;   grid = (160, 1, 1), block = 128, regs = 255 (max_R = R250), smem = 0x8000
; ============================================================================
; args: sym_name, fmt_tag (Q5F32 / Q6F32 / Q5F16), fmt_id (0 / 1 / 2)
%macro TA_DEFINE_GEMM_SK 3
align 256
%1:
    S_S2R               R128, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R248, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R131, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R132, 0x178, CTRL_ALU(1)
    S_MOV_C0            R133, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R140, 0x180, CTRL_ALU(6)
    S_LDG_E             R247, R132, 16, CTRL_WR(4, 2)
    S_MOV_I             R244, 1, CTRL_ALU(1)

    ; Precompute Stage-0 SMEM STS/LDS offsets (R232..R241) ONCE
    S_SHF_R_U32_I       R141, R128, 1, CTRL_WAIT(11, 1)
    S_LOP3_I            R142, R128, 1, LOP3_AND, CTRL_ALU(6)

    S_SHF_R_U32_I       R152, R141, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R154, R141, 2, CTRL_ALU(1)
    S_SHL_I             R153, R142, 1, CTRL_ALU(6)
    S_LOP3_I            R154, R154, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R152, R152, R154, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R152, R152, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R152, R153, R152, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R152, R152, 4, CTRL_ALU(6)
    S_IMAD_I            R232, R141, 64, R152, CTRL_ALU(6)
    S_LOP3_I            R233, R232, 16, LOP3_XOR, CTRL_ALU(1)

    S_SHF_R_U32_I       R154, R128, 5, CTRL_ALU(6)
    S_LOP3_I            R155, R154, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R156, R154, 1, CTRL_ALU(6)

    S_LOP3_I            R157, R131, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R158, R131, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R159, R131, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R160, R131, 4, CTRL_ALU(6)
    S_LOP3_I            R158, R158, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R159, R159, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R160, R160, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R161, R160, 4, R157, CTRL_ALU(1)
    S_IMAD_I            R162, R160, 4, R157, CTRL_ALU(6)
    S_IMAD_I            R161, R158, 8, R161, CTRL_ALU(1)
    S_IMAD_I            R162, R159, 8, R162, CTRL_ALU(6)

    S_SHF_R_U32_I       R163, R161, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R164, R161, 2, CTRL_ALU(6)
    S_LOP3_I            R164, R164, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R163, R163, R164, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R163, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R163, R163, 4, CTRL_ALU(6)
    S_IMAD_I            R163, R161, 64, R163, CTRL_ALU(6)
    S_IMAD_I            R234, R156, 0x1000, R163, CTRL_ALU(6)
    S_IADD3_I           R234, R234, 0x2000, RZ, CTRL_ALU(6)
    S_LOP3_I            R235, R234, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R236, R234, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R237, R234, 48, LOP3_XOR, CTRL_ALU(1)

    S_SHF_R_U32_I       R163, R162, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R164, R162, 2, CTRL_ALU(6)
    S_LOP3_I            R164, R164, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R163, R163, R164, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R163, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R163, R163, 4, CTRL_ALU(6)
    S_IMAD_I            R163, R162, 64, R163, CTRL_ALU(6)
    S_IMAD_I            R238, R155, 0x1000, R163, CTRL_ALU(6)
    S_LOP3_I            R239, R238, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R240, R238, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R241, R238, 48, LOP3_XOR, CTRL_ALU(1)

    ; L2-Lockstep Stream-K work assignment
    S_SHF_R_U32_I       R140, R140, 7, CTRL_WAIT(16, 1)
    S_IADD3_I           R142, R247, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R142, R142, 7, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LE, P0, R142, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R142, 2, CTRL_YLD(13)

    S_MOV_I             R143, 2, CTRL_ALU(1)
    S_MOV_I             R144, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R145, R248, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R146, R248, 2, CTRL_ALU(6)

    S_SEL_R             R143, R143, R144, P1, CTRL_ALU(1)
    S_SEL_R             R145, R145, R146, P1, CTRL_ALU(6)
    S_SEL_R             R143, R244, R143, P0, CTRL_ALU(1)
    S_SEL_R             R145, R248, R145, P0, CTRL_ALU(6)

    S_IADD3_I           R144, R143, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R144, R248, R144, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R144, R142, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_R            R141, R140, R143, RZ, CTRL_ALU(6)
    S_IMAD_R            R245, R145, R141, RZ, CTRL_ALU(6)
    S_IADD3_R           R246, R245, R141, RZ, CTRL_ALU(1)
    S_IMAD_I            R247, R144, 65536, R247, CTRL_ALU(6)

.sk_seg_lp:
    S_ISETP_U32_R       CMP_GE, P0, R245, R246, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_S2R               R128, SR_TID_X, CTRL_WR(1, 2)

    S_MOV_I             R142, 0, CTRL_ALU(1)
    S_MOV_I             R143, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R140, R245, 0xcccccccd, R142, CTRL_ALU(6)
    S_SHF_R_U32_I       R250, R141, 7, CTRL_ALU(6)
    S_IMAD_I            R142, R250, 160, RZ, CTRL_ALU(6)
    S_ISUB_R            R151, R245, R142, CTRL_ALU(1)
    S_IADD3_I           R143, R142, 160, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R249, R246, R143, CTRL_ALU(6)
    S_ISUB_R            R242, R249, R245, CTRL_ALU(6)
    S_IADD3_I           R242, R242, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R243, 0, CTRL_ALU(1)

    S_LOP3_I            R248, R248, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R248, R151, 65536, R248, CTRL_ALU(1)

    S_LOP3_I            R152, R247, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R155, R247, 16, CTRL_ALU(1)

    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_SHF_R_U32_I       R141, R128, 1, CTRL_WAIT(2, 1)
    S_LOP3_I            R142, R128, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R144, 0x188, CTRL_ALU(6)
%if %3 == 0
    S_ISETP_U32_I       CMP_EQ, P5, R142, 0, CTRL_ALU(1)
    S_MOV_I             R226, F32_ONE, CTRL_ALU(1)
%elif %3 == 1
    S_MOV_I             R226, F32_ONE, CTRL_ALU(1)
%else
    S_MOV_I             R226, 0x64006400, CTRL_ALU(1)
    S_MOV_I             R227, 0xe410e410, CTRL_ALU(1)
%endif

    S_IMAD_I            R146, R155, 128, R141, CTRL_ALU(6)
    S_IADD3_I           R148, R146, 64, RZ, CTRL_ALU(6)

    S_IADD3_I           R149, R155, 1, RZ, CTRL_ALU(6)
    S_SHL_I             R149, R149, 7, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R146, R152, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R148, R152, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R149, R152, CTRL_YLD(13)

    ; Single 64-bit W_4K tile pointer: W_4k_va + iter_cur(R245) * 4096 + tid * 32
    S_MOV_C0            R224, 0x168, CTRL_ALU(1)
    S_MOV_C0            R225, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R224, R245, 4096, R224, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R224, R128, 32,   R224, CTRL_ALU(1)

    ; X pointers for seg_k_start
    S_SHL_I             R149, R151, 6, CTRL_ALU(1)
    S_SHL_I             R150, R142, 5, CTRL_ALU(6)
    S_IADD3_R           R149, R149, R150, RZ, CTRL_ALU(6)

    S_MOV_C0            R228, 0x170, CTRL_ALU(1)
    S_MOV_C0            R229, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R230, R148, R144, R228, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R228, R146, R144, R228, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R230, R149, 1, R230, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R228, R149, 1, R228, CTRL_ALU(1)

    ; Reset SMEM Stage bit 14 on R232..R241 to Stage 0 and sync across warps!
    S_LOP3_I            R232, R232, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R233, R233, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R234, R234, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R235, R235, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R236, R236, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R237, R237, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R238, R238, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R239, R239, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R240, R240, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R241, R241, 0xffffbfff, LOP3_AND, CTRL_ALU(2)
    S_BAR_SYNC          CTRL_ALU(6)

    TA_PROLOGUE_STAGE0  %3

    S_ISETP_U32_R       CMP_LT, P3, R243, R242, CTRL_YLD(13)
    S_BRA               .sk_tail, PRED_NP3, CTRL_ALU(5)

.sk_lp:
    TA_BK32_STAGE_MAIN  %2, .sk_zero_x, .sk_s3
    S_IADD3_I           R243, R243, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R243, R242, CTRL_YLD(13)
    S_BRA               .sk_lp, PRED_P3, CTRL_ALU(5)

.sk_tail:
    Q5_BK32_STAGE       0, skt

    S_S2R               R128, SR_TID_X,  CTRL_WR(0, 1)
    S_S2R               R131, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R136, 0x160, CTRL_ALU(1)
    S_MOV_C0            R137, 0x164, CTRL_ALU(1)
    S_MOV_C0            R138, 0x198, CTRL_ALU(1)
    S_MOV_C0            R139, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R140, 0x180, CTRL_ALU(1)
    S_MOV_C0            R147, 0x190, CTRL_ALU(1)

    S_SHF_R_U32_I       R156, R248, 16, CTRL_ALU(1)
    S_LOP3_I            R157, R248, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R159, R247, 16, CTRL_ALU(1)
    S_LOP3_I            R160, R247, 0xffff, LOP3_AND, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P4, R147, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R156, 0, CTRL_YLD(13)
    S_SEL_R             R140, R147, R140, P4, CTRL_ALU(1)

    S_SHF_R_U32_I       R132, R128, 5, CTRL_WAIT(9, 6)
    S_LOP3_I            R133, R132, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R132, R132, 1, CTRL_ALU(6)

    S_LOP3_I            R134, R131, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R135, R131, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R143, R131, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R144, R131, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R145, R131, 4, CTRL_ALU(6)
    S_LOP3_I            R143, R143, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R144, R144, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R145, R145, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R134, R145, 4, R134, CTRL_ALU(1)
    S_IMAD_I            R135, R144, 8, R135, CTRL_ALU(6)
    S_IMAD_I            R134, R143, 8, R134, CTRL_ALU(6)
    S_IMAD_I            R134, R132, 64, R134, CTRL_ALU(1)
    S_IMAD_I            R135, R133, 64, R135, CTRL_ALU(6)

    S_IMAD_I            R145, R250, 128, R135, CTRL_ALU(1)
    S_IMAD_I            R146, R159, 128, R134, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R136, R145, 4, R136, CTRL_ALU(1)

    S_IMAD_I            R147, R157, 16384, R135, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R138, R147, 4, R138, CTRL_ALU(1)
    S_SHL_I             R148, R159, 7, CTRL_ALU(6)
    S_ISUB_R            R148, R160, R148, CTRL_ALU(1)
    S_MOV_I             R147, 128, CTRL_ALU(6)

    S_SEL_R             R136, R138, R136, P1, CTRL_ALU(1)
    S_SEL_R             R137, R139, R137, P1, CTRL_ALU(1)
    S_SEL_R             R140, R147, R140, P1, CTRL_ALU(1)
    S_SEL_R             R146, R134, R146, P1, CTRL_ALU(1)
    S_SEL_R             R142, R148, R160, P1, CTRL_ALU(6)

    SK_EP_ROW           0,   0,  8, 16, 24
    SK_EP_ROW           2,   2, 10, 18, 26
    SK_EP_ROW           16, 32, 40, 48, 56
    SK_EP_ROW           18, 34, 42, 50, 58
    SK_EP_ROW           32, 64, 72, 80, 88
    SK_EP_ROW           34, 66, 74, 82, 90
    SK_EP_ROW           48, 96, 104, 112, 120
    SK_EP_ROW           50, 98, 106, 114, 122

    S_MOV_R             R245, R249, CTRL_WAIT(32, 6)
    S_BRA               .sk_seg_lp, PRED_PT, CTRL_ALU(5)

    TA_EMIT_OOL_ZERO_X  .sk_zero_x, .sk_s3
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

; ============================================================================
; SECTION 6: INSTANTIATE ALL 5 FUSED GEMM KERNELS
; ============================================================================
TA_DEFINE_GEMM_4W k_gemm_q5k_4k_f32_128x128_4w_sm70, Q5F32, 0
TA_DEFINE_GEMM_SK k_gemm_q5k_4k_f32_streamk_sm70,    Q5F32, 0
TA_DEFINE_GEMM_4W k_gemm_q6k_4k_f32_128x128_4w_sm70, Q6F32, 1
TA_DEFINE_GEMM_SK k_gemm_q6k_4k_f32_streamk_sm70,    Q6F32, 1
TA_DEFINE_GEMM_SK k_gemm_q5k_4k_f16_streamk_sm70,    Q5F16, 2

