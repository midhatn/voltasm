; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_lmhead_1bit_sm70.asm - Multilingual 1-Bit lm_head Shortlist Suite
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100: Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; 100% clean-room MIT implementation of lossless DFlash2 draft lm_head
; shortlisting (`--frspec 1bit` / `--frspec 1bit-1k`). Target verify remains
; exact full-248K QT_I8G64_RD32 at all temperatures (T=0 and T>0).
;
; Supports BOTH Diamond v1 (c0[0x2e8]==0, scale_shift=1.0) AND Diamond v2/v3
; (c0[0x2e8]!=0, scale_shift=128.0 -> exact FP32 * 2^-7 = 0x3c000000).
;
; Exact Algorithm:
;   1. Per-shard local column centering: mu_local[d] = mean_{r}(w_{r,d})
;      (shift-invariant per GPU since each GPU picks its own Top-kg).
;   2. 20 x 256 zero-padding Sylvester block-FWHT in registers (1 warp = 32
;      lanes x 8 FP32, 0 SMEM, 0 BAR.SYNC). Identical (sb, k, lane) VOTE
;      bit-packing shared between W_bin and q_bin.
;   3. Coalesced W_bin layout: [M_tiles, K_chunks, 32 lanes, 4 u32]
;      (K_chunks = K/128 = 40; byte_off = (t*K_chunks + g)*512 + lane*16,
;      100% coalesced 512 B LDG.E.128.EF per warp).
;   4. FP16 row norms rn_f16[r] = f16(clamp(||w_r - mu_local||_2, 0, 65504)).
;   5. 2-bit signed uniform query bit-planes (q = 2*s1 + s0 in {-3,-1,+1,+3}):
;        thresh = 1.32f * std(Hx), b1 = (Hx >= 0), b0 = (|Hx| >= thresh ? b1 : !b1)
;        dot_i32 = 3*K - 2 * sum_i (popc(w_i^b0_i) + 2*popc(w_i^b1_i))
;        score   = (float)dot_i32 * rn_f16[r]
;   6. Merged weighted Harley-Seal CSA (r1, r2, acc4 = 3 regs/token, LOP3.LUT
;      0x96 sum & 0xE8 carry -> 3 XU POPCs per 4 weight word-pairs = 2.67x
;      POPC reduction, Pareto-optimal INT32/XU balance on SM70).
;   7. Order-preserving 15-bit key ord15 = (u ^ mask) >> 17 (u = canon f32;
;      -0.0 -> +0.0) in uint16[B, M_local]; packed u32 = (ord15 << 17) | row
;      (valid ord15 in [1..32767], all finite/inf FP32 in [63..32704], 0=empty).
;   8. Zero-atomic two-stage Top-kg selection (exact per-warp Top-4 + 15-step
;      register binary search & 2-pass ballot+POPC prefix compaction).
;   9. 4-row overlapped QT_I8G64_RD32 exact rerank + deterministic descending
;      Batcher bitonic Top-16 with lowest-canonical-ID tiebreak.
;
; Eight tail-appended SM70 kernels (0 edits to prior 188 kernels):
;   1. k_lmh_1bit_build_mu_sm70      grid=(n_sb,1,1),                 blk=256, regs=48, smem=0x2000
;   2. k_lmh_1bit_build_index_sm70   grid=(M_tiles,1,1),              blk=256, regs=64, smem=0x0
;   3. k_lmh_1bit_quant_q_sm70       grid=(B,1,1),                    blk=256, regs=48, smem=0x5100
;   4. k_lmh_1bit_scan_q2_sm70       grid=(ceil(M_tiles/8),ceil(B/7)),blk=256, regs=64, smem=0x2400
;   5. k_lmh_1bit_part_topk_sm70     grid=(80,B,1),                   blk=256, regs=48, smem=0x0
;   6. k_lmh_1bit_bsearch_sel_sm70   grid=(B,1,1),                    blk=256, regs=48, smem=0x100
;   7. k_lmh_1bit_rerank_i8g64_sm70  grid=(ceil(kg/4),B,1),           blk=32,  regs=64, smem=0x0
;   8. k_lmh_1bit_top16_sm70         grid=(B,1,1),                    blk=256, regs=48, smem=0x400
; ============================================================================

%define L1B_I8_TILE_BYTES       8448
%define L1B_F32_ZERO            0x00000000
%define L1B_F32_HALF            0x3f000000      ; 0.5f
%define L1B_F32_1P5             0x3fc00000      ; 1.5f
%define L1B_F32_TWO             0x40000000      ; 2.0f
%define L1B_F32_1P32            0x3fa8f5c3      ; 1.32f (gate-validated 2-bit threshold)
%define L1B_F32_EPS_1E12        0x2b8cbccc      ; 1.0e-12f
%define L1B_F32_F16_MAX         0x477fe000      ; 65504.0f (max finite IEEE binary16)
%define L1B_F32_NEG_INF         0xff800000      ; -inf
%define L1B_F32_MAGIC_U32       0x4b000000      ; 2^23 (8388608.0f)
%define L1B_F32_NEG_MAGIC_P128  0xcb000080      ; -(2^23 + 128.0f)
%define L1B_LOP3_CSA_SUM        0x96            ; A ^ B ^ C
%define L1B_LOP3_CSA_CARRY      0xe8            ; (A & B) | (A & C) | (B & C)
%define L1B_LOP3_XNOR_AB        0xc3            ; ~(A ^ B)
%define L1B_REUSE_C             (1 << 60)

global k_lmh_1bit_build_mu_sm70
global k_lmh_1bit_build_index_sm70
global k_lmh_1bit_quant_q_sm70
global k_lmh_1bit_scan_q2_sm70
global k_lmh_1bit_part_topk_sm70
global k_lmh_1bit_bsearch_sel_sm70
global k_lmh_1bit_rerank_i8g64_sm70
global k_lmh_1bit_top16_sm70

%macro L1B_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; Self-inverse RD32 32-row tile slot bijection: (s&19) + ((s&4)<<1) + ((s&8)>>1)
; Args: %1=dst, %2=src, %3..%5=scratch
%macro L1B_CALC_WROW 5
    S_LOP3_I            %3, %2, 19, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 4,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 8,  LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(1)
    S_IMAD_I            %1, %4, 2,  %3, CTRL_ALU(6)
    S_IADD3_R           %1, %1, %5, RZ, CTRL_ALU(6)
%endmacro

; Unpack 8 offset-binary uint8 bytes (%1=q_lo, %2=q_hi) -> scaled FP32 (%5..%12)
; Args: %1=q_lo, %2=q_hi, %3=sc_f32, %4=r_magic(0x4b000000), %5..%12=v0..v7
; Note: %5..%12 must be disjoint from %1, %2, %3, %4.
%macro L1B_UNPACK_I8X8 12
    S_PRMT_I            %5,  %1, 0x7540, %4, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            %6,  %1, 0x7541, %4, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            %7,  %1, 0x7542, %4, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            %8,  %1, 0x7543, %4, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            %9,  %2, 0x7540, %4, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            %10, %2, 0x7541, %4, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            %11, %2, 0x7542, %4, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            %12, %2, 0x7543, %4, CTRL_ALU(1)
    S_FADD_I            %5,  %5,  L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            %6,  %6,  L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            %7,  %7,  L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            %8,  %8,  L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            %9,  %9,  L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            %10, %10, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            %11, %11, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            %12, %12, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FMUL_R            %5,  %5,  %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            %6,  %6,  %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            %7,  %7,  %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            %8,  %8,  %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            %9,  %9,  %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            %10, %10, %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            %11, %11, %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            %12, %12, %3, CTRL_ALU(4)
%endmacro

; 1 inter-lane FWHT butterfly pair (va, vb) at SHFL.BFLY offset %3.
; Args: %1=va, %2=vb, %3=bfly_off, %4..%7=t0..t3, %8=p_hi (lane & off != 0)
; Uses bar 0. On exit va, vb have >= 6c stall ready for next SHFL or FP op.
%macro L1B_FWHT_BFLY_PAIR 8
    S_SHFL_BFLY         %4, %1, %3, CTRL_WR(0, 1)
    S_SHFL_BFLY         %5, %2, %3, CTRL_WR(0, 2)
    S_FADD_R            %6, %1, %4, CTRL_WAIT(1, 1)
    S_FADD_R            %7, %2, %5, CTRL_ALU(1)
    S_FSUB_R            %4, %4, %1, CTRL_ALU(1)
    S_FSUB_R            %5, %5, %2, CTRL_ALU(6)
    S_FSEL_R            %1, %4, %6, %8, CTRL_ALU(1)
    S_FSEL_R            %2, %5, %7, %8, CTRL_ALU(6)
%endmacro

; Pure-register unnormalized 256-point Sylvester FWHT across 1 warp (32 x 8 FP32).
; Input/Output: lane l holds indices [8*l + 0 .. 8*l + 7] in %1..%8.
; Positive 1/16 = 1/sqrt(256) scale factor cancels in sign() and thresh = c*std(Hx).
; Args: %1..%8=v0..v7, %9=lane, %10..%13=t0..t3, %14=p_hi
; Clobbers: %10..%13, %14, bar 0. Zero SMEM, zero BAR.SYNC!
%macro L1B_FWHT256_WARP 14
    ; Stage 0 (stride 1)
    S_FADD_R            %10, %1, %2, CTRL_ALU(1)
    S_FADD_R            %11, %3, %4, CTRL_ALU(1)
    S_FADD_R            %12, %5, %6, CTRL_ALU(1)
    S_FADD_R            %13, %7, %8, CTRL_ALU(1)
    S_FSUB_R            %2,  %1, %2, CTRL_ALU(1)
    S_FSUB_R            %4,  %3, %4, CTRL_ALU(1)
    S_FSUB_R            %6,  %5, %6, CTRL_ALU(1)
    S_FSUB_R            %8,  %7, %8, CTRL_ALU(1)
    ; Stage 1 (stride 2)
    S_FADD_R            %1,  %10, %11, CTRL_ALU(1)
    S_FSUB_R            %3,  %10, %11, CTRL_ALU(1)
    S_FADD_R            %5,  %12, %13, CTRL_ALU(1)
    S_FSUB_R            %7,  %12, %13, CTRL_ALU(1)
    S_FADD_R            %10, %2,  %4,  CTRL_ALU(1)
    S_FSUB_R            %11, %2,  %4,  CTRL_ALU(1)
    S_FADD_R            %12, %6,  %8,  CTRL_ALU(1)
    S_FSUB_R            %13, %6,  %8,  CTRL_ALU(1)
    ; Stage 2 (stride 4) -> final c0..c7 in %1..%8
    S_FADD_R            %6,  %1,  %5,  CTRL_ALU(1)          ; c0 temp
    S_FSUB_R            %5,  %1,  %5,  CTRL_ALU(1)          ; c4 final
    S_FADD_R            %8,  %3,  %7,  CTRL_ALU(1)          ; c2 temp
    S_FSUB_R            %7,  %3,  %7,  CTRL_ALU(1)          ; c6 final
    S_FADD_R            %2,  %10, %12, CTRL_ALU(1)          ; c1 final (c0 gap=4c)
    S_FADD_R            %1,  %6,  RZ,  CTRL_ALU(1)          ; c0 final
    S_FSUB_R            %6,  %10, %12, CTRL_ALU(1)          ; c5 final (c2 gap=4c)
    S_FADD_R            %3,  %8,  RZ,  CTRL_ALU(1)          ; c2 final
    S_FADD_R            %4,  %11, %13, CTRL_ALU(1)          ; c3 final
    S_FSUB_R            %8,  %11, %13, CTRL_ALU(6)          ; c7 final (>=6c -> SHFL)
    ; Stages 3..7 (inter-lane offsets 1, 2, 4, 8, 16)
    %assign _l1b_d 1
    %rep 5
        S_LOP3_I        %10, %9, _l1b_d, LOP3_AND, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, %14, %10, 0, CTRL_YLD(13)
        L1B_FWHT_BFLY_PAIR %1, %2, _l1b_d, %10, %11, %12, %13, %14
        L1B_FWHT_BFLY_PAIR %3, %4, _l1b_d, %10, %11, %12, %13, %14
        L1B_FWHT_BFLY_PAIR %5, %6, _l1b_d, %10, %11, %12, %13, %14
        L1B_FWHT_BFLY_PAIR %7, %8, _l1b_d, %10, %11, %12, %13, %14
        %assign _l1b_d (_l1b_d << 1)
    %endrep
%endmacro

; 5-shuffle warp-wide FP32 sum (%1 += shuffle, scratch %2, uses bar 0)
%macro L1B_WARP_SUM_F32 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

; 6-shuffle 4-row warp FP32 sum (lanes 0..7=v0, 8..15=v1, 16..23=v2, 24..31=v3)
; Args: %1..%4=v0..v3, %5=lane, %6=s0, %7=s1, %8=t0, %9=t1
; Clobbers: %1, %2, %6..%9, P4, P5, bars 0..1.
%macro L1B_WARP_SUM4_F32 9
    S_LOP3_I            %6, %5, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %7, %5, 8,  LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P4, %6, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, %7, 0, CTRL_YLD(12)
    S_FSEL_R            %6, %1, %3, P4, CTRL_ALU(1)
    S_FSEL_R            %7, %2, %4, P4, CTRL_ALU(1)
    S_FSEL_R            %1, %3, %1, P4, CTRL_ALU(1)
    S_FSEL_R            %2, %4, %2, P4, CTRL_ALU(6)
    S_SHFL_BFLY         %8, %6, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         %9, %7, 16, CTRL_WR(1, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 1)
    S_FADD_R            %2, %2, %9, CTRL_WAIT(2, 6)
    S_FSEL_R            %6, %1, %2, P5, CTRL_ALU(1)
    S_FSEL_R            %1, %2, %1, P5, CTRL_ALU(6)
    S_SHFL_BFLY         %8, %6, 8,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 4,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 2,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 1,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
%endmacro

; 5-shuffle warp-wide unsigned u32 max (%1 = max across warp, scratch %2, pred %3)
; Uses bar 0.
%macro L1B_WARP_MAX_U32 3
    %assign _l1b_m 16
    %rep 5
        S_SHFL_BFLY     %2, %1, _l1b_m, CTRL_WR(0, 2)
        S_ISETP_U32_R   CMP_GT, %3, %2, %1, CTRL_WAIT_YLD(1, 13)
        S_SEL_R         %1, %2, %1, %3, CTRL_ALU(6)
        %assign _l1b_m (_l1b_m >> 1)
    %endrep
%endmacro

; IEEE-754 binary32 -> unsigned monotone 32-bit order_float key
; Canonicalizes -0.0 -> +0.0, maps NaN -> 0 (strictly below -inf = 0x007FFFFF).
; Args: %1=src, %2=dst, %3=t0, %4=t1, %5=p0, %6=p1
%macro L1B_ORDER_FLOAT 6
    S_ISETP_U32_I       CMP_NE, %5, %1, 0x80000000, CTRL_ALU(1)
    S_LOP3_I            %3, %1, 0x7fffffff, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, %6, %3, 0x7f800000, CTRL_YLD(12)
    S_SEL_I             %2, %1, 0, %5, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LT, %5, %2, 0, CTRL_ALU(1)
    S_MOV_I             %4, 0xffffffff, CTRL_YLD(12)
    S_SEL_I             %4, %4, 0x80000000, %5, CTRL_ALU(6)
    S_LOP3_R            %2, %2, %4, LOP3_XOR, CTRL_ALU(6)
    S_SEL_I             %2, %2, 0, %6, CTRL_ALU(6)
%endmacro

; Exact 1-bit + 2-bit bit-plane reciprocal via Magic-Float + MUFU.RCP + 1 NR step
; Args: %1=dst_f32 (1.0f/N), %2=src_u32 (1 <= N <= 4194303), %3=t0, %4=t1
; Uses bar 0.
%macro L1B_INV_U32_F32 4
    S_I2F_S32           %3, %2, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %1, %3, CTRL_WR(0, 4)
    S_MOV_I             %4, L1B_F32_TWO, CTRL_WAIT(1, 6)
    S_FFMA_NEGA_R       %4, %3, %1, %4, CTRL_ALU(4)         ; 2.0f - N * r0
    S_FMUL_R            %1, %1, %4, CTRL_ALU(4)             ; r1 = r0 * (2 - N*r0)
%endmacro

; ============================================================================
; 1. k_lmh_1bit_build_mu_sm70 (Startup: per-shard column mean mu_local[K])
;    grid = (n_sb, 1, 1), block = 256 (8w), regs = 48 (max <= R41), smem = 0x2000
;    cbuf0 ABI:
;      0x160 u64 mu_out_va     ([K] FP32)
;      0x168 u64 w_i8g64_va    (QT_I8G64_RD32 local shard)
;      0x170 u32 M_tiles       (M_local / 32, e.g. 3880)
;      0x174 u32 n_sb          (K / 256, e.g. 20)
;      0x2e8 u32 i8g64_v2_flag (0=v1 scale*1, !=0=v2/v3 scale*1/128)
; ============================================================================
align 256
k_lmh_1bit_build_mu_sm70:
    S_S2R               R16, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R17, SR_CTAID_X, CTRL_WR(1, 1)      ; sb
    S_S2R               R18, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    S_MOV_C0            R20, 0x170, CTRL_ALU(1)             ; M_tiles
    S_MOV_C0            R21, 0x174, CTRL_ALU(1)             ; n_sb
    S_MOV_C0            R22, DIA_I8G64_V2_C0, CTRL_ALU(6)   ; v2 flag
    S_ISETP_U32_R       CMP_GE, P0, R17, R21, CTRL_WAIT_YLD(7, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_NE, P2, R22, 0, CTRL_ALU(1)     ; P2 = is_v2
    S_SHF_R_U32_I       R19, R16, 5, CTRL_ALU(1)            ; wid (0..7)
    S_MOV_I             R0, L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R1, L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R2, L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R3, L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R4, L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R5, L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R6, L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R7, L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R23, L1B_F32_MAGIC_U32, CTRL_ALU(1)

    ; Lane offsets within [32 x 256] QT_I8G64_RD32 tile:
    ;   sub = lane>>2, w = lane&3, grp = sub>>1
    ;   R24 = sub*1024 + w*8, R25 = 8192 + grp*64
    S_SHF_R_U32_I       R26, R18, 2, CTRL_ALU(1)            ; sub
    S_LOP3_I            R27, R18, 3, LOP3_AND, CTRL_ALU(4)  ; w
    S_SHF_R_U32_I       R28, R26, 1, CTRL_ALU(4)            ; grp
    S_SHF_R_U32_2R      R26, RZ, 22, R26, CTRL_ALU(1)       ; sub * 1024
    S_SHF_R_U32_2R      R27, RZ, 29, R27, CTRL_ALU(1)       ; w * 8
    S_SHF_R_U32_2R      R28, RZ, 26, R28, CTRL_ALU(4)       ; grp * 64
    S_IADD3_R           R24, R26, R27, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R28, 8192, RZ, CTRL_ALU(1)

    S_MOV_C0            R26, 0x168, CTRL_ALU(1)             ; w_i8g64_va
    S_MOV_C0            R27, 0x16c, CTRL_ALU(1)
    S_MOV_R             R28, R19, CTRL_ALU(1)               ; bm = wid
    S_MOV_I             R41, 1, CTRL_ALU(6)

.bmu_tile_lp:
    S_ISETP_U32_R       CMP_GE, P0, R28, R20, CTRL_YLD(13)
    S_BRA               .bmu_red, PRED_P0, CTRL_ALU(5)

    S_IMAD_R            R29, R28, R21, R17, CTRL_ALU(6)     ; bm*n_sb + sb
    S_IMAD_WIDE_U32_I   R30, R29, L1B_I8_TILE_BYTES, R26, CTRL_ALU(6) ; tile_base
    S_IMAD_WIDE_U32_I   R32, R24, 1, R30, CTRL_ALU(1)       ; q_ptr (slot 0)
    S_IMAD_WIDE_U32_I   R34, R25, 1, R30, CTRL_ALU(1)       ; sc_ptr (slot 0)
    S_MOV_I             R29, 0, CTRL_ALU(6)                 ; slot = 0..31

.bmu_slot_lp:
    S_ISETP_U32_I       CMP_GE, P0, R29, 32, CTRL_YLD(13)
    S_BRA               .bmu_tile_nxt, PRED_P0, CTRL_ALU(5)

    S_LDG_E_64_EF       R36, R32, 0, CTRL_WR(0, 1)          ; q_lo=R36, q_hi=R37
    S_LDG_E_U16_EF      R38, R34, 0, CTRL_WR(1, 2)          ; sc_u16=R38
    S_F16_TO_F32_H0     R38, R38, CTRL_WAIT(2, 9)           ; sc_f32 (wait bar 1!)
    S_FMUL_I            R38, R38, DIA_I8G64_F32_INV128, CTRL_ALU(4), PRED_P2
    S_IMAD_WIDE_U32_I   R34, R41, 2, R34, CTRL_WAIT(1, 1)   ; safe after bar 0+1!
    S_IMAD_WIDE_U32_I   R32, R41, 32, R32, CTRL_ALU(1)
    L1B_UNPACK_I8X8     R36, R37, R38, R23, R8, R9, R10, R11, R12, R13, R14, R15
    S_FADD_R            R0, R0, R8,  CTRL_ALU(1)
    S_FADD_R            R1, R1, R9,  CTRL_ALU(1)
    S_FADD_R            R2, R2, R10, CTRL_ALU(1)
    S_FADD_R            R3, R3, R11, CTRL_ALU(1)
    S_FADD_R            R4, R4, R12, CTRL_ALU(1)
    S_FADD_R            R5, R5, R13, CTRL_ALU(1)
    S_FADD_R            R6, R6, R14, CTRL_ALU(1)
    S_FADD_R            R7, R7, R15, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .bmu_slot_lp, PRED_PT, CTRL_ALU(5)

.bmu_tile_nxt:
    S_IADD3_I           R28, R28, 8, RZ, CTRL_ALU(6)
    S_BRA               .bmu_tile_lp, PRED_PT, CTRL_ALU(5)

.bmu_red:
    ; Store 8 warps' [256] partial sums -> SMEM[wid*1024 + lane*32]
    S_SHF_R_U32_2R      R26, RZ, 22, R19, CTRL_ALU(1)       ; wid * 1024
    S_SHF_R_U32_2R      R27, RZ, 27, R18, CTRL_ALU(4)       ; lane * 32
    S_IADD3_R           R26, R26, R27, RZ, CTRL_ALU(6)
    S_STS_128           R26, 0,  R0, CTRL_RD(5, 1)
    S_STS_128           R26, 16, R4, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Warp 0 sums warps 1..7 into R0..R7
    S_MOV_I             R28, 1, CTRL_ALU(6)
.bmu_wlp:
    S_ISETP_U32_I       CMP_GE, P0, R28, 8, CTRL_YLD(13)
    S_BRA               .bmu_store, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_2R      R26, RZ, 22, R28, CTRL_ALU(4)       ; w * 1024
    S_IADD3_R           R26, R26, R27, RZ, CTRL_ALU(6)      ; w*1024 + lane*32
    S_LDS_128           R8,  R26, 0,  CTRL_WR(0, 1)
    S_LDS_128           R12, R26, 16, CTRL_WR(1, 2)
    S_FADD_R            R0, R0, R8,  CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R9,  CTRL_ALU(1)
    S_FADD_R            R2, R2, R10, CTRL_ALU(1)
    S_FADD_R            R3, R3, R11, CTRL_ALU(1)
    S_FADD_R            R4, R4, R12, CTRL_WAIT(2, 1)
    S_FADD_R            R5, R5, R13, CTRL_ALU(1)
    S_FADD_R            R6, R6, R14, CTRL_ALU(1)
    S_FADD_R            R7, R7, R15, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 1, RZ, CTRL_ALU(6)
    S_BRA               .bmu_wlp, PRED_PT, CTRL_ALU(5)

.bmu_store:
    ; inv_M = 1.0f / (M_tiles * 32)
    S_SHF_R_U32_2R      R26, RZ, 27, R20, CTRL_ALU(6)       ; M_local = M_tiles * 32
    L1B_INV_U32_F32     R28, R26, R29, R30
    S_FMUL_R            R0, R0, R28, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R1, R1, R28, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R2, R2, R28, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R3, R3, R28, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R4, R4, R28, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R5, R5, R28, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R6, R6, R28, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R7, R7, R28, CTRL_ALU(6)

    S_MOV_C0            R32, 0x160, CTRL_ALU(1)             ; mu_out_va
    S_MOV_C0            R33, 0x164, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 24, R17, CTRL_ALU(1)       ; sb * 256
    S_SHF_R_U32_2R      R27, RZ, 29, R18, CTRL_ALU(4)       ; lane * 8
    S_IADD3_R           R26, R26, R27, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R26, 4, R32, CTRL_ALU(6)
    S_STG_E_128         R32, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R32, 16, R4, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    L1B_PAD_256

; ============================================================================
; 2. k_lmh_1bit_build_index_sm70 (Startup: W_bin + rn_f16 from QT_I8G64_RD32)
;    grid = (M_tiles, 1, 1), block = 256 (8w), regs = 64 (max <= R59), smem = 0x0
;    cbuf0 ABI:
;      0x160 u64 w_bin_va      ([M_tiles, K_chunks, 32, 4 u32], K_chunks=2*n_sb)
;      0x168 u64 rn_f16_va     ([M_local] IEEE binary16)
;      0x170 u64 w_i8g64_va    (QT_I8G64_RD32 local shard)
;      0x178 u64 mu_local_va   ([K] FP32 column means)
;      0x180 u32 M_tiles       (M_local / 32)
;      0x184 u32 n_sb          (K / 256)
;      0x2e8 u32 i8g64_v2_flag (0=v1, !=0=v2/v3 -> exact * 1/128)
; ============================================================================
align 256
k_lmh_1bit_build_index_sm70:
    S_S2R               R16, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R17, SR_CTAID_X, CTRL_WR(1, 1)      ; bm
    S_S2R               R18, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)             ; M_tiles
    S_MOV_C0            R21, 0x184, CTRL_ALU(1)             ; n_sb
    S_MOV_C0            R22, DIA_I8G64_V2_C0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R17, R20, CTRL_WAIT_YLD(7, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_NE, P2, R22, 0, CTRL_ALU(1)     ; P2 = is_v2
    S_SHF_R_U32_I       R19, R16, 5, CTRL_ALU(1)            ; wid (0..7)
    S_MOV_I             R23, L1B_F32_MAGIC_U32, CTRL_ALU(1)
    S_MOV_I             R59, 1, CTRL_ALU(1)

    ; Lane offsets inside QT_I8G64_RD32 tile
    S_SHF_R_U32_I       R26, R18, 2, CTRL_ALU(1)            ; sub
    S_LOP3_I            R27, R18, 3, LOP3_AND, CTRL_ALU(4)  ; w
    S_SHF_R_U32_I       R28, R26, 1, CTRL_ALU(4)            ; grp
    S_SHF_R_U32_2R      R26, RZ, 22, R26, CTRL_ALU(1)       ; sub * 1024
    S_SHF_R_U32_2R      R27, RZ, 29, R27, CTRL_ALU(1)       ; w * 8
    S_SHF_R_U32_2R      R28, RZ, 26, R28, CTRL_ALU(4)       ; grp * 64
    S_IADD3_R           R24, R26, R27, RZ, CTRL_ALU(1)      ; sub*1024 + w*8
    S_IADD3_I           R25, R28, 8192, RZ, CTRL_ALU(1)     ; 8192 + grp*64

    ; Base of tile (bm, 0) in w_i8g64_va -> R40:41
    S_MOV_C0            R40, 0x170, CTRL_ALU(1)
    S_MOV_C0            R41, 0x174, CTRL_ALU(1)
    S_IMAD_R            R26, R17, R21, RZ, CTRL_ALU(6)      ; bm * n_sb
    S_IMAD_WIDE_U32_I   R40, R26, L1B_I8_TILE_BYTES, R40, CTRL_ALU(1)

    ; Base of tile bm in w_bin_va -> R42:43: w_bin + bm * (2*n_sb) * 512
    S_MOV_C0            R42, 0x160, CTRL_ALU(1)
    S_MOV_C0            R43, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R26, 1024, R42, CTRL_ALU(1)    ; bm*n_sb*1024 B

    ; Base of mu_local + lane*8*4 -> R44:45
    S_MOV_C0            R44, 0x178, CTRL_ALU(1)
    S_MOV_C0            R45, 0x17c, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 27, R18, CTRL_ALU(6)       ; lane * 32 B
    S_IMAD_WIDE_U32_I   R44, R26, 1, R44, CTRL_ALU(1)

    ; Each warp processes 4 rows: r_local = wid, wid+8, wid+16, wid+24
    S_MOV_R             R56, R19, CTRL_ALU(6)               ; r_local

.bix_row_lp:
    S_ISETP_U32_I       CMP_GE, P0, R56, 32, CTRL_YLD(13)
    S_BRA               .bix_done, PRED_P0, CTRL_ALU(5)

    L1B_CALC_WROW       R26, R56, R27, R28, R29             ; slot = w_row_slot(r_local)
    S_SHF_R_U32_2R      R27, RZ, 27, R26, CTRL_ALU(1)       ; slot * 32
    S_SHF_R_U32_2R      R28, RZ, 31, R26, CTRL_ALU(4)       ; slot * 2
    S_IADD3_R           R27, R24, R27, RZ, CTRL_ALU(1)      ; q_off
    S_IADD3_R           R28, R25, R28, RZ, CTRL_ALU(1)      ; sc_off
    S_SHF_R_U32_2R      R29, RZ, 28, R56, CTRL_ALU(6)       ; r_local * 16
    S_IMAD_WIDE_U32_I   R46, R27, 1, R40, CTRL_ALU(1)       ; q_ptr  (R46:47)
    S_IMAD_WIDE_U32_I   R48, R28, 1, R40, CTRL_ALU(1)       ; sc_ptr (R48:49)
    S_IMAD_WIDE_U32_I   R50, R29, 1, R42, CTRL_ALU(1)       ; wb_ptr (R50:51)
    S_MOV_R             R52, R44, CTRL_ALU(1)               ; mu_ptr lo
    S_MOV_R             R53, R45, CTRL_ALU(1)               ; mu_ptr hi
    S_MOV_I             R57, L1B_F32_ZERO, CTRL_ALU(1)      ; norm_sq = 0.0f
    S_MOV_I             R58, 0, CTRL_ALU(6)                 ; sb = 0

.bix_sb_lp:
    S_ISETP_U32_R       CMP_GE, P0, R58, R21, CTRL_YLD(13)
    S_BRA               .bix_row_norm, PRED_P0, CTRL_ALU(5)

    S_LDG_E_64_EF       R36, R46, 0,  CTRL_WR(0, 1)         ; q_lo=R36, q_hi=R37
    S_LDG_E_U16_EF      R38, R48, 0,  CTRL_WR(1, 1)         ; sc_u16=R38
    S_LDG_E_128         R8,  R52, 0,  CTRL_WR(2, 1)         ; mu[0..3]
    S_LDG_E_128         R12, R52, 16, CTRL_WR(3, 2)         ; mu[4..7]
    S_F16_TO_F32_H0     R38, R38, CTRL_WAIT(2, 9)           ; sc_f32 (bar 1)
    S_FMUL_I            R38, R38, DIA_I8G64_F32_INV128, CTRL_ALU(4), PRED_P2
    S_IMAD_WIDE_U32_I   R48, R59, L1B_I8_TILE_BYTES, R48, CTRL_WAIT(1, 1) ; after bar 0+1
    S_IMAD_WIDE_U32_I   R46, R59, L1B_I8_TILE_BYTES, R46, CTRL_ALU(1)
    L1B_UNPACK_I8X8     R36, R37, R38, R23, R0, R1, R2, R3, R4, R5, R6, R7

    ; Center v[0..7] -= mu[0..7] & accumulate norm_sq
    S_FSUB_R            R0, R0, R8,  CTRL_WAIT(4, 1)        ; wait mu[0..3] bar 2
    S_FSUB_R            R1, R1, R9,  CTRL_ALU(1)
    S_FSUB_R            R2, R2, R10, CTRL_ALU(1)
    S_FSUB_R            R3, R3, R11, CTRL_ALU(1)
    S_FSUB_R            R4, R4, R12, CTRL_WAIT(8, 1)        ; wait mu[4..7] bar 3
    S_FSUB_R            R5, R5, R13, CTRL_ALU(1)
    S_FSUB_R            R6, R6, R14, CTRL_ALU(1)
    S_FSUB_R            R7, R7, R15, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R59, 1024, R52, CTRL_ALU(4)    ; mu_ptr += 256*4 (bars 2+3 waited!)

    S_FFMA_R            R57, R0, R0, R57, CTRL_ALU(4)
    S_FFMA_R            R57, R1, R1, R57, CTRL_ALU(4)
    S_FFMA_R            R57, R2, R2, R57, CTRL_ALU(4)
    S_FFMA_R            R57, R3, R3, R57, CTRL_ALU(4)
    S_FFMA_R            R57, R4, R4, R57, CTRL_ALU(4)
    S_FFMA_R            R57, R5, R5, R57, CTRL_ALU(4)
    S_FFMA_R            R57, R6, R6, R57, CTRL_ALU(4)
    S_FFMA_R            R57, R7, R7, R57, CTRL_ALU(4)

    ; Unnormalized 256-point Sylvester FWHT in-place on R0..R7 (uses bar 0)
    L1B_FWHT256_WARP    R0, R1, R2, R3, R4, R5, R6, R7, R18, R26, R27, R28, R29, P1

    ; Pack 8 sign words via VOTE (bit lane = (v[k] >= 0.0f)) -> R8..R11, R12..R15
    S_FSETP_R           CMP_GE, P3, R0, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P4, R1, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P5, R2, RZ, CTRL_YLD(12)
    S_VOTE_ANY          R8,  P6, P3, CTRL_ALU(1)
    S_VOTE_ANY          R9,  P6, P4, CTRL_ALU(1)
    S_VOTE_ANY          R10, P6, P5, CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P3, R3, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P4, R4, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P5, R5, RZ, CTRL_YLD(12)
    S_VOTE_ANY          R11, P6, P3, CTRL_ALU(1)
    S_VOTE_ANY          R12, P6, P4, CTRL_ALU(1)
    S_VOTE_ANY          R13, P6, P5, CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P3, R6, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GE, P4, R7, RZ, CTRL_YLD(12)
    S_VOTE_ANY          R14, P6, P3, CTRL_ALU(1)
    S_VOTE_ANY          R15, P6, P4, CTRL_ALU(6)

    ; Lane 0 writes chunk 2*sb (+0) and 2*sb+1 (+512)
    S_ISETP_U32_I       CMP_EQ, P1, R18, 0, CTRL_YLD(13)
    S_STG_E_128         R50, 0,   R8,  CTRL_RD(5, 1), PRED_P1
    S_STG_E_128         R50, 512, R12, CTRL_RD(5, 2), PRED_P1
    S_IMAD_WIDE_U32_I   R50, R59, 1024, R50, CTRL_WAIT(32, 1) ; wait bar 5 before advance!
    S_IADD3_I           R58, R58, 1, RZ, CTRL_ALU(6)
    S_BRA               .bix_sb_lp, PRED_PT, CTRL_ALU(5)

.bix_row_norm:
    ; Reduce norm_sq across warp, compute clamp(sqrt(norm_sq), 0, 65504) -> FP16
    S_NOP               CTRL_ALU(6)
    L1B_WARP_SUM_F32    R57, R26
    S_FSETP_R           CMP_GT, P1, R57, RZ, CTRL_ALU(1)    ; norm_sq > 0?
    S_MUFU              MUFU_RSQ, R26, R57, CTRL_WR(0, 4)   ; r0 = rsqrt(norm_sq)
    ; 1 Newton-Raphson step: r1 = r0 * (1.5 - 0.5 * x * r0^2)
    S_FMUL_R            R27, R26, R26, CTRL_WAIT(1, 4)      ; r0^2
    S_FMUL_I            R28, R57, L1B_F32_HALF, CTRL_ALU(4) ; 0.5 * x
    S_MOV_I             R29, L1B_F32_1P5, CTRL_ALU(6)
    S_FFMA_NEGA_R       R29, R28, R27, R29, CTRL_ALU(4)
    S_FMUL_R            R26, R26, R29, CTRL_ALU(4)          ; r1
    S_FMUL_R            R26, R57, R26, CTRL_ALU(6)          ; sqrt(norm_sq)
    S_FSEL_R            R26, R26, RZ, P1, CTRL_ALU(6)       ; 0-safe (avoid 0*inf=NaN)
    S_MOV_I             R27, L1B_F32_F16_MAX, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R27, CTRL_ALU(6)          ; clamp <= 65504.0f
    S_F2F_F16_F32       R26, R26, CTRL_WR(1, 4)

    S_ISETP_U32_I       CMP_EQ, P1, R18, 0, CTRL_WAIT_YLD(2, 13)
    S_MOV_C0            R30, 0x168, CTRL_ALU(1)             ; rn_f16_va
    S_MOV_C0            R31, 0x16c, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 27, R17, CTRL_ALU(4)       ; bm * 32
    S_IADD3_R           R27, R27, R56, RZ, CTRL_ALU(6)      ; row = bm*32 + r_local
    S_IMAD_WIDE_U32_I   R30, R27, 2, R30, CTRL_ALU(6)
    S_STG_E_U16         R30, 0, R26, CTRL_RD(5, 2), PRED_P1
    S_IADD3_I           R56, R56, 8, RZ, CTRL_WAIT(32, 6)
    S_BRA               .bix_row_lp, PRED_PT, CTRL_ALU(5)

.bix_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    L1B_PAD_256

; ============================================================================
; 3. k_lmh_1bit_quant_q_sm70 (Runtime: 20x256 FWHT + 2-bit uniform bit-planes)
;    grid = (B, 1, 1), block = 256 (8w), regs = 48 (max <= R43), smem = 0x5100
;    SMEM layout (20,736 B; supports K <= 5,120 = 20 super-blocks):
;      0x0000..0x4FFF: Hx_raw[n_sb][32 lanes][8 f32] (n_sb * 1024 B)
;      0x5000..0x501F: warp_sum_x[8]  f32
;      0x5020..0x503F: warp_sum_x2[8] f32
;      0x5040:         thresh         f32
;    cbuf0 ABI:
;      0x160 u64 q_bin_va     ([B, K_chunks, 2, 4 u32], K_chunks=K/128)
;      0x168 u64 x_f16_va     ([B, K] FP16)
;      0x170 u32 K            (multiple of 256, <= 5120)
;      0x174 u32 B            (1..16)
;      0x178 u32 thresh_c_f32 (0 -> default 1.32f = 0x3fa8f5c3)
; ============================================================================
align 256
k_lmh_1bit_quant_q_sm70:
    S_S2R               R16, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R17, SR_CTAID_X, CTRL_WR(1, 1)      ; b
    S_S2R               R18, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    S_MOV_C0            R20, 0x170, CTRL_ALU(1)             ; K
    S_MOV_C0            R21, 0x174, CTRL_ALU(6)             ; B
    S_ISETP_U32_R       CMP_GE, P0, R17, R21, CTRL_WAIT_YLD(7, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R19, R16, 5, CTRL_ALU(1)            ; wid (0..7)
    S_SHF_R_U32_I       R22, R20, 8, CTRL_ALU(1)            ; n_sb = K / 256
    S_MOV_I             R24, L1B_F32_ZERO, CTRL_ALU(1)      ; sum_x
    S_MOV_I             R25, L1B_F32_ZERO, CTRL_ALU(1)      ; sum_x2

    ; x_row_va (R30:31) = x_f16_va + (b * K + lane * 8) * 2
    S_MOV_C0            R30, 0x168, CTRL_ALU(1)
    S_MOV_C0            R31, 0x16c, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 29, R18, CTRL_ALU(6)       ; lane * 8
    S_IMAD_R            R26, R17, R20, R26, CTRL_ALU(6)     ; b*K + lane*8
    S_IMAD_WIDE_U32_I   R30, R26, 2, R30, CTRL_ALU(1)
    S_SHF_R_U32_2R      R36, RZ, 27, R18, CTRL_ALU(1)       ; lane * 32 (SMEM col off)
    S_MOV_R             R23, R19, CTRL_ALU(6)               ; sb = wid

    ; --- Pass 1: FWHT-256 + sum(Hx) + sum(Hx^2) + store Hx -> SMEM ---
.qq_p1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R23, R22, CTRL_YLD(13)
    S_BRA               .qq_stats, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R32, R23, 512, R30, CTRL_ALU(6)     ; x_ptr + sb*256*2
    S_LDG_E_128         R8,  R32, 0, CTRL_WR(0, 2)          ; 8 x FP16
    S_F16_TO_F32_H0     R0, R8,  CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R1, R8,  CTRL_ALU(1)
    S_F16_TO_F32_H0     R2, R9,  CTRL_ALU(1)
    S_F16_TO_F32_H1     R3, R9,  CTRL_ALU(1)
    S_F16_TO_F32_H0     R4, R10, CTRL_ALU(1)
    S_F16_TO_F32_H1     R5, R10, CTRL_ALU(1)
    S_F16_TO_F32_H0     R6, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R7, R11, CTRL_ALU(9)                ; HADD2.F32 -> FADD >= 9c

    L1B_FWHT256_WARP    R0, R1, R2, R3, R4, R5, R6, R7, R18, R26, R27, R28, R29, P1

    ; Store Hx -> SMEM[sb*1024 + lane*32]
    S_SHF_R_U32_2R      R26, RZ, 22, R23, CTRL_ALU(4)       ; sb * 1024
    S_IADD3_R           R26, R26, R36, RZ, CTRL_ALU(6)
    S_STS_128           R26, 0,  R0, CTRL_RD(5, 1)
    S_STS_128           R26, 16, R4, CTRL_RD(5, 1)

    ; Accumulate sum_x and sum_x2
    S_FADD_R            R24, R24, R0, CTRL_ALU(1)
    S_FFMA_R            R25, R0,  R0, R25, CTRL_ALU(3)
    S_FADD_R            R24, R24, R1, CTRL_ALU(1)
    S_FFMA_R            R25, R1,  R1, R25, CTRL_ALU(3)
    S_FADD_R            R24, R24, R2, CTRL_ALU(1)
    S_FFMA_R            R25, R2,  R2, R25, CTRL_ALU(3)
    S_FADD_R            R24, R24, R3, CTRL_ALU(1)
    S_FFMA_R            R25, R3,  R3, R25, CTRL_ALU(3)
    S_FADD_R            R24, R24, R4, CTRL_ALU(1)
    S_FFMA_R            R25, R4,  R4, R25, CTRL_ALU(3)
    S_FADD_R            R24, R24, R5, CTRL_ALU(1)
    S_FFMA_R            R25, R5,  R5, R25, CTRL_ALU(3)
    S_FADD_R            R24, R24, R6, CTRL_ALU(1)
    S_FFMA_R            R25, R6,  R6, R25, CTRL_ALU(3)
    S_FADD_R            R24, R24, R7, CTRL_ALU(1)
    S_FFMA_R            R25, R7,  R7, R25, CTRL_ALU(4)

    S_IADD3_I           R23, R23, 8, RZ, CTRL_WAIT(32, 6)   ; wait STS bar 5!
    S_BRA               .qq_p1_lp, PRED_PT, CTRL_ALU(5)

.qq_stats:
    S_NOP               CTRL_ALU(6)
    L1B_WARP_SUM_F32    R24, R26
    L1B_WARP_SUM_F32    R25, R26
    S_SHF_R_U32_2R      R26, RZ, 30, R19, CTRL_ALU(1)       ; wid * 4
    S_ISETP_U32_I       CMP_EQ, P1, R18, 0, CTRL_YLD(12)
    S_STS               R26, 0x5000, R24, CTRL_RD(5, 1), PRED_P1
    S_STS               R26, 0x5020, R25, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Thread 0 reduces 8 warps and computes thresh = c * sqrt(max(E[x^2] - E[x]^2, 1e-12))
    S_ISETP_U32_I       CMP_NE, P0, R16, 0, CTRL_YLD(13)
    S_BRA               .qq_p2_wait, PRED_P0, CTRL_ALU(5)

    S_LDS_128           R0, RZ, 0x5000, CTRL_WR(0, 1)
    S_LDS_128           R4, RZ, 0x5010, CTRL_WR(1, 1)
    S_LDS_128           R8,  RZ, 0x5020, CTRL_WR(2, 1)
    S_LDS_128           R12, RZ, 0x5030, CTRL_WR(3, 2)
    S_FADD_R            R0, R0, R4, CTRL_WAIT(3, 1)
    S_FADD_R            R1, R1, R5, CTRL_ALU(1)
    S_FADD_R            R2, R2, R6, CTRL_ALU(1)
    S_FADD_R            R3, R3, R7, CTRL_ALU(3)
    S_FADD_R            R0, R0, R2, CTRL_ALU(1)
    S_FADD_R            R1, R1, R3, CTRL_ALU(4)
    S_FADD_R            R24, R0, R1, CTRL_ALU(1)            ; total sum_x
    S_FADD_R            R8,  R8,  R12, CTRL_WAIT(12, 1)
    S_FADD_R            R9,  R9,  R13, CTRL_ALU(1)
    S_FADD_R            R10, R10, R14, CTRL_ALU(1)
    S_FADD_R            R11, R11, R15, CTRL_ALU(3)
    S_FADD_R            R8,  R8,  R10, CTRL_ALU(1)
    S_FADD_R            R9,  R9,  R11, CTRL_ALU(4)
    S_FADD_R            R25, R8,  R9,  CTRL_ALU(1)          ; total sum_x2

    L1B_INV_U32_F32     R26, R20, R27, R28                  ; 1.0f / K
    S_FMUL_R            R24, R24, R26, CTRL_ALU(1)          ; mean
    S_FMUL_R            R25, R25, R26, CTRL_ALU(4)          ; E[x^2]
    S_FFMA_NEGA_R       R25, R24, R24, R25, CTRL_ALU(1)     ; var = E[x^2] - mean^2
    S_MOV_I             R27, L1B_F32_EPS_1E12, CTRL_ALU(6)
    S_FMAX_R            R25, R25, R27, CTRL_ALU(6)          ; clamp >= 1e-12f
    S_MUFU              MUFU_RSQ, R26, R25, CTRL_WR(0, 4)   ; r0 = rsqrt(var)
    S_FMUL_R            R27, R26, R26, CTRL_WAIT(1, 4)
    S_FMUL_I            R28, R25, L1B_F32_HALF, CTRL_ALU(4)
    S_MOV_I             R29, L1B_F32_1P5, CTRL_ALU(6)
    S_FFMA_NEGA_R       R29, R28, R27, R29, CTRL_ALU(4)
    S_FMUL_R            R26, R26, R29, CTRL_ALU(4)          ; r1
    S_FMUL_R            R26, R25, R26, CTRL_ALU(1)          ; std = var * r1
    S_MOV_C0            R27, 0x178, CTRL_ALU(6)             ; thresh_c_f32
    S_ISETP_U32_I       CMP_NE, P1, R27, 0, CTRL_YLD(13)
    S_SEL_I             R27, R27, L1B_F32_1P32, P1, CTRL_ALU(6)
    S_FMUL_R            R26, R26, R27, CTRL_ALU(6)          ; thresh = c * std
    S_STS               RZ, 0x5040, R26, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.qq_p2_wait:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R37, RZ, 0x5040, CTRL_WR(0, 2)      ; thresh (bar 0)

    ; q_bin_row_va (R34:35) = q_bin_va + b * n_sb * 64
    S_MOV_C0            R34, 0x160, CTRL_ALU(1)
    S_MOV_C0            R35, 0x164, CTRL_ALU(1)
    S_IMAD_R            R26, R17, R22, RZ, CTRL_ALU(6)      ; b * n_sb
    S_IMAD_WIDE_U32_I   R34, R26, 64, R34, CTRL_ALU(1)
    S_MOV_R             R23, R19, CTRL_WAIT(1, 6)           ; sb = wid (wait thresh!)

    ; Helper to quantize 4 FP32 regs -> b0[4] (R8..R11) & b1[4] (R12..R15)
    %macro L1B_Q2_PACK4 4
        S_LOP3_I        R26, %1, 0x7fffffff, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I        R27, %2, 0x7fffffff, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I        R28, %3, 0x7fffffff, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I        R29, %4, 0x7fffffff, LOP3_AND, CTRL_ALU(4)
        ; k = 0, 1
        S_FSETP_R       CMP_GE, P1, %1,  RZ,  CTRL_ALU(1)
        S_FSETP_R       CMP_GE, P2, R26, R37, CTRL_ALU(1)
        S_FSETP_R       CMP_GE, P3, %2,  RZ,  CTRL_ALU(1)
        S_FSETP_R       CMP_GE, P4, R27, R37, CTRL_YLD(12)
        S_VOTE_ANY      R12, P6, P1, CTRL_ALU(1)            ; b1[0]
        S_VOTE_ANY      R26, P6, P2, CTRL_ALU(1)            ; big[0]
        S_VOTE_ANY      R13, P6, P3, CTRL_ALU(1)            ; b1[1]
        S_VOTE_ANY      R27, P6, P4, CTRL_ALU(4)            ; big[1]
        S_LOP3_R        R8,  R26, R12, L1B_LOP3_XNOR_AB, CTRL_ALU(1) ; b0[0]
        S_LOP3_R        R9,  R27, R13, L1B_LOP3_XNOR_AB, CTRL_ALU(1) ; b0[1]
        ; k = 2, 3
        S_FSETP_R       CMP_GE, P1, %3,  RZ,  CTRL_ALU(1)
        S_FSETP_R       CMP_GE, P2, R28, R37, CTRL_ALU(1)
        S_FSETP_R       CMP_GE, P3, %4,  RZ,  CTRL_ALU(1)
        S_FSETP_R       CMP_GE, P4, R29, R37, CTRL_YLD(12)
        S_VOTE_ANY      R14, P6, P1, CTRL_ALU(1)            ; b1[2]
        S_VOTE_ANY      R28, P6, P2, CTRL_ALU(1)            ; big[2]
        S_VOTE_ANY      R15, P6, P3, CTRL_ALU(1)            ; b1[3]
        S_VOTE_ANY      R29, P6, P4, CTRL_ALU(4)            ; big[3]
        S_LOP3_R        R10, R28, R14, L1B_LOP3_XNOR_AB, CTRL_ALU(1) ; b0[2]
        S_LOP3_R        R11, R29, R15, L1B_LOP3_XNOR_AB, CTRL_ALU(6) ; b0[3]
    %endmacro

    ; --- Pass 2: reload Hx from SMEM, pack b0/b1 bit-planes -> q_bin ---
.qq_p2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R23, R22, CTRL_YLD(13)
    S_BRA               .qq_done, PRED_P0, CTRL_ALU(5)

    S_SHF_R_U32_2R      R26, RZ, 22, R23, CTRL_ALU(4)       ; sb * 1024
    S_IADD3_R           R26, R26, R36, RZ, CTRL_ALU(6)
    S_LDS_128           R0, R26, 0,  CTRL_WR(0, 1)
    S_LDS_128           R4, R26, 16, CTRL_WR(1, 2)
    S_IMAD_WIDE_U32_I   R32, R23, 64, R34, CTRL_WAIT(3, 1)  ; q_bin + sb*64 (wait R0..R7 bars 0+1!)

    L1B_Q2_PACK4        R0, R1, R2, R3
    S_ISETP_U32_I       CMP_EQ, P5, R18, 0, CTRL_YLD(13)
    S_STG_E_128         R32, 0,  R8,  CTRL_RD(5, 1), PRED_P5 ; g=2*sb b0[0..3]
    S_STG_E_128         R32, 16, R12, CTRL_RD(5, 2), PRED_P5 ; g=2*sb b1[0..3]
    S_NOP               CTRL_WAIT(32, 1)                     ; wait bar 5 (STG) before reuse R8..R15

    L1B_Q2_PACK4        R4, R5, R6, R7
    S_STG_E_128         R32, 32, R8,  CTRL_RD(5, 1), PRED_P5 ; g=2*sb+1 b0[4..7]
    S_STG_E_128         R32, 48, R12, CTRL_RD(5, 2), PRED_P5 ; g=2*sb+1 b1[4..7]
    S_IADD3_I           R23, R23, 8, RZ, CTRL_WAIT(32, 6)
    S_BRA               .qq_p2_lp, PRED_PT, CTRL_ALU(5)

.qq_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    L1B_PAD_256

; ============================================================================
; 4. k_lmh_1bit_scan_q2_sm70 (HOT: 2-bit weighted Harley-Seal CSA Hamming scan)
;    grid = (ceil(M_tiles/8), ceil(B/7), 1), block = 256 (8w),
;    regs = 64 (max <= R60), smem = 0x2400 (7 * 40 * 32 = 8,960 B <= 9,216 B)
;    cbuf0 ABI:
;      0x160 u64 ord15_va     ([B, M_local] uint16 order-preserving 15-bit keys)
;      0x168 u64 w_bin_va     ([M_tiles, K_chunks, 32, 4 u32])
;      0x170 u64 rn_f16_va    ([M_local] IEEE binary16 row norms)
;      0x178 u64 q_bin_va     ([B, K_chunks, 2, 4 u32])
;      0x180 u32 M_tiles      (M_local / 32, e.g. 3880)
;      0x184 u32 K_chunks     (K / 128, e.g. 40, <= 40 for smem=0x2400)
;      0x188 u32 B            (1..32; ctaid.y handles slices of up to 7 tokens!)
; ============================================================================
; Merged weighted Harley-Seal CSA for 1 token (%1=r1, %2=r2, %3=acc4) on 4 weight
; words (R24..R27) against q_b0 (R32..R35) & q_b1 (R36..R39) loaded via bar 4.
; Invariant: h_w == popc(r1) + 2*popc(r2) + 4*acc4.
; Clobbers R21..R23, R32..R44, bars 1, 2, 3, 4. Advances R60 += R53 (q_tok_stride).
%macro L1B_SCAN_CSA_TOK 3
    S_LDS_128           R32, R60, 0,  CTRL_WR(4, 1)         ; q_b0[0..3]
    S_LDS_128           R36, R60, 16, CTRL_WR(4, 2)         ; q_b1[0..3]
    S_IADD3_R           R60, R60, R53, RZ, CTRL_WAIT(16, 1) ; wait bar 4 BEFORE advance R60!
    ; 8 XORs in-place (cur_w = R24..R27)
    S_LOP3_R            R32, R24, R32, LOP3_XOR, CTRL_ALU(1) ; d0
    S_LOP3_R            R33, R25, R33, LOP3_XOR, CTRL_ALU(1) ; d1
    S_LOP3_R            R34, R26, R34, LOP3_XOR, CTRL_ALU(1) ; d2
    S_LOP3_R            R35, R27, R35, LOP3_XOR, CTRL_ALU(1) ; d3
    S_LOP3_R            R36, R24, R36, LOP3_XOR, CTRL_ALU(1) ; e0
    S_LOP3_R            R37, R25, R37, LOP3_XOR, CTRL_ALU(1) ; e1
    S_LOP3_R            R38, R26, R38, LOP3_XOR, CTRL_ALU(1) ; e2
    S_LOP3_R            R39, R27, R39, LOP3_XOR, CTRL_ALU(1) ; e3
    ; Merged 3->2 CSA (wt-1 -> wt-2 -> wt-4)
    S_LOP3_3R           R40, %1,  R32, R33, L1B_LOP3_CSA_SUM,   CTRL_ALU(1) ; s1
    S_LOP3_3R           R41, %1,  R32, R33, L1B_LOP3_CSA_CARRY, CTRL_ALU(1) ; c2a
    S_LOP3_3R           R42, %2,  R36, R37, L1B_LOP3_CSA_SUM,   CTRL_ALU(1) ; t2a
    S_LOP3_3R           R32, %2,  R36, R37, L1B_LOP3_CSA_CARRY, CTRL_ALU(1) ; c4a
    S_LOP3_3R           %1,  R40, R34, R35, L1B_LOP3_CSA_SUM,   CTRL_ALU(1) ; r1_new
    S_LOP3_3R           R43, R40, R34, R35, L1B_LOP3_CSA_CARRY, CTRL_ALU(1) ; c2b
    S_LOP3_3R           R44, R38, R39, R41, L1B_LOP3_CSA_SUM,   CTRL_ALU(1) ; t2b
    S_LOP3_3R           R33, R38, R39, R41, L1B_LOP3_CSA_CARRY, CTRL_ALU(3) ; c4b
    S_LOP3_3R           %2,  R42, R44, R43, L1B_LOP3_CSA_SUM,   CTRL_ALU(1) ; r2_new
    S_LOP3_3R           R34, R42, R44, R43, L1B_LOP3_CSA_CARRY, CTRL_ALU(4) ; c4c
    ; 3 parallel XU POPCs on distinct bars 1, 2, 3 (zero xu-barrier-reuse!)
    S_POPC              R21, R32, CTRL_WR(1, 1)
    S_POPC              R22, R33, CTRL_WR(2, 1)
    S_POPC              R23, R34, CTRL_WR(3, 4)
    S_IADD3_R           %3,  %3,  R21, R22, CTRL_WAIT_YLD(14, 4)
    S_IADD3_R           %3,  %3,  R23, RZ,  CTRL_ALU(1)
%endmacro

; Finalize 1 token (%1=r1, %2=r2, %3=acc4, %4=tok_local_idx 0..6) -> STG.E.U16 ord15
; Inputs: R24=rn_f32, R25=three_K, R48:49=ord_row_ptr (for tok b_off+0), R58=M_local, R56=b_cnt
%macro L1B_SCAN_FIN_TOK 4
    S_ISETP_U32_I       CMP_LE, P0, R56, %4, CTRL_YLD(13)
    S_BRA               .sc_done, PRED_P0, CTRL_ALU(5)
    S_POPC              R21, %1, CTRL_WR(1, 1)
    S_POPC              R22, %2, CTRL_WR(2, 4)
    S_SHF_R_U32_2R      R22, RZ, 31, R22, CTRL_WAIT(6, 1)   ; popc(r2) << 1
    S_SHF_R_U32_2R      R23, RZ, 30, %3,  CTRL_ALU(4)       ; acc4 << 2
    S_IADD3_R           R21, R21, R22, R23, CTRL_ALU(4)     ; h_w
    S_SHF_R_U32_2R      R21, RZ, 31, R21, CTRL_ALU(4)       ; h_w << 1
    S_ISUB_R            R21, R25, R21, CTRL_ALU(4)          ; dot_i32 = 3*K - 2*h_w
    S_I2F_S32           R21, R21, CTRL_ALU(4)               ; exact FP32 (|dot| <= 15360)
    S_FMUL_R            R21, R21, R24, CTRL_ALU(6)          ; score_f32 = dot * rn
    ; Canonicalize -0.0 -> +0.0 & compute 15-bit order-preserving key
    S_ISETP_U32_I       CMP_NE, P1, R21, 0x80000000, CTRL_YLD(13)
    S_SEL_I             R21, R21, 0, P1, CTRL_ALU(6)
    S_ISETP_S32_I       CMP_LT, P1, R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0xffffffff, CTRL_YLD(12)
    S_SEL_I             R22, R22, 0x80000000, P1, CTRL_ALU(6)
    S_LOP3_R            R21, R21, R22, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R21, R21, 17, CTRL_ALU(6)           ; ord15 in [63..32704]
    S_STG_E_U16         R48, 0, R21, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R48, R58, 2, R48, CTRL_WAIT(32, 1)  ; next token row (+M_local*2 B)
%endmacro

align 256
k_lmh_1bit_scan_q2_sm70:
    S_S2R               R40, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(1, 1)      ; tile_grp
    S_S2R               R57, SR_CTAID_Y, CTRL_WR(2, 1)      ; b_grp
    S_S2R               R55, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R50, 0x180, CTRL_ALU(1)             ; M_tiles
    S_MOV_C0            R51, 0x184, CTRL_ALU(1)             ; K_chunks
    S_MOV_C0            R56, 0x188, CTRL_ALU(6)             ; B
    S_NOP               CTRL_WAIT(15, 1)

    S_IMAD_I            R57, R57, 7, RZ, CTRL_ALU(6)        ; b_off = b_grp * 7
    S_ISETP_U32_R       CMP_GE, P0, R57, R56, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISUB_R            R56, R56, R57, CTRL_ALU(4)          ; rem = B - b_off
    S_IMIN_S32_I        R56, R56, 7, CTRL_ALU(6)            ; b_cnt = min(rem, 7) in 1..7

    ; Cooperative load q_bin[b_off .. b_off+b_cnt-1, 0..K_chunks-1, 0..1] -> SMEM
    ; MUST run on ALL 8 warps before any warp exits on t_idx >= M_tiles!
    S_MOV_C0            R46, 0x178, CTRL_ALU(1)             ; q_bin_va
    S_MOV_C0            R47, 0x17c, CTRL_ALU(1)
    S_SHF_R_U32_2R      R53, RZ, 27, R51, CTRL_ALU(6)       ; q_tok_stride = K_chunks * 32 B
    S_IMAD_R            R42, R57, R53, RZ, CTRL_ALU(6)      ; b_off * q_tok_stride
    S_IMAD_WIDE_U32_I   R46, R42, 1, R46, CTRL_ALU(1)       ; q_src_base
    S_IMAD_R            R43, R56, R51, RZ, CTRL_ALU(6)      ; b_cnt * K_chunks
    S_SHF_R_U32_2R      R43, RZ, 31, R43, CTRL_ALU(1)       ; total_vecs = b_cnt * K_chunks * 2
    S_MOV_R             R44, R40, CTRL_ALU(6)               ; vi = tid

.sc_qload:
    S_ISETP_U32_R       CMP_GE, P0, R44, R43, CTRL_YLD(13)
    S_BRA               .sc_qdone, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R48, R44, 16, R46, CTRL_ALU(6)
    S_LDG_E_128         R32, R48, 0, CTRL_WR(0, 1)
    S_SHF_R_U32_2R      R42, RZ, 28, R44, CTRL_ALU(6)       ; vi * 16
    S_STS_128           R42, 0, R32, CTRL_RD_WAIT(5, 1, 2)
    S_IADD3_I           R44, R44, 256, RZ, CTRL_WAIT(32, 6)
    S_BRA               .sc_qload, PRED_PT, CTRL_ALU(5)

.sc_qdone:
    S_BAR_SYNC          CTRL_ALU(6)

    ; Now safe for OOB warps (t_idx >= M_tiles) to exit!
    S_SHF_R_U32_I       R42, R40, 5, CTRL_ALU(6)            ; wid (0..7)
    S_IMAD_I            R54, R41, 8, R42, CTRL_ALU(6)       ; t_idx = tile_grp*8 + wid
    S_ISETP_U32_R       CMP_GE, P0, R54, R50, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_2R      R58, RZ, 27, R50, CTRL_ALU(1)       ; M_local = M_tiles * 32
    S_MOV_I             R59, 1, CTRL_ALU(1)

    ; w_ptr (R46:47) = w_bin_va + t_idx * K_chunks * 512 + lane * 16
    S_MOV_C0            R46, 0x168, CTRL_ALU(1)
    S_MOV_C0            R47, 0x16c, CTRL_ALU(1)
    S_IMAD_R            R42, R54, R51, RZ, CTRL_ALU(6)      ; t_idx * K_chunks
    S_IMAD_WIDE_U32_I   R46, R42, 512, R46, CTRL_ALU(1)
    S_SHF_R_U32_2R      R43, RZ, 28, R55, CTRL_ALU(6)       ; lane * 16
    S_IMAD_WIDE_U32_I   R46, R43, 1, R46, CTRL_ALU(6)

    ; Zero 7 x (r1, r2, acc4) = R0..R20
    %assign _zr 0
    %rep 21
        S_MOV_I         _zr, 0, CTRL_ALU(1)
        %assign _zr (_zr + 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R51, 0, CTRL_YLD(13)
    S_BRA               .sc_ep, PRED_P0, CTRL_ALU(5)

    ; Prefetch chunk 0 of W_bin (512 B coalesced LDG.E.128.EF -> R28..R31, bar 0)
    S_LDG_E_128_EF      R28, R46, 0, CTRL_WR(0, 1)
    S_MOV_I             R50, 0, CTRL_ALU(1)                 ; g = 0
    S_MOV_I             R52, 0, CTRL_ALU(6)                 ; q_smem_g = g * 32

    ; Precompute uniform predicates for b_cnt == 7 fast path!
    S_ISETP_U32_I       CMP_EQ, P1, R56, 7, CTRL_YLD(13)
    S_BRA               .sc_klp_b7, PRED_P1, CTRL_ALU(5)

    ; --- Generic B_tile in 1..6 loop ---
.sc_klp_gen:
    S_MOV_R             R24, R28, CTRL_WAIT_YLD(1, 1)       ; wait bar 0
    S_MOV_R             R25, R29, CTRL_ALU(1)
    S_MOV_R             R26, R30, CTRL_ALU(1)
    S_MOV_R             R27, R31, CTRL_ALU(1)
    S_IADD3_I           R50, R50, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P5, R50, R51, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R59, 512, R46, CTRL_YLD(12)    ; safe after bar 0 waited!
    S_LDG_E_128_EF      R28, R46, 0, CTRL_WR(0, 1), PRED_P5 ; prefetch g+1
    S_MOV_R             R60, R52, CTRL_ALU(6)

    L1B_SCAN_CSA_TOK    R0,  R1,  R2
    S_ISETP_U32_I       CMP_LE, P0, R56, 1, CTRL_YLD(13)
    S_BRA               .sc_gen_nxt, PRED_P0, CTRL_ALU(5)
    L1B_SCAN_CSA_TOK    R3,  R4,  R5
    S_ISETP_U32_I       CMP_LE, P0, R56, 2, CTRL_YLD(13)
    S_BRA               .sc_gen_nxt, PRED_P0, CTRL_ALU(5)
    L1B_SCAN_CSA_TOK    R6,  R7,  R8
    S_ISETP_U32_I       CMP_LE, P0, R56, 3, CTRL_YLD(13)
    S_BRA               .sc_gen_nxt, PRED_P0, CTRL_ALU(5)
    L1B_SCAN_CSA_TOK    R9,  R10, R11
    S_ISETP_U32_I       CMP_LE, P0, R56, 4, CTRL_YLD(13)
    S_BRA               .sc_gen_nxt, PRED_P0, CTRL_ALU(5)
    L1B_SCAN_CSA_TOK    R12, R13, R14
    S_ISETP_U32_I       CMP_LE, P0, R56, 5, CTRL_YLD(13)
    S_BRA               .sc_gen_nxt, PRED_P0, CTRL_ALU(5)
    L1B_SCAN_CSA_TOK    R15, R16, R17

.sc_gen_nxt:
    S_IADD3_I           R52, R52, 32, RZ, CTRL_ALU(4)
    S_BRA               .sc_klp_gen, PRED_P5, CTRL_ALU(5)
    S_BRA               .sc_ep, PRED_PT, CTRL_ALU(5)

    ; --- Fast Branchless B_tile == 7 loop (DFlash2 B=7 & jspec full slices) ---
.sc_klp_b7:
    S_MOV_R             R24, R28, CTRL_WAIT_YLD(1, 1)
    S_MOV_R             R25, R29, CTRL_ALU(1)
    S_MOV_R             R26, R30, CTRL_ALU(1)
    S_MOV_R             R27, R31, CTRL_ALU(1)
    S_IADD3_I           R50, R50, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P5, R50, R51, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R59, 512, R46, CTRL_YLD(12)
    S_LDG_E_128_EF      R28, R46, 0, CTRL_WR(0, 1), PRED_P5
    S_MOV_R             R60, R52, CTRL_ALU(6)

    L1B_SCAN_CSA_TOK    R0,  R1,  R2
    L1B_SCAN_CSA_TOK    R3,  R4,  R5
    L1B_SCAN_CSA_TOK    R6,  R7,  R8
    L1B_SCAN_CSA_TOK    R9,  R10, R11
    L1B_SCAN_CSA_TOK    R12, R13, R14
    L1B_SCAN_CSA_TOK    R15, R16, R17
    L1B_SCAN_CSA_TOK    R18, R19, R20

    S_IADD3_I           R52, R52, 32, RZ, CTRL_ALU(4)
    S_BRA               .sc_klp_b7, PRED_P5, CTRL_ALU(5)

.sc_ep:
    ; Drain static bar 0 (0-cycle at runtime since last prefetch PRED_P5 was false!)
    ; Load rn_f16[row] -> R24 (FP32); compute three_K = K_chunks * 384 -> R25
    S_SHF_R_U32_2R      R42, RZ, 27, R54, CTRL_WAIT(1, 4)   ; t_idx * 32
    S_IADD3_R           R42, R42, R55, RZ, CTRL_ALU(6)      ; row = t_idx*32 + lane
    S_MOV_C0            R46, 0x170, CTRL_ALU(1)             ; rn_f16_va
    S_MOV_C0            R47, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R42, 2, R46, CTRL_ALU(6)
    S_LDG_E_U16         R24, R46, 0, CTRL_WR(0, 1)
    S_IMAD_I            R25, R51, 384, RZ, CTRL_ALU(1)      ; 3 * K = K_chunks * 384
    ; ord_row_ptr (R48:49) = ord15_va + (b_off * M_local + row) * 2
    S_MOV_C0            R48, 0x160, CTRL_ALU(1)
    S_MOV_C0            R49, 0x164, CTRL_ALU(6)
    S_IMAD_R            R43, R57, R58, R42, CTRL_ALU(6)     ; b_off*M_local + row
    S_IMAD_WIDE_U32_I   R48, R43, 2, R48, CTRL_ALU(1)
    S_F16_TO_F32_H0     R24, R24, CTRL_WAIT(1, 9)           ; wait rn_f16 bar 0!

    L1B_SCAN_FIN_TOK    R0,  R1,  R2,  0
    L1B_SCAN_FIN_TOK    R3,  R4,  R5,  1
    L1B_SCAN_FIN_TOK    R6,  R7,  R8,  2
    L1B_SCAN_FIN_TOK    R9,  R10, R11, 3
    L1B_SCAN_FIN_TOK    R12, R13, R14, 4
    L1B_SCAN_FIN_TOK    R15, R16, R17, 5
    L1B_SCAN_FIN_TOK    R18, R19, R20, 6

.sc_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    L1B_PAD_256

; ============================================================================
; 5. k_lmh_1bit_part_topk_sm70 (Zero-atomic exact per-warp Top-4 from ord15)
;    grid = (grid_x, B, 1) [prod grid_x=80 -> 80*8*4 = 2,560 cands/tok],
;    block = 256 (8w), regs = 48 (max <= R31), smem = 0x0
;    cbuf0 ABI:
;      0x160 u64 part_cands_va ([B, grid_x * 32] packed u32 = (ord15<<17)|row; 0=empty)
;      0x168 u64 ord15_va      ([B, M_local] uint16)
;      0x170 u32 M_local       (e.g. 124160, < 131072 = 2^17)
;      0x174 u32 grid_x        (e.g. 80)
;      0x178 u32 B             (1..16)
;    Note: Valid rows clamp ord15 = max(ord15, 1) so 0x00000000 is unambiguously
;          empty (all finite/inf IEEE-754 FP32 already have ord15 in [63..32704]).
; ============================================================================
align 256
k_lmh_1bit_part_topk_sm70:
    S_S2R               R10, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R11, SR_CTAID_X, CTRL_WR(1, 1)      ; bx
    S_S2R               R12, SR_CTAID_Y, CTRL_WR(2, 1)      ; b
    S_S2R               R13, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)             ; M_local
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)             ; grid_x
    S_MOV_C0            R16, 0x178, CTRL_ALU(6)             ; B
    S_NOP               CTRL_WAIT(15, 1)
    S_ISETP_U32_R       CMP_GE, P0, R11, R15, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R12, R16, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; ord_row_va (R20:21) = ord15_va + b * M_local * 2
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_IMAD_R            R17, R12, R14, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R17, 2, R20, CTRL_ALU(1)

    ; stride (R18) = grid_x * 256; row (R19) = bx * 256 + tid
    S_SHF_R_U32_2R      R18, RZ, 24, R15, CTRL_ALU(1)
    S_IMAD_I            R19, R11, 256, R10, CTRL_ALU(1)
    ; Per-lane exact Top-4 (t0 >= t1 >= t2 >= t3, unsigned u32)
    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(6)

.pt_lp:
    S_ISETP_U32_R       CMP_GE, P0, R19, R14, CTRL_YLD(13)
    S_BRA               .pt_ext, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R22, R19, 2, R20, CTRL_ALU(6)
    S_LDG_E_U16         R24, R22, 0, CTRL_WR(0, 2)          ; ord15
    S_ISETP_U32_I       CMP_NE, P1, R24, 0, CTRL_WAIT_YLD(1, 13)
    S_SEL_I             R24, R24, 1, P1, CTRL_ALU(4)        ; max(ord15, 1) so 0 == empty
    S_SHF_R_U32_2R      R24, RZ, 15, R24, CTRL_ALU(4)       ; ord15 << 17
    S_LOP3_R            R24, R24, R19, LOP3_OR, CTRL_ALU(4) ; cand = (ord15<<17) | row

    ; Insert cand into sorted descending (R0, R1, R2, R3) via 4 compare-swaps
    S_ISETP_U32_R       CMP_GT, P1, R24, R0, CTRL_YLD(13)
    S_SEL_R             R25, R0,  R24, P1, CTRL_ALU(1)
    S_SEL_R             R0,  R24, R0,  P1, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_GT, P1, R25, R1, CTRL_YLD(13)
    S_SEL_R             R24, R1,  R25, P1, CTRL_ALU(1)
    S_SEL_R             R1,  R25, R1,  P1, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_GT, P1, R24, R2, CTRL_YLD(13)
    S_SEL_R             R25, R2,  R24, P1, CTRL_ALU(1)
    S_SEL_R             R2,  R24, R2,  P1, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_GT, P1, R25, R3, CTRL_YLD(13)
    S_SEL_R             R3,  R25, R3,  P1, CTRL_ALU(1)

    S_IADD3_R           R19, R19, R18, RZ, CTRL_ALU(6)
    S_BRA               .pt_lp, PRED_PT, CTRL_ALU(5)

.pt_ext:
    ; Extract exact warp-wide Top-4 across all 32 lanes' (R0..R3) -> R4..R7
    %macro L1B_PT_POP 1
        S_MOV_R         %1, R0, CTRL_ALU(6)
        L1B_WARP_MAX_U32 %1, R25, P2
        ; Unique winning lane (row in low 17 bits is unique, and %1 != 0) shifts R0<-R1<-R2<-R3<-0
        S_ISETP_U32_R   CMP_EQ, P1, R0, %1, CTRL_ALU(1)
        S_ISETP_U32_I   CMP_NE, P2, %1, 0,  CTRL_YLD(12)
        S_SEL_I         R26, R27, 0, P1, CTRL_ALU(1)
        S_SEL_I         R28, R27, 0, P2, CTRL_ALU(4)
        S_LOP3_R        R26, R26, R28, LOP3_AND, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, P1, R26, 0, CTRL_YLD(13)
        S_SEL_R         R0, R1, R0, P1, CTRL_ALU(1)
        S_SEL_R         R1, R2, R1, P1, CTRL_ALU(1)
        S_SEL_R         R2, R3, R2, P1, CTRL_ALU(1)
        S_SEL_R         R3, RZ, R3, P1, CTRL_ALU(4)
    %endmacro

    S_MOV_I             R27, 1, CTRL_ALU(1)
    L1B_PT_POP          R4
    L1B_PT_POP          R5
    L1B_PT_POP          R6
    L1B_PT_POP          R7

    ; Lane 0 writes 4 u32s (STG.E.128) -> part_cands[b, (bx*8 + wid)*4]
    S_ISETP_U32_I       CMP_NE, P0, R13, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R17, R10, 5, CTRL_ALU(6)            ; wid (0..7)
    S_IMAD_I            R17, R11, 8, R17, CTRL_ALU(6)       ; warp_global = bx*8 + wid
    S_SHF_R_U32_2R      R18, RZ, 29, R15, CTRL_ALU(6)       ; grid_x * 8 (warps per tok)
    S_IMAD_R            R17, R12, R18, R17, CTRL_ALU(6)     ; b*(grid_x*8) + warp_global
    S_MOV_C0            R20, 0x160, CTRL_ALU(1)
    S_MOV_C0            R21, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R17, 16, R20, CTRL_ALU(6)      ; * 16 B (4 u32)
    S_STG_E_128         R20, 0, R4, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    L1B_PAD_256

; ============================================================================
; 6. k_lmh_1bit_bsearch_sel_sm70 (Zero-atomic 15-step binary search + compact)
;    grid = (B, 1, 1), block = 256 (8w), regs = 48 (max <= R37), smem = 0x100
;    Holds up to 2,560 packed u32 candidates in registers R0..R9 (10 per thread;
;    0 global loads during all 15 search steps & both compaction passes!).
;    cbuf0 ABI:
;      0x160 u64 out_idx_va    ([B, kg] u32 local row indices; 0xFFFFFFFF if n_valid<kg)
;      0x168 u64 part_cands_va ([B, n_cand] packed u32 = (ord15<<17)|row; 0=empty)
;      0x170 u32 n_cand        (<= 2560, e.g. 80*32 = 2560)
;      0x174 u32 kg            (e.g. 256 or 512)
;      0x178 u32 B             (1..16)
; ============================================================================
align 256
k_lmh_1bit_bsearch_sel_sm70:
    S_S2R               R10, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R11, SR_CTAID_X, CTRL_WR(1, 1)      ; b
    S_S2R               R12, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)             ; n_cand
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)             ; kg
    S_MOV_C0            R16, 0x178, CTRL_ALU(6)             ; B
    S_ISETP_U32_R       CMP_GE, P0, R11, R16, CTRL_WAIT_YLD(7, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R13, R10, 5, CTRL_ALU(1)            ; wid (0..7)
    S_MOV_I             R17, 1, CTRL_ALU(6)
    ; lane_mask_lt (R18) = (1 << lane) - 1
    S_SHF_L_U32_R       R18, R17, R12, RZ, CTRL_ALU(4)
    S_IADD3_I           R18, R18, -1, RZ, CTRL_ALU(1)
    S_SHF_R_U32_2R      R19, RZ, 30, R13, CTRL_ALU(1)       ; wid * 4 (SMEM offset)

    ; cand_row_va (R20:21) = part_cands_va + b * n_cand * 4
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_IMAD_R            R24, R11, R14, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R24, 4, R20, CTRL_ALU(1)

    ; Load up to 10 packed u32 candidates per thread into R0..R9 (0 if OOB)
    %assign _cj 0
    %rep 10
        S_IADD3_I       R24, R10, (_cj * 256), RZ, CTRL_ALU(5)
        S_ISETP_U32_R   CMP_LT, P1, R24, R14, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R26, R24, 4, R20, CTRL_ALU(1)
        S_MOV_I         _cj, 0, CTRL_YLD(11)
        S_LDG_E         _cj, R26, 0, CTRL_WR(0, 2), PRED_P1
        S_NOP           CTRL_WAIT(1, 1)
        %assign _cj (_cj + 1)
    %endrep

    ; 15-step bit-by-bit binary search on T_sh in [0x00000000 .. 0xFFFE0000]
    ; Maintains invariant: count(valid c >= T_sh) >= kg (whenever n_valid >= kg).
    S_MOV_I             R22, 0, CTRL_ALU(1)                 ; T_sh
    S_MOV_I             R23, 0x80000000, CTRL_ALU(6)        ; try_bit = 1 << 31

.bs_lp:
    S_ISETP_U32_I       CMP_LT, P0, R23, 0x00020000, CTRL_YLD(13)
    S_BRA               .bs_done, PRED_P0, CTRL_ALU(5)

    S_LOP3_R            R24, R22, R23, LOP3_OR, CTRL_ALU(4) ; try_sh = T_sh | try_bit
    S_MOV_I             R25, 0, CTRL_ALU(1)                 ; warp_cnt = 0

    ; Count c_j >= try_sh across all 10 regs using VOTE + 2-wide POPC!
    %macro L1B_BS_CNT2 2
        S_ISETP_U32_R   CMP_GE, P1, %1, R24, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GE, P2, %2, R24, CTRL_YLD(12)
        S_VOTE_ANY      R26, P6, P1, CTRL_ALU(1)
        S_VOTE_ANY      R27, P6, P2, CTRL_ALU(4)
        S_POPC          R28, R26, CTRL_WR(0, 1)
        S_POPC          R29, R27, CTRL_WR(1, 4)
        S_IADD3_R       R25, R25, R28, R29, CTRL_WAIT(3, 4)
    %endmacro
    L1B_BS_CNT2         R0, R1
    L1B_BS_CNT2         R2, R3
    L1B_BS_CNT2         R4, R5
    L1B_BS_CNT2         R6, R7
    L1B_BS_CNT2         R8, R9

    S_ISETP_U32_I       CMP_EQ, P1, R12, 0, CTRL_YLD(13)
    S_STS               R19, 0x00, R25, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Broadcast-read all 8 warp counts (0 bank conflicts!) & sum
    S_LDS_128           R28, RZ, 0x00, CTRL_WR(0, 1)
    S_LDS_128           R32, RZ, 0x10, CTRL_WR(1, 2)
    S_IADD3_R           R25, R28, R29, R30, CTRL_WAIT(1, 1)
    S_IADD3_R           R26, R32, R33, R34, CTRL_WAIT(2, 4)
    S_IADD3_R           R25, R25, R31, R35, CTRL_ALU(4)
    S_IADD3_R           R25, R25, R26, RZ,  CTRL_ALU(4)     ; tot
    S_ISETP_U32_R       CMP_GE, P1, R25, R15, CTRL_YLD(13)  ; tot >= kg?
    S_SEL_R             R22, R24, R22, P1, CTRL_ALU(1)      ; if yes, T_sh = try_sh
    S_SHF_R_U32_I       R23, R23, 1, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)                         ; protect SMEM[0..31] reuse
    S_BRA               .bs_lp, PRED_PT, CTRL_ALU(5)

.bs_done:
    ; out_row_va (R20:21) = out_idx_va + b * kg * 4
    S_MOV_C0            R20, 0x160, CTRL_ALU(1)
    S_MOV_C0            R21, 0x164, CTRL_ALU(1)
    S_IMAD_R            R24, R11, R15, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R24, 4, R20, CTRL_ALU(1)
    S_SHF_R_U32_I       R22, R22, 17, CTRL_ALU(1)           ; T = T_sh >> 17 (0..32767)
    S_MOV_I             R23, 0, CTRL_ALU(6)                 ; out_pos base = 0

    ; Helper: 1-chunk ballot+POPC deterministic prefix compaction of register %1
    ; %2 = CMP_GT (pass 1) or CMP_EQ (pass 2)
    %macro L1B_BS_EMIT 2
        S_SHF_R_U32_I   R24, %1, 17, CTRL_ALU(4)            ; ord15
        S_ISETP_U32_R   %2,     P1, R24, R22, CTRL_ALU(1)
        S_ISETP_U32_I   CMP_NE, P2, %1,  0,   CTRL_YLD(12)  ; valid != 0
        S_SEL_I         R25, R17, 0, P1, CTRL_ALU(1)
        S_SEL_I         R26, R17, 0, P2, CTRL_ALU(4)
        S_LOP3_R        R25, R25, R26, LOP3_AND, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, P1, R25, 0, CTRL_YLD(13)    ; P1 = keep
        S_VOTE_ANY      R25, P6, P1, CTRL_ALU(4)            ; ballot
        S_LOP3_R        R26, R25, R18, LOP3_AND, CTRL_ALU(4) ; ballot & lane_mask_lt
        S_POPC          R27, R25, CTRL_WR(0, 1)             ; warp_cnt
        S_POPC          R28, R26, CTRL_WR(1, 4)             ; lane_rank
        S_ISETP_U32_I   CMP_EQ, P2, R12, 0, CTRL_WAIT_YLD(1, 13)
        S_STS           R19, 0x00, R27, CTRL_RD(5, 2), PRED_P2
        S_BAR_SYNC      CTRL_WAIT(32, 6)
        ; Compute exclusive prefix sum warp_off (R29) & chunk_tot (R30) in SMEM[0..31]
        S_LDS_128       R32, RZ, 0x00, CTRL_WR(2, 1)
        S_LDS_128       R36, RZ, 0x10, CTRL_WR(3, 2)
        S_MOV_I         R29, 0, CTRL_WAIT(4, 1)
        S_ISETP_U32_I   CMP_GT, P2, R13, 0, CTRL_YLD(13)
        S_IADD3_R       R29, R29, R32, RZ, CTRL_ALU(4), PRED_P2
        S_ISETP_U32_I   CMP_GT, P2, R13, 1, CTRL_YLD(13)
        S_IADD3_R       R29, R29, R33, RZ, CTRL_ALU(4), PRED_P2
        S_ISETP_U32_I   CMP_GT, P2, R13, 2, CTRL_YLD(13)
        S_IADD3_R       R29, R29, R34, RZ, CTRL_ALU(4), PRED_P2
        S_ISETP_U32_I   CMP_GT, P2, R13, 3, CTRL_WAIT_YLD(8, 13)
        S_IADD3_R       R29, R29, R35, RZ, CTRL_ALU(4), PRED_P2
        S_ISETP_U32_I   CMP_GT, P2, R13, 4, CTRL_YLD(13)
        S_IADD3_R       R29, R29, R36, RZ, CTRL_ALU(4), PRED_P2
        S_ISETP_U32_I   CMP_GT, P2, R13, 5, CTRL_YLD(13)
        S_IADD3_R       R29, R29, R37, RZ, CTRL_ALU(4), PRED_P2
        S_ISETP_U32_I   CMP_GT, P2, R13, 6, CTRL_YLD(13)
        S_IADD3_R       R29, R29, R38, RZ, CTRL_ALU(4), PRED_P2
        S_IADD3_R       R30, R32, R33, R34, CTRL_ALU(1)
        S_IADD3_R       R31, R36, R37, R38, CTRL_ALU(4)
        S_IADD3_R       R30, R30, R35, R39, CTRL_ALU(4)
        S_IADD3_R       R30, R30, R31, RZ,  CTRL_ALU(1)     ; chunk_tot
        ; pos = out_pos + warp_off + lane_rank; store if keep && (pos < kg)
        S_IADD3_R       R29, R23, R29, R28, CTRL_WAIT(2, 4) ; wait lane_rank bar 1
        S_ISETP_U32_R   CMP_LT, P2, R29, R15, CTRL_YLD(13)
        S_SEL_I         R25, R17, 0, P1, CTRL_ALU(1)
        S_SEL_I         R26, R17, 0, P2, CTRL_ALU(4)
        S_LOP3_R        R25, R25, R26, LOP3_AND, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, P2, R25, 0, CTRL_ALU(1)
        S_LOP3_I        R24, %1, 0x1ffff, LOP3_AND, CTRL_ALU(1) ; row
        S_IMAD_WIDE_U32_I R26, R29, 4, R20, CTRL_YLD(11)
        S_STG_E         R26, 0, R24, CTRL_RD(5, 2), PRED_P2
        S_IADD3_R       R23, R23, R30, RZ, CTRL_WAIT(32, 1)
        S_BAR_SYNC      CTRL_ALU(6)
    %endmacro

    ; Pass 1: strictly ord15 > T
    %assign _ej 0
    %rep 10
        L1B_BS_EMIT     _ej, CMP_GT
        %assign _ej (_ej + 1)
    %endrep

    ; Pass 2: ord15 == T (fills remaining up to exact kg)
    %assign _ej 0
    %rep 10
        S_ISETP_U32_R   CMP_GE, P0, R23, R15, CTRL_YLD(13)
        S_BRA           .bs_fill, PRED_P0, CTRL_ALU(5)
        L1B_BS_EMIT     _ej, CMP_EQ
        %assign _ej (_ej + 1)
    %endrep

.bs_fill:
    ; If n_valid < kg (e.g. tiny synthetic test), fill remaining with 0xFFFFFFFF sentinel
    S_IADD3_R           R24, R23, R10, RZ, CTRL_ALU(4)
    S_MOV_I             R25, 0xffffffff, CTRL_ALU(6)
.bs_fill_lp:
    S_ISETP_U32_R       CMP_GE, P0, R24, R15, CTRL_YLD(13)
    S_BRA               .bs_exit, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R26, R24, 4, R20, CTRL_ALU(6)
    S_STG_E             R26, 0, R25, CTRL_RD(5, 2)
    S_IADD3_I           R24, R24, 256, RZ, CTRL_WAIT(32, 6)
    S_BRA               .bs_fill_lp, PRED_PT, CTRL_ALU(5)

.bs_exit:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    L1B_PAD_256

; ============================================================================
; 7. k_lmh_1bit_rerank_i8g64_sm70 (4-Row Overlapped Exact QT_I8G64_RD32 Rerank)
;    grid = (ceil(kg/4), B, 1), block = 32 (1w = 4 rows/CTA for ideal 80-SM
;    load balance!), regs = 64 (max <= R60), smem = 0x0
;    cbuf0 ABI:
;      0x160 u64 out_logits_va    ([B, kg] FP32)
;      0x168 u64 w_i8g64_va       (QT_I8G64_RD32 local shard)
;      0x170 u64 x_f16_va         ([B, K] FP16)
;      0x178 u64 shortlist_idx_va ([B, kg] u32 per-token local row indices)
;      0x180 u32 K                (multiple of 256, e.g. 5120)
;      0x184 u32 kg               (e.g. 256 or 512)
;      0x188 u32 B                (1..16)
;      0x18c u32 M_local          (124160; rows >= M_local score -inf)
;      0x2e8 u32 i8g64_v2_flag    (0=v1, !=0=v2/v3 -> exact FP32 * 2^-7)
; ============================================================================
; Setup 1 rerank row: q_ptr=%1, sc_ptr=%2, row offset j=%3 (0..3)
; Inputs: R26=base_idx, R27=kg, R29=n_sb, R56=M_local, R12:13=w_i8g64_va,
;         R14:15=idx_row_va, R16=sub*1024+w*8, R17=8192+grp*64, R28=invalid_mask
%macro L1B_RR_SETUP_ROW 3
    S_IADD3_I           R32, R26, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R32, R27, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R32, 4, R14, CTRL_ALU(1)
    S_MOV_I             R33, 0xffffffff, CTRL_YLD(11)
    S_LDG_E             R33, R34, 0, CTRL_WR(0, 2), PRED_P0
    S_ISETP_U32_R       CMP_LT, P1, R33, R56, CTRL_WAIT_YLD(1, 13)
    S_LOP3_I            R28, R28, (1 << %3), LOP3_OR, CTRL_ALU(1), PRED_NP1
    S_SEL_I             R33, R33, 0, P1, CTRL_ALU(4)
    S_SHF_R_U32_I       R34, R33, 5, CTRL_ALU(1)            ; bm = row >> 5
    S_LOP3_I            R35, R33, 31, LOP3_AND, CTRL_ALU(4) ; r_in_tile
    L1B_CALC_WROW       R36, R35, R37, R38, R39             ; slot
    S_IMAD_R            R34, R34, R29, RZ, CTRL_ALU(6)      ; bm * n_sb
    S_IMAD_WIDE_U32_I   %1,  R34, L1B_I8_TILE_BYTES, R12, CTRL_ALU(1)
    S_SHF_R_U32_2R      R37, RZ, 27, R36, CTRL_ALU(1)       ; slot * 32
    S_SHF_R_U32_2R      R38, RZ, 31, R36, CTRL_ALU(4)       ; slot * 2
    S_IADD3_R           R37, R37, R16, RZ, CTRL_ALU(1)
    S_IADD3_R           R38, R38, R17, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   %2,  R38, 1, %1, CTRL_ALU(1)        ; sc_ptr
    S_IMAD_WIDE_U32_I   %1,  R37, 1, %1, CTRL_ALU(6)        ; q_ptr
%endmacro

; Unpack & dot8 one ALREADY-ISSUED overlapped row:
; Args: %1=q_lo, %2=q_hi, %3=sc_reg, %4=q_ptr, %5=sc_ptr, %6=acc, %7=wait_mask
; Uses swapped-parity R33(O),R32(E),R35(O),R34(E),R37(O),R36(E),R39(O),R38(E)
; against x0..7 = R4(E),R5(O),R6(E),R7(O),R8(E),R9(O),R10(E),R11(O) -> 0 bank conflicts!
%macro L1B_RR_DOT8_OVERLAP 7
    S_F16_TO_F32_H0     %3,  %3,  CTRL_WAIT(%7, 1)          ; wait q+sc bar!
    S_IMAD_WIDE_U32_I   %4,  R58, L1B_I8_TILE_BYTES, %4, CTRL_ALU(1) ; safe post-wait!
    S_IMAD_WIDE_U32_I   %5,  R58, L1B_I8_TILE_BYTES, %5, CTRL_ALU(1)
    S_PRMT_I            R33, %1, 0x7540, R60, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            R32, %1, 0x7541, R60, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            R35, %1, 0x7542, R60, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            R34, %1, 0x7543, R60, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            R37, %2, 0x7540, R60, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            R36, %2, 0x7541, R60, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            R39, %2, 0x7542, R60, (CTRL_ALU(1) | L1B_REUSE_C)
    S_PRMT_I            R38, %2, 0x7543, R60, CTRL_ALU(1)
    S_FADD_I            R33, R33, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R32, R32, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R35, R35, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R34, R34, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R37, R37, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R36, R36, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R39, R39, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R38, R38, L1B_F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FMUL_R            R56, R33, R4,  CTRL_ALU(1)
    S_FMUL_R            R59, R32, R5,  CTRL_ALU(4)
    S_FFMA_R            R56, R35, R6,  R56, CTRL_ALU(1)
    S_FFMA_R            R59, R34, R7,  R59, CTRL_ALU(4)
    S_FFMA_R            R56, R37, R8,  R56, CTRL_ALU(1)
    S_FFMA_R            R59, R36, R9,  R59, CTRL_ALU(4)
    S_FFMA_R            R56, R39, R10, R56, CTRL_ALU(1)
    S_FFMA_R            R59, R38, R11, R59, CTRL_ALU(4)
    S_FADD_R            R56, R56, R59, CTRL_ALU(4)          ; %3 sc_f32 gap >= 36c >> 9c!
    S_FFMA_R            %6,  R56, %3,  %6, CTRL_ALU(1)
%endmacro

align 256
k_lmh_1bit_rerank_i8g64_sm70:
    S_S2R               R26, SR_CTAID_X, CTRL_WR(0, 1)      ; row_grp
    S_S2R               R57, SR_CTAID_Y, CTRL_WR(1, 1)      ; b
    S_S2R               R24, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    S_MOV_C0            R29, 0x180, CTRL_ALU(1)             ; K
    S_MOV_C0            R27, 0x184, CTRL_ALU(1)             ; kg
    S_MOV_C0            R25, 0x188, CTRL_ALU(1)             ; B
    S_MOV_C0            R56, 0x18c, CTRL_ALU(6)             ; M_local
    S_NOP               CTRL_WAIT(7, 1)

    S_SHF_R_U32_2R      R26, RZ, 30, R26, CTRL_ALU(4)       ; base_idx = row_grp * 4
    S_ISETP_U32_R       CMP_GE, P0, R57, R25, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R26, R27, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; x_ptr (R30:31) = x_f16_va + (b*K + lane*8)*2
    S_MOV_C0            R30, 0x170, CTRL_ALU(1)
    S_MOV_C0            R31, 0x174, CTRL_ALU(1)
    S_SHF_R_U32_2R      R32, RZ, 29, R24, CTRL_ALU(6)       ; lane * 8
    S_IMAD_R            R32, R57, R29, R32, CTRL_ALU(6)     ; b*K + lane*8
    S_IMAD_WIDE_U32_I   R30, R32, 2, R30, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R29, 8, CTRL_ALU(1)            ; n_sb = K / 256

    ; idx_row_va (R14:15) = shortlist_idx_va + b * kg * 4
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)             ; w_i8g64_va
    S_MOV_C0            R13, 0x16c, CTRL_ALU(6)
    S_IMAD_R            R32, R57, R27, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R32, 4, R14, CTRL_ALU(1)

    ; Lane offsets inside QT_I8G64_RD32 tile
    S_SHF_R_U32_I       R32, R24, 2, CTRL_ALU(1)            ; sub
    S_LOP3_I            R33, R24, 3, LOP3_AND, CTRL_ALU(4)  ; w
    S_SHF_R_U32_I       R34, R32, 1, CTRL_ALU(4)            ; grp
    S_SHF_R_U32_2R      R32, RZ, 22, R32, CTRL_ALU(1)       ; sub * 1024
    S_SHF_R_U32_2R      R33, RZ, 29, R33, CTRL_ALU(1)       ; w * 8
    S_SHF_R_U32_2R      R34, RZ, 26, R34, CTRL_ALU(4)       ; grp * 64
    S_IADD3_R           R16, R32, R33, RZ, CTRL_ALU(1)
    S_IADD3_I           R17, R34, 8192, RZ, CTRL_ALU(1)

    S_MOV_I             R28, 0, CTRL_ALU(6)                 ; invalid_mask
    L1B_RR_SETUP_ROW    R40, R48, 0
    L1B_RR_SETUP_ROW    R42, R50, 1
    L1B_RR_SETUP_ROW    R44, R52, 2
    L1B_RR_SETUP_ROW    R46, R54, 3

    S_MOV_I             R0,  L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R1,  L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R2,  L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R3,  L1B_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)                 ; sb = 0
    S_MOV_I             R58, 1, CTRL_ALU(1)                 ; const 1
    S_MOV_I             R60, L1B_F32_MAGIC_U32, CTRL_ALU(6)

.rr_klp:
    S_ISETP_U32_R       CMP_GE, P0, R25, R29, CTRL_YLD(13)
    S_BRA               .rr_red, PRED_P0, CTRL_ALU(5)

    ; Issue ALL 5 loads in parallel: x_f16 (bar 0) + 4 rows (bars 1, 2, 3, 4)!
    S_LDG_E_128         R32, R30, 0, CTRL_WR(0, 1)          ; x_f16[0..7]
    S_LDG_E_64          R12, R40, 0, CTRL_WR(1, 1)          ; row 0 q
    S_LDG_E_U16         R20, R48, 0, CTRL_WR(1, 1)          ; row 0 sc
    S_LDG_E_64          R14, R42, 0, CTRL_WR(2, 1)          ; row 1 q
    S_LDG_E_U16         R21, R50, 0, CTRL_WR(2, 1)          ; row 1 sc
    S_LDG_E_64          R16, R44, 0, CTRL_WR(3, 1)          ; row 2 q
    S_LDG_E_U16         R22, R52, 0, CTRL_WR(3, 1)          ; row 2 sc
    S_LDG_E_64          R18, R46, 0, CTRL_WR(4, 1)          ; row 3 q
    S_LDG_E_U16         R23, R54, 0, CTRL_WR(4, 2)          ; row 3 sc

    ; Unpack x_f16 -> R4..R11 FP32 (waits bar 0, advances x_ptr safely!)
    S_F16_TO_F32_H0     R4,  R32, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R5,  R32, CTRL_ALU(1)
    S_F16_TO_F32_H0     R6,  R33, CTRL_ALU(1)
    S_F16_TO_F32_H1     R7,  R33, CTRL_ALU(1)
    S_F16_TO_F32_H0     R8,  R34, CTRL_ALU(1)
    S_F16_TO_F32_H1     R9,  R34, CTRL_ALU(1)
    S_F16_TO_F32_H0     R10, R35, CTRL_ALU(1)
    S_F16_TO_F32_H1     R11, R35, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R58, 512, R30, CTRL_ALU(1)     ; R11 gap >= 21c before FMUL!

    ; Consume rows 0..3 as their independent barriers arrive
    L1B_RR_DOT8_OVERLAP R12, R13, R20, R40, R48, R0, 2      ; bar 1
    L1B_RR_DOT8_OVERLAP R14, R15, R21, R42, R50, R1, 4      ; bar 2
    L1B_RR_DOT8_OVERLAP R16, R17, R22, R44, R52, R2, 8      ; bar 3
    L1B_RR_DOT8_OVERLAP R18, R19, R23, R46, R54, R3, 16     ; bar 4

    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_BRA               .rr_klp, PRED_PT, CTRL_ALU(5)

.rr_red:
    S_NOP               CTRL_ALU(6)
    L1B_WARP_SUM4_F32   R0, R1, R2, R3, R24, R32, R33, R34, R35

    S_LOP3_I            R32, R24, 7, LOP3_AND, CTRL_ALU(1)  ; lane & 7
    S_SHF_R_U32_I       R33, R24, 3, CTRL_ALU(4)            ; j = lane >> 3 (0..3)
    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_R           R34, R26, R33, RZ, CTRL_ALU(4)      ; out_i = base_idx + j
    S_ISETP_U32_R       CMP_GE, P0, R34, R27, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Diamond v2/v3 (c0[0x2e8] != 0): exact FP32 multiply by 2^-7
    S_MOV_C0            R35, DIA_I8G64_V2_C0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R35, 0, CTRL_YLD(13)
    S_FMUL_I            R0, R0, DIA_I8G64_F32_INV128, CTRL_ALU(6), PRED_P2

    ; Apply invalid_mask -> -inf
    S_SHF_L_U32_R       R35, R58, R33, RZ, CTRL_ALU(4)      ; 1 << j
    S_LOP3_R            R35, R28, R35, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R35, 0, CTRL_ALU(1)
    S_MOV_I             R36, L1B_F32_NEG_INF, CTRL_YLD(12)
    S_FSEL_R            R0, R36, R0, P1, CTRL_ALU(6)

    S_MOV_C0            R38, 0x160, CTRL_ALU(1)             ; out_logits_va
    S_MOV_C0            R39, 0x164, CTRL_ALU(6)
    S_IMAD_R            R34, R57, R27, R34, CTRL_ALU(6)     ; b*kg + out_i
    S_IMAD_WIDE_U32_I   R38, R34, 4, R38, CTRL_ALU(6)
    S_STG_E             R38, 0, R0, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    L1B_PAD_256

; ============================================================================
; 8. k_lmh_1bit_top16_sm70 (Deterministic Batcher Bitonic Top-16 w/ LUT remap)
;    grid = (B, 1, 1), block = 256 (8w), regs = 48 (max <= R39), smem = 0x400
;    Writes directly to PEER_DF2_Q19_T16_VAL_OFF / PEER_DF2_Q19_T16_ID_OFF
;    (canonical vocab IDs, lowest canonical ID wins ties; empty -> -inf, 0xFFFFFFFF).
;    cbuf0 ABI:
;      0x160 u64 out_val_va    ([B, 16] FP32 descending)
;      0x168 u64 out_id_va     ([B, 16] u32 canonical vocab IDs)
;      0x170 u64 logits_va     ([B, kg] FP32)
;      0x178 u64 local_row_va  ([B, kg] u32 local row indices 0..M_local-1)
;      0x180 u64 perm_lut_va   ([vocab_size] u32 perm_to_vocab; 0 -> identity)
;      0x188 u32 kg            (>= 1, e.g. 256 or 512)
;      0x18c u32 B             (1..16)
;      0x190 u32 vocab_off     (0 on GPU 0, 124160 on GPU 1)
;      0x194 u32 M_local       (124160)
; ============================================================================
; 1 step of 64-bit unsigned (R2=key_hi, R3=key_lo) 32-lane bitonic compare-exchange
; Args: %1=j (1,2,4,8,16), %2=k (2,4,8,16,32; 32 -> descending across all 32 lanes)
; Uses R9=1, R12=lane, scratch R16..R21, P2..P4, bars 0..1.
%macro L1B_BITONIC_STEP 2
    S_SHFL_BFLY         R16, R2, %1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R3, %1, CTRL_WR(1, 2)
    %if %2 < 32
        S_LOP3_I        R18, R12, %1, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I        R19, R12, %2, LOP3_AND, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, P2, R18, 0, CTRL_ALU(1)
        S_ISETP_U32_I   CMP_NE, P3, R19, 0, CTRL_YLD(12)
        S_SEL_I         R18, R9, 0, P2, CTRL_ALU(1)
        S_SEL_I         R19, R9, 0, P3, CTRL_ALU(4)
        S_LOP3_R        R18, R18, R19, LOP3_XOR, CTRL_ALU(1)
    %else
        S_LOP3_I        R18, R12, %1, LOP3_AND, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, P2, R18, 0, CTRL_YLD(13)
        S_SEL_I         R18, R9, 0, P2, CTRL_ALU(1)
    %endif
    S_ISETP_U32_R       CMP_GT, P2, R16, R2, CTRL_WAIT(3, 1)
    S_ISETP_U32_R       CMP_EQ, P3, R16, R2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R17, R3, CTRL_YLD(12)
    S_SEL_I             R19, R9, 0, P2, CTRL_ALU(1)
    S_SEL_I             R20, R9, 0, P3, CTRL_ALU(1)
    S_SEL_I             R21, R9, 0, P4, CTRL_ALU(4)
    S_LOP3_R            R20, R20, R21, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R19, R19, R20, LOP3_OR,  CTRL_ALU(4)
    S_LOP3_R            R19, R19, R18, LOP3_XOR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R19, 0, CTRL_YLD(13)
    S_SEL_R             R2,  R16, R2, P2, CTRL_ALU(1)
    S_SEL_R             R3,  R17, R3, P2, CTRL_ALU(6)
%endmacro

align 256
k_lmh_1bit_top16_sm70:
    S_S2R               R10, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R11, SR_CTAID_X, CTRL_WR(1, 1)      ; b
    S_S2R               R12, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)             ; kg
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)             ; B
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)             ; vocab_off
    S_MOV_C0            R27, 0x194, CTRL_ALU(6)             ; M_local
    S_ISETP_U32_R       CMP_GE, P0, R11, R25, CTRL_WAIT_YLD(7, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R13, R10, 5, CTRL_ALU(1)            ; wid (0..7)
    S_MOV_I             R9,  1, CTRL_ALU(1)
    S_MOV_I             R0,  0, CTRL_ALU(1)                 ; best_hi
    S_MOV_I             R1,  0, CTRL_ALU(1)                 ; best_lo

    ; logits_row_va (R30:31), row_idx_va (R32:33), perm_lut_va (R34:35)
    S_MOV_C0            R30, 0x170, CTRL_ALU(1)
    S_MOV_C0            R31, 0x174, CTRL_ALU(1)
    S_MOV_C0            R32, 0x178, CTRL_ALU(1)
    S_MOV_C0            R33, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x180, CTRL_ALU(1)
    S_MOV_C0            R35, 0x184, CTRL_ALU(6)
    S_IMAD_R            R16, R11, R24, RZ, CTRL_ALU(6)      ; b * kg
    S_IMAD_WIDE_U32_I   R30, R16, 4, R30, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R16, 4, R32, CTRL_ALU(1)
    S_LOP3_R            R36, R34, R35, LOP3_OR, CTRL_ALU(1) ; has_lut != 0
    S_MOV_R             R28, R10, CTRL_ALU(6)               ; idx = tid

    ; Stream chunks of 256 elements (1 iter for kg=256, 2 for kg=512)
.t16_lp:
    S_ISUB_R            R16, R28, R12, CTRL_ALU(4)          ; warp base idx
    S_ISETP_U32_R       CMP_GE, P0, R16, R24, CTRL_YLD(13)
    S_BRA               .t16_wred, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P1, R28, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R28, 4, R32, CTRL_ALU(1)       ; &local_row[idx]
    S_MOV_I             R17, 0xffffffff, CTRL_YLD(11)
    S_LDG_E             R17, R38, 0, CTRL_WR(0, 2), PRED_P1 ; local_row
    S_IMAD_WIDE_U32_I   R38, R28, 4, R30, CTRL_WAIT(1, 1)   ; &logits[idx] (bar 0 waited!)
    S_ISETP_U32_R       CMP_LT, P1, R17, R27, CTRL_ALU(1)   ; valid local_row < M_local
    S_MOV_I             R16, 0, CTRL_YLD(12)
    S_LDG_E             R16, R38, 0, CTRL_WR(0, 2), PRED_P1 ; logit bits
    S_NOP               CTRL_WAIT(1, 1)
    L1B_ORDER_FLOAT     R16, R4, R18, R19, P2, P3
    S_SEL_I             R4, R4, 0, P1, CTRL_ALU(4)          ; key_hi (0 if invalid/NaN)

    ; Map valid row -> canonical vocab ID (perm_lut[row + vocab_off] if lut != 0)
    S_IADD3_R           R17, R17, R26, RZ, CTRL_ALU(1)      ; pid = row + vocab_off
    S_ISETP_U32_I       CMP_NE, P2, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R4,  0, CTRL_YLD(12)
    S_SEL_I             R18, R9, 0, P2, CTRL_ALU(1)
    S_SEL_I             R19, R9, 0, P3, CTRL_ALU(4)
    S_LOP3_R            R18, R18, R19, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R18, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R17, 4, R34, CTRL_YLD(11)
    S_LDG_E             R17, R38, 0, CTRL_WR(0, 2), PRED_P2
    S_LOP3_I            R5, R17, 0xffffffff, LOP3_XOR, CTRL_WAIT(1, 4) ; ~canon_id
    S_SEL_I             R5, R5, 0, P3, CTRL_ALU(1)

    ; First chunk (idx < 256): sort all 32 lanes directly!
    S_ISETP_U32_I       CMP_LT, P0, R28, 256, CTRL_YLD(13)
    S_BRA               .t16_merge_chunks, PRED_NP0, CTRL_ALU(5)

    S_MOV_R             R2, R4, CTRL_ALU(1)
    S_MOV_R             R3, R5, CTRL_ALU(1)
    S_MOV_I             R8, 0,  CTRL_ALU(6)
    S_BRA               .t16_sort, PRED_PT, CTRL_ALU(5)

.t16_merge_chunks:
    ; Sort incoming 32 lanes first (R2,R3) -> top-16 in lanes 0..15, then merge w/ (R0,R1)!
    S_MOV_R             R2, R4, CTRL_ALU(1)
    S_MOV_R             R3, R5, CTRL_ALU(1)
    S_MOV_I             R8, 1,  CTRL_ALU(6)
    S_BRA               .t16_sort, PRED_PT, CTRL_ALU(5)

.t16_ret1:
    ; Incoming top-16 in lanes 0..15 of (R2,R3) -> shuffle to lanes 16..31 & combine with (R0,R1)
    S_SHFL_BFLY         R16, R2, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R3, 16, CTRL_WR(1, 2)
    S_ISETP_U32_I       CMP_LT, P5, R12, 16, CTRL_WAIT_YLD(3, 12)
    S_SEL_R             R2, R0, R16, P5, CTRL_ALU(1)
    S_SEL_R             R3, R1, R17, P5, CTRL_ALU(1)
    S_MOV_I             R8, 0,  CTRL_ALU(6)
    S_BRA               .t16_sort, PRED_PT, CTRL_ALU(5)

.t16_ret0:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 256, RZ, CTRL_ALU(6)
    S_BRA               .t16_lp, PRED_PT, CTRL_ALU(5)

    ; --- Phase 2: 8-warp SMEM reduce -> warp 0 Top-16 ---
.t16_wred:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_SHF_R_U32_2R      R16, RZ, 25, R13, CTRL_ALU(1)       ; wid * 128
    S_SHF_R_U32_2R      R17, RZ, 29, R12, CTRL_ALU(4)       ; lane * 8
    S_IADD3_R           R16, R16, R17, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P5, R12, 16, CTRL_YLD(12)
    S_STS_64            R16, 0, R0, CTRL_RD(5, 2), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_I       CMP_NE, P0, R13, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_I             R28, 1, CTRL_ALU(6)
.t16_wlp:
    S_ISETP_U32_I       CMP_GE, P0, R28, 8, CTRL_YLD(13)
    S_BRA               .t16_out, PRED_P0, CTRL_ALU(5)

    S_IADD3_I           R16, R12, -16, RZ, CTRL_ALU(4)
    S_SHF_R_U32_2R      R17, RZ, 25, R28, CTRL_ALU(1)       ; w * 128
    S_SHF_R_U32_2R      R16, RZ, 29, R16, CTRL_ALU(4)       ; (lane-16)*8
    S_IADD3_R           R16, R17, R16, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P1, R12, 16, CTRL_YLD(12)
    S_MOV_R             R2, R0, CTRL_ALU(1)
    S_MOV_R             R3, R1, CTRL_ALU(1)
    S_LDS_64            R2, R16, 0, CTRL_WR(0, 2), PRED_P1
    S_MOV_I             R8, 2, CTRL_WAIT(1, 6)
    S_BRA               .t16_sort, PRED_PT, CTRL_ALU(5)

.t16_ret2:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 1, RZ, CTRL_ALU(6)
    S_BRA               .t16_wlp, PRED_PT, CTRL_ALU(5)

    ; --- Shared 15-step 32-lane full descending Batcher bitonic sort ---
.t16_sort:
    L1B_BITONIC_STEP    1,  2
    L1B_BITONIC_STEP    2,  4
    L1B_BITONIC_STEP    1,  4
    L1B_BITONIC_STEP    4,  8
    L1B_BITONIC_STEP    2,  8
    L1B_BITONIC_STEP    1,  8
    L1B_BITONIC_STEP    8,  16
    L1B_BITONIC_STEP    4,  16
    L1B_BITONIC_STEP    2,  16
    L1B_BITONIC_STEP    1,  16
    L1B_BITONIC_STEP    16, 32
    L1B_BITONIC_STEP    8,  32
    L1B_BITONIC_STEP    4,  32
    L1B_BITONIC_STEP    2,  32
    L1B_BITONIC_STEP    1,  32

    S_ISETP_U32_I       CMP_EQ, P0, R8, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R8, 1, CTRL_YLD(12)
    S_BRA               .t16_ret0, PRED_P0, CTRL_ALU(5)
    S_BRA               .t16_ret1, PRED_P1, CTRL_ALU(5)
    S_BRA               .t16_ret2, PRED_PT, CTRL_ALU(5)

.t16_out:
    S_ISETP_U32_I       CMP_GE, P0, R12, 16, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Inverse order_float: bit31==1 -> xor 0x80000000, else xor 0xFFFFFFFF
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_LT, P2, R0, 0, CTRL_ALU(1)
    S_MOV_I             R16, 0x80000000, CTRL_YLD(12)
    S_SEL_I             R16, R16, 0xffffffff, P2, CTRL_ALU(4)
    S_LOP3_R            R17, R0, R16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R18, R1, 0xffffffff, LOP3_XOR, CTRL_ALU(4)
    S_SEL_I             R17, R17, L1B_F32_NEG_INF, P1, CTRL_ALU(1)
    S_SEL_I             R18, R18, 0xffffffff,      P1, CTRL_ALU(6)

    S_MOV_C0            R20, 0x160, CTRL_ALU(1)
    S_MOV_C0            R21, 0x164, CTRL_ALU(1)
    S_MOV_C0            R22, 0x168, CTRL_ALU(1)
    S_MOV_C0            R23, 0x16c, CTRL_ALU(6)
    S_IMAD_I            R19, R11, 16, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R19, 4, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R19, 4, R22, CTRL_ALU(6)
    S_STG_E             R20, 0, R17, CTRL_RD(5, 1)
    S_STG_E             R22, 0, R18, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    L1B_PAD_256
