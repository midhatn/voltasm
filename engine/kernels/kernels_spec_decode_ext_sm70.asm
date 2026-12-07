; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; kernels_spec_decode_ext_sm70.asm - Top-7 Lossless Volta SM70 (GV100) Speedup Suite
;   Pure NASM -> Native NVIDIA Volta SM70 (Tesla V100) SASS Machine Code.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; Six Standalone, Co-Include-Safe Volta SM70 SASS Kernels (5 Families, <= 64 regs):
;   1a. k_dflash_supp_score_i8g64_sm70     grid=(ceil(n_supp/16), B, 1), blk=128 (4w), regs=64, smem=0x0
;       - Scores <= 512 dynamic out-of-32K per-sequence supplement rows directly from
;         full QT_I8G64_RD32 lm_head with 4x activation reuse & 6-shuffle warp_sum4
;         butterfly (SHFL.BFLY offsets 16, 16, 8, 4, 2, 1 -> 3.33x fewer shuffles!).
;   1b. k_warp_bitonic_top16_merge_sm70    grid=(B, 1, 1), blk=256 (8w), regs=64, smem=0x400
;       - Merges 32K draft-head logits (M_active=16,384/GPU under nested 32K c 64K
;         SH_FRSPEC_EO permutation) + <= 512 dynamic supplement logits via ballot-skipped
;         32-lane warp-bitonic Top-16 with deterministic 64-bit (order_float(logit),
;         ~canonical_vocab_id) tiebreak and lazy perm_to_vocab LUT lookup (>99% skipped).
;   2.  k_gemv_bn8_hmma_fp8e4m3_sm70       grid=(M_eff/32, sk, 1), blk=256 (8w), regs=64, smem=0x2400
;       - 3-instruction LUT-free FP8 E4M3 -> FP16x2 (PRMT 0x9180/0xB3A2 + SHF<<7 +
;         LOP3/AND 0xBF80BF80) exact e4m3 * 2^-8 decode for ALL 254 finite codes
;         incl. all 14 subnormals; Volta HMMA.884 B=1..8 GEMV with 2^8 folded into
;         per-row FP16/FP32 S_eff (<= 37,408.0) + optional per-token MLP down-proj scale.
;   3.  k_ar_norm_push_0x7f7f_sm70         grid=(T, 1, 1), blk=640 (20w), regs=48, smem=0x100
;       - Data-Is-Its-Own-Flag (0x7f7f FP16 NaN sentinel) volatile-push fused AllReduce
;         + Residual + RMSNorm for small batches T <= 16 (dim=5,120): escapes literal
;         0x7f7f -> 0x7e00, pushes STG.E.128.STRONG.SYS to peer NVLink buffer, spins
;         on LDG.E.128.STRONG.SYS with %globaltimer + host abort-word timeout check
;         every 1,024 polls, clears slot back to 0x7f7f, sums in deterministic rank0+rank1
;         order in FP32, updates residual, computes RMSNorm, and writes both in 1 launch.
;   4.  k_gdn_conv_rank1_decode_sm70       grid=(96, 1, 1), blk=256 (8w), regs=64, smem=0x500
;       - Zero-SMEM, zero-barrier 1-thread/channel conv_record<1..8> (loads 4-tap FP32
;         conv_w + 3 history taps once into regs, streams B=1..8 tokens through shift
;         regs) + single-pass rank-1 GDN output identity (o = S^T q + delta * (k . q)
;         in ONE read of S) + 6-shuffle warp_sum4 butterfly.
;   5.  k_rope64_mod_fp64_sm70             grid=(n_heads, B, 1), blk=32 (1w), regs=32, smem=0x0
;       - Native Volta FP64 modular range-reduced partial RoPE-64 (I2F.F64.U32 + DMUL
;         + FRND.F64 + DADD turns reduction angle = 2*pi*(turns - rint(turns)) ->
;         F2F.F32.F64 -> MUFU.COS/SIN): < 1e-7 rad phase error at pos = 262,144!
;       - Supports both in-place/out-of-place Q/K rotation AND cos/sin table output.
; ============================================================================

; Guarded shared FP32 / helper definitions (100% standalone AND co-include safe)
%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_NEG_INF
%define F32_NEG_INF             0xff800000
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6             0x358637bd      ; 1e-6f
%endif
%ifndef F32_INV_5120
%define F32_INV_5120            0x394ccccd      ; 1.0f / 5120.0f
%endif
%ifndef F32_INV_SQRT128
%define F32_INV_SQRT128         0x3db504f3      ; 1.0f / sqrt(128.0f)
%endif
%ifndef F32_NEG_LOG2E
%define F32_NEG_LOG2E           0xbfb8aa3b      ; -1.44269504f
%endif
%ifndef F32_MAGIC_U32
%define F32_MAGIC_U32           0x4b000000      ; 2^23 (8388608.0f)
%endif
%ifndef F32_NEG_MAGIC_P128
%define F32_NEG_MAGIC_P128      0xcb000080      ; -(2^23 + 128.0f)
%endif
%ifndef LOP3_AND
%define LOP3_AND                0xc0
%endif
%ifndef LOP3_OR
%define LOP3_OR                 0xfc
%endif
%ifndef LOP3_XOR
%define LOP3_XOR                0x3c
%endif
%ifndef LOP3_AND_NOT_B
%define LOP3_AND_NOT_B          0x30
%endif

; Top-7 local constants (100% T7_-prefixed -> zero macro/constant collisions)
%define T7_REUSE_C              (1 << 60)
%define T7_FP8_MASK             0xbf80bf80
%define T7_F32_256              0x43800000      ; 256.0f (2^8)
%define T7_SENTINEL_16          0x7f7f
%define T7_SENTINEL_32          0x7f7f7f7f
%define T7_SWAR_SUB1            0xfffeffff      ; -0x00010001 mod 2^32
%define T7_DEFAULT_TIMEOUT_US   30000000        ; ~30.7 s in (globaltimer_ns >> 10) ticks
%define T7_INV_2PI_F64_LO       0x6dc9c883      ; IEEE-754 FP64 1/(2*pi) = 0x3fc45f306dc9c883
%define T7_INV_2PI_F64_HI       0x3fc45f30

%macro T7_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; ============================================================================
; Verified Volta SM70 Instruction Extensions (1:1 vs CUDA ptxas/nvdisasm -b SM70)
; ============================================================================

; CS2R R(2k), SR_GLOBALTIMERLO  (64-bit nanosecond clock -> R(2k):R(2k+1))
%macro T7_CS2R_GLOBALTIMER 2-3 PRED_PT
    dq (0x0805 | (((%3) & 15) << 12) | (((%1) & 255) << 16))
    dq (0x0000000000015200 | (%2))
%endmacro

; STG.E.128.STRONG.SYS [Ra + imm24], Rb  (volatile/strong system-scope 128-bit store)
%macro T7_STG_E_128_STRONG_SYS 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000116d00 | (%4))
%endmacro

; SHFL.IDX PT, Rd, Ra, Rb(lane_reg), 0x1f  (register-indexed warp shuffle)
%macro T7_SHFL_IDX_R 4-5 PRED_PT
    dq (0x00001f0000000589 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000000e0000 | (%4))
%endmacro

; I2F.F64.U32 Rd(even), Rb  (XU pipe -> set wr_bar!)
%macro T7_I2F_F64_U32 3-4 PRED_PT
    dq (0x0312 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000201800 | (%3))
%endmacro

; DMUL Rd(even), Ra(even), Rb(even)  (FP64 pipe -> set wr_bar!)
%macro T7_DMUL 4-5 PRED_PT
    dq (0x0228 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

; FRND.F64 Rd(even), Rb(even)  (round-to-nearest-even FP64, XU pipe -> set wr_bar!)
%macro T7_FRND_F64 3-4 PRED_PT
    dq (0x0313 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000301800 | (%3))
%endmacro

; DADD Rd(even), Ra(even), -Rc(even)  (FP64 pipe -> set wr_bar!)
%macro T7_DADD_NEGC 4-5 PRED_PT
    dq (0x0229 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24))
    dq (0x0000000000000800 | ((%3) & 255) | (%4))
%endmacro

; DFMA Rd(even), Ra(even), Rb(even), Rc(even)  (FP64 pipe -> set wr_bar!)
%macro T7_DFMA 5-6 PRED_PT
    dq (0x022b | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

; F2F.F32.F64 Rd, Rb(even)  (XU pipe -> set wr_bar!)
%macro T7_F2F_F32_F64 3-4 PRED_PT
    dq (0x0310 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000301000 | (%3))
%endmacro

global k_dflash_supp_score_i8g64_sm70
global k_warp_bitonic_top16_merge_sm70
global k_gemv_bn8_hmma_fp8e4m3_sm70
global k_rope64_mod_fp64_sm70

; ============================================================================
; SHARED TOP-7 HELPER MACROS (100% T7_-prefixed, 0 bank conflicts!)
; ============================================================================

; Bit-exact 6-shuffle 4-row warp butterfly reduction (qwengine warp_sum4)
;   SHFL.BFLY offsets: 16, 16, 8, 4, 2, 1 (3.33x fewer shuffles vs 20!)
;   Args: %1=v0, %2=v1, %3=v2, %4=v3, %5=lane, %6=s0, %7=s1, %8=t0, %9=t1
;   Result in %1: lanes 0..7=sum(v0), 8..15=sum(v1), 16..23=sum(v2), 24..31=sum(v3).
;   Clobbers %1, %2, %6, %7, %8, %9, P4, P5, bars 0..1.
%macro T7_WARP_SUM4_F32 9
    S_LOP3_I            %6, %5, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %7, %5, 8,  LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P4, %6, 0, CTRL_ALU(1)      ; P4 = (lane & 16) != 0
    S_ISETP_U32_I       CMP_NE, P5, %7, 0, CTRL_YLD(12)     ; P5 = (lane & 8)  != 0
    S_FSEL_R            %6, %1, %3, P4, CTRL_ALU(1)         ; s0 = hi16 ? v0 : v2
    S_FSEL_R            %7, %2, %4, P4, CTRL_ALU(1)         ; s1 = hi16 ? v1 : v3
    S_FSEL_R            %1, %3, %1, P4, CTRL_ALU(1)         ; k0 = hi16 ? v2 : v0
    S_FSEL_R            %2, %4, %2, P4, CTRL_ALU(6)         ; k1 = hi16 ? v3 : v1
    S_SHFL_BFLY         %8, %6, 16, CTRL_WR(0, 1)           ; shfl #1 (offset 16)
    S_SHFL_BFLY         %9, %7, 16, CTRL_WR(1, 2)           ; shfl #2 (offset 16)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 1)         ; a0 = k0 + t0
    S_FADD_R            %2, %2, %9, CTRL_WAIT(2, 6)         ; a1 = k1 + t1
    S_FSEL_R            %6, %1, %2, P5, CTRL_ALU(1)         ; s2 = hi8 ? a0 : a1
    S_FSEL_R            %1, %2, %1, P5, CTRL_ALU(6)         ; k2 = hi8 ? a1 : a0
    S_SHFL_BFLY         %8, %6, 8,  CTRL_WR(0, 2)           ; shfl #3 (offset 8)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 4,  CTRL_WR(0, 2)           ; shfl #4 (offset 4)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 2,  CTRL_WR(0, 2)           ; shfl #5 (offset 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 1,  CTRL_WR(0, 2)           ; shfl #6 (offset 1)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
%endmacro

; Standard 5-shuffle warp-wide FP32 butterfly sum (result in %1, scratch %2)
%macro T7_WARP_SUM_F32 2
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

; Self-inverse RD32 zero-hole row bijection: w_row_slot(s) = (s&19) + (s&4)*2 + ((s&8)>>1)
%macro T7_CALC_WROW 5
    S_LOP3_I            %3, %2, 19, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 4,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 8,  LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(1)
    S_IMAD_I            %1, %4, 2,  %3, CTRL_ALU(6)
    S_IADD3_R           %1, %1, %5, RZ, CTRL_ALU(6)
%endmacro

; Self-inverse RD32 lane->slot involution: slot(l) = ((l&8)<<1) | ((l&16)>>1) | (l&7)
%macro T7_CALC_SLOT 5
    S_LOP3_I            %3, %2, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 16, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      %4, RZ, 31, %4, CTRL_ALU(1)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(4)
    S_LOP3_R            %1, %3, %4, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6)
%endmacro

; Exact integer ceil(num / den) for 0 < den <= 4096, 0 <= num < 2^22
%macro T7_CEIL_DIV_U32 7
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
    S_ISETP_U32_R       CMP_GT, P3, %7, %4, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P3
    S_IADD3_I           %5, %1, 1,  RZ, CTRL_ALU(6)
    S_IMAD_R            %7, %5, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P3, %7, %4, CTRL_YLD(13)
    S_SEL_R             %1, %5, %1, P3, CTRL_ALU(6)
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.COL macro (100% .reuse on A & B)
%macro T7_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; ============================================================================
; 1a. k_dflash_supp_score_i8g64_sm70
;     Scores <= 512 dynamic out-of-32K supplement vocab rows directly from full
;     QT_I8G64_RD32 lm_head (8,448 B / [32 rows x 256 K] tile) using 4x FP16
;     activation reuse and 6-shuffle warp_sum4 butterfly (0 SMEM, 0 BAR.SYNC!).
;
;     grid = (ceil(n_supp / 16), B, 1), block = 128 (4w), regs = 64 (MaxR<=R59), smem = 0x0
;     cbuf0 ABI:
;       0x160 u64 out_logits_va  ([B, out_stride] FP32)
;       0x168 u64 w_i8g64_va     (QT_I8G64_RD32 lm_head local shard)
;       0x170 u64 x_f16_va       ([B, K] FP16 activations)
;       0x178 u64 supp_rows_va   ([n_supp] u32 local row indices in 0..M_local-1)
;       0x180 u64 state_va       (optional; !=0 -> [+16]=B, [+64]=n_supp)
;       0x188 u32 K              (multiple of 256, e.g. 5120)
;       0x18c u32 n_supp_imm     (0..512)
;       0x190 u32 B_imm          (1..8)
;       0x194 u32 out_stride     (0 -> n_supp)
;       0x198 u32 M_local        (124160; rows >= M_local score -inf)
; ============================================================================

; Helper: setup (q_ptr=%1:%1+1, sc_ptr=%2:%2+1) for supplement row idx = R26+%3
;   Updates invalid_mask bit %3 in R28. Uses R30..R39 scratch, R23=n_sb, R24=lane,
;   R27=n_supp, R56=M_local, R58:59=w_i8g64_va, R16:17=supp_rows_va, R18=sub*1024+w*8,
;   R19=8192+grp*64.
%macro T7_SUPP_SETUP_ROW 3
    S_IADD3_I           R30, R26, %3, RZ, CTRL_ALU(6)       ; idx = base_idx + j
    S_ISETP_U32_R       CMP_LT, P0, R30, R27, CTRL_YLD(13)  ; idx < n_supp?
    S_IMAD_WIDE_U32_I   R32, R30, 4, R16, CTRL_ALU(6)
    S_MOV_I             R31, 0xffffffff, CTRL_ALU(6)        ; sentinel if OOB (>=6c -> ISETP!)
    S_LDG_E             R31, R32, 0, CTRL_WR(0, 2), PRED_P0 ; local_row (bar 0)
    S_ISETP_U32_R       CMP_LT, P1, R31, R56, CTRL_WAIT_YLD(1, 13) ; local_row < M_local?
    S_LOP3_I            R28, R28, (1 << %3), LOP3_OR, CTRL_ALU(1), PRED_NP1 ; set invalid bit!
    S_SEL_I             R31, R31, 0, P1, CTRL_ALU(6)        ; safe row 0 if invalid
    S_SHF_R_U32_I       R34, R31, 5, CTRL_ALU(1)            ; bm = row >> 5
    S_LOP3_I            R35, R31, 31, LOP3_AND, CTRL_ALU(6) ; r_in_tile = row & 31
    T7_CALC_WROW        R36, R35, R37, R38, R39             ; slot = w_row_slot(r_in_tile)
    S_IMAD_R            R34, R34, R23, RZ, CTRL_ALU(6)      ; bm * n_sb
    S_IMAD_WIDE_U32_I   %1,  R34, 8448, R58, CTRL_ALU(1)    ; tile_base
    S_SHF_R_U32_2R      R37, RZ, 27, R36, CTRL_ALU(1)       ; slot * 32
    S_SHF_R_U32_2R      R38, RZ, 31, R36, CTRL_ALU(4)       ; slot * 2
    S_IADD3_R           R37, R37, R18, RZ, CTRL_ALU(1)      ; sub*1024 + slot*32 + w*8
    S_IADD3_R           R38, R38, R19, RZ, CTRL_ALU(6)      ; 8192 + grp*64 + slot*2
    S_IMAD_WIDE_U32_I   %2,  R38, 1, %1, CTRL_ALU(1)        ; sc_ptr_j
    S_IMAD_WIDE_U32_I   %1,  R37, 1, %1, CTRL_ALU(6)        ; q_ptr_j
%endmacro

; Helper: accumulate 8 weights (q_ptr=%1, sc_ptr=%2) against FP32 x[0..7] (R4..R11) into acc=%3
;   Swapped-parity FP32 unpack (R31,R30,R33,R32,R35,R34,R37,R36) + 0 bank conflicts!
;   Advances q_ptr & sc_ptr by +8448 (R29 = 1 ODD!). Uses R12..R15, R30..R39.
%macro T7_SUPP_DOT8_ROW 3
    S_LDG_E_64          R12, %1, 0, CTRL_WR(1, 1)           ; q_lo=R12, q_hi=R13 (bar 1)
    S_LDG_E_U16         R14, %2, 0, CTRL_WR(2, 1)           ; sc_f16=R14 (bar 2)
    S_MOV_I             R15, F32_MAGIC_U32, CTRL_WAIT(2, 6) ; 0x4b000000 (wait q bar 1!)
    S_PRMT_I            R31, R12, 0x7540, R15, (CTRL_ALU(1) | T7_REUSE_C) ; u0 -> ODD  R31
    S_PRMT_I            R30, R12, 0x7541, R15, (CTRL_ALU(1) | T7_REUSE_C) ; u1 -> EVEN R30
    S_PRMT_I            R33, R12, 0x7542, R15, (CTRL_ALU(1) | T7_REUSE_C) ; u2 -> ODD  R33
    S_PRMT_I            R32, R12, 0x7543, R15, (CTRL_ALU(1) | T7_REUSE_C) ; u3 -> EVEN R32
    S_PRMT_I            R35, R13, 0x7540, R15, (CTRL_ALU(1) | T7_REUSE_C) ; u4 -> ODD  R35
    S_PRMT_I            R34, R13, 0x7541, R15, (CTRL_ALU(1) | T7_REUSE_C) ; u5 -> EVEN R34
    S_PRMT_I            R37, R13, 0x7542, R15, (CTRL_ALU(1) | T7_REUSE_C) ; u6 -> ODD  R37
    S_PRMT_I            R36, R13, 0x7543, R15, CTRL_ALU(1)                ; u7 -> EVEN R36
    S_FADD_I            R31, R31, F32_NEG_MAGIC_P128, CTRL_ALU(1)         ; w0 (gap=8c>=6c!)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_P128, CTRL_ALU(1)         ; w1
    S_FADD_I            R33, R33, F32_NEG_MAGIC_P128, CTRL_ALU(1)         ; w2
    S_FADD_I            R32, R32, F32_NEG_MAGIC_P128, CTRL_ALU(1)         ; w3
    S_FADD_I            R35, R35, F32_NEG_MAGIC_P128, CTRL_ALU(1)         ; w4
    S_FADD_I            R34, R34, F32_NEG_MAGIC_P128, CTRL_ALU(1)         ; w5
    S_FADD_I            R37, R37, F32_NEG_MAGIC_P128, CTRL_ALU(1)         ; w6
    S_FADD_I            R36, R36, F32_NEG_MAGIC_P128, CTRL_ALU(1)         ; w7
    ; Wait bar 2 (sc_f16) BEFORE advancing %1/%2 (0 MIO-addr WAR!) and unpack sc_f16 -> FP32
    S_F16_TO_F32_H0     R14, R14, CTRL_WAIT(4, 1)           ; sc_f32 (>=9c before FFMA!)
    S_IMAD_WIDE_U32_I   %1,  R29, 8448, %1, CTRL_ALU(1)     ; safe after bar 1 waited!
    S_IMAD_WIDE_U32_I   %2,  R29, 8448, %2, CTRL_ALU(1)     ; safe after bar 2 waited!
    ; 0-bank-conflict dot8: x0..7 = R4(E),R5(O),R6(E),R7(O),R8(E),R9(O),R10(E),R11(O)
    ; paired with w0..7 = R31(O),R30(E),R33(O),R32(E),R35(O),R34(E),R37(O),R36(E) -> {E,O,*} always!
    S_FMUL_R            R38, R31, R4,  CTRL_ALU(1)
    S_FMUL_R            R39, R30, R5,  CTRL_ALU(4)
    S_FFMA_R            R38, R33, R6,  R38, CTRL_ALU(1)
    S_FFMA_R            R39, R32, R7,  R39, CTRL_ALU(4)
    S_FFMA_R            R38, R35, R8,  R38, CTRL_ALU(1)
    S_FFMA_R            R39, R34, R9,  R39, CTRL_ALU(4)
    S_FFMA_R            R38, R37, R10, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R36, R11, R39, CTRL_ALU(4)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)          ; dot8 (R14 gap >= 24c >> 9c!)
    S_MOV_R             R39, R38, CTRL_ALU(6)               ; move to ODD R39 -> 0 bank conflict!
    S_FFMA_R            %3,  R39, R14, %3, CTRL_ALU(6)      ; {R39(O), R14(E), %3} = 0 conflict!
%endmacro

align 256
k_dflash_supp_score_i8g64_sm70:
    S_S2R               R25, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R26, SR_CTAID_X, CTRL_WR(1, 1)      ; blk_r
    S_S2R               R57, SR_CTAID_Y, CTRL_WR(2, 1)      ; b (0..B-1)
    S_S2R               R24, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x184, CTRL_ALU(1)
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)             ; n_supp_imm
    S_MOV_C0            R28, 0x190, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R23, 0x188, CTRL_ALU(6)             ; K

    S_LOP3_R            R30, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R30, 0, CTRL_YLD(13)
    S_LDG_E             R28, R16, 16, CTRL_WR(4, 1), PRED_P0 ; B = state[+16]
    S_LDG_E             R27, R16, 64, CTRL_WR(4, 2), PRED_P0 ; n_supp = state[+64]

    S_NOP               CTRL_WAIT(31, 1)                    ; wait S2R(0..3) + state(4)
    S_ISETP_U32_I       CMP_EQ, P0, R27, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R57, R28, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; base_idx (R26) = (blk_r*4 + (tid>>5)) * 4
    S_SHF_R_U32_I       R25, R25, 5, CTRL_ALU(6)            ; wid (0..3)
    S_IMAD_I            R26, R26, 4, R25, CTRL_ALU(6)
    S_SHF_R_U32_2R      R26, RZ, 30, R26, CTRL_ALU(6)       ; base_idx = warp_row_group * 4
    S_ISETP_U32_R       CMP_GE, P0, R26, R27, CTRL_YLD(13)  ; whole warp OOB?
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Compute x_ptr (R20:21) = x_f16_va + (b*K + lane*8)*2
    S_MOV_C0            R20, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R21, 0x174, CTRL_ALU(1)
    S_MOV_C0            R58, 0x168, CTRL_ALU(1)             ; w_i8g64_va
    S_MOV_C0            R59, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)             ; supp_rows_va
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R56, 0x198, CTRL_ALU(6)             ; M_local

    S_SHF_R_U32_2R      R30, RZ, 29, R24, CTRL_ALU(6)       ; lane * 8
    S_IMAD_R            R30, R57, R23, R30, CTRL_ALU(6)     ; b*K + lane*8 ({R57(O),R23(O),R30(E)} = 0 conflict!)
    S_IMAD_WIDE_U32_I   R20, R30, 2, R20, CTRL_ALU(1)       ; x_ptr
    S_SHF_R_U32_I       R23, R23, 8, CTRL_ALU(6)            ; n_sb = K / 256

    ; Sub-block byte offsets shared across all 4 rows for this lane:
    ;   sub = lane>>2 (0..7), w = lane&3 (0..3), grp = sub>>1 (0..3)
    ;   R18 = sub*1024 + w*8, R19 = 8192 + grp*64
    S_SHF_R_U32_I       R30, R24, 2, CTRL_ALU(1)            ; sub
    S_LOP3_I            R31, R24, 3, LOP3_AND, CTRL_ALU(4)  ; w
    S_SHF_R_U32_I       R32, R30, 1, CTRL_ALU(4)            ; grp (>=4c before SHF R32!)
    S_SHF_R_U32_2R      R30, RZ, 22, R30, CTRL_ALU(1)       ; sub * 1024
    S_SHF_R_U32_2R      R31, RZ, 29, R31, CTRL_ALU(1)       ; w * 8
    S_SHF_R_U32_2R      R32, RZ, 26, R32, CTRL_ALU(4)       ; grp * 64
    S_IADD3_R           R18, R30, R31, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R32, 8192, RZ, CTRL_ALU(6)

    ; Setup 4 supplement rows -> q_ptr (R40..R47), sc_ptr (R48..R55), invalid_mask (R28)
    S_MOV_I             R28, 0, CTRL_ALU(6)
    T7_SUPP_SETUP_ROW   R40, R48, 0
    T7_SUPP_SETUP_ROW   R42, R50, 1
    T7_SUPP_SETUP_ROW   R44, R52, 2
    T7_SUPP_SETUP_ROW   R46, R54, 3

    S_MOV_I             R0,  F32_ZERO, CTRL_ALU(1)          ; acc0
    S_MOV_I             R1,  F32_ZERO, CTRL_ALU(1)          ; acc1
    S_MOV_I             R2,  F32_ZERO, CTRL_ALU(1)          ; acc2
    S_MOV_I             R3,  F32_ZERO, CTRL_ALU(1)          ; acc3
    S_MOV_I             R22, 0,        CTRL_ALU(1)          ; sb = 0
    S_MOV_I             R29, 1,        CTRL_ALU(6)          ; const 1 (ODD!)

.supp_klp:
    S_ISETP_U32_R       CMP_GE, P0, R22, R23, CTRL_YLD(13)
    S_BRA               .supp_red, PRED_P0, CTRL_ALU(5)

    ; Load 8 FP16 activations ONCE (100% coalesced 512 B/warp) & unpack to FP32 R4..R11!
    S_LDG_E_128         R12, R20, 0, CTRL_WR(0, 2)          ; x_f16[0..7] (bar 0)
    S_F16_TO_F32_H0     R4,  R12, CTRL_WAIT(1, 1)           ; wait bar 0 BEFORE advancing R20!
    S_F16_TO_F32_H1     R5,  R12, CTRL_ALU(1)
    S_F16_TO_F32_H0     R6,  R13, CTRL_ALU(1)
    S_F16_TO_F32_H1     R7,  R13, CTRL_ALU(1)
    S_F16_TO_F32_H0     R8,  R14, CTRL_ALU(1)
    S_F16_TO_F32_H1     R9,  R14, CTRL_ALU(1)
    S_F16_TO_F32_H0     R10, R15, CTRL_ALU(1)
    S_F16_TO_F32_H1     R11, R15, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R29, 512, R20, CTRL_ALU(8)     ; x_ptr += 512 (R11 gap = 9c!)

    ; Reuse R4..R11 across ALL 4 supplement rows!
    T7_SUPP_DOT8_ROW    R40, R48, R0
    T7_SUPP_DOT8_ROW    R42, R50, R1
    T7_SUPP_DOT8_ROW    R44, R52, R2
    T7_SUPP_DOT8_ROW    R46, R54, R3

    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_BRA               .supp_klp, PRED_PT, CTRL_ALU(5)

.supp_red:
    ; Exact 6-shuffle 4-row butterfly reduction (offsets 16, 16, 8, 4, 2, 1)!
    T7_WARP_SUM4_F32    R0, R1, R2, R3, R24, R30, R31, R32, R33

    ; Lanes 0, 8, 16, 24 write final FP32 logits for rows 0..3
    S_LOP3_I            R30, R24, 7, LOP3_AND, CTRL_ALU(1)  ; lane & 7
    S_SHF_R_U32_I       R31, R24, 3, CTRL_ALU(4)            ; j = lane >> 3 (0..3)
    S_ISETP_U32_I       CMP_NE, P0, R30, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_R           R32, R26, R31, RZ, CTRL_ALU(6)      ; out_idx = base_idx + j
    S_ISETP_U32_R       CMP_GE, P0, R32, R27, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; diamond-vfp6-v2 (c0[0x2e8] != 0, scale_shift=128.0): exact FP32 multiply by 2^-7
    S_MOV_C0            R35, DIA_I8G64_V2_C0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R35, 0, CTRL_YLD(13)
    S_FMUL_I            R0, R0, DIA_I8G64_F32_INV128, CTRL_ALU(6), PRED_P2

    ; Check invalid_mask bit j -> output -inf if row was >= M_local
    S_SHF_L_U32_R       R33, R29, R31, RZ, CTRL_ALU(6)      ; 1 << j
    S_LOP3_R            R33, R28, R33, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, F32_NEG_INF, CTRL_YLD(12)
    S_FSEL_R            R0, R34, R0, P1, CTRL_ALU(6)

    S_MOV_C0            R36, 0x160, CTRL_ALU(1)             ; out_logits_va
    S_MOV_C0            R37, 0x164, CTRL_ALU(1)
    S_MOV_C0            R35, 0x194, CTRL_ALU(6)             ; out_stride
    S_ISETP_U32_I       CMP_NE, P2, R35, 0, CTRL_YLD(13)
    S_SEL_R             R35, R35, R27, P2, CTRL_ALU(6)      ; stride ? stride : n_supp
    S_IMAD_R            R32, R57, R35, R32, CTRL_ALU(6)     ; {R57(O),R35(O),R32(E)} = 0 conflict!
    S_IMAD_WIDE_U32_I   R36, R32, 4, R36, CTRL_ALU(6)
    S_STG_E             R36, 0, R0, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    T7_PAD_256

; ============================================================================
; 1b. k_warp_bitonic_top16_merge_sm70
;     Single-launch ballot-skipped 32-lane warp-bitonic Top-16 merge over
;     M_base (e.g. 16,384/GPU for 32K TP=2) + <= 512 dynamic supplement logits,
;     with deterministic 64-bit (order_float(logit), ~canonical_vocab_id)
;     tiebreak (lowest canonical vocab ID wins ties) and lazy perm_to_vocab LUT!
;
;     grid = (B, 1, 1), block = 256 (8w), regs = 64 (MaxR<=R40), smem = 0x400
;     SMEM layout (1,024 B, 0-way bank-conflict-free):
;       0x000..0x3FF: warp_top16[8][16] of {u32 key_hi, u32 key_lo} (w*128 + lane*8)
;     cbuf0 ABI:
;       0x160 u64 out_val_va      ([B, 16] FP32 descending)
;       0x168 u64 out_id_va       ([B, 16] u32 canonical vocab IDs)
;       0x170 u64 base_logits_va  ([B, base_stride] FP32)
;       0x178 u64 supp_logits_va  ([B, supp_stride] FP32; 0 -> skip supplement)
;       0x180 u64 supp_ids_va     ([n_supp] u32 canonical vocab IDs)
;       0x188 u64 perm_lut_va     ([vocab_size] u32 perm_to_vocab; 0 -> identity)
;       0x190 u64 state_va        (optional; !=0 -> [+16]=B, [+64]=n_supp)
;       0x198 u32 M_base          (e.g. 16384 for 32K TP=2, 32768 for 64K TP=2)
;       0x19c u32 n_supp_imm      (0..512)
;       0x1a0 u32 B_imm           (1..8)
;       0x1a4 u32 vocab_off       (0 on GPU 0, 124160 on GPU 1)
;       0x1a8 u32 base_stride     (0 -> M_base)
;       0x1ac u32 supp_stride     (0 -> n_supp)
; ============================================================================

; Helper: Convert IEEE-754 FP32 bits (%1) -> unsigned order_float key (%2).
;   Canonicalizes -0.0 -> +0.0, maps NaN -> 0 (strictly below -inf = 0x007FFFFF).
;   Uses %3, %4 scratch, P2, P3.
%macro T7_ORDER_FLOAT 4
    S_ISETP_U32_I       CMP_NE, P2, %1, 0x80000000, CTRL_ALU(1) ; not -0.0?
    S_LOP3_I            %3, %1, 0x7fffffff, LOP3_AND, CTRL_ALU(4) ; abs bits
    S_ISETP_U32_I       CMP_LE, P3, %3, 0x7f800000, CTRL_YLD(12) ; not NaN? (P2 >= 13c!)
    S_SEL_I             %2, %1, 0, P2, CTRL_ALU(6)          ; canon -0.0 -> +0.0
    S_ISETP_S32_I       CMP_LT, P2, %2, 0, CTRL_ALU(1)      ; sign bit == 1?
    S_MOV_I             %4, 0xffffffff, CTRL_YLD(12)        ; neg mask
    S_SEL_I             %4, %4, 0x80000000, P2, CTRL_ALU(6) ; neg->0xFFFFFFFF, pos->0x80000000
    S_LOP3_R            %2, %2, %4, LOP3_XOR, CTRL_ALU(6)   ; order_float(bits)
    S_SEL_I             %2, %2, 0, P3, CTRL_ALU(6)          ; NaN -> 0
%endmacro

; Helper: 1 step of 64-bit unsigned (R2=hi, R3=lo) bitonic compare-exchange.
;   Args: %1=j (1,2,4,8,16), %2=k (2,4,8,16,32; 32 -> all descending!).
;   Uses R9=const 1, R12=lane, scratch R16..R21, P2, P3, P4, bars 0..1.
%macro T7_BITONIC_STEP 2
    S_SHFL_BFLY         R16, R2, %1, CTRL_WR(0, 1)          ; partner_hi (bar 0)
    S_SHFL_BFLY         R17, R3, %1, CTRL_WR(1, 1)          ; partner_lo (bar 1)
    ; Compute want_min (R18 in {0,1}):
    ;   k < 32:  ((lane & j) != 0) ^ ((lane & k) != 0)
    ;   k == 32: ((lane & j) != 0)
    %if %2 < 32
        S_LOP3_I        R18, R12, %1, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I        R19, R12, %2, LOP3_AND, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, P2, R18, 0, CTRL_ALU(1)
        S_ISETP_U32_I   CMP_NE, P3, R19, 0, CTRL_YLD(12)
        S_SEL_I         R18, R9, 0, P2, CTRL_ALU(1)
        S_SEL_I         R19, R9, 0, P3, CTRL_ALU(6)
        S_LOP3_R        R18, R18, R19, LOP3_XOR, CTRL_ALU(1) ; want_min
    %else
        S_LOP3_I        R18, R12, %1, LOP3_AND, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_NE, P2, R18, 0, CTRL_YLD(13)
        S_SEL_I         R18, R9, 0, P2, CTRL_ALU(1)         ; want_min
    %endif
    ; P_partner_gt = (R16 > R2) || (R16 == R2 && R17 > R3)
    S_ISETP_U32_R       CMP_GT, P2, R16, R2, CTRL_WAIT(3, 1) ; wait bars 0+1!
    S_ISETP_U32_R       CMP_EQ, P3, R16, R2, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R17, R3, CTRL_YLD(12)
    S_SEL_I             R19, R9, 0, P2, CTRL_ALU(1)         ; hi_gt
    S_SEL_I             R20, R9, 0, P3, CTRL_ALU(1)         ; hi_eq
    S_SEL_I             R21, R9, 0, P4, CTRL_ALU(6)         ; lo_gt
    S_LOP3_R            R20, R20, R21, LOP3_AND, CTRL_ALU(6) ; hi_eq & lo_gt
    S_LOP3_R            R19, R19, R20, LOP3_OR,  CTRL_ALU(6) ; pgt in {0,1}
    S_LOP3_R            R19, R19, R18, LOP3_XOR, CTRL_ALU(6) ; take_partner = pgt ^ want_min
    S_ISETP_U32_I       CMP_NE, P2, R19, 0, CTRL_YLD(13)
    S_SEL_R             R2,  R16, R2, P2, CTRL_ALU(1)
    S_SEL_R             R3,  R17, R3, P2, CTRL_ALU(6)
%endmacro

align 256
k_warp_bitonic_top16_merge_sm70:
    S_S2R               R10, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R11, SR_CTAID_X, CTRL_WR(1, 1)      ; b   (0..B-1)
    S_S2R               R12, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R16, 0x190, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x194, CTRL_ALU(1)
    S_MOV_C0            R24, 0x198, CTRL_ALU(1)             ; M_base
    S_MOV_C0            R25, 0x19c, CTRL_ALU(1)             ; n_supp_imm
    S_MOV_C0            R26, 0x1a0, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R27, 0x1a4, CTRL_ALU(6)             ; vocab_off

    S_LOP3_R            R18, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_LDG_E             R26, R16, 16, CTRL_WR(3, 1), PRED_P0 ; B
    S_LDG_E             R25, R16, 64, CTRL_WR(3, 2), PRED_P0 ; n_supp = state[+64]

    S_ISETP_U32_R       CMP_GE, P0, R11, R26, CTRL_WAIT_YLD(15, 13) ; wait S2R + state!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R13, R10, 5, CTRL_ALU(1)            ; wid (0..7)
    S_MOV_I             R9,  1, CTRL_ALU(1)                 ; const 1 (ODD!)
    S_MOV_I             R0,  0, CTRL_ALU(1)                 ; best_hi = 0
    S_MOV_I             R1,  0, CTRL_ALU(1)                 ; best_lo = 0
    S_MOV_I             R6,  0, CTRL_ALU(1)                 ; th_hi = 0
    S_MOV_I             R7,  0, CTRL_ALU(1)                 ; th_lo = 0

    ; Compute base_row_va (R30:31) = base_logits_va + b * base_stride * 4
    S_MOV_C0            R30, 0x170, CTRL_ALU(1)
    S_MOV_C0            R31, 0x174, CTRL_ALU(1)
    S_MOV_C0            R32, 0x1a8, CTRL_ALU(1)             ; base_stride
    S_MOV_C0            R34, 0x188, CTRL_ALU(1)             ; perm_lut_va
    S_MOV_C0            R35, 0x18c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_YLD(13)
    S_SEL_R             R32, R32, R24, P0, CTRL_ALU(6)      ; stride ? stride : M_base
    S_IMAD_R            R32, R11, R32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R32, 4, R30, CTRL_ALU(1)       ; base_row_va
    S_LOP3_R            R36, R34, R35, LOP3_OR, CTRL_ALU(6) ; perm_lut != 0? (R36)

    ; ========================================================================
    ; Loop 1: Ballot-Skipped Streaming Scan over Base 32K Logits (M_base)
    ;   Each warp strides by 256 (8 warps x 32 lanes = 100% coalesced!)
    ; ========================================================================
    S_MOV_R             R28, R10, CTRL_ALU(6)               ; idx = tid (wid*32 + lane)

.bt_baselp:
    ; Whole warp exits when warp's base (idx - lane) >= M_base
    S_ISUB_R            R16, R28, R12, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R16, R24, CTRL_YLD(13)
    S_BRA               .bt_supp_init, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P1, R28, R24, CTRL_ALU(1)   ; lane in-bounds?
    S_IMAD_WIDE_U32_I   R38, R28, 4, R30, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_YLD(12)                ; default 0 if OOB
    S_LDG_E             R16, R38, 0, CTRL_WR(0, 2), PRED_P1 ; logit bits (bar 0)
    S_NOP               CTRL_WAIT(1, 1)
    T7_ORDER_FLOAT      R16, R17, R18, R19                  ; order_float(logit)
    S_SEL_I             R4,  R17, 0, P1, CTRL_ALU(6)        ; c_hi (0 if OOB or NaN)

    ; Fast ballot filter: P_cand = (c_hi >= th_hi) && (c_hi != 0)
    S_ISETP_U32_R       CMP_GE, P1, R4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R4, 0,  CTRL_YLD(12)
    S_SEL_I             R16, R9, 0, P1, CTRL_ALU(1)
    S_SEL_I             R17, R9, 0, P2, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R16, 0, CTRL_YLD(13)    ; P1 = P_cand
    S_VOTE_ANY          R29, P0, P1, CTRL_YLD(13)           ; R29 = 32-bit ballot!
    S_BRA               .bt_basenxt, PRED_NP0, CTRL_ALU(5)  ; >99% chunks skipped here!

    ; Lazy perm_to_vocab LUT lookup ONLY on threshold-passing lanes (P1 == 1)!
    S_IADD3_R           R16, R28, R27, RZ, CTRL_ALU(6)      ; pid = idx + vocab_off
    S_ISETP_U32_I       CMP_NE, P2, R36, 0, CTRL_YLD(13)    ; perm_lut_va != 0?
    S_SEL_I             R17, R9, 0, P1, CTRL_ALU(1)
    S_SEL_I             R18, R9, 0, P2, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R18, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R17, 0, CTRL_ALU(1)     ; P2 = P_cand && has_lut
    S_IMAD_WIDE_U32_I   R38, R16, 4, R34, CTRL_YLD(12)
    S_LDG_E             R16, R38, 0, CTRL_WR(0, 2), PRED_P2 ; canonical_id = perm_lut[pid]
    S_LOP3_I            R5,  R16, 0xffffffff, LOP3_XOR, CTRL_WAIT(1, 6) ; ~canonical_id
    ; Zero out non-passing lanes so they cannot disturb the bitonic merge
    S_SEL_I             R4,  R4, 0, P1, CTRL_ALU(1)
    S_SEL_I             R5,  R5, 0, P1, CTRL_ALU(6)

    ; Check low-16 ballot (R29 & 0xFFFF)
    S_LOP3_I            R16, R29, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_BRA               .bt_base_hi, PRED_P0, CTRL_ALU(5)

    S_SHFL_BFLY         R16, R4, 16, CTRL_WR(0, 1)          ; low-16 -> lanes 16..31
    S_SHFL_BFLY         R17, R5, 16, CTRL_WR(1, 2)
    S_ISETP_U32_I       CMP_LT, P5, R12, 16, CTRL_WAIT_YLD(3, 12)
    S_SEL_R             R2,  R0, R16, P5, CTRL_ALU(1)
    S_SEL_R             R3,  R1, R17, P5, CTRL_ALU(1)
    S_MOV_I             R8,  0, CTRL_ALU(6)                 ; ret_id = 0
    S_BRA               .bt_merge, PRED_PT, CTRL_ALU(5)

.bt_ret0:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(6)
    S_SHFL_IDX          R6, R0, 15, CTRL_WR(0, 1)           ; update th_hi from lane 15
    S_SHFL_IDX          R7, R1, 15, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)

.bt_base_hi:
    S_SHF_R_U32_I       R16, R29, 16, CTRL_ALU(6)           ; high-16 ballot
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_BRA               .bt_basenxt, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_LT, P5, R12, 16, CTRL_YLD(13)
    S_SEL_R             R2,  R0, R4, P5, CTRL_ALU(1)        ; lanes 16..31 already hold hi16!
    S_SEL_R             R3,  R1, R5, P5, CTRL_ALU(1)
    S_MOV_I             R8,  1, CTRL_ALU(6)                 ; ret_id = 1
    S_BRA               .bt_merge, PRED_PT, CTRL_ALU(5)

.bt_ret1:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(6)
    S_SHFL_IDX          R6, R0, 15, CTRL_WR(0, 1)
    S_SHFL_IDX          R7, R1, 15, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)

.bt_basenxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R28, R28, 256, RZ, CTRL_ALU(6)
    S_BRA               .bt_baselp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Loop 2: Ballot-Skipped Scan over Dynamic Supplement Logits (<= 512)
    ; ========================================================================
.bt_supp_init:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MOV_C0            R30, 0x178, CTRL_ALU(1)             ; supp_logits_va
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x180, CTRL_ALU(1)             ; supp_ids_va
    S_MOV_C0            R35, 0x184, CTRL_ALU(1)
    S_MOV_C0            R32, 0x1ac, CTRL_ALU(6)             ; supp_stride

    S_LOP3_R            R16, R30, R31, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R17, R34, R35, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R25, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R17, 0, CTRL_YLD(11)
    S_BRA               .bt_wred, PRED_P0, CTRL_ALU(5)
    S_BRA               .bt_wred, PRED_P1, CTRL_ALU(5)
    S_BRA               .bt_wred, PRED_P2, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P0, R32, 0, CTRL_YLD(13)
    S_SEL_R             R32, R32, R25, P0, CTRL_ALU(6)      ; supp_stride ? supp_stride : n_supp
    S_IMAD_R            R32, R11, R32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R32, 4, R30, CTRL_ALU(1)       ; supp_row_va
    S_MOV_R             R28, R10, CTRL_ALU(6)               ; s = tid

.bt_supplp:
    S_ISUB_R            R16, R28, R12, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R16, R25, CTRL_YLD(13)
    S_BRA               .bt_wred, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P1, R28, R25, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R28, 4, R30, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_YLD(12)
    S_LDG_E             R16, R38, 0, CTRL_WR(0, 2), PRED_P1 ; supp logit (bar 0)
    S_NOP               CTRL_WAIT(1, 1)
    T7_ORDER_FLOAT      R16, R17, R18, R19
    S_SEL_I             R4,  R17, 0, P1, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P1, R4, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R4, 0,  CTRL_YLD(12)
    S_SEL_I             R16, R9, 0, P1, CTRL_ALU(1)
    S_SEL_I             R17, R9, 0, P2, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R16, 0, CTRL_YLD(13)
    S_VOTE_ANY          R29, P0, P1, CTRL_YLD(13)
    S_BRA               .bt_suppnxt, PRED_NP0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R38, R28, 4, R34, CTRL_ALU(6)       ; &supp_ids[s]
    S_LDG_E             R16, R38, 0, CTRL_WR(0, 2), PRED_P1 ; canonical supp_id (bar 0)
    S_LOP3_I            R5,  R16, 0xffffffff, LOP3_XOR, CTRL_WAIT(1, 6) ; ~supp_id
    S_SEL_I             R4,  R4, 0, P1, CTRL_ALU(1)
    S_SEL_I             R5,  R5, 0, P1, CTRL_ALU(6)

    S_LOP3_I            R16, R29, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_BRA               .bt_supp_hi, PRED_P0, CTRL_ALU(5)

    S_SHFL_BFLY         R16, R4, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R5, 16, CTRL_WR(1, 2)
    S_ISETP_U32_I       CMP_LT, P5, R12, 16, CTRL_WAIT_YLD(3, 12)
    S_SEL_R             R2,  R0, R16, P5, CTRL_ALU(1)
    S_SEL_R             R3,  R1, R17, P5, CTRL_ALU(1)
    S_MOV_I             R8,  2, CTRL_ALU(6)                 ; ret_id = 2
    S_BRA               .bt_merge, PRED_PT, CTRL_ALU(5)

.bt_ret2:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(6)
    S_SHFL_IDX          R6, R0, 15, CTRL_WR(0, 1)
    S_SHFL_IDX          R7, R1, 15, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)

.bt_supp_hi:
    S_SHF_R_U32_I       R16, R29, 16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_BRA               .bt_suppnxt, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_LT, P5, R12, 16, CTRL_YLD(13)
    S_SEL_R             R2,  R0, R4, P5, CTRL_ALU(1)
    S_SEL_R             R3,  R1, R5, P5, CTRL_ALU(1)
    S_MOV_I             R8,  3, CTRL_ALU(6)                 ; ret_id = 3
    S_BRA               .bt_merge, PRED_PT, CTRL_ALU(5)

.bt_ret3:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(6)
    S_SHFL_IDX          R6, R0, 15, CTRL_WR(0, 1)
    S_SHFL_IDX          R7, R1, 15, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)

.bt_suppnxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R28, R28, 256, RZ, CTRL_ALU(6)
    S_BRA               .bt_supplp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 3: 8-Warp SMEM Top-16 Reduce -> Final Sorted [16] Output
    ; ========================================================================
.bt_wred:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_SHF_R_U32_2R      R16, RZ, 25, R13, CTRL_ALU(1)       ; wid * 128
    S_SHF_R_U32_2R      R17, RZ, 29, R12, CTRL_ALU(4)       ; lane * 8
    S_IADD3_R           R16, R16, R17, RZ, CTRL_ALU(1)      ; wid*128 + lane*8
    S_ISETP_U32_I       CMP_LT, P5, R12, 16, CTRL_YLD(12)
    S_STS_64            R16, 0, R0, CTRL_RD(5, 2), PRED_P5  ; 0-way bank-conflict-free!
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Only warp 0 merges warps 1..7 into final CTA Top-16
    S_ISETP_U32_I       CMP_NE, P0, R13, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_I             R28, 1, CTRL_ALU(6)                 ; w = 1..7

.bt_wlp:
    S_ISETP_U32_I       CMP_GE, P0, R28, 8, CTRL_YLD(13)
    S_BRA               .bt_out, PRED_P0, CTRL_ALU(5)

    S_IADD3_I           R16, R12, -16, RZ, CTRL_ALU(6)      ; lane - 16
    S_SHF_R_U32_2R      R17, RZ, 25, R28, CTRL_ALU(1)       ; w * 128
    S_SHF_R_U32_2R      R16, RZ, 29, R16, CTRL_ALU(4)       ; (lane - 16) * 8
    S_IADD3_R           R16, R17, R16, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P1, R12, 16, CTRL_YLD(12)
    S_MOV_R             R2,  R0, CTRL_ALU(1)
    S_MOV_R             R3,  R1, CTRL_ALU(1)
    S_LDS_64            R2,  R16, 0, CTRL_WR(0, 2), PRED_P1 ; lanes 16..31 load warp w!
    S_MOV_I             R8,  4, CTRL_WAIT(1, 6)             ; ret_id = 4
    S_BRA               .bt_merge, PRED_PT, CTRL_ALU(5)

.bt_ret4:
    S_MOV_R             R0, R2, CTRL_ALU(1)
    S_MOV_R             R1, R3, CTRL_ALU(6)
    S_IADD3_I           R28, R28, 1, RZ, CTRL_ALU(6)
    S_BRA               .bt_wlp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Shared 15-Step 32-Lane Full Bitonic Sort (R2=hi, R3=lo -> descending!)
    ;   Returned via R8 in {0,1,2,3,4} (zero code bloat, fits inside L0I$!)
    ; ========================================================================
.bt_merge:
    ; k = 2
    T7_BITONIC_STEP     1, 2
    ; k = 4
    T7_BITONIC_STEP     2, 4
    T7_BITONIC_STEP     1, 4
    ; k = 8
    T7_BITONIC_STEP     4, 8
    T7_BITONIC_STEP     2, 8
    T7_BITONIC_STEP     1, 8
    ; k = 16
    T7_BITONIC_STEP     8, 16
    T7_BITONIC_STEP     4, 16
    T7_BITONIC_STEP     2, 16
    T7_BITONIC_STEP     1, 16
    ; k = 32 (all descending -> lanes 0..15 hold exact Top-16!)
    T7_BITONIC_STEP     16, 32
    T7_BITONIC_STEP     8,  32
    T7_BITONIC_STEP     4,  32
    T7_BITONIC_STEP     2,  32
    T7_BITONIC_STEP     1,  32

    S_ISETP_U32_I       CMP_EQ, P0, R8, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R8, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R8, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R8, 3, CTRL_YLD(12)
    S_BRA               .bt_ret0, PRED_P0, CTRL_ALU(5)
    S_BRA               .bt_ret1, PRED_P1, CTRL_ALU(5)
    S_BRA               .bt_ret2, PRED_P2, CTRL_ALU(5)
    S_BRA               .bt_ret3, PRED_P3, CTRL_ALU(5)
    S_BRA               .bt_ret4, PRED_PT, CTRL_ALU(5)

.bt_out:
    S_ISETP_U32_I       CMP_GE, P0, R12, 16, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Lossless inverse: val = inv_order_float(R0), vocab_id = ~R1 (empty R0==0 -> -inf, 0xFFFFFFFF)
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_ALU(1)      ; non-empty slot?
    S_ISETP_S32_I       CMP_LT, P2, R0, 0, CTRL_ALU(1)      ; bit 31 == 1 (pos)?
    S_MOV_I             R16, 0x80000000, CTRL_YLD(12)
    S_SEL_I             R16, R16, 0xffffffff, P2, CTRL_ALU(6)
    S_LOP3_R            R17, R0, R16, LOP3_XOR, CTRL_ALU(1) ; exact FP32 bits
    S_LOP3_I            R18, R1, 0xffffffff, LOP3_XOR, CTRL_ALU(6) ; exact vocab_id
    S_SEL_I             R17, R17, F32_NEG_INF, P1, CTRL_ALU(1)
    S_SEL_I             R18, R18, 0xffffffff,  P1, CTRL_ALU(6)

    S_MOV_C0            R20, 0x160, CTRL_ALU(1)             ; out_val_va
    S_MOV_C0            R21, 0x164, CTRL_ALU(1)
    S_MOV_C0            R22, 0x168, CTRL_ALU(1)             ; out_id_va
    S_MOV_C0            R23, 0x16c, CTRL_ALU(6)
    S_IMAD_I            R19, R11, 16, R12, CTRL_ALU(6)      ; b*16 + lane
    S_IMAD_WIDE_U32_I   R20, R19, 4, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R19, 4, R22, CTRL_ALU(6)
    S_STG_E             R20, 0, R17, CTRL_RD(5, 1)
    S_STG_E             R22, 0, R18, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    T7_PAD_256

; ============================================================================
; 2. k_gemv_bn8_hmma_fp8e4m3_sm70
;    3-instruction LUT-free FP8 E4M3 -> FP16x2 (seventy e4m3x2_to_half2) DFlash2
;    drafter GEMV on Volta HMMA.884.F32.F32.ROW.COL for B = 1..8!
;      PRMT(0x9180 / 0xB3A2) + SHF.R.U32(RZ, 25, v) [== v<<7] + LOP3(AND 0xBF80BF80)
;    -> exact e4m3 * 2^-8 for ALL 254 finite codes incl. all 14 subnormals!
;    2^8 is folded into per-row FP16/FP32 S_eff (<= 37,408.0), applied once in
;    the epilogue (0 HMUL2 in K-loop -> HMUL2.FTZ == 0!), with optional per-token
;    MLP down-proj input unscaling x_scale_va[tok].
;
;    Tile QT_FP8E4M3_RD32 = 123: 8,192 B / [32 rows x 256 K] = 1.000 B/wt (256B-aligned):
;      +0..8191: 8 sub-blocks x 1,024 B (fp8[32 RD32 slots][8 u32])
;    grid = (M_eff/32, split_k, 1), block = 256 (8w), regs = 64 (MaxR<=R59), smem = 0x2400
;    cbuf0 ABI (drop-in compatible with emit_bn8_gemm + optional scale ptrs):
;      0x160 u64 out_va          0x168 u64 w_fp8_va        0x170 u64 x_f16_va
;      0x178 u64 state_va        0x180 u32 M               0x184 u32 K
;      0x188 u32 out_stride      0x18c u32 out_flag (bits[1:0]: 2=FP16 else FP32; bit2: 4=FP16 S_eff else FP32 S_eff)
;      0x190 u32 split_k         0x194 u32 M_active        0x198 u32 B_imm
;      0x1a0 u64 row_scales_va   ([M] FP32 or FP16 S_eff = S_row * 256.0; 0 -> 256.0f)
;      0x1a8 u64 x_scale_va      (optional [B] FP32 per-token input unscale; 0 -> 1.0f)
; ============================================================================

; Exact 3-inst/2-wt FP8 E4M3 -> FP16x2 unpack (12 INT32 insts / 8 weights, 0 HMUL2, 0 LUT!)
;   Args: %1=w_lo (4 bytes), %2=w_hi (4 bytes), %3=wait_mask (0 or 2)
;   Uses R56 = 0xBF80BF80; outputs exact e4m3 * 2^-8 FP16x2 into R32..R35!
%macro T7_FP8E4M3_UNPACK_TO_R32 3
    S_PRMT_I            R32, %1, 0x9180, RZ, CTRL_WAIT(%3, 1)
    S_PRMT_I            R33, %1, 0xb3a2, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, %2, 0x9180, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, %2, 0xb3a2, RZ, CTRL_ALU(1)    ; R32 gap = 4c (INT->INT!)
    S_SHF_R_U32_2R      R32, RZ, 25, R32, CTRL_ALU(1)       ; R32 << 7
    S_SHF_R_U32_2R      R33, RZ, 25, R33, CTRL_ALU(1)       ; R33 << 7
    S_SHF_R_U32_2R      R34, RZ, 25, R34, CTRL_ALU(1)       ; R34 << 7
    S_SHF_R_U32_2R      R35, RZ, 25, R35, CTRL_ALU(1)       ; R35 << 7 (R32 gap = 4c!)
    S_LOP3_R            R32, R32, R56, LOP3_AND, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R33, R33, R56, LOP3_AND, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R34, R34, R56, LOP3_AND, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_LOP3_R            R35, R35, R56, LOP3_AND, CTRL_ALU(6) ; INT -> HMMA >= 6c!
%endmacro

align 256
k_gemv_bn8_hmma_fp8e4m3_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; bm (0..M_eff/32-1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)      ; sk (0..split_k-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)

    %assign _t7z 0
    %rep 8
        S_MOV_I         _t7z, F32_ZERO, CTRL_ALU(1)
        %assign _t7z (_t7z + 1)
    %endrep

    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x194, CTRL_ALU(6)             ; M_active

    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R17, R16, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(12)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2 ; B = state[+16] (bar 4)
    S_SEL_R             R17, R17, R16, P3, CTRL_ALU(6)
    S_SEL_R             R16, R17, R16, P4, CTRL_WAIT(15, 6) ; M_eff, wait S2R(0..3)!
    S_SHF_R_U32_2R      R18, RZ, 27, R8, CTRL_ALU(6)        ; bm * 32
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_YLD(13)
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(16, 13) ; wait B bar 4!
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)        ; clamp B <= 8

    S_SHF_R_U32_I       R55, R12, 8, CTRL_ALU(1)            ; n_sb = K / 256
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .fp8_nosk, PRED_P2, CTRL_ALU(5)

    T7_CEIL_DIV_U32     R19, R55, R13, R16, R17, R18, R20
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)       ; sb_start
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)          ; sb_end
    S_BRA               .fp8_skok, PRED_PT, CTRL_ALU(5)
.fp8_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)
.fp8_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; X loader: tok = tid>>5 == warp_id (0..7), c32 = tid&31 (0..31)
    S_SHF_R_U32_I       R17, R57, 5,  CTRL_ALU(1)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)   ; P0 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3,  CTRL_ALU(1)           ; chunk64_x
    S_LOP3_I            R20, R18, 7,  LOP3_AND, CTRL_ALU(6) ; c8_x
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)            ; sb_start * 256
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)            ; c32 * 8
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)       ; x_ptr

    ; s_x_st (R48) = chunk64_x*1024 + tok*128 + ((c8_x ^ tok) << 4)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)

    ; Tile base ptr R40:41 = w_fp8_va + (bm*n_sb + sb_start)*8192 + warp_id*1024 + slot*32
    S_IMAD_R            R16, R8, R55, R53, CTRL_ALU(6)      ; {R8(E),R55(O),R53(O)} = 0 conflict!
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, 8192, R40, CTRL_ALU(1)
    T7_CALC_SLOT        R28, R58, R25, R26, R27
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(6)       ; slot * 32
    S_IMAD_I            R25, R17, 1024, R25, CTRL_ALU(6)    ; warp_id*1024 + slot*32
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(1)       ; fp8_ptr

    ; Pre-swizzled 0-way X LDS base R49 (c=0, buf=0)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1,  CTRL_ALU(1)
    S_LOP3_I            R24, R17, 1,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(1)
    S_SHL_I             R24, R24, 2,  CTRL_ALU(6)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1,           CTRL_ALU(1)       ; const 1 (ODD!)
    S_MOV_I             R56, T7_FP8_MASK, CTRL_ALU(6)       ; 0xBF80BF80 (EVEN!)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .fp8_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (2x LDG.E.128.EF -> R8..15, bar 3) + X (R16..19, bar 4)
    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1)
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0,  CTRL_WR(4, 2), PRED_P0

.fp8_klp:
    ; 1. Store X -> double-buffered SMEM[R48] & ONE BAR.SYNC per SB!
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)     ; safe after bar 4 waited!
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)

    ; 2. Wait W (bar 3 = mask 8), snapshot into R36..39, R25..28, prefetch NEXT SB W!
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)          ; X chunk 0 (bar 0)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R25, R12, CTRL_ALU(1)
    S_MOV_R             R26, R13, CTRL_ALU(1)
    S_MOV_R             R27, R14, CTRL_ALU(1)
    S_MOV_R             R28, R15, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 8192, R40, CTRL_YLD(11)   ; +8192 B / SB (P6 >= 12c!)
    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1), PRED_P6

    ; --- Chunk 0 (fp8[0..1] in R36..37) ---
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    T7_FP8E4M3_UNPACK_TO_R32 R36, R37, 0
    T7_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    T7_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 1 (fp8[2..3] in R38..39) ---
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    T7_FP8E4M3_UNPACK_TO_R32 R38, R39, 0
    T7_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    T7_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 2 (fp8[4..5] in R25..26) ---
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    T7_FP8E4M3_UNPACK_TO_R32 R25, R26, 0
    T7_HMMA_RC4         0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    T7_HMMA_RC4         0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 3 (fp8[6..7] in R27..28; flip X load buf!) ---
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    T7_FP8E4M3_UNPACK_TO_R32 R27, R28, 2
    T7_HMMA_RC4         0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    T7_HMMA_RC4         0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .fp8_ep, PRED_NP6, CTRL_WAIT(2, 5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .fp8_klp, PRED_PT, CTRL_ALU(5)

.fp8_ep:
    S_BAR_SYNC          CTRL_WAIT(10, 6)
    ; 25c HMMA drain before epilogue STS.64
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_SHF_R_U32_I       R10, R57, 5,  CTRL_ALU(1)           ; warp_id (0..7)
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
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)             ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)             ; out_flag
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R24, 0x198, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R28, 0x194, CTRL_ALU(6)             ; M_active

    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R28, R20, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(12)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2
    S_SEL_R             R28, R28, R20, P4, CTRL_ALU(6)
    S_SEL_R             R20, R28, R20, P5, CTRL_ALU(6)      ; M_eff

    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(6)      ; out_stride
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P2, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(6)       ; m = bm*32 + lane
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
    S_FADD_R            R30, R30, R34, CTRL_ALU(6)          ; acc_f32 (scaled by 2^-8!)

    ; Apply per-row S_eff = S_row * 2^8 (FP32 or FP16 <= 37,408.0; default 256.0f if ptr==0)
    S_MOV_C0            R40, 0x1a0, CTRL_ALU(1)             ; row_scales_va
    S_MOV_C0            R41, 0x1a4, CTRL_ALU(1)
    S_MOV_I             R31, T7_F32_256, CTRL_ALU(6)        ; default S_eff = 256.0f
    S_LOP3_R            R32, R40, R41, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R32, 0, CTRL_YLD(13)
    S_BRA               .fp8_sc_apply, PRED_P4, CTRL_ALU(5)

    S_LOP3_I            R33, R22, 4, LOP3_AND, CTRL_ALU(6)  ; bit 2: FP16 S_eff?
    S_ISETP_U32_I       CMP_NE, P4, R33, 0, CTRL_YLD(13)
    S_BRA               .fp8_sc_f16, PRED_P4, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R40, R26, 4, R40, CTRL_ALU(6)       ; FP32 S_eff[m]
    S_LDG_E             R31, R40, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .fp8_sc_apply, PRED_PT, CTRL_ALU(5)

.fp8_sc_f16:
    S_IMAD_WIDE_U32_I   R40, R26, 2, R40, CTRL_ALU(6)       ; FP16 S_eff[m] (<= 37,408.0)
    S_LDG_E_U16         R31, R40, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R31, R31, CTRL_WAIT(1, 9)           ; >= 9c HADD2.F32!

.fp8_sc_apply:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FMUL_R            R30, R30, R31, CTRL_ALU(6)          ; acc * S_eff

    ; Optional per-token MLP down-proj input unscaling (x_scale_va[tok])
    S_MOV_C0            R40, 0x1a8, CTRL_ALU(1)             ; x_scale_va
    S_MOV_C0            R41, 0x1ac, CTRL_ALU(6)
    S_LOP3_R            R32, R40, R41, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R32, 0, CTRL_YLD(13)
    S_BRA               .fp8_out, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R40, R10, 4, R40, CTRL_ALU(6)
    S_LDG_E             R31, R40, 0, CTRL_WR(0, 2)
    S_FMUL_R            R30, R30, R31, CTRL_WAIT(1, 6)

.fp8_out:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P4, R23, 1, CTRL_YLD(13)
    S_BRA               .fp8_p_dir, PRED_NP4, CTRL_ALU(5)
    S_IMAD_R            R31, R24, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R31, R9,  R31, R26, CTRL_ALU(6)     ; {R9(O),R31(O),R26(E)} = 0 conflict!
    S_IMAD_R            R31, R10, R21, R31, CTRL_ALU(6)     ; {R10(E),R21(O),R31(O)} = 0 conflict!
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.fp8_p_dir:
    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)     ; {R10(E),R21(O),R26(E)} = 0 conflict!
    S_LOP3_I            R32, R22, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R32, 2, CTRL_YLD(13)
    S_BRA               .fp8_p_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.fp8_p_f16:
    S_F2F_F16_F32       R30, R30, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 1, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    T7_PAD_256

; ============================================================================
; 5. k_rope64_mod_fp64_sm70
;    Native Volta SM70 FP64 Modular Range-Reduced Partial RoPE-64!
;    Computes:
;      rad_f64        = double(pos) * inv_freq_f64[j]
;      turns_f64      = rad_f64 * (1.0 / (2*pi))
;      frac_turns_f64 = turns_f64 - rint(turns_f64)      (in [-0.5, +0.5])
;      frac_turns_f32 = float(frac_turns_f64)
;      cos_j = MUFU.COS(frac_turns_f32), sin_j = MUFU.SIN(frac_turns_f32)
;    (Volta MUFU.SIN/COS natively accept turns = angle / (2*pi) -> < 1e-7 rad
;    phase error at pos = 262,144 vs 1.1e-2 rad drift in naive FP32!)
;
;    Dual Mode:
;      - If qk_in_va != 0: applies split-half RoPE-64 to [B, n_heads, head_dim]
;        (in-place when qk_out_va == 0 or qk_out_va == qk_in_va; when genuinely
;        out-of-place, also copies NoPE dims [64..head_dim-1] coalesced!)
;      - If cos_out_va != 0 && h == 0: writes FP32 cos & sin tables indexed by
;        t*32+j (flags&1==0, [B, 32] relative table) OR pos*32+j (flags&1!=0,
;        absolute G_ROPE_VA table)!
;
;    grid = (n_heads, B, 1), block = 32 (1w = 32 pairs (j, j+32)), regs = 32 (MaxR<=R29), smem = 0x0
;    cbuf0 ABI:
;      0x160 u64 qk_out_va       (optional; 0 -> in-place into qk_in_va)
;      0x168 u64 qk_in_va        (optional; 0 -> cos/sin table generator mode)
;      0x170 u64 inv_freq_f64_va ([32] FP64 theta^(-2*j/64) in radians)
;      0x178 u64 cos_out_va      (optional FP32 cos output when h==0)
;      0x180 u64 sin_out_va      (optional FP32 sin output when h==0)
;      0x188 u64 state_va        (optional [+0]=start_pos, [+16]=B)
;      0x190 u32 start_pos_imm   (e.g. 262144)
;      0x194 u32 B_imm           (1..512)
;      0x198 u32 n_heads         (e.g. 12 for Q, 2 for K, 1 for table-only)
;      0x19c u32 head_dim        (0 -> 256; stride between heads in floats)
;      0x1a0 u32 row_stride      (0 -> n_heads * head_dim)
;      0x1a4 u32 flags           (bit0: 0=table idx t*32+j, 1=table idx pos*32+j)
; ============================================================================
align 256
k_rope64_mod_fp64_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; j (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h (0..n_heads-1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t (0..B-1)

    S_MOV_C0            R20, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R21, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x190, CTRL_ALU(1)             ; start_pos_imm
    S_MOV_C0            R23, 0x194, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)             ; n_heads

    S_LOP3_R            R25, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R25, 0, CTRL_YLD(13)
    S_LDG_E             R22, R20, 0,  CTRL_WR(3, 1), PRED_P0 ; start_pos (bar 3)
    S_LDG_E             R23, R20, 16, CTRL_WR(3, 2), PRED_P0 ; B         (bar 3)

    S_NOP               CTRL_WAIT(15, 1)                    ; wait S2R(0..2) + state(3)!
    S_ISETP_U32_R       CMP_GE, P0, R2, R23, CTRL_ALU(1)    ; t >= B?
    S_ISETP_U32_R       CMP_GE, P1, R1, R24, CTRL_YLD(12)   ; h >= n_heads?
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; pos (R3) = start_pos + t
    S_IADD3_R           R3, R22, R2, RZ, CTRL_ALU(6)

    ; Load inv_freq_f64[j] (R6:7, bar 1) & convert pos -> exact FP64 (R4:5, bar 0)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)             ; inv_freq_f64_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R0, 8, R14, CTRL_ALU(6)        ; &inv_freq_f64[j]
    T7_I2F_F64_U32      R4, R3, CTRL_WR(0, 4)               ; pos_f64 (XU bar 0, stall>=4!)
    S_LDG_E_64          R6, R14, 0, CTRL_WR(1, 1)           ; inv_freq_f64 (bar 1)
    S_MOV_I             R8, T7_INV_2PI_F64_LO, CTRL_ALU(1)  ; 1/(2*pi) FP64 lo
    S_MOV_I             R9, T7_INV_2PI_F64_HI, CTRL_ALU(4)  ; 1/(2*pi) FP64 hi

    ; FP64 Modular Turns Reduction (distinct barriers -> 0 XU/FP64 barrier reuse!):
    ;   rad   = pos_f64 * inv_freq_f64             (bar 2)
    ;   turns = rad * INV_2PI_F64                  (bar 3)
    ;   n     = FRND.F64(turns)                    (bar 0)
    ;   frac  = turns - n  in [-0.5, +0.5]         (bar 1)
    ;   f32   = F2F.F32.F64(frac)                  (bar 2)
    T7_DMUL             R10, R4,  R6, CTRL_WR_WAIT(2, 3, 9)
    T7_DMUL             R10, R10, R8, CTRL_WR_WAIT(3, 4, 9)
    T7_FRND_F64         R12, R10,     CTRL_WR_WAIT(0, 8, 4)
    T7_DADD_NEGC        R10, R10, R12, CTRL_WR_WAIT(1, 1, 9)
    T7_F2F_F32_F64      R14, R10,     CTRL_WR_WAIT(2, 2, 4)
    S_MUFU              MUFU_COS, R16, R14, CTRL_WR_WAIT(3, 4, 4) ; cos_j (bar 3)
    S_MUFU              MUFU_SIN, R17, R14, CTRL_WR(4, 4)         ; sin_j (bar 4)

    ; Optional cos_out_va / sin_out_va table write when h == 0
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .rp_apply, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R18, 0x178, CTRL_ALU(1)             ; cos_out_va
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)             ; sin_out_va
    S_MOV_C0            R21, 0x184, CTRL_ALU(1)
    S_MOV_C0            R27, 0x1a4, CTRL_ALU(6)             ; flags (bit0: abs pos idx)
    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R26, R20, R21, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 1,   LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R25, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R26, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R27, 0, CTRL_YLD(13)    ; flags & 1?
    S_SEL_R             R27, R3,  R2, P3, CTRL_ALU(6)       ; row_idx = (flags&1) ? pos : t
    S_IMAD_I            R27, R27, 32, R0, CTRL_ALU(6)       ; row_idx*32 + j
    S_IMAD_WIDE_U32_I   R18, R27, 4, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R27, 4, R20, CTRL_ALU(6)       ; P1/P2 >= 26c!
    S_STG_E             R18, 0, R16, CTRL_RD_WAIT(5, 8,  1), PRED_P1 ; wait cos bar 3!
    S_STG_E             R20, 0, R17, CTRL_RD_WAIT(5, 16, 2), PRED_P2 ; wait sin bar 4!
    S_NOP               CTRL_WAIT(32, 1)

.rp_apply:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Check qk_in_va != 0 -> if 0, exit cleanly (table-only mode!)
    S_MOV_C0            R18, 0x168, CTRL_ALU(1)             ; qk_in_va
    S_MOV_C0            R19, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x160, CTRL_ALU(1)             ; qk_out_va
    S_MOV_C0            R21, 0x164, CTRL_ALU(1)
    S_MOV_C0            R25, 0x19c, CTRL_ALU(1)             ; head_dim
    S_MOV_C0            R26, 0x1a0, CTRL_ALU(6)             ; row_stride

    S_LOP3_R            R27, R18, R19, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R28, R20, R21, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R27, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; If qk_out_va == 0 -> in-place (qk_out_va = qk_in_va)
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(12)
    S_SEL_R             R20, R20, R18, P1, CTRL_ALU(1)
    S_SEL_R             R21, R21, R19, P1, CTRL_ALU(1)
    S_SEL_I             R25, R25, 256, P2, CTRL_ALU(6)      ; head_dim ? head_dim : 256

    S_IMAD_R            R28, R24, R25, RZ, CTRL_ALU(1)      ; default row_stride = n_heads*head_dim
    S_ISETP_U32_I       CMP_NE, P2, R26, 0, CTRL_YLD(12)
    S_SEL_R             R26, R26, R28, P2, CTRL_ALU(6)      ; row_stride

    ; elem_off (R27) = t*row_stride + h*head_dim + j (0 bank conflicts!)
    S_MOV_R             R29, R0, CTRL_ALU(6)                ; j in ODD R29
    S_IMAD_R            R28, R2, R26, R29, CTRL_ALU(6)      ; {R2(E),R26(E),R29(O)} = 0 conflict!
    S_IMAD_R            R27, R1, R25, R28, CTRL_ALU(6)      ; {R1(O),R25(O),R28(E)} = 0 conflict!
    S_IMAD_WIDE_U32_I   R18, R27, 4, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R27, 4, R20, CTRL_ALU(6)

    S_LDG_E             R28, R18, 0,   CTRL_WR(0, 1)        ; x0 = qk[t, h, j] (bar 0)
    S_LDG_E             R29, R18, 128, CTRL_WR(0, 2)        ; x1 = qk[t, h, j+32] (bar 0)

    ; Wait x(bar 0=1) + cos(bar 3=8) + sin(bar 4=16) = mask 25!
    S_FMUL_R            R22, R28, R16, CTRL_WAIT(25, 1)     ; x0 * cos (EVEN R22)
    S_FMUL_R            R23, R28, R17, CTRL_ALU(6)          ; x0 * sin (ODD  R23)
    ; y0 = x0*cos - x1*sin ({R29(O),R17(O),R22(E)} = 0 conflict!)
    S_FFMA_NEGA_R       R22, R29, R17, R22, CTRL_ALU(1)
    ; y1 = x0*sin + x1*cos ({R29(O),R16(E),R23(O)} = 0 conflict!)
    S_FFMA_R            R23, R29, R16, R23, CTRL_ALU(6)

    S_STG_E             R20, 0,   R22, CTRL_RD(5, 1)        ; out[j]
    S_STG_E             R20, 128, R23, CTRL_RD(5, 2)        ; out[j+32]

    ; If genuinely out-of-place (R18:19 != R20:21) && head_dim > 64, copy NoPE [64..head_dim-1]!
    S_LOP3_R            R12, R18, R20, LOP3_XOR, CTRL_WAIT(32, 1) ; wait RoPE STGs bar 5!
    S_LOP3_R            R13, R19, R21, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R12, R12, R13, LOP3_OR,  CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R12, 0,  CTRL_ALU(1)    ; in-place?
    S_ISETP_U32_I       CMP_LE, P1, R25, 64, CTRL_YLD(12)   ; head_dim <= 64?
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    S_MOV_I             R14, 64, CTRL_ALU(1)                ; d = 64
    S_MOV_I             R15, 1,  CTRL_ALU(6)                ; const 1 (ODD!)
    S_IMAD_WIDE_U32_I   R18, R15, 256, R18, CTRL_ALU(1)     ; &qk_in[t, h, 64 + j]
    S_IMAD_WIDE_U32_I   R20, R15, 256, R20, CTRL_ALU(6)     ; &qk_out[t, h, 64 + j]

.rp_nope_lp:
    S_ISETP_U32_R       CMP_GE, P0, R14, R25, CTRL_YLD(13)  ; d >= head_dim?
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IADD3_R           R12, R14, R0, RZ, CTRL_ALU(6)       ; d + j
    S_ISETP_U32_R       CMP_LT, P1, R12, R25, CTRL_YLD(13)  ; d + j < head_dim?
    S_LDG_E             R28, R18, 0, CTRL_WR(0, 2), PRED_P1 ; NoPE load (bar 0)
    S_STG_E             R20, 0, R28, CTRL_RD_WAIT(5, 1, 2), PRED_P1 ; wait bar 0, store (bar 5)
    S_IADD3_I           R14, R14, 32, RZ, CTRL_WAIT(32, 1)  ; wait bar 5 BEFORE ptr advance!
    S_IMAD_WIDE_U32_I   R18, R15, 128, R18, CTRL_ALU(1)     ; +32 floats
    S_IMAD_WIDE_U32_I   R20, R15, 128, R20, CTRL_ALU(6)
    S_BRA               .rp_nope_lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    T7_PAD_256
