; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_dlsa_sm70.asm - Clean-Room Volta SM70 (GV100) SASS
;   D-LSA Latent Block-Sparse Long-Context Attention Pipeline (CHUNK=16, D=256)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> native SM70 SASS.
; Derived strictly from first principles & Volta GV100 hardware laws
; (docs/VOLTA_SM70_HARDWARE_LAWS.md). Uses ONLY existing CUDA 12.9.2 nvdisasm
; verified SM70 instruction forms (ZERO unverified opcodes; zero ATOMS!).
; Assembles both standalone and via %include after sass_sm70.inc (100% DLS_-
; prefixed local macros and constants).
;
; Exports (4 kernels, all compatible with uniform 0x11 64 KiB SMEM carveout):
;   1. k_dlsa_chunk_update_sm70     - Incremental (pos%16==15) & bulk chunk-key
;                                     builder over NoPE192 [64..255] from Q8_0_64,
;                                     optional w_sal softmax salience pooling,
;                                     legacy [d,192] & native HF [192,d] W_k
;                                     (regs=48, MaxR<=R43, smem=0x3200 = 12.5 KiB)
;   2. k_dlsa_chunk_score_sm70      - HMMA.884.F32.F32.RC chunk scorer with fused
;                                     Q_nope proj (legacy & native HF [192,d] W_q),
;                                     exp(-log_tau) temp, head_bias, outlier-safe Q,
;                                     INT8 SoA / FP16 keys, GQA mean/max/logsumexp
;                                     (regs=64, MaxR<=R59, smem=0x3500 = 13.25 KiB)
;   3. k_dlsa_radix_topk_256_sm70   - Zero-ATOMS exact 8-pass 4-bit SWAR radix
;                                     top-K (K<=256, N<=65535), optional causal
;                                     sink pinning, early exit, IEEE-754 order
;                                     key (-0==+0, -inf/-FLT_MAX/NaN rejected),
;                                     smallest-idx tie-break & chrono ascending emit
;                                     (regs=48, MaxR<=R43, smem=0x0A00 = 2.5 KiB)
;   4. k_dlsa_sparse_attn_q8_sm70   - Direct-index sparse HMMA.884.F32.F32
;                                     Q8_0_64 FlashDecode (T14-Bc32 paired 2x16
;                                     chunks/tile, software-pipelined prefetch,
;                                     shared / exact per-tok / union_mask modes,
;                                     drop-in k_flash_decode_q8_0_64_red_sm70 ABI)
;                                     (regs=96, MaxR<=R91, smem=0xFB00 = 62.75 KiB)
; ============================================================================

%ifndef SASS_SM70_INC
%define DLS_STANDALONE 1
bits 64
default rel
%include "sass_sm70.inc"
section .rodata
align 256
global sass_kernels_start, sass_kernels_end
sass_kernels_start:
%endif

%ifndef DLS_CONSTS_DEFINED
%define DLS_CONSTS_DEFINED      1
%define DLS_F32_ZERO            0x00000000
%define DLS_F32_ONE             0x3f800000
%define DLS_F32_INV_16          0x3d800000  ; 1.0f / 16.0f (exact)
%define DLS_F32_INV_6           0x3e2aaaab  ; 1.0f / 6.0f
%define DLS_F32_INV_127         0x3c010204  ; 1.0f / 127.0f
%define DLS_F32_INV_32768       0x38000000  ; 1.0f / 32768.0f (exact)
%define DLS_F32_1E_3            0x3a83126f  ; 1.0e-3f
%define DLS_F32_1E_20           0x1ebce508  ; 1.0e-20f (safe FP32 scale floor)
%define DLS_F32_1E_30           0x0da24260  ; 1.0e-30f (safe Q dynamic floor)
%define DLS_F32_3E38            0x7f61b48e  ; ~3.0e38f (finite clamp vs +inf)
%define DLS_F32_8               0x41000000  ; +8.0f = 128.0 / sqrt(256.0)
%define DLS_F32_127             0x42fe0000  ; +127.0f
%define DLS_F32_NEG_127         0xc2fe0000  ; -127.0f
%define DLS_F32_128             0x43000000  ; +128.0f
%define DLS_F32_LOG2E           0x3fb8aa3b  ; +1.44269504f
%define DLS_F32_NEG_LOG2E       0xbfb8aa3b  ; -1.44269504f
%define DLS_F32_LN2             0x3f317218  ; +0.69314718f
%define DLS_F32_126             0x42fc0000  ; +126.0f (safe ex2 upper clamp)
%define DLS_F32_NEG_126         0xc2fc0000  ; -126.0f (safe ex2 lower clamp)
%define DLS_F32_NEG_150         0xc3160000  ; -150.0f (ex2(-150) == +0.0f)
%define DLS_F32_NEG_INF         0xff800000  ; -inf
%define DLS_F32_NEG_BIG         0xf1800000  ; -1.267e30f (red kernel sentinel)
%define DLS_F32_F16_MAX         0x477fe000  ; +65504.0f
%define DLS_F32_F16_MIN         0xc77fe000  ; -65504.0f
%define DLS_F16X2_8             0x48004800  ; {+8.0h, +8.0h}
%define DLS_F16X2_NEG_9         0xc880c880  ; {-9.0h, -9.0h}
%define DLS_REUSE_C             (1 << 60)

; Kernel 1 (chunk_update) SMEM = 0x3200 (12,800 B = 12.50 KiB -> 5 CTAs/SM)
%define DLS_CU_SMEM_KBAR        0x0000      ; [192] f32 (768 B, aliases KTOK[0])
%define DLS_CU_SMEM_KTOK        0x0000      ; [16][192] f32 (12,288 B, 1-way)
%define DLS_CU_SMEM_WSUM        0x3000      ; [6][16] f32 (384 B, 1-way warp dots)
%define DLS_CU_SMEM_WAMAX       0x3000      ; [6] f32 (24 B, aliases WSUM)
%define DLS_CU_SMEM_SAL         0x3180      ; [16] f32 (64 B, softmax weights)
%define DLS_CU_SMEM_BYTES       0x3200

; Kernel 2 (chunk_score) SMEM = 0x3500 (13,568 B = 13.25 KiB)
%define DLS_CS_SMEM_Q16         0x0000      ; [8][256] f16 (4,096 B, swiz col16^row)
%define DLS_CS_SMEM_K16         0x1000      ; [128][32] f16 (8,192 B, swiz col16^sw)
%define DLS_CS_SMEM_QF32        0x1000      ; alias [6][192] f32 (4,608 B, prologue)
%define DLS_CS_SMEM_WAMAX       0x2200      ; alias [4] f32 (16 B, prologue)
%define DLS_CS_SMEM_QR          0x2240      ; alias [6][64] f32 (1,536 B, ends 0x2840 <= 0x3000)
%define DLS_CS_SMEM_KSC         0x3000      ; [128] f32 (512 B)
%define DLS_CS_SMEM_QBIAS       0x3200      ; [8] f32 (32 B)
%define DLS_CS_SMEM_QSC         0x3220      ; [8] f32 (32 B)
%define DLS_CS_SMEM_SOUT        0x3240      ; [4][32] f32 (512 B)
%define DLS_CS_SMEM_BYTES       0x3500

; Kernel 3 (radix_topk_256) SMEM = 0x0A00 (2,560 B = 2.50 KiB)
%define DLS_TK_SMEM_WHIST       0x0000      ; [16][16] u32 (1,024 B)
%define DLS_TK_SMEM_WEQ         0x0000      ; alias [16] u32 (64 B)
%define DLS_TK_SMEM_WEQ_OFF     0x0040      ; alias [16] u32 (64 B)
%define DLS_TK_SMEM_WKEEP       0x0080      ; alias [16] u32 (64 B)
%define DLS_TK_SMEM_WKEEP_OFF   0x00C0      ; alias [16] u32 (64 B)
%define DLS_TK_SMEM_CTRL        0x0400      ; [16] u32 (64 B)
%define DLS_TK_SMEM_OUT         0x0500      ; [256] i32 (1,024 B, 16B-aligned)
%define DLS_TK_SMEM_BYTES       0x0A00

; Kernel 4 (sparse_attn_q8) SMEM = 0xFB00 (64,256 B = 62.75 KiB, T14-Bc32)
%define DLS_FA_SMEM_Q           0x0000      ; [6][8][256] f16 (24,576 B)
%define DLS_FA_SMEM_K           0x6000      ; [32][256] f16 (16,384 B)
%define DLS_FA_SMEM_P           0x6000      ; alias [6][8][32] f16 (3,072 B)
%define DLS_FA_SMEM_V           0xA000      ; [32][256] f16 (16,384 B)
%define DLS_FA_SMEM_S           0xE000      ; [6][8][32] f32 (6,144 B)
%define DLS_FA_SMEM_KSC         0xF800      ; [4][32] f32 (512 B)
%define DLS_FA_SMEM_CORR        0xFA00      ; [6][8] f32 (192 B)
%define DLS_FA_SMEM_META0       0xFAC0      ; {B, split_k, split_id, p_start_dense}
%define DLS_FA_SMEM_META1       0xFAD0      ; {n_sel, local_start_chunk, max_end, route_base}
%define DLS_FA_SMEM_TILE0       0xFAE0      ; {p_lo, mask_lo, p_hi, mask_hi} ping
%define DLS_FA_SMEM_TILE1       0xFAF0      ; {p_lo, mask_lo, p_hi, mask_hi} pong
%define DLS_FA_SMEM_BYTES       0xFB00
%endif

global k_dlsa_chunk_update_sm70
global k_dlsa_chunk_score_sm70
global k_dlsa_radix_topk_256_sm70
global k_dlsa_sparse_attn_q8_sm70

; ============================================================================
; Shared Local Helper Macros (100% DLS_-prefixed, verified SM70 encodings)
; ============================================================================

; Pad to 256-byte boundary relative to base symbol %1
%macro DLS_PAD_256 1
    %rep 16
        %if (($ - %1) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; Verified SM70 register-indexed SHFL.IDX PT, Rd, Ra, Rb, 0x1f (isa.py:265)
%macro DLS_SHFL_IDX_R 4-5 PRED_PT
    dq (0x1f0000000589 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000000e0000 | (%4))
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.COL (A.reuse & B.reuse on steps 0..2)
%macro DLS_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; 4-step Volta HMMA.884.F32.F32.ROW.ROW (A.reuse & B.reuse on steps 0..2)
%macro DLS_HMMA_RR4 5
    S_HMMA_884_F32_RR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Warp-wide FP32 max reduction via 5x SHFL.BFLY (strict >=6c FALU stalls!)
; Args: val_reg, tmp_reg, bar
%macro DLS_WARP_MAX_F32 3
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(%3, 2)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(%3, 2)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(%3, 2)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(%3, 2)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(%3, 2)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
%endmacro

; Warp-wide FP32 sum reduction via 5x SHFL.BFLY (>=6c FP->SHFL/STS!)
; Args: val_reg, tmp_reg, bar
%macro DLS_WARP_SUM_F32 3
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(%3, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(%3, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(%3, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(%3, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(%3, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT((1 << (%3)), 6)
%endmacro

; Warp-wide unsigned u32 (or packed u16x2 without carry) sum reduction via 5x SHFL.BFLY
; Args: val_reg, tmp_reg, bar
%macro DLS_WARP_SUM_U32 3
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(%3, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(%3, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(%3, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(%3, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT((1 << (%3)), 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(%3, 2)
    S_IADD3_R           %1, %1, %2, RZ, CTRL_WAIT((1 << (%3)), 6)
%endmacro

; Unpack 16 signed int8 bytes (src0..src3) -> 8 exact FP16x2 regs (dst0..dst7)
; representing q_s8 / 128.0 in [-1.0, +127/128] (0 rounding error, 0 SHFL!).
; Args: src_base4, dst_base8, r_c8, r_cneg9, wait_mask_first, stall_last_hadd2
%macro DLS_UNPACK16_S8_TO_H2 6
    S_LOP3_I            (%1+0), (%1+0), 0x80808080, LOP3_XOR, CTRL_WAIT(%5, 1)
    S_LOP3_I            (%1+1), (%1+1), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%1+2), (%1+2), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%1+3), (%1+3), 0x80808080, LOP3_XOR, CTRL_ALU(2)
    S_PRMT_I            (%2+0), (%1+0), 0x5150, %3, (CTRL_ALU(1) | DLS_REUSE_C)
    S_PRMT_I            (%2+1), (%1+0), 0x5352, %3, (CTRL_ALU(1) | DLS_REUSE_C)
    S_PRMT_I            (%2+2), (%1+1), 0x5150, %3, (CTRL_ALU(1) | DLS_REUSE_C)
    S_PRMT_I            (%2+3), (%1+1), 0x5352, %3, (CTRL_ALU(1) | DLS_REUSE_C)
    S_PRMT_I            (%2+4), (%1+2), 0x5150, %3, (CTRL_ALU(1) | DLS_REUSE_C)
    S_PRMT_I            (%2+5), (%1+2), 0x5352, %3, (CTRL_ALU(1) | DLS_REUSE_C)
    S_PRMT_I            (%2+6), (%1+3), 0x5150, %3, (CTRL_ALU(1) | DLS_REUSE_C)
    S_PRMT_I            (%2+7), (%1+3), 0x5352, %3, CTRL_ALU(1)
    S_HADD2_R           (%2+0), (%2+0), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+1), (%2+1), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+2), (%2+2), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+3), (%2+3), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+4), (%2+4), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+5), (%2+5), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+6), (%2+6), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+7), (%2+7), %4, CTRL_ALU(%6)
%endmacro

; Clamp 4 FP32 regs to [-65504, +65504] with NaN->0 guard, pack to 2 half2 regs.
; Strict >=6c on ALL FALU->FALU / FALU->F2F transitions! Drains B0..B3.
; Args: f0, f1, f2, f3, dst_h01, dst_h23, r_max, r_min
%macro DLS_CLAMP_PACK4_F16 8
    S_FSETP_R           CMP_EQ, P1, %1, %1, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, %2, %2, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P3, %3, %3, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P4, %4, %4, CTRL_ALU(1)
    S_FMIN_R            %1, %1, %7, CTRL_ALU(1)
    S_FMIN_R            %2, %2, %7, CTRL_ALU(1)
    S_FMIN_R            %3, %3, %7, CTRL_ALU(1)
    S_FMIN_R            %4, %4, %7, CTRL_ALU(3)     ; each f_i gap to FMAX = 6c!
    S_FMAX_R            %1, %1, %8, CTRL_ALU(1)
    S_FMAX_R            %2, %2, %8, CTRL_ALU(1)
    S_FMAX_R            %3, %3, %8, CTRL_ALU(1)
    S_FMAX_R            %4, %4, %8, CTRL_ALU(6)     ; P1..P4 >= 12c, f_i >= 6c!
    S_FSEL_R            %1, %1, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            %2, %2, RZ, P2, CTRL_ALU(1)
    S_FSEL_R            %3, %3, RZ, P3, CTRL_ALU(1)
    S_FSEL_R            %4, %4, RZ, P4, CTRL_ALU(6) ; FSEL -> F2F >= 6c!
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(12, 6)
%endmacro

; Exact unsigned integer floor division dst = floor(a / b) for 0 <= a <= 4194303, b >= 1.
; Uses XU/SFU B0 & B1 (both drained before return), clobbers t0, t1, t2, P0.
; Args: dst, a, b, t0, t1, t2
%macro DLS_FLOOR_DIV_U32 6
    S_IADD3_I           %4, %2, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           %5, %3, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            %4, %4, 0xcb400000, CTRL_ALU(1)
    S_FADD_I            %5, %5, 0xcb400000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %5, %5, CTRL_WR(0, 4)
    S_FMUL_R            %4, %4, %5, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        %1, %4, CTRL_WR(1, 4)
    S_IMAD_R            %6, %1, %3, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GT, P0, %6, %2, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P0
    S_IADD3_I           %4, %1, 1,  RZ, CTRL_ALU(6)
    S_IMAD_R            %6, %4, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, %6, %2, CTRL_YLD(13)
    S_SEL_R             %1, %4, %1, P0, CTRL_ALU(6)
%endmacro

; Order-preserving IEEE-754 u32 key with optional causal sink pinning.
;   - -0.0f -> +0.0f
;   - (-FLT_MAX, +inf] -> [0x00800001, 0xff800000]
;   - -FLT_MAX, -inf, +/-NaN -> 0 (ineligible)
;   - c < r_nsink -> 0xffffffff (strictly > +inf, always pinned!)
;   - c >= r_nfar -> 0 (ineligible)
; Args: raw_bits, c_reg, out_ord, t0, r_nfar, r_nsink (clobbers P1, P2)
%macro DLS_ORDER_SCORE_U32 6
    S_ISETP_U32_I       CMP_NE, P1, %1, 0x80000000, CTRL_ALU(6)
    S_SEL_I             %3, %1, 0, P1, CTRL_ALU(4)          ; canon -0.0 -> +0.0
    S_ISETP_S32_I       CMP_LT, P1, %3, 0, CTRL_ALU(1)
    S_MOV_I             %4, 0xffffffff, CTRL_ALU(6)
    S_SEL_I             %4, %4, 0x80000000, P1, CTRL_ALU(4)
    S_LOP3_R            %3, %3, %4, LOP3_XOR, CTRL_ALU(4)
    S_IADD3_I           %4, %3, 0xff7fffff, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P1, %4, 0xff000000, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, %2, %6, CTRL_ALU(5)     ; c < n_sink? (P1=6c)
    S_SEL_I             %3, %3, 0, P1, CTRL_ALU(1)          ; eligible ? ord : 0
    S_MOV_I             %4, 0xffffffff, CTRL_ALU(6)         ; P2 >= 12c, %4 >= 6c
    S_SEL_R             %3, %4, %3, P2, CTRL_ALU(1)         ; sink -> 0xffffffff
    S_ISETP_U32_R       CMP_LT, P1, %2, %5, CTRL_ALU(6)     ; c < n_far?
    S_SEL_I             %3, %3, 0, P1, CTRL_ALU(4)          ; oob -> 0
%endmacro


; ============================================================================
; 1. k_dlsa_chunk_update_sm70
;    Incremental (pos % 16 == 15) and bulk URC/prefill chunk-key maintainer.
;    Reads Q8_0_64 KV NoPE192 dims [64..255] over 16 tokens [c*16 .. c*16+15],
;    computes exact FP32 mean k_bar[192] (or softmax salience-weighted pooling
;    alpha = softmax(sal_scale * k_nope @ w_sal[kh]) when w_sal_va != 0),
;    applies optional FP16 router_wk (legacy [*, d_score, 192] or native HF
;    row-major [*, 192, d_score] when flags.bit6=1), and stores INT8 SoA
;    ([max_chunks, 2, d_score] s8 + [max_chunks, 2] f32 scale) or clamped FP16
;    ([max_chunks, 2, d_score] f16).
;
;    Grid:  (2, n_chunks_y, 1)  [ctaid.x = kh in 0..1, ctaid.y = dc]
;    Block: 192 threads (6 warps = 192 NoPE dims)
;    Regs:  48 (MaxR <= R43), SMEM: 0x3200 (12,800 B = 12.50 KiB, carveout 0x11)
;
;    cbuf0 ABI:
;      0x160 u64 ckey_va        ([max_chunks, 2, d_score] s8 or f16)
;      0x168 u64 ckey_sc_va     ([max_chunks, 2] f32; ignored if fp16 or 0)
;      0x170 u64 kv_k_q8_va     ([max_seq, 2, 256] s8)
;      0x178 u64 kv_k_sc_va     ([max_seq, 2, 4] f32)
;      0x180 u64 router_wk_va   (0=identity | [2,192] f16 nope_weighted |
;                                bit6=0: [2,d_score,192] or [d_score,192] f16 |
;                                bit6=1: [2,192,d_score] or [192,d_score] f16)
;      0x188 u64 state_va       ([+0]=pos when bulk==0; 0 -> imm)
;      0x190 u32 d_score        (1..192; 0 -> 192; typical 32/64/128/192)
;      0x194 u32 flags          (bit0=fp16_keys, bits[4:3]=router_mode,
;                                bit5=bulk_mode, bit6=w_row_major_dk)
;      0x198 u32 pos_or_cstart  (pos_imm if bulk==0, else c_start)
;      0x19c u32 n_chunks       (used when bulk==1)
;      0x1a0 u64 w_sal_va       (0=uniform 1/16 mean | [2,192] f32 salience)
;      0x1a8 u32 sal_scale_f32  (0 -> 1.0f; optional multiplier on k_nope.w_sal)
; ============================================================================
align 256
k_dlsa_chunk_update_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..191)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; kh  (0..1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; dc
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R5,  0x190, CTRL_ALU(1)             ; d_score
    S_MOV_C0            R6,  0x194, CTRL_ALU(1)             ; flags
    S_MOV_C0            R7,  0x198, CTRL_ALU(1)             ; pos_or_cstart
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R28, 0x19c, CTRL_ALU(6)             ; n_chunks

    S_LOP3_I            R29, R6, 0x20, LOP3_AND, CTRL_WAIT(15, 4) ; bulk_mode?
    S_ISETP_U32_I       CMP_NE, P0, R29, 0, CTRL_YLD(13)
    S_BRA               .cu_bulk, PRED_P0, CTRL_ALU(5)

    ; Incremental mode: exit unless dc == 0 and (pos & 15) == 15
    S_ISETP_U32_I       CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LOP3_R            R29, R10, R11, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R29, 0, CTRL_YLD(13)
    S_LDG_E             R7, R10, 0, CTRL_WR(0, 2), PRED_P0  ; pos = state[+0]
    S_LOP3_I            R29, R7, 15, LOP3_AND, CTRL_WAIT(1, 4)
    S_ISETP_U32_I       CMP_NE, P0, R29, 15, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_SHF_R_U32_I       R7, R7, 4, CTRL_ALU(4)              ; c = pos >> 4
    S_BRA               .cu_active, PRED_PT, CTRL_ALU(5)

.cu_bulk:
    S_ISETP_U32_R       CMP_GE, P0, R2, R28, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IADD3_R           R7, R7, R2, RZ, CTRL_ALU(4)         ; c = c_start + dc

.cu_active:
    ; Default d_score=192 if 0, clamp <= 192; extract wid, router_mode, has_wk
    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; router_wk_va lo
    S_MOV_C0            R13, 0x184, CTRL_ALU(5)
    S_SEL_I             R5, R5, 192, P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R5, 192, CTRL_ALU(1)
    S_SHF_R_U32_I       R4, R0, 5, CTRL_ALU(1)              ; wid (0..5)
    S_SHF_R_U32_I       R8, R6, 3, CTRL_ALU(4)
    S_SEL_I             R5, R5, 192, P0, CTRL_ALU(1)
    S_LOP3_I            R8, R8, 3, LOP3_AND, CTRL_ALU(1)    ; router_mode (0..3)
    S_LOP3_R            R9, R12, R13, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_ALU(1)
    S_MOV_I             R15, 1, CTRL_ALU(6)                 ; const 1 (ODD!)
    S_SEL_I             R9, R15, 0, P0, CTRL_ALU(6)         ; has_wk in {0, 1}
    ; If has_wk == 0, force d_score = 192
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_ALU(6)
    S_SEL_I             R5, R5, 192, P0, CTRL_ALU(4)

    ; --- Phase 1: Exact FP32 mean k_bar[tid] over 16 tokens [c*16 .. c*16+15] ---
    ; dim = 64 + tid, scale group g = 1 + (tid >> 6) in {1, 2, 3}
    S_SHF_R_U32_2R      R28, RZ, 28, R7, CTRL_ALU(1)        ; p0 = c << 4
    S_IADD3_I           R29, R0, 64, RZ, CTRL_ALU(1)        ; dim = 64 + tid
    S_SHF_R_U32_I       R30, R0, 6, CTRL_ALU(4)             ; tid >> 6 (0..2)
    S_IADD3_I           R30, R30, 1, RZ, CTRL_ALU(6)        ; g (1..3)
    S_IMAD_I            R29, R1, 256, R29, CTRL_ALU(1)      ; kh*256 + dim
    S_IMAD_I            R30, R1, 4,   R30, CTRL_ALU(1)      ; kh*4 + g
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; kv_k_q8_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)             ; kv_k_sc_va
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R28, 512, R10, CTRL_ALU(1)     ; + uint64(p0)*512
    S_IMAD_WIDE_U32_I   R12, R28, 32,  R12, CTRL_ALU(4)     ; + uint64(p0)*32
    S_IMAD_WIDE_U32_I   R10, R29, 1,   R10, CTRL_ALU(1)     ; + kh*256 + dim
    S_IMAD_WIDE_U32_I   R12, R30, 4,   R12, CTRL_ALU(1)     ; + (kh*4 + g)*4
    S_MOV_C0            R26, 0x1a0, CTRL_ALU(1)             ; w_sal_va lo
    S_MOV_C0            R27, 0x1a4, CTRL_ALU(1)             ; w_sal_va hi
    S_MOV_C0            R22, 0x1a8, CTRL_ALU(6)             ; sal_scale_f32
    S_LOP3_R            R29, R26, R27, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R29, 0, CTRL_YLD(13)
    S_BRA               .cu_sal_path, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R20, DLS_F32_ZERO, CTRL_ALU(1)      ; acc = 0.0f
    S_MOV_I             R14, 0, CTRL_ALU(6)                 ; lt = 0..15

.cu_mean_lp:
    S_LDG_E_S8          R24, R10, 0, CTRL_WR(0, 1)          ; q_s8 (B0)
    S_LDG_E             R25, R12, 0, CTRL_WR(1, 2)          ; k_sc (B1)
    S_IADD3_I           R24, R24, 0x4b400000, RZ, CTRL_WAIT(1, 6)
    S_FADD_I            R24, R24, 0xcb400000, CTRL_ALU(6)   ; float(q_s8)
    ; {R24(E), R25(O), R20(E)} -> 0 reg-bank notes!
    S_FFMA_R            R20, R24, R25, R20, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I   R10, R15, 512, R10, CTRL_ALU(1)     ; next tok (+512B)
    S_IMAD_WIDE_U32_I   R12, R15, 32,  R12, CTRL_ALU(1)     ; next tok (+32B)
    S_IADD3_I           R14, R14, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R14, 16, CTRL_YLD(13)
    S_BRA               .cu_mean_lp, PRED_P0, CTRL_ALU(5)

    S_FMUL_I            R20, R20, DLS_F32_INV_16, CTRL_ALU(6) ; k_bar[tid]
    S_BRA               .cu_pool_done, PRED_PT, CTRL_ALU(5)

.cu_sal_path:
    ; --- Phase 1b: Single-pass softmax salience pooling (0 bank conflicts!) ---
    ; alpha[0..15] = softmax_t(sal_scale * dot(k_nope[t], w_sal[kh]))
    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_ALU(1)
    S_IMAD_I            R28, R1, 192, R0, CTRL_ALU(5)       ; kh*192 + tid
    S_SEL_I             R22, R22, DLS_F32_ONE, P1, CTRL_ALU(1) ; sal_scale
    S_IMAD_WIDE_U32_I   R26, R28, 4, R26, CTRL_ALU(6)       ; &w_sal[kh, tid]
    S_LDG_E             R21, R26, 0, CTRL_WR(0, 2)          ; w_sal[tid]
    S_SHF_R_U32_2R      R16, RZ, 30, R0, CTRL_ALU(1)        ; tid * 4 (KTOK off)
    S_SHF_R_U32_2R      R17, RZ, 26, R4, CTRL_ALU(1)        ; wid * 64 (WSUM off)
    S_MOV_I             R14, 0, CTRL_WAIT(1, 1)             ; lt = 0..15
    S_FSETP_R           CMP_EQ, P1, R21, R21, CTRL_YLD(13)  ; !isnan(w_sal)
    S_FSEL_R            R21, R21, RZ, P1, CTRL_ALU(6)

.cu_sal_lp:
    S_LDG_E_S8          R24, R10, 0, CTRL_WR(0, 1)          ; q_s8 (B0)
    S_LDG_E             R25, R12, 0, CTRL_WR(1, 2)          ; k_sc (B1)
    S_IADD3_I           R24, R24, 0x4b400000, RZ, CTRL_WAIT(1, 6)
    S_FADD_I            R24, R24, 0xcb400000, CTRL_ALU(6)   ; float(q_s8)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(2, 6)      ; k_f32 (gap->STS=6c!)
    S_STS               R16, DLS_CU_SMEM_KTOK, R24, CTRL_RD(5, 1)
    S_FMUL_R            R25, R24, R21, CTRL_ALU(6)          ; k_f32 * w_sal[tid]
    DLS_WARP_SUM_F32    R25, R30, 0                         ; warp partial dot
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_YLD(13)     ; lane == 0
    S_STS               R17, DLS_CU_SMEM_WSUM, R25, CTRL_RD(4, 2), PRED_P1
    ; Drain B5|B4 (48) before advancing KTOK/WSUM address & overwriting data regs
    S_IADD3_I           R16, R16, 768, RZ, CTRL_WAIT(48, 1)
    S_IADD3_I           R17, R17, 4,   RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 512, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R15, 32,  R12, CTRL_ALU(1)
    S_IADD3_I           R14, R14, 1,   RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R14, 16, CTRL_YLD(13)
    S_BRA               .cu_sal_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; Warp 0 computes softmax(s[0..15]) in parallel across lanes 0..15 (1-way!)
    S_ISETP_U32_I       CMP_NE, P0, R4, 0, CTRL_YLD(13)
    S_BRA               .cu_sal_wait, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_LT, P1, R3, 16, CTRL_ALU(1)     ; lane < 16
    S_SHF_R_U32_2R      R28, RZ, 30, R3, CTRL_ALU(1)        ; lane * 4
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_YLD(12)                ; P1 >= 18c, R28 >= 17c
    S_LDS               R30, R28, (DLS_CU_SMEM_WSUM + 0),   CTRL_WR(0, 1), PRED_P1
    S_LDS               R31, R28, (DLS_CU_SMEM_WSUM + 64),  CTRL_WR(0, 1), PRED_P1
    S_LDS               R32, R28, (DLS_CU_SMEM_WSUM + 128), CTRL_WR(0, 1), PRED_P1
    S_LDS               R33, R28, (DLS_CU_SMEM_WSUM + 192), CTRL_WR(0, 1), PRED_P1
    S_LDS               R34, R28, (DLS_CU_SMEM_WSUM + 256), CTRL_WR(0, 1), PRED_P1
    S_LDS               R35, R28, (DLS_CU_SMEM_WSUM + 320), CTRL_WR(0, 2), PRED_P1
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(4)
    S_FADD_R            R30, R30, R32, CTRL_ALU(4)
    S_FADD_R            R25, R30, R34, CTRL_ALU(4)          ; dot(k[t], w_sal)
    S_FMUL_R            R25, R25, R22, CTRL_ALU(6)          ; s_t = sal_scale * dot
    S_FSETP_R           CMP_EQ, P2, R25, R25, CTRL_ALU(1)   ; !isnan(s_t)
    S_MOV_I             R26, DLS_F32_NEG_INF, CTRL_YLD(12)  ; P2 >= 13c, R26 >= 12c
    S_FSEL_R            R25, R25, R26, P2, CTRL_ALU(6)      ; NaN -> -inf
    S_FSEL_R            R25, R25, R26, P1, CTRL_ALU(6)      ; lane>=16 -> -inf
    S_MOV_R             R24, R25, CTRL_ALU(6)               ; s_max scratch

    ; 4-step butterfly max strictly within lanes 0..15 (and 16..31 disjointly)
    S_SHFL_BFLY         R30, R24, 8, CTRL_WR(0, 2)
    S_FMAX_R            R24, R24, R30, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R30, R24, 4, CTRL_WR(0, 2)
    S_FMAX_R            R24, R24, R30, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R30, R24, 2, CTRL_WR(0, 2)
    S_FMAX_R            R24, R24, R30, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R30, R24, 1, CTRL_WR(0, 2)
    S_FMAX_R            R24, R24, R30, CTRL_WAIT(1, 6)      ; s_max

    S_FSUB_R            R27, R25, R24, CTRL_ALU(4)          ; s_t - s_max
    S_FMUL_I            R27, R27, DLS_F32_LOG2E, CTRL_ALU(1)
    S_MOV_I             R29, DLS_F32_NEG_150, CTRL_ALU(6)
    S_FMAX_R            R27, R27, R29, CTRL_ALU(6)          ; clamp >= -150.0f
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(1, 1)   ; u_t (B1)
    S_FSUB_R            R30, R24, R24, CTRL_ALU(6)          ; 0 iff s_max finite
    S_FSETP_R           CMP_EQ, P3, R30, RZ, CTRL_WAIT_YLD(2, 13) ; wait B1!
    S_FSEL_R            R27, R27, RZ, P1, CTRL_ALU(6)       ; mask lane >= 16
    S_FSEL_R            R27, R27, RZ, P3, CTRL_ALU(6)       ; mask non-finite max
    S_MOV_R             R26, R27, CTRL_ALU(6)               ; sum_u scratch

    ; 4-step butterfly sum within lanes 0..15
    S_SHFL_BFLY         R30, R26, 8, CTRL_WR(0, 2)
    S_FADD_R            R26, R26, R30, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R30, R26, 4, CTRL_WR(0, 2)
    S_FADD_R            R26, R26, R30, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R30, R26, 2, CTRL_WR(0, 2)
    S_FADD_R            R26, R26, R30, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R30, R26, 1, CTRL_WR(0, 2)
    S_FADD_R            R26, R26, R30, CTRL_WAIT(1, 6)      ; sum_u

    S_FSETP_R           CMP_GT, P2, R26, RZ, CTRL_ALU(1)    ; sum_u > 0
    S_MUFU              MUFU_RCP, R30, R26, CTRL_WR(2, 2)   ; 1 / sum_u (B2)
    S_MOV_I             R31, DLS_F32_INV_16, CTRL_WAIT_YLD(4, 12) ; wait B2, P2>=13c
    S_FMUL_R            R27, R27, R30, CTRL_ALU(6)          ; alpha_t = u_t / sum_u
    S_FSEL_R            R27, R27, R31, P2, CTRL_ALU(6)      ; fallback 1/16
    S_STS               R28, DLS_CU_SMEM_SAL, R27, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(32, 1)

.cu_sal_wait:
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_I             R20, DLS_F32_ZERO, CTRL_ALU(1)      ; k_pool[tid] = 0
    S_SHF_R_U32_2R      R16, RZ, 30, R0, CTRL_ALU(1)        ; tid * 4
    S_MOV_I             R14, 0, CTRL_ALU(6)                 ; lt * 4 = 0..60

.cu_pool_lp:
    S_LDS               R24, R16, DLS_CU_SMEM_KTOK, CTRL_WR(0, 1) ; 1-way
    S_LDS               R25, R14, DLS_CU_SMEM_SAL,  CTRL_WR(1, 2) ; broadcast 1-way
    S_FFMA_R            R20, R24, R25, R20, CTRL_WAIT(3, 1) ; {E, O, E}
    S_IADD3_I           R16, R16, 768, RZ, CTRL_ALU(1)
    S_IADD3_I           R14, R14, 4,   RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R14, 64, CTRL_YLD(13)
    S_BRA               .cu_pool_lp, PRED_P0, CTRL_ALU(5)

.cu_pool_done:

    ; --- Phase 2: Optional FP16 router_wk projection ---
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .cu_proj_done, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_EQ, P0, R8, 1, CTRL_YLD(13)     ; nope_weighted?
    S_BRA               .cu_matvec, PRED_NP0, CTRL_ALU(5)

    ; Mode 1: nope_weighted W[2, 192] f16
    S_IMAD_I            R28, R1, 192, R0, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)
    S_MOV_C0            R11, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R28, 2, R10, CTRL_ALU(6)
    S_LDG_E_U16         R22, R10, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R24, R22, CTRL_WAIT(1, 9)           ; HADD2.F32 >= 9c!
    S_FMUL_R            R20, R20, R24, CTRL_ALU(6)
    S_BRA               .cu_proj_done, PRED_PT, CTRL_ALU(5)

.cu_matvec:
    ; Store k_bar[0..191] to SMEM (0-way: tid*4)
    S_SHF_R_U32_2R      R28, RZ, 30, R0, CTRL_ALU(6)
    S_STS               R28, DLS_CU_SMEM_KBAR, R20, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_MOV_I             R20, DLS_F32_ZERO, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P0, R0, R5, CTRL_YLD(13)    ; tid >= d_score?
    S_BRA               .cu_proj_done, PRED_P0, CTRL_ALU(5)

    ; Native HF row-major W_k [*, 192, d_score] when flags.bit6 (0x40) == 1
    S_LOP3_I            R29, R6, 0x40, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R29, 0, CTRL_YLD(13)
    S_BRA               .cu_mv_rm, PRED_P0, CTRL_ALU(5)

    ; Legacy [*, d_score, 192]: row = (router_mode == 3) ? tid : (kh * d_score + tid)
    S_ISETP_U32_I       CMP_EQ, P1, R8, 3, CTRL_ALU(1)
    S_IMAD_R            R28, R1, R5, R0, CTRL_ALU(6)        ; kh*d_score + tid
    S_SEL_R             R28, R0, R28, P1, CTRL_ALU(6)       ; row
    S_IMAD_I            R28, R28, 192, RZ, CTRL_ALU(1)      ; row * 192
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; router_wk_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R28, 2, R10, CTRL_ALU(1)
    S_MOV_I             R14, 0, CTRL_ALU(6)                 ; k_byte = 0..767 step 16

.cu_mv_lp:
    S_LDS_128           R16, R14, DLS_CU_SMEM_KBAR, CTRL_WR(0, 1) ; broadcast 4 f32!
    S_LDG_E_64          R22, R10, 0, CTRL_WR(1, 2)          ; 4 fp16 weights
    ; Unpack to swapped parity {R25(O), R24(E), R27(O), R26(E)} -> 0 bank notes!
    S_F16_TO_F32_H0     R25, R22, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R24, R22, CTRL_ALU(1)
    S_F16_TO_F32_H0     R27, R23, CTRL_ALU(1)
    S_F16_TO_F32_H1     R26, R23, CTRL_ALU(9)               ; all >= 9c!
    S_FFMA_R            R20, R16, R25, R20, CTRL_WAIT(1, 4) ; {E, O, E}
    S_FFMA_R            R20, R17, R24, R20, CTRL_ALU(4)     ; {O, E, E}
    S_FFMA_R            R20, R18, R27, R20, CTRL_ALU(4)     ; {E, O, E}
    S_FFMA_R            R20, R19, R26, R20, CTRL_ALU(1)     ; {O, E, E}
    S_IMAD_WIDE_U32_I   R10, R15, 8, R10, CTRL_ALU(1)       ; +4 fp16 (8B)
    S_IADD3_I           R14, R14, 16, RZ, CTRL_ALU(4)       ; +4 f32 (16B)
    S_ISETP_U32_I       CMP_LT, P0, R14, 768, CTRL_YLD(13)
    S_BRA               .cu_mv_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .cu_proj_done, PRED_PT, CTRL_ALU(5)

.cu_mv_rm:
    ; Native HF row-major W_k [2, 192, d_score] (or [192, d_score] if mode==3):
    ; Coalesced LDG.E.U16 across tid = 0..d_score-1, 2 rows/iter hiding 9c HADD2!
    S_ISETP_U32_I       CMP_EQ, P1, R8, 3, CTRL_ALU(1)
    S_IMAD_I            R28, R1, 192, RZ, CTRL_ALU(4)       ; kh * 192
    S_IMAD_R            R28, R28, R5, RZ, CTRL_ALU(6)       ; kh * 192 * d_score
    S_SEL_R             R28, RZ, R28, P1, CTRL_ALU(4)       ; head_off
    S_IADD3_R           R28, R28, R0, RZ, CTRL_ALU(1)       ; head_off + tid
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)
    S_MOV_C0            R11, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R28, 2, R10, CTRL_ALU(1)       ; &W_k[0, tid]
    S_SHF_R_U32_2R      R28, RZ, 31, R5, CTRL_ALU(6)        ; stride1 = d_score*2 (E)
    S_IMAD_WIDE_U32_R   R12, R15, R28, R10, CTRL_ALU(1)     ; &W_k[1, tid] {O,E,E}
    S_SHF_R_U32_2R      R28, RZ, 30, R5, CTRL_ALU(1)        ; stride2 = d_score*4 (E)
    S_MOV_I             R14, 0, CTRL_ALU(6)                 ; k_byte = 0..767 step 8

.cu_mv_rm_lp:
    S_LDS_64            R16, R14, DLS_CU_SMEM_KBAR, CTRL_WR(0, 1) ; broadcast 2 f32
    S_LDG_E_U16         R22, R10, 0, CTRL_WR(1, 1)          ; W_k[d+0, tid]
    S_LDG_E_U16         R23, R12, 0, CTRL_WR(2, 2)          ; W_k[d+1, tid]
    S_F16_TO_F32_H0     R25, R22, CTRL_WAIT(2, 1)           ; ODD, drains B1!
    S_F16_TO_F32_H0     R24, R23, CTRL_WAIT(4, 1)           ; EVEN, drains B2!
    S_IMAD_WIDE_U32_R   R10, R15, R28, R10, CTRL_ALU(1)     ; +2*row_stride {O,E,E}
    S_IMAD_WIDE_U32_R   R12, R15, R28, R12, CTRL_ALU(8)     ; R25=11c, R24=10c >= 9c!
    S_FFMA_R            R20, R16, R25, R20, CTRL_WAIT(1, 4) ; drains B0! {E,O,E}
    S_FFMA_R            R20, R17, R24, R20, CTRL_ALU(1)     ; {O,E,E}
    S_IADD3_I           R14, R14, 8, RZ, CTRL_ALU(4)        ; +2 f32 (8B)
    S_ISETP_U32_I       CMP_LT, P0, R14, 768, CTRL_YLD(13)
    S_BRA               .cu_mv_rm_lp, PRED_P0, CTRL_ALU(5)

.cu_proj_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Zero out NaN in R20 before quant/fp16 store
    S_FSETP_R           CMP_EQ, P1, R20, R20, CTRL_YLD(13)
    S_FSEL_R            R20, R20, RZ, P1, CTRL_ALU(6)

    ; Zero inactive threads tid >= d_score
    S_ISETP_U32_R       CMP_LT, P2, R0, R5, CTRL_YLD(13)
    S_FSEL_R            R20, R20, RZ, P2, CTRL_ALU(6)

    ; row_idx (R28) = c * 2 + kh
    S_IMAD_I            R28, R7, 2, R1, CTRL_ALU(6)

    ; Branch FP16 vs INT8 SoA output (flags.bit0)
    S_LOP3_I            R29, R6, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R29, 0, CTRL_YLD(13)
    S_BRA               .cu_int8, PRED_P0, CTRL_ALU(5)

    ; --- FP16 output path ---
    S_ISETP_U32_R       CMP_GE, P0, R0, R5, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_I             R30, DLS_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R31, DLS_F32_F16_MIN, CTRL_ALU(6)
    S_FMIN_R            R20, R20, R30, CTRL_ALU(6)
    S_FMAX_R            R20, R20, R31, CTRL_ALU(6)
    S_F2F_F16_F32       R24, R20, CTRL_WR(0, 4)
    ; Byte offset = (row*d_score + tid) * 2 (2-step wide for >4 GiB safety!)
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_SHF_R_U32_2R      R29, RZ, 31, R5, CTRL_ALU(6)        ; d_score * 2
    S_IMAD_WIDE_U32_R   R10, R28, R29, R10, CTRL_ALU(4)     ; + uint64(row)*d_score*2
    S_IMAD_WIDE_U32_I   R10, R0,  2,   R10, CTRL_WAIT(1, 6) ; + tid*2, wait F2F B0
    S_STG_E_U16         R10, 0, R24, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.cu_int8:
    ; --- INT8 SoA output path: amax across all 6 warps ---
    S_FMAX_ABS_R        R21, RZ, R20, CTRL_ALU(6)           ; |val|
    DLS_WARP_MAX_F32    R21, R30, 0
    S_SHF_R_U32_2R      R29, RZ, 30, R4, CTRL_ALU(1)        ; wid * 4
    S_ISETP_U32_I       CMP_EQ, P0, R3, 0, CTRL_YLD(13)     ; lane == 0
    S_STS               R29, DLS_CU_SMEM_WAMAX, R21, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Broadcast-load 6 warp maxima (0 bank conflicts!)
    S_LDS               R30, RZ, (DLS_CU_SMEM_WAMAX + 0),  CTRL_WR(0, 1)
    S_LDS               R31, RZ, (DLS_CU_SMEM_WAMAX + 4),  CTRL_WR(0, 1)
    S_LDS               R32, RZ, (DLS_CU_SMEM_WAMAX + 8),  CTRL_WR(0, 1)
    S_LDS               R33, RZ, (DLS_CU_SMEM_WAMAX + 12), CTRL_WR(0, 1)
    S_LDS               R34, RZ, (DLS_CU_SMEM_WAMAX + 16), CTRL_WR(0, 1)
    S_LDS               R35, RZ, (DLS_CU_SMEM_WAMAX + 20), CTRL_WR(0, 2)
    S_FMAX_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FMAX_R            R32, R32, R33, CTRL_ALU(1)
    S_FMAX_R            R34, R34, R35, CTRL_ALU(6)
    S_FMAX_R            R30, R30, R32, CTRL_ALU(6)
    S_FMAX_R            R21, R30, R34, CTRL_ALU(6)          ; global amax

    ; Clamp amax <= 3.0e38f (finite guard against +inf input)
    S_MOV_I             R36, DLS_F32_3E38, CTRL_ALU(6)
    S_FMIN_R            R21, R21, R36, CTRL_ALU(6)

    ; sc = (amax > 0.0f) ? max(amax / 127.0f, 1e-20f) : 0.0f
    S_FSETP_R           CMP_GT, P1, R21, RZ, CTRL_ALU(1)
    S_FMUL_I            R30, R21, DLS_F32_INV_127, CTRL_ALU(1)
    S_MOV_I             R31, DLS_F32_1E_20, CTRL_ALU(6)
    S_FMAX_R            R30, R30, R31, CTRL_ALU(6)          ; safe_sc >= 1e-20
    S_MUFU              MUFU_RCP, R32, R30, CTRL_WR(0, 4)   ; inv_sc (B0, P1>=18c!)
    S_FSEL_R            R30, R30, RZ, P1, CTRL_ALU(1)       ; sc (0 if amax==0)
    S_FSEL_R            R32, R32, RZ, P1, CTRL_WAIT(1, 6)   ; inv_sc (0 if amax==0)

    ; Quantize q = clamp(round(val * inv_sc), -127, 127)
    S_FMUL_R            R20, R20, R32, CTRL_ALU(1)
    S_MOV_I             R33, DLS_F32_NEG_127, CTRL_ALU(1)
    S_MOV_I             R34, DLS_F32_127, CTRL_ALU(6)
    S_FMAX_R            R20, R20, R33, CTRL_ALU(6)
    S_FMIN_R            R20, R20, R34, CTRL_ALU(6)
    S_F2I_S32_RN        R35, R20, CTRL_WR(1, 4)             ; q in [-127, 127] (B1)

    ; Store q_s8 (tid < d_score) and sc (tid == 0 && ckey_sc_va != 0)
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)             ; ckey_va
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)             ; ckey_sc_va
    S_MOV_C0            R13, 0x16c, CTRL_ALU(6)
    S_LOP3_R            R36, R12, R13, LOP3_OR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R28, R5, R10, CTRL_ALU(4)      ; + uint64(row)*d_score
    S_IMAD_WIDE_U32_I   R10, R0,  1,  R10, CTRL_ALU(1)      ; + tid
    S_IMAD_WIDE_U32_I   R12, R28, 4,  R12, CTRL_ALU(1)      ; + uint64(row)*4
    S_ISETP_U32_R       CMP_LT, P1, R0,  R5, CTRL_ALU(1)    ; tid < d_score
    S_ISETP_U32_I       CMP_EQ, P2, R0,  0,  CTRL_ALU(1)    ; tid == 0
    S_ISETP_U32_I       CMP_NE, P3, R36, 0,  CTRL_ALU(6)    ; ckey_sc_va != 0
    S_SEL_I             R37, R15, 0, P2, CTRL_ALU(1)
    S_SEL_I             R38, R15, 0, P3, CTRL_ALU(4)
    S_LOP3_R            R37, R37, R38, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_WAIT_YLD(2, 13) ; wait B1!
    S_STG_E_U8          R10, 0, R35, CTRL_RD(5, 1), PRED_P1
    S_STG_E             R12, 0, R30, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    DLS_PAD_256         k_dlsa_chunk_update_sm70


; 8-element FP16->FP32 dot-product slice for transposed W_q [*, d_score, 192]
; Args: w_base (4-reg aligned, 8 f16), q_off_imm (0/256/512), wait_w_mask (0/1/2)
; Uses R24..R27 (LDS.128 on B2), R28..R31 (F2F), R46(E)/R47(O) accumulators,
; R50 (swizzled q_lo), R51 (swizzled q_hi). Strict >=9c F2F->FFMA, 0 bank notes.
%macro DLS_CS_FMA8 3
    S_LDS_128           R24, R50, (DLS_CS_SMEM_QF32 + (%2)), CTRL_WR(2, 1)
%if (%3) != 0
    S_F16_TO_F32_H0     R29, (%1 + 0), CTRL_WAIT((%3), 1)
%else
    S_F16_TO_F32_H0     R29, (%1 + 0), CTRL_ALU(1)
%endif
    S_F16_TO_F32_H1     R28, (%1 + 0), CTRL_ALU(1)
    S_F16_TO_F32_H0     R31, (%1 + 1), CTRL_ALU(1)
    S_F16_TO_F32_H1     R30, (%1 + 1), CTRL_ALU(9)
    S_FFMA_R            R46, R24, R29, R46, CTRL_WAIT(4, 1) ; {E, O, E}
    S_FFMA_R            R47, R25, R28, R47, CTRL_ALU(3)     ; {O, E, O}
    S_FFMA_R            R46, R26, R31, R46, CTRL_ALU(1)     ; {E, O, E}
    S_FFMA_R            R47, R27, R30, R47, CTRL_ALU(1)     ; {O, E, O}
    S_LDS_128           R24, R51, (DLS_CS_SMEM_QF32 + (%2)), CTRL_WR(2, 1)
    S_F16_TO_F32_H0     R29, (%1 + 2), CTRL_ALU(1)
    S_F16_TO_F32_H1     R28, (%1 + 2), CTRL_ALU(1)
    S_F16_TO_F32_H0     R31, (%1 + 3), CTRL_ALU(1)
    S_F16_TO_F32_H1     R30, (%1 + 3), CTRL_ALU(9)
    S_FFMA_R            R46, R24, R29, R46, CTRL_WAIT(4, 1) ; {E, O, E}
    S_FFMA_R            R47, R25, R28, R47, CTRL_ALU(3)     ; {O, E, O}
    S_FFMA_R            R46, R26, R31, R46, CTRL_ALU(1)     ; {E, O, E}
    S_FFMA_R            R47, R27, R30, R47, CTRL_ALU(4)     ; {O, E, O}
%endmacro

; 8-lane row sum reduction across sub_k = lane & 7 (strict >=6c FALU/FP->SHFL)
%macro DLS_CS_RED8_F32 0
    S_FADD_R            R46, R46, R47, CTRL_ALU(6)
    S_SHFL_BFLY         R59, R46, 4, CTRL_WR(3, 2)
    S_FADD_R            R46, R46, R59, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R59, R46, 2, CTRL_WR(3, 2)
    S_FADD_R            R46, R46, R59, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R59, R46, 1, CTRL_WR(3, 2)
    S_FADD_R            R46, R46, R59, CTRL_WAIT(8, 6)
%endmacro

; ============================================================================
; 2. k_dlsa_chunk_score_sm70
;    HMMA.884.F32.F32.ROW.COL block scorer with fused Q_nope projection,
;    outlier-safe dynamic per-head FP32 Q scaling (lossless 1e-3..65504,
;    auto-rescaled beyond), zero-rounding INT8 SoA or FP16 chunk keys,
;    optional exp(-log_tau[kh]) temperature scaling, head_bias, and
;    register-only GQA mean/max/logsumexp reduction (overflow-safe FP32).
;
;    Grid:  (2, ceil(stride_c / 128), B_routes)
;           [ctaid.x=kh in 0..1, ctaid.y=blk, ctaid.z=route_r]
;    Block: 128 threads (4 warps x 32 chunks = 128 chunks/CTA, 1 warp/SMSP)
;    Regs:  64 (MaxR <= R59), SMEM: 0x3500 (13,568 B = 13.25 KiB -> 4 CTAs/SM)
;
;    cbuf0 ABI:
;      0x160 u64 scores_out_va   ([2, B_routes, stride_c] f32)
;      0x168 u64 q_f32_va        ([B, 12, 256] f32; reads NoPE [64..255])
;      0x170 u64 router_wq_va    (0=identity | [2,192] f16 nope_weighted |
;                                 bit6=0: [2/12/1, d_score, 192] f16 |
;                                 bit6=1: [2/12/1, 192, d_score] f16 native HF)
;      0x178 u64 ckey_va         ([max_chunks, 2, d_score] s8 or f16)
;      0x180 u64 ckey_sc_va      ([max_chunks, 2] f32; 0 -> scale 1.0)
;      0x188 u64 state_va        ([+0]=start_pos, [+16]=B; 0 -> imm)
;      0x190 u32 d_score         (32/64/128/192; 0 -> 192)
;      0x194 u32 flags           (bit0=fp16_keys, bit1=gqa_max, bit2=per_tok,
;                                 bits[4:3]=router_mode, bit5=anchor_only,
;                                 bit6=w_row_major_dk, bit7=gqa_lse)
;      0x198 u32 min_seq         (bypass if start_pos < min_seq; 0 -> no floor)
;      0x19c u32 stride_c        (0 -> ceil4(n_far))
;      0x1a0 u32 start_pos_imm
;      0x1a4 u32 B_imm           (0 -> exit, clamped <= 8)
;      0x1a8 u32 local_window    (0 -> 1024)
;      0x1ac u32 score_scale_f32 (0 -> 1.0f)
;      0x1b0 u64 router_bias_va  (0=none | mode0/1:[2] f32 | mode2:[12] f32 | mode3:[1] f32)
;      0x1b8 u64 log_tau_va      (0=tau 1.0 | [2] f32 log_tau[kh], folds exp(-log_tau))
; ============================================================================
align 256
k_dlsa_chunk_score_sm70:
    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R33, SR_LANEID,  CTRL_WR(1, 1)      ; lane (0..31)
    S_S2R               R35, SR_CTAID_X, CTRL_WR(2, 1)      ; kh (0..1)
    S_S2R               R36, SR_CTAID_Y, CTRL_WR(3, 1)      ; blk
    S_S2R               R37, SR_CTAID_Z, CTRL_WR(4, 1)      ; route_r

    S_MOV_C0            R48, 0x188, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R49, 0x18c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R38, 0x1a0, CTRL_ALU(1)             ; start_pos_imm
    S_MOV_C0            R39, 0x1a4, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R40, 0x190, CTRL_ALU(1)             ; d_score
    S_MOV_C0            R41, 0x194, CTRL_ALU(1)             ; flags
    S_MOV_C0            R52, 0x198, CTRL_ALU(1)             ; min_seq
    S_MOV_C0            R43, 0x19c, CTRL_ALU(1)             ; stride_c
    S_MOV_C0            R53, 0x1a8, CTRL_ALU(6)             ; local_window

    S_LOP3_R            R54, R48, R49, LOP3_OR, CTRL_WAIT(31, 4)
    S_ISETP_U32_I       CMP_NE, P0, R54, 0, CTRL_YLD(13)
    S_LDG_E             R38, R48, 0,  CTRL_WR(0, 1), PRED_P0 ; start_pos
    S_LDG_E             R39, R48, 16, CTRL_WR(0, 2), PRED_P0 ; B
    S_SHF_R_U32_I       R34, R32, 5, CTRL_ALU(1)            ; wid (0..3)

    S_ISETP_U32_I       CMP_EQ, P0, R39, 0, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R39, 8, CTRL_ALU(6)
    S_SEL_I             R39, R39, 8, P0, CTRL_ALU(4)        ; clamp B <= 8

    ; Check route_r < B_routes (B_routes = (flags & 4) ? B : 1)
    S_LOP3_I            R54, R41, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R54, 0, CTRL_ALU(6)
    S_SEL_I             R54, R39, 1, P0, CTRL_ALU(4)        ; B_routes
    S_ISETP_U32_R       CMP_GE, P0, R37, R54, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Bypass if start_pos < min_seq
    S_ISETP_U32_R       CMP_LT, P0, R38, R52, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; local_window = (0 -> 1024); n_far = (sp >= lw) ? ((sp - lw) >> 4) : 0
    S_ISETP_U32_I       CMP_NE, P0, R53, 0, CTRL_ALU(6)
    S_SEL_I             R53, R53, 1024, P0, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_GE, P0, R38, R53, CTRL_ALU(1)
    S_ISUB_R            R54, R38, R53, CTRL_ALU(4)
    S_SHF_R_U32_I       R54, R54, 4, CTRL_ALU(4)
    S_SEL_I             R42, R54, 0, P0, CTRL_ALU(4)        ; n_far
    S_ISETP_U32_I       CMP_EQ, P0, R42, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; stride_c = (0 -> ceil4(n_far)); c_base_cta = blk * 128; exit if >= stride_c
    S_IADD3_I           R54, R42, 3, RZ, CTRL_ALU(4)
    S_LOP3_I            R54, R54, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R43, 0, CTRL_ALU(6)
    S_SEL_R             R43, R43, R54, P0, CTRL_ALU(1)      ; stride_c
    S_SHF_R_U32_2R      R44, RZ, 25, R36, CTRL_ALU(4)       ; c_base_cta = blk * 128
    S_ISETP_U32_R       CMP_GE, P0, R44, R43, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Default d_score = 192 if 0 (or if router_wq_va == 0), clamp <= 192
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)             ; router_wq_va
    S_MOV_C0            R49, 0x174, CTRL_ALU(6)
    S_LOP3_R            R55, R48, R49, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R40, 0, CTRL_ALU(6)
    S_SEL_I             R40, R40, 192, P0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R55, 0, CTRL_ALU(6)
    S_SEL_I             R40, R40, 192, P1, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R40, 192, CTRL_ALU(6)
    S_SEL_I             R40, R40, 192, P0, CTRL_ALU(6)

    ; --- Prologue A: Load Q_nope_f32[6][192] into SMEM[0x1000..0x21FF] ---
    ; Determine token loop range [t_lo=R52, t_hi=R53) and inv_ntok=R54
    S_LOP3_I            R56, R41, 4, LOP3_AND, CTRL_ALU(1)  ; per_tok
    S_LOP3_I            R57, R41, 0x20, LOP3_AND, CTRL_ALU(4) ; anchor_only
    S_ISETP_U32_I       CMP_NE, P1, R56, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R57, 0, CTRL_ALU(5)
    S_SEL_I             R52, R37, 0, P1, CTRL_ALU(1)        ; t_lo = per_tok ? r : 0
    S_IADD3_I           R58, R37, 1, RZ, CTRL_ALU(4)        ; r + 1
    S_SEL_I             R53, R58, 1, P1, CTRL_ALU(1)        ; if anchor -> 1
    S_LOP3_R            R56, R56, R57, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P3, R56, 0, CTRL_ALU(6)
    S_SEL_R             R53, R53, R39, P3, CTRL_ALU(4)      ; t_hi = (per_tok|anchor) ? t_lo+1 : B
    S_ISUB_R            R54, R53, R52, CTRL_ALU(4)          ; n_tok (1..8)
    S_IADD3_I           R54, R54, 0x4b400000, RZ, CTRL_ALU(6)
    S_FADD_I            R54, R54, 0xcb400000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R54, R54, CTRL_WR(0, 4)   ; inv_ntok (B0)
    S_NOP               CTRL_WAIT(1, 1)

    ; Zero rows h=6, 7 of Q_r_f16 (0x0C00..0x0FFF, 1,024 B = 64 x 16B)
    S_MOV_I             R8,  0, CTRL_ALU(1)
    S_MOV_I             R9,  0, CTRL_ALU(1)
    S_MOV_I             R10, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R56, RZ, 28, R32, CTRL_ALU(1)       ; tid * 16
    S_ISETP_U32_I       CMP_LT, P0, R32, 64, CTRL_YLD(13)
    S_STS_128           R56, (DLS_CS_SMEM_Q16 + 0x0C00), R8, CTRL_RD(5, 2), PRED_P0
    S_NOP               CTRL_WAIT(32, 1)                    ; drain B5 before reusing R56/P0

    ; Load optional Q_bias[0..7] into SMEM[0x3200..0x321F] (lanes 0..7)
    S_MOV_C0            R48, 0x1b0, CTRL_ALU(1)             ; router_bias_va
    S_MOV_C0            R49, 0x1b4, CTRL_ALU(6)
    S_LOP3_R            R56, R48, R49, LOP3_OR, CTRL_ALU(1)
    S_SHF_R_U32_I       R57, R41, 3, CTRL_ALU(4)
    S_LOP3_I            R57, R57, 3, LOP3_AND, CTRL_ALU(1)  ; router_mode
    S_MOV_I             R16, 0, CTRL_ALU(1)                 ; default bias = 0.0f
    S_ISETP_U32_I       CMP_LT, P1, R32, 6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R56, 0, CTRL_ALU(5)
    S_MOV_I             R58, 1, CTRL_ALU(6)
    S_SEL_I             R59, R58, 0, P1, CTRL_ALU(1)
    S_SEL_I             R56, R58, 0, P2, CTRL_ALU(4)
    S_LOP3_R            R59, R59, R56, LOP3_AND, CTRL_ALU(1)
    ; bias_idx: mode2 -> kh*6+tid; mode3 -> 0; mode0/1 -> kh
    S_ISETP_U32_I       CMP_EQ, P1, R57, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R57, 3, CTRL_ALU(1)
    S_IMAD_I            R56, R35, 6, R32, CTRL_ALU(6)
    S_SEL_R             R56, R56, R35, P1, CTRL_ALU(4)
    S_SEL_R             R56, RZ,  R56, P2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R56, 4, R48, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R59, 0, CTRL_YLD(13)
    S_LDG_E             R16, R48, 0, CTRL_WR(1, 2), PRED_P3
    S_SHF_R_U32_2R      R56, RZ, 30, R32, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, R32, 8, CTRL_WAIT_YLD(2, 13)
    S_STS               R56, DLS_CS_SMEM_QBIAS, R16, CTRL_RD(5, 2), PRED_P0
    S_NOP               CTRL_WAIT(32, 1)

    ; Batched 6-head Q_nope[0..5, 0..191] load/average -> swizzled SMEM_QF32
    ; Swizzle off ^= ((off & 0x80) >> 3) gives 0 bank conflicts on both STS and
    ; 8-lane-per-row LDS.128 (h*768, 256, 512 are all multiples of 256 -> bit7 invariant).
    %assign _qi 0
    %rep 12
        S_MOV_I         _qi, 0, CTRL_ALU(1)                 ; acc h=0..5 {lo, hi}
        %assign _qi (_qi + 1)
    %endrep
    S_MOV_R             R56, R52, CTRL_ALU(1)               ; t = t_lo
    S_IMAD_I            R57, R35, 6, RZ, CTRL_ALU(1)        ; qh_base = kh * 6
    S_ISETP_U32_I       CMP_LT, P1, R32, 64, CTRL_YLD(13)   ; tid < 64 (kept live!)
.cs_qload_t:
    S_IMAD_I            R58, R56, 3072, RZ, CTRL_ALU(4)
    S_IMAD_I            R58, R57, 256, R58, CTRL_ALU(6)
    S_IADD3_I           R58, R58, 64,  RZ, CTRL_ALU(4)      ; + NoPE offset 64
    S_IADD3_R           R58, R58, R32, RZ, CTRL_ALU(1)      ; + tid
    S_MOV_C0            R48, 0x168, CTRL_ALU(1)             ; q_f32_va
    S_MOV_C0            R49, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R58, 4, R48, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(6)                 ; R48:R49 >= 12c!
    ; Issue all 12 LDG.E concurrently (h=0..2 on B0, h=3..5 on B1)
    S_LDG_E             R12, R48, 0,    CTRL_WR(0, 1)
    S_LDG_E             R13, R48, 512,  CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R14, R48, 1024, CTRL_WR(0, 1)
    S_LDG_E             R15, R48, 1536, CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R16, R48, 2048, CTRL_WR(0, 1)
    S_LDG_E             R17, R48, 2560, CTRL_WR(0, 2), PRED_P1
    S_LDG_E             R18, R48, 3072, CTRL_WR(1, 1)
    S_LDG_E             R19, R48, 3584, CTRL_WR(1, 1), PRED_P1
    S_LDG_E             R20, R48, 4096, CTRL_WR(1, 1)
    S_LDG_E             R21, R48, 4608, CTRL_WR(1, 1), PRED_P1
    S_LDG_E             R22, R48, 5120, CTRL_WR(1, 1)
    S_LDG_E             R23, R48, 5632, CTRL_WR(1, 2), PRED_P1
    S_FADD_R            R0,  R0,  R12, CTRL_WAIT(1, 1)
    S_FADD_R            R1,  R1,  R13, CTRL_ALU(1)
    S_FADD_R            R2,  R2,  R14, CTRL_ALU(1)
    S_FADD_R            R3,  R3,  R15, CTRL_ALU(1)
    S_FADD_R            R4,  R4,  R16, CTRL_ALU(1)
    S_FADD_R            R5,  R5,  R17, CTRL_ALU(1)
    S_FADD_R            R6,  R6,  R18, CTRL_WAIT(2, 1)
    S_FADD_R            R7,  R7,  R19, CTRL_ALU(1)
    S_FADD_R            R8,  R8,  R20, CTRL_ALU(1)
    S_FADD_R            R9,  R9,  R21, CTRL_ALU(1)
    S_FADD_R            R10, R10, R22, CTRL_ALU(1)
    S_FADD_R            R11, R11, R23, CTRL_ALU(1)
    S_IADD3_I           R56, R56, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R56, R53, CTRL_YLD(13)
    S_BRA               .cs_qload_t, PRED_P0, CTRL_ALU(5)

    %assign _qi 0
    %rep 12
        S_FMUL_R        _qi, _qi, R54, CTRL_ALU(1)
        %assign _qi (_qi + 1)
    %endrep
    S_SHF_R_U32_2R      R58, RZ, 30, R32, CTRL_ALU(4)       ; tid * 4
    S_LOP3_I            R59, R58, 0x80, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R59, R59, 3, CTRL_ALU(4)
    S_LOP3_R            R58, R58, R59, LOP3_XOR, CTRL_ALU(6) ; swiz(tid * 4), R0..R11 >= 19c!
    %assign _qh 0
    %rep 6
        S_STS           R58, (DLS_CS_SMEM_QF32 + _qh*768 + 0),   (_qh*2 + 0), CTRL_RD(5, 1)
        %if _qh == 5
        S_STS           R58, (DLS_CS_SMEM_QF32 + _qh*768 + 512), (_qh*2 + 1), CTRL_RD(5, 2), PRED_P1
        %else
        S_STS           R58, (DLS_CS_SMEM_QF32 + _qh*768 + 512), (_qh*2 + 1), CTRL_RD(5, 1), PRED_P1
        %endif
        %assign _qh (_qh + 1)
    %endrep
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; --- Prologue B: Project Q_nope[h] -> outlier-scaled Q_r_f16[h] ---
    ; Prepare base_scale (R55) = score_scale_f32 * (fp16_keys ? 1.0f : 128.0f)
    S_MOV_C0            R55, 0x1ac, CTRL_ALU(6)             ; score_scale_f32
    S_ISETP_U32_I       CMP_NE, P0, R55, 0, CTRL_ALU(6)
    S_SEL_I             R55, R55, DLS_F32_ONE, P0, CTRL_ALU(1)
    S_LOP3_I            R56, R41, 1, LOP3_AND, CTRL_ALU(4)  ; fp16_keys
    S_ISETP_U32_I       CMP_NE, P0, R56, 0, CTRL_ALU(1)
    S_MOV_I             R57, DLS_F32_ONE, CTRL_ALU(6)
    S_SEL_I             R57, R57, DLS_F32_128, P0, CTRL_ALU(6)
    S_FMUL_R            R55, R55, R57, CTRL_ALU(4)          ; base_scale

    ; Optional per-KV-head temperature: base_scale *= exp(-log_tau[kh])
    S_MOV_C0            R48, 0x1b8, CTRL_ALU(1)             ; log_tau_va lo
    S_MOV_C0            R49, 0x1bc, CTRL_ALU(6)             ; log_tau_va hi
    S_LOP3_R            R56, R48, R49, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R56, 0, CTRL_YLD(13)
    S_BRA               .cs_no_tau, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R48, R35, 4, R48, CTRL_ALU(6)       ; &log_tau[kh]
    S_LDG_E             R56, R48, 0, CTRL_WR(0, 2)          ; log_tau[kh]
    S_FMUL_I            R56, R56, DLS_F32_NEG_LOG2E, CTRL_WAIT(1, 1)
    S_MOV_I             R57, DLS_F32_126, CTRL_ALU(1)
    S_MOV_I             R58, DLS_F32_NEG_126, CTRL_ALU(6)
    S_FMIN_R            R56, R56, R57, CTRL_ALU(6)
    S_FMAX_R            R56, R56, R58, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P1, R56, R56, CTRL_YLD(13)  ; !isnan
    S_FSEL_R            R56, R56, RZ, P1, CTRL_ALU(6)       ; NaN -> tau=1.0
    S_MUFU              MUFU_EX2, R56, R56, CTRL_WR(1, 4)   ; exp(-log_tau[kh])
    S_FMUL_R            R55, R55, R56, CTRL_WAIT(2, 4)      ; base_scale *= inv_tau
.cs_no_tau:

    ; R52 = has_wq (0/1), R53 = router_mode (0..3)
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(6)
    S_LOP3_R            R52, R48, R49, LOP3_OR, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R41, 3, CTRL_ALU(4)
    S_LOP3_I            R53, R53, 3, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_ALU(1)
    S_MOV_I             R54, 1, CTRL_ALU(6)                 ; const 1 (EVEN? use R59!)
    S_SEL_I             R52, R54, 0, P0, CTRL_ALU(4)        ; has_wq

    ; v1.1 fast path: has_wq && router_mode==2 && !(flags & 0x40) && d_score==64
    ; All 4 warps (16 rows/step, 8 lanes/row, 128B-coalesced 3x LDG.E.128) run a flat
    ; 12-pair (24-step, 384-row) 2-stage software-pipelined GEMV across all 6 GQA heads.
    S_LOP3_I            R56, R41, 0x40, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R53, 2,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R56, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R40, 64, CTRL_ALU(5)
    S_MOV_I             R59, 1, CTRL_ALU(6)
    S_SEL_I             R56, R59, 0, P1, CTRL_ALU(1)
    S_SEL_I             R57, R59, 0, P2, CTRL_ALU(1)
    S_SEL_I             R58, R59, 0, P3, CTRL_ALU(4)
    S_LOP3_R            R56, R56, R57, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R56, R56, R58, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R56, R56, R52, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R56, 0, CTRL_YLD(13)
    S_BRA               .cs_qp_f64_skip, PRED_NP0, CTRL_ALU(5)

.cs_qp_flat64:
    ; sub_k = lane & 7 (0..7), row_in_blk = wid*4 + (lane >> 3) (0..15)
    S_LOP3_I            R58, R33, 7, LOP3_AND, CTRL_ALU(1)  ; sub_k
    S_SHF_R_U32_I       R56, R33, 3, CTRL_ALU(6)            ; sub_r (0..3)
    S_IMAD_I            R56, R34, 4, R56, CTRL_ALU(1)       ; row_in_blk (0..15)
    S_SHF_R_U32_2R      R54, RZ, 27, R58, CTRL_ALU(1)       ; sub_k * 32
    S_LOP3_I            R59, R58, 4, LOP3_AND, CTRL_ALU(4)  ; sub_k & 4
    S_SHF_R_U32_2R      R59, RZ, 30, R59, CTRL_ALU(4)       ; (sub_k & 4) << 2 (0 or 16)
    S_LOP3_R            R54, R54, R59, LOP3_XOR, CTRL_ALU(1) ; q_lo_loc (0..240)
    S_IMAD_I            R59, R35, 384, R56, CTRL_ALU(6)     ; kh*384 + row_in_blk
    S_IMAD_I            R59, R59, 384, RZ, CTRL_ALU(4)      ; * 384 B/row
    S_SHF_R_U32_2R      R57, RZ, 28, R58, CTRL_ALU(4)       ; sub_k * 16
    S_IADD3_R           R59, R59, R57, RZ, CTRL_ALU(1)      ; byte off from W_q base
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(1)
    S_MOV_I             R57, 1, CTRL_ALU(6)                 ; const 1 (ODD!)
    S_IMAD_WIDE_U32_I   R48, R59, 1, R48, CTRL_ALU(1)       ; w_ptr
    S_ISETP_U32_I       CMP_EQ, P2, R58, 0, CTRL_ALU(1)     ; sub_k == 0 (kept live!)
    S_MOV_I             R45, 0, CTRL_ALU(6)                 ; pair = 0..11, R48:R49 >= 8c!

    ; Prologue prefetch: Stage A_0 (rows 0..15) -> R0..R11 on B0
    S_LDG_E_128         R0,  R48, 0,   CTRL_WR(0, 1)
    S_LDG_E_128         R4,  R48, 128, CTRL_WR(0, 1)
    S_LDG_E_128         R8,  R48, 256, CTRL_WR(0, 2)

.cs_qp_f64_lp:
    ; Issue Stage B_p prefetch (rows +16..+31) -> R12..R23 on B1 while computing A_p
    S_LDG_E_128         R12, R48, 6144, CTRL_WR(1, 1)
    S_LDG_E_128         R16, R48, 6272, CTRL_WR(1, 1)
    S_LDG_E_128         R20, R48, 6400, CTRL_WR(1, 2)
    ; Both A_p and B_p share head h = pair >> 1!
    S_SHF_R_U32_I       R50, R45, 1, CTRL_ALU(6)            ; h = pair >> 1
    S_IMAD_I            R50, R50, 768, R54, CTRL_ALU(6)     ; q_lo_addr = h*768 + q_lo_loc
    S_LOP3_I            R51, R50, 16, LOP3_XOR, CTRL_ALU(1) ; q_hi_addr
    S_SHF_R_U32_2R      R58, RZ, 30, R56, CTRL_ALU(1)       ; sts_addr = r_A * 4
    S_MOV_I             R46, 0, CTRL_ALU(1)
    S_MOV_I             R47, 0, CTRL_ALU(6)                 ; R50/R51/R58 >= 8c!

    ; Compute Stage A_p (wait B0 on first F2F)
    DLS_CS_FMA8         R0, 0,   1
    DLS_CS_FMA8         R4, 256, 0
    DLS_CS_FMA8         R8, 512, 0
    DLS_CS_RED8_F32
    S_STS               R58, (DLS_CS_SMEM_QR + 0), R46, CTRL_RD(5, 2), PRED_P2

    ; Drain B1 (Stage B_p ready, frees R48:R49 for zero-WAR update) & B5 (Stage A_p STS)
    S_IMAD_WIDE_U32_I   R48, R57, 12288, R48, CTRL_WAIT(34, 6)
    S_ISETP_U32_I       CMP_LT, P1, R45, 11, CTRL_YLD(13)   ; prefetch A_{p+1}?
    S_LDG_E_128         R0,  R48, 0,   CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R4,  R48, 128, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R8,  R48, 256, CTRL_WR(0, 2), PRED_P1
    S_MOV_I             R46, 0, CTRL_ALU(1)
    S_MOV_I             R47, 0, CTRL_ALU(1)

    ; Compute Stage B_p (B1 already drained!)
    DLS_CS_FMA8         R12, 0,   0
    DLS_CS_FMA8         R16, 256, 0
    DLS_CS_FMA8         R20, 512, 0
    DLS_CS_RED8_F32
    S_STS               R58, (DLS_CS_SMEM_QR + 64), R46, CTRL_RD(5, 2), PRED_P2

    ; Drain B5 before advancing r_A / sts_addr
    S_IADD3_I           R56, R56, 32, RZ, CTRL_WAIT(32, 1)
    S_IADD3_I           R45, R45, 1,  RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R45, 12, CTRL_YLD(13)
    S_BRA               .cs_qp_f64_lp, PRED_P0, CTRL_ALU(5)

.cs_qp_f64_done:
    S_BAR_SYNC          CTRL_WAIT(1, 6)                     ; B0 is idle (P1=0); CFG-clean!
    S_MOV_I             R52, 2, CTRL_ALU(4)                 ; mark Q_r precomputed in SMEM_QR
.cs_qp_f64_skip:
    S_MOV_I             R45, 0, CTRL_ALU(6)                 ; h = 0..5

.cs_qproj_h:
    ; Compute R16 = q_r[h, tid] (0..127), R17 = q_r[h, tid+128] (if tid+128 < d_score)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R52, 2, CTRL_YLD(13)
    S_BRA               .cs_qp_not_pre, PRED_NP0, CTRL_ALU(5)
    S_SHF_R_U32_2R      R56, RZ, 24, R45, CTRL_ALU(1)       ; h * 256
    S_SHF_R_U32_2R      R57, RZ, 30, R32, CTRL_ALU(4)       ; tid * 4
    S_IADD3_R           R56, R56, R57, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, R32, 64, CTRL_YLD(13)
    S_LDS               R16, R56, DLS_CS_SMEM_QR, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .cs_qp_pack, PRED_PT, CTRL_ALU(5)

.cs_qp_not_pre:
    S_IMAD_I            R54, R45, 192, RZ, CTRL_ALU(6)      ; h * 192
    S_SHF_R_U32_2R      R54, RZ, 30, R54, CTRL_ALU(4)       ; h * 768 (byte off)

    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .cs_qp_hasw, PRED_P0, CTRL_ALU(5)

    ; Identity (d_score == 192) — apply SMEM_QF32 swizzle
    S_SHF_R_U32_2R      R56, RZ, 30, R32, CTRL_ALU(4)
    S_LOP3_I            R57, R56, 0x80, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R57, R57, 3, CTRL_ALU(4)
    S_LOP3_R            R56, R56, R57, LOP3_XOR, CTRL_ALU(4)
    S_IADD3_R           R56, R54, R56, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, R32, 64, CTRL_YLD(13)
    S_LDS               R16, R56, (DLS_CS_SMEM_QF32 + 0),   CTRL_WR(0, 1)
    S_LDS               R17, R56, (DLS_CS_SMEM_QF32 + 512), CTRL_WR(1, 2), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)
    S_BRA               .cs_qp_pack, PRED_PT, CTRL_ALU(5)

.cs_qp_hasw:
    S_ISETP_U32_I       CMP_EQ, P0, R53, 1, CTRL_YLD(13)    ; nope_weighted?
    S_BRA               .cs_qp_mv, PRED_NP0, CTRL_ALU(5)

    ; Mode 1: nope_weighted W[2, 192] f16 — apply SMEM_QF32 swizzle
    S_SHF_R_U32_2R      R56, RZ, 30, R32, CTRL_ALU(4)
    S_LOP3_I            R57, R56, 0x80, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R57, R57, 3, CTRL_ALU(4)
    S_LOP3_R            R56, R56, R57, LOP3_XOR, CTRL_ALU(4)
    S_IADD3_R           R56, R54, R56, RZ, CTRL_ALU(6)
    S_IMAD_I            R57, R35, 192, R32, CTRL_ALU(1)
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R57, 2, R48, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, R32, 64, CTRL_YLD(13)
    S_LDS               R16, R56, (DLS_CS_SMEM_QF32 + 0),   CTRL_WR(0, 1)
    S_LDS               R17, R56, (DLS_CS_SMEM_QF32 + 512), CTRL_WR(0, 1), PRED_P1
    S_LDG_E_U16         R22, R48, 0,   CTRL_WR(1, 1)
    S_LDG_E_U16         R23, R48, 256, CTRL_WR(1, 2), PRED_P1
    S_F16_TO_F32_H0     R24, R22, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H0     R25, R23, CTRL_ALU(9)
    S_FMUL_R            R16, R16, R24, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(6)
    S_BRA               .cs_qp_pack, PRED_PT, CTRL_ALU(5)

.cs_qp_mv:
    ; Linear projection W_q @ q_nope[h], 2 halves: pass=0 (r=tid), pass=1 (r=tid+128)
    ; head_row_base (R56): mode0->kh*d, mode2->(kh*6+h)*d, mode3->0
    S_IMAD_I            R57, R35, 6, R45, CTRL_ALU(1)       ; kh*6 + h
    S_ISETP_U32_I       CMP_EQ, P1, R53, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R53, 3, CTRL_ALU(5)
    S_SEL_R             R56, R57, R35, P1, CTRL_ALU(4)
    S_SEL_R             R56, RZ,  R56, P2, CTRL_ALU(6)
    S_IMAD_R            R56, R56, R40, RZ, CTRL_ALU(6)      ; head_row_base

    S_MOV_I             R57, 0, CTRL_ALU(6)                 ; pass = 0, 1
.cs_qp_pass:
    S_SHF_R_U32_2R      R58, RZ, 25, R57, CTRL_ALU(4)       ; pass * 128
    S_IADD3_R           R58, R32, R58, RZ, CTRL_ALU(4)      ; r = tid + pass*128
    S_ISETP_U32_R       CMP_GE, P0, R58, R40, CTRL_YLD(13)  ; r >= d_score? (warp-uniform!)
    S_BRA               .cs_qp_pass_nxt, PRED_P0, CTRL_ALU(5)

    ; Native HF row-major W_q [*, 192, d_score] when flags.bit6 (0x40) == 1
    S_LOP3_I            R59, R41, 0x40, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R59, 0, CTRL_YLD(13)
    S_BRA               .cs_qp_rm, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R58, R56, R58, RZ, CTRL_ALU(6)      ; row = head_row_base + r
    S_IMAD_I            R58, R58, 192, RZ, CTRL_ALU(1)
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R58, 2, R48, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)                 ; dot acc (EVEN!)
    S_MOV_I             R58, 0, CTRL_ALU(1)                 ; k_byte = 0..767 step 16
    S_MOV_I             R59, 1, CTRL_ALU(6)                 ; const 1 (ODD!)
.cs_qp_klp:
    S_LOP3_I            R19, R58, 0x80, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R19, R19, 3, CTRL_ALU(4)
    S_LOP3_R            R18, R58, R19, LOP3_XOR, CTRL_ALU(4)
    S_IADD3_R           R18, R54, R18, RZ, CTRL_ALU(6)      ; h*768 + swiz(k_byte)
    S_LDS_128           R8,  R18, DLS_CS_SMEM_QF32, CTRL_WR(0, 1) ; broadcast 4 f32!
    S_LDG_E_64          R22, R48, 0, CTRL_WR(1, 2)          ; 4 fp16 weights
    S_F16_TO_F32_H0     R25, R22, CTRL_WAIT(2, 1)           ; ODD
    S_F16_TO_F32_H1     R24, R22, CTRL_ALU(1)               ; EVEN
    S_F16_TO_F32_H0     R27, R23, CTRL_ALU(1)               ; ODD
    S_F16_TO_F32_H1     R26, R23, CTRL_ALU(9)               ; EVEN (all >= 9c!)
    S_FFMA_R            R20, R8,  R25, R20, CTRL_WAIT(1, 4) ; {E, O, E}
    S_FFMA_R            R20, R9,  R24, R20, CTRL_ALU(4)     ; {O, E, E}
    S_FFMA_R            R20, R10, R27, R20, CTRL_ALU(4)     ; {E, O, E}
    S_FFMA_R            R20, R11, R26, R20, CTRL_ALU(1)     ; {O, E, E}
    S_IMAD_WIDE_U32_I   R48, R59, 8, R48, CTRL_ALU(1)
    S_IADD3_I           R58, R58, 16, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R58, 768, CTRL_YLD(13)
    S_BRA               .cs_qp_klp, PRED_P0, CTRL_ALU(5)
    S_BRA               .cs_qp_store_r, PRED_PT, CTRL_ALU(5)

.cs_qp_rm:
    ; Native HF row-major W_q [*, 192, d_score] (R56 = head_idx * d_score)
    S_IMAD_I            R46, R56, 192, R58, CTRL_ALU(1)     ; head_idx*192*d + r
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)
    S_MOV_C0            R49, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R46, 2, R48, CTRL_ALU(1)       ; &W_q[0, r]
    S_MOV_I             R59, 1, CTRL_ALU(1)                 ; const 1 (ODD!)
    S_SHF_R_U32_2R      R46, RZ, 31, R40, CTRL_ALU(6)       ; stride1 = d_score*2 (E)
    S_IMAD_WIDE_U32_R   R50, R59, R46, R48, CTRL_ALU(1)     ; &W_q[1, r] {O,E,E}
    S_SHF_R_U32_2R      R46, RZ, 30, R40, CTRL_ALU(1)       ; stride2 = d_score*4 (E)
    S_MOV_I             R20, 0, CTRL_ALU(1)                 ; dot acc (EVEN!)
    S_MOV_I             R58, 0, CTRL_ALU(6)                 ; k_byte = 0..767 step 8
.cs_qp_klp_rm:
    S_LOP3_I            R19, R58, 0x80, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       R19, R19, 3, CTRL_ALU(4)
    S_LOP3_R            R18, R58, R19, LOP3_XOR, CTRL_ALU(4)
    S_IADD3_R           R18, R54, R18, RZ, CTRL_ALU(6)      ; h*768 + swiz(k_byte)
    S_LDS_64            R8,  R18, DLS_CS_SMEM_QF32, CTRL_WR(0, 1) ; broadcast 2 f32
    S_LDG_E_U16         R22, R48, 0, CTRL_WR(1, 1)          ; W_q[d+0, r]
    S_LDG_E_U16         R23, R50, 0, CTRL_WR(2, 2)          ; W_q[d+1, r]
    S_F16_TO_F32_H0     R25, R22, CTRL_WAIT(2, 1)           ; ODD, drains B1!
    S_F16_TO_F32_H0     R24, R23, CTRL_WAIT(4, 1)           ; EVEN, drains B2!
    S_IMAD_WIDE_U32_R   R48, R59, R46, R48, CTRL_ALU(1)     ; +2*row_stride {O,E,E}
    S_IMAD_WIDE_U32_R   R50, R59, R46, R50, CTRL_ALU(8)     ; R25=11c, R24=10c >= 9c!
    S_FFMA_R            R20, R8,  R25, R20, CTRL_WAIT(1, 4) ; drains B0! {E,O,E}
    S_FFMA_R            R20, R9,  R24, R20, CTRL_ALU(1)     ; {O,E,E}
    S_IADD3_I           R58, R58, 8, RZ, CTRL_ALU(4)        ; +2 f32 (8B)
    S_ISETP_U32_I       CMP_LT, P0, R58, 768, CTRL_YLD(13)
    S_BRA               .cs_qp_klp_rm, PRED_P0, CTRL_ALU(5)

.cs_qp_store_r:
    S_ISETP_U32_I       CMP_EQ, P1, R57, 0, CTRL_YLD(13)
    S_FSEL_R            R16, R20, R16, P1, CTRL_ALU(1)
    S_FSEL_R            R17, R17, R20, P1, CTRL_ALU(6)

.cs_qp_pass_nxt:
    S_IADD3_I           R57, R57, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R57, 2, CTRL_YLD(13)
    S_BRA               .cs_qp_pass, PRED_P0, CTRL_ALU(5)

.cs_qp_pack:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; NaN -> 0 guard + zero inactive dims
    S_FSETP_R           CMP_EQ, P1, R16, R16, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, R17, R17, CTRL_YLD(12)
    S_FSEL_R            R16, R16, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            R17, R17, RZ, P2, CTRL_ALU(6)
    S_IADD3_I           R58, R32, 128, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R32, R40, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R58, R40, CTRL_YLD(12)
    S_FSEL_R            R16, R16, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            R17, R17, RZ, P2, CTRL_ALU(6)

    ; Clamp |q_r| <= 3e38 (finite guard vs +/-inf) & compute per-head q_amax across 4 warps
    S_MOV_I             R28, DLS_F32_3E38, CTRL_ALU(1)
    S_MOV_I             R29, (DLS_F32_3E38 | 0x80000000), CTRL_ALU(6)
    S_FMIN_R            R16, R16, R28, CTRL_ALU(1)
    S_FMIN_R            R17, R17, R28, CTRL_ALU(6)
    S_FMAX_R            R16, R16, R29, CTRL_ALU(1)
    S_FMAX_R            R17, R17, R29, CTRL_ALU(6)
    S_FMAX_ABS_R        R20, RZ,  R16, CTRL_ALU(6)
    S_FMAX_ABS_R        R20, R20, R17, CTRL_ALU(6)
    DLS_WARP_MAX_F32    R20, R21, 0
    S_SHF_R_U32_2R      R58, RZ, 30, R34, CTRL_ALU(1)       ; wid * 4
    S_ISETP_U32_I       CMP_EQ, P0, R33, 0, CTRL_YLD(13)
    S_STS               R58, DLS_CS_SMEM_WAMAX, R20, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_LDS               R24, RZ, (DLS_CS_SMEM_WAMAX + 0),  CTRL_WR(0, 1)
    S_LDS               R25, RZ, (DLS_CS_SMEM_WAMAX + 4),  CTRL_WR(0, 1)
    S_LDS               R26, RZ, (DLS_CS_SMEM_WAMAX + 8),  CTRL_WR(0, 1)
    S_LDS               R27, RZ, (DLS_CS_SMEM_WAMAX + 12), CTRL_WR(0, 2)
    S_FMAX_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FMAX_R            R26, R26, R27, CTRL_ALU(6)
    S_FMAX_R            R20, R24, R26, CTRL_ALU(6)          ; q_amax[h]

    ; Dynamic outlier/underflow scale:
    ;   if q_amax > 65504:            qs = q_amax / 32768
    ;   elif 0 < q_amax < 1e-3:       qs = max(q_amax / 16, 1e-30)
    ;   else:                         qs = 1.0f
    S_MOV_I             R24, DLS_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R25, DLS_F32_1E_3,    CTRL_ALU(1)
    S_MOV_I             R26, DLS_F32_1E_30,   CTRL_ALU(1)
    S_MOV_I             R27, DLS_F32_ONE,     CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R20, R24, CTRL_ALU(1)   ; hi outlier
    S_FSETP_R           CMP_GT, P2, R20, RZ,  CTRL_ALU(1)   ; > 0
    S_FSETP_R           CMP_LT, P3, R20, R25, CTRL_ALU(1)   ; < 1e-3
    S_FMUL_I            R28, R20, DLS_F32_INV_32768, CTRL_ALU(1)
    S_FMUL_I            R29, R20, DLS_F32_INV_16,    CTRL_ALU(6)
    S_FMAX_R            R29, R29, R26, CTRL_ALU(6)          ; tiny_qs >= 1e-30
    S_MOV_I             R59, 1, CTRL_ALU(6)
    S_SEL_I             R56, R59, 0, P2, CTRL_ALU(1)
    S_SEL_I             R57, R59, 0, P3, CTRL_ALU(4)
    S_LOP3_R            R56, R56, R57, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R56, 0, CTRL_YLD(13)    ; lo underflow
    S_FSEL_R            R21, R29, R27, P2, CTRL_ALU(6)
    S_FSEL_R            R21, R28, R21, P1, CTRL_ALU(6)      ; qs[h]
    S_MUFU              MUFU_RCP, R22, R21, CTRL_WR(0, 4)   ; inv_qs (B0)
    ; Store Q_scale[h] = qs * base_scale (tid == 0)
    S_FMUL_R            R23, R21, R55, CTRL_ALU(1)
    S_SHF_R_U32_2R      R58, RZ, 30, R45, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R32, 0, CTRL_YLD(13)
    S_STS               R58, DLS_CS_SMEM_QSC, R23, CTRL_RD(5, 2), PRED_P0

    ; Scale, clamp [-65504, 65504], F2F.F16.F32, SHFL^1 pair-pack, 0-conflict STS!
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(33, 1)     ; wait B0 & Q_scale STS B5!
    S_FMUL_R            R17, R17, R22, CTRL_ALU(1)
    S_MOV_I             R25, DLS_F32_F16_MIN, CTRL_ALU(6)
    S_FMIN_R            R16, R16, R24, CTRL_ALU(1)
    S_FMIN_R            R17, R17, R24, CTRL_ALU(6)
    S_FMAX_R            R16, R16, R25, CTRL_ALU(1)
    S_FMAX_R            R17, R17, R25, CTRL_ALU(6)
    S_F2F_F16_F32       R16, R16, CTRL_WR(0, 1)
    S_F2F_F16_F32       R17, R17, CTRL_WR(1, 4)
    S_SHFL_BFLY         R18, R16, 1, CTRL_WR_WAIT(2, 1, 1)
    S_SHFL_BFLY         R19, R17, 1, CTRL_WR_WAIT(3, 2, 2)
    S_PRMT_I            R16, R16, 0x5410, R18, CTRL_WAIT(4, 1) ; {h[2i], h[2i+1]}
    S_PRMT_I            R17, R17, 0x5410, R19, CTRL_WAIT(8, 1)

    ; Even lanes store to swizzled Q_r_f16[h]: h*512 + ((col16 ^ h)<<4) + (sub4<<2)
    S_SHF_R_U32_2R      R56, RZ, 23, R45, CTRL_ALU(1)       ; h * 512
    S_SHF_R_U32_I       R57, R32, 3, CTRL_ALU(1)            ; col16 = tid >> 3 (0..15)
    S_SHF_R_U32_I       R58, R32, 1, CTRL_ALU(1)
    S_LOP3_I            R59, R33, 1, LOP3_AND, CTRL_ALU(4)  ; lane & 1
    S_LOP3_R            R57, R57, R45, LOP3_XOR, CTRL_ALU(1) ; col16 ^ h
    S_LOP3_I            R58, R58, 3, LOP3_AND, CTRL_ALU(4)  ; sub4 (0..3)
    S_SHF_R_U32_2R      R57, RZ, 28, R57, CTRL_ALU(1)
    S_SHF_R_U32_2R      R58, RZ, 30, R58, CTRL_ALU(4)
    S_IADD3_R           R57, R56, R57, RZ, CTRL_ALU(4)
    S_IADD3_R           R57, R57, R58, RZ, CTRL_ALU(1)      ; st0 (r=0..127)
    S_ISETP_U32_I       CMP_EQ, P1, R59, 0, CTRL_ALU(1)     ; even lane
    S_ISETP_U32_I       CMP_LT, P2, R32, 64, CTRL_ALU(6)    ; r+128 < 192
    S_MOV_I             R28, 1, CTRL_ALU(6)
    S_SEL_I             R29, R28, 0, P1, CTRL_ALU(1)
    S_SEL_I             R30, R28, 0, P2, CTRL_ALU(4)
    S_LOP3_R            R29, R29, R30, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R29, 0, CTRL_YLD(13)    ; even && tid<64
    ; For r+128: col16_hi = col16 + 16; ((col16+16)^h) = (col16^h) + 16 -> +256B!
    S_STS               R57, (DLS_CS_SMEM_Q16 + 0),   R16, CTRL_RD(5, 1), PRED_P1
    S_STS               R57, (DLS_CS_SMEM_Q16 + 256), R17, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_IADD3_I           R45, R45, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R45, 6, CTRL_YLD(13)
    S_BRA               .cs_qproj_h, PRED_P0, CTRL_ALU(5)

    ; --- Load K_sc[128] into SMEM[0x3000..0x31FF] (1.0f if fp16 or sc_va==0) ---
    S_MOV_I             R16, DLS_F32_ONE, CTRL_ALU(1)
    S_IADD3_R           R52, R44, R32, RZ, CTRL_ALU(1)      ; c = c_base_cta + tid
    S_MOV_C0            R48, 0x180, CTRL_ALU(1)             ; ckey_sc_va
    S_MOV_C0            R49, 0x184, CTRL_ALU(1)
    S_LOP3_I            R53, R41, 1, LOP3_AND, CTRL_ALU(6)  ; fp16_keys
    S_LOP3_R            R54, R48, R49, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R53, 0, CTRL_ALU(1)     ; !fp16
    S_ISETP_U32_I       CMP_NE, P2, R54, 0, CTRL_ALU(1)     ; sc_va != 0
    S_ISETP_U32_R       CMP_LT, P3, R52, R42, CTRL_ALU(5)   ; c < n_far
    S_MOV_I             R59, 1, CTRL_ALU(6)
    S_SEL_I             R56, R59, 0, P1, CTRL_ALU(1)
    S_SEL_I             R57, R59, 0, P2, CTRL_ALU(1)
    S_SEL_I             R58, R59, 0, P3, CTRL_ALU(4)
    S_LOP3_R            R56, R56, R57, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R56, R56, R58, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R56, 0, CTRL_ALU(1)
    S_IMAD_I            R57, R52, 2, R35, CTRL_ALU(6)       ; c*2 + kh
    S_IMAD_WIDE_U32_I   R48, R57, 4, R48, CTRL_YLD(12)
    S_LDG_E             R16, R48, 0, CTRL_WR(0, 2), PRED_P0
    S_SHF_R_U32_2R      R57, RZ, 30, R32, CTRL_WAIT(1, 6)
    S_STS               R57, DLS_CS_SMEM_KSC, R16, CTRL_RD(5, 2)

    ; Zero HMMA.884 accumulators R0..R7, load unpack constants
    %assign _ci 0
    %rep 8
        S_MOV_I         _ci, DLS_F32_ZERO, CTRL_ALU(1)
        %assign _ci (_ci + 1)
    %endrep
    S_MOV_I             R46, DLS_F16X2_8,     CTRL_ALU(1)
    S_MOV_I             R47, DLS_F16X2_NEG_9, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_WAIT(32, 6)            ; k32 = 0, 32, ...

    ; ========================================================================
    ; MAIN K-TILE LOOP (k32 += 32; strictly << 680 L0I$ slots!)
    ; ========================================================================
.cs_klp:
    S_IADD3_R           R52, R44, R32, RZ, CTRL_ALU(4)      ; c = c_base_cta + tid
    S_ISETP_U32_R       CMP_LT, P1, R52, R42, CTRL_ALU(1)   ; c < n_far
    S_LOP3_I            R53, R41, 1, LOP3_AND, CTRL_ALU(4)  ; fp16_keys
    S_ISETP_U32_I       CMP_NE, P2, R53, 0, CTRL_ALU(1)

    ; Precompute 1-way swizzled K_f16[tid][col16=0..3] STS offsets -> R8..R11
    ; sw = ((p>>1)&1) | ((((p>>2)^(p>>3))&1)<<1)
    S_SHF_R_U32_I       R54, R32, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R55, R32, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R56, R32, 3, CTRL_ALU(4)
    S_LOP3_I            R54, R54, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R55, R55, R56, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_I            R55, R55, 1, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      R55, RZ, 31, R55, CTRL_ALU(4)
    S_LOP3_R            R54, R54, R55, LOP3_OR, CTRL_ALU(1) ; sw (0..3)
    S_SHF_R_U32_2R      R55, RZ, 26, R32, CTRL_ALU(4)       ; tid * 64
    S_SHF_R_U32_2R      R54, RZ, 28, R54, CTRL_ALU(4)       ; sw * 16
    S_IADD3_R           R8,  R55, R54, RZ, CTRL_ALU(4)      ; col16=0 addr
    S_LOP3_I            R9,  R8,  16, LOP3_XOR, CTRL_ALU(1) ; col16=1 addr
    S_LOP3_I            R10, R8,  32, LOP3_XOR, CTRL_ALU(1) ; col16=2 addr
    S_LOP3_I            R11, R8,  48, LOP3_XOR, CTRL_ALU(6) ; col16=3 addr (P2>=26c)

    S_IMAD_I            R57, R52, 2, R35, CTRL_ALU(1)       ; c*2 + kh
    S_MOV_C0            R48, 0x178, CTRL_ALU(1)             ; ckey_va
    S_MOV_C0            R49, 0x17c, CTRL_ALU(6)
    S_BRA               .cs_k_fp16, PRED_P2, CTRL_ALU(5)

    ; --- INT8 SoA chunk-key load & exact unpack (32 s8 -> 16 half2) ---
    S_IMAD_WIDE_U32_R   R48, R57, R40, R48, CTRL_ALU(4)     ; + uint64(row)*d_score
    S_IMAD_WIDE_U32_I   R48, R45, 1,   R48, CTRL_ALU(1)     ; + k32
    S_MOV_I             R52, 0, CTRL_ALU(1)
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_I             R54, 0, CTRL_ALU(1)
    S_MOV_I             R55, 0, CTRL_ALU(1)
    S_MOV_I             R56, 0, CTRL_ALU(1)
    S_MOV_I             R57, 0, CTRL_ALU(1)
    S_MOV_I             R58, 0, CTRL_ALU(1)
    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_LDG_E_128_EF      R52, R48, 0,  CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128_EF      R56, R48, 16, CTRL_WR(1, 2), PRED_P1
    ; HADD2->STS >= 9c: h3->STS0 = 1+1+1+1+5=9c, h7->STS1 = 5+4=9c!
    DLS_UNPACK16_S8_TO_H2 R52, R16, R46, R47, 1, 5
    S_STS_128           R8,  DLS_CS_SMEM_K16, R16, CTRL_RD(5, 4)
    S_STS_128           R9,  DLS_CS_SMEM_K16, R20, CTRL_RD(5, 1)
    DLS_UNPACK16_S8_TO_H2 R56, R24, R46, R47, 2, 5
    S_STS_128           R10, DLS_CS_SMEM_K16, R24, CTRL_RD(5, 4)
    S_STS_128           R11, DLS_CS_SMEM_K16, R28, CTRL_RD(5, 2)
    S_BRA               .cs_k_ready, PRED_PT, CTRL_ALU(5)

.cs_k_fp16:
    ; --- FP16 chunk-key direct load (32 f16 = 64 B = 4 x LDG.E.128.EF) ---
    S_SHF_R_U32_2R      R54, RZ, 31, R40, CTRL_ALU(6)       ; d_score * 2
    S_IMAD_WIDE_U32_R   R48, R57, R54, R48, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R48, R45, 2,   R48, CTRL_ALU(1)     ; + k32 * 2
    %assign _fi 16
    %rep 16
        S_MOV_I         _fi, 0, CTRL_ALU(1)
        %assign _fi (_fi + 1)
    %endrep
    S_LDG_E_128_EF      R16, R48, 0,  CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128_EF      R20, R48, 16, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128_EF      R24, R48, 32, CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128_EF      R28, R48, 48, CTRL_WR(1, 2), PRED_P1
    S_STS_128           R8,  DLS_CS_SMEM_K16, R16, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128           R9,  DLS_CS_SMEM_K16, R20, CTRL_RD(5, 1)
    S_STS_128           R10, DLS_CS_SMEM_K16, R24, CTRL_RD_WAIT(5, 2, 1)
    S_STS_128           R11, DLS_CS_SMEM_K16, R28, CTRL_RD(5, 2)

.cs_k_ready:
    S_BAR_SYNC          CTRL_WAIT(35, 6)

    ; --- HMMA.884.F32.F32.RC over 4 x k8 = 32 dims (0 bank conflicts!) ---
    S_SHF_R_U32_I       R52, R33, 2, CTRL_ALU(1)
    S_LOP3_I            R53, R33, 3, LOP3_AND, CTRL_ALU(1)  ; lane & 3
    S_SHF_R_U32_I       R54, R33, 4, CTRL_ALU(5)            ; lane >> 4
    S_LOP3_I            R52, R52, 3, LOP3_AND, CTRL_ALU(1)  ; qp (0..3)
    S_IMAD_I            R53, R54, 4, R53, CTRL_ALU(6)       ; t_qp (0..7)
    S_IMAD_I            R52, R52, 8, R53, CTRL_ALU(4)       ; p_loc = qp*8 + t_qp
    S_IMAD_I            R52, R34, 32, R52, CTRL_ALU(6)      ; p_k = wid*32 + p_loc
    S_SHF_R_U32_2R      R54, RZ, 23, R53, CTRL_ALU(1)       ; q_row_base = t_qp*512
    S_SHF_R_U32_I       R55, R52, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R56, R52, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R57, R52, 3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R52, RZ, 26, R52, CTRL_ALU(3)       ; k_row_base = p_k*64
    S_LOP3_I            R55, R55, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R56, R56, R57, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_I            R56, R56, 1, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      R56, RZ, 31, R56, CTRL_ALU(4)
    S_LOP3_R            R55, R55, R56, LOP3_OR, CTRL_ALU(1) ; sw_k (0..3)
    S_SHF_R_U32_I       R56, R45, 3, CTRL_ALU(1)            ; k8_q_base = k32 >> 3
    S_MOV_I             R57, 0, CTRL_ALU(6)                 ; k8 = 0..3

.cs_k8_lp:
    S_IADD3_R           R58, R56, R57, RZ, CTRL_ALU(4)      ; k8_q = k8_q_base + k8
    S_LOP3_R            R58, R58, R53, LOP3_XOR, CTRL_ALU(1) ; k8_q ^ t_qp
    S_LOP3_R            R59, R57, R55, LOP3_XOR, CTRL_ALU(4) ; k8 ^ sw_k
    S_SHF_R_U32_2R      R58, RZ, 28, R58, CTRL_ALU(1)
    S_SHF_R_U32_2R      R59, RZ, 28, R59, CTRL_ALU(4)
    S_IADD3_R           R58, R54, R58, RZ, CTRL_ALU(1)
    S_IADD3_R           R59, R52, R59, RZ, CTRL_ALU(6)
    S_LDS_128           R8,  R58, DLS_CS_SMEM_Q16, CTRL_WR(0, 1)
    S_LDS_128           R12, R59, DLS_CS_SMEM_K16, CTRL_WR(0, 2)
    DLS_HMMA_RC4        R0, R8,  R12, CTRL_WAIT(1, 2), CTRL_ALU(2)
    DLS_HMMA_RC4        R0, R10, R14, CTRL_ALU(2),     CTRL_ALU(2)
    S_IADD3_I           R57, R57, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R57, 4, CTRL_YLD(13)
    S_BRA               .cs_k8_lp, PRED_P0, CTRL_ALU(5)

    S_IADD3_I           R45, R45, 32, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R45, R40, CTRL_YLD(13)
    S_BRA               .cs_ep, PRED_NP0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .cs_klp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Epilogue: Scale by K_sc * Q_scale[h], add Q_bias[h], 2-SHFL GQA reduce!
    ; ========================================================================
.cs_ep:
    ; Load K_sc (0-way LDS.64) + Q_scale/Q_bias (also hides >=24c HMMA latency!)
    S_SHF_R_U32_I       R52, R33, 2, CTRL_ALU(1)
    S_LOP3_I            R53, R33, 2, LOP3_AND, CTRL_ALU(1)  ; lane & 2
    S_SHF_R_U32_I       R54, R33, 4, CTRL_ALU(1)            ; is_hi
    S_LOP3_I            R55, R33, 1, LOP3_AND, CTRL_ALU(2)  ; lane & 1
    S_LOP3_I            R52, R52, 3, LOP3_AND, CTRL_ALU(6)  ; qp
    S_IMAD_I            R52, R52, 8, R53, CTRL_ALU(4)       ; c0 = qp*8 + (lane&2)
    S_IMAD_I            R56, R34, 32, R52, CTRL_ALU(1)      ; wid*32 + c0
    S_IMAD_I            R57, R54, 4,  R55, CTRL_ALU(6)      ; m0 = is_hi*4 + (lane&1)
    S_SHF_R_U32_2R      R56, RZ, 30, R56, CTRL_ALU(1)       ; ksc off
    S_SHF_R_U32_2R      R57, RZ, 30, R57, CTRL_ALU(6)       ; m0 * 4 (total >= 28c!)
    S_LDS_64            R8,  R56, (DLS_CS_SMEM_KSC + 0),   CTRL_WR(0, 1) ; ksc{0,1}
    S_LDS_64            R10, R56, (DLS_CS_SMEM_KSC + 16),  CTRL_WR(0, 1) ; ksc{4,5}
    S_LDS               R16, R57, (DLS_CS_SMEM_QSC + 0),   CTRL_WR(1, 1) ; qsc[m0]
    S_LDS               R17, R57, (DLS_CS_SMEM_QSC + 8),   CTRL_WR(1, 1) ; qsc[m1]
    S_LDS               R18, R57, (DLS_CS_SMEM_QBIAS + 0), CTRL_WR(1, 1) ; bias[m0]
    S_LDS               R19, R57, (DLS_CS_SMEM_QBIAS + 8), CTRL_WR(1, 2) ; bias[m1]

    ; Multiply acc by K_sc[c] then FFMA with Q_scale[h] + Q_bias[h]
    S_FMUL_R            R0, R0, R8,  CTRL_WAIT(1, 1)
    S_FMUL_R            R1, R1, R9,  CTRL_ALU(1)
    S_FMUL_R            R2, R2, R8,  CTRL_ALU(1)
    S_FMUL_R            R3, R3, R9,  CTRL_ALU(1)
    S_FMUL_R            R4, R4, R10, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R11, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R10, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R11, CTRL_ALU(4)

    ; Wait B1; keep distinct parities for FFMA (0 reg-bank notes!)
    ; Even acc {R0,R2,R4,R6} need odd qsc/bias; odd acc {R1,R3,R5,R7} need even qsc/bias
    S_MOV_R             R21, R16, CTRL_WAIT(2, 1)           ; qsc[m0] ODD
    S_MOV_R             R20, R17, CTRL_ALU(1)               ; qsc[m1] EVEN
    S_MOV_R             R23, R18, CTRL_ALU(1)               ; bias[m0] ODD
    S_MOV_R             R22, R19, CTRL_ALU(4)               ; bias[m1] EVEN
    S_FFMA_R            R0, R0, R21, R18, CTRL_ALU(1)       ; {E, O, E}
    S_FFMA_R            R1, R1, R16, R23, CTRL_ALU(1)       ; {O, E, O}
    S_FFMA_R            R2, R2, R17, R22, CTRL_ALU(1)       ; {E, O, E}
    S_FFMA_R            R3, R3, R20, R19, CTRL_ALU(1)       ; {O, E, O}
    S_FFMA_R            R4, R4, R21, R18, CTRL_ALU(1)       ; {E, O, E}
    S_FFMA_R            R5, R5, R16, R23, CTRL_ALU(1)       ; {O, E, O}
    S_FFMA_R            R6, R6, R17, R22, CTRL_ALU(1)       ; {E, O, E}
    S_FFMA_R            R7, R7, R20, R19, CTRL_ALU(6)       ; {O, E, O}

    ; Combine 6 GQA heads (h=0..5, ignoring padded h=6,7 when is_hi==1!)
    S_ISETP_U32_I       CMP_EQ, P1, R54, 0, CTRL_ALU(1)     ; is_hi == 0 (m1 valid)
    S_LOP3_I            R58, R41, 0x80, LOP3_AND, CTRL_ALU(4) ; gqa_lse?
    S_ISETP_U32_I       CMP_NE, P0, R58, 0, CTRL_YLD(13)
    S_BRA               .cs_gqa_lse, PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R58, R41, 2, LOP3_AND, CTRL_ALU(4)  ; gqa_max?
    S_ISETP_U32_I       CMP_NE, P0, R58, 0, CTRL_YLD(13)
    S_BRA               .cs_gqa_max, PRED_P0, CTRL_ALU(5)

    ; GQA MEAN reduction
    S_FADD_R            R24, R0, R2, CTRL_ALU(1)
    S_FADD_R            R25, R1, R3, CTRL_ALU(1)
    S_FADD_R            R26, R4, R6, CTRL_ALU(1)
    S_FADD_R            R27, R5, R7, CTRL_ALU(6)
    S_FSEL_R            R0, R24, R0, P1, CTRL_ALU(1)
    S_FSEL_R            R1, R25, R1, P1, CTRL_ALU(1)
    S_FSEL_R            R4, R26, R4, P1, CTRL_ALU(1)
    S_FSEL_R            R5, R27, R5, P1, CTRL_ALU(6)        ; FSEL->SHFL >= 6c!
    S_SHFL_BFLY         R24, R0, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R25, R1, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R26, R4, 1, CTRL_WR(2, 1)
    S_SHFL_BFLY         R27, R5, 1, CTRL_WR(3, 2)
    S_FADD_R            R0, R0, R24, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R25, CTRL_WAIT(2, 1)
    S_FADD_R            R4, R4, R26, CTRL_WAIT(4, 1)
    S_FADD_R            R5, R5, R27, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R24, R0, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R25, R1, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R26, R4, 16, CTRL_WR(2, 1)
    S_SHFL_BFLY         R27, R5, 16, CTRL_WR(3, 2)
    S_FADD_R            R0, R0, R24, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R25, CTRL_WAIT(2, 1)
    S_FADD_R            R4, R4, R26, CTRL_WAIT(4, 1)
    S_FADD_R            R5, R5, R27, CTRL_WAIT(8, 4)
    S_FMUL_I            R0, R0, DLS_F32_INV_6, CTRL_ALU(1)
    S_FMUL_I            R1, R1, DLS_F32_INV_6, CTRL_ALU(1)
    S_FMUL_I            R4, R4, DLS_F32_INV_6, CTRL_ALU(1)
    S_FMUL_I            R5, R5, DLS_F32_INV_6, CTRL_ALU(6)
    S_BRA               .cs_store, PRED_PT, CTRL_ALU(5)

.cs_gqa_max:
    ; GQA MAX reduction (strict >=6c on ALL FALU ops!)
    S_FMAX_R            R24, R0, R2, CTRL_ALU(1)
    S_FMAX_R            R25, R1, R3, CTRL_ALU(1)
    S_FMAX_R            R26, R4, R6, CTRL_ALU(1)
    S_FMAX_R            R27, R5, R7, CTRL_ALU(6)
    S_FSEL_R            R0, R24, R0, P1, CTRL_ALU(1)
    S_FSEL_R            R1, R25, R1, P1, CTRL_ALU(1)
    S_FSEL_R            R4, R26, R4, P1, CTRL_ALU(1)
    S_FSEL_R            R5, R27, R5, P1, CTRL_ALU(6)
    S_SHFL_BFLY         R24, R0, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R25, R1, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R26, R4, 1, CTRL_WR(2, 1)
    S_SHFL_BFLY         R27, R5, 1, CTRL_WR(3, 2)
    S_FMAX_R            R0, R0, R24, CTRL_WAIT(1, 1)
    S_FMAX_R            R1, R1, R25, CTRL_WAIT(2, 1)
    S_FMAX_R            R4, R4, R26, CTRL_WAIT(4, 1)
    S_FMAX_R            R5, R5, R27, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R24, R0, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R25, R1, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R26, R4, 16, CTRL_WR(2, 1)
    S_SHFL_BFLY         R27, R5, 16, CTRL_WR(3, 2)
    S_FMAX_R            R0, R0, R24, CTRL_WAIT(1, 1)
    S_FMAX_R            R1, R1, R25, CTRL_WAIT(2, 1)
    S_FMAX_R            R4, R4, R26, CTRL_WAIT(4, 1)
    S_FMAX_R            R5, R5, R27, CTRL_WAIT(8, 6)
    S_BRA               .cs_store, PRED_PT, CTRL_ALU(5)

.cs_gqa_lse:
    ; Overflow-safe FP32 GQA LOGSUMEXP over h=0..5 (flags.bit7 == 1):
    ;   m = max_{h=0..5} z_h
    ;   lse = isfinite(m) ? (m + log2(sum_h exp2(max((z_h-m)*log2(e), -150))) * ln(2)) : m
    S_FMAX_R            R24, R0, R2, CTRL_ALU(1)
    S_FMAX_R            R25, R1, R3, CTRL_ALU(1)
    S_FMAX_R            R26, R4, R6, CTRL_ALU(1)
    S_FMAX_R            R27, R5, R7, CTRL_ALU(6)
    S_FSEL_R            R12, R24, R0, P1, CTRL_ALU(1)
    S_FSEL_R            R13, R25, R1, P1, CTRL_ALU(1)
    S_FSEL_R            R14, R26, R4, P1, CTRL_ALU(1)
    S_FSEL_R            R15, R27, R5, P1, CTRL_ALU(6)
    S_SHFL_BFLY         R24, R12, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R25, R13, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R26, R14, 1, CTRL_WR(2, 1)
    S_SHFL_BFLY         R27, R15, 1, CTRL_WR(3, 2)
    S_FMAX_R            R12, R12, R24, CTRL_WAIT(1, 1)
    S_FMAX_R            R13, R13, R25, CTRL_WAIT(2, 1)
    S_FMAX_R            R14, R14, R26, CTRL_WAIT(4, 1)
    S_FMAX_R            R15, R15, R27, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R24, R12, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R25, R13, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R26, R14, 16, CTRL_WR(2, 1)
    S_SHFL_BFLY         R27, R15, 16, CTRL_WR(3, 2)
    S_FMAX_R            R12, R12, R24, CTRL_WAIT(1, 1)
    S_FMAX_R            R13, R13, R25, CTRL_WAIT(2, 1)
    S_FMAX_R            R14, R14, R26, CTRL_WAIT(4, 1)
    S_FMAX_R            R15, R15, R27, CTRL_WAIT(8, 6)      ; m[c] in R12..R15

    S_MOV_I             R29, DLS_F32_NEG_150, CTRL_ALU(1)
    S_FSUB_R            R0, R0, R12, CTRL_ALU(1)            ; z_h - m (subtract first!)
    S_FSUB_R            R1, R1, R13, CTRL_ALU(1)
    S_FSUB_R            R4, R4, R14, CTRL_ALU(1)
    S_FSUB_R            R5, R5, R15, CTRL_ALU(1)
    S_FSUB_R            R2, R2, R12, CTRL_ALU(1)
    S_FSUB_R            R3, R3, R13, CTRL_ALU(1)
    S_FSUB_R            R6, R6, R14, CTRL_ALU(1)
    S_FSUB_R            R7, R7, R15, CTRL_ALU(1)
    S_FMUL_I            R0, R0, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R1, R1, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R4, R4, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R5, R5, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R2, R2, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R3, R3, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R6, R6, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R7, R7, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMAX_R            R0, R0, R29, CTRL_ALU(1)            ; clamp >= -150.0f
    S_FMAX_R            R1, R1, R29, CTRL_ALU(1)
    S_FMAX_R            R4, R4, R29, CTRL_ALU(1)
    S_FMAX_R            R5, R5, R29, CTRL_ALU(1)
    S_FMAX_R            R2, R2, R29, CTRL_ALU(1)
    S_FMAX_R            R3, R3, R29, CTRL_ALU(1)
    S_FMAX_R            R6, R6, R29, CTRL_ALU(1)
    S_FMAX_R            R7, R7, R29, CTRL_ALU(1)
    S_MUFU              MUFU_EX2, R0, R0, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R1, R1, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R4, R4, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R5, R5, CTRL_WR(3, 2)
    S_MUFU              MUFU_EX2, R2, R2, CTRL_WR_WAIT(0, 1, 1)
    S_MUFU              MUFU_EX2, R3, R3, CTRL_WR_WAIT(1, 2, 1)
    S_MUFU              MUFU_EX2, R6, R6, CTRL_WR_WAIT(2, 4, 1)
    S_MUFU              MUFU_EX2, R7, R7, CTRL_WR_WAIT(3, 8, 2)
    S_FADD_R            R24, R0, R2, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R1, R3, CTRL_WAIT(2, 1)
    S_FADD_R            R26, R4, R6, CTRL_WAIT(4, 1)
    S_FADD_R            R27, R5, R7, CTRL_WAIT(8, 6)
    S_FSEL_R            R0, R24, R0, P1, CTRL_ALU(1)        ; drop padded h=6,7
    S_FSEL_R            R1, R25, R1, P1, CTRL_ALU(1)
    S_FSEL_R            R4, R26, R4, P1, CTRL_ALU(1)
    S_FSEL_R            R5, R27, R5, P1, CTRL_ALU(6)
    S_SHFL_BFLY         R24, R0, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R25, R1, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R26, R4, 1, CTRL_WR(2, 1)
    S_SHFL_BFLY         R27, R5, 1, CTRL_WR(3, 2)
    S_FADD_R            R0, R0, R24, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R25, CTRL_WAIT(2, 1)
    S_FADD_R            R4, R4, R26, CTRL_WAIT(4, 1)
    S_FADD_R            R5, R5, R27, CTRL_WAIT(8, 6)
    S_SHFL_BFLY         R24, R0, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R25, R1, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R26, R4, 16, CTRL_WR(2, 1)
    S_SHFL_BFLY         R27, R5, 16, CTRL_WR(3, 2)
    S_FADD_R            R0, R0, R24, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R25, CTRL_WAIT(2, 1)
    S_FADD_R            R4, R4, R26, CTRL_WAIT(4, 1)
    S_FADD_R            R5, R5, R27, CTRL_WAIT(8, 6)        ; sum_e in [1, 6]
    S_MUFU              MUFU_LG2, R0, R0, CTRL_WR(0, 1)
    S_MUFU              MUFU_LG2, R1, R1, CTRL_WR(1, 1)
    S_MUFU              MUFU_LG2, R4, R4, CTRL_WR(2, 1)
    S_MUFU              MUFU_LG2, R5, R5, CTRL_WR(3, 1)
    S_MOV_I             R28, DLS_F32_LN2, CTRL_ALU(1)       ; EVEN
    S_MOV_I             R29, DLS_F32_LN2, CTRL_ALU(1)       ; ODD
    S_FSUB_R            R24, R12, R12, CTRL_ALU(1)          ; 0 iff m finite
    S_FSUB_R            R25, R13, R13, CTRL_ALU(1)
    S_FSUB_R            R26, R14, R14, CTRL_ALU(1)
    S_FSUB_R            R27, R15, R15, CTRL_ALU(4)
    S_FSETP_R           CMP_EQ, P2, R24, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P3, R25, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P4, R26, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P5, R27, RZ, CTRL_ALU(1)
    S_FFMA_R            R0, R0, R29, R12, CTRL_WAIT(1, 1)   ; {E, O, E}
    S_FFMA_R            R1, R1, R28, R13, CTRL_WAIT(2, 1)   ; {O, E, O}
    S_FFMA_R            R4, R4, R29, R14, CTRL_WAIT(4, 1)   ; {E, O, E}
    S_FFMA_R            R5, R5, R28, R15, CTRL_WAIT_YLD(8, 12) ; P2..P5 >= 15c!
    S_FSEL_R            R0, R0, R12, P2, CTRL_ALU(1)
    S_FSEL_R            R1, R1, R13, P3, CTRL_ALU(1)
    S_FSEL_R            R4, R4, R14, P4, CTRL_ALU(1)
    S_FSEL_R            R5, R5, R15, P5, CTRL_ALU(6)

.cs_store:
    ; 8 lanes per warp (is_hi==0 && (lane&1)==0) scatter to private warp S_out[32]
    ; All 8 pairs are 8B-aligned distinct banks -> 0 bank conflicts!
    S_LOP3_R            R58, R54, R55, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_STS_64            R56, (DLS_CS_SMEM_SOUT + 0),  R0, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R56, (DLS_CS_SMEM_SOUT + 16), R4, CTRL_RD(5, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)

    ; All 32 lanes per warp perform coalesced STG.E (tail [n_far, stride_c) -> -inf)
    S_IMAD_I            R52, R34, 32, R33, CTRL_ALU(6)      ; loc_c = wid*32 + lane
    S_SHF_R_U32_2R      R53, RZ, 30, R52, CTRL_ALU(6)
    S_LDS               R16, R53, DLS_CS_SMEM_SOUT, CTRL_WR(0, 2)
    S_IADD3_R           R52, R44, R52, RZ, CTRL_ALU(1)      ; c = c_base_cta + loc_c
    S_LOP3_I            R54, R41, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R54, 0, CTRL_ALU(6)
    S_SEL_I             R54, R39, 1, P0, CTRL_ALU(6)        ; B_routes
    S_IMAD_R            R54, R35, R54, R37, CTRL_ALU(6)     ; route_idx = kh*B_routes + r
    S_MOV_C0            R48, 0x160, CTRL_ALU(1)             ; scores_out_va
    S_MOV_C0            R49, 0x164, CTRL_ALU(1)
    S_SHF_R_U32_2R      R55, RZ, 30, R43, CTRL_ALU(6)       ; stride_c * 4
    S_IMAD_WIDE_U32_R   R48, R54, R55, R48, CTRL_ALU(4)     ; + uint64(route)*stride*4
    S_IMAD_WIDE_U32_I   R48, R52, 4,   R48, CTRL_ALU(1)     ; + c * 4
    S_ISETP_U32_R       CMP_LT, P1, R52, R42, CTRL_ALU(1)   ; c < n_far
    S_ISETP_U32_R       CMP_LT, P2, R52, R43, CTRL_ALU(1)   ; c < stride_c
    S_MOV_I             R17, DLS_F32_NEG_INF, CTRL_WAIT_YLD(1, 12) ; wait B0, P1/P2>=12c
    S_FSEL_R            R16, R16, R17, P1, CTRL_ALU(6)
    S_STG_E             R48, 0, R16, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    DLS_PAD_256         k_dlsa_chunk_score_sm70


; ============================================================================
; 3. k_dlsa_radix_topk_256_sm70
;    Exact zero-ATOMS 8-pass 4-bit SWAR radix top-K (K <= 256, N <= 65,535).
;    Uses per-thread u8x4 packed histogram counters (H0..H3 = 16 bins, max 128
;    per thread <= 255 -> 0 overflow, 0 SMEM during scan, 0 bank conflicts!),
;    early-exit on exact convergence (rem_k == cnt_eq or total_valid <= K),
;    optional causal sink pinning (c < n_sink -> 0xFFFFFFFF > +inf),
;    IEEE-754 order-preserving key (-0.0==+0.0, rejects -FLT_MAX/-inf/+/-NaN),
;    and single ascending ordered wave emission via VOTE.ANY + POPC + Kogge-Stone
;    warp prefix sum (guarantees deterministic smallest-chunk_idx tie-breaking,
;    duplicate-free, and strictly chronological ascending out_idx with NO sort!).
;
;    Grid:  (2, B_routes, 1)  [ctaid.x = kh in 0..1, ctaid.y = route_r]
;    Block: 512 threads (16 warps = 4 warps/SMSP)
;    Regs:  48 (MaxR <= R43), SMEM: 0x0A00 (2,560 B = 2.50 KiB -> 2 CTAs/SM)
;
;    cbuf0 ABI:
;      0x160 u64 out_topidx_va  ([2, B_routes, 256] i32; padded -1 beyond n_out)
;      0x168 u64 out_nfar_va    ([2, B_routes] u32)
;      0x170 u64 scores_va      ([2, B_routes, stride_c] f32)
;      0x178 u64 state_va       ([+0]=start_pos, [+16]=B; 0 -> imm)
;      0x180 u32 n_far_imm      (used directly when flags.bit0 == 1)
;      0x184 u32 stride_c       (0 -> ceil4(n_far))
;      0x188 u32 k_top          (0 -> 256; clamped <= 256)
;      0x18c u32 n_sink         (pinned leading chunks [0..n_sink-1]; 0 -> none)
;      0x190 u32 start_pos_imm
;      0x194 u32 B_imm          (clamped 1..8 when flags.bit1 == 1)
;      0x198 u32 local_window   (0 -> 1024)
;      0x19c u32 min_seq        (bypass -> n_out=0 if start_pos < min_seq & !bit0)
;      0x1a0 u32 flags          (bit0=use_n_far_imm, bit1=per_tok)
; ============================================================================

; Helper: accumulate 1 ordered u32 key (%1) into byte-packed H0..H3 (R4..R7)
; using R15=1, R19=prefix, R20=mask, R22=lsh. Clobbers R32..R39, P1..P4.
%macro DLS_TK_ACC_ORD 1
    S_LOP3_R            R32, %1, R20, LOP3_AND, CTRL_ALU(1) ; ord & mask
    S_SHF_L_U32_R       R33, %1, R22, RZ, CTRL_ALU(4)       ; ord << lsh
    S_ISETP_U32_I       CMP_NE, P1, %1,  0,   CTRL_ALU(1)   ; ord != 0
    S_ISETP_U32_R       CMP_EQ, P2, R32, R19, CTRL_ALU(1)   ; (ord&mask)==prefix
    S_SHF_R_U32_I       R33, R33, 28, CTRL_ALU(4)           ; nib (0..15), P1=6c
    S_SEL_I             R34, R15, 0, P1, CTRL_ALU(1)
    S_SEL_I             R35, R15, 0, P2, CTRL_ALU(1)
    S_LOP3_I            R36, R33, 3, LOP3_AND, CTRL_ALU(1)  ; nib & 3
    S_SHF_R_U32_I       R37, R33, 2, CTRL_ALU(4)            ; grp = nib >> 2
    S_LOP3_R            R34, R34, R35, LOP3_AND, CTRL_ALU(1) ; match in {0,1}
    S_SHF_R_U32_2R      R36, RZ, 29, R36, CTRL_ALU(4)       ; sub = (nib&3)*8
    S_SHF_L_U32_R       R34, R34, R36, RZ, CTRL_ALU(1)      ; inc = match << sub
    S_ISETP_U32_I       CMP_EQ, P1, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R37, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R37, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R37, 3, CTRL_ALU(4)     ; P1..P4 >= 6c!
    S_SEL_I             R36, R34, 0, P1, CTRL_ALU(1)
    S_SEL_I             R37, R34, 0, P2, CTRL_ALU(1)
    S_SEL_I             R38, R34, 0, P3, CTRL_ALU(1)
    S_SEL_I             R39, R34, 0, P4, CTRL_ALU(1)
    S_IADD3_R           R4, R4, R36, RZ, CTRL_ALU(1)
    S_IADD3_R           R5, R5, R37, RZ, CTRL_ALU(1)
    S_IADD3_R           R6, R6, R38, RZ, CTRL_ALU(1)
    S_IADD3_R           R7, R7, R39, RZ, CTRL_ALU(1)
%endmacro

align 256
k_dlsa_radix_topk_256_sm70:
    S_S2R               R8,  SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..511)
    S_S2R               R9,  SR_LANEID,  CTRL_WR(1, 1)      ; lane (0..31)
    S_S2R               R11, SR_CTAID_X, CTRL_WR(2, 1)      ; kh (0..1)
    S_S2R               R12, SR_CTAID_Y, CTRL_WR(3, 1)      ; route_r

    S_MOV_C0            R26, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x190, CTRL_ALU(1)             ; start_pos_imm
    S_MOV_C0            R33, 0x194, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R34, 0x1a0, CTRL_ALU(1)             ; flags
    S_MOV_C0            R16, 0x184, CTRL_ALU(1)             ; stride_c
    S_MOV_C0            R17, 0x188, CTRL_ALU(1)             ; k_top
    S_MOV_C0            R18, 0x18c, CTRL_ALU(1)             ; n_sink
    S_MOV_I             R15, 1,     CTRL_ALU(6)             ; const 1 (ODD!)

    S_LOP3_R            R35, R26, R27, LOP3_OR, CTRL_WAIT(15, 4)
    S_ISETP_U32_I       CMP_NE, P0, R35, 0, CTRL_YLD(13)
    S_LDG_E             R32, R26, 0,  CTRL_WR(0, 1), PRED_P0 ; start_pos
    S_LDG_E             R33, R26, 16, CTRL_WR(0, 2), PRED_P0 ; B
    S_SHF_R_U32_I       R10, R8, 5, CTRL_ALU(1)             ; wid (0..15)

    ; B_routes = (flags & 2) ? clamp(B, 0, 8) : 1; exit if route_r >= B_routes
    S_LOP3_I            R35, R34, 2, LOP3_AND, CTRL_WAIT(1, 4)
    S_ISETP_U32_I       CMP_NE, P0, R35, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P1, R33, 8, CTRL_ALU(6)
    S_SEL_I             R33, R33, 8, P1, CTRL_ALU(4)
    S_SEL_I             R35, R33, 1, P0, CTRL_ALU(4)        ; B_routes
    S_ISETP_U32_R       CMP_GE, P0, R12, R35, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R13, R11, R35, R12, CTRL_ALU(1)     ; route_idx

    ; Pre-fill SMEM out_idx[0..255] = -1 (threads 0..255, 0 bank conflicts!)
    S_MOV_I             R36, 0xffffffff, CTRL_ALU(1)
    S_SHF_R_U32_2R      R37, RZ, 30, R8, CTRL_ALU(1)        ; tid * 4
    S_ISETP_U32_I       CMP_LT, P0, R8, 256, CTRL_YLD(13)
    S_STS               R37, DLS_TK_SMEM_OUT, R36, CTRL_RD(5, 2), PRED_P0

    ; k_top = (0 -> 256), clamp <= 256 (wait B5 before reusing R36/R37/P0!)
    S_ISETP_U32_I       CMP_NE, P0, R17, 0, CTRL_WAIT(32, 6)
    S_SEL_I             R17, R17, 256, P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R17, 256, CTRL_ALU(6)
    S_SEL_I             R17, R17, 256, P0, CTRL_ALU(4)

    ; Determine n_far: if flags.bit0 -> n_far_imm; else check min_seq & local_window
    S_LOP3_I            R35, R34, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R35, 0, CTRL_YLD(13)
    S_BRA               .tk_use_imm_nfar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R36, 0x19c, CTRL_ALU(1)             ; min_seq
    S_MOV_C0            R37, 0x198, CTRL_ALU(6)             ; local_window
    S_ISETP_U32_I       CMP_NE, P0, R37, 0, CTRL_ALU(6)
    S_SEL_I             R37, R37, 1024, P0, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_GE, P1, R32, R36, CTRL_ALU(1)   ; sp >= min_seq
    S_ISETP_U32_R       CMP_GE, P2, R32, R37, CTRL_ALU(1)   ; sp >= lw
    S_ISUB_R            R14, R32, R37, CTRL_ALU(4)
    S_SHF_R_U32_I       R14, R14, 4, CTRL_ALU(4)
    S_SEL_I             R14, R14, 0, P2, CTRL_ALU(4)
    S_SEL_I             R14, R14, 0, P1, CTRL_ALU(4)
    S_BRA               .tk_nfar_ready, PRED_PT, CTRL_ALU(5)

.tk_use_imm_nfar:
    S_MOV_C0            R14, 0x180, CTRL_ALU(6)             ; n_far_imm

.tk_nfar_ready:
    ; Clamp n_far <= 65535 (supports up to 1M tokens with zero u8/u16 overflow!)
    S_ISETP_U32_I       CMP_LE, P0, R14, 65535, CTRL_ALU(6)
    S_SEL_I             R14, R14, 65535, P0, CTRL_ALU(4)
    S_MOV_I             R29, 0, CTRL_ALU(6)                 ; target_k = 0 default
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_YLD(13)
    S_BRA               .tk_write_out, PRED_P0, CTRL_ALU(5)

    ; Clamp n_sink <= min(n_far, k_top)
    S_ISETP_U32_R       CMP_LE, P0, R18, R14, CTRL_ALU(6)
    S_SEL_R             R18, R18, R14, P0, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LE, P0, R18, R17, CTRL_ALU(6)
    S_SEL_R             R18, R18, R17, P0, CTRL_ALU(4)

    ; stride_c = (0 -> ceil4(n_far)); compute 64-bit route_scores_va (R24:R25)
    S_IADD3_I           R35, R14, 3, RZ, CTRL_ALU(4)
    S_LOP3_I            R35, R35, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R16, 0, CTRL_ALU(6)
    S_SEL_R             R16, R16, R35, P0, CTRL_ALU(4)
    S_MOV_C0            R24, 0x170, CTRL_ALU(1)             ; scores_va
    S_MOV_C0            R25, 0x174, CTRL_ALU(1)
    S_SHF_R_U32_2R      R36, RZ, 30, R16, CTRL_ALU(6)       ; stride_c * 4
    S_IMAD_WIDE_U32_R   R24, R13, R36, R24, CTRL_ALU(6)
    S_LOP3_I            R37, R24, 15, LOP3_AND, CTRL_ALU(4) ; (ptr_lo & 15) == 0?
    S_ISETP_U32_I       CMP_EQ, P0, R37, 0, CTRL_ALU(6)
    S_SEL_I             R23, R15, 0, P0, CTRL_ALU(1)        ; is_aligned16

    S_MOV_I             R19, 0, CTRL_ALU(1)                 ; prefix = 0
    S_MOV_I             R20, 0, CTRL_ALU(1)                 ; mask = 0
    S_MOV_R             R21, R17, CTRL_ALU(1)               ; rem_k = k_top
    S_MOV_I             R22, 0, CTRL_WAIT(32, 6)            ; lsh = 0,4,...,28; drain init STS

    ; ========================================================================
    ; 8-PASS 4-BIT SWAR RADIX SELECT (zero ATOMS, early exit on convergence!)
    ; ========================================================================
.tk_pass_lp:
    S_MOV_I             R4, 0, CTRL_ALU(1)                  ; H0 (bins 0..3)
    S_MOV_I             R5, 0, CTRL_ALU(1)                  ; H1 (bins 4..7)
    S_MOV_I             R6, 0, CTRL_ALU(1)                  ; H2 (bins 8..11)
    S_MOV_I             R7, 0, CTRL_ALU(1)                  ; H3 (bins 12..15)
    S_SHF_R_U32_2R      R28, RZ, 30, R8, CTRL_ALU(6)        ; c = tid * 4

.tk_scan_lp:
    S_ISETP_U32_R       CMP_GE, P0, R28, R14, CTRL_YLD(13)  ; c >= n_far?
    S_BRA               .tk_scan_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R26, R28, 4, R24, CTRL_ALU(1)       ; &scores[c]
    S_IADD3_I           R32, R28, 4, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LE, P1, R32, R14, CTRL_ALU(1)   ; c+4 <= n_far
    S_ISETP_U32_I       CMP_NE, P2, R23, 0,   CTRL_ALU(5)   ; aligned16
    S_SEL_I             R33, R15, 0, P1, CTRL_ALU(1)
    S_SEL_I             R34, R15, 0, P2, CTRL_ALU(4)
    S_LOP3_R            R33, R33, R34, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R33, 0, CTRL_YLD(13)
    S_BRA               .tk_ld_scalar, PRED_NP0, CTRL_ALU(5)

    ; Drain B0 on BOTH divergent ITS paths so mixed vec/scalar warps have 0 WAW on R0..R3!
    S_LDG_E_128         R0, R26, 0, CTRL_WR_WAIT(0, 1, 2)
    S_BRA               .tk_ld_done, PRED_PT, CTRL_ALU(5)

.tk_ld_scalar:
    S_MOV_I             R0, DLS_F32_NEG_INF, CTRL_WAIT(1, 1)
    S_MOV_I             R1, DLS_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R2, DLS_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R3, DLS_F32_NEG_INF, CTRL_ALU(1)
    S_IADD3_I           R32, R28, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R33, R28, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R34, R28, 3, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R32, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R33, R14, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R34, R14, CTRL_YLD(12)
    S_LDG_E             R0, R26, 0,  CTRL_WR(0, 1)
    S_LDG_E             R1, R26, 4,  CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R2, R26, 8,  CTRL_WR(0, 1), PRED_P2
    S_LDG_E             R3, R26, 12, CTRL_WR(0, 2), PRED_P3

.tk_ld_done:
    S_NOP               CTRL_WAIT(1, 1)
    DLS_ORDER_SCORE_U32 R0, R28, R40, R41, R14, R18
    DLS_TK_ACC_ORD      R40
    S_IADD3_I           R42, R28, 1, RZ, CTRL_ALU(4)
    DLS_ORDER_SCORE_U32 R1, R42, R40, R41, R14, R18
    DLS_TK_ACC_ORD      R40
    S_IADD3_I           R42, R28, 2, RZ, CTRL_ALU(4)
    DLS_ORDER_SCORE_U32 R2, R42, R40, R41, R14, R18
    DLS_TK_ACC_ORD      R40
    S_IADD3_I           R42, R28, 3, RZ, CTRL_ALU(4)
    DLS_ORDER_SCORE_U32 R3, R42, R40, R41, R14, R18
    DLS_TK_ACC_ORD      R40

    S_IADD3_I           R28, R28, 2048, RZ, CTRL_ALU(4)     ; stride = 512 * 4
    S_BRA               .tk_scan_lp, PRED_PT, CTRL_ALU(5)

.tk_scan_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Unpack H0..H3 (u8x4) -> 8 u16x2 pairs, warp-reduce (max 32*128=4096 <= 65535!)
    ; Store to SMEM warp_hist[wid][0..15] u32 (lane 0 only -> 0 bank conflicts!)
    S_SHF_R_U32_2R      R40, RZ, 26, R10, CTRL_ALU(1)       ; wid * 64
    S_ISETP_U32_I       CMP_EQ, P4, R9, 0, CTRL_YLD(12)     ; lane == 0

    %assign _hg 0
    %rep 4
        S_PRMT_I        R32, (4 + _hg), 0x7170, RZ, CTRL_ALU(1) ; bins {4g, 4g+1} u16x2
        S_PRMT_I        R33, (4 + _hg), 0x7372, RZ, CTRL_ALU(6) ; bins {4g+2, 4g+3} u16x2
        DLS_WARP_SUM_U32 R32, R34, 0
        DLS_WARP_SUM_U32 R33, R35, 1
        S_LOP3_I        R36, R32, 0xffff, LOP3_AND, CTRL_ALU(1)
        S_SHF_R_U32_I   R37, R32, 16, CTRL_ALU(1)
        S_LOP3_I        R38, R33, 0xffff, LOP3_AND, CTRL_ALU(1)
        S_SHF_R_U32_I   R39, R33, 16, CTRL_ALU(6)
        S_STS_128       R40, (DLS_TK_SMEM_WHIST + _hg * 16), R36, CTRL_RD(5, 2), PRED_P4
        S_NOP           CTRL_WAIT(32, 1)
        %assign _hg (_hg + 1)
    %endrep

    S_BAR_SYNC          CTRL_ALU(6)

    ; Warp 0 sums 16 warps per bin (lanes 0..15 -> 0 bank conflicts!) + Kogge-Stone suffix scan
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .tk_after_w0, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R32, 0, CTRL_ALU(1)                 ; hist[lane]
    S_ISETP_U32_I       CMP_LT, P1, R9, 16, CTRL_ALU(1)
    S_SHF_R_U32_2R      R33, RZ, 30, R9, CTRL_ALU(1)        ; lane * 4
    S_MOV_I             R34, 0, CTRL_YLD(12)                ; w = 0..15
.tk_sumw_lp:
    S_MOV_I             R35, 0, CTRL_ALU(6)
    S_LDS               R35, R33, DLS_TK_SMEM_WHIST, CTRL_WR(0, 2), PRED_P1
    S_IADD3_R           R32, R32, R35, RZ, CTRL_WAIT(1, 1)
    S_IADD3_I           R33, R33, 64,  RZ, CTRL_ALU(1)      ; next warp (+64B)
    S_IADD3_I           R34, R34, 1,   RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R34, 16, CTRL_YLD(13)
    S_BRA               .tk_sumw_lp, PRED_P0, CTRL_ALU(5)

    ; Descending suffix inclusive scan on R33 = suf_ge[lane] (d = 1, 2, 4, 8)
    ; Lanes 16..31 have R32 = 0, so clamping src <= 31 pulls exact 0!
    S_MOV_R             R33, R32, CTRL_ALU(6)
    %assign _sd 1
    %rep 4
        S_IADD3_I       R34, R9, _sd, RZ, CTRL_ALU(4)
        S_ISETP_U32_I   CMP_LE, P2, R34, 31, CTRL_ALU(6)
        S_SEL_I         R34, R34, 31, P2, CTRL_ALU(6)
        DLS_SHFL_IDX_R  R35, R33, R34, CTRL_WR(0, 2)
        S_IADD3_R       R33, R33, R35, RZ, CTRL_WAIT(1, 6)
        %assign _sd (_sd * 2)
    %endrep

    ; suf_gt = suf_ge - hist[lane]; lane 0 has total = suf_ge[0]
    S_ISUB_R            R34, R33, R32, CTRL_ALU(4)          ; suf_gt
    S_ISETP_U32_I       CMP_EQ, P2, R9, 0, CTRL_YLD(13)
    ; Store total_valid at ctrl[+12] (only needed on pass 0, safe every pass)
    S_STS               RZ, (DLS_TK_SMEM_CTRL + 12), R33, CTRL_RD(5, 1), PRED_P2
    ; Default ctrl[0..8] = {0, 0, 0} on lane 0 first in case total < rem_k
    S_STS               RZ, (DLS_TK_SMEM_CTRL + 0),  RZ, CTRL_RD(5, 1), PRED_P2
    S_STS               RZ, (DLS_TK_SMEM_CTRL + 4),  RZ, CTRL_RD(5, 1), PRED_P2
    S_STS               RZ, (DLS_TK_SMEM_CTRL + 8),  RZ, CTRL_RD(5, 2), PRED_P2
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)

    ; Unique pivot lane b in 0..15: suf_gt < rem_k && rem_k <= suf_ge
    S_ISETP_U32_R       CMP_LT, P2, R34, R21, CTRL_ALU(1)   ; suf_gt < rem_k
    S_ISETP_U32_R       CMP_LE, P3, R21, R33, CTRL_ALU(5)   ; rem_k <= suf_ge
    S_SEL_I             R36, R15, 0, P1, CTRL_ALU(1)        ; lane < 16
    S_SEL_I             R37, R15, 0, P2, CTRL_ALU(1)
    S_SEL_I             R38, R15, 0, P3, CTRL_ALU(4)
    S_LOP3_R            R36, R36, R37, LOP3_AND, CTRL_ALU(4)
    S_LOP3_R            R36, R36, R38, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P4, R36, 0, CTRL_YLD(13)
    S_STS               RZ, (DLS_TK_SMEM_CTRL + 0), R9,  CTRL_RD(5, 1), PRED_P4 ; piv_nib
    S_STS               RZ, (DLS_TK_SMEM_CTRL + 4), R34, CTRL_RD(5, 1), PRED_P4 ; cnt_gt
    S_STS               RZ, (DLS_TK_SMEM_CTRL + 8), R32, CTRL_RD(5, 2), PRED_P4 ; cnt_eq
    S_NOP               CTRL_WAIT(32, 1)

.tk_after_w0:
    S_BAR_SYNC          CTRL_ALU(6)

    ; Broadcast-load {piv_nib=R32, cnt_gt=R33, cnt_eq=R34, total=R35}
    S_LDS_128           R32, RZ, DLS_TK_SMEM_CTRL, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)

    ; On Pass 0 (lsh == 0): handle total_valid == 0 and total_valid <= k_top!
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .tk_upd_prefix, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_EQ, P0, R35, 0, CTRL_YLD(13)
    S_BRA               .tk_write_out, PRED_P0, CTRL_ALU(5) ; target_k already 0!

    S_ISETP_U32_R       CMP_LE, P0, R35, R17, CTRL_YLD(13)
    S_BRA               .tk_upd_prefix, PRED_NP0, CTRL_ALU(5)

    ; All total_valid <= k_top items win! Emit ord > 0 in ascending order.
    S_MOV_I             R30, 0, CTRL_ALU(1)                 ; pivot_ord = 0
    S_MOV_I             R31, 0, CTRL_ALU(1)                 ; need_eq = 0
    S_MOV_R             R29, R35, CTRL_ALU(4)               ; target_k = total_valid
    S_BRA               .tk_emit, PRED_PT, CTRL_ALU(5)

.tk_upd_prefix:
    ; rsh = 28 - lsh; prefix |= piv_nib << rsh; mask |= 0xF << rsh; rem_k -= cnt_gt
    S_MOV_I             R36, 28, CTRL_ALU(1)
    S_MOV_I             R37, 15, CTRL_ALU(6)
    S_ISUB_R            R36, R36, R22, CTRL_ALU(4)          ; rsh
    S_SHF_L_U32_R       R38, R32, R36, RZ, CTRL_ALU(1)      ; piv_nib << rsh
    S_SHF_L_U32_R       R39, R37, R36, RZ, CTRL_ALU(4)      ; 0xF << rsh
    S_LOP3_R            R19, R19, R38, LOP3_OR, CTRL_ALU(1) ; prefix
    S_LOP3_R            R20, R20, R39, LOP3_OR, CTRL_ALU(1) ; mask
    S_ISUB_R            R21, R21, R33, CTRL_ALU(4)          ; rem_k -= cnt_gt

    ; Early convergence exit when rem_k == cnt_eq (all items in prefix win!)
    S_ISETP_U32_R       CMP_EQ, P0, R21, R34, CTRL_YLD(13)
    S_BRA               .tk_early_done, PRED_P0, CTRL_ALU(5)

    S_IADD3_I           R22, R22, 4, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R22, 32, CTRL_YLD(13)
    S_BRA               .tk_pass_lp, PRED_P0, CTRL_ALU(5)

    ; Exact 32-bit tie at pass 7: pivot_ord = prefix, need_eq = rem_k
    S_MOV_R             R30, R19, CTRL_ALU(1)
    S_MOV_R             R31, R21, CTRL_ALU(1)
    S_MOV_R             R29, R17, CTRL_ALU(4)               ; target_k = k_top
    S_BRA               .tk_emit, PRED_PT, CTRL_ALU(5)

.tk_early_done:
    ; pivot_ord = (prefix > 0) ? (prefix - 1) : 0; need_eq = 0; target_k = k_top
    S_ISETP_U32_I       CMP_GT, P0, R19, 0, CTRL_ALU(1)
    S_IADD3_I           R36, R19, -1, RZ, CTRL_ALU(5)
    S_SEL_I             R30, R36, 0, P0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_R             R29, R17, CTRL_ALU(4)

    ; ========================================================================
    ; ORDERED ASCENDING EMISSION PASS (waves of 512 chunks -> sorted chrono!)
    ; Zero ATOMS, zero bitonic sort, deterministic smallest-chunk_idx ties!
    ; ========================================================================
.tk_emit:
    ; lane_mask_lt (R40) = (1 << lane) - 1
    S_SHF_L_U32_R       R40, R15, R9, RZ, CTRL_ALU(4)
    S_IADD3_I           R40, R40, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R41, 0, CTRL_ALU(1)                 ; eq_seen = 0
    S_MOV_I             R42, 0, CTRL_ALU(1)                 ; out_written = 0
    S_MOV_I             R28, 0, CTRL_ALU(6)                 ; base = 0, 512, ...

.tk_emit_lp:
    S_ISETP_U32_R       CMP_GE, P0, R28, R14, CTRL_YLD(13)
    S_BRA               .tk_write_out, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P0, R42, R29, CTRL_YLD(13)  ; out_written >= target_k
    S_BRA               .tk_write_out, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R32, R28, R8, RZ, CTRL_ALU(6)       ; c = base + tid
    S_MOV_I             R0, DLS_F32_NEG_INF, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R32, 4, R24, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R32, R14, CTRL_YLD(12)
    S_LDG_E             R0, R26, 0, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 1)

    DLS_ORDER_SCORE_U32 R0, R32, R33, R34, R14, R18         ; R33 = ord
    S_ISETP_U32_R       CMP_GT, P1, R33, R30, CTRL_ALU(1)   ; P1 = (ord > pivot_ord)
    S_ISETP_U32_R       CMP_EQ, P2, R33, R30, CTRL_ALU(1)   ; ord == pivot_ord
    S_ISETP_U32_I       CMP_NE, P3, R33, 0,   CTRL_ALU(5)   ; ord != 0
    S_SEL_I             R34, R15, 0, P2, CTRL_ALU(1)
    S_SEL_I             R35, R15, 0, P3, CTRL_ALU(4)
    S_LOP3_R            R34, R34, R35, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R34, 0, CTRL_YLD(13)    ; P2 = is_eq
    ; Vote is_eq across warp -> w_eq & eq_rank_in_warp (POPC is XU -> wr bar!)
    S_VOTE_ANY          R35, P0, P2, CTRL_ALU(4)
    S_LOP3_R            R36, R35, R40, LOP3_AND, CTRL_ALU(6)
    S_POPC              R37, R35, CTRL_WR(0, 1)             ; w_eq (B0)
    S_POPC              R38, R36, CTRL_WR(1, 4)             ; eq_rank_in_warp (B1)

    S_SHF_R_U32_2R      R39, RZ, 30, R10, CTRL_ALU(1)       ; wid * 4
    S_ISETP_U32_I       CMP_EQ, P4, R9, 0, CTRL_WAIT_YLD(1, 13)
    S_STS               R39, DLS_TK_SMEM_WEQ, R37, CTRL_RD(5, 2), PRED_P4
    S_BAR_SYNC          CTRL_WAIT(34, 6)                    ; drain B1 & B5

    ; Warp 0: 4-step Kogge-Stone ascending prefix sum over warp_eq[0..15]
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .tk_eq_ready, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R35, RZ, 30, R9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P3, R9, 16, CTRL_YLD(12)
    S_LDS               R34, R35, DLS_TK_SMEM_WEQ, CTRL_WR(0, 2), PRED_P3
    S_MOV_R             R36, R34, CTRL_WAIT(1, 6)
    %assign _pd 1
    %rep 4
        S_ISETP_U32_I   CMP_GE, P4, R9, _pd, CTRL_ALU(1)
        S_IADD3_I       R37, R9, -(_pd), RZ, CTRL_ALU(5)
        S_SEL_I         R37, R37, 31, P4, CTRL_ALU(6)       ; lane 31 has 0!
        DLS_SHFL_IDX_R  R39, R36, R37, CTRL_WR(0, 2)
        S_IADD3_R       R36, R36, R39, RZ, CTRL_WAIT(1, 6)
        %assign _pd (_pd * 2)
    %endrep
    S_ISUB_R            R37, R36, R34, CTRL_ALU(1)          ; excl off
    S_ISETP_U32_I       CMP_EQ, P4, R9, 15, CTRL_YLD(12)
    S_STS               R35, DLS_TK_SMEM_WEQ_OFF, R37, CTRL_RD(5, 1), PRED_P3
    S_STS               RZ,  (DLS_TK_SMEM_CTRL + 16), R36, CTRL_RD(5, 2), PRED_P4
    S_NOP               CTRL_WAIT(32, 1)

.tk_eq_ready:
    S_BAR_SYNC          CTRL_ALU(6)
    S_SHF_R_U32_2R      R39, RZ, 30, R10, CTRL_ALU(6)
    S_LDS               R34, R39, DLS_TK_SMEM_WEQ_OFF, CTRL_WR(0, 1)
    S_LDS               R35, RZ,  (DLS_TK_SMEM_CTRL + 16), CTRL_WR(0, 2)
    S_IADD3_R           R34, R41, R34, RZ, CTRL_WAIT(1, 4)  ; eq_seen + warp_off
    S_IADD3_R           R34, R34, R38, RZ, CTRL_ALU(4)      ; global eq_rank
    S_IADD3_R           R41, R41, R35, RZ, CTRL_ALU(1)      ; eq_seen += wave_eq_tot
    S_ISETP_U32_R       CMP_LT, P3, R34, R31, CTRL_ALU(6)   ; eq_rank < need_eq?
    ; P_keep = P1 (gt) || (P2 (eq) && P3 (eq_rank < need_eq))
    S_SEL_I             R34, R15, 0, P1, CTRL_ALU(1)
    S_SEL_I             R35, R15, 0, P2, CTRL_ALU(1)
    S_SEL_I             R36, R15, 0, P3, CTRL_ALU(4)
    S_LOP3_3R           R34, R34, R35, R36, LOP3_A_OR_BC, CTRL_ALU(4) ; {E,O,E}
    S_ISETP_U32_I       CMP_NE, P1, R34, 0, CTRL_YLD(13)    ; P1 = keep!

    S_VOTE_ANY          R35, P0, P1, CTRL_ALU(4)
    S_LOP3_R            R36, R35, R40, LOP3_AND, CTRL_ALU(6)
    S_POPC              R37, R35, CTRL_WR(0, 1)             ; w_keep (B0)
    S_POPC              R38, R36, CTRL_WR(1, 4)             ; keep_rank_in_warp (B1)
    S_ISETP_U32_I       CMP_EQ, P4, R9, 0, CTRL_WAIT_YLD(1, 13)
    S_STS               R39, DLS_TK_SMEM_WKEEP, R37, CTRL_RD(5, 2), PRED_P4
    S_BAR_SYNC          CTRL_WAIT(34, 6)

    ; Warp 0: 4-step Kogge-Stone ascending prefix sum over warp_keep[0..15]
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .tk_keep_ready, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R35, RZ, 30, R9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P3, R9, 16, CTRL_YLD(12)
    S_LDS               R34, R35, DLS_TK_SMEM_WKEEP, CTRL_WR(0, 2), PRED_P3
    S_MOV_R             R36, R34, CTRL_WAIT(1, 6)
    %assign _kd 1
    %rep 4
        S_ISETP_U32_I   CMP_GE, P4, R9, _kd, CTRL_ALU(1)
        S_IADD3_I       R37, R9, -(_kd), RZ, CTRL_ALU(5)
        S_SEL_I         R37, R37, 31, P4, CTRL_ALU(6)
        DLS_SHFL_IDX_R  R39, R36, R37, CTRL_WR(0, 2)
        S_IADD3_R       R36, R36, R39, RZ, CTRL_WAIT(1, 6)
        %assign _kd (_kd * 2)
    %endrep
    S_ISUB_R            R37, R36, R34, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R9, 15, CTRL_YLD(12)
    S_STS               R35, DLS_TK_SMEM_WKEEP_OFF, R37, CTRL_RD(5, 1), PRED_P3
    S_STS               RZ,  (DLS_TK_SMEM_CTRL + 20), R36, CTRL_RD(5, 2), PRED_P4
    S_NOP               CTRL_WAIT(32, 1)

.tk_keep_ready:
    S_BAR_SYNC          CTRL_ALU(6)
    S_SHF_R_U32_2R      R39, RZ, 30, R10, CTRL_ALU(6)
    S_LDS               R34, R39, DLS_TK_SMEM_WKEEP_OFF, CTRL_WR(0, 1)
    S_LDS               R35, RZ,  (DLS_TK_SMEM_CTRL + 20), CTRL_WR(0, 2)
    S_IADD3_R           R34, R42, R34, RZ, CTRL_WAIT(1, 4)
    S_IADD3_R           R34, R34, R38, RZ, CTRL_ALU(4)      ; out_slot (0..target_k-1)
    S_IADD3_R           R42, R42, R35, RZ, CTRL_ALU(1)      ; out_written += wave_keep_tot
    S_SHF_R_U32_2R      R34, RZ, 30, R34, CTRL_ALU(6)       ; out_slot * 4 (0 bank conflict!)
    S_STS               R34, DLS_TK_SMEM_OUT, R32, CTRL_RD(5, 2), PRED_P1
    S_IADD3_I           R28, R28, 512, RZ, CTRL_WAIT(32, 4)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .tk_emit_lp, PRED_PT, CTRL_ALU(5)

.tk_write_out:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    ; Store out_nfar[route_idx] = target_k (tid == 0) + out_idx[route_idx, 0..255] (64x STG.E.128)
    S_MOV_C0            R24, 0x168, CTRL_ALU(1)             ; out_nfar_va
    S_MOV_C0            R25, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)             ; out_topidx_va
    S_MOV_C0            R27, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R13, 4,    R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R13, 1024, R26, CTRL_ALU(4)    ; route_idx * 256 * 4
    S_IMAD_WIDE_U32_I   R26, R8,  16,   R26, CTRL_ALU(1)    ; + tid * 16
    S_SHF_R_U32_2R      R32, RZ, 28, R8, CTRL_ALU(1)        ; tid * 16
    S_ISETP_U32_I       CMP_EQ, P1, R8, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R8, 64, CTRL_YLD(12)
    S_LDS_128           R0, R32, DLS_TK_SMEM_OUT, CTRL_WR(0, 2), PRED_P2
    S_STG_E             R24, 0, R29, CTRL_RD(5, 1), PRED_P1
    S_STG_E_128         R26, 0, R0,  CTRL_RD_WAIT(5, 1, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    DLS_PAD_256         k_dlsa_radix_topk_256_sm70


; ============================================================================
; 4. k_dlsa_sparse_attn_q8_sm70
;    Direct-Index Sparse HMMA.884.F32.F32 Q8_0_64 FlashDecode (D=256, 6:1 GQA)
;    Reuses proven T14-Bc32 structure (k_fa_verify_hmma_q8_0_64_sm70): pairs 2
;    non-contiguous 16-token chunks (c_lo, c_hi) per Bc=32 tile with full
;    software-pipelined next-tile LDG.E.128.EF behind PV HMMA.884 (6 distinct
;    64-bit KV pointer pairs -> 0 MIO addr WAR), 0 SHFL inside unpack & QK^T,
;    0 SMEM bank conflicts, and 100% drop-in k_flash_decode_q8_0_64_red_sm70 ABI
;    (balanced split-K over n_work_splits + identity {NEG_BIG, 0} empty splits).
;
;    Attends to:
;      - Selected far blocks top_idx[route_base + 0 .. n_sel - 1] (each 16 toks;
;        sorted OR unsorted; supports -1 sentinel skip & optional u8 union_mask)
;      - Contiguous exact local tail [local_start_chunk * 16, start_pos + t + 1)
;        where local_start_chunk = (sp >= lw) ? ((sp - lw) >> 4) : 0.
;
;    Grid:  (2, split_k, B_z)  [B_z=1 for shared/union_mask; B_z=B for exact_per_tok]
;    Block: 384 threads (12 warps = 6 GQA Q-heads x 2 D-halves of 128)
;    Regs:  96 (MaxR <= R91), SMEM: 0xFB00 (64,256 B = 62.75 KiB, carveout 0x11)
;
;    cbuf0 ABI:
;      0x160 u64 sk_buf_va       (drop-in for k_flash_decode_q8_0_64_red_sm70)
;      0x168 u64 q_f32_va        ([B, 12, 256] f32 post-RMSNorm + RoPE64)
;      0x170 u64 kv_k_q8_va      ([MAX_SEQ, 2, 256] s8)
;      0x178 u64 kv_k_sc_va      ([MAX_SEQ, 2, 4] f32)
;      0x180 u64 kv_v_q8_va      ([MAX_SEQ, 2, 256] s8)
;      0x188 u64 kv_v_sc_va      ([MAX_SEQ, 2, 4] f32)
;      0x190 u64 top_idx_va      ([2, B_routes, top_stride] i32; 0 -> local only)
;      0x198 u64 n_far_va        ([2, B_routes] u32; 0 -> use n_sel_imm)
;      0x1a0 u64 state_va        ([+0]=start_pos, [+16]=B; 0 -> imm)
;      0x1a8 u32 split_k         (0 -> 32, matching red kernel)
;      0x1ac u32 flags           (bit0=exact_per_tok, bit1=union_mask)
;      0x1b0 u64 union_mask_va   ([2, top_stride] u8; 0 -> 0xFF all tokens)
;      0x1b8 u32 start_pos_imm
;      0x1bc u32 B_imm           (0 -> exit, clamped <= 8)
;      0x1c0 u32 local_window    (0 -> 1024)
;      0x1c4 u32 n_sel_imm       (ignored when n_far_va != 0)
;      0x1c8 u32 top_stride      (0 -> 256)
; ============================================================================

; Resolve chunk pair (ti, ti+1) -> {p_lo, mask_lo, p_hi, mask_hi} in R64..R67,
; save to tile_ping/pong (tid==0), and issue software-pipelined KV prefetch:
;   Warps 0..7: c_lo -> R76:77(K,B0), R78:79(V,B1), R80:81(Vsc,B1)
;               c_hi -> R62:63(K,B0), R72:73(V,B1), R74:75(Vsc,B1)
;   Warp 8:     K_sc[0..31] -> R76:77(B0)
; Strictly drains B4 & B5 before leaving B0 & B1 in-flight!
; Args: ti_reg, unique_suffix
%macro DLS_ISSUE_SPARSE_PREFETCH 2
    S_ISETP_U32_I       CMP_LE, P0, R55, 8, CTRL_YLD(13)    ; warps 0..8 only!
    S_BRA               .spf_done_%2, PRED_NP0, CTRL_ALU(5)

    ; Load meta1 = {n_sel=R68, local_start=R69, max_end=R70, route_base=R71}
    S_LDS_128           R68, RZ, DLS_FA_SMEM_META1, CTRL_WR(4, 2)
    S_MOV_I             R64, 0, CTRL_ALU(1)                 ; p_lo
    S_MOV_I             R65, 0, CTRL_ALU(1)                 ; mask_lo
    S_MOV_I             R66, 0, CTRL_ALU(1)                 ; p_hi
    S_MOV_I             R67, 0, CTRL_ALU(1)                 ; mask_hi
    S_MOV_I             R84, 0, CTRL_WAIT(16, 6)            ; s = 0, 1

.spf_res_%2:
    S_IADD3_R           R85, %1, R84, RZ, CTRL_ALU(4)       ; ci = ti + s
    S_ISETP_U32_R       CMP_GE, P0, R85, R51, CTRL_YLD(13)  ; ci >= c_end?
    S_BRA               .spf_res_nxt_%2, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P0, R85, R68, CTRL_YLD(13)  ; ci < n_sel?
    S_BRA               .spf_res_loc_%2, PRED_NP0, CTRL_ALU(5)

    ; Selected far block: load top_idx[route_base + ci] & optional union_mask
    S_IADD3_R           R86, R71, R85, RZ, CTRL_ALU(1)
    S_MOV_C0            R76, 0x190, CTRL_ALU(1)             ; top_idx_va
    S_MOV_C0            R77, 0x194, CTRL_ALU(1)
    S_MOV_C0            R78, 0x1b0, CTRL_ALU(1)             ; union_mask_va
    S_MOV_C0            R79, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R87, 0x1ac, CTRL_ALU(6)             ; flags
    ; Check union_mask_va != 0 BEFORE adding offset R86!
    S_LOP3_R            R88, R78, R79, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R87, R87, 2, LOP3_AND, CTRL_ALU(4)  ; union_mask flag
    S_IMAD_WIDE_U32_I   R76, R86, 4, R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R86, 1, R78, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R87, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R88, 0, CTRL_ALU(1)
    S_MOV_I             R89, 1, CTRL_ALU(4)
    S_MOV_I             R87, 0xff, CTRL_ALU(2)              ; default mask = 0xFF
    S_SEL_I             R90, R89, 0, P1, CTRL_ALU(1)
    S_SEL_I             R91, R89, 0, P2, CTRL_ALU(4)
    S_LOP3_R            R90, R90, R91, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R90, 0, CTRL_YLD(13)
    S_LDG_E             R86, R76, 0, CTRL_WR(4, 1)          ; phys_c (i32, B4)
    S_LDG_E_U8          R87, R78, 0, CTRL_WR(4, 2), PRED_P1 ; mask_u8 (B4)
    S_SHF_R_U32_2R      R88, RZ, 28, R86, CTRL_WAIT(16, 4)  ; p_base = phys_c << 4
    S_ISETP_S32_I       CMP_GE, P1, R86, 0, CTRL_ALU(1)     ; phys_c >= 0
    S_ISETP_U32_R       CMP_LT, P2, R88, R70, CTRL_ALU(5)   ; p_base < max_end
    S_SEL_I             R90, R89, 0, P1, CTRL_ALU(1)
    S_SEL_I             R91, R89, 0, P2, CTRL_ALU(4)
    S_LOP3_R            R90, R90, R91, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R90, 0, CTRL_ALU(6)
    S_SEL_I             R86, R88, 0, P1, CTRL_ALU(1)
    S_SEL_I             R87, R87, 0, P1, CTRL_ALU(4)
    S_BRA               .spf_res_set_%2, PRED_PT, CTRL_ALU(5)

.spf_res_loc_%2:
    S_ISUB_R            R86, R85, R68, CTRL_ALU(4)          ; ci - n_sel
    S_IADD3_R           R86, R69, R86, RZ, CTRL_ALU(4)      ; local_start + (ci-n_sel)
    S_SHF_R_U32_2R      R86, RZ, 28, R86, CTRL_ALU(1)       ; << 4
    S_MOV_I             R87, 0xff, CTRL_ALU(6)

.spf_res_set_%2:
    S_ISETP_U32_I       CMP_EQ, P1, R84, 0, CTRL_ALU(6)
    S_SEL_R             R64, R86, R64, P1, CTRL_ALU(1)
    S_SEL_R             R65, R87, R65, P1, CTRL_ALU(1)
    S_SEL_R             R66, R66, R86, P1, CTRL_ALU(1)
    S_SEL_R             R67, R67, R87, P1, CTRL_ALU(4)

.spf_res_nxt_%2:
    S_IADD3_I           R84, R84, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R84, 2, CTRL_YLD(13)
    S_BRA               .spf_res_%2, PRED_P0, CTRL_ALU(5)

    ; Save {p_lo, mask_lo, p_hi, mask_hi} into ping/pong slot (tid == 0)
    S_LOP3_I            R84, %1, 2, LOP3_AND, CTRL_ALU(4)   ; ti & 2 (0 or 2)
    S_SHF_R_U32_2R      R84, RZ, 29, R84, CTRL_ALU(1)       ; 0 or 16
    S_ISETP_U32_I       CMP_EQ, P0, R53, 0, CTRL_YLD(13)
    S_STS_128           R84, DLS_FA_SMEM_TILE0, R64, CTRL_RD(5, 2), PRED_P0
    S_ISETP_U32_I       CMP_LT, P0, R55, 8, CTRL_WAIT_YLD(32, 13)
    S_BRA               .spf_w8_%2, PRED_NP0, CTRL_ALU(5)

    ; Warps 0..7: 6 distinct 64-bit KV pointer pairs -> 0 MIO addr WAR!
    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)            ; p_loc (0..15)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4) ; vec16 (0..15)
    S_IADD3_R           R86, R64, R84, RZ, CTRL_ALU(1)      ; pg_lo = p_lo + p_loc
    S_IADD3_R           R87, R66, R84, RZ, CTRL_ALU(1)      ; pg_hi = p_hi + p_loc
    S_SHF_R_U32_I       R88, R85, 2, CTRL_ALU(6)            ; grp (0..3)
    S_IMAD_I            R89, R56, 256, RZ, CTRL_ALU(1)
    S_IMAD_I            R90, R56, 16,  RZ, CTRL_ALU(4)
    S_IMAD_I            R89, R85, 16, R89, CTRL_ALU(1)      ; loc_q8
    S_IMAD_I            R90, R88, 4,  R90, CTRL_ALU(1)      ; loc_sc
    S_MOV_I             R91, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R65, 0,   CTRL_ALU(1)   ; mask_lo != 0
    S_ISETP_U32_R       CMP_LT, P2, R86, R70, CTRL_ALU(1)   ; pg_lo < max_end
    S_ISETP_U32_I       CMP_NE, P3, R67, 0,   CTRL_ALU(1)   ; mask_hi != 0
    S_ISETP_U32_R       CMP_LT, P4, R87, R70, CTRL_ALU(4)   ; pg_hi < max_end
    S_SEL_I             R84, R91, 0, P1, CTRL_ALU(1)
    S_SEL_I             R85, R91, 0, P2, CTRL_ALU(1)
    S_SEL_I             R68, R91, 0, P3, CTRL_ALU(1)
    S_SEL_I             R69, R91, 0, P4, CTRL_ALU(4)
    S_LOP3_R            R84, R84, R85, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R68, R68, R69, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R84, 0, CTRL_ALU(1)     ; valid_lo
    S_ISETP_U32_I       CMP_NE, P2, R68, 0, CTRL_ALU(1)     ; valid_hi

    S_MOV_C0            R76, 0x170, CTRL_ALU(1)             ; K_q8 (c_lo)
    S_MOV_C0            R77, 0x174, CTRL_ALU(1)
    S_MOV_C0            R78, 0x180, CTRL_ALU(1)             ; V_q8 (c_lo)
    S_MOV_C0            R79, 0x184, CTRL_ALU(1)
    S_MOV_C0            R80, 0x188, CTRL_ALU(1)             ; V_sc (c_lo)
    S_MOV_C0            R81, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R62, 0x170, CTRL_ALU(1)             ; K_q8 (c_hi)
    S_MOV_C0            R63, 0x174, CTRL_ALU(1)
    S_MOV_C0            R72, 0x180, CTRL_ALU(1)             ; V_q8 (c_hi)
    S_MOV_C0            R73, 0x184, CTRL_ALU(1)
    S_MOV_C0            R74, 0x188, CTRL_ALU(1)             ; V_sc (c_hi)
    S_MOV_C0            R75, 0x18c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R76, R86, 512, R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R86, 512, R78, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R80, R86, 32,  R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R87, 512, R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R72, R87, 512, R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R87, 32,  R74, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R76, R89, 1,   R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R89, 1,   R78, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R80, R90, 1,   R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R89, 1,   R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R72, R89, 1,   R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R90, 1,   R74, CTRL_ALU(1)
    %assign _zi 32
    %rep 16
        S_MOV_I         _zi, 0, CTRL_ALU(1)
        %assign _zi (_zi + 1)
    %endrep
    S_MOV_I             R82, 0, CTRL_ALU(1)
    S_MOV_I             R83, 0, CTRL_ALU(2)                 ; all ptrs/preds >> 12c!
    S_LDG_E_128_EF      R32, R76, 0, CTRL_WR(0, 1), PRED_P1 ; K0 (B0)
    S_LDG_E_128_EF      R36, R62, 0, CTRL_WR(0, 1), PRED_P2 ; K1 (B0)
    S_LDG_E_128_EF      R40, R78, 0, CTRL_WR(1, 1), PRED_P1 ; V0 (B1)
    S_LDG_E_128_EF      R44, R72, 0, CTRL_WR(1, 1), PRED_P2 ; V1 (B1)
    S_LDG_E             R82, R80, 0, CTRL_WR(1, 1), PRED_P1 ; Vsc0 (B1)
    S_LDG_E             R83, R74, 0, CTRL_WR(1, 2), PRED_P2 ; Vsc1 (B1)
    S_BRA               .spf_done_%2, PRED_PT, CTRL_ALU(5)

.spf_w8_%2:
    ; Warp 8: lanes 0..15 -> c_lo, lanes 16..31 -> c_hi
    S_ISETP_U32_I       CMP_LT, P1, R54, 16, CTRL_ALU(1)
    S_LOP3_I            R84, R54, 15, LOP3_AND, CTRL_ALU(5) ; lane & 15
    S_SEL_R             R85, R64, R66, P1, CTRL_ALU(1)      ; p_base
    S_SEL_R             R86, R65, R67, P1, CTRL_ALU(4)      ; mask
    S_IADD3_R           R85, R85, R84, RZ, CTRL_ALU(4)      ; p_glob
    S_ISETP_U32_I       CMP_NE, P1, R86, 0,   CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R85, R70, CTRL_ALU(1)
    S_MOV_I             R91, 1, CTRL_ALU(6)
    S_SEL_I             R87, R91, 0, P1, CTRL_ALU(1)
    S_SEL_I             R88, R91, 0, P2, CTRL_ALU(4)
    S_LOP3_R            R87, R87, R88, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R87, 0, CTRL_ALU(1)
    S_IMAD_I            R89, R56, 16, RZ, CTRL_ALU(1)       ; kh * 16
    S_MOV_C0            R76, 0x178, CTRL_ALU(1)             ; kv_k_sc_va
    S_MOV_C0            R77, 0x17c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R76, R85, 32, R76, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R76, R89, 1,  R76, CTRL_ALU(1)
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_ALU(6)
    S_LDG_E_128         R32, R76, 0, CTRL_WR(0, 2), PRED_P1

.spf_done_%2:
%endmacro

; 64-dim (8x k8) QK^T group accumulate via double-buffered LDS.128 ping-pong
%macro DLS_FA_QK_GROUP_64 5
    %assign _qi 0
    %rep 8
        S_MOV_I         (%1+_qi), 0, CTRL_ALU(1)
        %assign _qi (_qi + 1)
    %endrep
    S_MOV_I             R88, 0, CTRL_ALU(6)
    S_SHF_R_U32_2R      R89, RZ, 28, R86, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, %4,  CTRL_ALU(4)
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)
    S_LDS_128           R60, R89, %2, CTRL_WR(0, 1)
    S_LDS_128           R64, R90, %3, CTRL_WR(0, 2)
.%5_lp:
    S_IADD3_I           R91, R88, 1, RZ, CTRL_WAIT(1, 4)
    S_LOP3_R            R89, R91, R86, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R90, R91, %4,  LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R89, RZ, 28, R89, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(4)
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)
    S_LDS_128           R68, R89, %2, CTRL_WR(1, 1)
    S_LDS_128           R72, R90, %3, CTRL_WR(1, 2)
    DLS_HMMA_RC4        %1, R60, R64, CTRL_ALU(2), CTRL_ALU(2)
    DLS_HMMA_RC4        %1, R62, R66, CTRL_ALU(2), CTRL_ALU(2)
    S_IADD3_I           R88, R88, 2, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R88, 8, CTRL_WAIT(2, 4)
    S_LOP3_R            R89, R88, R86, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R90, R88, %4,  LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R89, RZ, 28, R89, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(4)
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)
    S_LDS_128           R60, R89, %2, CTRL_WR(0, 1), PRED_P0
    S_LDS_128           R64, R90, %3, CTRL_WR(0, 2), PRED_P0
    DLS_HMMA_RC4        %1, R68, R72, CTRL_ALU(2), CTRL_ALU(2)
    DLS_HMMA_RC4        %1, R70, R74, CTRL_ALU(2), CTRL_ALU(2)
    S_BRA               .%5_lp, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 1)
%endmacro

align 256
k_dlsa_sparse_attn_q8_sm70:
    ; --- Phase 0: IDs, Parameters & Drop-In Balanced Split-K Partition ---
    S_S2R               R53, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..383)
    S_S2R               R56, SR_CTAID_X, CTRL_WR(1, 1)      ; kh (0..1)
    S_S2R               R84, SR_CTAID_Y, CTRL_WR(2, 1)      ; split_id
    S_S2R               R54, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)
    S_S2R               R83, SR_CTAID_Z, CTRL_WR(5, 1)      ; tok_z (exact mode)

    S_MOV_C0            R86, 0x1a0, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R87, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R52, 0x1b8, CTRL_ALU(1)             ; start_pos_imm
    S_MOV_C0            R85, 0x1bc, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R88, 0x1a8, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R82, 0x1ac, CTRL_ALU(6)             ; flags

    S_LOP3_R            R89, R86, R87, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R88, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R89, 0, CTRL_YLD(12)
    S_LDG_E             R52, R86, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E             R85, R86, 16, CTRL_WR(4, 2), PRED_P0
    S_SEL_I             R88, R88, 32, P1, CTRL_WAIT(47, 6)  ; wait B0..B3,B5

    S_SHF_R_U32_I       R55, R53, 5, CTRL_ALU(1)            ; warp_id (0..11)
    S_ISETP_U32_I       CMP_EQ, P0, R85, 0, CTRL_WAIT_YLD(16, 13) ; wait B4
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R85, 8, CTRL_ALU(6)
    S_SEL_I             R85, R85, 8, P0, CTRL_ALU(4)        ; clamp B <= 8

    ; Check tok_z bounds: exact_per_tok iff (flags & 3) == 1
    S_LOP3_I            R89, R82, 3, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R89, 1, CTRL_ALU(6)
    S_SEL_I             R90, R85, 1, P1, CTRL_ALU(4)        ; B_z
    S_ISETP_U32_R       CMP_GE, P0, R83, R90, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; chunk_dense = max(16, ceil((start_pos + B) / split_k)) -- matches red kernel!
    S_IADD3_R           R89, R52, R85, RZ, CTRL_ALU(4)      ; max_end = sp + B
    S_IADD3_R           R60, R89, R88, RZ, CTRL_ALU(4)
    S_IADD3_I           R60, R60, -1,  RZ, CTRL_ALU(4)
    DLS_FLOOR_DIV_U32   R90, R60, R88, R61, R62, R63        ; ceil(max_end / sk)
    S_ISETP_U32_I       CMP_GE, P0, R90, 16, CTRL_ALU(6)
    S_SEL_I             R90, R90, 16, P0, CTRL_ALU(6)       ; chunk_dense >= 16

    S_IMAD_R            R67, R84, R90, RZ, CTRL_ALU(6)      ; p_start_dense
    S_ISETP_U32_R       CMP_GE, P0, R67, R89, CTRL_YLD(13)  ; untouched by red -> exit!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Save meta0 = {B=R85, split_k=R88, split_id=R84, p_start_dense=R67} at 0xFAC0
    S_MOV_R             R60, R85, CTRL_ALU(1)
    S_MOV_R             R61, R88, CTRL_ALU(1)
    S_MOV_R             R62, R84, CTRL_ALU(1)
    S_MOV_R             R63, R67, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R53, 0, CTRL_YLD(12)
    S_STS_128           RZ, DLS_FA_SMEM_META0, R60, CTRL_RD(5, 2), PRED_P0

    ; n_work_splits = ceil((start_pos + 1) / chunk_dense) (guaranteed read by all t!)
    S_IADD3_R           R60, R52, R90, RZ, CTRL_WAIT(32, 4) ; sp + 1 + chunk_dense - 1
    DLS_FLOOR_DIV_U32   R72, R60, R90, R61, R62, R63        ; n_work_splits (>= 1)

    ; Resolve top_stride (0->256), route_idx, route_base, n_sel
    S_MOV_C0            R73, 0x1c8, CTRL_ALU(1)             ; top_stride
    S_MOV_C0            R74, 0x1c0, CTRL_ALU(1)             ; local_window
    S_MOV_C0            R75, 0x1c4, CTRL_ALU(1)             ; n_sel_imm
    S_MOV_C0            R76, 0x190, CTRL_ALU(1)             ; top_idx_va
    S_MOV_C0            R77, 0x194, CTRL_ALU(1)
    S_MOV_C0            R78, 0x198, CTRL_ALU(1)             ; n_far_va
    S_MOV_C0            R79, 0x19c, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R73, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R74, 0, CTRL_ALU(5)
    S_SEL_I             R73, R73, 256,  P2, CTRL_ALU(1)     ; top_stride
    S_SEL_I             R74, R74, 1024, P3, CTRL_ALU(1)     ; local_window
    ; route = exact_per_tok ? (kh * B + tok_z) : kh (P1 still holds exact_per_tok!)
    S_IMAD_R            R60, R56, R85, R83, CTRL_ALU(6)
    S_SEL_R             R60, R60, R56, P1, CTRL_ALU(6)      ; route_idx
    S_IMAD_R            R63, R60, R73, RZ, CTRL_ALU(1)      ; route_base = route*top_stride
    S_LOP3_R            R61, R76, R77, LOP3_OR, CTRL_ALU(1) ; has top_idx_va
    S_LOP3_R            R62, R78, R79, LOP3_OR, CTRL_ALU(4) ; has n_far_va
    S_IMAD_WIDE_U32_I   R78, R60, 4, R78, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R61, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R62, 0, CTRL_YLD(12)
    S_LDG_E             R75, R78, 0, CTRL_WR(4, 2), PRED_P3 ; n_sel = n_far_va[route]
    S_SEL_I             R60, R75, 0, P2, CTRL_WAIT(16, 4)   ; 0 if top_idx_va == 0
    S_ISETP_U32_R       CMP_LE, P2, R60, R73, CTRL_ALU(6)
    S_SEL_R             R60, R60, R73, P2, CTRL_ALU(1)      ; clamp n_sel <= top_stride

    ; local_start_chunk = (sp >= lw) ? ((sp - lw) >> 4) : 0
    S_ISETP_U32_R       CMP_GE, P2, R52, R74, CTRL_ALU(1)
    S_ISUB_R            R61, R52, R74, CTRL_ALU(4)
    S_SHF_R_U32_I       R61, R61, 4, CTRL_ALU(4)
    S_SEL_I             R61, R61, 0, P2, CTRL_ALU(1)        ; local_start_chunk
    S_MOV_R             R62, R89, CTRL_ALU(1)               ; max_end
    S_ISETP_U32_I       CMP_EQ, P0, R53, 0, CTRL_YLD(12)
    ; Save meta1 = {n_sel=R60, local_start=R61, max_end=R62, route_base=R63} at 0xFAD0
    S_STS_128           RZ, DLS_FA_SMEM_META1, R60, CTRL_RD(5, 2), PRED_P0

    ; total_chunks = n_sel + ((max_end - 1) >> 4) - local_start_chunk + 1
    S_IADD3_I           R74, R89, -1, RZ, CTRL_ALU(4)
    S_SHF_R_U32_I       R74, R74, 4, CTRL_ALU(4)            ; last_chunk
    S_ISUB_R            R74, R74, R61, CTRL_ALU(4)
    S_IADD3_I           R74, R74, 1, RZ, CTRL_ALU(4)        ; n_local_chunks (>= 1)
    S_IADD3_R           R74, R60, R74, RZ, CTRL_WAIT(32, 4) ; total_chunks

    ; Balanced block partition of total_chunks over 0 .. n_work_splits - 1:
    ;   q = floor(total / nw), rem = total - q * nw
    DLS_FLOOR_DIV_U32   R75, R74, R72, R61, R62, R63        ; q
    S_IMAD_R            R76, R75, R72, RZ, CTRL_ALU(6)
    S_ISUB_R            R76, R74, R76, CTRL_ALU(4)          ; rem
    S_ISETP_U32_R       CMP_LT, P1, R84, R76, CTRL_ALU(1)   ; split_id < rem
    S_ISETP_U32_R       CMP_LT, P2, R84, R72, CTRL_ALU(5)   ; split_id < n_work_splits
    S_SEL_R             R77, R84, R76, P1, CTRL_ALU(6)      ; min(split_id, rem)
    S_IMAD_R            R50, R84, R75, R77, CTRL_ALU(1)     ; c_start
    S_IADD3_I           R78, R75, 1, RZ, CTRL_ALU(4)        ; q + 1
    S_SEL_R             R78, R78, R75, P1, CTRL_ALU(4)      ; c_cnt
    S_IADD3_R           R51, R50, R78, RZ, CTRL_ALU(4)      ; c_end
    S_SEL_R             R50, R50, R74, P2, CTRL_ALU(1)      ; if >= nw: empty!
    S_SEL_R             R51, R51, R74, P2, CTRL_ALU(6)

    ; Zero O[0..31], init softmax state (so empty split emits exact {NEG_BIG, 0, O=0}!)
    %assign _oi 0
    %rep 32
        S_MOV_I         _oi, DLS_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R48, DLS_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R49, DLS_F32_ZERO,    CTRL_ALU(1)
    S_MOV_I             R58, DLS_F16X2_8,     CTRL_ALU(1)
    S_MOV_I             R59, DLS_F16X2_NEG_9, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)                         ; meta0 & meta1 visible!

    ; Empty split (total_chunks < n_work_splits or boundary split): skip Q & KV, write identity!
    S_ISETP_U32_R       CMP_GE, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .dlsa_ep, PRED_P0, CTRL_ALU(5)

    ; --- Cooperative Q_f32 -> clamped Q_f16 Load into SMEM 0x0000..0x5FFF ---
    S_SHF_R_U32_I       R86, R55, 1, CTRL_ALU(1)            ; qh_loc (0..5)
    S_LOP3_I            R87, R55, 1, LOP3_AND, CTRL_ALU(6)  ; dh (0..1)
    S_IMAD_I            R88, R56, 6, R86, CTRL_ALU(1)       ; qh (0..11)
    S_IMAD_I            R87, R87, 4, RZ,  CTRL_ALU(1)       ; t_base (0 or 4)
    S_MOV_I             R72, DLS_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R73, DLS_F32_F16_MIN, CTRL_ALU(1)
    S_MOV_I             R84, 0, CTRL_ALU(6)                 ; k = 0..3

.dlsa_qlp:
    S_ISETP_U32_I       CMP_GE, P0, R84, 4, CTRL_YLD(13)
    S_BRA               .dlsa_qdone, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R89, R87, R84, RZ, CTRL_ALU(4)      ; t (0..7)
    S_ISETP_U32_R       CMP_LT, P0, R89, R85, CTRL_ALU(1)
    S_MOV_I             R68, 0, CTRL_ALU(1)
    S_MOV_I             R69, 0, CTRL_ALU(1)
    S_MOV_I             R70, 0, CTRL_ALU(1)
    S_MOV_I             R71, 0, CTRL_YLD(10)
    S_BRA               .dlsa_qst, PRED_NP0, CTRL_ALU(5)

    S_IMAD_I            R90, R89, 3072, RZ, CTRL_ALU(4)
    S_IMAD_I            R90, R88, 256, R90, CTRL_ALU(4)
    S_IMAD_I            R90, R54, 8,   R90, CTRL_ALU(1)
    S_MOV_C0            R76, 0x168, CTRL_ALU(1)
    S_MOV_C0            R77, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R90, 4, R76, CTRL_ALU(6)
    S_LDG_E_128         R60, R76, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R64, R76, 16, CTRL_WR(4, 2)
    S_NOP               CTRL_WAIT(1, 1)
    DLS_CLAMP_PACK4_F16 R60, R61, R62, R63, R68, R69, R72, R73
    S_NOP               CTRL_WAIT(16, 1)
    DLS_CLAMP_PACK4_F16 R64, R65, R66, R67, R70, R71, R72, R73

.dlsa_qst:
    S_IMAD_I            R90, R86, 8, R89, CTRL_ALU(1)
    S_LOP3_R            R91, R54, R89, LOP3_XOR, CTRL_ALU(6)
    S_SHF_R_U32_2R      R90, RZ, 23, R90, CTRL_ALU(1)
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(4)
    S_IADD3_R           R90, R90, R91, RZ, CTRL_ALU(6)
    S_STS_128           R90, DLS_FA_SMEM_Q, R68, CTRL_RD(5, 2)
    S_IADD3_I           R84, R84, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .dlsa_qlp, PRED_PT, CTRL_ALU(5)

.dlsa_qdone:
    ; Issue Tile-0 sparse KV prefetch BEFORE Q_f16 BAR.SYNC!
    DLS_ISSUE_SPARSE_PREFETCH R50, t0
    S_BAR_SYNC          CTRL_ALU(6)                         ; Q_f16 & tile0 visible!

    ; ========================================================================
    ; MAIN INNER SPARSE KV TILE LOOP (2 x 16-tok chunks = Bc=32, <= 680 slots!)
    ; ========================================================================
.dlsa_tilelp:
    ; --- Phase 1: Cooperative 1x Zero-Rounding INT8->FP16 Unpack (0 SHFL!) ---
    S_ISETP_U32_I       CMP_LT, P0, R55, 8, CTRL_YLD(13)
    S_BRA               .dlsa_upk_w8, PRED_NP0, CTRL_ALU(5)

    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)            ; p_loc (0..15)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4) ; vec16 (0..15)
    S_SHF_R_U32_2R      R86, RZ, 23, R84, CTRL_ALU(1)       ; p_loc * 512
    S_SHF_R_U32_2R      R87, RZ, 31, R85, CTRL_ALU(1)       ; c16_0 = vec16 * 2
    S_LOP3_I            R88, R84, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R89, R84, 1, CTRL_ALU(4)
    S_LOP3_I            R89, R89, 4, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R90, R87, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R91, R87, 4, CTRL_ALU(4)
    S_LOP3_R            R89, R88, R89, LOP3_OR, CTRL_ALU(1) ; s_k
    S_LOP3_I            R90, R90, 1, LOP3_AND, CTRL_ALU(4)  ; sb_v0

    S_LOP3_R            R84, R87, R90, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R84, R84, R89, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R84, RZ, 28, R84, CTRL_ALU(4)
    S_IADD3_R           R84, R86, R84, RZ, CTRL_ALU(4)      ; k_st0
    S_LOP3_I            R85, R84, 16, LOP3_XOR, CTRL_ALU(1) ; k_st1

    S_LOP3_R            R91, R87, R91, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R91, R91, R88, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 29, R90, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R90, RZ, CTRL_ALU(4)      ; v_st0
    S_LOP3_I            R87, R86, 8,  LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R88, R86, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R89, R86, 24, LOP3_XOR, CTRL_ALU(1)

    ; Unpack BOTH K0 and K1 via 2-iter loop into R60..R67 (keeps R72..R75 live on B1!)
    S_ISETP_U32_I       CMP_EQ, P5, RZ, 0, CTRL_WAIT(1, 6)  ; P5 = true (half 0), wait B0!
.dlsa_kupk_lp:
    DLS_UNPACK16_S8_TO_H2 R32, R60, R58, R59, 0, 5
    S_STS_128           R84, DLS_FA_SMEM_K, R60, CTRL_RD(5, 4)
    S_STS_128           R85, DLS_FA_SMEM_K, R64, CTRL_RD(5, 2)
    S_BRA               .dlsa_kupk_done, PRED_NP5, CTRL_ALU(5)
    S_MOV_R             R32, R36, CTRL_WAIT(32, 1)          ; drain B5 before half 1
    S_MOV_R             R33, R37, CTRL_ALU(1)
    S_MOV_R             R34, R38, CTRL_ALU(1)
    S_MOV_R             R35, R39, CTRL_ALU(1)
    S_IADD3_I           R84, R84, 0x2000, RZ, CTRL_ALU(1)
    S_IADD3_I           R85, R85, 0x2000, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_YLD(12)     ; P5 = false (half 1)
    S_BRA               .dlsa_kupk_lp, PRED_PT, CTRL_ALU(5)
.dlsa_kupk_done:

    ; Wait B1 (drains R78:79, R80:81, R72:73, R74:75!) & scale/clamp V_sc*128
    S_MOV_I             R90, DLS_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R91, DLS_F32_F16_MIN, CTRL_WAIT(2, 1)
    S_FMUL_I            R82, R82, DLS_F32_128, CTRL_ALU(1)
    S_FMUL_I            R83, R83, DLS_F32_128, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P1, R82, R82, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, R83, R83, CTRL_ALU(1)
    S_FMIN_R            R82, R82, R90, CTRL_ALU(1)
    S_FMIN_R            R83, R83, R90, CTRL_ALU(6)
    S_FMAX_R            R82, R82, R91, CTRL_ALU(1)
    S_FMAX_R            R83, R83, R91, CTRL_ALU(6)
    S_FSEL_R            R82, R82, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            R83, R83, RZ, P2, CTRL_ALU(6)
    S_F2F_F16_F32       R82, R82, CTRL_WR(2, 1)
    S_F2F_F16_F32       R83, R83, CTRL_WR(3, 4)
    S_PRMT_I            R82, R82, 0x1010, RZ, CTRL_WAIT(4, 1)
    S_PRMT_I            R83, R83, 0x1010, RZ, CTRL_WAIT(8, 1)

    ; Non-FTZ HMUL2 via 2-iter loop (HADD2->HMUL2 = 9c, HMUL2->STS.64 >= 9c!)
    S_ISETP_U32_I       CMP_EQ, P5, RZ, 0, CTRL_WAIT(32, 6) ; P5 = true (half 0), drain B5!
.dlsa_vupk_lp:
    DLS_UNPACK16_S8_TO_H2 R40, R60, R58, R59, 0, 2
    %assign _vi 0
    %rep 8
        %if _vi < 7
            S_HMUL2_R   (R60+_vi), (R60+_vi), R82, (CTRL_ALU(1) | CTRL_REUSE_B)
        %else
            S_HMUL2_R   (R60+_vi), (R60+_vi), R82, CTRL_ALU(6)
        %endif
        %assign _vi (_vi + 1)
    %endrep
    S_STS_64            R86, DLS_FA_SMEM_V, R60, CTRL_RD(5, 1)
    S_STS_64            R87, DLS_FA_SMEM_V, R62, CTRL_RD(5, 1)
    S_STS_64            R88, DLS_FA_SMEM_V, R64, CTRL_RD(5, 1)
    S_STS_64            R89, DLS_FA_SMEM_V, R66, CTRL_RD(5, 2)
    S_BRA               .dlsa_kv_ready, PRED_NP5, CTRL_ALU(5)
    S_MOV_R             R40, R44, CTRL_WAIT(32, 1)
    S_MOV_R             R41, R45, CTRL_ALU(1)
    S_MOV_R             R42, R46, CTRL_ALU(1)
    S_MOV_R             R43, R47, CTRL_ALU(1)
    S_MOV_R             R82, R83, CTRL_ALU(1)
    S_IADD3_I           R86, R86, 0x2000, RZ, CTRL_ALU(1)
    S_IADD3_I           R87, R87, 0x2000, RZ, CTRL_ALU(1)
    S_IADD3_I           R88, R88, 0x2000, RZ, CTRL_ALU(1)
    S_IADD3_I           R89, R89, 0x2000, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_YLD(12)     ; P5 = false (half 1)
    S_BRA               .dlsa_vupk_lp, PRED_PT, CTRL_ALU(5)

.dlsa_upk_w8:
    S_ISETP_U32_I       CMP_EQ, P0, R55, 8, CTRL_YLD(13)
    S_BRA               .dlsa_kv_ready, PRED_NP0, CTRL_ALU(5)
    S_SHF_R_U32_2R      R84, RZ, 30, R54, CTRL_WAIT(1, 6)
    S_STS               R84, (DLS_FA_SMEM_KSC + 0x000), R32, CTRL_RD(5, 1)
    S_STS               R84, (DLS_FA_SMEM_KSC + 0x080), R33, CTRL_RD(5, 1)
    S_STS               R84, (DLS_FA_SMEM_KSC + 0x100), R34, CTRL_RD(5, 1)
    S_STS               R84, (DLS_FA_SMEM_KSC + 0x180), R35, CTRL_RD(5, 2)

.dlsa_kv_ready:
    S_NOP               CTRL_WAIT(35, 1)
    S_BAR_SYNC          CTRL_ALU(6)                         ; BAR #1

    ; --- Phase 2: QK^T via HMMA.884.F32.F32.RC (ZERO SHFL!) ---
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R86, R54, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R89, R54, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R90, R55, 1, CTRL_ALU(1)
    S_LOP3_I            R91, R55, 1, LOP3_AND, CTRL_ALU(3)
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R86, R89, 4, R86, CTRL_ALU(6)
    S_IMAD_I            R84, R90, 8, R86, CTRL_ALU(1)
    S_IMAD_I            R85, R88, 8, R86, CTRL_ALU(6)
    S_SHF_R_U32_2R      R84, RZ, 23, R84, CTRL_ALU(1)
    S_SHF_R_U32_2R      R89, RZ, 24, R91, CTRL_ALU(1)
    S_LOP3_I            R87, R85, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R90, R85, 1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R85, RZ, 23, R85, CTRL_ALU(3)
    S_LOP3_I            R90, R90, 4, LOP3_AND, CTRL_ALU(1)
    S_IADD3_R           R84, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R85, R85, R89, RZ, CTRL_ALU(2)
    S_LOP3_R            R87, R87, R90, LOP3_OR, CTRL_ALU(4)

    ; 2-group (g=0, 1) looped QK^T + FP32 K_sc*8 scaling (saves L0I$ slots, hides 24c HMMA!)
    S_ISETP_U32_I       CMP_EQ, P5, RZ, 0, CTRL_ALU(6)      ; P5 = true (g=0)
.dlsa_qk_glp:
    DLS_FA_QK_GROUP_64  R40, DLS_FA_SMEM_Q, DLS_FA_SMEM_K, R87, dls_g

    ; Load FP32 K_sc for this group (27c+ hides >=24c HMMA latency; preserves R84..R87!)
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R89, R54, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R91, R55, 1, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R88, R88, 8, R89, CTRL_ALU(1)
    S_SEL_I             R90, RZ, 128, P5, CTRL_ALU(5)       ; 0 for g=0, 128 for g=1
    S_SHF_R_U32_2R      R88, RZ, 30, R88, CTRL_ALU(1)
    S_SHF_R_U32_2R      R91, RZ, 24, R91, CTRL_ALU(4)
    S_IADD3_R           R88, R88, R91, R90, CTRL_ALU(6)
    S_LDS_64            R64, R88, (DLS_FA_SMEM_KSC + 0x00), CTRL_WR(1, 1)
    S_LDS_64            R66, R88, (DLS_FA_SMEM_KSC + 0x10), CTRL_WR(1, 2)

    S_FMUL_I            R69, R64, DLS_F32_8, CTRL_WAIT(2, 1) ; ODD
    S_FMUL_I            R68, R65, DLS_F32_8, CTRL_ALU(1)     ; EVEN
    S_FMUL_I            R71, R66, DLS_F32_8, CTRL_ALU(1)     ; ODD
    S_FMUL_I            R70, R67, DLS_F32_8, CTRL_ALU(4)     ; EVEN
    S_BRA               .dlsa_qk_g1, PRED_NP5, CTRL_ALU(5)

    S_FMUL_R            R32, R40, R69, CTRL_ALU(1)
    S_FMUL_R            R33, R41, R68, CTRL_ALU(1)
    S_FMUL_R            R34, R42, R69, CTRL_ALU(1)
    S_FMUL_R            R35, R43, R68, CTRL_ALU(1)
    S_FMUL_R            R36, R44, R71, CTRL_ALU(1)
    S_FMUL_R            R37, R45, R70, CTRL_ALU(1)
    S_FMUL_R            R38, R46, R71, CTRL_ALU(1)
    S_FMUL_R            R39, R47, R70, CTRL_ALU(1)
    S_IADD3_I           R84, R84, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R85, R85, 128, RZ, CTRL_ALU(1)
    S_LOP3_I            R87, R87, 1, LOP3_XOR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_ALU(4)      ; P5 = false (g=1)
    S_BRA               .dlsa_qk_glp, PRED_PT, CTRL_ALU(5)

.dlsa_qk_g1:
    S_FFMA_R            R32, R40, R69, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R41, R68, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R42, R69, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R43, R68, R35, CTRL_ALU(1)
    S_FFMA_R            R36, R44, R71, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R45, R70, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R46, R71, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R47, R70, R39, CTRL_ALU(4)

    ; --- Phase 3: Cross-dh Reduction + Per-Chunk Causal & Union-Mask Softmax ---
    S_SHF_R_U32_I       R84, R54, 4, CTRL_ALU(1)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R86, R55, 1, CTRL_ALU(1)
    S_LOP3_I            R87, R54, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R89, R54, 2, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_NE, P1, R84, R85, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_EQ, P2, R84, R85, CTRL_ALU(1)
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R89, R89, 1, CTRL_ALU(5)
    S_IMAD_I            R90, R84, 4, R87, CTRL_ALU(1)
    S_IMAD_I            R88, R88, 4, R89, CTRL_ALU(4)
    S_IMAD_I            R90, R86, 8, R90, CTRL_ALU(1)
    S_SHF_R_U32_2R      R87, RZ, 31, R87, CTRL_ALU(4)
    S_LOP3_R            R88, R88, R87, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 25, R90, CTRL_ALU(4)
    S_SHF_R_U32_2R      R88, RZ, 29, R88, CTRL_ALU(4)
    S_IADD3_R           R90, R90, R88, RZ, CTRL_ALU(4)
    S_LOP3_I            R91, R90, 16, LOP3_XOR, CTRL_ALU(6)

    S_STS_64            R90, (DLS_FA_SMEM_S + 0x000), R32, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R90, (DLS_FA_SMEM_S + 0x100), R34, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (DLS_FA_SMEM_S + 0x000), R36, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (DLS_FA_SMEM_S + 0x100), R38, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; BAR #2

    S_LDS_64            R40, R90, (DLS_FA_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R42, R90, (DLS_FA_SMEM_S + 0x100), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R44, R91, (DLS_FA_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R46, R91, (DLS_FA_SMEM_S + 0x100), CTRL_WR(0, 2), PRED_P2
    S_FADD_R            R32, R32, R40, CTRL_WAIT(1, 1), PRED_P2
    S_FADD_R            R33, R33, R41, CTRL_ALU(1), PRED_P2
    S_FADD_R            R34, R34, R42, CTRL_ALU(1), PRED_P2
    S_FADD_R            R35, R35, R43, CTRL_ALU(1), PRED_P2
    S_FADD_R            R36, R36, R44, CTRL_ALU(1), PRED_P2
    S_FADD_R            R37, R37, R45, CTRL_ALU(1), PRED_P2
    S_FADD_R            R38, R38, R46, CTRL_ALU(1), PRED_P2
    S_FADD_R            R39, R39, R47, CTRL_ALU(6), PRED_P2

    S_SHFL_BFLY         R40, R34, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R41, R35, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R42, R38, 16, CTRL_WR(2, 1)
    S_SHFL_BFLY         R43, R39, 16, CTRL_WR(3, 2)
    S_FSEL_R            R60, R32, R40, P2, CTRL_WAIT(1, 1)
    S_FSEL_R            R61, R33, R41, P2, CTRL_WAIT(2, 1)
    S_FSEL_R            R62, R36, R42, P2, CTRL_WAIT(4, 1)
    S_FSEL_R            R63, R37, R43, P2, CTRL_WAIT(8, 1)

    ; my_row (R87) = dh*4 + (is_owner ? 0 : 2) + (lane & 1)
    S_SEL_I             R87, RZ, 2, P2, CTRL_ALU(1)
    S_LOP3_I            R88, R54, 1, LOP3_AND, CTRL_ALU(1)
    ; Broadcast-load current tile's {p_lo=R64, mask_lo=R65, p_hi=R66, mask_hi=R67}
    ; Use R68 (untouched until after wait B4!) as LDS addr -> 0 MIO addr WAR!
    S_LOP3_I            R68, R50, 2, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      R68, RZ, 29, R68, CTRL_ALU(1)       ; 0 or 16
    S_IADD3_R           R87, R87, R88, RZ, CTRL_ALU(6)
    S_LDS_128           R64, R68, DLS_FA_SMEM_TILE0, CTRL_WR(4, 1)
    S_IMAD_I            R87, R85, 4, R87, CTRL_ALU(1)       ; my_row (0..7)

    ; qp (0..1 -> c_lo, 2..3 -> c_hi); EVERY lane's 4 cols live in ONE chunk!
    S_SHF_R_U32_I       R89, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R90, R54, 2, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R91, 1, CTRL_ALU(3)
    S_LOP3_I            R89, R89, 3, LOP3_AND, CTRL_ALU(4)  ; qp (0..3)
    S_ISETP_U32_I       CMP_LT, P1, R89, 2, CTRL_ALU(1)     ; c_lo?
    S_SHF_L_U32_R       R91, R91, R87, RZ, CTRL_ALU(1)      ; 1 << my_row
    S_IMAD_I            R90, R89, 8, R90, CTRL_WAIT(16, 4)  ; c0 (0..30, kept for P_f16!)
    S_SEL_R             R68, R64, R66, P1, CTRL_ALU(1)      ; my_p_base (0 if masked)
    S_SEL_R             R69, R65, R67, P1, CTRL_ALU(4)      ; my_mask
    S_LOP3_R            R69, R69, R91, LOP3_AND, CTRL_ALU(1)
    S_IADD3_R           R88, R52, R87, RZ, CTRL_ALU(4)
    S_IADD3_I           R88, R88, 1, RZ, CTRL_ALU(1)        ; start_pos + my_row + 1
    S_ISETP_U32_I       CMP_NE, P1, R69, 0, CTRL_ALU(1)     ; chunk active for row?
    S_LOP3_I            R69, R90, 15, LOP3_AND, CTRL_ALU(5) ; loc_c0 = c0 & 15
    S_SEL_I             R88, R88, 0, P1, CTRL_ALU(1)        ; end_pos (0 -> all masked!)
    S_IADD3_R           R64, R68, R69, RZ, CTRL_ALU(4)      ; p0
    S_IADD3_I           R65, R64, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R66, R64, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R67, R64, 5, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R64, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R65, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R66, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R67, R88, CTRL_ALU(1)
    S_MOV_I             R68, DLS_F32_NEG_INF, CTRL_YLD(11)
    S_FSEL_R            R60, R60, R68, P1, CTRL_ALU(1)
    S_FSEL_R            R61, R61, R68, P2, CTRL_ALU(1)
    S_FSEL_R            R62, R62, R68, P3, CTRL_ALU(1)
    S_FSEL_R            R63, R63, R68, P4, CTRL_ALU(6)

    ; Row max across 8 lanes (SHFL.BFLY ^2, ^4, ^8)
    S_FMAX_R            R64, R60, R61, CTRL_ALU(1)
    S_FMAX_R            R65, R62, R63, CTRL_ALU(6)
    S_FMAX_R            R64, R64, R65, CTRL_ALU(6)
    S_SHFL_BFLY         R65, R64, 2, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R65, R64, 4, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R65, R64, 8, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 8)      ; m_tile

    S_FSETP_R           CMP_GT, P0, R64, R48, CTRL_ALU(1)
    S_FSUB_R            R65, R48, R64, CTRL_ALU(1)
    S_MOV_I             R66, DLS_F32_NEG_150, CTRL_ALU(1)
    S_MOV_I             R67, DLS_F32_ONE,     CTRL_ALU(2)
    S_FMUL_I            R65, R65, DLS_F32_LOG2E, CTRL_ALU(8)
    S_FMAX_R            R65, R65, R66, CTRL_ALU(8)
    S_MUFU              MUFU_EX2, R65, R65, CTRL_WR(4, 2)
    S_FSEL_R            R48, R64, R48, P0, CTRL_ALU(8)

    S_FSUB_R            R60, R60, R48, CTRL_ALU(1)
    S_FSUB_R            R61, R61, R48, CTRL_ALU(1)
    S_FSUB_R            R62, R62, R48, CTRL_ALU(1)
    S_FSUB_R            R63, R63, R48, CTRL_ALU(4)
    S_FMUL_I            R60, R60, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R61, R61, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R62, R62, DLS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R63, R63, DLS_F32_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R60, R60, R66, CTRL_ALU(1)
    S_FMAX_R            R61, R61, R66, CTRL_ALU(1)
    S_FMAX_R            R62, R62, R66, CTRL_ALU(1)
    S_FMAX_R            R63, R63, R66, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R60, R60, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R61, R61, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R62, R62, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R63, R63, CTRL_WR(3, 1)

    S_FSEL_R            R68, R65, R67, P0, CTRL_WAIT(16, 1)
    S_LOP3_I            R91, R54, 14, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R88, R86, 8, R87, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P1, R91, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R84, RZ, 30, R88, CTRL_ALU(1)
    S_SHF_R_U32_I       R64, R87, 1, CTRL_ALU(1)
    S_LOP3_I            R65, R87, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R66, R90, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R67, R90, 1, CTRL_ALU(1)
    S_LOP3_I            R64, R64, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R65, RZ, 30, R65, CTRL_ALU(2)
    S_LOP3_I            R67, R67, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R88, RZ, 26, R88, CTRL_ALU(2)
    S_LOP3_R            R64, R64, R65, LOP3_XOR, CTRL_ALU(4)
    S_STS               R84, DLS_FA_SMEM_CORR, R68, CTRL_RD(5, 1), PRED_P1

    S_LOP3_R            R66, R66, R64, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R66, RZ, 29, R66, CTRL_ALU(1)
    S_SHF_R_U32_2R      R67, RZ, 30, R67, CTRL_ALU(4)
    S_IADD3_R           R88, R88, R66, RZ, CTRL_ALU(4)
    S_IADD3_R           R88, R88, R67, RZ, CTRL_ALU(4)
    S_LOP3_I            R89, R88, 8, LOP3_XOR, CTRL_ALU(1)

    S_FADD_R            R64, R60, R61, CTRL_WAIT(3, 1)
    S_FADD_R            R65, R62, R63, CTRL_WAIT(12, 4)
    S_FADD_R            R69, R64, R65, CTRL_ALU(4)
    S_FFMA_R            R49, R49, R68, R69, CTRL_ALU(1)

    S_F2F_F16_F32       R60, R60, CTRL_WR(0, 1)
    S_F2F_F16_F32       R61, R61, CTRL_WR(1, 1)
    S_F2F_F16_F32       R62, R62, CTRL_WR(2, 1)
    S_F2F_F16_F32       R63, R63, CTRL_WR(3, 4)
    S_PRMT_I            R60, R60, 0x5410, R61, CTRL_WAIT(3, 1)
    S_PRMT_I            R62, R62, 0x5410, R63, CTRL_WAIT(12, 6)
    S_STS               R88, DLS_FA_SMEM_P, R60, CTRL_RD(5, 1)
    S_STS               R89, DLS_FA_SMEM_P, R62, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; BAR #3

    ; --- Phase 4: Software-Pipelined NEXT Sparse Tile Prefetch behind PV! ---
    S_IADD3_I           R57, R50, 2, RZ, CTRL_ALU(4)        ; ti_next = ti + 2
    S_ISETP_U32_R       CMP_LT, P0, R57, R51, CTRL_YLD(13)
    S_BRA               .dlsa_pv_start, PRED_NP0, CTRL_ALU(5)
    DLS_ISSUE_SPARSE_PREFETCH R57, nxt

.dlsa_pv_start:
    ; --- Phase 5: O-Rescale (VOTE.ANY skip) + PV HMMA.884 (uses B2/B3 ONLY!) ---
    ; NOTE: R62:63, R72:73, R74:75, R76:77, R78:79, R80:81 UNTOUCHED here!
    S_SHF_R_U32_I       R84, R55, 1, CTRL_ALU(1)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R87, R54, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R88, R54, 4, CTRL_ALU(1)
    S_LOP3_I            R89, R54, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R86, R86, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R89, R88, 4, R89, CTRL_ALU(4)
    S_IMAD_I            R90, R84, 8, R89, CTRL_ALU(6)
    S_SHF_R_U32_2R      R90, RZ, 30, R90, CTRL_ALU(6)
    S_LDS               R60, R90, (DLS_FA_SMEM_CORR + 0), CTRL_WR(2, 1)
    S_LDS               R61, R90, (DLS_FA_SMEM_CORR + 8), CTRL_WR(2, 2)

    S_MOV_I             R91, DLS_F32_ONE, CTRL_WAIT(4, 6)
    S_FSETP_R           CMP_NE, P1, R60, R91, CTRL_ALU(1)
    S_FSETP_R           CMP_NE, P2, R61, R91, CTRL_YLD(12)
    S_VOTE_ANY          R90, P3, P1, CTRL_YLD(13)
    S_BRA               .dlsa_skip_m0, PRED_NP3, CTRL_ALU(5)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_FMUL_R        (_ob+0), (_ob+0), R60, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_FMUL_R        (_ob+1), (_ob+1), R60, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_FMUL_R        (_ob+4), (_ob+4), R60, (CTRL_ALU(1) | CTRL_REUSE_B)
        %if _dt < 3
            S_FMUL_R    (_ob+5), (_ob+5), R60, (CTRL_ALU(1) | CTRL_REUSE_B)
        %else
            S_FMUL_R    (_ob+5), (_ob+5), R60, CTRL_ALU(1)
        %endif
        %assign _dt (_dt + 1)
    %endrep
.dlsa_skip_m0:
    S_VOTE_ANY          R90, P3, P2, CTRL_YLD(13)
    S_BRA               .dlsa_skip_m1, PRED_NP3, CTRL_ALU(5)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_FMUL_R        (_ob+2), (_ob+2), R61, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_FMUL_R        (_ob+3), (_ob+3), R61, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_FMUL_R        (_ob+6), (_ob+6), R61, (CTRL_ALU(1) | CTRL_REUSE_B)
        %if _dt < 3
            S_FMUL_R    (_ob+7), (_ob+7), R61, (CTRL_ALU(1) | CTRL_REUSE_B)
        %else
            S_FMUL_R    (_ob+7), (_ob+7), R61, CTRL_ALU(4)
        %endif
        %assign _dt (_dt + 1)
    %endrep
.dlsa_skip_m1:
    ; Use dead R60, R61 (NOT R62, R63!) to keep c_hi K_q8 addr R62:63 live on B0!
    S_IMAD_I            R89, R88, 4, R87, CTRL_ALU(4)
    S_IMAD_I            R84, R84, 8, R89, CTRL_ALU(1)
    S_IMAD_I            R90, R85, 16, RZ, CTRL_ALU(4)
    S_IMAD_I            R90, R86, 4, R90, CTRL_ALU(4)
    S_SHF_R_U32_2R      R84, RZ, 26, R84, CTRL_ALU(1)
    S_SHF_R_U32_I       R60, R89, 1, CTRL_ALU(1)
    S_LOP3_I            R61, R89, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R90, R90, R85, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_I       R91, R86, 1, CTRL_ALU(2)
    S_LOP3_I            R60, R60, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R61, RZ, 30, R61, CTRL_ALU(1)
    S_LOP3_R            R90, R90, R87, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R91, R91, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R87, RZ, 23, R87, CTRL_ALU(1)
    S_LOP3_R            R85, R60, R61, LOP3_XOR, CTRL_ALU(2)
    S_LOP3_R            R91, R88, R91, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(3)
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)
    S_IADD3_R           R86, R87, R90, RZ, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(4)
    S_LOP3_I            R87, R86, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R88, R86, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R89, R86, 48, LOP3_XOR, CTRL_ALU(1)
    S_MOV_I             R90, 0, CTRL_ALU(6)

.dlsa_pvlp:
    S_LOP3_R            R91, R90, R85, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)
    S_IADD3_R           R91, R84, R91, RZ, CTRL_ALU(6)
    S_LDS_64            R60, R91, DLS_FA_SMEM_P, CTRL_WR(2, 1)
    S_LDS_64            R64, R86, DLS_FA_SMEM_V, CTRL_WR(2, 1)
    S_LDS_64            R66, R87, DLS_FA_SMEM_V, CTRL_WR(2, 1)
    S_LDS_64            R68, R88, DLS_FA_SMEM_V, CTRL_WR(3, 1)
    S_LDS_64            R70, R89, DLS_FA_SMEM_V, CTRL_WR(3, 2)

    DLS_HMMA_RR4        R0,  R60, R64, CTRL_WAIT(4, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    DLS_HMMA_RR4        R8,  R60, R66, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    DLS_HMMA_RR4        R16, R60, R68, CTRL_WAIT(8, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    DLS_HMMA_RR4        R24, R60, R70, CTRL_ALU(2),     CTRL_ALU(2)

    S_IADD3_I           R86, R86, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R87, R87, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R88, R88, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R89, R89, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R90, R90, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R90, 8, CTRL_YLD(13)
    S_BRA               .dlsa_pvlp, PRED_P0, CTRL_ALU(5)

    S_MOV_R             R50, R57, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .dlsa_ep, PRED_NP0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)                         ; BAR #4
    S_BRA               .dlsa_tilelp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 6: Epilogue — Deferred l_row Reduction + Drop-In Split-K Stores
    ; ========================================================================
.dlsa_ep:
    S_SHFL_BFLY         R60, R49, 2, CTRL_WR_WAIT(2, 3, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 4, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 8, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 4)

    S_MOV_I             R61, DLS_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R62, DLS_F32_NEG_BIG, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P0, R48, R61, CTRL_YLD(12)
    S_FSEL_R            R48, R62, R48, P0, CTRL_ALU(6)

    ; Load meta0 = {B=R64, split_k=R65, split_id=R66, p_start_dense=R67}
    S_LDS_128           R64, RZ, DLS_FA_SMEM_META0, CTRL_WR(2, 1)
    ; Check exact_per_tok -> R68 = (exact ? 1 : 0), R69 = tok_z
    S_S2R               R69, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0            R68, 0x1ac, CTRL_ALU(6)
    S_LOP3_I            R68, R68, 3, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R68, 1, CTRL_ALU(1)
    S_MOV_I             R70, 1, CTRL_ALU(6)
    S_SEL_I             R68, R70, 0, P0, CTRL_ALU(1)        ; is_exact_per_tok

    S_SHF_R_U32_I       R84, R55, 1, CTRL_ALU(1)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R86, R54, 4, CTRL_ALU(1)
    S_LOP3_I            R87, R54, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R88, R54, 14, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_EQ, P1, R86, R85, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R88, 0,   CTRL_ALU(1)
    S_IMAD_I            R89, R56, 6, R84, CTRL_ALU(6)       ; qh (0..11)
    S_SEL_I             R90, RZ, 2, P1, CTRL_ALU(4)
    S_IADD3_R           R90, R90, R87, RZ, CTRL_ALU(6)
    S_IMAD_I            R90, R85, 4, R90, CTRL_WAIT(12, 6)  ; my_row, wait B2|B3

    ; Store ml_part[slot] iff (lane&14)==0 && my_row<B && p_start_dense<sp+my_row+1 && (!exact || my_row==tok_z)
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P3, R90, R64, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R67, R91, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_NE, P0, R90, R69, CTRL_YLD(12)  ; my_row != tok_z
    S_SEL_I             R72, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P3, CTRL_ALU(1)
    S_SEL_I             R74, RZ, 1, P4, CTRL_ALU(1)
    S_SEL_I             R71, R68, 0, P0, CTRL_ALU(4)        ; 1 iff exact && row!=tok_z
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R74, R74, R71, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R74, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P5, R72, 0, CTRL_ALU(1)

    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)
    S_MOV_C0            R76, 0x160, CTRL_ALU(1)
    S_MOV_C0            R77, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R65, 98304, R76, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R76, R73, 8,     R76, CTRL_ALU(6)
    S_STG_E_64          R76, 0, R48, CTRL_RD(5, 2), PRED_P5

    ; d0 = dh*128 + qp*32 + (lane&2)
    S_SHF_R_U32_I       R74, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R75, R54, 2, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R74, R74, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R75, R74, 32, R75, CTRL_ALU(4)
    S_IMAD_I            R75, R85, 128, R75, CTRL_ALU(1)
    S_IMAD_I            R90, R86, 4, R87, CTRL_ALU(6)       ; m0

    ; Store row m0
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R90, R64, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R67, R91, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_NE, P0, R90, R69, CTRL_YLD(12)
    S_SEL_I             R72, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R71, R68, 0, P0, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R71, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P3, R72, 0, CTRL_ALU(1)
    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)
    S_MOV_C0            R78, 0x160, CTRL_ALU(1)
    S_MOV_C0            R79, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R78, R73, 1024, R78, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R78, R75, 4,    R78, CTRL_ALU(6)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_STG_E_64      R78, (_dt*32 + 0),  (_ob+0), CTRL_RD(5, 1), PRED_P3
        S_STG_E_64      R78, (_dt*32 + 16), (_ob+4), CTRL_RD(5, 1), PRED_P3
        %assign _dt (_dt + 1)
    %endrep

    ; Store row m1 = m0 + 2
    S_IADD3_I           R90, R90, 2, RZ, CTRL_ALU(4)
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R90, R64, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R67, R91, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_NE, P0, R90, R69, CTRL_YLD(12)
    S_SEL_I             R72, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R71, R68, 0, P0, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R71, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P4, R72, 0, CTRL_ALU(1)
    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)
    S_MOV_C0            R80, 0x160, CTRL_ALU(1)
    S_MOV_C0            R81, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R80, R73, 1024, R80, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R80, R75, 4,    R80, CTRL_ALU(6)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_STG_E_64      R80, (_dt*32 + 0),  (_ob+2), CTRL_RD(5, 1), PRED_P4
        %if _dt == 3
            S_STG_E_64  R80, (_dt*32 + 16), (_ob+6), CTRL_RD(5, 2), PRED_P4
        %else
            S_STG_E_64  R80, (_dt*32 + 16), (_ob+6), CTRL_RD(5, 1), PRED_P4
        %endif
        %assign _dt (_dt + 1)
    %endrep

    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DLS_PAD_256         k_dlsa_sparse_attn_q8_sm70

%ifdef DLS_STANDALONE
sass_kernels_end:
%endif
