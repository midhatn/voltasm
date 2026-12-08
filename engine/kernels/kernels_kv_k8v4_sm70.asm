; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_kv_k8v4_sm70.asm - Clean-Room Volta SM70 (GV100) SASS
;   Asymmetric K8V4 KV Cache Pipeline (--kv-k8v4, 832 B/tok/layer/GPU)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. Pre-FP8 Tensor Core target (SM70).
; Assembles both standalone (for offline codec/auditor/emulator verification)
; and strictly tail-only via %include inside engine/kernels/kernels_all_q38.asm.
;
; KV Cache Format (832 B/tok/layer/GPU = -23.53% vs Q8_0_64 1,088 B/tok/L/GPU):
;   - Keys (544 B/tok/L/GPU, 100% bit-exact Q8_0_64):
;       kv_k_q8:  [max_seq, 2, 256] s8   (512 B/tok/GPU, g=64 RoPE/NoPE isolated)
;       kv_k_sc:  [max_seq, 2, 4]   f32  ( 32 B/tok/GPU, FP32 scale = amax / 127)
;   - Values (288 B/tok/L/GPU, 100% bit-exact --kv-fp4-nope centered V):
;       kv_v_fp4: [max_seq, 2, 128] u8   (256 B/tok/GPU, OCP FP4-E2M1, even=lo, odd=hi)
;       kv_v_sc:  [max_seq, 2, 8]   f16  ( 32 B/tok/GPU, g=32 binary16 = clamp(amax/6, +-65504))
;     Optional per-channel V-mean centering mu[kh, d] (FP32, 32 KiB/GPU):
;       Write: V' = V - mu[kh, d] before g=32 FP4-E2M1 quantization.
;       Read:  O_final = (O / l + mu[kh, d]) * sigmoid(gate) added once after
;              softmax normalization (suppressed to exact 0.0h on empty range).
;     Note: g=32 FP16 scales occupy the exact same 32 B/tok/GPU as g=64 FP32
;     scales (total 832 B/tok/L/GPU exact) with 2x finer value group granularity.
;
; Kernel Inventory (4 tail-only SM70 SASS kernels, uniform 0x11 64 KiB carveout):
;   1. k_kv_write_k8v4_sm70                 grid=(2,B,1)  blk=128  48r  0x0400
;   2. k_attn_gate_256_fa2_k8v4_32_sm70     grid=(12,*,1) blk=128 128r  0x8000
;   3. k_fa_verify_hmma_k8v4_sm70           grid=(2,sk,1) blk=384  96r  0xFB00
;   4. k_dlsa_sparse_attn_k8v4_sm70         grid=(2,sk,B) blk=384  96r  0xFB00
;
; Hardware Laws:
;   - Barriers 0..5 only (barrier 6 never used), 0 XU reuse, 0 ATOMS.
;   - Every rd_bar/wr_bar instruction maintains stall >= 2 before WAIT on same bar.
;   - 100% 64-bit IMAD.WIDE.U32 KV/RoPE addressing (overflow-free >4 GiB / 256K+).
;   - Non-FTZ binary16 HMUL2 with |sc| <= 10912.0h clamp (6*10912=65472<=65504)
;     and NaN (> 0x7c00) -> +0.0h guard (0 ULP drift on all valid scales).
;   - All inner tile loops strictly <= 680 slots (< 12 KiB GV100 L0I$ cliff).
; ============================================================================

%ifndef SASS_SM70_INC
%define K8V4_STANDALONE 1
bits 64
default rel
%include "sass_sm70.inc"
section .rodata
align 256
global sass_kernels_start, sass_kernels_end
sass_kernels_start:
%endif

%ifndef K8V4_CONSTS_DEFINED
%define K8V4_CONSTS_DEFINED     1
%define K8V4_F32_ZERO           0x00000000  ; +0.0f
%define K8V4_F32_ONE            0x3f800000  ; +1.0f
%define K8V4_F32_6              0x40c00000  ; +6.0f  (FP4-E2M1 max magnitude)
%define K8V4_F32_8              0x41000000  ; +8.0f  (128.0 / sqrt(256.0))
%define K8V4_F32_127            0x42fe0000  ; +127.0f
%define K8V4_F32_128            0x43000000  ; +128.0f
%define K8V4_F32_INV_6          0x3e2aaaab  ; 1.0f / 6.0f
%define K8V4_F32_INV_127        0x3c010204  ; 1.0f / 127.0f
%define K8V4_F32_INV_256        0x3b800000  ; 1.0f / 256.0f
%define K8V4_F32_INV_SQRT256    0x3d800000  ; 1.0f / sqrt(256.0f) = 0.0625f
%define K8V4_F32_EPS_1E6        0x358637bd  ; 1.0e-6f (RMSNorm eps)
%define K8V4_F32_LOG2E          0x3fb8aa3b  ; +1.44269504f
%define K8V4_F32_NEG_LOG2E      0xbfb8aa3b  ; -1.44269504f
%define K8V4_F32_NEG_1E20       0xe0ad78ec  ; -1.0e20f
%define K8V4_F32_NEG_150        0xc3160000  ; -150.0f (ex2(-150) == +0.0f exact)
%define K8V4_F32_NEG_INF        0xff800000  ; -inf
%define K8V4_F32_NEG_BIG        0xf1800000  ; -1.267e30f (red kernel sentinel)
%define K8V4_F32_F16_MAX        0x477fe000  ; +65504.0f
%define K8V4_F32_F16_MIN        0xc77fe000  ; -65504.0f
%define K8V4_F32_0P25           0x3e800000  ; 0.25f
%define K8V4_F32_0P75           0x3f400000  ; 0.75f
%define K8V4_F32_1P25           0x3fa00000  ; 1.25f
%define K8V4_F32_1P75           0x3fe00000  ; 1.75f
%define K8V4_F32_2P5            0x40200000  ; 2.5f
%define K8V4_F32_3P5            0x40600000  ; 3.5f
%define K8V4_F32_5P0            0x40a00000  ; 5.0f
%define K8V4_F16X2_8            0x48004800  ; {+8.0h, +8.0h}
%define K8V4_F16X2_NEG_9        0xc880c880  ; {-9.0h, -9.0h}
%define K8V4_F16X2_16384        0x74007400  ; {+16384.0h, +16384.0h} (FP4 bias restore)
%define K8V4_F16_SC_MAX         0x00007154  ; +10912.0h (6*10912 = 65472 <= 65504)
%define K8V4_F16_INF            0x00007c00  ; +Inf.h (mag > 0x7c00 <=> NaN)
%define K8V4_REUSE_C            (1 << 60)

; T14-Bc32 SMEM map (shared by k_fa_verify_hmma_k8v4_sm70 & k_dlsa_sparse_attn_k8v4_sm70)
%define K8V4_FAV_SMEM_Q         0x0000      ; [6][8][256] f16 (24,576 B)
%define K8V4_FAV_SMEM_K         0x6000      ; [32][256]   f16 (16,384 B)
%define K8V4_FAV_SMEM_P         0x6000      ; alias [6][8][32] f16 (3,072 B)
%define K8V4_FAV_SMEM_V         0xA000      ; [32][256]   f16 (16,384 B)
%define K8V4_FAV_SMEM_S         0xE000      ; [6][8][32]  f32 (6,144 B)
%define K8V4_FAV_SMEM_KSC       0xF800      ; [4][32]     f32 (512 B)
%define K8V4_FAV_SMEM_CORR      0xFA00      ; [6][8]      f32 (192 B)
%define K8V4_FAV_SMEM_META      0xFAC0      ; {B, split_k, split_id, p_start}
%define K8V4_DLS_SMEM_META1     0xFAD0      ; {n_sel, local_start_chunk, max_end, route_base}
%define K8V4_DLS_SMEM_TILE0     0xFAE0      ; {p_lo, mask_lo, p_hi, mask_hi} ping
%define K8V4_DLS_SMEM_TILE1     0xFAF0      ; {p_lo, mask_lo, p_hi, mask_hi} pong
%define K8V4_FAV_SMEM_BYTES     0xFB00      ; 64,256 B = 62.75 KiB (carveout 0x11)
%endif

global k_kv_write_k8v4_sm70
global k_attn_gate_256_fa2_k8v4_32_sm70
global k_fa_verify_hmma_k8v4_sm70
global k_dlsa_sparse_attn_k8v4_sm70

; ============================================================================
; Shared K8V4_-prefixed SM70 SASS Helper Macros (0 cross-module dependencies)
; ============================================================================

; Pad to 256-byte boundary relative to base symbol %1
%macro K8V4_PAD_256 1
    %rep 16
        %if (($ - %1) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

%macro K8V4_HMMA_RC4 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro K8V4_HMMA_RR4 5
    S_HMMA_884_F32_RR   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro K8V4_WARP_SUM_F32 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

%macro K8V4_WARP_MAX_F32 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

; Clamp single FP32 reg to [-r_max, +r_max] with NaN -> +0.0f guard.
; Uses P0. Args: %1=reg, %2=r_max (+65504.0f), %3=r_min (-65504.0f)
%macro K8V4_CLAMP_F16_VAL 3
    S_FSETP_R           CMP_EQ, P0, %1, %1, CTRL_ALU(6)
    S_SEL_R             %1, %1, RZ, P0, CTRL_ALU(6)
    S_FMIN_R            %1, %1, %2, CTRL_ALU(6)
    S_FMAX_R            %1, %1, %3, CTRL_ALU(6)
%endmacro

; Exact Q8_0_64 warp pair quantization (bit-identical to DIA_QUANT_G64_PAIR).
; Args: %1=x0, %2=x1, %3=q0_out, %4=q1_out, %5=sc_f32_out, %6=tmp0, %7=tmp1
%macro K8V4_QUANT_G64_PAIR 7
    S_FMAX_ABS_R        %6, RZ, %1, CTRL_ALU(6)
    S_FMAX_ABS_R        %6, %6, %2, CTRL_ALU(6)
    K8V4_WARP_MAX_F32   %6, %7
    S_FMUL_I            %5, %6, K8V4_F32_INV_127, CTRL_ALU(1)
    S_MOV_I             %7, K8V4_F32_ZERO, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, %3, %6, CTRL_WR(0, 5)
    S_FSETP_R           CMP_GT, P4, %6, %7, CTRL_YLD(12)
    S_FMUL_I            %3, %3, K8V4_F32_127, CTRL_WAIT(1, 6)
    S_FSEL_R            %3, %3, %7, P4, CTRL_ALU(6)
    S_FMUL_R            %4, %2, %3, CTRL_ALU(1)
    S_FMUL_R            %3, %1, %3, CTRL_ALU(6)
    S_F2I_S32_RN        %3, %3, CTRL_WR(0, 1)
    S_F2I_S32_RN        %4, %4, CTRL_WR(1, 4)
    S_IMIN_S32_I        %3, %3, 127,  CTRL_WAIT(1, 6)
    S_IMAX_S32_I        %3, %3, -127, CTRL_ALU(6)
    S_IMIN_S32_I        %4, %4, 127,  CTRL_WAIT(2, 6)
    S_IMAX_S32_I        %4, %4, -127, CTRL_ALU(6)
%endmacro

; Exact OCP FP4-E2M1 round-to-nearest-even quantizer (bit-identical to PR7_QUANT_FP4_E2M1).
; Args: %1=dst_q4, %2=src_f32, %3=inv_scale_f32, %4=tmp_abs, %5=tmp_sgn, %6=tmp_thr
%macro K8V4_QUANT_FP4_E2M1 6
    S_FMUL_R            %4, %2, %3, CTRL_ALU(6)
    S_LOP3_I            %5, %2, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       %5, %5, 28, CTRL_ALU(1)
    S_LOP3_I            %4, %4, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    S_MOV_I             %1, 0, CTRL_ALU(1)
    S_MOV_I             %6, K8V4_F32_0P25, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4_F32_0P75, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4_F32_1P25, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4_F32_1P75, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4_F32_2P5, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4_F32_3P5, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4_F32_5P0, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(4), PRED_P0
    S_ISETP_U32_I       CMP_NE, P0, %1, 0, CTRL_YLD(13)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6), PRED_P0
%endmacro

; Clamp two binary16 scales (%1, %2) in-place to |sc| <= 10912.0h (NaN -> +0.0h)
; and broadcast each to FP16x2 {sc_h, sc_h}. Bit-exact for all finite |sc| <= 10912.0h.
; Interleaved for ILP + compact slot count (16 slots total).
; Clobbers: R84, R85, R88, R89, P1..P4. Args: sc0_reg, sc1_reg, wait_mask_on_first
%macro K8V4_CLAMP_F16_SC_PAIR 3
    S_LOP3_I            R84, %1, 0x00007fff, LOP3_AND, CTRL_WAIT(%3, 1)
    S_LOP3_I            R85, %1, 0x00008000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R88, %2, 0x00007fff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R89, %2, 0x00008000, LOP3_AND, CTRL_ALU(3)
    S_ISETP_U32_I       CMP_LE, P1, R84, K8V4_F16_SC_MAX, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R84, K8V4_F16_INF,    CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P3, R88, K8V4_F16_SC_MAX, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P4, R88, K8V4_F16_INF,    CTRL_YLD(12)
    S_SEL_I             R84, R84, K8V4_F16_SC_MAX, P1, CTRL_ALU(1)
    S_SEL_I             R88, R88, K8V4_F16_SC_MAX, P3, CTRL_ALU(5)
    S_LOP3_R            R84, R85, R84, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R88, R89, R88, LOP3_OR, CTRL_ALU(5)
    S_SEL_R             %1,  RZ,  R84, P2, CTRL_ALU(1)
    S_SEL_R             %2,  RZ,  R88, P4, CTRL_ALU(5)
    S_PRMT_I            %1,  %1,  0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            %2,  %2,  0x1010, RZ, CTRL_ALU(1)
%endmacro

; 23-op byte-parallel SWAR unpack of 1 packed u32 (8 OCP FP4-E2M1 nibbles) ->
; 4 scaled FP16x2 regs (dst_base4..dst_base4+3). ZERO SHFL! Non-FTZ HMUL2!
; Overlaps the 7 shift/mask ops behind wait_mask before overwriting dst_base4.
; Clobbers: %7 (t0), %8 (t1), %9 (t2), %2..%2+3.
; Args: %1=src_u32, %2=dst_base4, %3=r_16384h2, %4=r_sch2, %5=wait_mask_on_prmt0,
;       %6=stall_last, %7=tmp0, %8=tmp1, %9=tmp2
%macro K8V4_UNPACK_8_E2M1 9
    S_SHL_I             %7, %1, 1, CTRL_ALU(1)
    S_SHL_I             %9, %1, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       %8, %1, 3, CTRL_ALU(6)
    S_LOP3_I            %7, %7, 0x0e0e0e0e, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %8, %8, 0x0e0e0e0e, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           %7, %9, 0x80808080, %7, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %8, %1, 0x80808080, %8, LOP3_AB_OR_C, CTRL_ALU(6)
    S_PRMT_I            (%2+0), %7, 0x4400, %8, CTRL_WAIT(%5, 1)
    S_PRMT_I            (%2+1), %7, 0x5511, %8, CTRL_ALU(1)
    S_PRMT_I            (%2+2), %7, 0x6622, %8, CTRL_ALU(1)
    S_PRMT_I            (%2+3), %7, 0x7733, %8, CTRL_ALU(6)
    S_LOP3_I            (%2+0), (%2+0), 0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%2+1), (%2+1), 0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%2+2), (%2+2), 0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            (%2+3), (%2+3), 0xff00ff00, LOP3_AND, CTRL_ALU(6)
    S_HMUL2_R           (%2+0), (%2+0), %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+1), (%2+1), %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+2), (%2+2), %3, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+3), (%2+3), %3, CTRL_ALU(9)
    S_HMUL2_R           (%2+0), (%2+0), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+1), (%2+1), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+2), (%2+2), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%2+3), (%2+3), %4, CTRL_ALU(%6)
%endmacro

; Unpack 16 signed int8 bytes (4 u32 regs src0..src3) -> 8 exact FP16x2 regs
; representing q_s8 / 128.0 in [-1.0, +127/128]. Uses R58=+8.0h, R59=-9.0h.
; Args: src_base4, dst_base8, wait_mask_on_first, stall_on_last_hadd2
%macro K8V4_UNPACK16_S8_TO_H2 4
    S_LOP3_I            (%1+0), (%1+0), 0x80808080, LOP3_XOR, CTRL_WAIT(%3, 1)
    S_LOP3_I            (%1+1), (%1+1), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%1+2), (%1+2), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%1+3), (%1+3), 0x80808080, LOP3_XOR, CTRL_ALU(2)
    S_PRMT_I            (%2+0), (%1+0), 0x5150, R58, (CTRL_ALU(1) | K8V4_REUSE_C)
    S_PRMT_I            (%2+1), (%1+0), 0x5352, R58, (CTRL_ALU(1) | K8V4_REUSE_C)
    S_PRMT_I            (%2+2), (%1+1), 0x5150, R58, (CTRL_ALU(1) | K8V4_REUSE_C)
    S_PRMT_I            (%2+3), (%1+1), 0x5352, R58, (CTRL_ALU(1) | K8V4_REUSE_C)
    S_PRMT_I            (%2+4), (%1+2), 0x5150, R58, (CTRL_ALU(1) | K8V4_REUSE_C)
    S_PRMT_I            (%2+5), (%1+2), 0x5352, R58, (CTRL_ALU(1) | K8V4_REUSE_C)
    S_PRMT_I            (%2+6), (%1+3), 0x5150, R58, (CTRL_ALU(1) | K8V4_REUSE_C)
    S_PRMT_I            (%2+7), (%1+3), 0x5352, R58, CTRL_ALU(1)
    S_HADD2_R           (%2+0), (%2+0), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+1), (%2+1), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+2), (%2+2), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+3), (%2+3), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+4), (%2+4), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+5), (%2+5), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+6), (%2+6), R59, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%2+7), (%2+7), R59, CTRL_ALU(%4)
%endmacro

; Clamp 4 FP32 regs to [-65504, +65504] with NaN->0 guard, pack to 2 FP16x2 regs.
; Args: f0, f1, f2, f3, dst_h2_0, dst_h2_1, r_f16_max, r_f16_min
%macro K8V4_CLAMP_PACK4_F16 8
    S_FSETP_R           CMP_EQ, P1, %1, %1, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, %2, %2, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P3, %3, %3, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P4, %4, %4, CTRL_ALU(1)
    S_FMIN_R            %1, %1, %7, CTRL_ALU(1)
    S_FMIN_R            %2, %2, %7, CTRL_ALU(1)
    S_FMIN_R            %3, %3, %7, CTRL_ALU(1)
    S_FMIN_R            %4, %4, %7, CTRL_ALU(3)
    S_FMAX_R            %1, %1, %8, CTRL_ALU(1)
    S_FMAX_R            %2, %2, %8, CTRL_ALU(1)
    S_FMAX_R            %3, %3, %8, CTRL_ALU(1)
    S_FMAX_R            %4, %4, %8, CTRL_ALU(5)
    S_NOP               CTRL_ALU(1)
    S_FSEL_R            %1, %1, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            %2, %2, RZ, P2, CTRL_ALU(1)
    S_FSEL_R            %3, %3, RZ, P3, CTRL_ALU(1)
    S_FSEL_R            %4, %4, RZ, P4, CTRL_ALU(6)
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(12, 4)
%endmacro

; Exact unsigned integer floor division dst = floor(a / b) for 0 <= a <= 4194303, b >= 1.
; Args: dst, a, b, t0, t1, t2 (uses B0, B1, P0; drained on exit)
%macro K8V4_FLOOR_DIV_U32 6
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

; Shared compact 4-iter V FP4-E2M1 -> FP16 swizzled SMEM unpack for T14-Bc32 kernels.
; Expects: B1 drained (WAIT(2)), R40:41 = V0_fp4 (p_loc), R44:45 = V1_fp4 (p_loc+16),
;          R82 = Vsc0_u16, R83 = Vsc1_u16, R86 = v_st0 (< 0x2000), K STS still on B5.
; Clobbers: R40..R45, R60..R63, R82..R91, P1..P4. Preserves R48..R59, R76..R81!
; Leaves final STS.64 on B5 (drained by caller at .kv_ready WAIT(35)).
; Args: unique_label_prefix
%macro K8V4_T14_UNPACK_V_FP4_LOOP 1
    K8V4_CLAMP_F16_SC_PAIR R82, R83, 34
    ; Pre-XOR R86/R87 by 16 so in-loop XOR after WAIT(32) produces exact v_st0..3 + 0x2000
    S_LOP3_I            R87, R86, 24, LOP3_XOR, CTRL_ALU(1) ; (v_st0 ^ 8) ^ 16
    S_LOP3_I            R86, R86, 16, LOP3_XOR, CTRL_ALU(1) ; v_st0 ^ 16
    S_MOV_I             R42, K8V4_F16X2_16384, CTRL_ALU(1)  ; {+16384.0h, +16384.0h}
    S_MOV_I             R43, 0, CTRL_ALU(1)                 ; sub_idx = 0..3
    S_MOV_I             R90, 16, CTRL_ALU(1)                ; addr XOR delta (16 or 0x2010)
    S_MOV_I             R91, 0x2010, CTRL_ALU(2)            ; half-flip delta

.%1_vupk_lp:
    K8V4_UNPACK_8_E2M1  R40, R60, R42, R82, 32, 1, R84, R85, R88
    ; B5 already drained inside PRMT0 -> safe to advance R86/R87 & hide 2c of HMUL2 latency!
    S_LOP3_R            R86, R86, R90, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R87, R87, R90, LOP3_XOR, CTRL_ALU(7) ; R63->STS=9c, R86->STS=8c, R87->STS=9c!
    S_STS_64            R86, K8V4_FAV_SMEM_V, R60, CTRL_RD(5, 2)
    S_STS_64            R87, K8V4_FAV_SMEM_V, R62, CTRL_RD(5, 2)
    S_IADD3_I           R43, R43, 1, RZ, CTRL_ALU(1)
    S_MOV_R             R40, R41, CTRL_ALU(1)
    S_MOV_R             R41, R44, CTRL_ALU(1)
    S_MOV_R             R44, R45, CTRL_ALU(3)
    S_ISETP_U32_I       CMP_LT, P1, R43, 4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R43, 2, CTRL_YLD(12)
    S_SEL_R             R82, R83, R82, P2, CTRL_ALU(1)      ; switch scale on half 1 (idx==2)
    S_SEL_I             R90, R91, 16,  P2, CTRL_ALU(4)      ; 0x2010 on idx==2, else 16
    S_BRA               .%1_vupk_lp, PRED_P1, CTRL_ALU(5)
%endmacro


; ============================================================================
; 1. k_kv_write_k8v4_sm70 (Q8_0_64 Keys + Centered FP4-E2M1 g=32 Values Writer)
;    grid = (2, B, 1) [ctaid.x=kh in 0..1, ctaid.y=t in 0..B-1], block = 128 (4w),
;    regs = 48 (MaxR <= R37), smem = 0x400.
;    Bit-exact K parity with k_kv_write_q8_0_64_sm70 (warp grp=0..3 owns g=64).
;    Bit-exact V parity with k_pr7_kv_pack_fp4_nope_sm70 (v0->g32=2*grp, v1->2*grp+1).
;    cbuf0 ABI (drop-in k_kv_write_q8_0_64_sm70 + 0x1b8 v_center_va):
;      0x160 u64 k_in_f32_va   ([B, 2, 256] f32)
;      0x168 u64 v_in_f32_va   ([B, 2, 256] f32)
;      0x170 u64 kv_k_q8_va    ([MAX_SEQ, 2, 256] s8)
;      0x178 u64 kv_k_sc_va    ([MAX_SEQ, 2, 4]   f32)
;      0x180 u64 kv_v_fp4_va   ([MAX_SEQ, 2, 128] u8)
;      0x188 u64 kv_v_sc_va    ([MAX_SEQ, 2, 8]   f16)
;      0x190 u64 k_norm_va     (optional [256] f32; !=0 -> fused RMSNorm+RoPE64)
;      0x198 u64 rope_cos_va   ([MAX_SEQ, 32] f32)
;      0x1a0 u64 rope_sin_va   ([MAX_SEQ, 32] f32)
;      0x1a8 u64 state_va      ([+0]=start_pos, [+16]=B; 0 -> imm)
;      0x1b0 u32 start_pos_imm
;      0x1b4 u32 B_imm
;      0x1b8 u64 v_center_va   (optional [2, 256] f32; 0 -> uncentered)
; ============================================================================
align 256
k_kv_write_k8v4_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; kh (0..1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t  (0..B-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 2)       ; lane (0..31)

    S_MOV_C0            R4, 0x1a8, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)              ; start_pos_imm
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(6)              ; B_imm

    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)
    S_LDG_E             R6, R4, 0,  CTRL_WR(4, 2), PRED_P0  ; start_pos (bar 4)
    S_LDG_E             R7, R4, 16, CTRL_WR(4, 2), PRED_P0  ; B         (bar 4)

    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_WAIT_YLD(31, 13) ; wait S2R + bar 4
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R8,  R0, 5,  CTRL_ALU(1)            ; grp (0..3)
    S_IADD3_R           R9,  R6, R2, RZ, CTRL_ALU(6)        ; pos = start_pos + t
    S_IMAD_I            R10, R8, 64, R3, CTRL_ALU(6)        ; d0 = grp*64 + lane (d1 = d0+32)

    ; 64-bit load K[t, kh, d0/d1] and V[t, kh, d0/d1]
    S_IMAD_I            R11, R1, 256, R10, CTRL_ALU(1)      ; kh*256 + d0
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; k_in_f32_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)             ; v_in_f32_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R2,  2048, R12, CTRL_ALU(1)    ; + uint64(t) * 512 * 4
    S_IMAD_WIDE_U32_I   R14, R2,  2048, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R11, 4,    R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R11, 4,    R14, CTRL_ALU(6)
    S_LDG_E             R16, R12, 0,   CTRL_WR(0, 2)        ; k0 (bar 0)
    S_LDG_E             R17, R12, 128, CTRL_WR(0, 2)        ; k1 (bar 0)
    S_LDG_E             R18, R14, 0,   CTRL_WR(1, 2)        ; v0 (bar 1)
    S_LDG_E             R19, R14, 128, CTRL_WR(1, 2)        ; v1 (bar 1)

    ; Optional fused K-RMSNorm(256, eps=1e-6) + partial RoPE64 if k_norm_va != 0
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)
    S_MOV_C0            R21, 0x194, CTRL_ALU(6)
    S_LOP3_R            R22, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(13)
    S_BRA               .k8v4_kvw_quant, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R20, R10, 4, R20, CTRL_ALU(6)
    S_LDG_E             R22, R20, 0,   CTRL_WR(2, 2)        ; nw0 (bar 2)
    S_LDG_E             R23, R20, 128, CTRL_WR(2, 2)        ; nw1 (bar 2)

    S_FMUL_R            R24, R16, R16, CTRL_WAIT(1, 6)      ; k0^2 (wait bar 0)
    S_FFMA_R            R24, R17, R17, R24, CTRL_ALU(6)     ; + k1^2
    K8V4_WARP_SUM_F32   R24, R25                            ; warp sum_sq (64 elems)
    S_SHF_R_U32_2R      R26, RZ, 30, R8, CTRL_ALU(6)        ; grp * 4
    S_ISETP_U32_I       CMP_EQ, P2, R3, 0, CTRL_YLD(13)
    S_STS               R26, 0, R24, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_LDS               R24, RZ, 0,  CTRL_WR(3, 1)
    S_LDS               R25, RZ, 4,  CTRL_WR(3, 1)
    S_LDS               R26, RZ, 8,  CTRL_WR(3, 1)
    S_LDS               R27, RZ, 12, CTRL_WR(3, 2)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(8, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
    S_FADD_R            R24, R24, R26, CTRL_ALU(6)          ; total sum_sq (256 elems)
    S_FMUL_I            R24, R24, K8V4_F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R24, R24, K8V4_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R24, R24, CTRL_WR(3, 4)   ; inv_rms (bar 3)

    S_FMUL_R            R16, R16, R24, CTRL_WAIT(12, 1)     ; wait nw(bar 2) + rsq(bar 3)
    S_FMUL_R            R17, R17, R24, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R22, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R23, CTRL_ALU(6)

    ; Partial RoPE64 on warp 0 only (grp == 0: R16=K[lane], R17=K[lane+32])
    S_ISETP_U32_I       CMP_NE, P2, R8, 0, CTRL_YLD(13)
    S_BRA               .k8v4_kvw_quant, PRED_P2, CTRL_ALU(5)

    S_MOV_C0            R28, 0x198, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R29, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R30, 0x1a0, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R31, 0x1a4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R9, 128, R28, CTRL_ALU(1)      ; + uint64(pos) * 32 * 4
    S_IMAD_WIDE_U32_I   R30, R9, 128, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R3, 4,   R28, CTRL_ALU(1)      ; + lane * 4
    S_IMAD_WIDE_U32_I   R30, R3, 4,   R30, CTRL_ALU(6)
    S_LDG_E             R32, R28, 0, CTRL_WR(2, 2)          ; cos (bar 2)
    S_LDG_E             R33, R30, 0, CTRL_WR(2, 2)          ; sin (bar 2)
    S_FMUL_R            R34, R16, R32, CTRL_WAIT(4, 1)      ; k0 * cos
    S_FMUL_R            R35, R16, R33, CTRL_ALU(6)          ; k0 * sin
    S_FFMA_NEGA_R       R16, R17, R33, R34, CTRL_ALU(1)     ; k0*cos - k1*sin
    S_FFMA_R            R17, R17, R32, R35, CTRL_ALU(6)     ; k0*sin + k1*cos

.k8v4_kvw_quant:
    ; Ensure K (bar 0) is ready when k_norm_va == 0
    S_NOP               CTRL_WAIT(1, 1)

    ; Quantize K (R16, R17) -> int8 (R20, R21), FP32 scale R22 (exact Q8_0_64)
    K8V4_QUANT_G64_PAIR R16, R17, R20, R21, R22, R24, R25

    ; True 64-bit KV output pointers (overflow-free past 4 GiB / 256K+):
    ;   K_q8:  base + uint64(pos)*512 + (kh*256 + d0)
    ;   K_sc:  base + uint64(pos)*32  + (kh*4 + grp)*4
    ;   V_fp4: base + uint64(pos)*256 + (kh*128 + grp*32 + (lane>>1))
    ;   V_sc:  base + uint64(pos)*32  + (kh*8 + grp*2)*2
    S_IMAD_I            R26, R1, 256, R10, CTRL_ALU(1)      ; loc_k_q8
    S_IMAD_I            R27, R1, 4,   R8,  CTRL_ALU(1)      ; kh*4 + grp
    S_SHF_R_U32_I       R12, R3, 1, CTRL_ALU(1)             ; lane >> 1
    S_IMAD_I            R13, R1, 128, RZ, CTRL_ALU(6)       ; kh * 128
    S_IMAD_I            R13, R8, 32,  R13, CTRL_ALU(6)      ; kh*128 + grp*32
    S_IADD3_R           R13, R13, R12, RZ, CTRL_ALU(1)      ; loc_v_fp4 (g32 = 2*grp)
    S_SHL_I             R14, R27, 2, CTRL_ALU(1)            ; (kh*4+grp)*4 == (kh*8+grp*2)*2!

    S_MOV_C0            R28, 0x170, CTRL_ALU(1)             ; kv_k_q8_va
    S_MOV_C0            R29, 0x174, CTRL_ALU(1)
    S_MOV_C0            R30, 0x178, CTRL_ALU(1)             ; kv_k_sc_va
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x180, CTRL_ALU(1)             ; kv_v_fp4_va
    S_MOV_C0            R33, 0x184, CTRL_ALU(1)
    S_MOV_C0            R34, 0x188, CTRL_ALU(1)             ; kv_v_sc_va
    S_MOV_C0            R35, 0x18c, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R28, R9,  512, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R9,  32,  R30, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R9,  256, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R9,  32,  R34, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R26, 1,   R28, CTRL_ALU(1)     ; &kv_k_q8[pos, kh, d0]
    S_IMAD_WIDE_U32_I   R30, R14, 1,   R30, CTRL_ALU(1)     ; &kv_k_sc[pos, kh, grp]
    S_IMAD_WIDE_U32_I   R32, R13, 1,   R32, CTRL_ALU(1)     ; &kv_v_fp4[pos, kh, g32*16 + (l>>1)]
    S_IMAD_WIDE_U32_I   R34, R14, 1,   R34, CTRL_ALU(6)     ; &kv_v_sc[pos, kh, g32]

    S_ISETP_U32_I       CMP_EQ, P5, R3, 0, CTRL_YLD(13)     ; lane 0 stores scale
    S_STG_E_U8          R28, 0,  R20, CTRL_RD(5, 2)         ; K_q8[d0]
    S_STG_E_U8          R28, 32, R21, CTRL_RD(5, 2)         ; K_q8[d1]
    S_STG_E             R30, 0,  R22, CTRL_RD(5, 2), PRED_P5 ; K_sc[grp]

    ; Drain V LDG (bar 1 = 2) and K STGs (bar 5 = 32) before reusing R20..R25
    S_MOV_C0            R20, 0x1b8, CTRL_WAIT(34, 1)        ; v_center_va lo
    S_MOV_C0            R21, 0x1bc, CTRL_ALU(6)             ; v_center_va hi
    S_LOP3_R            R22, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .k8v4_kvw_vraw, PRED_P0, CTRL_ALU(5)

    ; Optional per-channel V-mean centering: V' = V - mu[kh, d]
    S_IMAD_WIDE_U32_I   R20, R26, 4, R20, CTRL_ALU(6)       ; &mu[kh, d0] (R26 = kh*256+d0)
    S_LDG_E             R22, R20, 0,   CTRL_WR(0, 2)        ; mu[kh, d0]
    S_LDG_E             R23, R20, 128, CTRL_WR(0, 2)        ; mu[kh, d1]
    S_FSUB_R            R18, R18, R22, CTRL_WAIT(1, 1)      ; v0' = v0 - mu[d0]
    S_FSUB_R            R19, R19, R23, CTRL_ALU(6)          ; v1' = v1 - mu[d1]

.k8v4_kvw_vraw:
    ; 2-iter warp loop: sub=0 -> v0 (g32=2*grp), sub=1 -> v1 (g32=2*grp+1)
    ; Bit-identical sequence to k_pr7_kv_pack_fp4_nope_sm70!
    S_MOV_R             R17, R18, CTRL_ALU(1)
    S_MOV_I             R36, 0,   CTRL_ALU(1)               ; sub = 0
    S_MOV_I             R37, 1,   CTRL_ALU(5)               ; const 1 for IMAD.WIDE

.k8v4_kvw_vlp:
    S_FMAX_ABS_R        R20, RZ, R17, CTRL_ALU(6)
    K8V4_WARP_MAX_F32   R20, R21
    S_FMUL_I            R22, R20, K8V4_F32_INV_6, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R23, R20, CTRL_WR(0, 2)
    S_MOV_I             R24, K8V4_F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R20, R24, CTRL_ALU(6)
    S_FMUL_I            R23, R23, K8V4_F32_6, CTRL_WAIT(1, 6)
    S_SEL_R             R23, R23, R24, P2, CTRL_ALU(6)
    K8V4_QUANT_FP4_E2M1 R25, R17, R23, R26, R27, R28
    S_SHFL_BFLY         R26, R25, 1, CTRL_WR(0, 4)
    S_SHL_I             R26, R26, 4, CTRL_WAIT(1, 6)
    S_LOP3_R            R25, R25, R26, LOP3_OR, CTRL_ALU(6)

    S_MOV_I             R26, K8V4_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R27, K8V4_F32_F16_MIN, CTRL_ALU(6)
    K8V4_CLAMP_F16_VAL  R22, R26, R27
    S_F2F_F16_F32       R22, R22, CTRL_WR(2, 4)
    S_LOP3_I            R28, R3, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R28, 0, CTRL_ALU(1)     ; even lane stores packed byte
    S_ISETP_U32_I       CMP_EQ, P3, R3,  0, CTRL_WAIT_YLD(4, 12) ; lane 0 stores f16 scale
    S_STG_E_U8          R32, 0, R25, CTRL_RD(5, 2), PRED_P2
    S_STG_E_U16         R34, 0, R22, CTRL_RD(5, 2), PRED_P3

    S_ISETP_U32_I       CMP_EQ, P4, R36, 0, CTRL_WAIT_YLD(32, 13) ; drain bar 5 before ptr adv
    S_BRA               .k8v4_kvw_done, PRED_NP4, CTRL_ALU(5)
    S_MOV_I             R36, 1,   CTRL_ALU(1)
    S_MOV_R             R17, R19, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R37, 16, R32, CTRL_ALU(1)      ; +16 B packed FP4 (g32+1)
    S_IMAD_WIDE_U32_I   R34, R37, 2,  R34, CTRL_ALU(5)      ; +2 B f16 scale (g32+1)
    S_BRA               .k8v4_kvw_vlp, PRED_PT, CTRL_ALU(5)

.k8v4_kvw_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    K8V4_PAD_256        k_kv_write_k8v4_sm70


; Cooperative load & online unpack of 16 KV rows x 256 dims from Q8_0_64 -> FP16 SMEM.
;   %1 = mode: 0 -> K (STS.128 to [R17 + g*128]), 1 -> V (2x STS.64 to [R31/R32 + g*128])
;   %2 = cbuf0 byte offset of FP32 scale base (0x180 for kv_k_sc_va, 0x190 for kv_v_sc_va)
; Inputs: R42:R43 = q8_row_ptr, R16 = k_pos, R23 = kh * 4, R25 = max_kv_cta,
;         R17 = k_sts_cur (mode 0) or R31/R32 = v_sts_lo/hi (mode 1).
; Clobbers: R0..R15, R18..R19, R44..R49, P0. Preserves R16, R17, R20..R43, R50..R123.
; All scoreboard barriers 0..5 are fully drained on exit.
%macro K8V4_FA2_LOAD_UNPACK_HALF 2
    S_ISETP_U32_R       CMP_LE, P0, R16, R25, CTRL_ALU(1)
    S_MOV_C0            R14, (%2),     CTRL_ALU(1)
    S_MOV_C0            R15, (%2 + 4), CTRL_ALU(6)
    ; 64-bit byte address: sc_base + k_pos * 32 + kh * 16 (overflow-free to u32::MAX!)
    S_IMAD_WIDE_U32_I   R14, R16, 32, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R23, 16, R14, CTRL_YLD(12)     ; >= 26c after ISETP, >= 12c before LDG

    ; 4 x 64-bit coalesced int8 loads (g=0..3, 8 bytes/thread) + 1 x 128-bit FP32 scale load
    S_LDG_E_64          R0,  R42, 0,   CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R2,  R42, 64,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R4,  R42, 128, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R6,  R42, 192, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R44, R14, 0,   CTRL_WR(1, 2), PRED_P0

    S_MOV_I             R18, K8V4_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R19, K8V4_F32_F16_MIN, CTRL_ALU(1)
    S_MOV_I             R48, K8V4_F16X2_8,     CTRL_ALU(1)
    S_MOV_I             R49, K8V4_F16X2_NEG_9, CTRL_ALU(6)

    ; Unpredicated wait on bar 1 (scales) before predicated OOB zero-fill
    S_NOP               CTRL_WAIT(2, 1)
    S_MOV_I             R44, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R45, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R46, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R47, 0, CTRL_ALU(6), PRED_NP0

    ; S_eff = clamp(scale_f32 * 128.0f, -65504.0f, +65504.0f) -> FP16 on distinct XU bars 1..4
    S_FMUL_I            R44, R44, K8V4_F32_128, CTRL_ALU(1)
    S_FMUL_I            R45, R45, K8V4_F32_128, CTRL_ALU(1)
    S_FMUL_I            R46, R46, K8V4_F32_128, CTRL_ALU(1)
    S_FMUL_I            R47, R47, K8V4_F32_128, CTRL_ALU(6)
    S_FMIN_R            R44, R44, R18, CTRL_ALU(1)
    S_FMIN_R            R45, R45, R18, CTRL_ALU(1)
    S_FMIN_R            R46, R46, R18, CTRL_ALU(1)
    S_FMIN_R            R47, R47, R18, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P1, R44, R44, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, R45, R45, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P3, R46, R46, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P4, R47, R47, CTRL_ALU(1)
    S_FMAX_R            R44, R44, R19, CTRL_ALU(1)
    S_FMAX_R            R45, R45, R19, CTRL_ALU(1)
    S_FMAX_R            R46, R46, R19, CTRL_ALU(1)
    S_FMAX_R            R47, R47, R19, CTRL_YLD(9)
    S_FSEL_R            R44, R44, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            R45, R45, RZ, P2, CTRL_ALU(1)
    S_FSEL_R            R46, R46, RZ, P3, CTRL_ALU(1)
    S_FSEL_R            R47, R47, RZ, P4, CTRL_ALU(6)
    S_F2F_F16_F32       R44, R44, CTRL_WR(1, 1)
    S_F2F_F16_F32       R45, R45, CTRL_WR(2, 1)
    S_F2F_F16_F32       R46, R46, CTRL_WR(3, 1)
    S_F2F_F16_F32       R47, R47, CTRL_WR(4, 4)

    ; Overlap bar 0 (int8 bytes) drain + OOB zero-fill + signed->unsigned (^ 0x80) behind XU F2F
    S_NOP               CTRL_WAIT(1, 1)
    %assign _zi 0
    %rep 8
        %if _zi < 7
            S_MOV_I     _zi, 0, CTRL_ALU(1), PRED_NP0
        %else
            S_MOV_I     _zi, 0, CTRL_ALU(6), PRED_NP0
        %endif
        %assign _zi (_zi + 1)
    %endrep
    %assign _xi 0
    %rep 8
        %if _xi < 7
            S_LOP3_I    _xi, _xi, 0x80808080, LOP3_XOR, CTRL_ALU(1)
        %else
            S_LOP3_I    _xi, _xi, 0x80808080, LOP3_XOR, CTRL_ALU(6)
        %endif
        %assign _xi (_xi + 1)
    %endrep

    ; Drain XU bars 1..4 and duplicate each FP16 scale into FP16x2 {s_h, s_h}
    S_PRMT_I            R44, R44, 0x1010, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R45, R45, 0x1010, RZ, CTRL_WAIT(4, 1)
    S_PRMT_I            R46, R46, 0x1010, RZ, CTRL_WAIT(8, 1)
    S_PRMT_I            R47, R47, 0x1010, RZ, CTRL_WAIT(16, 6)

    ; Ping-pong unpack 4 g=64 groups into R8..R11 (rd_bar 4) and R12..R15 (rd_bar 5)
    %assign _g 0
    %rep 4
        %assign _ql (_g * 2)
        %assign _qh (_ql + 1)
        %assign _sc (44 + _g)
        %if (_g & 1) == 0
            %assign _d  8
            %assign _sb 4
            %if _g == 0
                %assign _wt 0
            %else
                %assign _wt 16
            %endif
        %else
            %assign _d  12
            %assign _sb 5
            %if _g == 1
                %assign _wt 0
            %else
                %assign _wt 32
            %endif
        %endif
        S_PRMT_I        (_d+0), _ql, 0x5150, R48, CTRL_WAIT(_wt, 1)
        S_PRMT_I        (_d+1), _ql, 0x5352, R48, CTRL_ALU(1)
        S_PRMT_I        (_d+2), _qh, 0x5150, R48, CTRL_ALU(1)
        S_PRMT_I        (_d+3), _qh, 0x5352, R48, CTRL_ALU(6)
        S_HADD2_R       (_d+0), (_d+0), R49, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_HADD2_R       (_d+1), (_d+1), R49, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_HADD2_R       (_d+2), (_d+2), R49, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_HADD2_R       (_d+3), (_d+3), R49, CTRL_ALU(9)
        S_HMUL2_R       (_d+0), (_d+0), _sc, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_HMUL2_R       (_d+1), (_d+1), _sc, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_HMUL2_R       (_d+2), (_d+2), _sc, (CTRL_ALU(1) | CTRL_REUSE_B)
        S_HMUL2_R       (_d+3), (_d+3), _sc, CTRL_ALU(9)
        %if (%1) == 0
            S_STS_128   R17, (_g * 128), _d, CTRL_RD(_sb, 2)
        %else
            S_STS_64    R31, (_g * 128), (_d+0), CTRL_RD(_sb, 1)
            S_STS_64    R32, (_g * 128), (_d+2), CTRL_RD(_sb, 2)
        %endif
        %assign _g (_g + 1)
    %endrep
    S_NOP               CTRL_WAIT(48, 1)                    ; drain STS bars 4 & 5
%endmacro

%macro K8V4_FA2_MASK4 5
    ; args: q_pos_reg, s0, s1, s4, s5 (uses R6..R9 = k_col_{0,1,4,5}, R10 = -1e20f)
    S_ISETP_U32_R       CMP_GT, P0, R6, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P1, R7, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R8, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R9, %1, CTRL_YLD(13)
    S_FSEL_R            %2, R10, %2, P0, CTRL_ALU(1)
    S_FSEL_R            %3, R10, %3, P1, CTRL_ALU(1)
    S_FSEL_R            %4, R10, %4, P2, CTRL_ALU(1)
    S_FSEL_R            %5, R10, %5, P3, CTRL_ALU(6)
%endmacro

%macro K8V4_FA2_SOFTMAX_ROW 7
    ; args: s0, s1, s4, s5, m_reg, l_reg, o_row_off (0 for r0, 2 for r2)
    S_FMAX_R            R0, %1, %2, CTRL_ALU(1)
    S_FMAX_R            R1, %3, %4, CTRL_ALU(6)
    S_FMAX_R            R0, R0, R1, CTRL_ALU(6)
    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 4, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 8, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_FMAX_R            R0, R0, %5, CTRL_ALU(6)             ; m_new

    S_FSUB_R            R2, %5, R0, CTRL_ALU(1)             ; m_old - m_new
    S_FSUB_R            %1, %1, R0, CTRL_ALU(1)
    S_FSUB_R            %2, %2, R0, CTRL_ALU(1)
    S_FSUB_R            %3, %3, R0, CTRL_ALU(1)
    S_FSUB_R            %4, %4, R0, CTRL_ALU(3)

    S_MOV_I             R3, K8V4_F32_NEG_150, CTRL_ALU(1)
    S_FMUL_I            R2, R2, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %1, %1, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %2, %2, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, K8V4_F32_LOG2E, CTRL_ALU(3)

    S_FMAX_R            R2, R2, R3, CTRL_ALU(1)
    S_FMAX_R            %1, %1, R3, CTRL_ALU(1)
    S_FMAX_R            %2, %2, R3, CTRL_ALU(1)
    S_FMAX_R            %3, %3, R3, CTRL_ALU(1)
    S_FMAX_R            %4, %4, R3, CTRL_ALU(6)

    S_MUFU              MUFU_EX2, R2, R2, CTRL_WR(0, 1)     ; alpha (bar 0)
    S_MUFU              MUFU_EX2, %1, %1, CTRL_WR(1, 1)     ; p0    (bar 1)
    S_MUFU              MUFU_EX2, %2, %2, CTRL_WR(2, 1)     ; p1    (bar 2)
    S_MUFU              MUFU_EX2, %3, %3, CTRL_WR(3, 1)     ; p4    (bar 3)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(4, 2)     ; p5    (bar 4)

    S_MOV_R             %5, R0, CTRL_WAIT(1, 1)             ; m = m_new (wait alpha bar 0)
    S_FMUL_R            %6, %6, R2, CTRL_ALU(1)             ; l *= alpha
    %assign _db 0
    %rep 8
        %assign _ob (56 + _db*8 + (%7))
        S_FMUL_R        (_ob+0), (_ob+0), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+1), (_ob+1), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+4), (_ob+4), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+5), (_ob+5), R2, CTRL_ALU(1)
        %assign _db (_db + 1)
    %endrep

    S_FADD_R            R4, %1, %2, CTRL_WAIT(6, 1)
    S_FADD_R            R5, %3, %4, CTRL_WAIT(24, 6)
    S_FADD_R            R4, R4, R5, CTRL_ALU(6)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R5, R4, 4, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R5, R4, 8, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_FADD_R            %6, %6, R4, CTRL_ALU(6)
%endmacro


; FA2 V FP4-E2M1 g=32 SWAR unpack (8 dims -> R8..R11 FP16x2), drains STS rd_bar 4 (mask 16)
%macro K8V4_FA2_UNPACK_8_E2M1 3
    S_LOP3_I            R6,  %2, 0x00007fff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7,  %2, 0x00008000, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P1, R6, K8V4_F16_SC_MAX, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R6, K8V4_F16_INF,    CTRL_YLD(12)
    S_SEL_I             R6,  R6, K8V4_F16_SC_MAX, P1, CTRL_ALU(6)
    S_LOP3_R            R6,  R7, R6, LOP3_OR, CTRL_ALU(6)
    S_SEL_R             R18, RZ, R6, P2, CTRL_ALU(6)
    S_PRMT_I            R18, R18, 0x1010, RZ, CTRL_ALU(1)
    K8V4_UNPACK_8_E2M1  %1, R8, %3, R18, 16, 9, R6, R7, R19
%endmacro

%macro K8V4_FA2_EP_ROW 4
    ; args: lbl, row_delta (0 or 2), o_row_off (0 or 2), inv_l_reg
    ; Preserves P4 = (v_mu_va != 0 && non-empty range) and R46:R47 = &v_mu[kh, d_base].
    S_IADD3_I           R8, R55, %2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R8, R54, CTRL_YLD(13)
    S_BRA               .%1_skip, PRED_NP0, CTRL_ALU(5)

    S_IMAD_I            R9,  R8,  3072, R19, CTRL_ALU(1)
    S_IMAD_I            R18, R8,  6144, R19, CTRL_ALU(6)
    S_IMAD_I            R9,  R22, 256,  R9,  CTRL_ALU(1)
    S_IMAD_I            R18, R22, 512,  R18, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 256,  RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9,  2, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R18, 4, R16, CTRL_ALU(6)

    %assign _db 0
    %rep 8
        %assign _ob (56 + _db*8 + (%3))
        S_LDG_E_64      R4,  R12, (_db*128 + 0),  CTRL_WR(5, 1)
        S_LDG_E_64      R6,  R12, (_db*128 + 16), CTRL_WR(5, 2)
        ; Optional per-channel V-mean centering mu[kh, d] on shared LSU bar 5
        S_LDG_E_64      R24, R46, (_db*128 + 0),  CTRL_WR(5, 1), PRED_P4
        S_LDG_E_64      R26, R46, (_db*128 + 16), CTRL_WR(5, 2), PRED_P4

        %if _db == 0
            S_FMUL_R    R0, (_ob+0), %4, CTRL_ALU(1)
        %else
            S_FMUL_R    R0, (_ob+0), %4, CTRL_WAIT(16, 1)
        %endif
        S_FMUL_R        R1, (_ob+1), %4, CTRL_ALU(1)
        S_FMUL_R        R2, (_ob+4), %4, CTRL_ALU(1)
        S_FMUL_R        R3, (_ob+5), %4, CTRL_ALU(6)

        ; Unpredicated wait on bar 5 drains both gate and optional +mu loads
        S_FMUL_I        R4, R4, K8V4_F32_NEG_LOG2E, CTRL_WAIT(32, 1)
        S_FMUL_I        R5, R5, K8V4_F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R6, R6, K8V4_F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R7, R7, K8V4_F32_NEG_LOG2E, CTRL_ALU(1)

        ; Exact +mu[kh, d] added ONCE after 1/l and strictly BEFORE sigmoid(gate)!
        S_FADD_R        R0, R0, R24, CTRL_ALU(1), PRED_P4
        S_FADD_R        R1, R1, R25, CTRL_ALU(1), PRED_P4
        S_FADD_R        R2, R2, R26, CTRL_ALU(1), PRED_P4
        S_FADD_R        R3, R3, R27, CTRL_ALU(3), PRED_P4

        S_MUFU          MUFU_EX2, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_EX2, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_EX2, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_EX2, R7, R7, CTRL_WR(3, 4)
        S_FADD_I        R4, R4, K8V4_F32_ONE, CTRL_WAIT(1, 1)
        S_FADD_I        R5, R5, K8V4_F32_ONE, CTRL_WAIT(2, 1)
        S_FADD_I        R6, R6, K8V4_F32_ONE, CTRL_WAIT(4, 1)
        S_FADD_I        R7, R7, K8V4_F32_ONE, CTRL_WAIT(8, 6)
        S_MUFU          MUFU_RCP, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_RCP, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_RCP, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_RCP, R7, R7, CTRL_WR(3, 4)

        S_FMUL_R        R0, R0, R4, CTRL_WAIT(1, 1)
        S_FMUL_R        R1, R1, R5, CTRL_WAIT(2, 1)
        S_FMUL_R        R2, R2, R6, CTRL_WAIT(4, 1)
        S_FMUL_R        R3, R3, R7, CTRL_WAIT(8, 6)

        S_F2F_F16_F32   R0, R0, CTRL_WR(0, 1)
        S_F2F_F16_F32   R1, R1, CTRL_WR(1, 1)
        S_F2F_F16_F32   R2, R2, CTRL_WR(2, 1)
        S_F2F_F16_F32   R3, R3, CTRL_WR(3, 4)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R2, R2, 0x5410, R3, CTRL_WAIT(12, 6)

        S_STG_E         R10, (_db*64 + 0), R0, CTRL_RD(4, 2)
        S_STG_E         R10, (_db*64 + 8), R2, CTRL_RD(4, 2)
        %assign _db (_db + 1)
    %endrep
    S_NOP               CTRL_WAIT(16, 1)
.%1_skip:
%endmacro

; ============================================================================
; k_attn_gate_256_fa2_k8v4_32_sm70
;   cbuf0 ABI:
;     0x160 u64 out_f16_va     ([B, 12, 256] f16)
;     0x168 u64 qg_f32_va      ([B, 6144] f32: h*512+0..255 raw Q, +256..511 gate)
;     0x170 u64 q_norm_va      ([256] f32)
;     0x178 u64 kv_k_q8_va     ([max_seq, 2, 256] s8)
;     0x180 u64 kv_k_sc_va     ([max_seq, 2, 4]   f32)
;     0x188 u64 kv_v_fp4_va    ([max_seq, 2, 128] u8)
;     0x190 u64 kv_v_sc_va     ([max_seq, 2, 8]   f16)
;     0x198 u64 state_va       ([+0]=start_pos, [+16]=B)
;     0x1a0 u64 rope_cos_va    ([max_seq, 32] f32)
;     0x1a8 u64 rope_sin_va    ([max_seq, 32] f32)
;     0x1b0 u32 kv_start_imm   (0 for full causal attention; <= start_pos)
;     0x1b8 u64 v_mu_va        (optional [2, 256] f32; 0 -> uncentered)
; ============================================================================
align 256
k_attn_gate_256_fa2_k8v4_32_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)      ; raw ctaid.x (0..11)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)      ; raw ctaid.y
    S_S2R               R20, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R14, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x19c, CTRL_ALU(6)
    S_LDG_E             R50, R14, 0,  CTRL_WR(4, 1)         ; start_pos (temp in R50)
    S_LDG_E             R54, R14, 16, CTRL_WR(4, 2)         ; B (persistent R54)

    S_SHF_R_U32_I       R21, R0, 5, CTRL_WAIT(1, 1)         ; warp_id (0..3)
    S_SHF_R_U32_I       R37, R0, 3, CTRL_ALU(6)             ; tid >> 3 (0..15)

    ; Guard B == 0
    S_ISETP_U32_I       CMP_EQ, P0, R54, 0, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; --- Paired reverse-causal CTA mapping (exact bijection for all B >= 1) ---
    S_IADD3_I           R3, R54, -1, RZ, CTRL_ALU(6)        ; B - 1
    S_SHF_R_U32_I       R4, R3,  5,  CTRL_ALU(6)            ; (B - 1) >> 5
    S_IADD3_I           R4, R4,  1,  RZ, CTRL_ALU(6)        ; N_q
    S_IMAD_I            R5, R4,  12, RZ, CTRL_ALU(1)        ; G = N_q * 12
    S_IMAD_I            R6, R2,  12, R1, CTRL_WAIT(6, 6)    ; g = ctaid.y*12 + ctaid.x

    S_ISETP_U32_R       CMP_GE, P0, R6, R5, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_I           R7, R5, -1, RZ, CTRL_ALU(6)         ; G - 1
    S_ISUB_R            R7, R7, R6, CTRL_ALU(1)             ; rev = G - 1 - g
    S_IADD3_I           R8, R5, -160, RZ, CTRL_ALU(1)       ; G - 160
    S_ISETP_U32_I       CMP_GT, P0, R5, 160, CTRL_YLD(13)
    S_SEL_R             R8, R8, RZ, P0, CTRL_ALU(6)         ; rem_tail = max(0, G-160)
    S_IADD3_I           R9, R6, -80, RZ, CTRL_ALU(6)        ; g - 80
    S_IADD3_R           R8, R8, R9, RZ, CTRL_ALU(1)         ; paired
    S_ISETP_U32_I       CMP_GE, P1, R6, 80,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R6, 160, CTRL_YLD(13)
    S_SEL_R             R9, R8, R7, P1, CTRL_ALU(6)
    S_SEL_R             R9, R9, R7, P2, CTRL_ALU(6)         ; lin

    S_MOV_I             R10, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9, 0xAAAAAAAB, R10, CTRL_ALU(6)
    S_SHF_R_U32_I       R23, R11, 3, CTRL_ALU(6)            ; q_blk (temp in R23)
    S_IMAD_I            R12, R23, 12, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R9, R12, CTRL_ALU(6)           ; h (persistent R22)

    ; max_kv_cta (R25) = start_pos + min(q_blk*32 + 31, B - 1)
    S_SHL_I             R13, R23, 5, CTRL_ALU(6)            ; q_row_base = q_blk * 32
    S_IADD3_I           R14, R13, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R14, R3, CTRL_YLD(13)
    S_SEL_R             R14, R14, R3, P0, CTRL_ALU(6)
    S_IADD3_R           R25, R50, R14, RZ, CTRL_ALU(6)      ; max_kv_cta

    ; ========================================================================
    ; Phase 1: Fused Q-Norm(256) + RoPE64 + *0.0625f -> smem_Q (0x0000..0x3FFF)
    ; ========================================================================
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; q_norm_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R20, 4, R6, CTRL_WAIT(8, 6)
    %assign _k 0
    %rep 8
        S_LDG_E         (42+_k), R6, (_k*128), CTRL_WR(0, 1)
        %assign _k (_k + 1)
    %endrep

    S_SHF_R_U32_I       R74, R20, 3, CTRL_ALU(1)            ; l_c16 = lane >> 3
    S_LOP3_I            R75, R20, 6, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8,  R20, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R75, R75, 1, CTRL_ALU(1)            ; l_sub = (lane & 6) << 1
    S_ISETP_U32_I       CMP_EQ, P3, R8, 0, CTRL_YLD(13)     ; P3 = even lane

    S_NOP               CTRL_WAIT(1, 1)                     ; wait q_norm load (bar 0)

    S_MOV_C0            R66, 0x168, CTRL_ALU(1)             ; qg_f32_va
    S_MOV_C0            R67, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R68, 0x1a0, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R69, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R70, 0x1a8, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R71, 0x1ac, CTRL_ALU(6)

    S_IMAD_I            R9,  R22, 512, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R66, R9,  4, R66, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R68, R20, 4, R68, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R70, R20, 4, R70, CTRL_ALU(6)

    S_SHL_I             R72, R21, 3, CTRL_ALU(6)            ; r_smem = w * 8
    S_IADD3_R           R73, R13, R72, RZ, CTRL_ALU(1)      ; t0 = q_row_base + w * 8
    S_MOV_I             R76, 8, CTRL_ALU(6)

.k8v4_fa2_p1_lp:
    S_ISETP_U32_R       CMP_LT, P0, R73, R54, CTRL_YLD(13)
    S_BRA               .k8v4_fa2_p1_zero, PRED_NP0, CTRL_ALU(5)

    S_IADD3_R           R2, R50, R73, RZ, CTRL_ALU(1)       ; pos = start_pos + t
    S_MOV_I             R3, 24576, CTRL_ALU(6)              ; 6144 * 4 bytes
    S_IMAD_WIDE_U32_R   R4, R73, R3, R66, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R2,  128, R68, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R2,  128, R70, CTRL_ALU(6)

    S_LDG_E             R64, R6, 0, CTRL_WR(4, 1)           ; cos (bar 4)
    S_LDG_E             R65, R8, 0, CTRL_WR(4, 1)           ; sin (bar 4)
    %assign _k 0
    %rep 8
        %if _k == 7
            S_LDG_E     (56+_k), R4, (_k*128), CTRL_WR(0, 2)
        %else
            S_LDG_E     (56+_k), R4, (_k*128), CTRL_WR(0, 1)
        %endif
        %assign _k (_k + 1)
    %endrep

    S_FMUL_R            R0, R56, R56, CTRL_WAIT(1, 6)
    S_FFMA_R            R0, R57, R57, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R58, R58, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R59, R59, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R60, R60, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R61, R61, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R62, R62, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R63, R63, R0, CTRL_ALU(6)
    K8V4_WARP_SUM_F32  R0, R1
    S_FMUL_I            R0, R0, K8V4_F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R0, R0, K8V4_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)
    S_FMUL_I            R0, R0, K8V4_F32_INV_SQRT256, CTRL_WAIT(1, 6)

    %assign _k 0
    %rep 8
        S_FMUL_R        (56+_k), (56+_k), R0, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 8
        S_FMUL_R        (56+_k), (56+_k), (42+_k), CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)

    S_FMUL_R            R10, R56, R64, CTRL_WAIT(16, 1)     ; x0 * cos (wait bar 4)
    S_FMUL_R            R11, R56, R65, CTRL_ALU(6)          ; x0 * sin
    S_FFMA_NEGA_R       R56, R57, R65, R10, CTRL_ALU(1)     ; x0*cos - x1*sin
    S_FFMA_R            R57, R57, R64, R11, CTRL_ALU(6)     ; x0*sin + x1*cos

    S_F2F_F16_F32       R56, R56, CTRL_WR(0, 1)
    S_F2F_F16_F32       R57, R57, CTRL_WR(1, 1)
    S_F2F_F16_F32       R58, R58, CTRL_WR(2, 1)
    S_F2F_F16_F32       R59, R59, CTRL_WR(3, 4)
    S_SHFL_BFLY         R0, R56, 1, CTRL_WR_WAIT(4, 1, 1)
    S_SHFL_BFLY         R1, R57, 1, CTRL_WR_WAIT(4, 2, 1)
    S_SHFL_BFLY         R2, R58, 1, CTRL_WR_WAIT(4, 4, 1)
    S_SHFL_BFLY         R3, R59, 1, CTRL_WR_WAIT(4, 8, 2)

    S_F2F_F16_F32       R60, R60, CTRL_WR(0, 1)
    S_F2F_F16_F32       R61, R61, CTRL_WR(1, 1)
    S_F2F_F16_F32       R62, R62, CTRL_WR(2, 1)
    S_F2F_F16_F32       R63, R63, CTRL_WR(3, 4)

    S_PRMT_I            R56, R56, 0x5410, R0, CTRL_WAIT(16, 1)
    S_PRMT_I            R57, R57, 0x5410, R1, CTRL_ALU(1)
    S_PRMT_I            R58, R58, 0x5410, R2, CTRL_ALU(1)
    S_PRMT_I            R59, R59, 0x5410, R3, CTRL_ALU(1)

    S_SHFL_BFLY         R0, R60, 1, CTRL_WR_WAIT(4, 1, 1)
    S_SHFL_BFLY         R1, R61, 1, CTRL_WR_WAIT(4, 2, 1)
    S_SHFL_BFLY         R2, R62, 1, CTRL_WR_WAIT(4, 4, 1)
    S_SHFL_BFLY         R3, R63, 1, CTRL_WR_WAIT(4, 8, 2)

    S_PRMT_I            R60, R60, 0x5410, R0, CTRL_WAIT(16, 1)
    S_PRMT_I            R61, R61, 0x5410, R1, CTRL_ALU(1)
    S_PRMT_I            R62, R62, 0x5410, R2, CTRL_ALU(1)
    S_PRMT_I            R63, R63, 0x5410, R3, CTRL_ALU(2)
    S_BRA               .k8v4_fa2_p1_store, PRED_PT, CTRL_ALU(5)

.k8v4_fa2_p1_zero:
    %assign _k 0
    %rep 8
        S_MOV_I         (56+_k), 0, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep

.k8v4_fa2_p1_store:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_LOP3_I            R4, R72, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R72, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R5,  1, CTRL_ALU(6)
    S_LOP3_R            R4, R4, R5, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R4, R74, R4, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R4, R4,  4, CTRL_ALU(1)
    S_SHL_I             R5, R72, 9, CTRL_ALU(6)
    S_IADD3_R           R4, R5, R4, R75, CTRL_ALU(6)        ; addr_even
    S_LOP3_I            R5, R4, 64, LOP3_XOR, CTRL_ALU(6)   ; addr_odd

    S_STS               R4, 0,   R56, CTRL_RD(5, 1), PRED_P3
    S_STS               R4, 128, R58, CTRL_RD(5, 1), PRED_P3
    S_STS               R4, 256, R60, CTRL_RD(5, 1), PRED_P3
    S_STS               R4, 384, R62, CTRL_RD(5, 1), PRED_P3
    S_STS               R5, 0,   R57, CTRL_RD(5, 1), PRED_P3
    S_STS               R5, 128, R59, CTRL_RD(5, 1), PRED_P3
    S_STS               R5, 256, R61, CTRL_RD(5, 1), PRED_P3
    S_STS               R5, 384, R63, CTRL_RD(5, 2), PRED_P3

    S_IADD3_I           R72, R72, 1,  RZ, CTRL_WAIT(32, 1)
    S_IADD3_I           R73, R73, 1,  RZ, CTRL_ALU(1)
    S_IADD3_I           R76, R76, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P1, R76, 0, CTRL_YLD(13)
    S_BRA               .k8v4_fa2_p1_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Phase 2: Zero O[0..63] (R56..R119), init m/l, precompute SMEM & Q8 ptrs
    ; ========================================================================
    %assign _oi 56
    %rep 64
        S_MOV_I         _oi, K8V4_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    S_MOV_R             R19, R50, CTRL_ALU(1)               ; save start_pos
    S_MOV_I             R50, K8V4_F32_NEG_1E20, CTRL_ALU(1) ; m0
    S_MOV_I             R51, K8V4_F32_NEG_1E20, CTRL_ALU(1) ; m2
    S_MOV_I             R52, K8V4_F32_ZERO,     CTRL_ALU(1) ; l0
    S_MOV_I             R53, K8V4_F32_ZERO,     CTRL_ALU(1) ; l2
    S_MOV_C0            R24, 0x1b0,              CTRL_ALU(6) ; bc_start = kv_start_imm (0 default)

    S_LOP3_I            R0, R20, 1, LOP3_AND, CTRL_ALU(1)   ; l01
    S_LOP3_I            R1, R20, 3, LOP3_AND, CTRL_ALU(1)   ; l03
    S_SHF_R_U32_I       R2, R20, 4, CTRL_ALU(1)             ; bit4
    S_SHF_R_U32_I       R3, R20, 2, CTRL_ALU(6)
    S_LOP3_I            R3, R3,  3, LOP3_AND, CTRL_ALU(6)   ; qp

    ; q_row_0 (R55) = q_blk*32 + w*8 + bit4*4 + l01 (consumes temp q_blk in R23!)
    S_SHL_I             R4,  R23, 5, CTRL_ALU(1)
    S_IMAD_I            R5,  R21, 8, R0, CTRL_ALU(6)
    S_IMAD_I            R5,  R2,  4, R5, CTRL_ALU(6)
    S_IADD3_R           R55, R4,  R5, RZ, CTRL_ALU(6)       ; q_row_0 (persistent R55)
    S_IADD3_R           R26, R19, R55, RZ, CTRL_ALU(6)      ; q_pos_0 (persistent R26)
    S_IADD3_I           R27, R26, 2,  RZ, CTRL_ALU(1)       ; q_pos_2 (persistent R27)

    S_IMAD_I            R8, R2,  4, R1, CTRL_ALU(6)         ; li = bit4*4 + l03 (0..7)
    S_IMAD_I            R6, R21, 8, R8, CTRL_ALU(1)         ; row_Q
    S_IMAD_I            R7, R3,  8, R8, CTRL_ALU(6)         ; row_K

    ; q_lds_base_0 (R28) = (row_Q << 9) + (s(row_Q) << 4)
    S_LOP3_I            R9,  R6, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R6, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R10, 1, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 4, CTRL_ALU(1)
    S_SHL_I             R10, R6, 9, CTRL_ALU(6)
    S_IADD3_R           R28, R10, R9, RZ, CTRL_ALU(1)

    ; k_lds_base_0 (R29) = 0x4000 + (row_K << 9) + (s(row_K) << 4)
    S_LOP3_I            R9,  R7, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R7, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R10, 1, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 4, CTRL_ALU(1)
    S_SHL_I             R10, R7, 9, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R29, R10, R9, RZ, CTRL_ALU(1)

    ; p_lds_base (R35), p_swz_mask (R36)
    S_SHL_I             R9,  R6, 6, CTRL_ALU(1)
    S_LOP3_I            R10, R6, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R6, 4, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R35, R9, 0x4000, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, R11, 2, CTRL_ALU(6)
    S_LOP3_R            R36, R10, R11, LOP3_XOR, CTRL_ALU(1)

    ; k_sts_addr (R30): r_k0 = R37 (0..15), c16_lane = lane & 7 (0..7)
    S_LOP3_I            R12, R20, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R37, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R37, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R10, 1, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R9,  R12, R9, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 4, CTRL_ALU(1)
    S_SHL_I             R10, R37, 9, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R30, R10, R9, RZ, CTRL_ALU(1)

    ; v_sts_lo (R31), v_sts_hi (R32)
    S_LOP3_I            R9,  R37, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R37, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R10, R10, 2, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_OR, CTRL_ALU(1)
    S_SHL_I             R11, R12, 1, CTRL_ALU(6)
    S_LOP3_R            R9,  R11, R9, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 3, CTRL_ALU(1)
    S_SHL_I             R10, R37, 9, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 0x6000, RZ, CTRL_ALU(6)
    S_IADD3_R           R31, R10, R9, RZ, CTRL_ALU(6)
    S_LOP3_I            R32, R31, 8, LOP3_XOR, CTRL_ALU(1)

    ; v_lds_even (R33), v_lds_odd (R34)
    S_LOP3_I            R9,  R1, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R1, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R10, R10, 2, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_OR, CTRL_ALU(1)
    S_SHL_I             R11, R3, 1, CTRL_ALU(6)
    S_LOP3_R            R11, R11, R2, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R9,  R11, R9, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 3, CTRL_ALU(1)
    S_SHL_I             R10, R1, 9, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 0x6000, RZ, CTRL_ALU(6)
    S_IADD3_R           R33, R10, R9, RZ, CTRL_ALU(6)
    S_LOP3_I            R34, R33, 64, LOP3_XOR, CTRL_ALU(1)

    ; Persistent R23 = kh (0 if h < 6 else 1)
    ; K_q8  offset = r_k0*512 + kh*256 + (lane&7)*8; V_fp4 offset = K_q8_off >> 1
    S_ISETP_U32_I       CMP_GE, P0, R22, 6, CTRL_ALU(1)
    S_MOV_I             R13, 256, CTRL_ALU(1)
    S_MOV_I             R23, 1,   CTRL_YLD(12)
    S_SEL_R             R13, R13, RZ, P0, CTRL_ALU(1)       ; kh * 256
    S_SEL_R             R23, R23, RZ, P0, CTRL_ALU(6)       ; kh (persistent R23)
    S_IMAD_I            R14, R37, 512, R13, CTRL_ALU(6)
    S_IMAD_I            R14, R12, 8,   R14, CTRL_ALU(6)     ; K_q8 byte offset (<= 7992)
    S_SHF_R_U32_I       R15, R14, 1, CTRL_ALU(1)            ; V_fp4 byte offset (<= 3996)

    S_MOV_C0            R38, 0x178, CTRL_ALU(1)             ; kv_k_q8_va
    S_MOV_C0            R39, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x188, CTRL_ALU(1)             ; kv_v_fp4_va
    S_MOV_C0            R41, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R14, 1,   R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R15, 1,   R40, CTRL_ALU(6)
    ; 64-bit advance by bc_start * {512 (K_q8), 256 (V_fp4)}
    S_IMAD_WIDE_U32_I   R38, R24, 512, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R24, 256, R40, CTRL_ALU(6)

    ; Empty-range guard if kv_start_imm > max_kv_cta: suppress +v_mu & store exact 0.0h
    S_ISETP_U32_R       CMP_GT, P0, R24, R25, CTRL_YLD(13)
    S_BRA               .k8v4_fa2_ep_empty, PRED_P0, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 3: Main Causal Q8_0_64 KV Loop (bc_start = kv_start, +32, <= max_kv_cta)
    ;   Entire loop body kept strictly < 768 slots (12 KiB GV100 L0I$ cliff!)
    ; ========================================================================
.k8v4_fa2_kv_lp:
    ; --- 3a. Load & unpack K[32, 256] Q8_0_64 -> smem_K (0x4000..0x7FFF, 2 halves) ---
    S_MOV_R             R42, R38, CTRL_ALU(1)
    S_MOV_R             R43, R39, CTRL_ALU(1)
    S_IADD3_R           R16, R24, R37, RZ, CTRL_ALU(1)      ; k_pos0 = bc_start + r_k0
    S_MOV_R             R17, R30, CTRL_ALU(1)               ; k_sts_cur = k_sts_addr
    S_MOV_I             R123, 0,  CTRL_ALU(6)               ; half_idx = 0

.k8v4_fa2_k_hlp:
    K8V4_FA2_LOAD_UNPACK_HALF 0, 0x180

    S_ISETP_U32_I       CMP_NE, P1, R123, 0, CTRL_YLD(13)
    S_BRA               .k8v4_fa2_k_done, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R123, 1, CTRL_ALU(1)
    S_MOV_I             R18,  1, CTRL_ALU(1)
    S_IADD3_I           R16, R16, 16,   RZ, CTRL_ALU(1)
    S_IADD3_I           R17, R17, 8192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R18, 8192, R42, CTRL_ALU(6)    ; +16 rows * 512 B (64-bit)
    S_BRA               .k8v4_fa2_k_hlp, PRED_PT, CTRL_ALU(5)

.k8v4_fa2_k_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- 3b. S[8, 32] = Q[8, 256] @ K[32, 256]^T (4 groups x 8 k8-steps) ---
    %assign _si 42
    %rep 8
        S_MOV_I         _si, K8V4_F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep
    S_MOV_R             R16, R28, CTRL_ALU(1)               ; q_cur
    S_MOV_R             R17, R29, CTRL_ALU(1)               ; k_cur
    S_MOV_I             R18, 4,   CTRL_ALU(6)               ; grp_cnt = 4

.k8v4_fa2_qkt_grp:
    S_LDS_128           R0, R16, 0, CTRL_WR(0, 1)
    S_LDS_128           R4, R17, 0, CTRL_WR(0, 2)

    %assign _c 0
    %rep 8
        %if (_c & 1) == 0
            %if _c < 7
                S_LOP3_I    R122, R16, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R123, R17, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                %if _c == 0
                    S_LDS_128   R8,  R122, 0, CTRL_WR(1, 1)
                %else
                    S_LDS_128   R8,  R122, 0, CTRL_WR_WAIT(1, 8, 1)
                %endif
                S_LDS_128   R12, R123, 0, CTRL_WR(1, 2)
            %endif
            K8V4_HMMA_RC4  42, 0, 4, CTRL_WAIT(1, 2), CTRL_ALU(2)
            %if _c < 6
                K8V4_HMMA_RC4 42, 2, 6, CTRL_ALU(2),  CTRL_RD(2, 2)
            %else
                K8V4_HMMA_RC4 42, 2, 6, CTRL_ALU(2),  CTRL_ALU(2)
            %endif
        %else
            %if _c < 7
                S_LOP3_I    R120, R16, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R121, R17, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                S_LDS_128   R0,  R120, 0, CTRL_WR_WAIT(0, 4, 1)
                S_LDS_128   R4,  R121, 0, CTRL_WR(0, 2)
            %endif
            K8V4_HMMA_RC4  42, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
            %if _c < 7
                K8V4_HMMA_RC4 42, 10, 14, CTRL_ALU(2), CTRL_RD(3, 2)
            %else
                K8V4_HMMA_RC4 42, 10, 14, CTRL_ALU(2), CTRL_WR(3, 2)
            %endif
        %endif
        %assign _c (_c + 1)
    %endrep

    S_IADD3_I           R16, R16, 128, RZ, CTRL_WAIT(8, 1)
    S_IADD3_I           R17, R17, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R18, -1,  RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .k8v4_fa2_qkt_grp, PRED_P0, CTRL_ALU(5)

    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    ; --- 3c. Causal Mask (kv_pos <= q_pos) + Online Softmax ---
    S_SHF_R_U32_I       R0, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R1, R20, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R6, R0,  8, R1, CTRL_ALU(6)
    S_IADD3_R           R6, R24, R6, RZ, CTRL_ALU(6)        ; k_col_0
    S_IADD3_I           R7, R6,  1,  RZ, CTRL_ALU(1)        ; k_col_1
    S_IADD3_I           R8, R6,  4,  RZ, CTRL_ALU(1)        ; k_col_4
    S_IADD3_I           R9, R6,  5,  RZ, CTRL_ALU(1)        ; k_col_5
    S_MOV_I             R10, K8V4_F32_NEG_1E20, CTRL_ALU(6)

    K8V4_FA2_MASK4         R26, R42, R43, R46, R47
    K8V4_FA2_MASK4         R27, R44, R45, R48, R49

    K8V4_FA2_SOFTMAX_ROW   R42, R43, R46, R47, R50, R52, 0
    K8V4_FA2_SOFTMAX_ROW   R44, R45, R48, R49, R51, R53, 2

    ; --- 3d. Store P[32, 32] FP16 -> smem_P (0x4000..0x47FF, 0-way STS.32) ---
    S_BAR_SYNC          CTRL_ALU(6)

    S_F2F_F16_F32       R0, R42, CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, R43, CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, R46, CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, R47, CTRL_WR(3, 4)

    S_SHF_R_U32_I       R8,  R20, 4, CTRL_ALU(1)
    S_LOP3_I            R9,  R20, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R11, R20, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R12, R21, 8, R9, CTRL_ALU(6)
    S_IMAD_I            R12, R8,  4, R12, CTRL_ALU(1)
    S_SHL_I             R10, R10, 1, CTRL_ALU(6)
    S_LOP3_R            R10, R10, R8, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R12, R12, 6, CTRL_ALU(1)
    S_SHL_I             R11, R11, 1, CTRL_ALU(6)
    S_SHL_I             R10, R10, 3, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R12, R12, R10, R11, CTRL_ALU(6)     ; addr_r0_c0
    S_LOP3_I            R13, R12, 8, LOP3_XOR, CTRL_ALU(1)  ; addr_r0_c4
    S_IADD3_I           R14, R12, 128, RZ, CTRL_ALU(6)
    S_LOP3_I            R14, R14, 16, LOP3_XOR, CTRL_ALU(6) ; addr_r2_c0
    S_LOP3_I            R15, R14, 8,  LOP3_XOR, CTRL_ALU(1) ; addr_r2_c4

    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R1, R2, 0x5410, R3, CTRL_WAIT(12, 1)

    S_F2F_F16_F32       R4, R44, CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, R45, CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, R48, CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, R49, CTRL_WR(3, 4)

    S_STS               R12, 0, R0, CTRL_RD(5, 1)
    S_STS               R13, 0, R1, CTRL_RD(5, 1)

    S_PRMT_I            R2, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R3, R6, 0x5410, R7, CTRL_WAIT(12, 6)

    S_STS               R14, 0, R2, CTRL_RD(5, 1)
    S_STS               R15, 0, R3, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; drain P STS bar 5

    ; --- 3e/3f. Half-tiled V Q8_0_64 unpack + O[8,256] += P[8,16] @ V[16,256] ---
    S_MOV_R             R42, R40, CTRL_ALU(1)
    S_MOV_R             R43, R41, CTRL_ALU(1)
    S_IADD3_R           R16, R24, R37, RZ, CTRL_ALU(1)      ; k_pos0
    S_MOV_I             R123, 0,  CTRL_ALU(6)               ; half_idx = 0

.k8v4_fa2_v_hlp:
    S_ISETP_U32_R       CMP_LE, P0, R16, R25, CTRL_ALU(1)       ; P0 = in-bounds KV row
    S_LOP3_I            R7, R20, 4, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R7, R7,  1, CTRL_ALU(6)                 ; sub2 = ((lane&4) >> 1) in {0, 2}
    S_IMAD_I            R7, R23, 16, R7, CTRL_ALU(1)            ; kh*16 + sub2
    S_MOV_C0            R14, 0x190, CTRL_ALU(1)                 ; kv_v_sc_va ([max_seq,2,8] f16)
    S_MOV_C0            R15, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R16, 32, R14, CTRL_ALU(6)          ; + uint64(k_pos) * 32
    S_IMAD_WIDE_U32_I   R14, R7,  1,  R14, CTRL_ALU(6)          ; >= 6c before LDG, >26c after ISETP

    S_LDG_E             R2,  R42, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R3,  R42, 32, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R4,  R42, 64, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R5,  R42, 96, CTRL_WR(0, 2), PRED_P0
    S_LDG_E_U16         R44, R14, 0,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_U16         R45, R14, 4,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_U16         R46, R14, 8,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_U16         R47, R14, 12, CTRL_WR(1, 2), PRED_P0

    S_NOP               CTRL_WAIT(3, 1)                         ; wait V data (0) + f16 scales (1)
    S_MOV_I             R2,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R3,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R4,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R5,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R44, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R45, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R46, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R47, 0, CTRL_ALU(1), PRED_NP0

    S_IADD3_I           R12, R31, -128, RZ, CTRL_ALU(1)
    S_IADD3_I           R13, R32, -128, RZ, CTRL_ALU(1)
    S_MOV_I             R48, 4,   CTRL_ALU(1)                   ; 4 g=64 pairs = 256 dims
    S_MOV_I             R49, K8V4_F16X2_16384, CTRL_ALU(6)

.k8v4_fa2_vn_lp:
    K8V4_FA2_UNPACK_8_E2M1 R2, R44, R49
    S_IADD3_I           R12, R12, 128, RZ, CTRL_ALU(1)          ; rd_bar 4 already drained
    S_IADD3_I           R13, R13, 128, RZ, CTRL_ALU(6)
    S_STS_64            R12, 0, R8,  CTRL_RD(4, 2)
    S_STS_64            R13, 0, R10, CTRL_RD(4, 2)
    S_MOV_R             R2,  R3,  CTRL_ALU(1)
    S_MOV_R             R3,  R4,  CTRL_ALU(1)
    S_MOV_R             R4,  R5,  CTRL_ALU(1)
    S_MOV_R             R44, R45, CTRL_ALU(1)
    S_MOV_R             R45, R46, CTRL_ALU(1)
    S_MOV_R             R46, R47, CTRL_ALU(1)
    S_IADD3_I           R48, R48, -1,  RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P3, R48, 0, CTRL_YLD(13)
    S_BRA               .k8v4_fa2_vn_lp, PRED_P3, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_WAIT(16, 6)

    S_MOV_R             R120, R33, CTRL_ALU(1)              ; v_lds_even
    S_MOV_R             R121, R34, CTRL_ALU(1)              ; v_lds_odd
    S_SHL_I             R122, R123, 2, CTRL_ALU(1)          ; k4p = 0 (half 0) or 4 (half 1)
    S_MOV_I             R19,  4,   CTRL_ALU(6)              ; 4 k4-steps = 16 KV rows

.k8v4_fa2_pv_k4_lp:
    S_LOP3_R            R18, R36, R122, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R18, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R18, R35, R18, RZ, CTRL_ALU(6)

    S_LDS_64            R0,  R18,  0,   CTRL_WR_WAIT(0, 4, 1) ; wait prev HMMA rd_bar 2
    S_LDS_64            R2,  R120, 0,   CTRL_WR(0, 1)
    S_LDS_64            R4,  R121, 0,   CTRL_WR(0, 1)
    S_LDS_64            R6,  R120, 128, CTRL_WR(0, 1)
    S_LDS_64            R8,  R121, 128, CTRL_WR(0, 2)

    S_LDS_64            R10, R120, 256, CTRL_WR(1, 1)
    S_LDS_64            R12, R121, 256, CTRL_WR(1, 1)
    S_LDS_64            R14, R120, 384, CTRL_WR(1, 1)
    S_LDS_64            R16, R121, 384, CTRL_WR(1, 2)

    K8V4_HMMA_RR4      56,  0, 2,  CTRL_WAIT(1, 2), CTRL_ALU(2)
    K8V4_HMMA_RR4      64,  0, 4,  CTRL_ALU(2),     CTRL_ALU(2)
    K8V4_HMMA_RR4      72,  0, 6,  CTRL_ALU(2),     CTRL_ALU(2)
    K8V4_HMMA_RR4      80,  0, 8,  CTRL_ALU(2),     CTRL_ALU(2)

    K8V4_HMMA_RR4      88,  0, 10, CTRL_WAIT(2, 2), CTRL_ALU(2)
    K8V4_HMMA_RR4      96,  0, 12, CTRL_ALU(2),     CTRL_ALU(2)
    K8V4_HMMA_RR4      104, 0, 14, CTRL_ALU(2),     CTRL_ALU(2)
    K8V4_HMMA_RR4      112, 0, 16, CTRL_ALU(2),     CTRL_RD(2, 2)

    S_IADD3_I           R120, R120, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R121, R121, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R122, R122, 1,    RZ, CTRL_ALU(1)
    S_IADD3_I           R19,  R19,  -1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R19, 0, CTRL_YLD(13)
    S_BRA               .k8v4_fa2_pv_k4_lp, PRED_P0, CTRL_ALU(5)

    S_NOP               CTRL_WAIT(4, 1)                     ; drain final HMMA rd_bar 2

    ; CTA-uniform check for half 1 (skip if already did half 1 OR bc_start + 16 > max_kv_cta)
    S_ISETP_U32_I       CMP_NE, P1, R123, 0, CTRL_ALU(1)
    S_IADD3_I           R18, R24, 16, RZ, CTRL_YLD(12)
    S_BRA               .k8v4_fa2_skip_h1, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P2, R18, R25, CTRL_YLD(13)
    S_BRA               .k8v4_fa2_skip_h1, PRED_P2, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_I             R123, 1, CTRL_ALU(1)
    S_MOV_I             R19,  1, CTRL_ALU(1)
    S_IADD3_R           R16, R18, R37, RZ, CTRL_ALU(6)      ; k_pos1 = bc_start + 16 + r_k0
    S_IMAD_WIDE_U32_I   R42, R19, 4096, R42, CTRL_ALU(6)    ; +16 rows * 256 B (64-bit)
    S_BRA               .k8v4_fa2_v_hlp, PRED_PT, CTRL_ALU(5)

.k8v4_fa2_skip_h1:
    ; --- 3g. Advance bc_start += 32, kv_k/v_q8_ptr += 16384 (32 * 512 B, 64-bit) ---
    S_MOV_I             R18, 1, CTRL_ALU(1)
    S_IADD3_I           R24, R24, 32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R18, 16384, R38, CTRL_ALU(1)   ; K_q8  += 32 * 512 B
    S_IMAD_WIDE_U32_I   R40, R18, 8192,  R40, CTRL_ALU(6)   ; V_fp4 += 32 * 256 B
    S_ISETP_U32_R       CMP_LE, P4, R24, R25, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .k8v4_fa2_kv_lp, PRED_P4, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 4: Epilogue ((O / l + mu[kh, d]) * sigmoid(gate) -> FP16 out_f16)
    ; ========================================================================
    S_MOV_C0            R48, 0x1b8, CTRL_ALU(1)             ; v_mu_va lo
    S_MOV_C0            R49, 0x1bc, CTRL_ALU(2)             ; v_mu_va hi
    S_BRA               .k8v4_fa2_epilogue, PRED_PT, CTRL_ALU(5)

.k8v4_fa2_ep_empty:
    S_MOV_I             R52, K8V4_F32_ONE, CTRL_ALU(1)
    S_MOV_I             R53, K8V4_F32_ONE, CTRL_ALU(1)
    S_MOV_I             R48, 0, CTRL_ALU(1)                 ; suppress +mu when n_kv == 0
    S_MOV_I             R49, 0, CTRL_ALU(1)

.k8v4_fa2_epilogue:
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    S_MUFU              MUFU_RCP, R52, R52, CTRL_WR(0, 1)   ; inv_l0
    S_MUFU              MUFU_RCP, R53, R53, CTRL_WR(1, 2)   ; inv_l2

    S_MOV_C0            R14, 0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x168, CTRL_ALU(1)             ; qg_f32_va
    S_MOV_C0            R17, 0x16c, CTRL_ALU(1)

    S_LOP3_R            R28, R48, R49, LOP3_OR, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R1, R20, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_ALU(1)     ; P4 = (v_mu_va != 0 && non-empty)
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R19, R0, 8, R1, CTRL_ALU(6)         ; d_base = qp*8 + (lane & 2)
    S_IMAD_I            R29, R23, 256, R19, CTRL_ALU(6)     ; kh*256 + d_base
    S_IMAD_WIDE_U32_I   R46, R29, 4, R48, CTRL_WAIT(3, 6)   ; &v_mu[kh, d_base] (wait RCP 0,1)

    K8V4_FA2_EP_ROW        k8v4ep0, 0, 0, R52
    K8V4_FA2_EP_ROW        k8v4ep2, 2, 2, R53

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    K8V4_PAD_256        k_attn_gate_256_fa2_k8v4_32_sm70

; Clobbers: R32..R47, R82..R83, R84..R85, P1, P2. Preserves R76..R81 pointers.
; Args: p_base_reg, unique_label_suffix
%macro K8V4_FAV_ISSUE_KV_PREFETCH 2
    S_ISUB_R            R84, R51, %1, CTRL_ALU(6)       ; rem = p_end_cta - p_base (>= 1)
    S_ISETP_U32_I       CMP_LT, P1, R55, 8, CTRL_YLD(13) ; warp_id < 8? (warp-uniform!)
    S_BRA               .k8v4_pf_chk8_%2, PRED_NP1, CTRL_ALU(5)

    ; Warps 0..7 (tid 0..255): 2x16B K_q8 (B0), 2x16B V_q8 (B1), 2x4B V_sc (B1)
    S_SHF_R_U32_I       R85, R53, 4, CTRL_ALU(6)        ; p_loc = tid >> 4 (0..15)
    S_ISETP_U32_R       CMP_LT, P1, R85, R84, CTRL_ALU(1) ; p_loc < rem
    S_IADD3_I           R85, R85, 16, RZ, CTRL_ALU(6)   ; p_loc + 16
    S_ISETP_U32_R       CMP_LT, P2, R85, R84, CTRL_ALU(1) ; p_loc + 16 < rem
    ; Zero targets before predicated LDGs (hides predicate latency >= 12c!)
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_ALU(1)
    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(1)
    S_MOV_I             R40, 0, CTRL_ALU(1)
    S_MOV_I             R41, 0, CTRL_ALU(1)
    S_MOV_I             R44, 0, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(1)
    S_MOV_I             R82, 0, CTRL_ALU(1)
    S_MOV_I             R83, 0, CTRL_ALU(2)             ; P1, P2 >= 14c!
    S_LDG_E_128_EF      R32, R76, 0,    CTRL_WR(0, 1), PRED_P1 ; K_q8[p_loc] (B0)
    S_LDG_E_128_EF      R36, R76, 8192, CTRL_WR(0, 2), PRED_P2 ; K_q8[p_loc+16] (B0)
    S_LDG_E_64_EF       R40, R78, 0,    CTRL_WR(1, 1), PRED_P1 ; V_fp4[p_loc] 8B (B1)
    S_LDG_E_64_EF       R44, R78, 4096, CTRL_WR(1, 1), PRED_P2 ; V_fp4[p_loc+16] 8B (B1)
    S_LDG_E_U16         R82, R80, 0,    CTRL_WR(1, 1), PRED_P1 ; V_sc[p_loc,g32] f16 (B1)
    S_LDG_E_U16         R83, R80, 512,  CTRL_WR(1, 2), PRED_P2 ; V_sc[p_loc+16,g32] f16 (B1)
    S_BRA               .k8v4_pf_done_%2, PRED_PT, CTRL_ALU(5)

.k8v4_pf_chk8_%2:
    S_ISETP_U32_I       CMP_EQ, P1, R55, 8, CTRL_YLD(13) ; warp_id == 8? (warp-uniform!)
    S_BRA               .k8v4_pf_done_%2, PRED_NP1, CTRL_ALU(5)

    ; Warp 8 (lanes 0..31): K_sc[0..31, 0..3] normal L1-cached 128-bit load (B0)
    S_ISETP_U32_R       CMP_LT, P1, R54, R84, CTRL_ALU(1) ; lane < rem
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_YLD(10)            ; P1 >= 14c!
    S_LDG_E_128         R32, R76, 0, CTRL_WR(0, 2), PRED_P1

.k8v4_pf_done_%2:
%endmacro



; Exact 64-dim (8x k8) QK^T group accumulate using double-buffered LDS.128 ping-pong
; Args: acc_base8, q_imm_off, k_imm_off, sk_reg, loop_lbl
; Expects: R84 = q_row_dh_base, R85 = k_row_dh_base, R86 = t_qp (0..7)
; Uses: R60..R67 (buf 0), R68..R75 (buf 1), R88 = k8, R89..R91 = addr/tmp, B0 & B1
%macro K8V4_FAV_QK_GROUP_64 5
    ; Zero accumulator (8 regs)
    S_MOV_I             (%1+0), 0, CTRL_ALU(1)
    S_MOV_I             (%1+1), 0, CTRL_ALU(1)
    S_MOV_I             (%1+2), 0, CTRL_ALU(1)
    S_MOV_I             (%1+3), 0, CTRL_ALU(1)
    S_MOV_I             (%1+4), 0, CTRL_ALU(1)
    S_MOV_I             (%1+5), 0, CTRL_ALU(1)
    S_MOV_I             (%1+6), 0, CTRL_ALU(1)
    S_MOV_I             (%1+7), 0, CTRL_ALU(1)
    S_MOV_I             R88, 0, CTRL_ALU(6)             ; k8 = 0, 2, 4, 6

    ; Issue first prefetch k8=0 into buf0 (R60..R63 = Q, R64..R67 = K) on B0
    S_SHF_R_U32_2R      R89, RZ, 28, R86, CTRL_ALU(1)   ; (0 ^ t_qp) << 4
    S_SHF_R_U32_2R      R90, RZ, 28, %4,  CTRL_ALU(4)   ; (0 ^ sk) << 4
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)
    S_LDS_128           R60, R89, %2, CTRL_WR(0, 1)
    S_LDS_128           R64, R90, %3, CTRL_WR(0, 2)

.%5_lp:
    ; Compute k8+1 addr in R91 / R89? Keep R89, R90 live until B0 waited!
    ; Issue k8+1 into buf1 (R68..R75) on B1 using dedicated addr waits: wait B0 first so R89,R90 free,
    ; wait: better compute k8+1 into R89/R90 right after wait B0, BEFORE HMMA on buf0 -> overlaps B1 behind 8 HMMA steps!
    S_IADD3_I           R91, R88, 1, RZ, CTRL_WAIT(1, 4) ; wait B0 (buf0 ready, R89/R90 free!)
    S_LOP3_R            R89, R91, R86, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R90, R91, %4,  LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R89, RZ, 28, R89, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(4)
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)
    S_LDS_128           R68, R89, %2, CTRL_WR(1, 1)     ; k8+1 Q -> buf1 (B1)
    S_LDS_128           R72, R90, %3, CTRL_WR(1, 2)     ; k8+1 K -> buf1 (B1)

    ; 8 HMMA STEPs on buf0 (k4 = 2*k8, 2*k8+1) hiding buf1 LDS latency!
    K8V4_HMMA_RC4        %1, R60, R64, CTRL_ALU(2), CTRL_ALU(2)
    K8V4_HMMA_RC4        %1, R62, R66, CTRL_ALU(2), CTRL_ALU(2)

    S_IADD3_I           R88, R88, 2, RZ, CTRL_ALU(4)    ; k8 += 2
    S_ISETP_U32_I       CMP_LT, P0, R88, 8, CTRL_WAIT(2, 4) ; wait B1 (buf1 ready, R89/R90 free!)
    S_LOP3_R            R89, R88, R86, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R90, R88, %4,  LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R89, RZ, 28, R89, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(4)
    S_IADD3_R           R89, R84, R89, RZ, CTRL_ALU(1)
    S_IADD3_R           R90, R85, R90, RZ, CTRL_ALU(6)  ; P0 >= 21c!
    S_LDS_128           R60, R89, %2, CTRL_WR(0, 1), PRED_P0 ; next k8 Q -> buf0 (B0)
    S_LDS_128           R64, R90, %3, CTRL_WR(0, 2), PRED_P0 ; next k8 K -> buf0 (B0)

    ; 8 HMMA STEPs on buf1 (k4 = 2*k8+2, 2*k8+3) hiding next buf0 LDS latency!
    K8V4_HMMA_RC4        %1, R68, R72, CTRL_ALU(2), CTRL_ALU(2)
    K8V4_HMMA_RC4        %1, R70, R74, CTRL_ALU(2), CTRL_ALU(2)

    S_BRA               .%5_lp, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 1)                 ; 0-cyc no-op at exit (clears static B0)
%endmacro

; ============================================================================
; k_fa_verify_hmma_k8v4_sm70
; ============================================================================
align 256
k_fa_verify_hmma_k8v4_sm70:
    ; --- Phase 0: Thread/CTA IDs, Parameters & Split-K Slice ---
    S_S2R               R53, SR_TID_X,   CTRL_WR(0, 1)  ; tid (0..383)
    S_S2R               R56, SR_CTAID_X, CTRL_WR(1, 1)  ; kh  (0..1)
    S_S2R               R84, SR_CTAID_Y, CTRL_WR(2, 1)  ; split_id
    S_S2R               R54, SR_LANEID,  CTRL_WR(3, 1)  ; lane (0..31)

    S_MOV_C0            R86, 0x190, CTRL_ALU(1)         ; state_va lo
    S_MOV_C0            R87, 0x194, CTRL_ALU(1)         ; state_va hi
    S_MOV_C0            R52, 0x19c, CTRL_ALU(1)         ; start_pos_imm
    S_MOV_C0            R85, 0x1a0, CTRL_ALU(1)         ; B_imm
    S_MOV_C0            R88, 0x198, CTRL_ALU(6)         ; split_k

    S_LOP3_R            R89, R86, R87, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R88, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R89, 0, CTRL_YLD(12)
    S_LDG_E             R52, R86, 0,  CTRL_WR(4, 1), PRED_P0 ; start_pos (B4)
    S_LDG_E             R85, R86, 16, CTRL_WR(4, 2), PRED_P0 ; B (B4)
    S_SEL_I             R88, R88, 32, P1, CTRL_WAIT(15, 6)   ; split_k (0->32), wait B0..B3

    S_SHF_R_U32_I       R55, R53, 5, CTRL_ALU(1)        ; warp_id (0..11)
    S_ISETP_U32_I       CMP_EQ, P0, R85, 0, CTRL_WAIT_YLD(16, 13) ; wait B4!
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R85, 8, CTRL_YLD(13)
    S_SEL_I             R85, R85, 8, P0, CTRL_ALU(6)    ; clamp B <= 8

    ; max_end (R89) = start_pos + B; chunk (R90) = max(16, ceil(max_end / split_k))
    ; Matches k_flash_decode_q8_0_64_red_sm70 bit-for-bit!
    S_IADD3_R           R89, R52, R85, RZ, CTRL_ALU(4)  ; max_end
    S_IADD3_R           R60, R89, R88, RZ, CTRL_ALU(4)  ; max_end + split_k
    S_IADD3_I           R60, R60, -1,  RZ, CTRL_ALU(4)  ; n_adj = max_end + split_k - 1
    S_IADD3_I           R61, R60, 0x4b400000, RZ, CTRL_ALU(1)
    S_IADD3_I           R62, R88, 0x4b400000, RZ, CTRL_ALU(6) ; IADD3->FP32 >= 6c
    S_FADD_I            R61, R61, 0xcb400000, CTRL_ALU(1)     ; float(n_adj)
    S_FADD_I            R62, R62, 0xcb400000, CTRL_ALU(6)     ; float(split_k)
    S_MUFU              MUFU_RCP, R62, R62, CTRL_WR(0, 4)     ; rcp(split_k) (B0)
    S_FMUL_R            R61, R61, R62, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        R90, R61, CTRL_WR(1, 4)               ; q = round(n_adj/sk) (B1)
    S_IMAD_R            R63, R90, R88, RZ, CTRL_WAIT(2, 6)    ; q * sk
    S_ISETP_U32_R       CMP_GT, P0, R63, R60, CTRL_YLD(13)
    S_IADD3_I           R90, R90, -1, RZ, CTRL_ALU(6), PRED_P0
    S_IADD3_I           R61, R90, 1,  RZ, CTRL_ALU(6)         ; q + 1
    S_IMAD_R            R63, R61, R88, RZ, CTRL_ALU(6)        ; (q+1) * sk
    S_ISETP_U32_R       CMP_LE, P0, R63, R60, CTRL_YLD(13)
    S_SEL_R             R90, R61, R90, P0, CTRL_ALU(6)        ; exact ceil(max_end/sk)
    S_ISETP_U32_I       CMP_GE, P0, R90, 16, CTRL_YLD(13)
    S_SEL_I             R90, R90, 16, P0, CTRL_ALU(6)         ; chunk >= 16

    S_IMAD_R            R50, R84, R90, RZ, CTRL_ALU(6)        ; p_start = split_id * chunk
    S_ISETP_U32_R       CMP_GE, P0, R50, R89, CTRL_YLD(13)    ; CTA-wide early exit!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_R           R51, R50, R90, RZ, CTRL_ALU(4)        ; p_start + chunk
    S_ISETP_U32_R       CMP_LT, P0, R51, R89, CTRL_YLD(13)
    S_SEL_R             R51, R51, R89, P0, CTRL_ALU(4)        ; p_end_cta = min(p_start+chunk, max_end)

    ; Save {B, split_k, split_id, p_start} in SMEM 0xFAC0 (tid == 0)
    S_MOV_R             R60, R85, CTRL_ALU(1)           ; B
    S_MOV_R             R61, R88, CTRL_ALU(1)           ; split_k
    S_MOV_R             R62, R84, CTRL_ALU(1)           ; split_id
    S_MOV_R             R63, R50, CTRL_ALU(1)           ; p_start
    S_ISETP_U32_I       CMP_EQ, P0, R53, 0, CTRL_YLD(12)
    S_STS_128           RZ, K8V4_FAV_SMEM_META, R60, CTRL_RD(5, 2), PRED_P0

    ; --- Cooperative Q_f32 -> clamped Q_f16 Load into SMEM 0x0000..0x5FFF ---
    ; 12 warps x 4 rows = 48 rows (qh_loc = warp_id>>1, t = (warp_id&1)*4 + k)
    ; Swizzle: col16_swiz = lane ^ t (100% 1-way on both STS.128 & QK LDS.128!)
    S_SHF_R_U32_I       R86, R55, 1, CTRL_ALU(1)        ; qh_loc (0..5)
    S_LOP3_I            R87, R55, 1, LOP3_AND, CTRL_ALU(6) ; dh (0..1)
    S_IMAD_I            R88, R56, 6, R86, CTRL_ALU(1)   ; qh = kh*6 + qh_loc (0..11)
    S_IMAD_I            R87, R87, 4, RZ,  CTRL_ALU(1)   ; t_base = dh * 4 (0 or 4)
    S_MOV_I             R72, K8V4_F32_F16_MAX, CTRL_ALU(1) ; +65504.0f
    S_MOV_I             R73, K8V4_F32_F16_MIN, CTRL_ALU(1) ; -65504.0f
    S_MOV_I             R84, 0, CTRL_WAIT(32, 6)        ; k = 0..3, drain meta STS B5

.k8v4_fav_qlp:
    S_ISETP_U32_I       CMP_GE, P0, R84, 4, CTRL_YLD(13)
    S_BRA               .k8v4_fav_qdone, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R89, R87, R84, RZ, CTRL_ALU(6)  ; t = t_base + k (0..7)
    S_ISETP_U32_R       CMP_LT, P0, R89, R85, CTRL_ALU(1) ; t < B? (warp-uniform!)
    S_MOV_I             R68, 0, CTRL_ALU(1)
    S_MOV_I             R69, 0, CTRL_ALU(1)
    S_MOV_I             R70, 0, CTRL_ALU(1)
    S_MOV_I             R71, 0, CTRL_YLD(10)            ; P0 >= 14c
    S_BRA               .k8v4_fav_qst, PRED_NP0, CTRL_ALU(5)

    ; 64-bit Q pointer: q_f32_va + (t*3072 + qh*256 + lane*8) * 4
    S_IMAD_I            R90, R89, 3072, RZ, CTRL_ALU(4)
    S_IMAD_I            R90, R88, 256, R90, CTRL_ALU(4)
    S_IMAD_I            R90, R54, 8,   R90, CTRL_ALU(1)
    S_MOV_C0            R76, 0x168, CTRL_ALU(1)
    S_MOV_C0            R77, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R90, 4, R76, CTRL_ALU(6)
    S_LDG_E_128         R60, R76, 0,  CTRL_WR(0, 1)     ; q[0..3] (B0)
    S_LDG_E_128         R64, R76, 16, CTRL_WR(4, 2)     ; q[4..7] (B4; distinct from F2F B0..B3!)
    S_NOP               CTRL_WAIT(1, 1)
    K8V4_CLAMP_PACK4_F16 R60, R61, R62, R63, R68, R69, R72, R73
    S_NOP               CTRL_WAIT(16, 1)
    K8V4_CLAMP_PACK4_F16 R64, R65, R66, R67, R70, R71, R72, R73

.k8v4_fav_qst:
    ; q_sm_off = (qh_loc * 8 + t) * 512 + ((lane ^ t) << 4)
    S_IMAD_I            R90, R86, 8, R89, CTRL_ALU(1)
    S_LOP3_R            R91, R54, R89, LOP3_XOR, CTRL_ALU(6) ; col16_swiz = lane ^ t
    S_SHF_R_U32_2R      R90, RZ, 23, R90, CTRL_ALU(1)        ; row * 512
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(4)        ; col16_swiz * 16
    S_IADD3_R           R90, R90, R91, RZ, CTRL_ALU(6)
    S_STS_128           R90, K8V4_FAV_SMEM_Q, R68, CTRL_RD(5, 2)
    S_IADD3_I           R84, R84, 1, RZ, CTRL_WAIT(32, 6)    ; wait B5 before next k
    S_BRA               .k8v4_fav_qlp, PRED_PT, CTRL_ALU(5)

.k8v4_fav_qdone:
    ; Initialize FP32 O[0..31] = 0, softmax state, unpack constants
    %assign _oi 0
    %rep 32
        S_MOV_I         _oi, K8V4_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R48, K8V4_F32_NEG_INF, CTRL_ALU(1) ; m_row = -inf
    S_MOV_I             R49, K8V4_F32_ZERO,    CTRL_ALU(1) ; l_part = 0.0f
    S_MOV_I             R58, K8V4_F16X2_8,     CTRL_ALU(1) ; +8.0h
    S_MOV_I             R59, K8V4_F16X2_NEG_9, CTRL_ALU(1) ; -9.0h
    S_MOV_I             R76, 0, CTRL_ALU(1)
    S_MOV_I             R77, 0, CTRL_ALU(1)
    S_MOV_I             R78, 0, CTRL_ALU(1)
    S_MOV_I             R79, 0, CTRL_ALU(1)
    S_MOV_I             R80, 0, CTRL_ALU(1)
    S_MOV_I             R81, 0, CTRL_ALU(1)

    ; Initialize persistent 64-bit KV pointers using IMAD.WIDE.U32 directly on p_glob0!
    S_ISETP_U32_I       CMP_LT, P0, R55, 8, CTRL_YLD(13) ; warps 0..7?
    S_BRA               .k8v4_fav_ptr_w8, PRED_NP0, CTRL_ALU(5)

    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)        ; p_loc = tid >> 4 (0..15)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4) ; vec16 = tid & 15
    S_IADD3_R           R84, R50, R84, RZ, CTRL_ALU(1)  ; p_glob0 = p_start + p_loc
    S_SHF_R_U32_I       R86, R85, 1, CTRL_ALU(6)        ; g32 = vec16 >> 1 (0..7)
    S_IMAD_I            R87, R56, 256, RZ, CTRL_ALU(1)  ; kh * 256
    S_IMAD_I            R88, R56, 16,  RZ, CTRL_ALU(4)  ; kh * 16
    S_IMAD_I            R87, R85, 16, R87, CTRL_ALU(6)  ; loc_k_q8  = kh*256 + vec16*16
    S_SHF_R_U32_I       R89, R87, 1, CTRL_ALU(1)        ; loc_v_fp4 = kh*128 + vec16*8
    S_IMAD_I            R88, R86, 2,  R88, CTRL_ALU(1)  ; loc_v_sc  = kh*16  + g32*2
    S_MOV_C0            R76, 0x170, CTRL_ALU(1)         ; kv_k_q8_va
    S_MOV_C0            R77, 0x174, CTRL_ALU(1)
    S_MOV_C0            R78, 0x180, CTRL_ALU(1)         ; kv_v_fp4_va
    S_MOV_C0            R79, 0x184, CTRL_ALU(1)
    S_MOV_C0            R80, 0x188, CTRL_ALU(1)         ; kv_v_sc_va
    S_MOV_C0            R81, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R84, 512, R76, CTRL_ALU(1) ; + uint64(p_glob0)*512
    S_IMAD_WIDE_U32_I   R78, R84, 256, R78, CTRL_ALU(1) ; + uint64(p_glob0)*256
    S_IMAD_WIDE_U32_I   R80, R84, 32,  R80, CTRL_ALU(4) ; + uint64(p_glob0)*32
    S_IMAD_WIDE_U32_I   R76, R87, 1,   R76, CTRL_ALU(1) ; + loc_k_q8 (64-bit carry!)
    S_IMAD_WIDE_U32_I   R78, R89, 1,   R78, CTRL_ALU(1) ; + loc_v_fp4 (64-bit carry!)
    S_IMAD_WIDE_U32_I   R80, R88, 1,   R80, CTRL_ALU(6) ; + loc_v_sc (64-bit carry!)
    S_BRA               .k8v4_fav_ptr_done, PRED_PT, CTRL_ALU(5)

.k8v4_fav_ptr_w8:
    S_ISETP_U32_I       CMP_EQ, P0, R55, 8, CTRL_YLD(13) ; warp 8?
    S_BRA               .k8v4_fav_ptr_done, PRED_NP0, CTRL_ALU(5)

    S_IADD3_R           R84, R50, R54, RZ, CTRL_ALU(1)  ; p_glob0 = p_start + lane
    S_IMAD_I            R88, R56, 16, RZ, CTRL_ALU(1)   ; kh * 16
    S_MOV_C0            R76, 0x178, CTRL_ALU(1)         ; kv_k_sc_va
    S_MOV_C0            R77, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R84, 32, R76, CTRL_ALU(4)  ; + uint64(p_glob0)*32
    S_IMAD_WIDE_U32_I   R76, R88, 1,  R76, CTRL_ALU(6)  ; + kh * 16 (64-bit carry!)

.k8v4_fav_ptr_done:
    ; Issue Tile-0 KV prefetch BEFORE Q_f16 BAR.SYNC to overlap DRAM latency early!
    K8V4_FAV_ISSUE_KV_PREFETCH R50, t0
    S_BAR_SYNC          CTRL_ALU(6)                     ; Q_f16 & meta visible to CTA

    ; ========================================================================
    ; MAIN INNER KV TILE LOOP (Bc = 32; strictly < 768 slots / 12 KiB L0I$!)
    ; Invariant on entry: p_tile (R50) < p_end_cta (R51); B0 & B1 hold current
    ; tile's prefetched K_q8/K_sc and V_q8/V_sc.
    ; ========================================================================
.k8v4_fav_tilelp:
    ; --- Phase 1: Cooperative 1x Zero-Rounding INT8->FP16 Unpack (0 SHFL!) ---
    S_ISETP_U32_I       CMP_LT, P0, R55, 8, CTRL_YLD(13) ; warps 0..7?
    S_BRA               .k8v4_fav_upk_w8, PRED_NP0, CTRL_ALU(5)

    ; Precompute 1-way swizzled K_f16 & V_f16 SMEM offsets while B0/B1 return
    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)        ; p_loc = tid >> 4 (0..15)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4) ; vec16 = tid & 15
    S_SHF_R_U32_2R      R86, RZ, 23, R84, CTRL_ALU(1)   ; p_loc * 512
    S_SHF_R_U32_2R      R87, RZ, 31, R85, CTRL_ALU(1)   ; c16_0 = vec16 * 2 (0..30)
    S_LOP3_I            R88, R84, 3, LOP3_AND, CTRL_ALU(1)  ; p_loc & 3
    S_SHF_R_U32_I       R89, R84, 1, CTRL_ALU(4)        ; p_loc >> 1
    S_LOP3_I            R89, R89, 4, LOP3_AND, CTRL_ALU(1)  ; (p_loc >> 1) & 4
    S_SHF_R_U32_I       R90, R87, 3, CTRL_ALU(1)        ; c16_0 >> 3
    S_SHF_R_U32_I       R91, R87, 4, CTRL_ALU(4)        ; c16_0 >> 4 (0 or 1)
    S_LOP3_R            R89, R88, R89, LOP3_OR, CTRL_ALU(1) ; s_k = (p&3)|((p>>1)&4)
    S_LOP3_I            R90, R90, 1, LOP3_AND, CTRL_ALU(4)  ; sb_v0 = (c16_0 >> 3) & 1

    ; K_f16 store addrs: R84 = c0, R85 = c1 (R84 ^ 16)
    S_LOP3_R            R84, R87, R90, LOP3_XOR, CTRL_ALU(4) ; c16_0 ^ ((c16_0>>3)&1)
    S_LOP3_R            R84, R84, R89, LOP3_XOR, CTRL_ALU(4) ; cp_k0
    S_SHF_R_U32_2R      R84, RZ, 28, R84, CTRL_ALU(4)        ; cp_k0 << 4
    S_IADD3_R           R84, R86, R84, RZ, CTRL_ALU(4)       ; k_st0
    S_LOP3_I            R85, R84, 16, LOP3_XOR, CTRL_ALU(1)  ; k_st1

    ; V_f16 store addrs: R86..R89 (sub0..sub3)
    S_LOP3_R            R91, R87, R91, LOP3_XOR, CTRL_ALU(4) ; c16_0 ^ (c16_0>>4)
    S_LOP3_R            R91, R91, R88, LOP3_XOR, CTRL_ALU(4) ; cp_v0
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(1)        ; cp_v0 << 4
    S_SHF_R_U32_2R      R90, RZ, 29, R90, CTRL_ALU(4)        ; sb_v0 << 3
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R90, RZ, CTRL_ALU(4)       ; v_st0
    ; R86 holds v_st0 (< 0x2000); v_st1..3 derived via XOR inside K8V4_T14_UNPACK_V_FP4_LOOP

    ; Unpack K_q8 chunk 0 (R32..35 -> R60..67, wait B0) & chunk 1 (R36..39 -> R68..75)
    ; HADD2->STS gap >= 9c: h3->STS0 = 1+1+1+1+5=9c, h7->STS1 = 5+4=9c!
    K8V4_UNPACK16_S8_TO_H2 R32, R60, 1, 5
    S_STS_128           R84, (K8V4_FAV_SMEM_K + 0x0000), R60, CTRL_RD(5, 4)
    S_STS_128           R85, (K8V4_FAV_SMEM_K + 0x0000), R64, CTRL_RD(5, 1)

    K8V4_UNPACK16_S8_TO_H2 R36, R68, 0, 5
    S_STS_128           R84, (K8V4_FAV_SMEM_K + 0x2000), R68, CTRL_RD(5, 4)
    S_STS_128           R85, (K8V4_FAV_SMEM_K + 0x2000), R72, CTRL_RD(5, 2)

    ; Wait B1 (V_fp4 + V_sc f16) & unpack 2x16 dims via compact 4-iter SWAR loop
    K8V4_T14_UNPACK_V_FP4_LOOP k8v4_fav
    S_BRA               .k8v4_fav_kv_ready, PRED_PT, CTRL_ALU(5)

.k8v4_fav_upk_w8:
    S_ISETP_U32_I       CMP_EQ, P0, R55, 8, CTRL_YLD(13) ; warp 8?
    S_BRA               .k8v4_fav_kv_ready, PRED_NP0, CTRL_ALU(5)

    ; Transpose K_sc[32][4] -> K_sc_t[4][32] for 0-way 4x LDS.64 (0 bank conflicts!)
    S_SHF_R_U32_2R      R84, RZ, 30, R54, CTRL_WAIT(1, 6) ; lane * 4, wait B0!
    S_STS               R84, (K8V4_FAV_SMEM_KSC + 0x000), R32, CTRL_RD(5, 1)
    S_STS               R84, (K8V4_FAV_SMEM_KSC + 0x080), R33, CTRL_RD(5, 1)
    S_STS               R84, (K8V4_FAV_SMEM_KSC + 0x100), R34, CTRL_RD(5, 1)
    S_STS               R84, (K8V4_FAV_SMEM_KSC + 0x180), R35, CTRL_RD(5, 2)

.k8v4_fav_kv_ready:
    S_NOP               CTRL_WAIT(35, 1)                ; drain B0|B1|B5 on all CFG paths
    S_BAR_SYNC          CTRL_ALU(6)                     ; BAR #1: K_f16, V_f16, K_sc ready!

    ; --- Phase 2: QK^T via HMMA.884.F32.F32.RC (ZERO SHFL, exact FP32 K_sc!) ---
    ; R84 = q_row_dh_base, R85 = k_row_dh_base, R86 = t_qp, R87 = s_k0
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)        ; lane >> 2
    S_LOP3_I            R86, R54, 3, LOP3_AND, CTRL_ALU(1) ; lane & 3
    S_SHF_R_U32_I       R89, R54, 4, CTRL_ALU(1)        ; lane >> 4
    S_SHF_R_U32_I       R90, R55, 1, CTRL_ALU(1)        ; qh_loc = warp_id >> 1
    S_LOP3_I            R91, R55, 1, LOP3_AND, CTRL_ALU(3) ; dh = warp_id & 1 (R89->IMAD=6c!)
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(1) ; qp = (lane >> 2) & 3
    S_IMAD_I            R86, R89, 4, R86, CTRL_ALU(6)   ; t_qp = (lane&3)|((lane>>4)<<2)
    S_IMAD_I            R84, R90, 8, R86, CTRL_ALU(1)   ; qh_loc*8 + t_qp
    S_IMAD_I            R85, R88, 8, R86, CTRL_ALU(6)   ; p_k = qp*8 + t_qp
    S_SHF_R_U32_2R      R84, RZ, 23, R84, CTRL_ALU(1)   ; * 512
    S_SHF_R_U32_2R      R89, RZ, 24, R91, CTRL_ALU(1)   ; dh * 256 (16*16B)
    S_LOP3_I            R87, R85, 3, LOP3_AND, CTRL_ALU(1) ; p_k & 3
    S_SHF_R_U32_I       R90, R85, 1, CTRL_ALU(1)        ; p_k >> 1
    S_SHF_R_U32_2R      R85, RZ, 23, R85, CTRL_ALU(3)   ; p_k * 512 (R90->LOP3=4c!)
    S_LOP3_I            R90, R90, 4, LOP3_AND, CTRL_ALU(1) ; (p_k >> 1) & 4
    S_IADD3_R           R84, R84, R89, RZ, CTRL_ALU(1)  ; q_row_dh_base
    S_IADD3_R           R85, R85, R89, RZ, CTRL_ALU(2)  ; k_row_dh_base
    S_LOP3_R            R87, R87, R90, LOP3_OR, CTRL_ALU(4) ; s_k0

    ; Group g0 = dh*2 + 0 (dims 0..63 of this D-half) -> R32..R39
    K8V4_FAV_QK_GROUP_64     R32, (K8V4_FAV_SMEM_Q + 0), (K8V4_FAV_SMEM_K + 0), R87, fav_g0

    ; Group g1 = dh*2 + 1 (dims 64..127 of this D-half, +128B imm, s_k1 = s_k0^1) -> R40..R47
    S_LOP3_I            R87, R87, 1, LOP3_XOR, CTRL_ALU(4)
    K8V4_FAV_QK_GROUP_64     R40, (K8V4_FAV_SMEM_Q + 128), (K8V4_FAV_SMEM_K + 128), R87, fav_g1

    ; Load FP32 K_sc for both g0 & g1 via 1-way 4x LDS.64 (0 bank conflicts! hides >=24c HMMA lat!)
    ; ksc_base = dh*256 + (qp*8 + (lane&2))*4  (8B-aligned since lane&2 is even!)
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R89, R54, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R91, R55, 1, LOP3_AND, CTRL_ALU(2) ; dh
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(6) ; qp
    S_IMAD_I            R88, R88, 8, R89, CTRL_ALU(6)   ; qp*8 + (lane&2)
    S_SHF_R_U32_2R      R88, RZ, 30, R88, CTRL_ALU(1)   ; * 4
    S_SHF_R_U32_2R      R91, RZ, 24, R91, CTRL_ALU(4)   ; dh * 256
    S_IADD3_R           R88, R88, R91, RZ, CTRL_ALU(6)  ; ksc_base (total 27c >= 24c!)
    S_LDS_64            R60, R88, (K8V4_FAV_SMEM_KSC + 0x00), CTRL_WR(0, 1) ; g0 {ksc0, ksc1}
    S_LDS_64            R62, R88, (K8V4_FAV_SMEM_KSC + 0x10), CTRL_WR(0, 1) ; g0 {ksc4, ksc5}
    S_LDS_64            R64, R88, (K8V4_FAV_SMEM_KSC + 0x80), CTRL_WR(1, 1) ; g1 {ksc0, ksc1}
    S_LDS_64            R66, R88, (K8V4_FAV_SMEM_KSC + 0x90), CTRL_WR(1, 2) ; g1 {ksc4, ksc5}

    ; Scale by 8.0f (= 128 / sqrt(256)) in FP32; store odd-parity copies for 0-conflict FFMA
    S_FMUL_I            R60, R60, K8V4_F32_8, CTRL_WAIT(1, 1)
    S_FMUL_I            R61, R61, K8V4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R62, R62, K8V4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R63, R63, K8V4_F32_8, CTRL_ALU(1)
    S_FMUL_I            R69, R64, K8V4_F32_8, CTRL_WAIT(2, 1) ; g1 ksc0 -> ODD R69!
    S_FMUL_I            R68, R65, K8V4_F32_8, CTRL_ALU(1)     ; g1 ksc1 -> EVEN R68!
    S_FMUL_I            R71, R66, K8V4_F32_8, CTRL_ALU(1)     ; g1 ksc4 -> ODD R71!
    S_FMUL_I            R70, R67, K8V4_F32_8, CTRL_ALU(1)     ; g1 ksc5 -> EVEN R70!

    S_FMUL_R            R32, R32, R60, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R61, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R60, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R61, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R62, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R63, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R62, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R63, CTRL_ALU(1)

    ; Swapped-parity FFMA: R32/R40(E)*R69(O)+R32(E), R33/R41(O)*R68(E)+R33(O) -> 0 bank conflicts!
    S_FFMA_R            R32, R40, R69, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R41, R68, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R42, R69, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R43, R68, R35, CTRL_ALU(1)
    S_FFMA_R            R36, R44, R71, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R45, R70, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R46, R71, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R47, R70, R39, CTRL_ALU(4)

    ; --- Phase 3: Cross-dh Reduction (S_red 6 KiB) + 32-Lane Split Softmax ---
    ; s_off(qh_loc, m0, c0) = (qh_loc*8 + m0)*128 + ((col2 ^ ((m0&1)<<1)) << 3)
    ; s_off(c1) = s_off(c0) ^ 16;  s_off(m1) = s_off(m0) + 256 (0x100)
    S_SHF_R_U32_I       R84, R54, 4, CTRL_ALU(1)        ; is_hi = lane >> 4 (0 or 1)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1) ; dh (0 or 1)
    S_SHF_R_U32_I       R86, R55, 1, CTRL_ALU(1)        ; qh_loc (0..5)
    S_LOP3_I            R87, R54, 1, LOP3_AND, CTRL_ALU(1) ; lane & 1 (= m0 & 1)
    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R89, R54, 2, LOP3_AND, CTRL_ALU(1) ; lane & 2
    S_ISETP_U32_R       CMP_NE, P1, R84, R85, CTRL_ALU(1)  ; P1 = is_partner
    S_ISETP_U32_R       CMP_EQ, P2, R84, R85, CTRL_ALU(1)  ; P2 = is_owner
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(1) ; qp (0..3)
    S_SHF_R_U32_I       R89, R89, 1, CTRL_ALU(5)        ; (lane & 2) >> 1 (R89->IMAD=6c!)
    S_IMAD_I            R90, R84, 4, R87, CTRL_ALU(1)   ; m0 = is_hi*4 + (lane&1)
    S_IMAD_I            R88, R88, 4, R89, CTRL_ALU(4)   ; col2 = qp*4 + ((lane&2)>>1)
    S_IMAD_I            R90, R86, 8, R90, CTRL_ALU(1)   ; qh_loc*8 + m0
    S_SHF_R_U32_2R      R87, RZ, 31, R87, CTRL_ALU(4)   ; (m0 & 1) << 1
    S_LOP3_R            R88, R88, R87, LOP3_XOR, CTRL_ALU(1) ; col2_swiz
    S_SHF_R_U32_2R      R90, RZ, 25, R90, CTRL_ALU(4)   ; * 128
    S_SHF_R_U32_2R      R88, RZ, 29, R88, CTRL_ALU(4)   ; * 8
    S_IADD3_R           R90, R90, R88, RZ, CTRL_ALU(4)  ; s_off0
    S_LOP3_I            R91, R90, 16, LOP3_XOR, CTRL_ALU(6) ; s_off1 (P1,P2 >= 30c!)

    ; Partner half-warp stores its partial S to S_red (0-way bank conflict!)
    S_STS_64            R90, (K8V4_FAV_SMEM_S + 0x000), R32, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R90, (K8V4_FAV_SMEM_S + 0x100), R34, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (K8V4_FAV_SMEM_S + 0x000), R36, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (K8V4_FAV_SMEM_S + 0x100), R38, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)                ; BAR #2: S_red ready & K_f16 FREE!

    ; Owner half-warp loads partner's partial S & accumulates full 256-dim scores
    S_LDS_64            R40, R90, (K8V4_FAV_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R42, R90, (K8V4_FAV_SMEM_S + 0x100), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R44, R91, (K8V4_FAV_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R46, R91, (K8V4_FAV_SMEM_S + 0x100), CTRL_WR(0, 2), PRED_P2
    S_FADD_R            R32, R32, R40, CTRL_WAIT(1, 1), PRED_P2
    S_FADD_R            R33, R33, R41, CTRL_ALU(1), PRED_P2
    S_FADD_R            R34, R34, R42, CTRL_ALU(1), PRED_P2
    S_FADD_R            R35, R35, R43, CTRL_ALU(1), PRED_P2
    S_FADD_R            R36, R36, R44, CTRL_ALU(1), PRED_P2
    S_FADD_R            R37, R37, R45, CTRL_ALU(1), PRED_P2
    S_FADD_R            R38, R38, R46, CTRL_ALU(1), PRED_P2
    S_FADD_R            R39, R39, R47, CTRL_ALU(6), PRED_P2 ; FADD->SHFL >= 6c!

    ; Split m1 to partner half-warp via SHFL.BFLY ^16 -> ALL 32 lanes active (4 EX2/lane)!
    S_SHFL_BFLY         R40, R34, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         R41, R35, 16, CTRL_WR(1, 1)
    S_SHFL_BFLY         R42, R38, 16, CTRL_WR(2, 1)
    S_SHFL_BFLY         R43, R39, 16, CTRL_WR(3, 2)
    ; Select this lane's 4 scores -> R60..R63
    S_FSEL_R            R60, R32, R40, P2, CTRL_WAIT(1, 1)
    S_FSEL_R            R61, R33, R41, P2, CTRL_WAIT(2, 1)
    S_FSEL_R            R62, R36, R42, P2, CTRL_WAIT(4, 1)
    S_FSEL_R            R63, R37, R43, P2, CTRL_WAIT(8, 1)

    ; my_row (R87) = dh*4 + (is_owner ? 0 : 2) + (lane & 1)
    S_SEL_I             R87, RZ, 2, P2, CTRL_ALU(1)     ; 0 if owner, 2 if partner
    S_LOP3_I            R88, R54, 1, LOP3_AND, CTRL_ALU(4)
    S_IADD3_R           R87, R87, R88, RZ, CTRL_ALU(6)
    S_IMAD_I            R87, R85, 4, R87, CTRL_ALU(6)   ; my_row (0..7)

    ; Exact causal + CTA-end mask: end_pos (R88) = min(p_end_cta, start_pos + my_row + 1)
    S_IADD3_R           R88, R52, R87, RZ, CTRL_ALU(4)
    S_IADD3_I           R88, R88, 1,   RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R88, R51, CTRL_YLD(13)
    S_SEL_R             R88, R88, R51, P0, CTRL_ALU(4)  ; end_pos

    ; Lane's 4 global KV positions: p0 = p_tile + qp*8 + (lane&2), p0+1, p0+4, p0+5
    S_SHF_R_U32_I       R89, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R90, R54, 2, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R89, R89, 3, LOP3_AND, CTRL_ALU(6) ; qp (0..3)
    S_IMAD_I            R90, R89, 8, R90, CTRL_ALU(6)      ; c0 (0..30)
    S_IADD3_R           R64, R50, R90, RZ, CTRL_ALU(4)     ; p0
    S_IADD3_I           R65, R64, 1, RZ, CTRL_ALU(1)       ; p1
    S_IADD3_I           R66, R64, 4, RZ, CTRL_ALU(1)       ; p2
    S_IADD3_I           R67, R64, 5, RZ, CTRL_ALU(4)       ; p3
    S_ISETP_U32_R       CMP_LT, P1, R64, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R65, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R66, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R67, R88, CTRL_ALU(1)
    S_MOV_I             R68, K8V4_F32_NEG_INF, CTRL_YLD(11) ; P1..P4 >= 12c!
    S_FSEL_R            R60, R60, R68, P1, CTRL_ALU(1)
    S_FSEL_R            R61, R61, R68, P2, CTRL_ALU(1)
    S_FSEL_R            R62, R62, R68, P3, CTRL_ALU(1)
    S_FSEL_R            R63, R63, R68, P4, CTRL_ALU(6)

    ; Row max across 8 lanes sharing my_row (SHFL.BFLY ^2, ^4, ^8)
    S_FMAX_R            R64, R60, R61, CTRL_ALU(1)
    S_FMAX_R            R65, R62, R63, CTRL_ALU(6)
    S_FMAX_R            R64, R64, R65, CTRL_ALU(6)
    S_SHFL_BFLY         R65, R64, 2, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R65, R64, 4, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R65, R64, 8, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 8)  ; m_tile in R64

    ; Online max update & branchless corr = (m_tile > m_row) ? ex2(max((m_row-m_tile)*LOG2E,-150)) : 1.0f
    S_FSETP_R           CMP_GT, P0, R64, R48, CTRL_ALU(1) ; m_tile > m_row?
    S_FSUB_R            R65, R48, R64, CTRL_ALU(1)        ; m_row - m_tile
    S_MOV_I             R66, K8V4_F32_NEG_150, CTRL_ALU(1) ; -150.0f
    S_MOV_I             R67, K8V4_F32_ONE, CTRL_ALU(2)     ; 1.0f
    S_FMUL_I            R65, R65, K8V4_F32_LOG2E, CTRL_ALU(8)
    S_FMAX_R            R65, R65, R66, CTRL_ALU(8)        ; NaN/-inf -> -150.0f!
    S_MUFU              MUFU_EX2, R65, R65, CTRL_WR(4, 2) ; corr_exp (B4; P0 >= 15c!)
    S_FSEL_R            R48, R64, R48, P0, CTRL_ALU(8)    ; m_row = max(m_row, m_tile) (FSEL->FP32>=6c)

    ; p0..p3 = ex2(fmax((s_i - m_row) * LOG2E, -150.0f)) on distinct SFU barriers B0..B3
    S_FSUB_R            R60, R60, R48, CTRL_ALU(1)
    S_FSUB_R            R61, R61, R48, CTRL_ALU(1)
    S_FSUB_R            R62, R62, R48, CTRL_ALU(1)
    S_FSUB_R            R63, R63, R48, CTRL_ALU(4)
    S_FMUL_I            R60, R60, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R61, R61, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R62, R62, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R63, R63, K8V4_F32_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R60, R60, R66, CTRL_ALU(1)
    S_FMAX_R            R61, R61, R66, CTRL_ALU(1)
    S_FMAX_R            R62, R62, R66, CTRL_ALU(1)
    S_FMAX_R            R63, R63, R66, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R60, R60, CTRL_WR(0, 1) ; p0 (B0)
    S_MUFU              MUFU_EX2, R61, R61, CTRL_WR(1, 1) ; p1 (B1)
    S_MUFU              MUFU_EX2, R62, R62, CTRL_WR(2, 1) ; p2 (B2)
    S_MUFU              MUFU_EX2, R63, R63, CTRL_WR(3, 1) ; p3 (B3)

    ; Wait corr_exp (B4), finalize corr in R68 (EVEN), store corr[qh_loc, my_row] (1 lane/row)
    S_FSEL_R            R68, R65, R67, P0, CTRL_WAIT(16, 1) ; corr (R68 EVEN)
    S_LOP3_I            R91, R54, 14, LOP3_AND, CTRL_ALU(1) ; (lane & 14) == 0?
    S_IMAD_I            R88, R86, 8, R87, CTRL_ALU(5)       ; qh_loc*8 + my_row (R88->SHF=6c!)
    S_ISETP_U32_I       CMP_EQ, P1, R91, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R84, RZ, 30, R88, CTRL_ALU(1)       ; * 4 (corr byte off)
    ; Precompute 1-way swizzled P_f16 store addrs while P1 settles >= 12c!
    ; sw_p = ((my_row >> 1) & 3) ^ ((my_row & 1) << 2)
    S_SHF_R_U32_I       R64, R87, 1, CTRL_ALU(1)
    S_LOP3_I            R65, R87, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R66, R90, 2, CTRL_ALU(1)            ; col8_0 = c0 >> 2
    S_SHF_R_U32_I       R67, R90, 1, CTRL_ALU(1)            ; c0 >> 1
    S_LOP3_I            R64, R64, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R65, RZ, 30, R65, CTRL_ALU(2)       ; (my_row & 1) << 2 (R67->LOP3=4c!)
    S_LOP3_I            R67, R67, 1, LOP3_AND, CTRL_ALU(1)  ; sub4
    S_SHF_R_U32_2R      R88, RZ, 26, R88, CTRL_ALU(2)       ; row * 64
    S_LOP3_R            R64, R64, R65, LOP3_XOR, CTRL_ALU(4) ; sw_p (P1 >= 15c!)
    S_STS               R84, K8V4_FAV_SMEM_CORR, R68, CTRL_RD(5, 1), PRED_P1

    S_LOP3_R            R66, R66, R64, LOP3_XOR, CTRL_ALU(4) ; col8_0 ^ sw_p
    S_SHF_R_U32_2R      R66, RZ, 29, R66, CTRL_ALU(1)        ; * 8
    S_SHF_R_U32_2R      R67, RZ, 30, R67, CTRL_ALU(4)        ; sub4 * 4
    S_IADD3_R           R88, R88, R66, RZ, CTRL_ALU(4)
    S_IADD3_R           R88, R88, R67, RZ, CTRL_ALU(4)       ; p_st0
    S_LOP3_I            R89, R88, 8, LOP3_XOR, CTRL_ALU(1)   ; p_st1

    ; Deferred l_part update (ZERO SHFL inside tile loop! Reduced ONCE in epilogue!)
    S_FADD_R            R64, R60, R61, CTRL_WAIT(3, 1)       ; p0 + p1 (wait B0|B1)
    S_FADD_R            R65, R62, R63, CTRL_WAIT(12, 4)      ; p2 + p3 (wait B2|B3)
    S_FADD_R            R69, R64, R65, CTRL_ALU(4)           ; sum_p -> ODD R69!
    ; {R49(O), R68(E), R69(O)} -> 0 bank conflicts!
    S_FFMA_R            R49, R49, R68, R69, CTRL_ALU(1)      ; l_part = l_part*corr + sum_p

    ; Pack p0..p3 in [0, 1] -> FP16x2 & store to P_f16 (0x6000, aliased over dead K_f16!)
    ; B0..B3 were just drained above -> zero XU barrier reuse!
    S_F2F_F16_F32       R60, R60, CTRL_WR(0, 1)
    S_F2F_F16_F32       R61, R61, CTRL_WR(1, 1)
    S_F2F_F16_F32       R62, R62, CTRL_WR(2, 1)
    S_F2F_F16_F32       R63, R63, CTRL_WR(3, 4)
    S_PRMT_I            R60, R60, 0x5410, R61, CTRL_WAIT(3, 1)
    S_PRMT_I            R62, R62, 0x5410, R63, CTRL_WAIT(12, 6)
    S_STS               R88, K8V4_FAV_SMEM_P, R60, CTRL_RD(5, 1)
    S_STS               R89, K8V4_FAV_SMEM_P, R62, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)                     ; BAR #3: P_f16 & corr ready!

    ; --- Phase 4: Software-Pipelined NEXT-Tile KV Prefetch behind PV! ---
    ; Reuses dead S regs (R32..R47) + B0 & B1 while PV uses ONLY B2 & B3!
    S_IADD3_I           R57, R50, 32, RZ, CTRL_ALU(4)        ; p_next = p_tile + 32
    S_ISETP_U32_R       CMP_LT, P0, R57, R51, CTRL_YLD(13)   ; warp-uniform!
    S_BRA               .k8v4_fav_pv_start, PRED_NP0, CTRL_ALU(5)

    ; 64-bit pointer advance via IMAD.WIDE.U32 (+16384 for q8, +1024 for sc)
    S_MOV_I             R84, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, R55, 8, CTRL_YLD(12)
    S_IMAD_WIDE_U32_I   R76, R84, 16384, R76, CTRL_ALU(1), PRED_P1 ; K_q8  += 32*512
    S_IMAD_WIDE_U32_I   R78, R84, 8192,  R78, CTRL_ALU(1), PRED_P1 ; V_fp4 += 32*256
    S_IMAD_WIDE_U32_I   R80, R84, 1024,  R80, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_I       CMP_EQ, P2, R55, 8, CTRL_YLD(12)
    S_IMAD_WIDE_U32_I   R76, R84, 1024,  R76, CTRL_ALU(6), PRED_P2
    K8V4_FAV_ISSUE_KV_PREFETCH R57, nxt

.k8v4_fav_pv_start:
    ; --- Phase 5: O-Rescale (VOTE.ANY skip when corr == 1.0f!) + PV HMMA.884 ---
    ; STRICTLY uses B2 & B3 only (B0 & B1 remain in-flight for next tile!).
    S_SHF_R_U32_I       R84, R55, 1, CTRL_ALU(1)        ; qh_loc (0..5)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1) ; dh (0..1)
    S_SHF_R_U32_I       R86, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R87, R54, 3, LOP3_AND, CTRL_ALU(1) ; lane & 3
    S_SHF_R_U32_I       R88, R54, 4, CTRL_ALU(1)        ; lane >> 4
    S_LOP3_I            R89, R54, 1, LOP3_AND, CTRL_ALU(1) ; lane & 1
    S_LOP3_I            R86, R86, 3, LOP3_AND, CTRL_ALU(5) ; qp (0..3) (R88,R89->IMAD>=6c!)
    S_IMAD_I            R89, R88, 4, R89, CTRL_ALU(4)   ; m0 = (lane>>4)*4 + (lane&1)
    S_IMAD_I            R90, R84, 8, R89, CTRL_ALU(6)   ; qh_loc*8 + m0
    S_SHF_R_U32_2R      R90, RZ, 30, R90, CTRL_ALU(6)   ; * 4
    S_LDS               R60, R90, (K8V4_FAV_SMEM_CORR + 0), CTRL_WR(2, 1) ; corr_m0 (B2)
    S_LDS               R61, R90, (K8V4_FAV_SMEM_CORR + 8), CTRL_WR(2, 2) ; corr_m1 (B2)

    S_MOV_I             R91, K8V4_F32_ONE, CTRL_WAIT(4, 6) ; wait B2 (IMAD->FP = 6c safe)
    S_FSETP_R           CMP_NE, P1, R60, R91, CTRL_ALU(1) ; corr_m0 != 1.0f?
    S_FSETP_R           CMP_NE, P2, R61, R91, CTRL_YLD(12)
    S_VOTE_ANY          R90, P3, P1, CTRL_YLD(13)         ; any lane needs m0 rescale?
    S_BRA               .k8v4_fav_skip_m0, PRED_NP3, CTRL_ALU(5)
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
.k8v4_fav_skip_m0:
    S_VOTE_ANY          R90, P3, P2, CTRL_YLD(13)         ; any lane needs m1 rescale?
    S_BRA               .k8v4_fav_skip_m1, PRED_NP3, CTRL_ALU(5)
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
.k8v4_fav_skip_m1:
    ; Precompute PV SMEM base addrs (0 XORs needed for V inside PV loop!)
    ; R84 = qh_loc, R85 = dh, R86 = qp, R87 = lane&3, R88 = lane>>4
    S_IMAD_I            R89, R88, 4, R87, CTRL_ALU(4)   ; t_qp (0..7)
    S_IMAD_I            R84, R84, 8, R89, CTRL_ALU(1)   ; qh_loc*8 + t_qp
    S_IMAD_I            R90, R85, 16, RZ, CTRL_ALU(4)   ; dh * 16 (R90->IMAD=4c!)
    S_IMAD_I            R90, R86, 4, R90, CTRL_ALU(4)   ; c16_v = dh*16 + qp*4
    S_SHF_R_U32_2R      R84, RZ, 26, R84, CTRL_ALU(1)   ; p_row_base = (qh_loc*8+t_qp)*64
    S_SHF_R_U32_I       R62, R89, 1, CTRL_ALU(1)
    S_LOP3_I            R63, R89, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R90, R90, R85, LOP3_XOR, CTRL_ALU(1) ; c16_v ^ dh
    S_SHF_R_U32_I       R91, R86, 1, CTRL_ALU(2)        ; qp >> 1
    S_LOP3_I            R62, R62, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R63, RZ, 30, R63, CTRL_ALU(1)
    S_LOP3_R            R90, R90, R87, LOP3_XOR, CTRL_ALU(1) ; cp_v = c16_v^dh^(t_qp&3)
    S_LOP3_I            R91, R91, 1, LOP3_AND, CTRL_ALU(1)   ; (qp >> 1) & 1
    S_SHF_R_U32_2R      R87, RZ, 23, R87, CTRL_ALU(1)        ; (t_qp & 3) * 512
    S_LOP3_R            R85, R62, R63, LOP3_XOR, CTRL_ALU(2) ; sw_p (R91->LOP3=4c!)
    S_LOP3_R            R91, R88, R91, LOP3_XOR, CTRL_ALU(1) ; sb_v = (t_qp>>2)^((qp>>1)&1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(3)        ; cp_v << 4 (R91->SHF=4c!)
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)        ; sb_v << 3
    S_IADD3_R           R86, R87, R90, RZ, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(4)       ; v_ld0
    S_LOP3_I            R87, R86, 16, LOP3_XOR, CTRL_ALU(1)  ; v_ld1
    S_LOP3_I            R88, R86, 32, LOP3_XOR, CTRL_ALU(1)  ; v_ld2
    S_LOP3_I            R89, R86, 48, LOP3_XOR, CTRL_ALU(1)  ; v_ld3
    S_MOV_I             R90, 0, CTRL_ALU(6)                  ; k4 = 0..7

.k8v4_fav_pvlp:
    S_LOP3_R            R91, R90, R85, LOP3_XOR, CTRL_ALU(4) ; k4 ^ sw_p
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)        ; * 8
    S_IADD3_R           R91, R84, R91, RZ, CTRL_ALU(6)       ; p_off
    S_LDS_64            R60, R91, K8V4_FAV_SMEM_P, CTRL_WR(2, 1)  ; P_frag (B2, reused 4x!)
    S_LDS_64            R64, R86, K8V4_FAV_SMEM_V, CTRL_WR(2, 1)  ; V dt=0 (B2)
    S_LDS_64            R66, R87, K8V4_FAV_SMEM_V, CTRL_WR(2, 1)  ; V dt=1 (B2)
    S_LDS_64            R68, R88, K8V4_FAV_SMEM_V, CTRL_WR(3, 1)  ; V dt=2 (B3)
    S_LDS_64            R70, R89, K8V4_FAV_SMEM_V, CTRL_WR(3, 2)  ; V dt=3 (B3)

    K8V4_HMMA_RR4        R0,  R60, R64, CTRL_WAIT(4, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4_HMMA_RR4        R8,  R60, R66, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4_HMMA_RR4        R16, R60, R68, CTRL_WAIT(8, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4_HMMA_RR4        R24, R60, R70, CTRL_ALU(2),     CTRL_ALU(2)

    S_IADD3_I           R86, R86, 2048, RZ, CTRL_ALU(1)      ; +4 rows * 512B
    S_IADD3_I           R87, R87, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R88, R88, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R89, R89, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R90, R90, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R90, 8, CTRL_YLD(13)
    S_BRA               .k8v4_fav_pvlp, PRED_P0, CTRL_ALU(5)

    ; Tile loop step (when p_next >= p_end_cta, Phase 4 skipped LDG -> B0/B1 idle!)
    S_MOV_R             R50, R57, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .k8v4_fav_ep, PRED_NP0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)                          ; BAR #4: protect K_f16/V_f16
    S_BRA               .k8v4_fav_tilelp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 6: Epilogue — Deferred l_row Reduction (ONCE!) + Split-K Stores
    ; ========================================================================
.k8v4_fav_ep:
    ; Deferred l_row butterfly reduction across 8 lanes sharing my_row (covers >=24c HMMA lat!)
    ; CTRL_WAIT(3) is a 0-cycle no-op at exit (Phase 4 skipped prefetch; clears static B0|B1).
    S_SHFL_BFLY         R60, R49, 2, CTRL_WR_WAIT(2, 3, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 4, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 8, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 4)       ; full l_row!

    ; Map -inf m_row (all-masked / all -inf split) to safe F32_NEG_BIG for red kernel
    S_MOV_I             R61, K8V4_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R62, K8V4_F32_NEG_BIG, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P0, R48, R61, CTRL_YLD(12)
    S_FSEL_R            R48, R62, R48, P0, CTRL_ALU(4)

    ; Load {B=R64, split_k=R65, split_id=R66, p_start=R67} from SMEM 0xFAC0
    S_LDS_128           R64, RZ, K8V4_FAV_SMEM_META, CTRL_WR(2, 2)

    S_SHF_R_U32_I       R84, R55, 1, CTRL_ALU(1)             ; qh_loc (0..5)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1)   ; dh (0..1)
    S_SHF_R_U32_I       R86, R54, 4, CTRL_ALU(1)             ; is_hi = lane >> 4
    S_LOP3_I            R87, R54, 1, LOP3_AND, CTRL_ALU(1)   ; lane & 1
    S_LOP3_I            R88, R54, 14, LOP3_AND, CTRL_ALU(4)  ; lane & 14
    S_ISETP_U32_R       CMP_EQ, P1, R86, R85, CTRL_ALU(1)    ; is_owner
    S_ISETP_U32_I       CMP_EQ, P2, R88, 0,   CTRL_ALU(1)    ; 1 lane per my_row
    S_IMAD_I            R89, R56, 6, R84, CTRL_ALU(6)        ; qh = kh*6 + qh_loc (0..11)
    S_SEL_I             R90, RZ, 2, P1, CTRL_ALU(4)          ; 0 or 2
    S_IADD3_R           R90, R90, R87, RZ, CTRL_ALU(6)
    S_IMAD_I            R90, R85, 4, R90, CTRL_WAIT(4, 6)    ; my_row (0..7), wait B2!

    ; Store ml_part[slot] = {m_row, l_row} if (lane&14)==0 && my_row < B && p_start < sp+my_row+1
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)         ; end_pos = start_pos + my_row + 1
    S_ISETP_U32_R       CMP_LT, P3, R90, R64, CTRL_ALU(1)    ; my_row < B
    S_ISETP_U32_R       CMP_LT, P4, R67, R91, CTRL_YLD(12)   ; p_start < end_pos
    S_SEL_I             R72, RZ, 1, P2, CTRL_ALU(1)          ; 0 if P2 else 1
    S_SEL_I             R73, RZ, 1, P3, CTRL_ALU(1)
    S_SEL_I             R74, RZ, 1, P4, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R74, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P5, R72, 0, CTRL_ALU(1)      ; P5 = all 3 true (distinct from m0/m1)!

    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)       ; my_row*12 + qh
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)      ; slot = (row*12+qh)*sk + split_id
    S_MOV_C0            R76, 0x160, CTRL_ALU(1)              ; sk_buf_va
    S_MOV_C0            R77, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R65, 98304, R76, CTRL_ALU(4)    ; + uint64(sk) * 98304
    S_IMAD_WIDE_U32_I   R76, R73, 8,     R76, CTRL_ALU(6)    ; + uint64(slot) * 8 (P5 >= 22c!)
    S_STG_E_64          R76, 0, R48, CTRL_RD(5, 2), PRED_P5

    ; Prepare d0 = dh*128 + qp*32 + (lane&2) for O_part STG.E.64 (8 stores for m0, 8 for m1)
    S_SHF_R_U32_I       R74, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R75, R54, 2, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R74, R74, 3, LOP3_AND, CTRL_ALU(6)   ; qp (0..3)
    S_IMAD_I            R75, R74, 32, R75, CTRL_ALU(4)
    S_IMAD_I            R75, R85, 128, R75, CTRL_ALU(1)      ; d0 (0..254)
    S_IMAD_I            R90, R86, 4, R87, CTRL_ALU(6)        ; m0 = (lane>>4)*4 + (lane&1)

    ; Store row m0 (distinct guard predicate P3 -> 0 WAR on B5!)
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R90, R64, CTRL_ALU(1)    ; m0 < B
    S_ISETP_U32_R       CMP_LT, P2, R67, R91, CTRL_YLD(12)   ; p_start < sp + m0 + 1
    S_SEL_I             R72, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P2, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P3, R72, 0, CTRL_ALU(1)
    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)      ; slot0
    S_MOV_C0            R78, 0x160, CTRL_ALU(1)
    S_MOV_C0            R79, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R78, R73, 1024, R78, CTRL_ALU(4)     ; + uint64(slot0) * 1024
    S_IMAD_WIDE_U32_I   R78, R75, 4,    R78, CTRL_ALU(6)     ; + d0 * 4 (P3 >= 22c!)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_STG_E_64      R78, (_dt*32 + 0),  (_ob+0), CTRL_RD(5, 1), PRED_P3
        S_STG_E_64      R78, (_dt*32 + 16), (_ob+4), CTRL_RD(5, 1), PRED_P3
        %assign _dt (_dt + 1)
    %endrep

    ; Store row m1 = m0 + 2 (dedicated ptr R80:R81 + guard P4 -> 0 MIO addr/pred WAR!)
    S_IADD3_I           R90, R90, 2, RZ, CTRL_ALU(4)         ; m1
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R90, R64, CTRL_ALU(1)    ; m1 < B
    S_ISETP_U32_R       CMP_LT, P2, R67, R91, CTRL_YLD(12)   ; p_start < sp + m1 + 1
    S_SEL_I             R72, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P2, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P4, R72, 0, CTRL_ALU(1)
    S_IMAD_I            R73, R90, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)      ; slot1
    S_MOV_C0            R80, 0x160, CTRL_ALU(1)
    S_MOV_C0            R81, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R80, R73, 1024, R80, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R80, R75, 4,    R80, CTRL_ALU(6)     ; P4 >= 22c!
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

    S_NOP               CTRL_WAIT(32, 1)                     ; drain all STG B5
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    K8V4_PAD_256        k_fa_verify_hmma_k8v4_sm70

; ============================================================================
; 4. k_dlsa_sparse_attn_k8v4_sm70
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
;      0x180 u64 kv_v_fp4_va     ([MAX_SEQ, 2, 128] u8)
;      0x188 u64 kv_v_sc_va      ([MAX_SEQ, 2, 8] f16)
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
%macro K8V4_DLS_ISSUE_SPARSE_PREFETCH 2
    S_ISETP_U32_I       CMP_LE, P0, R55, 8, CTRL_YLD(13)    ; warps 0..8 only!
    S_BRA               .k8v4_spf_done_%2, PRED_NP0, CTRL_ALU(5)

    ; Load meta1 = {n_sel=R68, local_start=R69, max_end=R70, route_base=R71}
    S_LDS_128           R68, RZ, K8V4_DLS_SMEM_META1, CTRL_WR(4, 2)
    S_MOV_I             R64, 0, CTRL_ALU(1)                 ; p_lo
    S_MOV_I             R65, 0, CTRL_ALU(1)                 ; mask_lo
    S_MOV_I             R66, 0, CTRL_ALU(1)                 ; p_hi
    S_MOV_I             R67, 0, CTRL_ALU(1)                 ; mask_hi
    S_MOV_I             R84, 0, CTRL_WAIT(16, 6)            ; s = 0, 1

.k8v4_spf_res_%2:
    S_IADD3_R           R85, %1, R84, RZ, CTRL_ALU(4)       ; ci = ti + s
    S_ISETP_U32_R       CMP_GE, P0, R85, R51, CTRL_YLD(13)  ; ci >= c_end?
    S_BRA               .k8v4_spf_res_nxt_%2, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P0, R85, R68, CTRL_YLD(13)  ; ci < n_sel?
    S_BRA               .k8v4_spf_res_loc_%2, PRED_NP0, CTRL_ALU(5)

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
    S_BRA               .k8v4_spf_res_set_%2, PRED_PT, CTRL_ALU(5)

.k8v4_spf_res_loc_%2:
    S_ISUB_R            R86, R85, R68, CTRL_ALU(4)          ; ci - n_sel
    S_IADD3_R           R86, R69, R86, RZ, CTRL_ALU(4)      ; local_start + (ci-n_sel)
    S_SHF_R_U32_2R      R86, RZ, 28, R86, CTRL_ALU(1)       ; << 4
    S_MOV_I             R87, 0xff, CTRL_ALU(6)

.k8v4_spf_res_set_%2:
    S_ISETP_U32_I       CMP_EQ, P1, R84, 0, CTRL_ALU(6)
    S_SEL_R             R64, R86, R64, P1, CTRL_ALU(1)
    S_SEL_R             R65, R87, R65, P1, CTRL_ALU(1)
    S_SEL_R             R66, R66, R86, P1, CTRL_ALU(1)
    S_SEL_R             R67, R67, R87, P1, CTRL_ALU(4)

.k8v4_spf_res_nxt_%2:
    S_IADD3_I           R84, R84, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R84, 2, CTRL_YLD(13)
    S_BRA               .k8v4_spf_res_%2, PRED_P0, CTRL_ALU(5)

    ; Save {p_lo, mask_lo, p_hi, mask_hi} into ping/pong slot (tid == 0)
    S_LOP3_I            R84, %1, 2, LOP3_AND, CTRL_ALU(4)   ; ti & 2 (0 or 2)
    S_SHF_R_U32_2R      R84, RZ, 29, R84, CTRL_ALU(1)       ; 0 or 16
    S_ISETP_U32_I       CMP_EQ, P0, R53, 0, CTRL_YLD(13)
    S_STS_128           R84, K8V4_DLS_SMEM_TILE0, R64, CTRL_RD(5, 2), PRED_P0
    S_ISETP_U32_I       CMP_LT, P0, R55, 8, CTRL_WAIT_YLD(32, 13)
    S_BRA               .k8v4_spf_w8_%2, PRED_NP0, CTRL_ALU(5)

    ; Warps 0..7: 6 distinct 64-bit KV pointer pairs -> 0 MIO addr WAR!
    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)            ; p_loc (0..15)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4) ; vec16 (0..15)
    S_IADD3_R           R86, R64, R84, RZ, CTRL_ALU(1)      ; pg_lo = p_lo + p_loc
    S_IADD3_R           R87, R66, R84, RZ, CTRL_ALU(1)      ; pg_hi = p_hi + p_loc
    S_SHF_R_U32_I       R88, R85, 1, CTRL_ALU(6)            ; g32 (0..7)
    S_IMAD_I            R89, R56, 256, RZ, CTRL_ALU(1)
    S_IMAD_I            R90, R56, 16,  RZ, CTRL_ALU(4)
    S_IMAD_I            R89, R85, 16, R89, CTRL_ALU(1)      ; loc_k_q8
    S_IMAD_I            R90, R88, 2,  R90, CTRL_ALU(1)      ; loc_v_sc (f16)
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
    S_SHF_R_U32_I       R84, R89, 1, CTRL_ALU(1)            ; loc_v_fp4 = loc_k_q8 >> 1
    S_IMAD_WIDE_U32_I   R76, R86, 512, R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R86, 256, R78, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R80, R86, 32,  R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R87, 512, R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R72, R87, 256, R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R87, 32,  R74, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R76, R89, 1,   R76, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R78, R84, 1,   R78, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R80, R90, 1,   R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R89, 1,   R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R72, R84, 1,   R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R90, 1,   R74, CTRL_ALU(1)
    %assign _zi 32
    %rep 10
        S_MOV_I         _zi, 0, CTRL_ALU(1)
        %assign _zi (_zi + 1)
    %endrep
    S_MOV_I             R44, 0, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(1)
    S_MOV_I             R82, 0, CTRL_ALU(1)
    S_MOV_I             R83, 0, CTRL_ALU(2)                 ; all ptrs/preds >> 12c!
    S_LDG_E_128_EF      R32, R76, 0, CTRL_WR(0, 1), PRED_P1 ; K0 (B0)
    S_LDG_E_128_EF      R36, R62, 0, CTRL_WR(0, 2), PRED_P2 ; K1 (B0)
    S_LDG_E_64_EF       R40, R78, 0, CTRL_WR(1, 1), PRED_P1 ; V0 fp4 8B (B1)
    S_LDG_E_64_EF       R44, R72, 0, CTRL_WR(1, 1), PRED_P2 ; V1 fp4 8B (B1)
    S_LDG_E_U16         R82, R80, 0, CTRL_WR(1, 1), PRED_P1 ; Vsc0 f16 (B1)
    S_LDG_E_U16         R83, R74, 0, CTRL_WR(1, 2), PRED_P2 ; Vsc1 f16 (B1)
    S_BRA               .k8v4_spf_done_%2, PRED_PT, CTRL_ALU(5)

.k8v4_spf_w8_%2:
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

.k8v4_spf_done_%2:
%endmacro

; 64-dim (8x k8) QK^T group accumulate via double-buffered LDS.128 ping-pong
%macro K8V4_DLS_FA_QK_GROUP_64 5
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
    K8V4_HMMA_RC4        %1, R60, R64, CTRL_ALU(2), CTRL_ALU(2)
    K8V4_HMMA_RC4        %1, R62, R66, CTRL_ALU(2), CTRL_ALU(2)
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
    K8V4_HMMA_RC4        %1, R68, R72, CTRL_ALU(2), CTRL_ALU(2)
    K8V4_HMMA_RC4        %1, R70, R74, CTRL_ALU(2), CTRL_ALU(2)
    S_BRA               .%5_lp, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 1)
%endmacro

align 256
k_dlsa_sparse_attn_k8v4_sm70:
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
    K8V4_FLOOR_DIV_U32   R90, R60, R88, R61, R62, R63        ; ceil(max_end / sk)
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
    S_STS_128           RZ, K8V4_FAV_SMEM_META, R60, CTRL_RD(5, 2), PRED_P0

    ; n_work_splits = ceil((start_pos + 1) / chunk_dense) (guaranteed read by all t!)
    S_IADD3_R           R60, R52, R90, RZ, CTRL_WAIT(32, 4) ; sp + 1 + chunk_dense - 1
    K8V4_FLOOR_DIV_U32   R72, R60, R90, R61, R62, R63        ; n_work_splits (>= 1)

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
    S_STS_128           RZ, K8V4_DLS_SMEM_META1, R60, CTRL_RD(5, 2), PRED_P0

    ; total_chunks = n_sel + ((max_end - 1) >> 4) - local_start_chunk + 1
    S_IADD3_I           R74, R89, -1, RZ, CTRL_ALU(4)
    S_SHF_R_U32_I       R74, R74, 4, CTRL_ALU(4)            ; last_chunk
    S_ISUB_R            R74, R74, R61, CTRL_ALU(4)
    S_IADD3_I           R74, R74, 1, RZ, CTRL_ALU(4)        ; n_local_chunks (>= 1)
    S_IADD3_R           R74, R60, R74, RZ, CTRL_WAIT(32, 4) ; total_chunks

    ; Balanced block partition of total_chunks over 0 .. n_work_splits - 1:
    ;   q = floor(total / nw), rem = total - q * nw
    K8V4_FLOOR_DIV_U32   R75, R74, R72, R61, R62, R63        ; q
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
        S_MOV_I         _oi, K8V4_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R48, K8V4_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R49, K8V4_F32_ZERO,    CTRL_ALU(1)
    S_MOV_I             R58, K8V4_F16X2_8,     CTRL_ALU(1)
    S_MOV_I             R59, K8V4_F16X2_NEG_9, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)                         ; meta0 & meta1 visible!

    ; Empty split (total_chunks < n_work_splits or boundary split): skip Q & KV, write identity!
    S_ISETP_U32_R       CMP_GE, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_ep, PRED_P0, CTRL_ALU(5)

    ; --- Cooperative Q_f32 -> clamped Q_f16 Load into SMEM 0x0000..0x5FFF ---
    S_SHF_R_U32_I       R86, R55, 1, CTRL_ALU(1)            ; qh_loc (0..5)
    S_LOP3_I            R87, R55, 1, LOP3_AND, CTRL_ALU(6)  ; dh (0..1)
    S_IMAD_I            R88, R56, 6, R86, CTRL_ALU(1)       ; qh (0..11)
    S_IMAD_I            R87, R87, 4, RZ,  CTRL_ALU(1)       ; t_base (0 or 4)
    S_MOV_I             R72, K8V4_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R73, K8V4_F32_F16_MIN, CTRL_ALU(1)
    S_MOV_I             R84, 0, CTRL_ALU(6)                 ; k = 0..3

.k8v4_dlsa_qlp:
    S_ISETP_U32_I       CMP_GE, P0, R84, 4, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_qdone, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R89, R87, R84, RZ, CTRL_ALU(4)      ; t (0..7)
    S_ISETP_U32_R       CMP_LT, P0, R89, R85, CTRL_ALU(1)
    S_MOV_I             R68, 0, CTRL_ALU(1)
    S_MOV_I             R69, 0, CTRL_ALU(1)
    S_MOV_I             R70, 0, CTRL_ALU(1)
    S_MOV_I             R71, 0, CTRL_YLD(10)
    S_BRA               .k8v4_dlsa_qst, PRED_NP0, CTRL_ALU(5)

    S_IMAD_I            R90, R89, 3072, RZ, CTRL_ALU(4)
    S_IMAD_I            R90, R88, 256, R90, CTRL_ALU(4)
    S_IMAD_I            R90, R54, 8,   R90, CTRL_ALU(1)
    S_MOV_C0            R76, 0x168, CTRL_ALU(1)
    S_MOV_C0            R77, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R90, 4, R76, CTRL_ALU(6)
    S_LDG_E_128         R60, R76, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R64, R76, 16, CTRL_WR(4, 2)
    S_NOP               CTRL_WAIT(1, 1)
    K8V4_CLAMP_PACK4_F16 R60, R61, R62, R63, R68, R69, R72, R73
    S_NOP               CTRL_WAIT(16, 1)
    K8V4_CLAMP_PACK4_F16 R64, R65, R66, R67, R70, R71, R72, R73

.k8v4_dlsa_qst:
    S_IMAD_I            R90, R86, 8, R89, CTRL_ALU(1)
    S_LOP3_R            R91, R54, R89, LOP3_XOR, CTRL_ALU(6)
    S_SHF_R_U32_2R      R90, RZ, 23, R90, CTRL_ALU(1)
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(4)
    S_IADD3_R           R90, R90, R91, RZ, CTRL_ALU(6)
    S_STS_128           R90, K8V4_FAV_SMEM_Q, R68, CTRL_RD(5, 2)
    S_IADD3_I           R84, R84, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .k8v4_dlsa_qlp, PRED_PT, CTRL_ALU(5)

.k8v4_dlsa_qdone:
    ; Issue Tile-0 sparse KV prefetch BEFORE Q_f16 BAR.SYNC!
    K8V4_DLS_ISSUE_SPARSE_PREFETCH R50, t0
    S_BAR_SYNC          CTRL_ALU(6)                         ; Q_f16 & tile0 visible!

    ; ========================================================================
    ; MAIN INNER SPARSE KV TILE LOOP (2 x 16-tok chunks = Bc=32, <= 680 slots!)
    ; ========================================================================
.k8v4_dlsa_tilelp:
    ; --- Phase 1: Cooperative 1x Zero-Rounding INT8->FP16 Unpack (0 SHFL!) ---
    S_ISETP_U32_I       CMP_LT, P0, R55, 8, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_upk_w8, PRED_NP0, CTRL_ALU(5)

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
    ; R86 holds v_st0 (< 0x2000); v_st1..3 derived via XOR inside K8V4_T14_UNPACK_V_FP4_LOOP

    ; Unpack BOTH K0 and K1 via 2-iter loop into R60..R67 (keeps R72..R75 live on B1!)
    S_ISETP_U32_I       CMP_EQ, P5, RZ, 0, CTRL_WAIT(1, 6)  ; P5 = true (half 0), wait B0!
.k8v4_dlsa_kupk_lp:
    K8V4_UNPACK16_S8_TO_H2 R32, R60, 0, 5
    S_STS_128           R84, K8V4_FAV_SMEM_K, R60, CTRL_RD(5, 4)
    S_STS_128           R85, K8V4_FAV_SMEM_K, R64, CTRL_RD(5, 2)
    S_BRA               .k8v4_dlsa_kupk_done, PRED_NP5, CTRL_ALU(5)
    S_MOV_R             R32, R36, CTRL_WAIT(32, 1)          ; drain B5 before half 1
    S_MOV_R             R33, R37, CTRL_ALU(1)
    S_MOV_R             R34, R38, CTRL_ALU(1)
    S_MOV_R             R35, R39, CTRL_ALU(1)
    S_IADD3_I           R84, R84, 0x2000, RZ, CTRL_ALU(1)
    S_IADD3_I           R85, R85, 0x2000, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_YLD(12)     ; P5 = false (half 1)
    S_BRA               .k8v4_dlsa_kupk_lp, PRED_PT, CTRL_ALU(5)
.k8v4_dlsa_kupk_done:

    ; Wait B1 (drains R78:79, R80:81, R72:73, R74:75!) & unpack V FP4-E2M1 (4-iter SWAR loop)
    K8V4_T14_UNPACK_V_FP4_LOOP k8v4_dlsa
    S_BRA               .k8v4_dlsa_kv_ready, PRED_PT, CTRL_ALU(5)

.k8v4_dlsa_upk_w8:
    S_ISETP_U32_I       CMP_EQ, P0, R55, 8, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_kv_ready, PRED_NP0, CTRL_ALU(5)
    S_SHF_R_U32_2R      R84, RZ, 30, R54, CTRL_WAIT(1, 6)
    S_STS               R84, (K8V4_FAV_SMEM_KSC + 0x000), R32, CTRL_RD(5, 1)
    S_STS               R84, (K8V4_FAV_SMEM_KSC + 0x080), R33, CTRL_RD(5, 1)
    S_STS               R84, (K8V4_FAV_SMEM_KSC + 0x100), R34, CTRL_RD(5, 1)
    S_STS               R84, (K8V4_FAV_SMEM_KSC + 0x180), R35, CTRL_RD(5, 2)

.k8v4_dlsa_kv_ready:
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
.k8v4_dlsa_qk_glp:
    K8V4_DLS_FA_QK_GROUP_64  R40, K8V4_FAV_SMEM_Q, K8V4_FAV_SMEM_K, R87, dls_g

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
    S_LDS_64            R64, R88, (K8V4_FAV_SMEM_KSC + 0x00), CTRL_WR(1, 1)
    S_LDS_64            R66, R88, (K8V4_FAV_SMEM_KSC + 0x10), CTRL_WR(1, 2)

    S_FMUL_I            R69, R64, K8V4_F32_8, CTRL_WAIT(2, 1) ; ODD
    S_FMUL_I            R68, R65, K8V4_F32_8, CTRL_ALU(1)     ; EVEN
    S_FMUL_I            R71, R66, K8V4_F32_8, CTRL_ALU(1)     ; ODD
    S_FMUL_I            R70, R67, K8V4_F32_8, CTRL_ALU(4)     ; EVEN
    S_BRA               .k8v4_dlsa_qk_g1, PRED_NP5, CTRL_ALU(5)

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
    S_BRA               .k8v4_dlsa_qk_glp, PRED_PT, CTRL_ALU(5)

.k8v4_dlsa_qk_g1:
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

    S_STS_64            R90, (K8V4_FAV_SMEM_S + 0x000), R32, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R90, (K8V4_FAV_SMEM_S + 0x100), R34, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (K8V4_FAV_SMEM_S + 0x000), R36, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (K8V4_FAV_SMEM_S + 0x100), R38, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; BAR #2

    S_LDS_64            R40, R90, (K8V4_FAV_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R42, R90, (K8V4_FAV_SMEM_S + 0x100), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R44, R91, (K8V4_FAV_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R46, R91, (K8V4_FAV_SMEM_S + 0x100), CTRL_WR(0, 2), PRED_P2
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
    S_LDS_128           R64, R68, K8V4_DLS_SMEM_TILE0, CTRL_WR(4, 1)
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
    S_MOV_I             R68, K8V4_F32_NEG_INF, CTRL_YLD(11)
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
    S_MOV_I             R66, K8V4_F32_NEG_150, CTRL_ALU(1)
    S_MOV_I             R67, K8V4_F32_ONE,     CTRL_ALU(2)
    S_FMUL_I            R65, R65, K8V4_F32_LOG2E, CTRL_ALU(8)
    S_FMAX_R            R65, R65, R66, CTRL_ALU(8)
    S_MUFU              MUFU_EX2, R65, R65, CTRL_WR(4, 2)
    S_FSEL_R            R48, R64, R48, P0, CTRL_ALU(8)

    S_FSUB_R            R60, R60, R48, CTRL_ALU(1)
    S_FSUB_R            R61, R61, R48, CTRL_ALU(1)
    S_FSUB_R            R62, R62, R48, CTRL_ALU(1)
    S_FSUB_R            R63, R63, R48, CTRL_ALU(4)
    S_FMUL_I            R60, R60, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R61, R61, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R62, R62, K8V4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R63, R63, K8V4_F32_LOG2E, CTRL_ALU(6)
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
    S_STS               R84, K8V4_FAV_SMEM_CORR, R68, CTRL_RD(5, 1), PRED_P1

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
    S_STS               R88, K8V4_FAV_SMEM_P, R60, CTRL_RD(5, 1)
    S_STS               R89, K8V4_FAV_SMEM_P, R62, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; BAR #3

    ; --- Phase 4: Software-Pipelined NEXT Sparse Tile Prefetch behind PV! ---
    S_IADD3_I           R57, R50, 2, RZ, CTRL_ALU(4)        ; ti_next = ti + 2
    S_ISETP_U32_R       CMP_LT, P0, R57, R51, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_pv_start, PRED_NP0, CTRL_ALU(5)
    K8V4_DLS_ISSUE_SPARSE_PREFETCH R57, nxt

.k8v4_dlsa_pv_start:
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
    S_LDS               R60, R90, (K8V4_FAV_SMEM_CORR + 0), CTRL_WR(2, 1)
    S_LDS               R61, R90, (K8V4_FAV_SMEM_CORR + 8), CTRL_WR(2, 2)

    S_MOV_I             R91, K8V4_F32_ONE, CTRL_WAIT(4, 6)
    S_FSETP_R           CMP_NE, P1, R60, R91, CTRL_ALU(1)
    S_FSETP_R           CMP_NE, P2, R61, R91, CTRL_YLD(12)
    S_VOTE_ANY          R90, P3, P1, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_skip_m0, PRED_NP3, CTRL_ALU(5)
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
.k8v4_dlsa_skip_m0:
    S_VOTE_ANY          R90, P3, P2, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_skip_m1, PRED_NP3, CTRL_ALU(5)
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
.k8v4_dlsa_skip_m1:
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

.k8v4_dlsa_pvlp:
    S_LOP3_R            R91, R90, R85, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)
    S_IADD3_R           R91, R84, R91, RZ, CTRL_ALU(6)
    S_LDS_64            R60, R91, K8V4_FAV_SMEM_P, CTRL_WR(2, 1)
    S_LDS_64            R64, R86, K8V4_FAV_SMEM_V, CTRL_WR(2, 1)
    S_LDS_64            R66, R87, K8V4_FAV_SMEM_V, CTRL_WR(2, 1)
    S_LDS_64            R68, R88, K8V4_FAV_SMEM_V, CTRL_WR(3, 1)
    S_LDS_64            R70, R89, K8V4_FAV_SMEM_V, CTRL_WR(3, 2)

    K8V4_HMMA_RR4        R0,  R60, R64, CTRL_WAIT(4, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4_HMMA_RR4        R8,  R60, R66, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4_HMMA_RR4        R16, R60, R68, CTRL_WAIT(8, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4_HMMA_RR4        R24, R60, R70, CTRL_ALU(2),     CTRL_ALU(2)

    S_IADD3_I           R86, R86, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R87, R87, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R88, R88, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R89, R89, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R90, R90, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R90, 8, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_pvlp, PRED_P0, CTRL_ALU(5)

    S_MOV_R             R50, R57, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .k8v4_dlsa_ep, PRED_NP0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)                         ; BAR #4
    S_BRA               .k8v4_dlsa_tilelp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 6: Epilogue — Deferred l_row Reduction + Drop-In Split-K Stores
    ; ========================================================================
.k8v4_dlsa_ep:
    S_SHFL_BFLY         R60, R49, 2, CTRL_WR_WAIT(2, 3, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 4, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 8, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 4)

    S_MOV_I             R61, K8V4_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R62, K8V4_F32_NEG_BIG, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P0, R48, R61, CTRL_YLD(12)
    S_FSEL_R            R48, R62, R48, P0, CTRL_ALU(6)

    ; Load meta0 = {B=R64, split_k=R65, split_id=R66, p_start_dense=R67}
    S_LDS_128           R64, RZ, K8V4_FAV_SMEM_META, CTRL_WR(2, 1)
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
    K8V4_PAD_256         k_dlsa_sparse_attn_k8v4_sm70

%ifdef K8V4_STANDALONE
sass_kernels_end:
%endif
