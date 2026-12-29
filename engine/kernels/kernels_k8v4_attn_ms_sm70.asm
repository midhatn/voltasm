; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_k8v4_attn_ms_sm70.asm - Clean-Room Volta SM70 (GV100) SASS
;   Batched Multi-Slot K8V4 Full-Attention Kernels (Q8_0_64 K + FP4-E2M1 g=32 V)
;
; Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so. Pure NASM -> SM70 SASS.
; Tail-only module included after kernels_hw_sdc_sm70.asm (zero shifts to
; existing kernel offsets; also assembles standalone for offline verification).
;
; Collapses serial per-slot K8V4 full-attention dispatches in pbt_build_graph
; (16L * n_slots * 4 QMDs = 1,024 QMDs at B=16, 256 QMDs at U=4) into 3 batched
; multi-slot QMDs per layer/wave (16L * 3 = 48 QMDs at B=16, -976 QMDs/GPU/step,
; 0 inter-CTA spinlocks, +0 B VRAM, 0-ULP bit-exact vs single-slot K8V4 kernels).
; Reuses existing k_flash_decode_q8_0_64_red_ms_sm70 (already supports v_center_va).
;
; Shared 64-byte AttnSlotDesc record (BAR1 WC written once at graph build,
; read via coherent LDG.E / LDG.E.64 / LDG.E.128, never _NC):
;   +0x00 u64 kv_k_q8_va      ([MAX_SEQ, 2, 256] s8)
;   +0x08 u64 kv_k_sc_va      ([MAX_SEQ, 2, 4]   f32)
;   +0x10 u64 kv_v_fp4_va     ([MAX_SEQ, 2, 128] u8, OCP FP4-E2M1)
;   +0x18 u64 kv_v_sc_va      ([MAX_SEQ, 2, 8]   f16, g=32 binary16 scales)
;   +0x20 u64 state_va        ([+0]=start_pos, [+16]=b_slot; 0 -> imm below)
;   +0x28 u32 tok_off         (row offset in global batch [0..B_tot-1])
;   +0x2c u32 sk_tok_off      (tight row offset in wave's sk_buf [0..B_wave-1])
;   +0x30 u32 start_pos_imm   (fallback start_pos when state_va == 0)
;   +0x34 u32 b_slot_imm      (fallback b_slot when state_va == 0)
;   +0x38 u64 _reserved       (0)
;
; Kernels (all preserve 0-ULP bit-exact FP32/HMMA reduction order):
;   1. k_qk_norm_rope_kv_write_k8v4_ms_sm70
;        grid=(14, max_sub_k, n_slots), block=128 (4w), regs=48 (MaxR<=R43), smem=0x400
;   2. k_fa_verify_hmma_k8v4_ms_sm70
;        grid=(2, active_sk, n_slots),  block=384 (12w), regs=96 (MaxR<=R91), smem=0xFB00
;
; Hardware Laws:
;   - Barriers 0..5 only (barrier 6 never used), 0 XU reuse, 0 ATOMS, 0 spills.
;   - Volta SM70 Reserved-Register Rule: MaxR <= QMD_REGS - 3 (R43<=45, R91<=93).
;   - Inner tile loop strictly <= 600 slots (< 768 slots / 12 KiB GV100 L0I$).
;   - 100% 64-bit IMAD.WIDE.U32 KV/RoPE addressing (overflow-free >4 GiB / 256K+).
;   - Non-FTZ binary16 HMUL2 with |sc| <= 10912.0h clamp & NaN -> +0.0h guard.
; ============================================================================

%ifndef SASS_SM70_INC
%define K8V4MS_STANDALONE 1
bits 64
default rel
%include "sass_sm70.inc"
section .rodata
align 256
global sass_kernels_start, sass_kernels_end
sass_kernels_start:
%endif

%ifndef K8V4MS_CONSTS_DEFINED
%define K8V4MS_CONSTS_DEFINED   1
%define K8V4MS_F32_ZERO         0x00000000  ; +0.0f
%define K8V4MS_F32_ONE          0x3f800000  ; +1.0f
%define K8V4MS_F32_6            0x40c00000  ; +6.0f  (FP4-E2M1 max magnitude)
%define K8V4MS_F32_8            0x41000000  ; +8.0f  (128.0 / sqrt(256.0))
%define K8V4MS_F32_127          0x42fe0000  ; +127.0f
%define K8V4MS_F32_INV_6        0x3e2aaaab  ; 1.0f / 6.0f
%define K8V4MS_F32_INV_127      0x3c010204  ; 1.0f / 127.0f
%define K8V4MS_F32_INV_256      0x3b800000  ; 1.0f / 256.0f
%define K8V4MS_F32_EPS_1E6      0x358637bd  ; 1.0e-6f (RMSNorm eps)
%define K8V4MS_F32_LOG2E        0x3fb8aa3b  ; +1.44269504f
%define K8V4MS_F32_NEG_150      0xc3160000  ; -150.0f (ex2(-150) == +0.0f exact)
%define K8V4MS_F32_NEG_INF      0xff800000  ; -inf
%define K8V4MS_F32_NEG_BIG      0xf1800000  ; -1.267e30f (red kernel sentinel)
%define K8V4MS_F32_F16_MAX      0x477fe000  ; +65504.0f
%define K8V4MS_F32_F16_MIN      0xc77fe000  ; -65504.0f
%define K8V4MS_F32_0P25         0x3e800000  ; 0.25f
%define K8V4MS_F32_0P75         0x3f400000  ; 0.75f
%define K8V4MS_F32_1P25         0x3fa00000  ; 1.25f
%define K8V4MS_F32_1P75         0x3fe00000  ; 1.75f
%define K8V4MS_F32_2P5          0x40200000  ; 2.5f
%define K8V4MS_F32_3P5          0x40600000  ; 3.5f
%define K8V4MS_F32_5P0          0x40a00000  ; 5.0f
%define K8V4MS_F16X2_8          0x48004800  ; {+8.0h, +8.0h}
%define K8V4MS_F16X2_NEG_9      0xc880c880  ; {-9.0h, -9.0h}
%define K8V4MS_F16X2_16384      0x74007400  ; {+16384.0h, +16384.0h} (FP4 bias restore)
%define K8V4MS_F16_SC_MAX       0x00007154  ; +10912.0h (6*10912 = 65472 <= 65504)
%define K8V4MS_F16_INF          0x00007c00  ; +Inf.h (mag > 0x7c00 <=> NaN)
%define K8V4MS_REUSE_C          (1 << 60)

; T14-Bc32 SMEM map (identical to k_fa_verify_hmma_q8_0_64_ms_sm70 & k_fa_verify_hmma_k8v4_sm70)
%define K8V4MS_FAV_SMEM_Q       0x0000      ; [6][8][256] f16 (24,576 B)
%define K8V4MS_FAV_SMEM_K       0x6000      ; [32][256]   f16 (16,384 B)
%define K8V4MS_FAV_SMEM_P       0x6000      ; alias [6][8][32] f16 (3,072 B)
%define K8V4MS_FAV_SMEM_V       0xA000      ; [32][256]   f16 (16,384 B)
%define K8V4MS_FAV_SMEM_S       0xE000      ; [6][8][32]  f32 (6,144 B)
%define K8V4MS_FAV_SMEM_KSC     0xF800      ; [4][32]     f32 (512 B)
%define K8V4MS_FAV_SMEM_CORR    0xFA00      ; [6][8]      f32 (192 B)
%define K8V4MS_FAV_SMEM_META    0xFAC0      ; {B, split_k, split_id, p_start}
%define K8V4MS_FAV_SMEM_META2   0xFAD0      ; {sk_tok_off, b_wave_stride, tok_off, s}
%define K8V4MS_FAV_SMEM_BYTES   0xFB00      ; 64,256 B = 62.75 KiB (carveout 0x11)
%endif

global k_qk_norm_rope_kv_write_k8v4_ms_sm70
global k_fa_verify_hmma_k8v4_ms_sm70

; ============================================================================
; Self-Contained K8V4MS_-Prefixed SM70 Helper Macros (0 cross-module deps)
; ============================================================================

%macro K8V4MS_PAD_256 1
    %rep 16
        %if (($ - %1) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

%macro K8V4MS_HMMA_RC4 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro K8V4MS_HMMA_RR4 5
    S_HMMA_884_F32_RR   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro K8V4MS_WARP_SUM_F32 2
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

%macro K8V4MS_WARP_MAX_F32 2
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

%macro K8V4MS_CLAMP_F16_VAL 3
    S_FSETP_R           CMP_EQ, P0, %1, %1, CTRL_ALU(6)
    S_SEL_R             %1, %1, RZ, P0, CTRL_ALU(6)
    S_FMIN_R            %1, %1, %2, CTRL_ALU(6)
    S_FMAX_R            %1, %1, %3, CTRL_ALU(6)
%endmacro

; Exact Q8_0_64 warp pair quantization (bit-identical to K8V4_QUANT_G64_PAIR).
; Uses barriers 0 & 3 (keeps bar 1 untouched for overlapped V LDG!).
; Args: %1=x0, %2=x1, %3=q0_out, %4=q1_out, %5=sc_f32_out, %6=tmp0, %7=tmp1
%macro K8V4MS_QUANT_G64_PAIR 7
    S_FMAX_ABS_R        %6, RZ, %1, CTRL_ALU(6)
    S_FMAX_ABS_R        %6, %6, %2, CTRL_ALU(6)
    K8V4MS_WARP_MAX_F32 %6, %7
    S_FMUL_I            %5, %6, K8V4MS_F32_INV_127, CTRL_ALU(1)
    S_MOV_I             %7, K8V4MS_F32_ZERO, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, %3, %6, CTRL_WR(0, 5)
    S_FSETP_R           CMP_GT, P4, %6, %7, CTRL_YLD(12)
    S_FMUL_I            %3, %3, K8V4MS_F32_127, CTRL_WAIT(1, 6)
    S_FSEL_R            %3, %3, %7, P4, CTRL_ALU(6)
    S_FMUL_R            %4, %2, %3, CTRL_ALU(1)
    S_FMUL_R            %3, %1, %3, CTRL_ALU(6)
    S_F2I_S32_RN        %3, %3, CTRL_WR(0, 1)
    S_F2I_S32_RN        %4, %4, CTRL_WR(3, 4)
    S_IMIN_S32_I        %3, %3, 127,  CTRL_WAIT(1, 6)
    S_IMAX_S32_I        %3, %3, -127, CTRL_ALU(6)
    S_IMIN_S32_I        %4, %4, 127,  CTRL_WAIT(8, 6)
    S_IMAX_S32_I        %4, %4, -127, CTRL_ALU(6)
%endmacro

; Exact OCP FP4-E2M1 round-to-nearest-even quantizer (bit-identical to K8V4_QUANT_FP4_E2M1).
; Args: %1=dst_q4, %2=src_f32, %3=inv_scale_f32, %4=tmp_abs, %5=tmp_sgn, %6=tmp_thr
%macro K8V4MS_QUANT_FP4_E2M1 6
    S_FMUL_R            %4, %2, %3, CTRL_ALU(6)
    S_LOP3_I            %5, %2, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       %5, %5, 28, CTRL_ALU(1)
    S_LOP3_I            %4, %4, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    S_MOV_I             %1, 0, CTRL_ALU(1)
    S_MOV_I             %6, K8V4MS_F32_0P25, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4MS_F32_0P75, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4MS_F32_1P25, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4MS_F32_1P75, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4MS_F32_2P5, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4MS_F32_3P5, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, K8V4MS_F32_5P0, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(4), PRED_P0
    S_ISETP_U32_I       CMP_NE, P0, %1, 0, CTRL_YLD(13)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6), PRED_P0
%endmacro

%macro K8V4MS_CLAMP_F16_SC_PAIR 3
    S_LOP3_I            R84, %1, 0x00007fff, LOP3_AND, CTRL_WAIT(%3, 1)
    S_LOP3_I            R85, %1, 0x00008000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R88, %2, 0x00007fff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R89, %2, 0x00008000, LOP3_AND, CTRL_ALU(3)
    S_ISETP_U32_I       CMP_LE, P1, R84, K8V4MS_F16_SC_MAX, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R84, K8V4MS_F16_INF,    CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P3, R88, K8V4MS_F16_SC_MAX, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P4, R88, K8V4MS_F16_INF,    CTRL_YLD(12)
    S_SEL_I             R84, R84, K8V4MS_F16_SC_MAX, P1, CTRL_ALU(1)
    S_SEL_I             R88, R88, K8V4MS_F16_SC_MAX, P3, CTRL_ALU(5)
    S_LOP3_R            R84, R85, R84, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R88, R89, R88, LOP3_OR, CTRL_ALU(5)
    S_SEL_R             %1,  RZ,  R84, P2, CTRL_ALU(1)
    S_SEL_R             %2,  RZ,  R88, P4, CTRL_ALU(5)
    S_PRMT_I            %1,  %1,  0x1010, RZ, CTRL_ALU(1)
    S_PRMT_I            %2,  %2,  0x1010, RZ, CTRL_ALU(1)
%endmacro

%macro K8V4MS_UNPACK_8_E2M1 9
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

%macro K8V4MS_UNPACK16_S8_TO_H2 4
    S_LOP3_I            (%1+0), (%1+0), 0x80808080, LOP3_XOR, CTRL_WAIT(%3, 1)
    S_LOP3_I            (%1+1), (%1+1), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%1+2), (%1+2), 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            (%1+3), (%1+3), 0x80808080, LOP3_XOR, CTRL_ALU(2)
    S_PRMT_I            (%2+0), (%1+0), 0x5150, R58, (CTRL_ALU(1) | K8V4MS_REUSE_C)
    S_PRMT_I            (%2+1), (%1+0), 0x5352, R58, (CTRL_ALU(1) | K8V4MS_REUSE_C)
    S_PRMT_I            (%2+2), (%1+1), 0x5150, R58, (CTRL_ALU(1) | K8V4MS_REUSE_C)
    S_PRMT_I            (%2+3), (%1+1), 0x5352, R58, (CTRL_ALU(1) | K8V4MS_REUSE_C)
    S_PRMT_I            (%2+4), (%1+2), 0x5150, R58, (CTRL_ALU(1) | K8V4MS_REUSE_C)
    S_PRMT_I            (%2+5), (%1+2), 0x5352, R58, (CTRL_ALU(1) | K8V4MS_REUSE_C)
    S_PRMT_I            (%2+6), (%1+3), 0x5150, R58, (CTRL_ALU(1) | K8V4MS_REUSE_C)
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

%macro K8V4MS_CLAMP_PACK4_F16 8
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

%macro K8V4MS_T14_UNPACK_V_FP4_LOOP 1
    K8V4MS_CLAMP_F16_SC_PAIR R82, R83, 34
    S_LOP3_I            R87, R86, 24, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R86, R86, 16, LOP3_XOR, CTRL_ALU(1)
    S_MOV_I             R42, K8V4MS_F16X2_16384, CTRL_ALU(1)
    S_MOV_I             R43, 0, CTRL_ALU(1)
    S_MOV_I             R90, 16, CTRL_ALU(1)
    S_MOV_I             R91, 0x2010, CTRL_ALU(2)

.%1_vupk_lp:
    K8V4MS_UNPACK_8_E2M1 R40, R60, R42, R82, 32, 1, R84, R85, R88
    S_LOP3_R            R86, R86, R90, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R87, R87, R90, LOP3_XOR, CTRL_ALU(7)
    S_STS_64            R86, K8V4MS_FAV_SMEM_V, R60, CTRL_RD(5, 2)
    S_STS_64            R87, K8V4MS_FAV_SMEM_V, R62, CTRL_RD(5, 2)
    S_IADD3_I           R43, R43, 1, RZ, CTRL_ALU(1)
    S_MOV_R             R40, R41, CTRL_ALU(1)
    S_MOV_R             R41, R44, CTRL_ALU(1)
    S_MOV_R             R44, R45, CTRL_ALU(3)
    S_ISETP_U32_I       CMP_LT, P1, R43, 4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R43, 2, CTRL_YLD(12)
    S_SEL_R             R82, R83, R82, P2, CTRL_ALU(1)
    S_SEL_I             R90, R91, 16,  P2, CTRL_ALU(4)
    S_BRA               .%1_vupk_lp, PRED_P1, CTRL_ALU(5)
%endmacro

%macro K8V4MS_FAV_ISSUE_KV_PREFETCH 2
    S_ISUB_R            R84, R51, %1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R55, 8, CTRL_YLD(13)
    S_BRA               .k8ms_pf_chk8_%2, PRED_NP1, CTRL_ALU(5)

    S_SHF_R_U32_I       R85, R53, 4, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R85, R84, CTRL_ALU(1)
    S_IADD3_I           R85, R85, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R85, R84, CTRL_ALU(1)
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
    S_MOV_I             R83, 0, CTRL_ALU(2)
    S_LDG_E_128_EF      R32, R76, 0,    CTRL_WR(0, 1), PRED_P1 ; K_q8[p_loc] (B0)
    S_LDG_E_128_EF      R36, R76, 8192, CTRL_WR(0, 2), PRED_P2 ; K_q8[p_loc+16] (B0)
    S_LDG_E_64_EF       R40, R78, 0,    CTRL_WR(1, 1), PRED_P1 ; V_fp4[p_loc] 8B (B1)
    S_LDG_E_64_EF       R44, R78, 4096, CTRL_WR(1, 1), PRED_P2 ; V_fp4[p_loc+16] 8B (B1)
    S_LDG_E_U16         R82, R80, 0,    CTRL_WR(1, 1), PRED_P1 ; V_sc[p_loc,g32] f16 (B1)
    S_LDG_E_U16         R83, R80, 512,  CTRL_WR(1, 2), PRED_P2 ; V_sc[p_loc+16,g32] f16 (B1)
    S_BRA               .k8ms_pf_done_%2, PRED_PT, CTRL_ALU(5)

.k8ms_pf_chk8_%2:
    S_ISETP_U32_I       CMP_EQ, P1, R55, 8, CTRL_YLD(13)
    S_BRA               .k8ms_pf_done_%2, PRED_NP1, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P1, R54, R84, CTRL_ALU(1)
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_YLD(10)
    S_LDG_E_128         R32, R76, 0, CTRL_WR(0, 2), PRED_P1

.k8ms_pf_done_%2:
%endmacro

%macro K8V4MS_FAV_QK_GROUP_64 5
    S_MOV_I             (%1+0), 0, CTRL_ALU(1)
    S_MOV_I             (%1+1), 0, CTRL_ALU(1)
    S_MOV_I             (%1+2), 0, CTRL_ALU(1)
    S_MOV_I             (%1+3), 0, CTRL_ALU(1)
    S_MOV_I             (%1+4), 0, CTRL_ALU(1)
    S_MOV_I             (%1+5), 0, CTRL_ALU(1)
    S_MOV_I             (%1+6), 0, CTRL_ALU(1)
    S_MOV_I             (%1+7), 0, CTRL_ALU(1)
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

    K8V4MS_HMMA_RC4     %1, R60, R64, CTRL_ALU(2), CTRL_ALU(2)
    K8V4MS_HMMA_RC4     %1, R62, R66, CTRL_ALU(2), CTRL_ALU(2)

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

    K8V4MS_HMMA_RC4     %1, R68, R72, CTRL_ALU(2), CTRL_ALU(2)
    K8V4MS_HMMA_RC4     %1, R70, R74, CTRL_ALU(2), CTRL_ALU(2)

    S_BRA               .%5_lp, PRED_P0, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 1)
%endmacro


; ============================================================================
; 1. k_qk_norm_rope_kv_write_k8v4_ms_sm70
;    Multi-slot fused Q-RMSNorm+RoPE64 (ctaid.x=0..11, warp 0 active) and
;    K-RMSNorm+RoPE64 + Q8_0_64 K write + centered FP4-E2M1 g=32 V write
;    (ctaid.x=12..13, 4 warps active).
;    0-ULP bit-exact vs k_qk_norm_rope_kv_256_batch_q38 + k_kv_write_k8v4_sm70.
;    grid = (14, max_sub_k, n_slots), block = 128, regs = 48 (MaxR=R43), smem = 0x400.
;
;    cbuf0 ABI (superset of k_qk_norm_rope_kv_write_q8_0_64_ms_sm70 + 0x1b0):
;      0x160 u64 k_in_base_va     ([B_tot, 2, 256] f32)
;      0x168 u64 v_in_base_va     ([B_tot, 2, 256] f32)
;      0x170 u64 qg_base_va       ([B_tot, 6144] f32)
;      0x178 u64 q_out_base_va    ([B_tot, 12, 256] f32)
;      0x180 u64 q_norm_va        ([256] f32, immutable weight -> _NC)
;      0x188 u64 k_norm_va        ([256] f32; 0 -> skip K-norm + RoPE64, _NC)
;      0x190 u64 rope_cos_va      ([MAX_SEQ, 32] f32, coherent LDG.E)
;      0x198 u64 rope_sin_va      ([MAX_SEQ, 32] f32, coherent LDG.E)
;      0x1a0 u64 desc_va          (AttnSlotDesc[n_slots], 64 B stride, coherent LDG.E)
;      0x1a8 u32 n_slots          (early-exit if ctaid.z >= n_slots)
;      0x1ac u32 _pad             (0)
;      0x1b0 u64 v_center_va      (optional [2, 256] f32 per-rank mu; 0 -> uncentered)
; ============================================================================
align 256
k_qk_norm_rope_kv_write_k8v4_ms_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)      ; tid  (0..127)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)      ; 0..11=Q, 12..13=KV
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)      ; t    (0..max_sub_k-1)
    S_S2R               R3,  SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)
    S_S2R               R42, SR_CTAID_Z, CTRL_WR(4, 1)      ; s    (0..n_slots-1)

    S_MOV_C0            R36, 0x1a0, CTRL_ALU(1)             ; desc_va lo (2-aligned)
    S_MOV_C0            R37, 0x1a4, CTRL_ALU(1)             ; desc_va hi
    S_MOV_C0            R43, 0x1a8, CTRL_ALU(6)             ; n_slots

    S_ISETP_U32_R       CMP_GE, P0, R42, R43, CTRL_WAIT_YLD(31, 13) ; wait S2R bars 0..4
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; desc_ptr (R36:R37) = desc_va + uint64(s) * 64 (preserved across KV branch)
    S_IMAD_WIDE_U32_I   R36, R42, 64, R36, CTRL_ALU(6)
    S_LDG_E_128         R4,  R36, 0x20, CTRL_WR(0, 1)       ; R4:R5=state_va, R6=tok_off, R7=sk_tok_off
    S_LDG_E_64          R40, R36, 0x30, CTRL_WR(0, 2)       ; R40=start_pos_imm, R41=b_slot_imm

    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_WAIT(1, 6) ; wait bar 0
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)
    S_LDG_E             R40, R4, 0,  CTRL_WR(4, 1), PRED_P0 ; start_pos (bar 4)
    S_LDG_E             R41, R4, 16, CTRL_WR(4, 2), PRED_P0 ; b_slot    (bar 4)

    ; Clamp b_slot <= 8 and exit if t >= b_slot (incl. b_slot == 0)
    S_ISETP_U32_I       CMP_LE, P0, R41, 8, CTRL_WAIT_YLD(16, 13) ; wait bar 4
    S_SEL_I             R41, R41, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R41, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_R           R9, R40, R2, RZ, CTRL_ALU(1)        ; pos   = start_pos + t
    S_IADD3_R           R2, R6,  R2, RZ, CTRL_ALU(5)        ; g_tok = tok_off + t
    S_ISETP_U32_I       CMP_GE, P1, R1, 12, CTRL_YLD(13)    ; CTA-uniform split
    S_BRA               .k8msqk_kv, PRED_P1, CTRL_ALU(5)

    ; --- Q-head branch (ctaid.x = h in 0..11; warp 0 only, warps 1..3 exit) ---
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; 64-bit load rope_cos[pos, lane] (R32) & rope_sin[pos, lane] (R33)
    S_MOV_C0            R38, 0x190, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R39, 0x194, CTRL_ALU(1)
    S_MOV_C0            R40, 0x198, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R41, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R9, 128, R38, CTRL_ALU(1)      ; + uint64(pos) * 32 * 4
    S_IMAD_WIDE_U32_I   R40, R9, 128, R40, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R3, 4,   R38, CTRL_ALU(1)      ; + lane * 4
    S_IMAD_WIDE_U32_I   R40, R3, 4,   R40, CTRL_ALU(6)
    S_LDG_E             R32, R38, 0, CTRL_WR(4, 1)          ; cos (bar 4)
    S_LDG_E             R33, R40, 0, CTRL_WR(4, 2)          ; sin (bar 4)

    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; qg_base_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; q_out_base_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; q_norm_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    ; src = qg_base_va + (g_tok*6144 + h*512 + lane)*4
    S_IMAD_I            R14, R2, 6144, R3, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 512, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8, CTRL_ALU(1)
    ; dst = q_out_base_va + (g_tok*3072 + h*256 + lane)*4
    S_IMAD_I            R15, R2, 3072, R3, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 256, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R15, 4, R10, CTRL_ALU(1)
    ; norm = q_norm_va + lane*4
    S_IMAD_WIDE_U32_I   R12, R3, 4, R12, CTRL_ALU(6)

    ; Load 8 Q elements (stride 32 floats = 128B) into R16..R23, immutable q_norm into R24..R31 (_NC)
    %assign _k 0
    %rep 8
        S_LDG_E         (16+_k), R8,  (_k*128), CTRL_WR(0, 1)
        S_LDG_E_NC      (24+_k), R12, (_k*128), CTRL_WR(1, 1)
        %assign _k (_k + 1)
    %endrep

    ; Bit-exact RMSNorm(256, eps=1e-6) matching k_qk_norm_rope_kv_256_batch_q38
    S_FMUL_R            R34, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R34, R17, R17, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R18, R18, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R19, R19, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R20, R20, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R21, R21, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R22, R22, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R23, R23, R34, CTRL_ALU(6)
    K8V4MS_WARP_SUM_F32 R34, R35
    S_FMUL_I            R34, R34, K8V4MS_F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R34, R34, K8V4MS_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R34, R34, CTRL_WR(0, 4)

    ; Scale x * rms * q_norm (wait rms bar 0 + norm bar 1 -> mask 3)
    S_FMUL_R            R16, R16, R34, CTRL_WAIT(3, 1)
    S_FMUL_R            R17, R17, R34, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R34, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R34, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R34, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R34, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R34, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R34, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R31, CTRL_ALU(6)

    ; Split-half RoPE64 on (R16 = x[lane], R17 = x[lane+32]) using cos(R32), sin(R33) (bar 4)
    S_FMUL_R            R36, R16, R32, CTRL_WAIT(16, 1)     ; x0 * cos
    S_FMUL_R            R37, R16, R33, CTRL_ALU(6)          ; x0 * sin
    S_FFMA_NEGA_R       R16, R17, R33, R36, CTRL_ALU(1)     ; x0*cos - x1*sin
    S_FFMA_R            R17, R17, R32, R37, CTRL_ALU(6)     ; x0*sin + x1*cos

    ; Store all 8 FP32 Q elements (stall=2 on final STG for GV100 rd_bar arm-window)
    %assign _k 0
    %rep 8
        %if _k < 7
            S_STG_E     R10, (_k*128), (16+_k), CTRL_RD(5, 1)
        %else
            S_STG_E     R10, (_k*128), (16+_k), CTRL_RD(5, 2)
        %endif
        %assign _k (_k + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

    ; --- KV-head branch (ctaid.x in 12..13 -> kh = 0..1; all 4 warps = 128 threads) ---
    ; Preserves R36:R37 (desc_ptr) until bar 2 drains, and R14:R15 (v_in_ptr) until bar 1 drains!
.k8msqk_kv:
    S_IADD3_I           R1,  R1, -12, RZ, CTRL_ALU(6)       ; kh  (0..1)
    S_SHF_R_U32_I       R8,  R0, 5,  CTRL_ALU(6)            ; grp (0..3)
    S_IMAD_I            R10, R8, 64, R3, CTRL_ALU(6)        ; d0 = grp*64 + lane (d1 = d0 + 32)

    ; 64-bit load K[g_tok, kh, d0/d1] and V[g_tok, kh, d0/d1]
    S_IMAD_I            R11, R1, 256, R10, CTRL_ALU(1)      ; kh*256 + d0
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; k_in_base_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)             ; v_in_base_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R2,  2048, R12, CTRL_ALU(1)    ; + uint64(g_tok) * 512 * 4
    S_IMAD_WIDE_U32_I   R14, R2,  2048, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R11, 4,    R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R11, 4,    R14, CTRL_ALU(6)
    S_LDG_E             R16, R12, 0,   CTRL_WR(0, 1)        ; k0 (bar 0)
    S_LDG_E             R17, R12, 128, CTRL_WR(0, 1)        ; k1 (bar 0)
    S_LDG_E             R18, R14, 0,   CTRL_WR(1, 1)        ; v0 (bar 1)
    S_LDG_E             R19, R14, 128, CTRL_WR(1, 2)        ; v1 (bar 1)

    ; Optional fused K-RMSNorm(256, eps=1e-6) + split-half RoPE64 if k_norm_va != 0
    S_MOV_C0            R20, 0x188, CTRL_ALU(1)
    S_MOV_C0            R21, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R22, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(13)
    S_BRA               .k8msqk_quant, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R20, R10, 4, R20, CTRL_ALU(6)
    S_LDG_E_NC          R22, R20, 0,   CTRL_WR(2, 1)        ; nw0 (bar 2, _NC)
    S_LDG_E_NC          R23, R20, 128, CTRL_WR(2, 2)        ; nw1 (bar 2, _NC)

    S_FMUL_R            R24, R16, R16, CTRL_WAIT(1, 6)      ; k0^2 (wait bar 0)
    S_FFMA_R            R24, R17, R17, R24, CTRL_ALU(6)     ; + k1^2
    K8V4MS_WARP_SUM_F32 R24, R25                            ; warp sum_sq (64 elems)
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
    S_FMUL_I            R24, R24, K8V4MS_F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R24, R24, K8V4MS_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R24, R24, CTRL_WR(3, 4)   ; inv_rms (bar 3)

    S_FMUL_R            R16, R16, R24, CTRL_WAIT(12, 1)     ; wait nw(bar 2) + rsq(bar 3)
    S_FMUL_R            R17, R17, R24, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R22, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R23, CTRL_ALU(6)

    ; Partial RoPE64 on warp 0 only (grp == 0: R16=K[lane], R17=K[lane+32])
    S_ISETP_U32_I       CMP_NE, P2, R8, 0, CTRL_YLD(13)
    S_BRA               .k8msqk_quant, PRED_P2, CTRL_ALU(5)

    S_MOV_C0            R28, 0x190, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R29, 0x194, CTRL_ALU(1)
    S_MOV_C0            R30, 0x198, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R31, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R9, 128, R28, CTRL_ALU(1)      ; + uint64(pos) * 32 * 4
    S_IMAD_WIDE_U32_I   R30, R9, 128, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R3, 4,   R28, CTRL_ALU(1)      ; + lane * 4
    S_IMAD_WIDE_U32_I   R30, R3, 4,   R30, CTRL_ALU(6)
    S_LDG_E             R32, R28, 0, CTRL_WR(2, 1)          ; cos (bar 2)
    S_LDG_E             R33, R30, 0, CTRL_WR(2, 2)          ; sin (bar 2)
    S_FMUL_R            R34, R16, R32, CTRL_WAIT(4, 1)      ; k0 * cos
    S_FMUL_R            R35, R16, R33, CTRL_ALU(6)          ; k0 * sin
    S_FFMA_NEGA_R       R16, R17, R33, R34, CTRL_ALU(1)     ; k0*cos - k1*sin
    S_FFMA_R            R17, R17, R32, R35, CTRL_ALU(6)     ; k0*sin + k1*cos

.k8msqk_quant:
    ; Issue coherent loads of per-slot K8V4 base VAs from AttnSlotDesc (bar 2) while quantizing K!
    S_LDG_E_128         R28, R36, 0x00, CTRL_WR(2, 1)       ; R28:29=kv_k_q8_va,  R30:31=kv_k_sc_va
    S_LDG_E_128         R32, R36, 0x10, CTRL_WR(2, 2)       ; R32:33=kv_v_fp4_va, R34:35=kv_v_sc_va
    ; Drain K LDG bar 0 when k_norm_va == 0 and keep >=6c FMA->FALU margin
    S_NOP               CTRL_WAIT(1, 6)

    ; Quantize K (R16, R17) -> int8 (R20, R21), FP32 scale R22 (exact Q8_0_64; uses bars 0 & 3)
    K8V4MS_QUANT_G64_PAIR R16, R17, R20, R21, R22, R24, R25

    ; True 64-bit K8V4 output offsets (keeps R14:R15 & R36:R37 untouched until bars 1 & 2 drain):
    ;   K_q8:  base + uint64(pos)*512 + (kh*256 + d0)
    ;   K_sc:  base + uint64(pos)*32  + (kh*4 + grp)*4
    ;   V_fp4: base + uint64(pos)*256 + (kh*128 + grp*32 + (lane>>1))
    ;   V_sc:  base + uint64(pos)*32  + (kh*8 + grp*2)*2
    S_IMAD_I            R26, R1, 256, R10, CTRL_ALU(1)      ; loc_k_q8 = kh*256 + d0 (reused for mu!)
    S_IMAD_I            R27, R1, 4,   R8,  CTRL_ALU(1)      ; kh*4 + grp
    S_SHF_R_U32_I       R38, R3, 1, CTRL_ALU(1)             ; lane >> 1
    S_IMAD_I            R39, R1, 128, RZ, CTRL_ALU(6)       ; kh * 128
    S_IMAD_I            R39, R8, 32,  R39, CTRL_ALU(6)      ; kh*128 + grp*32
    S_IADD3_R           R39, R39, R38, RZ, CTRL_ALU(1)      ; loc_v_fp4 (g32 = 2*grp)
    S_SHL_I             R40, R27, 2, CTRL_ALU(5)            ; (kh*4+grp)*4 == (kh*8+grp*2)*2

    ; Wait per-slot KV base VAs (bar 2 = mask 4) before 64-bit pointer arithmetic
    S_IMAD_WIDE_U32_I   R28, R9,  512, R28, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R30, R9,  32,  R30, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R9,  256, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R9,  32,  R34, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R26, 1,   R28, CTRL_ALU(1)     ; &kv_k_q8[pos, kh, d0]
    S_IMAD_WIDE_U32_I   R30, R40, 1,   R30, CTRL_ALU(1)     ; &kv_k_sc[pos, kh, grp]
    S_IMAD_WIDE_U32_I   R32, R39, 1,   R32, CTRL_ALU(1)     ; &kv_v_fp4[pos, kh, g32*16 + (l>>1)]
    S_IMAD_WIDE_U32_I   R34, R40, 1,   R34, CTRL_ALU(6)     ; &kv_v_sc[pos, kh, g32]

    S_ISETP_U32_I       CMP_EQ, P5, R3, 0, CTRL_YLD(13)     ; lane 0 stores scale
    S_STG_E_U8          R28, 0,  R20, CTRL_RD(5, 1)         ; K_q8[d0]
    S_STG_E_U8          R28, 32, R21, CTRL_RD(5, 1)         ; K_q8[d1]
    S_STG_E             R30, 0,  R22, CTRL_RD(5, 2), PRED_P5 ; K_sc[grp]

    ; Drain V LDG (bar 1 = 2) and K STGs (bar 5 = 32) before reusing R20..R25
    S_MOV_C0            R20, 0x1b0, CTRL_WAIT(34, 1)        ; v_center_va lo
    S_MOV_C0            R21, 0x1b4, CTRL_ALU(6)             ; v_center_va hi
    S_LOP3_R            R22, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .k8msqk_vraw, PRED_P0, CTRL_ALU(5)

    ; Optional per-channel V-mean centering: V' = V - mu[kh, d]
    S_IMAD_WIDE_U32_I   R20, R26, 4, R20, CTRL_ALU(6)       ; &mu[kh, d0] (R26 = kh*256+d0)
    S_LDG_E_NC          R22, R20, 0,   CTRL_WR(0, 1)        ; mu[kh, d0]
    S_LDG_E_NC          R23, R20, 128, CTRL_WR(0, 2)        ; mu[kh, d1]
    S_FSUB_R            R18, R18, R22, CTRL_WAIT(1, 1)      ; v0' = v0 - mu[d0]
    S_FSUB_R            R19, R19, R23, CTRL_ALU(6)          ; v1' = v1 - mu[d1]

.k8msqk_vraw:
    ; 2-iter warp loop: sub=0 -> v0 (g32=2*grp), sub=1 -> v1 (g32=2*grp+1)
    ; Bit-identical sequence to k_kv_write_k8v4_sm70!
    S_MOV_R             R17, R18, CTRL_ALU(1)
    S_MOV_I             R36, 0,   CTRL_ALU(1)               ; sub = 0
    S_MOV_I             R37, 1,   CTRL_ALU(5)               ; const 1 for IMAD.WIDE

.k8msqk_vlp:
    S_FMAX_ABS_R        R20, RZ, R17, CTRL_ALU(6)
    K8V4MS_WARP_MAX_F32 R20, R21
    S_FMUL_I            R22, R20, K8V4MS_F32_INV_6, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R23, R20, CTRL_WR(0, 2)
    S_MOV_I             R24, K8V4MS_F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R20, R24, CTRL_ALU(6)
    S_FMUL_I            R23, R23, K8V4MS_F32_6, CTRL_WAIT(1, 6)
    S_SEL_R             R23, R23, R24, P2, CTRL_ALU(6)
    K8V4MS_QUANT_FP4_E2M1 R25, R17, R23, R26, R27, R28
    S_SHFL_BFLY         R26, R25, 1, CTRL_WR(0, 4)
    S_SHL_I             R26, R26, 4, CTRL_WAIT(1, 6)
    S_LOP3_R            R25, R25, R26, LOP3_OR, CTRL_ALU(6)

    S_MOV_I             R26, K8V4MS_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R27, K8V4MS_F32_F16_MIN, CTRL_ALU(6)
    K8V4MS_CLAMP_F16_VAL R22, R26, R27
    S_F2F_F16_F32       R22, R22, CTRL_WR(2, 4)
    S_LOP3_I            R28, R3, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R28, 0, CTRL_ALU(1)     ; even lane stores packed byte
    S_ISETP_U32_I       CMP_EQ, P3, R3,  0, CTRL_WAIT_YLD(4, 12) ; lane 0 stores f16 scale
    S_STG_E_U8          R32, 0, R25, CTRL_RD(5, 2), PRED_P2
    S_STG_E_U16         R34, 0, R22, CTRL_RD(5, 2), PRED_P3

    S_ISETP_U32_I       CMP_EQ, P4, R36, 0, CTRL_WAIT_YLD(32, 13) ; drain bar 5 before ptr adv
    S_BRA               .k8msqk_done, PRED_NP4, CTRL_ALU(5)
    S_MOV_I             R36, 1,   CTRL_ALU(1)
    S_MOV_R             R17, R19, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R37, 16, R32, CTRL_ALU(1)      ; +16 B packed FP4 (g32+1)
    S_IMAD_WIDE_U32_I   R34, R37, 2,  R34, CTRL_ALU(5)      ; +2 B f16 scale (g32+1)
    S_BRA               .k8msqk_vlp, PRED_PT, CTRL_ALU(5)

.k8msqk_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    K8V4MS_PAD_256      k_qk_norm_rope_kv_write_k8v4_ms_sm70


; ============================================================================
; 2. k_fa_verify_hmma_k8v4_ms_sm70
;    Multi-slot Single-Pass T14-Bc32 HMMA.884 K8V4 Verify FlashDecode.
;    Identical inner KV tile loop & numerical math (0-ULP bit-exact) to
;    k_fa_verify_hmma_k8v4_sm70, with tight-packed per-wave sk_buf layout
;    matching k_fa_verify_hmma_q8_0_64_ms_sm70 & k_flash_decode_q8_0_64_red_ms_sm70:
;      O_part  at sk_buf_va + slot * 1024
;      ml_part at sk_buf_va + uint64(b_wave_stride * split_k) * 12288 + slot * 8
;      where slot = ((sk_tok_off + row) * 12 + qh) * split_k + split_id.
;    grid = (2, active_sk, n_slots), block = 384 (12w), regs = 96 (MaxR=R91),
;    smem = 0xFB00 (64,256 B = 62.75 KiB <= 64 KiB uniform 0x11 carveout).
;
;    cbuf0 ABI (100% drop-in identical to k_fa_verify_hmma_q8_0_64_ms_sm70):
;      0x160 u64 sk_buf_va        (tight wave O_part + ml_part)
;      0x168 u64 q_base_f32_va    ([B_tot, 12, 256] f32 post-RMSNorm+RoPE64)
;      0x170 u64 desc_va          (AttnSlotDesc[n_slots], 64 B stride)
;      0x178 u32 n_slots          (early-exit if ctaid.z >= n_slots)
;      0x17c u32 split_k          (0 -> 32; chunk = max(16, ceil((sp+B)/sk)))
;      0x180 u32 b_wave_stride    (0 -> 8; total packed rows in sk_buf)
;      0x184 u32 _pad             (0)
; ============================================================================
align 256
k_fa_verify_hmma_k8v4_ms_sm70:
    ; --- Phase 0: Thread/CTA IDs, Descriptor Load & Split-K Slice ---
    S_S2R               R53, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..383)
    S_S2R               R56, SR_CTAID_X, CTRL_WR(1, 1)      ; kh  (0..1)
    S_S2R               R84, SR_CTAID_Y, CTRL_WR(2, 1)      ; split_id
    S_S2R               R54, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)
    S_S2R               R57, SR_CTAID_Z, CTRL_WR(4, 1)      ; s (0..n_slots-1)

    S_MOV_C0            R76, 0x170, CTRL_ALU(1)             ; desc_va lo
    S_MOV_C0            R77, 0x174, CTRL_ALU(1)             ; desc_va hi
    S_MOV_C0            R89, 0x178, CTRL_ALU(1)             ; n_slots
    S_MOV_C0            R88, 0x17c, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R75, 0x180, CTRL_ALU(6)             ; b_wave_stride

    S_ISETP_U32_I       CMP_NE, P1, R88, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R75, 0, CTRL_WAIT_YLD(31, 12) ; wait S2R bars 0..4
    S_SEL_I             R88, R88, 32, P1, CTRL_ALU(1)       ; split_k (0 -> 32)
    S_SEL_I             R75, R75, 8,  P2, CTRL_ALU(5)       ; b_wave_stride (0 -> 8)

    S_ISETP_U32_R       CMP_GE, P0, R57, R89, CTRL_YLD(13)  ; s >= n_slots?
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_GE, P0, R84, R88, CTRL_YLD(13)  ; split_id >= split_k?
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Load AttnSlotDesc[s] (coherent LDG.E, 64 B stride)
    S_IMAD_WIDE_U32_I   R76, R57, 64, R76, CTRL_ALU(6)
    S_LDG_E_128         R64, R76, 0x20, CTRL_WR(0, 1)       ; R64:65=state_va, R66=tok_off, R67=sk_tok_off
    S_LDG_E_64          R68, R76, 0x30, CTRL_WR(0, 2)       ; R68=start_pos_imm, R69=b_slot_imm

    S_LOP3_R            R89, R64, R65, LOP3_OR, CTRL_WAIT(1, 1) ; wait bar 0
    S_MOV_R             R52, R68, CTRL_ALU(1)               ; start_pos = start_pos_imm
    S_MOV_R             R85, R69, CTRL_ALU(1)               ; B = b_slot_imm
    S_MOV_R             R74, R66, CTRL_ALU(1)               ; tok_off (preserved across .k8msfav_qlp!)
    S_MOV_R             R70, R67, CTRL_ALU(2)               ; sk_tok_off (R89 -> ISETP = 6c)
    S_ISETP_U32_I       CMP_NE, P0, R89, 0, CTRL_YLD(13)
    S_LDG_E             R52, R64, 0,  CTRL_WR(4, 1), PRED_P0 ; start_pos (B4)
    S_LDG_E             R85, R64, 16, CTRL_WR(4, 2), PRED_P0 ; B (B4)

    S_SHF_R_U32_I       R55, R53, 5, CTRL_ALU(1)            ; warp_id (0..11)
    S_ISETP_U32_I       CMP_EQ, P0, R85, 0, CTRL_WAIT_YLD(16, 13) ; wait B4!
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R85, 8, CTRL_YLD(13)
    S_SEL_I             R85, R85, 8, P0, CTRL_ALU(6)        ; clamp B <= 8

    ; max_end (R89) = start_pos + B; chunk (R90) = max(16, ceil(max_end / split_k))
    ; Exact bit-for-bit match with k_fa_verify_hmma_k8v4_sm70 & red_ms_sm70!
    S_IADD3_R           R89, R52, R85, RZ, CTRL_ALU(4)      ; max_end
    S_IADD3_R           R60, R89, R88, RZ, CTRL_ALU(4)      ; max_end + split_k
    S_IADD3_I           R60, R60, -1,  RZ, CTRL_ALU(4)      ; n_adj = max_end + split_k - 1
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

    ; Save {B, split_k, split_id, p_start} at 0xFAC0 and {sk_tok_off, b_wave_stride, tok_off, s} at 0xFAD0 (tid == 0)
    S_MOV_R             R60, R85, CTRL_ALU(1)               ; B
    S_MOV_R             R61, R88, CTRL_ALU(1)               ; split_k
    S_MOV_R             R62, R84, CTRL_ALU(1)               ; split_id
    S_MOV_R             R63, R50, CTRL_ALU(1)               ; p_start
    S_MOV_R             R64, R70, CTRL_ALU(1)               ; sk_tok_off
    S_MOV_R             R65, R75, CTRL_ALU(1)               ; b_wave_stride
    S_MOV_R             R66, R74, CTRL_ALU(1)               ; tok_off
    S_MOV_R             R67, R57, CTRL_ALU(1)               ; s
    S_ISETP_U32_I       CMP_EQ, P0, R53, 0, CTRL_YLD(12)
    S_STS_128           RZ, K8V4MS_FAV_SMEM_META,  R60, CTRL_RD(5, 1), PRED_P0
    S_STS_128           RZ, K8V4MS_FAV_SMEM_META2, R64, CTRL_RD(5, 2), PRED_P0

    ; --- Cooperative Q_f32 -> clamped Q_f16 Load into SMEM 0x0000..0x5FFF ---
    ; R74 = tok_off, R57 = s preserved across entire .k8msfav_qlp loop!
    S_SHF_R_U32_I       R86, R55, 1, CTRL_ALU(1)            ; qh_loc (0..5)
    S_LOP3_I            R87, R55, 1, LOP3_AND, CTRL_ALU(6)  ; dh (0..1)
    S_IMAD_I            R88, R56, 6, R86, CTRL_ALU(1)       ; qh = kh*6 + qh_loc (0..11)
    S_IMAD_I            R87, R87, 4, RZ,  CTRL_ALU(1)       ; t_base = dh * 4 (0 or 4)
    S_MOV_I             R72, K8V4MS_F32_F16_MAX, CTRL_ALU(1) ; +65504.0f
    S_MOV_I             R73, K8V4MS_F32_F16_MIN, CTRL_ALU(1) ; -65504.0f
    S_MOV_I             R84, 0, CTRL_WAIT(32, 6)            ; k = 0..3, drain meta STS B5

.k8msfav_qlp:
    S_ISETP_U32_I       CMP_GE, P0, R84, 4, CTRL_YLD(13)
    S_BRA               .k8msfav_qdone, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R89, R87, R84, RZ, CTRL_ALU(6)      ; t = t_base + k (0..7)
    S_ISETP_U32_R       CMP_LT, P0, R89, R85, CTRL_ALU(1)   ; t < B? (warp-uniform!)
    S_MOV_I             R68, 0, CTRL_ALU(1)
    S_MOV_I             R69, 0, CTRL_ALU(1)
    S_MOV_I             R70, 0, CTRL_ALU(1)
    S_MOV_I             R71, 0, CTRL_YLD(10)                ; P0 >= 14c
    S_BRA               .k8msfav_qst, PRED_NP0, CTRL_ALU(5)

    ; 64-bit Q pointer: q_base_f32_va + ((tok_off + t)*3072 + qh*256 + lane*8) * 4
    S_IADD3_R           R90, R74, R89, RZ, CTRL_ALU(6)      ; g_tok = tok_off + t
    S_IMAD_I            R90, R90, 3072, RZ, CTRL_ALU(4)
    S_IMAD_I            R90, R88, 256, R90, CTRL_ALU(4)
    S_IMAD_I            R90, R54, 8,   R90, CTRL_ALU(1)
    S_MOV_C0            R76, 0x168, CTRL_ALU(1)
    S_MOV_C0            R77, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R90, 4, R76, CTRL_ALU(6)
    S_LDG_E_128         R60, R76, 0,  CTRL_WR(0, 1)         ; q[0..3] (B0)
    S_LDG_E_128         R64, R76, 16, CTRL_WR(4, 2)         ; q[4..7] (B4; distinct from F2F B0..B3!)
    S_NOP               CTRL_WAIT(1, 1)
    K8V4MS_CLAMP_PACK4_F16 R60, R61, R62, R63, R68, R69, R72, R73
    S_NOP               CTRL_WAIT(16, 1)
    K8V4MS_CLAMP_PACK4_F16 R64, R65, R66, R67, R70, R71, R72, R73

.k8msfav_qst:
    ; q_sm_off = (qh_loc * 8 + t) * 512 + ((lane ^ t) << 4)
    S_IMAD_I            R90, R86, 8, R89, CTRL_ALU(1)
    S_LOP3_R            R91, R54, R89, LOP3_XOR, CTRL_ALU(6) ; col16_swiz = lane ^ t
    S_SHF_R_U32_2R      R90, RZ, 23, R90, CTRL_ALU(1)        ; row * 512
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(4)        ; col16_swiz * 16
    S_IADD3_R           R90, R90, R91, RZ, CTRL_ALU(6)
    S_STS_128           R90, K8V4MS_FAV_SMEM_Q, R68, CTRL_RD(5, 2)
    S_IADD3_I           R84, R84, 1, RZ, CTRL_WAIT(32, 6)    ; wait B5 before next k
    S_BRA               .k8msfav_qlp, PRED_PT, CTRL_ALU(5)

.k8msfav_qdone:
    ; Initialize FP32 O[0..31] = 0, softmax state, unpack constants
    %assign _oi 0
    %rep 32
        S_MOV_I         _oi, K8V4MS_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R48, K8V4MS_F32_NEG_INF, CTRL_ALU(1) ; m_row = -inf
    S_MOV_I             R49, K8V4MS_F32_ZERO,    CTRL_ALU(1) ; l_part = 0.0f
    S_MOV_I             R58, K8V4MS_F16X2_8,     CTRL_ALU(1) ; +8.0h
    S_MOV_I             R59, K8V4MS_F16X2_NEG_9, CTRL_ALU(1) ; -9.0h
    S_MOV_I             R76, 0, CTRL_ALU(1)
    S_MOV_I             R77, 0, CTRL_ALU(1)
    S_MOV_I             R78, 0, CTRL_ALU(1)
    S_MOV_I             R79, 0, CTRL_ALU(1)
    S_MOV_I             R80, 0, CTRL_ALU(1)
    S_MOV_I             R81, 0, CTRL_ALU(1)

    ; Initialize persistent 64-bit per-slot K8V4 pointers from AttnSlotDesc[s] (R57 = s)
    S_ISETP_U32_I       CMP_LT, P0, R55, 8, CTRL_YLD(13)    ; warps 0..7?
    S_BRA               .k8msfav_ptr_w8, PRED_NP0, CTRL_ALU(5)

    S_MOV_C0            R60, 0x170, CTRL_ALU(1)             ; desc_va lo
    S_MOV_C0            R61, 0x174, CTRL_ALU(6)             ; desc_va hi
    S_IMAD_WIDE_U32_I   R60, R57, 64, R60, CTRL_ALU(6)      ; desc_ptr
    S_LDG_E_64          R76, R60, 0x00, CTRL_WR(0, 1)       ; kv_k_q8_va  (2-aligned)
    S_LDG_E_64          R78, R60, 0x10, CTRL_WR(0, 1)       ; kv_v_fp4_va (2-aligned)
    S_LDG_E_64          R80, R60, 0x18, CTRL_WR(0, 2)       ; kv_v_sc_va  (2-aligned)

    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)            ; p_loc = tid >> 4 (0..15)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4) ; vec16 = tid & 15
    S_IADD3_R           R84, R50, R84, RZ, CTRL_ALU(1)      ; p_glob0 = p_start + p_loc
    S_SHF_R_U32_I       R86, R85, 1, CTRL_ALU(6)            ; g32 = vec16 >> 1 (0..7)
    S_IMAD_I            R87, R56, 256, RZ, CTRL_ALU(1)      ; kh * 256
    S_IMAD_I            R88, R56, 16,  RZ, CTRL_ALU(4)      ; kh * 16
    S_IMAD_I            R87, R85, 16, R87, CTRL_ALU(6)      ; loc_k_q8  = kh*256 + vec16*16
    S_SHF_R_U32_I       R89, R87, 1, CTRL_ALU(1)            ; loc_v_fp4 = kh*128 + vec16*8
    S_IMAD_I            R88, R86, 2,  R88, CTRL_ALU(5)      ; loc_v_sc  = kh*16  + g32*2
    S_IMAD_WIDE_U32_I   R76, R84, 512, R76, CTRL_WAIT(1, 1) ; + uint64(p_glob0)*512 (wait B0)
    S_IMAD_WIDE_U32_I   R78, R84, 256, R78, CTRL_ALU(1)     ; + uint64(p_glob0)*256
    S_IMAD_WIDE_U32_I   R80, R84, 32,  R80, CTRL_ALU(4)     ; + uint64(p_glob0)*32
    S_IMAD_WIDE_U32_I   R76, R87, 1,   R76, CTRL_ALU(1)     ; + loc_k_q8  (64-bit carry!)
    S_IMAD_WIDE_U32_I   R78, R89, 1,   R78, CTRL_ALU(1)     ; + loc_v_fp4 (64-bit carry!)
    S_IMAD_WIDE_U32_I   R80, R88, 1,   R80, CTRL_ALU(6)     ; + loc_v_sc  (64-bit carry!)
    S_BRA               .k8msfav_ptr_done, PRED_PT, CTRL_ALU(5)

.k8msfav_ptr_w8:
    S_ISETP_U32_I       CMP_EQ, P0, R55, 8, CTRL_YLD(13)    ; warp 8?
    S_BRA               .k8msfav_ptr_done, PRED_NP0, CTRL_ALU(5)

    S_MOV_C0            R60, 0x170, CTRL_ALU(1)             ; desc_va lo
    S_MOV_C0            R61, 0x174, CTRL_ALU(6)             ; desc_va hi
    S_IMAD_WIDE_U32_I   R60, R57, 64, R60, CTRL_ALU(6)      ; desc_ptr
    S_LDG_E_64          R76, R60, 0x08, CTRL_WR(0, 2)       ; kv_k_sc_va (2-aligned)
    S_IADD3_R           R84, R50, R54, RZ, CTRL_ALU(1)      ; p_glob0 = p_start + lane
    S_IMAD_I            R88, R56, 16, RZ, CTRL_ALU(5)       ; kh * 16 (R84 -> IMAD.WIDE = 6c)
    S_IMAD_WIDE_U32_I   R76, R84, 32, R76, CTRL_WAIT(1, 4)  ; + uint64(p_glob0)*32 (wait B0)
    S_IMAD_WIDE_U32_I   R76, R88, 1,  R76, CTRL_ALU(6)      ; + kh * 16 (64-bit carry!)

.k8msfav_ptr_done:
    ; Issue Tile-0 KV prefetch BEFORE Q_f16 BAR.SYNC to overlap DRAM latency early!
    K8V4MS_FAV_ISSUE_KV_PREFETCH R50, t0
    S_BAR_SYNC          CTRL_ALU(6)                         ; Q_f16 & meta visible to CTA

    ; ========================================================================
    ; MAIN INNER KV TILE LOOP (Bc = 32; 100% identical to k_fa_verify_hmma_k8v4_sm70,
    ; 588 slots << 768 slots / 12 KiB L0I$ Law 5!)
    ; ========================================================================
.k8msfav_tilelp:
    ; --- Phase 1: Cooperative 1x Zero-Rounding INT8 K + SWAR FP4-E2M1 V Unpack (0 SHFL!) ---
    S_ISETP_U32_I       CMP_LT, P0, R55, 8, CTRL_YLD(13)    ; warps 0..7?
    S_BRA               .k8msfav_upk_w8, PRED_NP0, CTRL_ALU(5)

    S_SHF_R_U32_I       R84, R53, 4, CTRL_ALU(1)            ; p_loc = tid >> 4 (0..15)
    S_LOP3_I            R85, R53, 15, LOP3_AND, CTRL_ALU(4) ; vec16 = tid & 15
    S_SHF_R_U32_2R      R86, RZ, 23, R84, CTRL_ALU(1)       ; p_loc * 512
    S_SHF_R_U32_2R      R87, RZ, 31, R85, CTRL_ALU(1)       ; c16_0 = vec16 * 2 (0..30)
    S_LOP3_I            R88, R84, 3, LOP3_AND, CTRL_ALU(1)  ; p_loc & 3
    S_SHF_R_U32_I       R89, R84, 1, CTRL_ALU(4)            ; p_loc >> 1
    S_LOP3_I            R89, R89, 4, LOP3_AND, CTRL_ALU(1)  ; (p_loc >> 1) & 4
    S_SHF_R_U32_I       R90, R87, 3, CTRL_ALU(1)            ; c16_0 >> 3
    S_SHF_R_U32_I       R91, R87, 4, CTRL_ALU(4)            ; c16_0 >> 4 (0 or 1)
    S_LOP3_R            R89, R88, R89, LOP3_OR, CTRL_ALU(1) ; s_k = (p&3)|((p>>1)&4)
    S_LOP3_I            R90, R90, 1, LOP3_AND, CTRL_ALU(4)  ; sb_v0 = (c16_0 >> 3) & 1

    ; K_f16 store addrs: R84 = c0, R85 = c1 (R84 ^ 16)
    S_LOP3_R            R84, R87, R90, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R84, R84, R89, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R84, RZ, 28, R84, CTRL_ALU(4)
    S_IADD3_R           R84, R86, R84, RZ, CTRL_ALU(4)
    S_LOP3_I            R85, R84, 16, LOP3_XOR, CTRL_ALU(1)

    ; V_f16 base store addr R86 (< 0x2000; v_st1..3 derived via XOR inside V loop)
    S_LOP3_R            R91, R87, R91, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R91, R91, R88, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R91, RZ, 28, R91, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 29, R90, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R90, RZ, CTRL_ALU(4)

    ; Unpack K_q8 chunk 0 & chunk 1 (HADD2 -> STS gap >= 9c)
    K8V4MS_UNPACK16_S8_TO_H2 R32, R60, 1, 5
    S_STS_128           R84, (K8V4MS_FAV_SMEM_K + 0x0000), R60, CTRL_RD(5, 4)
    S_STS_128           R85, (K8V4MS_FAV_SMEM_K + 0x0000), R64, CTRL_RD(5, 1)

    K8V4MS_UNPACK16_S8_TO_H2 R36, R68, 0, 5
    S_STS_128           R84, (K8V4MS_FAV_SMEM_K + 0x2000), R68, CTRL_RD(5, 4)
    S_STS_128           R85, (K8V4MS_FAV_SMEM_K + 0x2000), R72, CTRL_RD(5, 2)

    ; Wait B1 (V_fp4 + V_sc f16) & unpack 2x16 dims via compact 4-iter SWAR loop
    K8V4MS_T14_UNPACK_V_FP4_LOOP k8msfav
    S_BRA               .k8msfav_kv_ready, PRED_PT, CTRL_ALU(5)

.k8msfav_upk_w8:
    S_ISETP_U32_I       CMP_EQ, P0, R55, 8, CTRL_YLD(13)
    S_BRA               .k8msfav_kv_ready, PRED_NP0, CTRL_ALU(5)

    S_SHF_R_U32_2R      R84, RZ, 30, R54, CTRL_WAIT(1, 6)
    S_STS               R84, (K8V4MS_FAV_SMEM_KSC + 0x000), R32, CTRL_RD(5, 1)
    S_STS               R84, (K8V4MS_FAV_SMEM_KSC + 0x080), R33, CTRL_RD(5, 1)
    S_STS               R84, (K8V4MS_FAV_SMEM_KSC + 0x100), R34, CTRL_RD(5, 1)
    S_STS               R84, (K8V4MS_FAV_SMEM_KSC + 0x180), R35, CTRL_RD(5, 2)

.k8msfav_kv_ready:
    S_NOP               CTRL_WAIT(35, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 2: QK^T via HMMA.884.F32.F32.RC ---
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

    K8V4MS_FAV_QK_GROUP_64 R32, (K8V4MS_FAV_SMEM_Q + 0),   (K8V4MS_FAV_SMEM_K + 0),   R87, k8msfav_g0
    S_LOP3_I            R87, R87, 1, LOP3_XOR, CTRL_ALU(4)
    K8V4MS_FAV_QK_GROUP_64 R40, (K8V4MS_FAV_SMEM_Q + 128), (K8V4MS_FAV_SMEM_K + 128), R87, k8msfav_g1

    S_SHF_R_U32_I       R88, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R89, R54, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R91, R55, 1, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R88, R88, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R88, R88, 8, R89, CTRL_ALU(6)
    S_SHF_R_U32_2R      R88, RZ, 30, R88, CTRL_ALU(1)
    S_SHF_R_U32_2R      R91, RZ, 24, R91, CTRL_ALU(4)
    S_IADD3_R           R88, R88, R91, RZ, CTRL_ALU(6)
    S_LDS_64            R60, R88, (K8V4MS_FAV_SMEM_KSC + 0x00), CTRL_WR(0, 1)
    S_LDS_64            R62, R88, (K8V4MS_FAV_SMEM_KSC + 0x10), CTRL_WR(0, 1)
    S_LDS_64            R64, R88, (K8V4MS_FAV_SMEM_KSC + 0x80), CTRL_WR(1, 1)
    S_LDS_64            R66, R88, (K8V4MS_FAV_SMEM_KSC + 0x90), CTRL_WR(1, 2)

    S_FMUL_I            R60, R60, K8V4MS_F32_8, CTRL_WAIT(1, 1)
    S_FMUL_I            R61, R61, K8V4MS_F32_8, CTRL_ALU(1)
    S_FMUL_I            R62, R62, K8V4MS_F32_8, CTRL_ALU(1)
    S_FMUL_I            R63, R63, K8V4MS_F32_8, CTRL_ALU(1)
    S_FMUL_I            R69, R64, K8V4MS_F32_8, CTRL_WAIT(2, 1)
    S_FMUL_I            R68, R65, K8V4MS_F32_8, CTRL_ALU(1)
    S_FMUL_I            R71, R66, K8V4MS_F32_8, CTRL_ALU(1)
    S_FMUL_I            R70, R67, K8V4MS_F32_8, CTRL_ALU(1)

    S_FMUL_R            R32, R32, R60, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R61, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R60, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R61, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R62, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R63, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R62, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R63, CTRL_ALU(1)

    S_FFMA_R            R32, R40, R69, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R41, R68, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R42, R69, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R43, R68, R35, CTRL_ALU(1)
    S_FFMA_R            R36, R44, R71, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R45, R70, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R46, R71, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R47, R70, R39, CTRL_ALU(4)

    ; --- Phase 3: Cross-dh Reduction (S_red 6 KiB) + 32-Lane Split Softmax ---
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

    S_STS_64            R90, (K8V4MS_FAV_SMEM_S + 0x000), R32, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R90, (K8V4MS_FAV_SMEM_S + 0x100), R34, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (K8V4MS_FAV_SMEM_S + 0x000), R36, CTRL_RD(5, 1), PRED_P1
    S_STS_64            R91, (K8V4MS_FAV_SMEM_S + 0x100), R38, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_LDS_64            R40, R90, (K8V4MS_FAV_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R42, R90, (K8V4MS_FAV_SMEM_S + 0x100), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R44, R91, (K8V4MS_FAV_SMEM_S + 0x000), CTRL_WR(0, 1), PRED_P2
    S_LDS_64            R46, R91, (K8V4MS_FAV_SMEM_S + 0x100), CTRL_WR(0, 2), PRED_P2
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

    S_SEL_I             R87, RZ, 2, P2, CTRL_ALU(1)
    S_LOP3_I            R88, R54, 1, LOP3_AND, CTRL_ALU(4)
    S_IADD3_R           R87, R87, R88, RZ, CTRL_ALU(6)
    S_IMAD_I            R87, R85, 4, R87, CTRL_ALU(6)

    S_IADD3_R           R88, R52, R87, RZ, CTRL_ALU(4)
    S_IADD3_I           R88, R88, 1,   RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R88, R51, CTRL_YLD(13)
    S_SEL_R             R88, R88, R51, P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R89, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R90, R54, 2, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R89, R89, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R90, R89, 8, R90, CTRL_ALU(6)
    S_IADD3_R           R64, R50, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R65, R64, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R66, R64, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R67, R64, 5, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R64, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R65, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R66, R88, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R67, R88, CTRL_ALU(1)
    S_MOV_I             R68, K8V4MS_F32_NEG_INF, CTRL_YLD(11)
    S_FSEL_R            R60, R60, R68, P1, CTRL_ALU(1)
    S_FSEL_R            R61, R61, R68, P2, CTRL_ALU(1)
    S_FSEL_R            R62, R62, R68, P3, CTRL_ALU(1)
    S_FSEL_R            R63, R63, R68, P4, CTRL_ALU(6)

    S_FMAX_R            R64, R60, R61, CTRL_ALU(1)
    S_FMAX_R            R65, R62, R63, CTRL_ALU(6)
    S_FMAX_R            R64, R64, R65, CTRL_ALU(6)
    S_SHFL_BFLY         R65, R64, 2, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R65, R64, 4, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R65, R64, 8, CTRL_WR(0, 2)
    S_FMAX_R            R64, R64, R65, CTRL_WAIT(1, 8)

    S_FSETP_R           CMP_GT, P0, R64, R48, CTRL_ALU(1)
    S_FSUB_R            R65, R48, R64, CTRL_ALU(1)
    S_MOV_I             R66, K8V4MS_F32_NEG_150, CTRL_ALU(1)
    S_MOV_I             R67, K8V4MS_F32_ONE, CTRL_ALU(2)
    S_FMUL_I            R65, R65, K8V4MS_F32_LOG2E, CTRL_ALU(8)
    S_FMAX_R            R65, R65, R66, CTRL_ALU(8)
    S_MUFU              MUFU_EX2, R65, R65, CTRL_WR(4, 2)
    S_FSEL_R            R48, R64, R48, P0, CTRL_ALU(8)

    S_FSUB_R            R60, R60, R48, CTRL_ALU(1)
    S_FSUB_R            R61, R61, R48, CTRL_ALU(1)
    S_FSUB_R            R62, R62, R48, CTRL_ALU(1)
    S_FSUB_R            R63, R63, R48, CTRL_ALU(4)
    S_FMUL_I            R60, R60, K8V4MS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R61, R61, K8V4MS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R62, R62, K8V4MS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R63, R63, K8V4MS_F32_LOG2E, CTRL_ALU(6)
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
    S_STS               R84, K8V4MS_FAV_SMEM_CORR, R68, CTRL_RD(5, 1), PRED_P1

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
    S_STS               R88, K8V4MS_FAV_SMEM_P, R60, CTRL_RD(5, 1)
    S_STS               R89, K8V4MS_FAV_SMEM_P, R62, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; --- Phase 4: Software-Pipelined NEXT-Tile KV Prefetch behind PV! ---
    S_IADD3_I           R57, R50, 32, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R57, R51, CTRL_YLD(13)
    S_BRA               .k8msfav_pv_start, PRED_NP0, CTRL_ALU(5)

    S_MOV_I             R84, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, R55, 8, CTRL_YLD(12)
    S_IMAD_WIDE_U32_I   R76, R84, 16384, R76, CTRL_ALU(1), PRED_P1 ; K_q8  += 32*512
    S_IMAD_WIDE_U32_I   R78, R84, 8192,  R78, CTRL_ALU(1), PRED_P1 ; V_fp4 += 32*256
    S_IMAD_WIDE_U32_I   R80, R84, 1024,  R80, CTRL_ALU(1), PRED_P1 ; V_sc  += 32*32
    S_ISETP_U32_I       CMP_EQ, P2, R55, 8, CTRL_YLD(12)
    S_IMAD_WIDE_U32_I   R76, R84, 1024,  R76, CTRL_ALU(6), PRED_P2 ; K_sc  += 32*32
    K8V4MS_FAV_ISSUE_KV_PREFETCH R57, nxt

.k8msfav_pv_start:
    ; --- Phase 5: O-Rescale (VOTE.ANY skip when corr == 1.0f!) + PV HMMA.884 ---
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
    S_LDS               R60, R90, (K8V4MS_FAV_SMEM_CORR + 0), CTRL_WR(2, 1)
    S_LDS               R61, R90, (K8V4MS_FAV_SMEM_CORR + 8), CTRL_WR(2, 2)

    S_MOV_I             R91, K8V4MS_F32_ONE, CTRL_WAIT(4, 6)
    S_FSETP_R           CMP_NE, P1, R60, R91, CTRL_ALU(1)
    S_FSETP_R           CMP_NE, P2, R61, R91, CTRL_YLD(12)
    S_VOTE_ANY          R90, P3, P1, CTRL_YLD(13)
    S_BRA               .k8msfav_skip_m0, PRED_NP3, CTRL_ALU(5)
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
.k8msfav_skip_m0:
    S_VOTE_ANY          R90, P3, P2, CTRL_YLD(13)
    S_BRA               .k8msfav_skip_m1, PRED_NP3, CTRL_ALU(5)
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
.k8msfav_skip_m1:
    S_IMAD_I            R89, R88, 4, R87, CTRL_ALU(4)
    S_IMAD_I            R84, R84, 8, R89, CTRL_ALU(1)
    S_IMAD_I            R90, R85, 16, RZ, CTRL_ALU(4)
    S_IMAD_I            R90, R86, 4, R90, CTRL_ALU(4)
    S_SHF_R_U32_2R      R84, RZ, 26, R84, CTRL_ALU(1)
    S_SHF_R_U32_I       R62, R89, 1, CTRL_ALU(1)
    S_LOP3_I            R63, R89, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R90, R90, R85, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_I       R91, R86, 1, CTRL_ALU(2)
    S_LOP3_I            R62, R62, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R63, RZ, 30, R63, CTRL_ALU(1)
    S_LOP3_R            R90, R90, R87, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R91, R91, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R87, RZ, 23, R87, CTRL_ALU(1)
    S_LOP3_R            R85, R62, R63, LOP3_XOR, CTRL_ALU(2)
    S_LOP3_R            R91, R88, R91, LOP3_XOR, CTRL_ALU(1)
    S_SHF_R_U32_2R      R90, RZ, 28, R90, CTRL_ALU(3)
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)
    S_IADD3_R           R86, R87, R90, RZ, CTRL_ALU(4)
    S_IADD3_R           R86, R86, R91, RZ, CTRL_ALU(4)
    S_LOP3_I            R87, R86, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R88, R86, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R89, R86, 48, LOP3_XOR, CTRL_ALU(1)
    S_MOV_I             R90, 0, CTRL_ALU(6)

.k8msfav_pvlp:
    S_LOP3_R            R91, R90, R85, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R91, RZ, 29, R91, CTRL_ALU(4)
    S_IADD3_R           R91, R84, R91, RZ, CTRL_ALU(6)
    S_LDS_64            R60, R91, K8V4MS_FAV_SMEM_P, CTRL_WR(2, 1)
    S_LDS_64            R64, R86, K8V4MS_FAV_SMEM_V, CTRL_WR(2, 1)
    S_LDS_64            R66, R87, K8V4MS_FAV_SMEM_V, CTRL_WR(2, 1)
    S_LDS_64            R68, R88, K8V4MS_FAV_SMEM_V, CTRL_WR(3, 1)
    S_LDS_64            R70, R89, K8V4MS_FAV_SMEM_V, CTRL_WR(3, 2)

    K8V4MS_HMMA_RR4     R0,  R60, R64, CTRL_WAIT(4, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4MS_HMMA_RR4     R8,  R60, R66, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4MS_HMMA_RR4     R16, R60, R68, CTRL_WAIT(8, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    K8V4MS_HMMA_RR4     R24, R60, R70, CTRL_ALU(2),     CTRL_ALU(2)

    S_IADD3_I           R86, R86, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R87, R87, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R88, R88, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R89, R89, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R90, R90, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P0, R90, 8, CTRL_YLD(13)
    S_BRA               .k8msfav_pvlp, PRED_P0, CTRL_ALU(5)

    S_MOV_R             R50, R57, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .k8msfav_ep, PRED_NP0, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .k8msfav_tilelp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 6: Epilogue — Deferred l_row Reduction + Tight Wave Split-K Stores
    ; ========================================================================
.k8msfav_ep:
    S_SHFL_BFLY         R60, R49, 2, CTRL_WR_WAIT(2, 3, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 4, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 6)
    S_SHFL_BFLY         R60, R49, 8, CTRL_WR(2, 4)
    S_FADD_R            R49, R49, R60, CTRL_WAIT(4, 4)

    S_MOV_I             R61, K8V4MS_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R62, K8V4MS_F32_NEG_BIG, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P0, R48, R61, CTRL_YLD(12)
    S_FSEL_R            R48, R62, R48, P0, CTRL_ALU(4)

    ; Load {B=R64, split_k=R65, split_id=R66, p_start=R67} & {sk_tok_off=R68, b_wave_stride=R69}
    S_LDS_128           R64, RZ, K8V4MS_FAV_SMEM_META,  CTRL_WR(2, 1)
    S_LDS_64            R68, RZ, K8V4MS_FAV_SMEM_META2, CTRL_WR(2, 2)

    S_SHF_R_U32_I       R84, R55, 1, CTRL_ALU(1)            ; qh_loc (0..5)
    S_LOP3_I            R85, R55, 1, LOP3_AND, CTRL_ALU(1)  ; dh (0..1)
    S_SHF_R_U32_I       R86, R54, 4, CTRL_ALU(1)            ; is_hi = lane >> 4
    S_LOP3_I            R87, R54, 1, LOP3_AND, CTRL_ALU(1)  ; lane & 1
    S_LOP3_I            R88, R54, 14, LOP3_AND, CTRL_ALU(4) ; lane & 14
    S_ISETP_U32_R       CMP_EQ, P1, R86, R85, CTRL_ALU(1)   ; is_owner
    S_ISETP_U32_I       CMP_EQ, P2, R88, 0,   CTRL_ALU(1)   ; 1 lane per my_row
    S_IMAD_I            R89, R56, 6, R84, CTRL_ALU(6)       ; qh = kh*6 + qh_loc (0..11)
    S_SEL_I             R90, RZ, 2, P1, CTRL_ALU(4)         ; 0 or 2
    S_IADD3_R           R90, R90, R87, RZ, CTRL_ALU(6)
    S_IMAD_I            R90, R85, 4, R90, CTRL_WAIT(4, 6)   ; my_row (0..7), wait B2!

    ; Store ml_part[slot] = {m_row, l_row} if (lane&14)==0 && my_row < B && p_start < sp+my_row+1
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)        ; end_pos = start_pos + my_row + 1
    S_ISETP_U32_R       CMP_LT, P3, R90, R64, CTRL_ALU(1)   ; my_row < B
    S_ISETP_U32_R       CMP_LT, P4, R67, R91, CTRL_YLD(12)  ; p_start < end_pos
    S_SEL_I             R72, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P3, CTRL_ALU(1)
    S_SEL_I             R74, RZ, 1, P4, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R74, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P5, R72, 0, CTRL_ALU(1)     ; P5 = all 3 true

    S_IADD3_R           R70, R68, R90, RZ, CTRL_ALU(1)      ; sk_row = sk_tok_off + my_row
    S_IMAD_R            R71, R69, R65, RZ, CTRL_ALU(5)      ; b_wave_stride * split_k (R70 -> IMAD = 6c)
    S_IMAD_I            R73, R70, 12, R89, CTRL_ALU(4)      ; sk_row*12 + qh
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)     ; slot = (sk_row*12+qh)*sk + split_id
    S_MOV_C0            R76, 0x160, CTRL_ALU(1)             ; sk_buf_va
    S_MOV_C0            R77, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R76, R71, 12288, R76, CTRL_ALU(4)   ; + uint64(b_wave_stride*sk) * 12288
    S_IMAD_WIDE_U32_I   R76, R73, 8,     R76, CTRL_ALU(6)   ; + uint64(slot) * 8 (P5 >= 22c!)
    S_STG_E_64          R76, 0, R48, CTRL_RD(5, 2), PRED_P5

    ; Prepare d0 = dh*128 + qp*32 + (lane&2) for O_part STG.E.64
    S_SHF_R_U32_I       R74, R54, 2, CTRL_ALU(1)
    S_LOP3_I            R75, R54, 2, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R74, R74, 3, LOP3_AND, CTRL_ALU(6)  ; qp (0..3)
    S_IMAD_I            R75, R74, 32, R75, CTRL_ALU(4)
    S_IMAD_I            R75, R85, 128, R75, CTRL_ALU(1)     ; d0 (0..254)
    S_IMAD_I            R90, R86, 4, R87, CTRL_ALU(6)       ; m0 = (lane>>4)*4 + (lane&1)

    ; Store row m0 (distinct guard predicate P3 -> 0 WAR on B5!)
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R90, R64, CTRL_ALU(1)   ; m0 < B
    S_ISETP_U32_R       CMP_LT, P2, R67, R91, CTRL_YLD(12)  ; p_start < sp + m0 + 1
    S_SEL_I             R72, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P2, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P3, R72, 0, CTRL_ALU(1)
    S_IADD3_R           R70, R68, R90, RZ, CTRL_ALU(6)      ; sk_row0 = sk_tok_off + m0
    S_IMAD_I            R73, R70, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)     ; slot0
    S_MOV_C0            R78, 0x160, CTRL_ALU(1)
    S_MOV_C0            R79, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R78, R73, 1024, R78, CTRL_ALU(4)    ; + uint64(slot0) * 1024
    S_IMAD_WIDE_U32_I   R78, R75, 4,    R78, CTRL_ALU(6)    ; + d0 * 4 (P3 >= 22c!)
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_STG_E_64      R78, (_dt*32 + 0),  (_ob+0), CTRL_RD(5, 1), PRED_P3
        S_STG_E_64      R78, (_dt*32 + 16), (_ob+4), CTRL_RD(5, 1), PRED_P3
        %assign _dt (_dt + 1)
    %endrep

    ; Store row m1 = m0 + 2 (dedicated ptr R80:R81 + guard P4 -> 0 MIO addr/pred WAR!)
    S_IADD3_I           R90, R90, 2, RZ, CTRL_ALU(4)        ; m1
    S_IADD3_R           R91, R52, R90, RZ, CTRL_ALU(4)
    S_IADD3_I           R91, R91, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R90, R64, CTRL_ALU(1)   ; m1 < B
    S_ISETP_U32_R       CMP_LT, P2, R67, R91, CTRL_YLD(12)  ; p_start < sp + m1 + 1
    S_SEL_I             R72, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R73, RZ, 1, P2, CTRL_ALU(4)
    S_LOP3_R            R72, R72, R73, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P4, R72, 0, CTRL_ALU(1)
    S_IADD3_R           R70, R68, R90, RZ, CTRL_ALU(6)      ; sk_row1 = sk_tok_off + m1
    S_IMAD_I            R73, R70, 12, R89, CTRL_ALU(4)
    S_IMAD_R            R73, R73, R65, R66, CTRL_ALU(1)     ; slot1
    S_MOV_C0            R80, 0x160, CTRL_ALU(1)
    S_MOV_C0            R81, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R80, R73, 1024, R80, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R80, R75, 4,    R80, CTRL_ALU(6)    ; P4 >= 22c!
    %assign _dt 0
    %rep 4
        %assign _ob (_dt * 8)
        S_STG_E_64      R80, (_dt*32 + 0),  (_ob+2), CTRL_RD(5, 1), PRED_P4
        %if _dt < 3
            S_STG_E_64  R80, (_dt*32 + 16), (_ob+6), CTRL_RD(5, 1), PRED_P4
        %else
            S_STG_E_64  R80, (_dt*32 + 16), (_ob+6), CTRL_RD(5, 2), PRED_P4
        %endif
        %assign _dt (_dt + 1)
    %endrep

    S_NOP               CTRL_WAIT(32, 1)                    ; drain all STG B5
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    K8V4MS_PAD_256      k_fa_verify_hmma_k8v4_ms_sm70

%ifdef K8V4MS_STANDALONE
sass_kernels_end:
%endif
