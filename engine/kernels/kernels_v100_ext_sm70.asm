; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_v100_ext_sm70.asm - Pure NASM Volta SM70 (GV100) SASS Upgrades (PR #7)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. Pre-FP8 Tensor Core target (SM70).
; Assembles both standalone (for offline codec/auditor/emulator verification)
; and via %include inside engine/kernels/kernels_all_q38.asm.
;
; Kernel Inventory (7 Pure-SASS SM70 Kernels):
;   1. k_pr7_tap_f32_to_f16_clamped_sm70     [-65504, 65504] FMNMX + NaN->0 guard
;   2. k_pr7_fast_divmod_u32_sm70            Host-precomputed exact FastDivmod
;   3. k_pr7_i8g64_v2_unpack_test_sm70       0x4800 (+8.0h) - 9.0h v2 unpack (opt-in)
;   4. k_pr7_top20_merge_sm70                Zero-logits-HBM2 Top-20 merge (B=1..8)
;   5. k_pr7_flash_decode_fp16q_q8kv_sm70    V-reg prefetch + FP16-Q HMMA.884 FD
;   6. k_pr7_kv_pack_fp4_nope_sm70           Asymmetric RoPE-Q8 / NoPE-FP4-E2M1 pack
;   7. k_pr7_flash_decode_q8rope_fp4nope_sm70 Asymmetric RoPE-Q8 / NoPE-FP4-E2M1 FD
; ============================================================================

%ifndef SASS_SM70_INC
%define PR7_STANDALONE 1
bits 64
default rel
%include "sass_sm70.inc"

%macro S_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

section .rodata
align 256
global sass_kernels_start, sass_kernels_end
sass_kernels_start:
%endif

; --- Guarded FP32 / FP16x2 Constants ---
%ifndef PR7_F32_ZERO
%define PR7_F32_ZERO            0x00000000
%define PR7_F32_ONE             0x3f800000
%define PR7_F32_NEG_INF         0xff800000
%define PR7_F32_NEG_BIG         0xf1800000  ; -1.267e30f (safe softmax floor)
%define PR7_F32_LOG2E           0x3fb8aa3b  ; 1.44269504f
%define PR7_F32_F16_MAX         0x477fe000  ; +65504.0f
%define PR7_F32_F16_MIN         0xc77fe000  ; -65504.0f
%define PR7_F32_8               0x41000000  ; +8.0f  (128.0 / sqrt(256.0))
%define PR7_F32_127             0x42fe0000  ; +127.0f
%define PR7_F32_128             0x43000000  ; +128.0f
%define PR7_F32_INV_127         0x3c010204  ; 1.0f / 127.0f
%define PR7_F32_INV_SQRT256     0x3d800000  ; 0.0625f = 1.0 / sqrt(256)
%define PR7_F32_INV_256         0x3b800000  ; 1.0f / 256.0f
%define PR7_F32_EPS_1E6         0x358637bd  ; 1.0e-6f (RMSNorm eps)
%define PR7_F32_6               0x40c00000  ; +6.0f (FP4-E2M1 max)
%define PR7_F32_INV_6           0x3e2aaaab  ; 1.0f / 6.0f
%define PR7_F32_0P25            0x3e800000  ; 0.25f
%define PR7_F32_0P75            0x3f400000  ; 0.75f
%define PR7_F32_1P25            0x3fa00000  ; 1.25f
%define PR7_F32_1P75            0x3fe00000  ; 1.75f
%define PR7_F32_2P5             0x40200000  ; 2.5f
%define PR7_F32_3P5             0x40600000  ; 3.5f
%define PR7_F32_5P0             0x40a00000  ; 5.0f
%define PR7_F32_MAGIC_U32       0x4b000000  ; 2^23
%define PR7_F32_NEG_MAGIC_P128  0xcb000080  ; -(2^23 + 128)
%define PR7_F16X2_1024          0x64006400  ; {+1024.0h, +1024.0h} (v1)
%define PR7_F16X2_NEG_1152      0xe480e480  ; {-1152.0h, -1152.0h} (v1)
%define PR7_F16X2_8             0x48004800  ; {+8.0h,    +8.0h}    (v2)
%define PR7_F16X2_NEG_9         0xc880c880  ; {-9.0h,    -9.0h}    (v2)
%define PR7_F16X2_16384         0x74007400  ; {+16384.0h,+16384.0h} (FP4 bias restore)
%define PR7_REUSE_C             (1 << 60)
%endif

; Export all 7 PR #7 SM70 SASS kernels
global k_pr7_tap_f32_to_f16_clamped_sm70
global k_pr7_fast_divmod_u32_sm70
global k_pr7_i8g64_v2_unpack_test_sm70
global k_pr7_top20_merge_sm70
global k_pr7_flash_decode_fp16q_q8kv_sm70
global k_pr7_kv_pack_fp4_nope_sm70
global k_pr7_flash_decode_q8rope_fp4nope_sm70

; ============================================================================
; SHARED PR #7 VOLTA SM70 SASS MACROS
; ============================================================================

; 1. Clamp single FP32 reg to [-r_max, +r_max] with NaN -> +0.0f guard.
;    Uses scratch predicate P0. Preserves -0.0f and all finite values in range.
;    Args: %1=reg, %2=r_max (+65504.0f), %3=r_min (-65504.0f)
%macro PR7_CLAMP_F16_VAL 3
    S_FSETP_R           CMP_EQ, P0, %1, %1, CTRL_ALU(6)
    S_SEL_R            %1, %1, RZ, P0, CTRL_ALU(6)
    S_FMIN_R            %1, %1, %2, CTRL_ALU(6)
    S_FMAX_R            %1, %1, %3, CTRL_ALU(6)
%endmacro

; Clamp + Pack 4 FP32 regs (%1..%4) -> 2 packed FP16x2 regs (%5, %6)
; Uses r_max=%7, r_min=%8, and ONLY XU barriers 0 & 2 (drained between pairs so
; barriers 1, 3, 4, 5 remain 100% free for overlapped LDG prefetch pipelines!).
%macro PR7_CLAMP_PACK4_F16 8
    PR7_CLAMP_F16_VAL   %1, %7, %8
    PR7_CLAMP_F16_VAL   %2, %7, %8
    PR7_CLAMP_F16_VAL   %3, %7, %8
    PR7_CLAMP_F16_VAL   %4, %7, %8
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(2, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(5, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(0, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(2, 4)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(5, 6)
%endmacro

; 2. Host-Precomputed Exact FastDivmod (Robison 2005 / Granlund-Montgomery):
;    Exact for ALL u32 dividends n in [0..2^32-1] and ALL u32 divisors d >= 1!
;    Zero XU barriers, zero MUFU.RCP, zero branches!
;
;    Dynamic runtime divisor variant (4 integer ALU instructions):
;      r_q_pair (even): quotient written into (r_q_pair + 1), low scratch in r_q_pair
;      r_rem:           remainder n - q*d
;      r_n, r_d, r_mul: inputs
;      r_add_pair (even): (add, 0) precomputed by pr7_fast_divmod_prepare
;      r_smul:          shift multiplier (1 << (32-s) for s>=1, 0xFFFFFFFF for s==0)
;      r_sadd_pair (even): (shift_add, 0) (0 for s>=1, 0xFFFFFFFF for s==0)
;      r_tmp_pair (even): scratch pair
%macro FAST_DIVMOD_U32_DYN 9
    S_IMAD_WIDE_U32_R   %9, %3, %5, %6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   %1, (%9+1), %7, %8, CTRL_ALU(6)
    S_IMAD_R            %9, (%1+1), %4, RZ, CTRL_ALU(6)
    S_ISUB_R            %2, %3, %9, CTRL_ALU(6)
%endmacro

;    Compile-time constant shift variant (3 ops for q+mul, 4 ops for q+r):
;      %1=r_q, %2=r_rem, %3=r_n, %4=r_d, %5=r_mul, %6=r_add_pair, %7=imm_shift, %8=r_tmp_pair
%macro FAST_DIVMOD_U32_IMM 8
    S_IMAD_WIDE_U32_R   %8, %3, %5, %6, CTRL_ALU(6)
    S_SHF_R_U32_I       %1, (%8+1), %7, CTRL_ALU(6)
    S_IMAD_R            %8, %1, %4, RZ, CTRL_ALU(6)
    S_ISUB_R            %2, %3, %8, CTRL_ALU(6)
%endmacro

; 3. DIA_I8G64_V2_UNPACK: 12-instruction / 8-weight exact INT8->FP16x2 unpack.
;    With r_magic=0x48004800 (+8.0h), r_bias=0xc880c880 (-9.0h), S_eff=FP16(S*128):
;      PRMT(0x5150/0x5352, 0x48004800) -> 8.0 + u/128.0
;      HADD2(-9.0h)                    -> (u - 128)/128.0 = q_s8/128.0 in [-1, 127/128]
;      HMUL2(S_eff_h2)                 -> exact q_s8 * S (128x deeper normal FP16!)
;    Also bit-exact for v1 when r_magic=0x64006400, r_bias=0xe480e480, S_eff=S!
;    Args: %1=dst4_base(R32..R35), %2=q_lo, %3=q_hi, %4=S_h2, %5=r_magic, %6=r_bias, %7=wait_mask
%macro DIA_I8G64_V2_UNPACK 7
    S_PRMT_I            (%1+0), %2, 0x5150, %5, (CTRL_WAIT(%7, 1) | PR7_REUSE_C)
    S_PRMT_I            (%1+1), %2, 0x5352, %5, (CTRL_ALU(1)      | PR7_REUSE_C)
    S_PRMT_I            (%1+2), %3, 0x5150, %5, (CTRL_ALU(1)      | PR7_REUSE_C)
    S_PRMT_I            (%1+3), %3, 0x5352, %5, CTRL_ALU(6)
    S_HADD2_R           (%1+0), (%1+0), %6, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%1+1), (%1+1), %6, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%1+2), (%1+2), %6, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           (%1+3), (%1+3), %6, CTRL_ALU(9)
    S_HMUL2_R           (%1+0), (%1+0), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%1+1), (%1+1), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%1+2), (%1+2), %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           (%1+3), (%1+3), %4, CTRL_ALU(9)
%endmacro

; 4. Warp-wide FP32 sum / max reductions (bar 0, scratch %2)
%macro PR7_WARP_SUM_F32 2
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

%macro PR7_WARP_MAX_F32 2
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

; 5. Unpack 1 packed FP4-E2M1 byte (low 8 bits of %2) -> exact scaled FP16x2 in %1
;    %1=dst_h2, %2=src_byte_u32, %3=r_16384h2, %4=r_scale_h2, %5=tmp0, %6=tmp1
%macro PR7_UNPACK_FP4_BYTE_H2 6
    ; lo nibble (bits 3:0): s=(b&8)<<12, em=(b&7)<<9 -> bits [15] and [11:9]
    S_LOP3_I            %5, %2, 0x00000008, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %6, %2, 0x00000007, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            %5, %5, 4096, RZ, CTRL_ALU(1)
    S_IMAD_I            %6, %6, 512,  RZ, CTRL_ALU(6)
    S_LOP3_R            %1, %5, %6, LOP3_OR, CTRL_ALU(1)
    ; hi nibble (bits 7:4): s=(b&0x80)<<24, em=(b&0x70)<<21 -> bits [31] and [27:25]
    S_LOP3_I            %5, %2, 0x00000080, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %6, %2, 0x00000070, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            %5, %5, 16777216, RZ, CTRL_ALU(1)
    S_IMAD_I            %6, %6, 2097152,  RZ, CTRL_ALU(6)
    S_LOP3_3R           %1, %1, %5, %6, 0xfe, CTRL_ALU(6)   ; A | B | C (LUT=0xfe)
    S_HMUL2_R           %1, %1, %3, CTRL_ALU(9)             ; exact FP16x2 in [-6, +6]
    S_HMUL2_R           %1, %1, %4, CTRL_ALU(9)             ; scaled FP16x2
%endmacro

; 6. Quantize single FP32 value %2 (multiplied by inv_scale %3) -> 4-bit FP4-E2M1 code in %1
;    Uses P0..P1, scratch %4 (|scaled|), %5 (sign bit), %6 (const temp)
%macro PR7_QUANT_FP4_E2M1 6
    S_FMUL_R            %4, %2, %3, CTRL_ALU(6)             ; scaled = x * (6.0 / amax)
    S_LOP3_I            %5, %2, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       %5, %5, 28, CTRL_ALU(1)             ; sign_bit in bit 3 (0 or 8)
    S_LOP3_I            %4, %4, 0x7fffffff, LOP3_AND, CTRL_ALU(6) ; |scaled|
    S_MOV_I             %1, 0, CTRL_ALU(1)
    ; Exact OCP FP4-E2M1 round-to-nearest-even (GT on even->odd, GE on odd->even)
    S_MOV_I             %6, PR7_F32_0P25, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, PR7_F32_0P75, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, PR7_F32_1P25, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, PR7_F32_1P75, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, PR7_F32_2P5, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, PR7_F32_3P5, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(1), PRED_P0
    S_MOV_I             %6, PR7_F32_5P0, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, %4, %6, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(4), PRED_P0
    S_ISETP_U32_I       CMP_NE, P0, %1, 0, CTRL_YLD(13)     ; canonical +0.0 for mag==0
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6), PRED_P0
%endmacro

; 7. Strict total-order comparator for Top-20:
;    Sets P1 = (v > bv) || (v == bv && (id < bid || (id == bid && pos < bpos)))
;    Inputs: %1=v, %2=id, %3=pos, %4=bv, %5=bid, %6=bpos; clobbers P1..P3, R24..R27, R31
%macro PR7_T20_SET_BETTER_P1 6
    S_FSETP_R           CMP_GT, P1, %1, %4, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, %1, %4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, %2, %5, CTRL_YLD(12)
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R24, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I             R25, 1, CTRL_ALU(1), PRED_P2
    S_MOV_I             R26, 1, CTRL_ALU(1), PRED_P3
    S_ISETP_U32_R       CMP_EQ, P1, %2, %5, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, %3, %6, CTRL_YLD(12)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R27, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I             R31, 1, CTRL_ALU(6), PRED_P3
    S_LOP3_3R           R26, R27, R31, R26, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3R           R24, R25, R26, R24, LOP3_AB_OR_C, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R24, 0, CTRL_ALU(6)
%endmacro

; 8. Evaluate candidate (R28=v, R29=id, R17=pos) against prev (R0,R1,R2) & local best (R20,R21,R22)
%macro PR7_T20_TRY_CAND 0
    S_FSETP_R           CMP_EQ, P1, R28, R28, CTRL_ALU(6)
    S_MOV_I             R19, PR7_F32_NEG_INF, CTRL_ALU(6)
    S_SEL_R             R28, R28, R19, P1, CTRL_ALU(6)
    PR7_T20_SET_BETTER_P1 R28, R29, R17, R20, R21, R22
    S_MOV_R             R18, R24, CTRL_ALU(6)
    S_FSETP_R           CMP_LT, P1, R28, R0, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, R28, R0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R29, R1, CTRL_YLD(12)
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R24, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I             R25, 1, CTRL_ALU(1), PRED_P2
    S_MOV_I             R26, 1, CTRL_ALU(1), PRED_P3
    S_ISETP_U32_R       CMP_EQ, P1, R29, R1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R17, R2, CTRL_YLD(12)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R27, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I             R31, 1, CTRL_ALU(6), PRED_P3
    S_LOP3_3R           R26, R27, R31, R26, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3R           R24, R25, R26, R24, LOP3_AB_OR_C, CTRL_ALU(6)
    S_SEL_I             R24, R24, 1, P6, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R24, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R18, 0, CTRL_ALU(6)
    S_SEL_R             R20, R28, R20, P1, CTRL_ALU(1)
    S_SEL_R             R21, R29, R21, P1, CTRL_ALU(1)
    S_SEL_R             R22, R17, R22, P1, CTRL_ALU(6)
%endmacro

; ============================================================================
; KERNEL 1: k_pr7_tap_f32_to_f16_clamped_sm70
;   Drop-in ABI upgrade for DFlash2 tap F32->FP16 cast with FMNMX [-65504, 65504]
;   saturation + NaN->0.0f guard! Permanently blocks BOS / attention-sink spikes
;   from injecting Inf->NaN rows into the FP16 drafter KV ring.
;   grid = (B, 1, 1), block = 256, regs = 32, smem = 0x400
;   c0[0x160] u64 dst_f16_va     ([B, 5120] f16)
;   c0[0x168] u64 src_f32_va     ([B, 5120] f32)
;   c0[0x170] u32 clamp_max_f32  (optional positive clamp limit; 0 -> +65504.0f)
; ============================================================================
align 256
k_pr7_tap_f32_to_f16_clamped_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; b (0..B-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_f32_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R30, 0x170, CTRL_ALU(6)             ; optional clamp_max_f32
    ; Sanitize clamp_max_f32: |val|, NaN/0 -> +65504.0f, cap <= +65504.0f
    S_LOP3_I            R30, R30, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    S_FSETP_R           CMP_EQ, P1, R30, R30, CTRL_ALU(6)
    S_SEL_I             R30, R30, PR7_F32_F16_MAX, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R30, 0, CTRL_ALU(6)
    S_SEL_I             R30, R30, PR7_F32_F16_MAX, P1, CTRL_ALU(6)
    S_MOV_I             R31, PR7_F32_F16_MAX, CTRL_ALU(6)
    S_FMIN_R            R30, R30, R31, CTRL_ALU(6)          ; +clamp_max in (0, +65504]
    S_LOP3_I            R31, R30, 0x80000000, LOP3_XOR, CTRL_ALU(6) ; -clamp_max

    S_IMAD_I            R2, R1, 5120, RZ, CTRL_WAIT(3, 6)
    S_IMAD_I            R2, R0, 4,    R2, CTRL_ALU(6)       ; b*5120 + tid*4
    S_IMAD_WIDE_U32_I   R4, R2, 2,    R4, CTRL_ALU(1)       ; dst_ptr
    S_IMAD_WIDE_U32_I   R6, R2, 4,    R6, CTRL_ALU(6)       ; src_ptr

    ; Barriers 1, 3, 4 exclusively for LDG (100% disjoint from PR7_CLAMP_PACK4_F16 bars 0, 2!)
    S_LDG_E_128         R8,  R6, 0,     CTRL_WR(1, 1)
    S_LDG_E_128         R12, R6, 4096,  CTRL_WR(3, 1)
    S_LDG_E_128         R16, R6, 8192,  CTRL_WR(4, 2)

    S_NOP               CTRL_WAIT(2, 1)                     ; wait bar 1 (R8..11)
    S_LDG_E_128         R20, R6, 12288, CTRL_WR(1, 1)       ; reuse drained bar 1!
    PR7_CLAMP_PACK4_F16 R8,  R9,  R10, R11, R28, R29, R30, R31
    S_STG_E_64          R4,  0,    R28, CTRL_RD(5, 1)

    S_NOP               CTRL_WAIT(40, 1)                    ; wait bar 3 (R12..15) + bar 5
    S_LDG_E_128         R24, R6, 16384, CTRL_WR(3, 1)       ; reuse drained bar 3!
    PR7_CLAMP_PACK4_F16 R12, R13, R14, R15, R28, R29, R30, R31
    S_STG_E_64          R4,  2048, R28, CTRL_RD(5, 1)

    S_NOP               CTRL_WAIT(48, 1)                    ; wait bar 4 (R16..19) + bar 5
    PR7_CLAMP_PACK4_F16 R16, R17, R18, R19, R28, R29, R30, R31
    S_STG_E_64          R4,  4096, R28, CTRL_RD(5, 1)

    S_NOP               CTRL_WAIT(34, 1)                    ; wait bar 1 (R20..23) + bar 5
    PR7_CLAMP_PACK4_F16 R20, R21, R22, R23, R28, R29, R30, R31
    S_STG_E_64          R4,  6144, R28, CTRL_RD(5, 1)

    S_NOP               CTRL_WAIT(40, 1)                    ; wait bar 3 (R24..27) + bar 5
    PR7_CLAMP_PACK4_F16 R24, R25, R26, R27, R28, R29, R30, R31
    S_STG_E_64          R4,  8192, R28, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 2: k_pr7_fast_divmod_u32_sm70
;   Host-precomputed exact unsigned 32-bit division & remainder (0 XU barriers!).
;   Exact across ALL u32 dividends n in [0..2^32-1] and ALL u32 divisors d >= 1.
;   grid = (ceil(N/256), 1, 1), block = 256, regs = 32, smem = 0x0
;   c0[0x160] u64 out_q_va
;   c0[0x168] u64 out_r_va
;   c0[0x170] u64 in_n_va
;   c0[0x178] u32 N
;   c0[0x17c] u32 d
;   c0[0x180] u32 mul
;   c0[0x184] u32 add
;   c0[0x188] u32 shift_mul
;   c0[0x18c] u32 shift_add
; ============================================================================
align 256
k_pr7_fast_divmod_u32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)              ; N
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)              ; d
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)              ; mul
    S_MOV_C0            R6, 0x184, CTRL_ALU(1)              ; add_lo
    S_MOV_I             R7, 0,     CTRL_ALU(1)              ; add_hi = 0
    S_MOV_C0            R5, 0x188, CTRL_ALU(1)              ; shift_mul
    S_MOV_C0            R8, 0x18c, CTRL_ALU(1)              ; shift_add_lo
    S_MOV_I             R9, 0,     CTRL_ALU(6)              ; shift_add_hi = 0

    S_IMAD_I            R10, R1, 256, R0, CTRL_WAIT(3, 6)   ; idx = cta*256 + tid
    S_ISETP_U32_R       CMP_GE, P0, R10, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; out_q_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)             ; out_r_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x170, CTRL_ALU(1)             ; in_n_va
    S_MOV_C0            R17, 0x174, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R16, R10, 4, R16, CTRL_ALU(6)
    S_LDG_E             R11, R16, 0, CTRL_WR(0, 2)          ; n (bar 0)
    S_IMAD_WIDE_U32_I   R12, R10, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R10, 4, R14, CTRL_ALU(6)

    S_NOP               CTRL_WAIT(1, 1)
    FAST_DIVMOD_U32_DYN R18, R22, R11, R3, R4, R6, R5, R8, R20
    ; Quotient is in R19 (R18+1), remainder is in R22!
    S_STG_E             R12, 0, R19, CTRL_RD(5, 1)
    S_STG_E             R14, 0, R22, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 3: k_pr7_i8g64_v2_unpack_test_sm70
;   Opt-in 0x4800 (+8.0h) - 9.0h offset-binary INT8->FP16x2 unpack (diamond-vfp6-v2)
;   preserving 100% bit-exact backward compatibility when v2_flag == 0 (v1).
;   grid = (ceil(N_groups / 4), 1, 1), block = 32 (1 warp), regs = 48, smem = 0x0
;   Each group of 64 weights is owned by 8 lanes (grp_in_warp = lane >> 3,
;   sub = lane & 7 -> 8 weights per lane!).
;   c0[0x160] u64 dst_f16_va  ([N_groups, 64] f16)
;   c0[0x168] u64 src_q8_va   ([N_groups, 64] u8, u = q_s8 + 128)
;   c0[0x170] u64 src_sc_va   ([N_groups] u16 FP16 scale: S if v1, S*128 if v2)
;   c0[0x178] u32 N_groups
;   c0[0x17c] u32 v2_flag     (0 = v1 0x6400/-1152h, 1 = v2 0x4800/-9h)
; ============================================================================
align 256
k_pr7_i8g64_v2_unpack_test_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)              ; N_groups
    S_MOV_C0            R3, 0x17c, CTRL_ALU(6)              ; v2_flag

    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(6)
    S_MOV_I             R24, PR7_F16X2_8, CTRL_ALU(1)
    S_MOV_I             R25, PR7_F16X2_NEG_9, CTRL_ALU(6)
    S_SEL_I             R26, R24, PR7_F16X2_1024,     P1, CTRL_ALU(1) ; r_magic
    S_SEL_I             R27, R25, PR7_F16X2_NEG_1152, P1, CTRL_ALU(6) ; r_bias

    S_SHF_R_U32_I       R4, R0, 3, CTRL_WAIT(3, 1)          ; grp_in_warp (0..3)
    S_LOP3_I            R5, R0, 7, LOP3_AND, CTRL_ALU(6)    ; sub (0..7)
    S_IMAD_I            R6, R1, 4, R4, CTRL_ALU(6)          ; g_idx = cta*4 + grp_in_warp
    S_ISETP_U32_R       CMP_GE, P0, R6, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R8,  0x160, CTRL_ALU(1)             ; dst_f16_va
    S_MOV_C0            R9,  0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)             ; src_q8_va
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)             ; src_sc_va
    S_MOV_C0            R13, 0x174, CTRL_ALU(6)

    S_IMAD_I            R7, R6, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R5, 8,  R7, CTRL_ALU(6)         ; elem_off = g_idx*64 + sub*8
    S_IMAD_WIDE_U32_I   R8,  R7, 2, R8,  CTRL_ALU(1)        ; &dst_f16[elem_off] (16B aligned!)
    S_IMAD_WIDE_U32_I   R10, R7, 1, R10, CTRL_ALU(1)        ; &src_q8[elem_off]  (8B aligned!)
    S_IMAD_WIDE_U32_I   R12, R6, 2, R12, CTRL_ALU(6)        ; &src_sc[g_idx]

    S_LDG_E_64          R14, R10, 0, CTRL_WR(0, 1)          ; q_lo=R14, q_hi=R15 (bar 0)
    S_LDG_E_U16         R16, R12, 0, CTRL_WR(1, 2)          ; sc_u16 (bar 1)
    S_PRMT_I            R16, R16, 0x1010, RZ, CTRL_WAIT(2, 6) ; S_h2

    DIA_I8G64_V2_UNPACK R32, R14, R15, R16, R26, R27, 1
    S_STG_E_128         R8, 0, R32, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 4: k_pr7_top20_merge_sm70
;   Zero-Logits-HBM2 per-CTA Top-K (K=1..20) exact merger across GPU 0 & GPU 1
;   candidate arrays for B=1..8 Verify rows!
;   Uses strict total order (val DESC, id ASC, pos ASC) streaming directly from
;   L2-resident candidate arrays:
;     - Tiny 1 KiB SMEM (0x400 -> zero carveout risk, full CTA occupancy!)
;     - Unbounded N_a + N_b (handles full 2-GPU 6400 + 6400 = 12,800 in 1 pass!)
;     - Zero duplicate emissions on -Inf / NaN / N_total < K (pads empty slots
;       cleanly with {-Inf, 0xFFFFFFFF})!
;   grid = (B, 1, 1), block = 256 (8 warps), regs = 48, smem = 0x400 (1 KiB)
;   SMEM Layout:
;     0x0000..0x005F: warp_best_val[8], warp_best_id[8], warp_best_pos[8]
;     0x0060..0x006B: broadcast prev_winner {prev_val, prev_id, prev_pos}
;   cbuf0 ABI:
;     0x160 u64 out_val_va    ([B, K] f32)
;     0x168 u64 out_id_va     ([B, K] u32)
;     0x170 u64 val_a_va      ([B, N_a] f32; 0 -> N_a = 0)
;     0x178 u64 id_a_va       ([B, N_a] u32; 0 -> idx + vocab_off_a)
;     0x180 u64 val_b_va      ([B, N_b] f32; 0 -> N_b = 0)
;     0x188 u64 id_b_va       ([B, N_b] u32; 0 -> idx + vocab_off_b)
;     0x190 u32 N_a           (unbounded!)
;     0x194 u32 N_b           (unbounded!)
;     0x198 u32 K             (1..20; 0 -> 20)
;     0x19c u32 vocab_off_a
;     0x1a0 u32 vocab_off_b
; ============================================================================
align 256
k_pr7_top20_merge_sm70:
    S_S2R               R36, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R37, SR_CTAID_X, CTRL_WR(1, 1)      ; b (0..B-1)
    S_S2R               R38, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R4,  0x170, CTRL_ALU(1)             ; val_a_va
    S_MOV_C0            R5,  0x174, CTRL_ALU(1)
    S_MOV_C0            R6,  0x178, CTRL_ALU(1)             ; id_a_va
    S_MOV_C0            R7,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)             ; val_b_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)             ; id_b_va
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x190, CTRL_ALU(1)             ; N_a
    S_MOV_C0            R41, 0x194, CTRL_ALU(1)             ; N_b
    S_MOV_C0            R43, 0x198, CTRL_ALU(6)             ; K

    S_ISETP_U32_I       CMP_NE, P0, R43, 0, CTRL_ALU(6)
    S_SEL_I             R43, R43, 20, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P0, R43, 20, CTRL_ALU(6)
    S_SEL_I             R43, R43, 20, P0, CTRL_ALU(6)

    S_SHF_R_U32_I       R39, R36, 5, CTRL_WAIT(7, 1)        ; warp_id (0..7)
    S_LOP3_R            R12, R4, R5, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R13, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R13, 0, CTRL_ALU(6)
    S_SEL_I             R40, R40, 0, P0, CTRL_ALU(1)
    S_SEL_I             R41, R41, 0, P1, CTRL_ALU(6)

    S_LOP3_R            R14, R6,  R7,  LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R14, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R15, 0, CTRL_ALU(6)

    S_IMAD_R            R12, R37, R40, RZ, CTRL_ALU(1)
    S_IMAD_R            R13, R37, R41, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R12, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R13, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R13, 4, R10, CTRL_ALU(6)

    S_MOV_C0            R44, 0x19c, CTRL_ALU(1)             ; vocab_off_a
    S_MOV_C0            R45, 0x1a0, CTRL_ALU(1)             ; vocab_off_b
    S_MOV_I             R0,  0,     CTRL_ALU(1)
    S_MOV_I             R1,  0,     CTRL_ALU(1)
    S_MOV_I             R2,  0,     CTRL_ALU(1)
    S_MOV_I             R46, 0,     CTRL_ALU(6)             ; k = 0

.pr7_t20_klp:
    S_ISETP_U32_R       CMP_GE, P0, R46, R43, CTRL_YLD(13)
    S_BRA               .pr7_t20_exit, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P6, R46, 0, CTRL_ALU(1)     ; P6 = (k > 0)
    S_MOV_I             R20, PR7_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R21, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R22, 0xffffffff, CTRL_ALU(1)

    S_MOV_R             R16, R36, CTRL_ALU(6)
.pr7_t20_scana:
    S_ISETP_U32_R       CMP_GE, P0, R16, R40, CTRL_YLD(13)
    S_BRA               .pr7_t20_scanb_init, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R16, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R16, 4, R6, CTRL_ALU(6)
    S_LDG_E             R28, R32, 0, CTRL_WR(0, 1)
    S_IADD3_R           R29, R16, R44, RZ, CTRL_ALU(1)
    S_LDG_E             R29, R34, 0, CTRL_WR(1, 2), PRED_P4
    S_MOV_R             R17, R16, CTRL_WAIT(3, 6)
    PR7_T20_TRY_CAND
    S_IADD3_I           R16, R16, 256, RZ, CTRL_ALU(6)
    S_BRA               .pr7_t20_scana, PRED_PT, CTRL_ALU(5)

.pr7_t20_scanb_init:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MOV_R             R16, R36, CTRL_ALU(6)
.pr7_t20_scanb:
    S_ISETP_U32_R       CMP_GE, P0, R16, R41, CTRL_YLD(13)
    S_BRA               .pr7_t20_wred, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R32, R16, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R16, 4, R10, CTRL_ALU(6)
    S_LDG_E             R28, R32, 0, CTRL_WR(0, 1)
    S_IADD3_R           R29, R16, R45, RZ, CTRL_ALU(1)
    S_LDG_E             R29, R34, 0, CTRL_WR(1, 2), PRED_P5
    S_IADD3_R           R17, R40, R16, RZ, CTRL_WAIT(3, 6)
    PR7_T20_TRY_CAND
    S_IADD3_I           R16, R16, 256, RZ, CTRL_ALU(6)
    S_BRA               .pr7_t20_scanb, PRED_PT, CTRL_ALU(5)

.pr7_t20_wred:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    %assign _t20_sh 16
    %rep 5
        S_SHFL_BFLY     R28, R20, _t20_sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     R29, R21, _t20_sh, CTRL_WR(1, 1)
        S_SHFL_BFLY     R30, R22, _t20_sh, CTRL_WR(2, 4)
        S_NOP           CTRL_WAIT(7, 1)
        PR7_T20_SET_BETTER_P1 R28, R29, R30, R20, R21, R22
        S_SEL_R         R20, R28, R20, P1, CTRL_ALU(1)
        S_SEL_R         R21, R29, R21, P1, CTRL_ALU(1)
        S_SEL_R         R22, R30, R22, P1, CTRL_ALU(6)
        %assign _t20_sh (_t20_sh >> 1)
    %endrep

    S_SHL_I             R18, R39, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R38, 0, CTRL_YLD(13)
    S_STS               R18, 0x0000, R20, CTRL_RD(5, 1), PRED_P0
    S_STS               R18, 0x0020, R21, CTRL_RD(5, 1), PRED_P0
    S_STS               R18, 0x0040, R22, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_I       CMP_EQ, P0, R39, 0, CTRL_YLD(13)
    S_BRA               .pr7_t20_knext, PRED_NP0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_LT, P1, R38, 8, CTRL_YLD(13)
    S_MOV_I             R20, PR7_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R21, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R22, 0xffffffff, CTRL_ALU(1)
    S_SHL_I             R18, R38, 2, CTRL_ALU(6)
    S_LDS               R20, R18, 0x0000, CTRL_WR(0, 1), PRED_P1
    S_LDS               R21, R18, 0x0020, CTRL_WR(1, 1), PRED_P1
    S_LDS               R22, R18, 0x0040, CTRL_WR(2, 2), PRED_P1
    S_NOP               CTRL_WAIT(7, 6)

    %assign _t20_sh 4
    %rep 3
        S_SHFL_BFLY     R28, R20, _t20_sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     R29, R21, _t20_sh, CTRL_WR(1, 1)
        S_SHFL_BFLY     R30, R22, _t20_sh, CTRL_WR(2, 4)
        S_NOP           CTRL_WAIT(7, 1)
        PR7_T20_SET_BETTER_P1 R28, R29, R30, R20, R21, R22
        S_SEL_R         R20, R28, R20, P1, CTRL_ALU(1)
        S_SEL_R         R21, R29, R21, P1, CTRL_ALU(1)
        S_SEL_R         R22, R30, R22, P1, CTRL_ALU(6)
        %assign _t20_sh (_t20_sh >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R38, 0, CTRL_YLD(13)
    S_BRA               .pr7_t20_knext, PRED_NP0, CTRL_ALU(5)

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)
    S_MOV_C0            R15, 0x16c, CTRL_ALU(6)
    S_IMAD_R            R18, R37, R43, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R18, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R18, 4, R14, CTRL_ALU(6)
    S_STG_E             R12, 0, R20, CTRL_RD(5, 1)
    S_STG_E             R14, 0, R21, CTRL_RD(5, 1)
    S_STS               RZ,  0x0060, R20, CTRL_RD(5, 1)
    S_STS               RZ,  0x0064, R21, CTRL_RD(5, 1)
    S_STS               RZ,  0x0068, R22, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.pr7_t20_knext:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R0, RZ, 0x0060, CTRL_WR(0, 1)
    S_LDS               R1, RZ, 0x0064, CTRL_WR(1, 1)
    S_LDS               R2, RZ, 0x0068, CTRL_WR(2, 2)
    S_BAR_SYNC          CTRL_WAIT(7, 6)
    S_IADD3_I           R46, R46, 1, RZ, CTRL_ALU(6)
    S_BRA               .pr7_t20_klp, PRED_PT, CTRL_ALU(5)

.pr7_t20_exit:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 5: k_pr7_flash_decode_fp16q_q8kv_sm70
;   V-Byte Register Prefetch + FP16-Q Volta HMMA.884 FlashDecode over Q8_0_64 KV.
;   Eliminates Q quantization error (K9) completely while overlapping V HBM2
;   loads in registers behind QK HMMA.884 + online softmax, reusing the single
;   2 KiB KV SMEM tile for K then V, and using HMMA.884 for BOTH Q*K^T and P*V!
;
;   grid = (4, split_k, 1) [kh = ctaid.x >> 1 (0..1), qgrp = ctaid.x & 1 (0..1)]
;   block = 128 (4 warps: warps 0..2 own 3 GQA Q-heads each; all 4 warps cooperate
;                on coalesced 16B K/V loads), regs = 64, smem = 0x9F00 (39.75 KiB)
;   SMEM Layout (<= 64 KiB carveout):
;     0x0000..0x2FFF: Q_f16[3w][8t][256]      (12 KiB: unquantized FP16 queries!)
;     0x3000..0x8FFF: O_f32[3w][8t][256]      (24 KiB: FP32 output accumulators)
;     0x9000..0x97FF: KV_q8[8][256] s8        (2 KiB: shared K then V tile!)
;     0x9800..0x98FF: K_sc[8][4] f32 (+0x00), V_sc[8][4] f32 (+0x80)
;     0x9900..0x9BFF: S_f32[3w][8][8] f32     (768 B)
;     0x9C00..0x9D7F: P_f16[3w][8][8] f16     (384 B)
;     0x9D80..0x9E3F: ml_smem[3w][8][2] f32   (192 B: {m, l})
;     0x9E40..0x9E9F: alpha_smem[3w][8] f32   (96 B: softmax rescale factor)
;   cbuf0 ABI (100% drop-in compatible with k_flash_decode_q8_0_64_red_sm70!):
;     0x160 u64 sk_buf_va     0x168 u64 q_f32_va      0x170 u64 kv_k_q8_va
;     0x178 u64 kv_k_sc_va    0x180 u64 kv_v_q8_va    0x188 u64 kv_v_sc_va
;     0x190 u64 state_va      0x198 u32 split_k (0->32)
;     0x19c u32 start_pos_imm 0x1a0 u32 B_imm (1..8)
; ============================================================================
align 256
k_pr7_flash_decode_fp16q_q8kv_sm70:
    S_S2R               R56, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R60, SR_CTAID_X, CTRL_WR(1, 1)      ; cta_x (0..3)
    S_S2R               R61, SR_CTAID_Y, CTRL_WR(2, 1)      ; split_id
    S_S2R               R57, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R42, 0x190, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R43, 0x194, CTRL_ALU(1)
    S_MOV_C0            R48, 0x19c, CTRL_ALU(1)             ; start_pos_imm
    S_MOV_C0            R49, 0x1a0, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R44, 0x198, CTRL_ALU(6)             ; split_k

    S_LOP3_R            R45, R42, R43, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R44, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R45, 0, CTRL_YLD(12)
    S_LDG_E             R48, R42, 0,  CTRL_WR(4, 1), PRED_P0 ; start_pos (bar 4)
    S_LDG_E             R49, R42, 16, CTRL_WR(4, 2), PRED_P0 ; B (bar 4)
    S_SEL_I             R44, R44, 32, P1, CTRL_WAIT(15, 6)  ; split_k, wait S2R

    S_SHF_R_U32_I       R58, R56, 5, CTRL_ALU(1)            ; warp_id (0..3)
    S_ISETP_U32_I       CMP_EQ, P0, R49, 0, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R49, 8, CTRL_ALU(6)
    S_SEL_I             R49, R49, 8, P0, CTRL_ALU(6)        ; B clamped to 1..8

    ; max_end (R46) = start_pos + B; chunk = max(8, ceil(max_end / split_k))
    S_IADD3_R           R46, R48, R49, RZ, CTRL_ALU(6)      ; max_end
    S_IADD3_R           R30, R46, R44, RZ, CTRL_ALU(4)
    S_IADD3_I           R30, R30, -1,  RZ, CTRL_ALU(6)      ; num = max_end + split_k - 1
    S_I2F_S32           R31, R44, CTRL_ALU(6)
    S_I2F_S32           R32, R30, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(2, 2)
    S_FMUL_R            R31, R32, R31, CTRL_WAIT(4, 6)
    S_F2I_S32_RN        R47, R31, CTRL_WR(0, 2)
    S_IMAD_R            R33, R47, R44, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_GT, P0, R33, R30, CTRL_YLD(13)
    S_IADD3_I           R47, R47, -1, RZ, CTRL_ALU(6), PRED_P0
    S_IMAD_R            R33, R47, R44, RZ, CTRL_ALU(6)
    S_ISUB_R            R33, R30, R33, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R33, R44, CTRL_YLD(13)
    S_IADD3_I           R47, R47, 1, RZ, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I       CMP_GE, P0, R47, 16, CTRL_ALU(6)
    S_SEL_I             R47, R47, 16, P0, CTRL_ALU(6)       ; chunk >= 16 (match k_flash_decode_q8_0_64_red_sm70!)

    S_IMAD_R            R59, R61, R47, RZ, CTRL_ALU(6)      ; p_start = split_id * chunk
    S_ISETP_U32_R       CMP_GE, P0, R59, R46, CTRL_YLD(13)  ; empty split early exit
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IADD3_R           R45, R59, R47, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R45, R45, R46, CTRL_ALU(6)          ; p_end_cta

    S_MOV_I             R55, PR7_F16X2_8,     CTRL_ALU(1)   ; +8.0h
    S_MOV_I             R54, PR7_F16X2_NEG_9, CTRL_ALU(1)   ; -9.0h
    S_SHF_R_U32_I       R53, R60, 1, CTRL_ALU(1)            ; kh (0..1)
    S_LOP3_I            R52, R60, 1, LOP3_AND, CTRL_ALU(6)  ; qgrp (0..1)

    ; --- Step 0: Load Q[0..B-1, qh, 0..255] F32 -> Exact FP16 into Q_f16 SMEM,
    ;             zero O_f32 SMEM, init ml_smem = {-big, 0} (warps 0..2) ---
    S_ISETP_U32_I       CMP_LT, P0, R58, 3, CTRL_YLD(13)
    S_BRA               .pr7_fd_qinit_sync, PRED_NP0, CTRL_ALU(5)

    S_IMAD_I            R30, R53, 6, R58, CTRL_ALU(6)
    S_IMAD_I            R30, R52, 3, R30, CTRL_ALU(6)       ; qh (0..11)
    S_MOV_I             R50, 0, CTRL_ALU(6)                 ; t = 0..7
.pr7_fd_qtlp:
    S_ISETP_U32_I       CMP_GE, P0, R50, 8, CTRL_YLD(13)
    S_BRA               .pr7_fd_qinit_sync, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R31, R58, 8, R50, CTRL_ALU(6)       ; wt = w*8 + t
    S_SHL_I             R32, R31, 3, CTRL_ALU(1)            ; wt * 8
    S_MOV_I             R8,  PR7_F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R9,  PR7_F32_ZERO,    CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R57, 0, CTRL_YLD(13)
    S_STS_64            R32, 0x9D80, R8, CTRL_RD(5, 2), PRED_P1

    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(1)
    S_IMAD_I            R33, R31, 1024, RZ, CTRL_ALU(6)     ; wt * 1024 B
    S_IMAD_I            R33, R57, 32, R33, CTRL_ALU(6)      ; + lane * 32 B
    S_STS_128           R33, 0x3000, R0, CTRL_RD(5, 1)
    S_STS_128           R33, 0x3010, R0, CTRL_RD(5, 2)

    S_ISETP_U32_R       CMP_LT, P2, R50, R49, CTRL_WAIT_YLD(32, 13)
    S_MOV_I             R12, 0, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(1)
    S_MOV_I             R14, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_BRA               .pr7_fd_qst, PRED_NP2, CTRL_ALU(5)

    S_IMAD_I            R34, R50, 3072, RZ, CTRL_ALU(6)     ; t * 12 * 256
    S_IMAD_I            R34, R30, 256,  R34, CTRL_ALU(6)    ; + qh * 256
    S_IMAD_I            R34, R57, 8,    R34, CTRL_ALU(1)    ; + lane * 8
    S_MOV_C0            R26, 0x168, CTRL_ALU(1)             ; q_f32_va
    S_MOV_C0            R27, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R34, 4, R26, CTRL_ALU(6)
    S_LDG_E_128         R4, R26, 0,  CTRL_WR(0, 1)          ; q[0..3]
    S_LDG_E_128         R8, R26, 16, CTRL_WR(1, 2)          ; q[4..7]
    S_MOV_I             R28, PR7_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R29, PR7_F32_F16_MIN, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    PR7_CLAMP_PACK4_F16 R4, R5, R6, R7,   R12, R13, R28, R29
    S_NOP               CTRL_WAIT(2, 1)
    PR7_CLAMP_PACK4_F16 R8, R9, R10, R11, R14, R15, R28, R29

.pr7_fd_qst:
    S_IMAD_I            R33, R31, 512, RZ, CTRL_WAIT(32, 6) ; wt * 512 B
    S_IMAD_I            R33, R57, 16,  R33, CTRL_ALU(6)     ; + lane * 16 B
    S_STS_128           R33, 0x0000, R12, CTRL_RD(5, 2)
    S_IADD3_I           R50, R50, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .pr7_fd_qtlp, PRED_PT, CTRL_ALU(5)

.pr7_fd_qinit_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Main Cooperative KV Tile Loop (TILE_P = 8, V-Byte Register Prefetch!)
    ; ========================================================================
    S_MOV_R             R44, R59, CTRL_ALU(6)               ; p_tile = p_start
.pr7_fd_tilelp:
    S_ISETP_U32_R       CMP_GE, P0, R44, R45, CTRL_YLD(13)
    S_BRA               .pr7_fd_ep, PRED_P0, CTRL_ALU(5)

    S_ISUB_R            R47, R45, R44, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R47, 8, CTRL_ALU(6)
    S_SEL_I             R47, R47, 8, P0, CTRL_ALU(6)

    ; Lanes 0..15 load K_sc (0..7) and V_sc (8..15) into SMEM 0x9800 FIRST
    ; (so R22:R23 stay completely dedicated as V_q8 prefetch address regs!)
    S_ISETP_U32_I       CMP_LT, P3, R56, 16, CTRL_YLD(13)
    S_BRA               .pr7_fd_ldkv, PRED_NP3, CTRL_ALU(5)

    S_LOP3_I            R33, R56, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R56, 3, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R33, R47, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R34, 0,   CTRL_ALU(6)
    S_IADD3_R           R35, R44, R33, RZ, CTRL_ALU(6)
    S_IMAD_I            R35, R35, 8, RZ, CTRL_ALU(6)
    S_IMAD_I            R35, R53, 4, R35, CTRL_ALU(1)
    S_MOV_C0            R26, 0x178, CTRL_ALU(1)
    S_MOV_C0            R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x188, CTRL_ALU(1)
    S_MOV_C0            R29, 0x18c, CTRL_ALU(6)
    S_SEL_R             R26, R26, R28, P5, CTRL_ALU(1)
    S_SEL_R             R27, R27, R29, P5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R35, 4, R26, CTRL_ALU(6)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(6)
    S_LDG_E_128_EF      R20, R26, 0, CTRL_WR(2, 2), PRED_P4 ; 4 FP32 scales (bar 2)
    S_SHL_I             R35, R56, 4, CTRL_ALU(6)
    S_STS_128           R35, 0x9800, R20, CTRL_RD_WAIT(5, 4, 2)
    S_NOP               CTRL_WAIT(32, 1)

.pr7_fd_ldkv:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Cooperative Load: 128 threads x 16B = 2,048B K_q8 -> SMEM 0x9000
    ; AND prefetch ALL 2,048B V_q8 into R40..R43 (bar 1, dedicated addr R22:23) before QK HMMA.884!
    S_SHF_R_U32_I       R30, R56, 4, CTRL_ALU(1)            ; p_loc = tid >> 4 (0..7)
    S_LOP3_I            R31, R56, 15, LOP3_AND, CTRL_ALU(6) ; vec16 = tid & 15
    S_ISETP_U32_R       CMP_LT, P2, R30, R47, CTRL_ALU(6)

    S_IADD3_R           R32, R44, R30, RZ, CTRL_ALU(6)
    S_IMAD_I            R32, R32, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            R32, R53, 256, R32, CTRL_ALU(6)
    S_IMAD_I            R32, R31, 16,  R32, CTRL_ALU(1)
    S_MOV_C0            R26, 0x170, CTRL_ALU(1)
    S_MOV_C0            R27, 0x174, CTRL_ALU(1)
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)
    S_MOV_C0            R23, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R32, 1, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R32, 1, R22, CTRL_ALU(6)

    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R37, 0, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(1)
    S_MOV_I             R39, 0, CTRL_ALU(1)
    S_MOV_I             R40, 0, CTRL_ALU(1)
    S_MOV_I             R41, 0, CTRL_ALU(1)
    S_MOV_I             R42, 0, CTRL_ALU(1)
    S_MOV_I             R43, 0, CTRL_ALU(6)
    S_LDG_E_128_EF      R36, R26, 0, CTRL_WR(0, 1), PRED_P2 ; K_q8 (bar 0)
    S_LDG_E_128_EF      R40, R22, 0, CTRL_WR(1, 1), PRED_P2 ; V_q8 PREFETCHED (bar 1, dedicated R22:23)!

    S_SHL_I             R35, R56, 4, CTRL_ALU(6)
    S_STS_128           R35, 0x9000, R36, CTRL_RD_WAIT(5, 1, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; --- Phase 1: QK HMMA.884.F32.F32 (warps 0..2, 4 quadpairs = 4 g=64 groups!) ---
    S_ISETP_U32_I       CMP_LT, P0, R58, 3, CTRL_YLD(13)
    S_BRA               .pr7_fd_qk_sync, PRED_NP0, CTRL_ALU(5)

    S_SHF_R_U32_I       R50, R57, 2, CTRL_ALU(1)
    S_LOP3_I            R51, R57, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R57, 4, CTRL_ALU(5)
    S_LOP3_I            R50, R50, 3, LOP3_AND, CTRL_ALU(1)  ; qp = grp (0..3)
    S_IMAD_I            R51, R30, 4, R51, CTRL_ALU(6)       ; t_qp (0..7)

    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(1)
    S_MOV_I             R4, 0, CTRL_ALU(1)
    S_MOV_I             R5, 0, CTRL_ALU(1)
    S_MOV_I             R6, 0, CTRL_ALU(1)
    S_MOV_I             R7, 0, CTRL_ALU(6)

    S_IMAD_I            R24, R58, 8,   R51, CTRL_ALU(6)
    S_IMAD_I            R24, R24, 512, RZ,  CTRL_ALU(6)
    S_IMAD_I            R24, R50, 128, R24, CTRL_ALU(1)
    S_IMAD_I            R25, R51, 256, RZ,  CTRL_ALU(6)
    S_IMAD_I            R25, R50, 64,  R25, CTRL_ALU(6)

    S_MOV_I             R31, 0, CTRL_ALU(6)                 ; k4 = 0..15
.pr7_fd_qklp:
    S_ISETP_U32_I       CMP_GE, P0, R31, 16, CTRL_YLD(13)
    S_BRA               .pr7_fd_qkdone, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R32, R31, 8, R24, CTRL_ALU(1)
    S_IMAD_I            R33, R31, 4, R25, CTRL_ALU(6)
    S_LDS_64            R16, R32, 0x0000, CTRL_WR(0, 1)     ; Q_f16 (bar 0)
    S_LDS               R18, R33, 0x9000, CTRL_WR(2, 2)     ; K_s8  (bar 2)
    S_LOP3_I            R18, R18, 0x80808080, LOP3_XOR, CTRL_WAIT(4, 6)
    S_PRMT_I            R20, R18, 0x5150, R55, CTRL_ALU(1)
    S_PRMT_I            R21, R18, 0x5352, R55, CTRL_ALU(6)
    S_HADD2_R           R20, R20, R54, CTRL_ALU(1)
    S_HADD2_R           R21, R21, R54, CTRL_WAIT(1, 9)
    S_HMMA_884_F32_RC   0, R0, R16, R20, R0, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, R2, R16, R20, R2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, R4, R16, R20, R4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, R6, R16, R20, R6, CTRL_ALU(2)
    S_IADD3_I           R31, R31, 1, RZ, CTRL_ALU(6)
    S_BRA               .pr7_fd_qklp, PRED_PT, CTRL_ALU(5)

.pr7_fd_qkdone:
    S_LOP3_I            R32, R51, 2, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R33, R32, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R33, R50, 4,  R33, CTRL_ALU(6)
    S_LDS               R16, R33, 0x9800, CTRL_WR(0, 1)
    S_LDS               R17, R33, 0x9810, CTRL_WR(0, 1)
    S_LDS               R18, R33, 0x9840, CTRL_WR(0, 1)
    S_LDS               R19, R33, 0x9850, CTRL_WR(0, 2)
    S_FMUL_I            R16, R16, PR7_F32_8, CTRL_WAIT(1, 1)
    S_FMUL_I            R17, R17, PR7_F32_8, CTRL_ALU(1)
    S_FMUL_I            R18, R18, PR7_F32_8, CTRL_ALU(1)
    S_FMUL_I            R19, R19, PR7_F32_8, CTRL_YLD(12)

    S_FMUL_R            R0, R0, R16, CTRL_ALU(1)
    S_FMUL_R            R1, R1, R17, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R16, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R17, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R18, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R19, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R18, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R19, CTRL_ALU(6)

    %assign _qr 0
    %rep 8
        S_SHFL_BFLY     R20, _qr, 4, CTRL_WR(0, 4)
        S_FADD_R        _qr, _qr, R20, CTRL_WAIT(1, 6)
        S_SHFL_BFLY     R20, _qr, 8, CTRL_WR(0, 4)
        S_FADD_R        _qr, _qr, R20, CTRL_WAIT(1, 6)
        %assign _qr (_qr + 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P1, R50, 0, CTRL_YLD(13)
    S_BRA               .pr7_fd_smax, PRED_NP1, CTRL_ALU(5)

    S_LOP3_I            R30, R51, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R51, 2, CTRL_ALU(6)
    S_IMAD_I            R30, R31, 4, R30, CTRL_ALU(6)
    S_IMAD_I            R34, R58, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R34, R30, 8,  R34, CTRL_ALU(6)
    S_IADD3_R           R34, R34, R32, RZ, CTRL_ALU(6)
    S_SHL_I             R34, R34, 2, CTRL_ALU(6)
    S_STS_64            R34, 0x9900, R0, CTRL_RD(5, 1)
    S_STS_64            R34, 0x9940, R2, CTRL_RD(5, 1)
    S_STS_64            R34, 0x9910, R4, CTRL_RD(5, 1)
    S_STS_64            R34, 0x9950, R6, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.pr7_fd_smax:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; --- Phase 2: Online Softmax per row m = lane (lanes 0..7 of warps 0..2) ---
    S_ISETP_U32_I       CMP_LT, P1, R57, 8, CTRL_YLD(13)
    S_BRA               .pr7_fd_qk_sync, PRED_NP1, CTRL_ALU(5)

    S_IADD3_R           R30, R48, R57, RZ, CTRL_ALU(4)
    S_IADD3_I           R30, R30, 1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P2, R30, R44, CTRL_ALU(6)
    S_ISUB_R            R31, R30, R44, CTRL_ALU(6)
    S_SEL_I             R31, R31, 0, P2, CTRL_ALU(6)
    S_IMIN_U32_R        R31, R31, R47, CTRL_ALU(6)

    S_IMAD_I            R32, R58, 8, R57, CTRL_ALU(6)
    S_SHL_I             R33, R32, 5, CTRL_ALU(1)
    S_SHL_I             R34, R32, 3, CTRL_ALU(6)
    S_LDS_128           R0, R33, 0x9900, CTRL_WR(0, 1)
    S_LDS_128           R4, R33, 0x9910, CTRL_WR(0, 1)
    S_LDS_64            R8, R34, 0x9D80, CTRL_WR(2, 2)

    S_MOV_I             R10, PR7_F32_NEG_BIG, CTRL_WAIT(1, 1)
    S_MOV_I             R11, PR7_F32_NEG_BIG, CTRL_ALU(6)
    %assign _sn 0
    %rep 8
        S_ISETP_U32_I   CMP_LT, P3, R31, (_sn + 1), CTRL_ALU(6)
        S_SEL_R        _sn, R11, _sn, P3, CTRL_ALU(6)
        S_FMAX_R        R10, R10, _sn, CTRL_ALU(4)
        %assign _sn (_sn + 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P4, R31, 0, CTRL_WAIT_YLD(4, 13)
    S_BRA               .pr7_fd_smax_zero, PRED_P4, CTRL_ALU(5)

    S_FMAX_R            R12, R8, R10, CTRL_ALU(6)
    S_FSUB_R            R13, R8, R12, CTRL_ALU(6)
    S_FMUL_I            R13, R13, PR7_F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(0, 2)

    S_MOV_I             R14, PR7_F32_ZERO, CTRL_ALU(6)
    %assign _sn 0
    %rep 8
        S_FSUB_R        _sn, _sn, R12, CTRL_ALU(4)
        S_FMUL_I        _sn, _sn, PR7_F32_LOG2E, CTRL_ALU(6)
        S_MUFU          MUFU_EX2, _sn, _sn, CTRL_WR(2, 2)
        S_ISETP_U32_I   CMP_LT, P3, R31, (_sn + 1), CTRL_WAIT(4, 6)
        S_SEL_R        _sn, RZ, _sn, P3, CTRL_ALU(6)
        S_FADD_R        R14, R14, _sn, CTRL_ALU(4)
        %assign _sn (_sn + 1)
    %endrep

    S_FFMA_R            R9, R9, R13, R14, CTRL_WAIT(1, 6)
    S_MOV_R             R8, R12, CTRL_ALU(6)
    S_SHL_I             R35, R32, 2, CTRL_ALU(6)
    S_STS_64            R34, 0x9D80, R8,  CTRL_RD(5, 1)
    S_STS               R35, 0x9E40, R13, CTRL_RD(5, 2)

    S_MOV_I             R28, PR7_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R29, PR7_F32_F16_MIN, CTRL_ALU(6)
    PR7_CLAMP_PACK4_F16 R0, R1, R2, R3, R16, R17, R28, R29
    PR7_CLAMP_PACK4_F16 R4, R5, R6, R7, R18, R19, R28, R29
    S_SHL_I             R35, R32, 4, CTRL_WAIT(32, 6)
    S_STS_128           R35, 0x9C00, R16, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BRA               .pr7_fd_qk_sync, PRED_PT, CTRL_ALU(5)

.pr7_fd_smax_zero:
    S_MOV_I             R13, PR7_F32_ONE, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_SHL_I             R35, R32, 2, CTRL_ALU(1)
    S_SHL_I             R33, R32, 4, CTRL_ALU(6)
    S_STS               R35, 0x9E40, R13, CTRL_RD(5, 1)
    S_STS_128           R33, 0x9C00, R16, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.pr7_fd_qk_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 3: Commit Register-Prefetched V_q8 (R40..R43, bar 1) -> SMEM 0x9000! ---
    S_SHL_I             R35, R56, 4, CTRL_ALU(6)
    S_STS_128           R35, 0x9000, R40, CTRL_RD_WAIT(5, 2, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; --- Phase 4: P * V via HMMA.884.F32.F32 (A.ROW x B.ROW) ---
    S_ISETP_U32_I       CMP_LT, P0, R58, 3, CTRL_YLD(13)
    S_BRA               .pr7_fd_tilenxt, PRED_NP0, CTRL_ALU(5)

    S_LOP3_I            R24, R51, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R51, 2, CTRL_ALU(6)
    S_IMAD_I            R24, R25, 4, R24, CTRL_ALU(6)
    S_LOP3_I            R25, R51, 2, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R30, R58, 8, R24, CTRL_ALU(6)
    S_SHL_I             R30, R30, 2, CTRL_ALU(6)
    S_LDS               R26, R30, 0x9E40, CTRL_WR(0, 1)
    S_LDS               R27, R30, 0x9E48, CTRL_WR(0, 2)

    S_LOP3_I            R31, R51, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R32, R31, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R32, R50, 4,  R32, CTRL_ALU(6)
    S_LDS               R28, R32, 0x9880, CTRL_WR(2, 1)
    S_LDS               R29, R32, 0x98C0, CTRL_WR(2, 2)
    S_FMUL_I            R28, R28, PR7_F32_128, CTRL_WAIT(4, 1)
    S_FMUL_I            R29, R29, PR7_F32_128, CTRL_ALU(6)
    ; Clamp V_sc*128 to finite [-65504, +65504] + NaN->0 before F2F.F16 (prevents Inf*0=NaN!)
    S_MOV_I             R34, PR7_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R35, PR7_F32_F16_MIN, CTRL_ALU(6)
    PR7_CLAMP_F16_VAL   R28, R34, R35
    PR7_CLAMP_F16_VAL   R29, R34, R35
    S_F2F_F16_F32       R28, R28, CTRL_WR(2, 1)
    S_F2F_F16_F32       R29, R29, CTRL_WR(3, 4)
    S_PRMT_I            R28, R28, 0x1010, RZ, CTRL_WAIT(4, 1)
    S_PRMT_I            R29, R29, 0x1010, RZ, CTRL_WAIT(8, 6)

    S_IMAD_I            R32, R58, 8, R51, CTRL_ALU(6)
    S_SHL_I             R32, R32, 4, CTRL_ALU(6)
    ; Wait K_q8 (bar 0) before reusing R26:27, keep V_q8 (bar 1, addr R14:15) untouched until Phase 3!
    S_LDS_64            R12, R32, 0x9C00, CTRL_WR(2, 1)
    S_LDS_64            R14, R32, 0x9C08, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(5, 1)

    S_MOV_I             R33, 0, CTRL_ALU(6)
.pr7_fd_pvlp:
    S_ISETP_U32_I       CMP_GE, P0, R33, 8, CTRL_YLD(13)
    S_BRA               .pr7_fd_tilenxt, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R34, R50, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R34, R33, 8,  R34, CTRL_ALU(6)

    S_IMAD_I            R35, R58, 8, R24, CTRL_ALU(6)
    S_IMAD_I            R35, R35, 256, R34, CTRL_ALU(6)
    S_IADD3_R           R35, R35, R25, RZ, CTRL_ALU(6)
    S_SHL_I             R35, R35, 2, CTRL_ALU(6)
    S_LDS_64            R0, R35, 0x3000, CTRL_WR(0, 1)
    S_LDS_64            R2, R35, 0x3800, CTRL_WR(0, 1)
    S_LDS_64            R4, R35, 0x3010, CTRL_WR(0, 1)
    S_LDS_64            R6, R35, 0x3810, CTRL_WR(0, 2)

    S_SHF_R_U32_I       R36, R51, 2, CTRL_ALU(6)
    S_IMAD_I            R36, R36, 4, R34, CTRL_ALU(6)
    S_IMAD_I            R36, R31, 256, R36, CTRL_ALU(6)

    S_LDS               R16, R36, 0x9000, CTRL_WR(2, 1)
    S_LDS               R17, R36, 0x9400, CTRL_WR(3, 2)

    S_FMUL_R            R0, R0, R26, CTRL_WAIT(1, 1)
    S_FMUL_R            R1, R1, R26, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R27, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R27, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R26, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R26, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R27, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R27, CTRL_ALU(6)

    S_LOP3_I            R16, R16, 0x80808080, LOP3_XOR, CTRL_WAIT(4, 6)
    S_PRMT_I            R20, R16, 0x5150, R55, CTRL_ALU(1)
    S_PRMT_I            R21, R16, 0x5352, R55, CTRL_ALU(6)
    S_HADD2_R           R20, R20, R54, CTRL_ALU(1)
    S_HADD2_R           R21, R21, R54, CTRL_ALU(9)
    S_HMUL2_R           R20, R20, R28, CTRL_ALU(1)
    S_HMUL2_R           R21, R21, R28, CTRL_ALU(9)
    S_HMMA_884_F32_RR   0, R0, R12, R20, R0, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   1, R2, R12, R20, R2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   2, R4, R12, R20, R4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   3, R6, R12, R20, R6, CTRL_ALU(2)

    S_LOP3_I            R17, R17, 0x80808080, LOP3_XOR, CTRL_WAIT(8, 6)
    S_PRMT_I            R20, R17, 0x5150, R55, CTRL_ALU(1)
    S_PRMT_I            R21, R17, 0x5352, R55, CTRL_ALU(6)
    S_HADD2_R           R20, R20, R54, CTRL_ALU(1)
    S_HADD2_R           R21, R21, R54, CTRL_ALU(9)
    S_HMUL2_R           R20, R20, R29, CTRL_ALU(1)
    S_HMUL2_R           R21, R21, R29, CTRL_ALU(9)
    S_HMMA_884_F32_RR   0, R0, R14, R20, R0, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   1, R2, R14, R20, R2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   2, R4, R14, R20, R4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   3, R6, R14, R20, R6, CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    S_STS_64            R35, 0x3000, R0, CTRL_RD(5, 1)
    S_STS_64            R35, 0x3800, R2, CTRL_RD(5, 1)
    S_STS_64            R35, 0x3010, R4, CTRL_RD(5, 1)
    S_STS_64            R35, 0x3810, R6, CTRL_RD(5, 2)
    S_IADD3_I           R33, R33, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .pr7_fd_pvlp, PRED_PT, CTRL_ALU(5)

.pr7_fd_tilenxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R44, R44, 8, RZ, CTRL_ALU(6)
    S_BRA               .pr7_fd_tilelp, PRED_PT, CTRL_ALU(5)

.pr7_fd_ep:
    S_ISETP_U32_I       CMP_LT, P0, R58, 3, CTRL_YLD(13)
    S_BRA               .pr7_fd_exit, PRED_NP0, CTRL_ALU(5)

    S_MOV_C0            R44, 0x198, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R44, 0, CTRL_ALU(6)
    S_SEL_I             R44, R44, 32, P1, CTRL_ALU(6)
    S_IMAD_I            R30, R53, 6, R58, CTRL_ALU(6)
    S_IMAD_I            R30, R52, 3, R30, CTRL_ALU(6)
    S_MOV_I             R50, 0, CTRL_ALU(6)
.pr7_fd_eplp:
    S_ISETP_U32_R       CMP_GE, P0, R50, R49, CTRL_YLD(13)
    S_BRA               .pr7_fd_exit, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R32, R48, R50, RZ, CTRL_ALU(4)
    S_IADD3_I           R32, R32, 1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R59, R32, CTRL_YLD(13)
    S_BRA               .pr7_fd_epnxt, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R31, R58, 8, R50, CTRL_ALU(6)
    S_IMAD_I            R33, R31, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R33, R57, 32,   R33, CTRL_ALU(1)
    S_SHL_I             R34, R31, 3, CTRL_ALU(6)
    S_LDS_128           R0, R33, 0x3000, CTRL_WR(0, 1)
    S_LDS_128           R4, R33, 0x3010, CTRL_WR(0, 1)
    S_LDS_64            R8, R34, 0x9D80, CTRL_WR(2, 2)

    S_IMAD_I            R35, R50, 12,  R30, CTRL_ALU(6)
    S_IMAD_R            R35, R35, R44, R61, CTRL_ALU(1)
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)
    S_MOV_C0            R27, 0x164, CTRL_ALU(1)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R35, 1024, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R57, 32,   R26, CTRL_ALU(1)
    S_IMAD_I            R36, R44, 98304, RZ, CTRL_ALU(6)
    S_MOV_I             R37, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R28, R37, R36, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R35, 8,   R28, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_WAIT_YLD(5, 12)
    S_STG_E_128         R26, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R26, 16, R4, CTRL_RD(5, 1)
    S_STG_E_64          R28, 0,  R8, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.pr7_fd_epnxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R50, R50, 1, RZ, CTRL_ALU(6)
    S_BRA               .pr7_fd_eplp, PRED_PT, CTRL_ALU(5)

.pr7_fd_exit:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 6: k_pr7_kv_pack_fp4_nope_sm70
;   Asymmetric KV Cache Packer (--kv-fp4-nope opt-in):
;     - K RoPE dims [0..63]:    Q8_0_64 (64B s8 + 4B FP32 scale = 68 B)
;     - K NoPE dims [64..255]:  FP4-E2M1 g=32 (96B packed + 12B FP16 scales = 108 B)
;     - V all  dims [0..255]:   FP4-E2M1 g=32 (128B packed + 16B FP16 scales = 144 B)
;     Total = 320 B/tok/KV-head vs 544 B Q8_0_64 (-41.18% KV footprint!)
;   grid = (2, B, 1) [ctaid.x = kh, ctaid.y = t], block = 256 (8 warps = 8 x g32),
;   regs = 48, smem = 0x100 (raw K) or 0x400 (fused K-RMSNorm + RoPE64)
;   cbuf0 ABI:
;     0x160 u64 k_in_f32_va      ([B, 2, 256] f32)
;     0x168 u64 v_in_f32_va      ([B, 2, 256] f32)
;     0x170 u64 kv_k_rope_q8_va  ([MAX_SEQ, 2, 64]  s8)
;     0x178 u64 kv_k_rope_sc_va  ([MAX_SEQ, 2]      f32)
;     0x180 u64 kv_k_nope_fp4_va ([MAX_SEQ, 2, 96]  u8)
;     0x188 u64 kv_k_nope_sc_va  ([MAX_SEQ, 2, 6]   f16)
;     0x190 u64 kv_v_fp4_va      ([MAX_SEQ, 2, 128] u8)
;     0x198 u64 kv_v_sc_va       ([MAX_SEQ, 2, 8]   f16)
;     0x1a0 u64 state_va         ([+0]=start_pos, [+16]=B; 0 -> imm)
;     0x1a8 u32 start_pos_imm
;     0x1ac u32 B_imm
;     0x1b0 u64 k_norm_va        ([256] f32; 0 -> raw pre-normalized K)
;     0x1b8 u64 rope_cos_va      ([MAX_SEQ, 32] f32; 0 -> skip RoPE64)
;     0x1c0 u64 rope_sin_va      ([MAX_SEQ, 32] f32)
;     0x1c8 u64 v_center_va      ([2, 256] f32 per-rank mu; 0 -> uncentered)
; ============================================================================
align 256
k_pr7_kv_pack_fp4_nope_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255 = dim d)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; kh (0..1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t  (0..B-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R4, 0x1a0, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1a8, CTRL_ALU(1)              ; start_pos_imm
    S_MOV_C0            R7, 0x1ac, CTRL_ALU(6)              ; B_imm
    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)
    S_LDG_E             R6, R4, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E             R7, R4, 16, CTRL_WR(4, 2), PRED_P0

    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_WAIT_YLD(31, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R8, R0, 5, CTRL_ALU(1)              ; g32 = tid >> 5 (0..7)
    S_IADD3_R           R9, R6, R2, RZ, CTRL_ALU(6)         ; pos = start_pos + t

    S_IMAD_I            R10, R2, 512, R0,  CTRL_ALU(6)
    S_IMAD_I            R10, R1, 256, R10, CTRL_ALU(1)
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)
    S_MOV_C0            R15, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R10, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R10, 4, R14, CTRL_ALU(6)
    S_LDG_E             R16, R12, 0, CTRL_WR(0, 1)          ; K (bar 0)
    S_LDG_E             R17, R14, 0, CTRL_WR(1, 2)          ; V (bar 1)

    ; Optional fused K-RMSNorm(256, eps=1e-6) + split-half RoPE64(dims 0..63)
    ; gated on uniform c0[0x1b0] k_norm_va != 0 (0 -> raw pre-normalized K!)
    S_MOV_C0            R22, 0x1b0, CTRL_ALU(1)             ; k_norm_va lo
    S_MOV_C0            R23, 0x1b4, CTRL_ALU(6)             ; k_norm_va hi
    S_LOP3_R            R18, R22, R23, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .pr7_kvp_raw_k, PRED_P0, CTRL_ALU(5)

    ; 1. Load k_norm[d] (R29, bar 2) using dedicated addr pair R22:R23
    S_IMAD_WIDE_U32_I   R22, R0, 4, R22, CTRL_ALU(6)
    S_LDG_E             R29, R22, 0, CTRL_WR(2, 1)          ; k_norm[d] (bar 2)

    ; 2. RMSNorm(256, eps=1e-6) via disjoint SMEM[0x0080..0x009C]
    S_FMUL_R            R18, R16, R16, CTRL_WAIT(1, 6)      ; K[d]^2 (waits bar 0)
    PR7_WARP_SUM_F32    R18, R19
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_ALU(1)
    S_SHL_I             R24, R8, 2, CTRL_YLD(12)
    S_STS               R24, 0x0080, R18, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS               R18, RZ, 0x0080, CTRL_WR(0, 1)
    S_LDS               R19, RZ, 0x0084, CTRL_WR(0, 1)
    S_LDS               R20, RZ, 0x0088, CTRL_WR(0, 1)
    S_LDS               R21, RZ, 0x008c, CTRL_WR(0, 1)
    S_LDS               R24, RZ, 0x0090, CTRL_WR(0, 1)
    S_LDS               R25, RZ, 0x0094, CTRL_WR(0, 1)
    S_LDS               R26, RZ, 0x0098, CTRL_WR(0, 1)
    S_LDS               R27, RZ, 0x009c, CTRL_WR(0, 2)
    S_FADD_R            R18, R18, R19, CTRL_WAIT(1, 1)
    S_FADD_R            R21, R20, R21, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(1)
    S_FADD_R            R27, R26, R27, CTRL_ALU(6)
    S_FADD_R            R18, R18, R24, CTRL_ALU(1)
    S_FADD_R            R21, R21, R27, CTRL_ALU(6)
    S_FADD_R            R18, R18, R21, CTRL_ALU(6)
    S_FMUL_I            R18, R18, PR7_F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R18, R18, PR7_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R18, R18, CTRL_WR(0, 4)
    S_FMUL_R            R16, R16, R18, CTRL_WAIT(5, 6)      ; wait rsq(0) + k_norm(2)
    S_FMUL_R            R16, R16, R29, CTRL_ALU(6)          ; K = K * inv_rms * k_norm

    ; 3. Optional split-half RoPE64 on dims 0..63 via disjoint SMEM[0x0100..0x01FF]
    S_MOV_C0            R20, 0x1b8, CTRL_ALU(1)             ; rope_cos_va lo
    S_MOV_C0            R21, 0x1bc, CTRL_ALU(1)             ; rope_cos_va hi
    S_MOV_C0            R22, 0x1c0, CTRL_ALU(1)             ; rope_sin_va lo
    S_MOV_C0            R23, 0x1c4, CTRL_ALU(6)             ; rope_sin_va hi
    S_LOP3_R            R18, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .pr7_kvp_raw_k, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_LT, P1, R8, 2, CTRL_ALU(1)      ; P1 = (tid < 64)
    S_SHL_I             R24, R0, 2, CTRL_YLD(12)
    S_STS               R24, 0x0100, R16, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .pr7_kvp_rope_done, PRED_NP1, CTRL_ALU(5)

    S_IMAD_I            R25, R9, 32, R3, CTRL_ALU(6)        ; pos*32 + lane
    S_IMAD_WIDE_U32_I   R20, R25, 4, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R25, 4, R22, CTRL_ALU(6)
    S_SHL_I             R24, R3, 2, CTRL_ALU(4)
    S_LDG_E             R28, R20, 0, CTRL_WR(0, 1)          ; cos (bar 0)
    S_LDG_E             R29, R22, 0, CTRL_WR(2, 1)          ; sin (bar 2)
    S_LDS               R30, R24, 0x0100, CTRL_WR(3, 1)     ; x0 = K[lane]
    S_LDS               R31, R24, 0x0180, CTRL_WR(3, 2)     ; x1 = K[lane+32]
    S_ISETP_U32_I       CMP_EQ, P2, R8, 0, CTRL_WAIT(13, 1) ; wait bars 0,2,3
    S_FMUL_R            R26, R30, R28, CTRL_ALU(1)          ; x0 * cos
    S_FMUL_R            R25, R30, R29, CTRL_ALU(6)          ; x0 * sin
    S_FFMA_NEGA_R       R24, R31, R29, R26, CTRL_ALU(1)     ; x0*cos - x1*sin
    S_FFMA_R            R25, R31, R28, R25, CTRL_ALU(6)     ; x1*cos + x0*sin
    S_SEL_R             R16, R24, R25, P2, CTRL_ALU(6)

.pr7_kvp_rope_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
.pr7_kvp_raw_k:
    S_FMAX_ABS_R        R18, RZ, R16, CTRL_WAIT(1, 6)
    PR7_WARP_MAX_F32    R18, R19

    ; Warps 0 & 1 exchange absmax via SMEM[0], SMEM[4] for exact g=64 RoPE scale
    S_ISETP_U32_I       CMP_LT, P1, R8, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R3, 0, CTRL_YLD(12)
    S_SHL_I             R20, R8, 2, CTRL_ALU(6)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R21, 1, CTRL_ALU(1), PRED_P1
    S_MOV_I             R22, 1, CTRL_ALU(6), PRED_P2
    S_LOP3_R            R21, R21, R22, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(13)
    S_STS               R20, 0x0000, R18, CTRL_RD(5, 2), PRED_P3
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_I       CMP_LT, P1, R8, 2, CTRL_YLD(13)
    S_BRA               .pr7_kvp_knope, PRED_NP1, CTRL_ALU(5)

    ; RoPE Q8_0_64 (dims 0..63)
    S_LDS               R18, RZ, 0x0000, CTRL_WR(0, 1)
    S_LDS               R19, RZ, 0x0004, CTRL_WR(0, 2)
    S_FMAX_R            R18, R18, R19, CTRL_WAIT(1, 6)
    S_FMUL_I            R20, R18, PR7_F32_INV_127, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R21, R18, CTRL_WR(0, 2)
    S_MOV_I             R22, PR7_F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R18, R22, CTRL_ALU(6)
    S_FMUL_I            R21, R21, PR7_F32_127, CTRL_WAIT(1, 6)
    S_SEL_R            R21, R21, R22, P2, CTRL_ALU(6)
    S_FMUL_R            R23, R16, R21, CTRL_ALU(6)
    S_F2I_S32_RN        R23, R23, CTRL_WR(0, 2)
    S_IMIN_S32_I        R23, R23, 127,  CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R23, R23, -127, CTRL_ALU(6)

    S_IMAD_I            R24, R9, 128, R0,  CTRL_ALU(6)
    S_IMAD_I            R24, R1, 64,  R24, CTRL_ALU(1)
    S_IMAD_I            R25, R9, 2,   R1,  CTRL_ALU(1)
    S_MOV_C0            R26, 0x170, CTRL_ALU(1)
    S_MOV_C0            R27, 0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)
    S_MOV_C0            R29, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R24, 1, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R25, 4, R28, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R0, 0, CTRL_YLD(13)
    S_STG_E_U8          R26, 0, R23, CTRL_RD(5, 1)
    S_STG_E             R28, 0, R20, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)
    S_BRA               .pr7_kvp_vpack, PRED_PT, CTRL_ALU(5)

.pr7_kvp_knope:
    ; NoPE K FP4-E2M1 (g32 = 2..7 -> nope_g = g32 - 2 in 0..5)
    S_FMUL_I            R20, R18, PR7_F32_INV_6, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R21, R18, CTRL_WR(0, 2)
    S_MOV_I             R22, PR7_F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R18, R22, CTRL_ALU(6)
    S_FMUL_I            R21, R21, PR7_F32_6, CTRL_WAIT(1, 6)
    S_SEL_R            R21, R21, R22, P2, CTRL_ALU(6)
    PR7_QUANT_FP4_E2M1  R23, R16, R21, R24, R25, R26
    S_SHFL_BFLY         R24, R23, 1, CTRL_WR(0, 4)
    S_SHL_I             R24, R24, 4, CTRL_WAIT(1, 6)
    S_LOP3_R            R23, R23, R24, LOP3_OR, CTRL_ALU(6)

    S_IADD3_I           R25, R8, -2, RZ, CTRL_ALU(1)
    S_LOP3_I            R26, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R3, 1, CTRL_ALU(6)
    S_IMAD_I            R28, R9, 192, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R1, 96,  R28, CTRL_ALU(6)
    S_IMAD_I            R28, R25, 16, R28, CTRL_ALU(6)
    S_IADD3_R           R28, R28, R27, RZ, CTRL_ALU(1)
    S_IMAD_I            R29, R9, 12, RZ, CTRL_ALU(6)
    S_IMAD_I            R29, R1, 6,  R29, CTRL_ALU(6)
    S_IADD3_R           R29, R29, R25, RZ, CTRL_ALU(1)
    S_MOV_C0            R30, 0x180, CTRL_ALU(1)
    S_MOV_C0            R31, 0x184, CTRL_ALU(1)
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)
    S_MOV_C0            R33, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R28, 1, R30, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R29, 2, R32, CTRL_ALU(6)
    S_MOV_I             R24, PR7_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R25, PR7_F32_F16_MIN, CTRL_ALU(6)
    PR7_CLAMP_F16_VAL   R20, R24, R25
    S_F2F_F16_F32       R20, R20, CTRL_WR(2, 4)
    S_ISETP_U32_I       CMP_EQ, P2, R26, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R3,  0, CTRL_WAIT_YLD(4, 12)
    S_STG_E_U8          R30, 0, R23, CTRL_RD(5, 1), PRED_P2
    S_STG_E_U16         R32, 0, R20, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)

.pr7_kvp_vpack:
    ; Optional per-channel V-mean centering: V' = V - mu[kh, d] iff c0[0x1c8] != 0
    S_MOV_C0            R20, 0x1c8, CTRL_ALU(1)             ; v_center_va lo
    S_MOV_C0            R21, 0x1cc, CTRL_ALU(6)             ; v_center_va hi
    S_LOP3_R            R18, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .pr7_kvp_vraw, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R22, R1, 256, R0, CTRL_ALU(6)       ; kh * 256 + d
    S_IMAD_WIDE_U32_I   R20, R22, 4, R20, CTRL_ALU(6)       ; &mu[kh, d]
    S_LDG_E             R22, R20, 0, CTRL_WR(0, 2)          ; mu[kh, d] (bar 0)
    S_FSUB_R            R17, R17, R22, CTRL_WAIT(3, 6)      ; V' = V - mu (wait bar 0 + 1)

.pr7_kvp_vraw:
    ; V Pack: All 8 warps (g32 = 0..7) -> FP4-E2M1
    S_FMAX_ABS_R        R18, RZ, R17, CTRL_WAIT(2, 6)
    PR7_WARP_MAX_F32    R18, R19
    S_FMUL_I            R20, R18, PR7_F32_INV_6, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R21, R18, CTRL_WR(0, 2)
    S_MOV_I             R22, PR7_F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R18, R22, CTRL_ALU(6)
    S_FMUL_I            R21, R21, PR7_F32_6, CTRL_WAIT(1, 6)
    S_SEL_R            R21, R21, R22, P2, CTRL_ALU(6)
    PR7_QUANT_FP4_E2M1  R23, R17, R21, R24, R25, R26
    S_SHFL_BFLY         R24, R23, 1, CTRL_WR(0, 4)
    S_SHL_I             R24, R24, 4, CTRL_WAIT(1, 6)
    S_LOP3_R            R23, R23, R24, LOP3_OR, CTRL_ALU(6)

    S_LOP3_I            R26, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R3, 1, CTRL_ALU(6)
    S_IMAD_I            R28, R9, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R1, 128, R28, CTRL_ALU(6)
    S_IMAD_I            R28, R8, 16,  R28, CTRL_ALU(6)
    S_IADD3_R           R28, R28, R27, RZ, CTRL_ALU(1)
    S_IMAD_I            R29, R9, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R29, R1, 8,  R29, CTRL_ALU(6)
    S_IADD3_R           R29, R29, R8, RZ, CTRL_ALU(1)
    S_MOV_C0            R30, 0x190, CTRL_ALU(1)
    S_MOV_C0            R31, 0x194, CTRL_ALU(1)
    S_MOV_C0            R32, 0x198, CTRL_ALU(1)
    S_MOV_C0            R33, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R28, 1, R30, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R29, 2, R32, CTRL_ALU(6)
    S_MOV_I             R24, PR7_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R25, PR7_F32_F16_MIN, CTRL_ALU(6)
    PR7_CLAMP_F16_VAL   R20, R24, R25
    S_F2F_F16_F32       R20, R20, CTRL_WR(2, 4)
    S_ISETP_U32_I       CMP_EQ, P2, R26, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R3,  0, CTRL_WAIT_YLD(4, 12)
    S_STG_E_U8          R30, 0, R23, CTRL_RD(5, 1), PRED_P2
    S_STG_E_U16         R32, 0, R20, CTRL_RD(5, 2), PRED_P3
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; KERNEL 7: k_pr7_flash_decode_q8rope_fp4nope_sm70
;   Split-K FlashDecode over Asymmetric RoPE-Q8 / NoPE-FP4-E2M1 KV Cache!
;   Zero Q quantization error (Q stays in exact FP32!), V-FP4 prefetched into
;   register behind QK dot product + online softmax, 0 bytes SMEM, 100% drop-in
;   sk_buf_va ABI with k_flash_decode_q8_0_64_red_sm70!
;   grid = (12, split_k, 1) [ctaid.x = qh (0..11), ctaid.y = split_id],
;   block = 32 (1 warp: lane l owns dims [l*8 .. l*8+7]), regs = 64, smem = 0x0
;   cbuf0 ABI:
;     0x160 u64 sk_buf_va          0x168 u64 q_f32_va
;     0x170 u64 kv_k_rope_q8_va    0x178 u64 kv_k_rope_sc_va
;     0x180 u64 kv_k_nope_fp4_va   0x188 u64 kv_k_nope_sc_va
;     0x190 u64 kv_v_fp4_va        0x198 u64 kv_v_sc_va
;     0x1a0 u64 state_va           0x1a8 u32 split_k (0->32)
;     0x1ac u32 start_pos_imm      0x1b0 u32 B_imm (1..8)
; ============================================================================
align 256
k_pr7_flash_decode_q8rope_fp4nope_sm70:
    S_S2R               R57, SR_LANEID,  CTRL_WR(0, 1)      ; lane (0..31)
    S_S2R               R60, SR_CTAID_X, CTRL_WR(1, 1)      ; qh (0..11)
    S_S2R               R61, SR_CTAID_Y, CTRL_WR(2, 1)      ; split_id

    S_MOV_C0            R42, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R43, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R48, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R49, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R44, 0x1a8, CTRL_ALU(6)

    S_LOP3_R            R45, R42, R43, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R44, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R45, 0, CTRL_YLD(12)
    S_LDG_E             R48, R42, 0,  CTRL_WR(4, 1), PRED_P0
    S_LDG_E             R49, R42, 16, CTRL_WR(4, 2), PRED_P0
    S_SEL_I             R44, R44, 32, P1, CTRL_WAIT(7, 6)

    S_ISETP_U32_I       CMP_EQ, P0, R49, 0, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R49, 8, CTRL_ALU(6)
    S_SEL_I             R49, R49, 8, P0, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GE, P0, R60, 6, CTRL_ALU(6)
    S_MOV_I             R52, 1, CTRL_ALU(6)
    S_SEL_I             R53, R52, 0, P0, CTRL_ALU(6)        ; kh

    S_IADD3_R           R46, R48, R49, RZ, CTRL_ALU(6)
    S_IADD3_R           R30, R46, R44, RZ, CTRL_ALU(4)
    S_IADD3_I           R30, R30, -1,  RZ, CTRL_ALU(6)
    S_I2F_S32           R31, R44, CTRL_ALU(6)
    S_I2F_S32           R32, R30, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(2, 2)
    S_FMUL_R            R31, R32, R31, CTRL_WAIT(4, 6)
    S_F2I_S32_RN        R47, R31, CTRL_WR(0, 2)
    S_IMAD_R            R33, R47, R44, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_GT, P0, R33, R30, CTRL_YLD(13)
    S_IADD3_I           R47, R47, -1, RZ, CTRL_ALU(6), PRED_P0
    S_IMAD_R            R33, R47, R44, RZ, CTRL_ALU(6)
    S_ISUB_R            R33, R30, R33, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R33, R44, CTRL_YLD(13)
    S_IADD3_I           R47, R47, 1, RZ, CTRL_ALU(6), PRED_P0
    S_ISETP_U32_I       CMP_GE, P0, R47, 16, CTRL_ALU(6)
    S_SEL_I             R47, R47, 16, P0, CTRL_ALU(6)       ; chunk >= 16 (match k_flash_decode_q8_0_64_red_sm70!)

    S_IMAD_R            R59, R61, R47, RZ, CTRL_ALU(6)      ; p_start
    S_ISETP_U32_R       CMP_GE, P0, R59, R46, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IADD3_R           R45, R59, R47, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R45, R45, R46, CTRL_ALU(6)          ; p_end_cta

    S_MOV_I             R54, PR7_F16X2_16384, CTRL_ALU(1)
    S_SHF_R_U32_I       R55, R57, 2, CTRL_ALU(6)            ; g32 (0..7)
    S_ISETP_U32_I       CMP_LT, P5, R57, 8, CTRL_ALU(6)     ; P5 = RoPE lane (0..7)

    S_MOV_I             R50, 0, CTRL_ALU(6)
.pr7_a4_tlp:
    S_ISETP_U32_R       CMP_GE, P0, R50, R49, CTRL_YLD(13)
    S_BRA               .pr7_a4_exit, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R51, R48, R50, RZ, CTRL_ALU(4)
    S_IADD3_I           R51, R51, 1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R59, R51, CTRL_YLD(13)
    S_BRA               .pr7_a4_tnxt, PRED_P0, CTRL_ALU(5)
    S_IMIN_U32_R        R51, R45, R51, CTRL_ALU(6)

    S_IMAD_I            R30, R50, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R30, R60, 256,  R30, CTRL_ALU(6)
    S_IMAD_I            R30, R57, 8,    R30, CTRL_ALU(1)
    S_MOV_C0            R26, 0x168, CTRL_ALU(1)
    S_MOV_C0            R27, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R30, 4, R26, CTRL_ALU(6)
    S_LDG_E_128         R8,  R26, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R12, R26, 16, CTRL_WR(0, 2)

    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(1)
    S_MOV_I             R4, 0, CTRL_ALU(1)
    S_MOV_I             R5, 0, CTRL_ALU(1)
    S_MOV_I             R6, 0, CTRL_ALU(1)
    S_MOV_I             R7, 0, CTRL_ALU(1)
    S_MOV_I             R16, PR7_F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R17, PR7_F32_ZERO,    CTRL_ALU(1)
    S_MOV_R             R52, R59, CTRL_WAIT(1, 6)

.pr7_a4_plp:
    S_ISETP_U32_R       CMP_GE, P0, R52, R51, CTRL_YLD(13)
    S_BRA               .pr7_a4_pdone, PRED_P0, CTRL_ALU(5)

    ; Prefetch V_fp4 (R24) & V_sc_f16 (R25) on bar 1 using dedicated addr regs R38:39, R40:41!
    S_IMAD_I            R30, R52, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R30, R53, 128, R30, CTRL_ALU(6)
    S_IMAD_I            R30, R57, 4,   R30, CTRL_ALU(1)
    S_IMAD_I            R31, R52, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R31, R53, 8,  R31, CTRL_ALU(6)
    S_IADD3_R           R31, R31, R55, RZ, CTRL_ALU(1)
    S_MOV_C0            R38, 0x190, CTRL_ALU(1)
    S_MOV_C0            R39, 0x194, CTRL_ALU(1)
    S_MOV_C0            R40, 0x198, CTRL_ALU(1)
    S_MOV_C0            R41, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R30, 1, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R31, 2, R40, CTRL_ALU(6)
    S_LDG_E             R24, R38, 0, CTRL_WR(1, 1)
    S_LDG_E_U16         R25, R40, 0, CTRL_WR(1, 1)

    S_MOV_I             R18, 0, CTRL_ALU(6)
    S_BRA               .pr7_a4_knope, PRED_NP5, CTRL_ALU(5)

    ; Lanes 0..7: RoPE Q8_0_64
    S_IMAD_I            R30, R52, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R30, R53, 64,  R30, CTRL_ALU(6)
    S_IMAD_I            R30, R57, 8,   R30, CTRL_ALU(1)
    S_IMAD_I            R31, R52, 2,   R53, CTRL_ALU(1)
    S_MOV_C0            R26, 0x170, CTRL_ALU(1)
    S_MOV_C0            R27, 0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)
    S_MOV_C0            R29, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R30, 1, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R31, 4, R28, CTRL_ALU(6)
    S_LDG_E_64          R20, R26, 0, CTRL_WR(0, 1)
    S_LDG_E             R22, R28, 0, CTRL_WR(0, 2)
    S_MOV_I             R32, PR7_F32_MAGIC_U32, CTRL_WAIT(1, 1)
    S_LOP3_I            R20, R20, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R21, R21, 0x80808080, LOP3_XOR, CTRL_ALU(4)
    S_PRMT_I            R33, R20, 0x7540, R32, CTRL_ALU(6)
    S_FADD_I            R33, R33, PR7_F32_NEG_MAGIC_P128, CTRL_ALU(4)
    S_FFMA_R            R18, R8,  R33, R18, CTRL_ALU(4)
    S_PRMT_I            R33, R20, 0x7541, R32, CTRL_ALU(6)
    S_FADD_I            R33, R33, PR7_F32_NEG_MAGIC_P128, CTRL_ALU(4)
    S_FFMA_R            R18, R9,  R33, R18, CTRL_ALU(4)
    S_PRMT_I            R33, R20, 0x7542, R32, CTRL_ALU(6)
    S_FADD_I            R33, R33, PR7_F32_NEG_MAGIC_P128, CTRL_ALU(4)
    S_FFMA_R            R18, R10, R33, R18, CTRL_ALU(4)
    S_PRMT_I            R33, R20, 0x7543, R32, CTRL_ALU(6)
    S_FADD_I            R33, R33, PR7_F32_NEG_MAGIC_P128, CTRL_ALU(4)
    S_FFMA_R            R18, R11, R33, R18, CTRL_ALU(4)
    S_PRMT_I            R33, R21, 0x7540, R32, CTRL_ALU(6)
    S_FADD_I            R33, R33, PR7_F32_NEG_MAGIC_P128, CTRL_ALU(4)
    S_FFMA_R            R18, R12, R33, R18, CTRL_ALU(4)
    S_PRMT_I            R33, R21, 0x7541, R32, CTRL_ALU(6)
    S_FADD_I            R33, R33, PR7_F32_NEG_MAGIC_P128, CTRL_ALU(4)
    S_FFMA_R            R18, R13, R33, R18, CTRL_ALU(4)
    S_PRMT_I            R33, R21, 0x7542, R32, CTRL_ALU(6)
    S_FADD_I            R33, R33, PR7_F32_NEG_MAGIC_P128, CTRL_ALU(4)
    S_FFMA_R            R18, R14, R33, R18, CTRL_ALU(4)
    S_PRMT_I            R33, R21, 0x7543, R32, CTRL_ALU(6)
    S_FADD_I            R33, R33, PR7_F32_NEG_MAGIC_P128, CTRL_ALU(4)
    S_FFMA_R            R18, R15, R33, R18, CTRL_ALU(4)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(6)
    S_BRA               .pr7_a4_qksum, PRED_PT, CTRL_ALU(5)

.pr7_a4_knope:
    ; Lanes 8..31: NoPE FP4-E2M1
    S_IADD3_I           R34, R57, -8, RZ, CTRL_ALU(1)
    S_IADD3_I           R35, R55, -2, RZ, CTRL_ALU(6)
    S_IMAD_I            R30, R52, 192, RZ, CTRL_ALU(6)
    S_IMAD_I            R30, R53, 96,  R30, CTRL_ALU(6)
    S_IMAD_I            R30, R34, 4,   R30, CTRL_ALU(1)
    S_IMAD_I            R31, R52, 12, RZ, CTRL_ALU(6)
    S_IMAD_I            R31, R53, 6,  R31, CTRL_ALU(6)
    S_IADD3_R           R31, R31, R35, RZ, CTRL_ALU(1)
    S_MOV_C0            R26, 0x180, CTRL_ALU(1)
    S_MOV_C0            R27, 0x184, CTRL_ALU(1)
    S_MOV_C0            R28, 0x188, CTRL_ALU(1)
    S_MOV_C0            R29, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R30, 1, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R31, 2, R28, CTRL_ALU(6)
    S_LDG_E             R20, R26, 0, CTRL_WR(0, 1)
    S_LDG_E_U16         R22, R28, 0, CTRL_WR(0, 2)
    S_PRMT_I            R22, R22, 0x1010, RZ, CTRL_WAIT(1, 6)

    PR7_UNPACK_FP4_BYTE_H2 R30, R20, R54, R22, R32, R33
    S_F16_TO_F32_H0     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R18, R8,  R31, R18, CTRL_ALU(4)
    S_F16_TO_F32_H1     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R18, R9,  R31, R18, CTRL_ALU(4)

    S_SHF_R_U32_I       R20, R20, 8, CTRL_ALU(6)
    PR7_UNPACK_FP4_BYTE_H2 R30, R20, R54, R22, R32, R33
    S_F16_TO_F32_H0     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R18, R10, R31, R18, CTRL_ALU(4)
    S_F16_TO_F32_H1     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R18, R11, R31, R18, CTRL_ALU(4)

    S_SHF_R_U32_I       R20, R20, 8, CTRL_ALU(6)
    PR7_UNPACK_FP4_BYTE_H2 R30, R20, R54, R22, R32, R33
    S_F16_TO_F32_H0     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R18, R12, R31, R18, CTRL_ALU(4)
    S_F16_TO_F32_H1     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R18, R13, R31, R18, CTRL_ALU(4)

    S_SHF_R_U32_I       R20, R20, 8, CTRL_ALU(6)
    PR7_UNPACK_FP4_BYTE_H2 R30, R20, R54, R22, R32, R33
    S_F16_TO_F32_H0     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R18, R14, R31, R18, CTRL_ALU(4)
    S_F16_TO_F32_H1     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R18, R15, R31, R18, CTRL_ALU(4)

.pr7_a4_qksum:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    PR7_WARP_SUM_F32    R18, R19
    S_FMUL_I            R18, R18, PR7_F32_INV_SQRT256, CTRL_ALU(6)

    S_FMAX_R            R19, R16, R18, CTRL_ALU(6)
    S_FSUB_R            R20, R16, R19, CTRL_ALU(1)
    S_FSUB_R            R21, R18, R19, CTRL_ALU(6)
    S_FMUL_I            R20, R20, PR7_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R21, R21, PR7_F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(3, 2)

    S_PRMT_I            R25, R25, 0x1010, RZ, CTRL_WAIT(2, 6)
    S_MOV_R             R16, R19, CTRL_WAIT(12, 1)
    S_FFMA_R            R17, R17, R20, R21, CTRL_ALU(1)
    S_FMUL_R            R0, R0, R20, CTRL_ALU(1)
    S_FMUL_R            R1, R1, R20, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R20, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R20, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R20, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R20, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R20, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R20, CTRL_ALU(6)

    PR7_UNPACK_FP4_BYTE_H2 R30, R24, R54, R25, R32, R33
    S_F16_TO_F32_H0     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R0, R21, R31, R0, CTRL_ALU(4)
    S_F16_TO_F32_H1     R34, R30, CTRL_ALU(9)
    S_FFMA_R            R1, R21, R34, R1, CTRL_ALU(4)

    S_SHF_R_U32_I       R24, R24, 8, CTRL_ALU(6)
    PR7_UNPACK_FP4_BYTE_H2 R30, R24, R54, R25, R32, R33
    S_F16_TO_F32_H0     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R2, R21, R31, R2, CTRL_ALU(4)
    S_F16_TO_F32_H1     R34, R30, CTRL_ALU(9)
    S_FFMA_R            R3, R21, R34, R3, CTRL_ALU(4)

    S_SHF_R_U32_I       R24, R24, 8, CTRL_ALU(6)
    PR7_UNPACK_FP4_BYTE_H2 R30, R24, R54, R25, R32, R33
    S_F16_TO_F32_H0     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R4, R21, R31, R4, CTRL_ALU(4)
    S_F16_TO_F32_H1     R34, R30, CTRL_ALU(9)
    S_FFMA_R            R5, R21, R34, R5, CTRL_ALU(4)

    S_SHF_R_U32_I       R24, R24, 8, CTRL_ALU(6)
    PR7_UNPACK_FP4_BYTE_H2 R30, R24, R54, R25, R32, R33
    S_F16_TO_F32_H0     R31, R30, CTRL_ALU(9)
    S_FFMA_R            R6, R21, R31, R6, CTRL_ALU(4)
    S_F16_TO_F32_H1     R34, R30, CTRL_ALU(9)
    S_FFMA_R            R7, R21, R34, R7, CTRL_ALU(6)

    S_IADD3_I           R52, R52, 1, RZ, CTRL_ALU(6)
    S_BRA               .pr7_a4_plp, PRED_PT, CTRL_ALU(5)

.pr7_a4_pdone:
    S_IMAD_I            R35, R50, 12,  R60, CTRL_ALU(6)
    S_IMAD_R            R35, R35, R44, R61, CTRL_ALU(1)
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)
    S_MOV_C0            R27, 0x164, CTRL_ALU(1)
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R35, 1024, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R57, 32,   R26, CTRL_ALU(1)
    S_IMAD_I            R36, R44, 98304, RZ, CTRL_ALU(6)
    S_MOV_I             R37, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R28, R37, R36, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R35, 8,   R28, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_YLD(12)
    S_STG_E_128         R26, 0,  R0,  CTRL_RD(5, 1)
    S_STG_E_128         R26, 16, R4,  CTRL_RD(5, 1)
    S_STG_E_64          R28, 0,  R16, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.pr7_a4_tnxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R50, R50, 1, RZ, CTRL_ALU(6)
    S_BRA               .pr7_a4_tlp, PRED_PT, CTRL_ALU(5)

.pr7_a4_exit:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

%ifdef PR7_STANDALONE
S_PAD_256
sass_kernels_end:
%endif
