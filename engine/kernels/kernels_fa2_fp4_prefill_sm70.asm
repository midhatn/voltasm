; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_fa2_fp4_prefill_sm70.asm - Native Volta SM70 (GV100) Asymmetric
;                                    FP4-NoPE KV D=256 Causal Gated
;                                    FlashAttention-2 Prefill (512K Mode)
;
; Eliminates the B<=8 prefill fallback under --kv-fp4-nope by unpacking the
; asymmetric KV layout online directly into XOR-swizzled FP16 SMEM inside the
; HMMA.884.F32.F32 loop with 0 B extra VRAM:
;   - K RoPE dims [0..63]:    Q8_0_64  ([max_seq, 2, 64]  s8  + [max_seq, 2]    f32)
;   - K NoPE dims [64..255]:  FP4-E2M1 ([max_seq, 2, 96]  u8  + [max_seq, 2, 6] f16, g=32)
;   - V all  dims [0..255]:   FP4-E2M1 ([max_seq, 2, 128] u8  + [max_seq, 2, 8] f16, g=32)
;   - Optional --kv-v-center: per-channel +mu[kh, d] ([2, 256] f32) added ONCE
;     in the FP32 epilogue strictly after 1/l normalization and strictly before
;     sigmoid(gate) (exact because sum_j p_j = 1, zero inner-loop overhead!).
;
; Assembles both standalone (for offline codec/auditor/emulator verification)
; and via %include inside engine/kernels/kernels_all_q38.asm.
;
; Architecture (Split-Q Br=32, Bc=32, D=256, 4 warps, 0 B extra VRAM):
;   - Grid:   (12, ceil(B/32), 1)   [192 CTAs @ B=512, paired reverse-causal]
;   - Block:  128 threads = 4 warps (warp w owns 8 query rows x 256 dims)
;   - Regs:   128 (max GP reg = R123 <= 124, safely below 125 Volta ITS limit)
;   - SMEM:   32.00 KiB (0x8000 -> 2 CTAs/SM under uniform 0x11 64 KiB carveout)
;               0x0000..0x3FFF: smem_Q[32, 256] FP16 (0-way 16B XOR swizzle)
;               0x4000..0x7FFF: smem_K[32, 256] FP16 (Phase 3a/3b)
;               0x4000..0x47FF: smem_P[32, 32]  FP16 (Phase 3d/3e/3f)
;               0x6000..0x7FFF: smem_V[16, 256] FP16 (Phase 3e/3f half-tiled)
;   - Online Q8_0_64 -> FP16 unpack (K RoPE dims [0..63]):
;       u = q_s8 ^ 0x80                (signed [-128..+127] -> unsigned [0..255])
;       PRMT(0x5150 / 0x5352, +8.0h)   -> exact FP16(8.0 + u / 128.0)
;       HADD2(-9.0h)                   -> exact FP16(q_s8 / 128.0) (0 rounding!)
;       HMUL2(FP16(clamp(sc*128, +-65504))) -> non-FTZ scaled FP16 (NaN->0 guard)
;   - Online SWAR FP4-E2M1 -> FP16 unpack (8 nibbles / u32 -> 4 FP16x2 regs):
;       b_lo = ((q<<4) & 0x80808080) | ((q<<1) & 0x0e0e0e0e)  (even dims: lo nib)
;       b_hi = ( q     & 0x80808080) | ((q>>3) & 0x0e0e0e0e)  (odd  dims: hi nib)
;       PRMT(0x4400/0x5511/0x6622/0x7733) & 0xff00ff00        -> exact e2m1*2^-14
;       HMUL2(+16384.0h)                                      -> exact [-6..+6]
;       HMUL2(clamp_f16(sc, +-10912.0h))                      -> bit-exact for
;         all |sc| <= 10912.0h (6*10912 = 65472 <= 65504), overflow/NaN safe!
;   - Addressing: 100% 64-bit IMAD.WIDE.U32 for pos = 0..524,287+ (>4 GiB safe).
;   - L0I$ Law: outer KV loop AND all inner sub-loops strictly < 768 slots (12 KiB).
;   - Scoreboards: barriers 0..5 only (barrier 6 never used), 0 XU reuse.
; ============================================================================

%ifndef SASS_SM70_INC
%define FA2FP4_STANDALONE 1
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

%ifndef FA2FP4_F32_ZERO
%define FA2FP4_F32_ZERO         0x00000000  ; 0.0f
%define FA2FP4_F32_ONE          0x3f800000  ; 1.0f
%define FA2FP4_F32_LOG2E        0x3fb8aa3b  ; log2(e)
%define FA2FP4_F32_NEG_LOG2E    0xbfb8aa3b  ; -log2(e)
%define FA2FP4_F32_EPS_1E6      0x358637bd  ; 1.0e-6f
%define FA2FP4_F32_INV_256      0x3b800000  ; 1.0f / 256.0f
%define FA2FP4_F32_INV_SQRT256  0x3d800000  ; 1.0f / sqrt(256.0f) = 0.0625f
%define FA2FP4_F32_NEG_1E20     0xe0ad78ec  ; -1.0e20f
%define FA2FP4_F32_NEG_150      0xc3160000  ; -150.0f
%define FA2FP4_F32_128          0x43000000  ; 128.0f
%define FA2FP4_F32_F16_MAX      0x477fe000  ; +65504.0f
%define FA2FP4_F32_F16_MIN      0xc77fe000  ; -65504.0f
%define FA2FP4_F16X2_8          0x48004800  ; {+8.0h, +8.0h}
%define FA2FP4_F16X2_NEG_9      0xc880c880  ; {-9.0h, -9.0h}
%define FA2FP4_F16X2_16384      0x74007400  ; {+16384.0h, +16384.0h} (FP4 bias restore)
%define FA2FP4_F16_SC_MAX       0x00007154  ; +10912.0h (10912 * 6 = 65472 <= 65504)
%define FA2FP4_F16_INF          0x00007c00  ; +Inf.h (mag > 0x7c00 <=> NaN)
%endif

global k_attn_gate_256_fa2_fp4_nope_32_sm70

; ----------------------------------------------------------------------------
; Helper macros (all FA2FP4_-prefixed, zero cross-module macro dependencies)
; ----------------------------------------------------------------------------
%macro FA2FP4_HMMA_RC4 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro FA2FP4_HMMA_RR4 5
    S_HMMA_884_F32_RR   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro FA2FP4_WARP_SUM_F32 2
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

; SWAR unpack of 1 packed u32 (4 bytes = 8 OCP FP4-E2M1 nibbles) + 1 FP16 scale
; (zero-extended in low 16 bits) -> 4 scaled FP16x2 regs in R8..R11.
;   %1 = src packed FP4 u32 reg (preserved)
;   %2 = src scale u16 reg (preserved)
;   %3 = r_16384h2 constant reg (0x74007400, preserved)
; Overlaps scale clamping + SWAR nibble expansion behind previous STS rd_bar 4,
; draining rd_bar 4 (mask 16) right before writing R8..R11.
; Clobbers: R6, R7, R8..R11, R18, R19, P1, P2.
%macro FA2FP4_UNPACK_8_E2M1 3
    ; Clamp FP16 scale magnitude to <= 10912.0h (6*10912 = 65472 <= 65504), NaN -> +0.0h
    ; Bit-exact identity for every finite FP16 with |sc| <= 10912.0h (incl. subnormals).
    S_LOP3_I            R6,  %2, 0x00007fff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7,  %2, 0x00008000, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P1, R6, FA2FP4_F16_SC_MAX, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R6, FA2FP4_F16_INF,    CTRL_YLD(12)
    S_SEL_I             R6,  R6, FA2FP4_F16_SC_MAX, P1, CTRL_ALU(6)
    S_LOP3_R            R6,  R7, R6, LOP3_OR, CTRL_ALU(6)
    S_SEL_R             R18, RZ, R6, P2, CTRL_ALU(6)
    S_PRMT_I            R18, R18, 0x1010, RZ, CTRL_ALU(1)       ; {sc_h, sc_h}

    ; Byte-parallel E2M1 -> FP16 high-byte expansion (low byte is always 0x00):
    ;   even dims (lo nibble): s->bit7, em->bits[3:1]
    ;   odd  dims (hi nibble): s@bit7,  em->bits[3:1]
    S_SHL_I             R6,  %1, 1, CTRL_ALU(1)
    S_SHL_I             R19, %1, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R7,  %1, 3, CTRL_ALU(6)
    S_LOP3_I            R6,  R6, 0x0e0e0e0e, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7,  R7, 0x0e0e0e0e, LOP3_AND, CTRL_ALU(6)
    S_LOP3_3I           R6,  R19, 0x80808080, R6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R7,  %1,  0x80808080, R7, LOP3_AB_OR_C, CTRL_ALU(6)

    ; Drain prior STS rd_bar 4 (mask 16) before overwriting R8..R11
    S_PRMT_I            R8,  R6, 0x4400, R7, CTRL_WAIT(16, 1)
    S_PRMT_I            R9,  R6, 0x5511, R7, CTRL_ALU(1)
    S_PRMT_I            R10, R6, 0x6622, R7, CTRL_ALU(1)
    S_PRMT_I            R11, R6, 0x7733, R7, CTRL_ALU(6)
    S_LOP3_I            R8,  R8,  0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R9,  0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R10, 0xff00ff00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 0xff00ff00, LOP3_AND, CTRL_ALU(6)
    S_HMUL2_R           R8,  R8,  %3,  (CTRL_ALU(1) | CTRL_REUSE_B) ; exact [-6, +6]
    S_HMUL2_R           R9,  R9,  %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R10, R10, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R11, R11, %3,  CTRL_ALU(9)
    S_HMUL2_R           R8,  R8,  R18, (CTRL_ALU(1) | CTRL_REUSE_B) ; * sc_h2
    S_HMUL2_R           R9,  R9,  R18, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R10, R10, R18, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R11, R11, R18, CTRL_ALU(9)
%endmacro

%macro FA2FP4_MASK4 5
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

%macro FA2FP4_SOFTMAX_ROW 7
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
    S_FMAX_R            R0, R0, %5, CTRL_ALU(6)                 ; m_new

    S_FSUB_R            R2, %5, R0, CTRL_ALU(1)                 ; m_old - m_new
    S_FSUB_R            %1, %1, R0, CTRL_ALU(1)
    S_FSUB_R            %2, %2, R0, CTRL_ALU(1)
    S_FSUB_R            %3, %3, R0, CTRL_ALU(1)
    S_FSUB_R            %4, %4, R0, CTRL_ALU(3)

    S_MOV_I             R3, FA2FP4_F32_NEG_150, CTRL_ALU(1)
    S_FMUL_I            R2, R2, FA2FP4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %1, %1, FA2FP4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %2, %2, FA2FP4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, FA2FP4_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, FA2FP4_F32_LOG2E, CTRL_ALU(3)

    S_FMAX_R            R2, R2, R3, CTRL_ALU(1)
    S_FMAX_R            %1, %1, R3, CTRL_ALU(1)
    S_FMAX_R            %2, %2, R3, CTRL_ALU(1)
    S_FMAX_R            %3, %3, R3, CTRL_ALU(1)
    S_FMAX_R            %4, %4, R3, CTRL_ALU(6)

    S_MUFU              MUFU_EX2, R2, R2, CTRL_WR(0, 1)         ; alpha (bar 0)
    S_MUFU              MUFU_EX2, %1, %1, CTRL_WR(1, 1)         ; p0    (bar 1)
    S_MUFU              MUFU_EX2, %2, %2, CTRL_WR(2, 1)         ; p1    (bar 2)
    S_MUFU              MUFU_EX2, %3, %3, CTRL_WR(3, 1)         ; p4    (bar 3)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(4, 2)         ; p5    (bar 4)

    S_MOV_R             %5, R0, CTRL_WAIT(1, 1)                 ; m = m_new (wait alpha bar 0)
    S_FMUL_R            %6, %6, R2, CTRL_ALU(1)                 ; l *= alpha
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

%macro FA2FP4_EP_ROW 4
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
        S_LDG_E_64      R6,  R12, (_db*128 + 16), CTRL_WR(5, 1)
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
        S_FMUL_I        R4, R4, FA2FP4_F32_NEG_LOG2E, CTRL_WAIT(32, 1)
        S_FMUL_I        R5, R5, FA2FP4_F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R6, R6, FA2FP4_F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R7, R7, FA2FP4_F32_NEG_LOG2E, CTRL_ALU(1)

        ; Exact +mu[kh, d] added ONCE after 1/l and strictly BEFORE sigmoid(gate)!
        S_FADD_R        R0, R0, R24, CTRL_ALU(1), PRED_P4
        S_FADD_R        R1, R1, R25, CTRL_ALU(1), PRED_P4
        S_FADD_R        R2, R2, R26, CTRL_ALU(1), PRED_P4
        S_FADD_R        R3, R3, R27, CTRL_ALU(3), PRED_P4

        S_MUFU          MUFU_EX2, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_EX2, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_EX2, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_EX2, R7, R7, CTRL_WR(3, 4)
        S_FADD_I        R4, R4, FA2FP4_F32_ONE, CTRL_WAIT(1, 1)
        S_FADD_I        R5, R5, FA2FP4_F32_ONE, CTRL_WAIT(2, 1)
        S_FADD_I        R6, R6, FA2FP4_F32_ONE, CTRL_WAIT(4, 1)
        S_FADD_I        R7, R7, FA2FP4_F32_ONE, CTRL_WAIT(8, 6)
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

        S_STG_E         R10, (_db*64 + 0), R0, CTRL_RD(4, 1)
        S_STG_E         R10, (_db*64 + 8), R2, CTRL_RD(4, 2)
        %assign _db (_db + 1)
    %endrep
    S_NOP               CTRL_WAIT(16, 1)
.%1_skip:
%endmacro

; ============================================================================
; k_attn_gate_256_fa2_fp4_nope_32_sm70
;   grid  = (12, ceil(B/32), 1), block = 128 (4 warps), regs = 128, smem = 0x8000
;   cbuf0 ABI (fill_kv_fp4_ptrs matches esi = 0x178 directly!):
;     0x160 u64 out_f16_va       ([B, 12, 256] f16)
;     0x168 u64 qg_f32_va        ([B, 6144] f32: h*512+0..255 raw Q, +256..511 gate)
;     0x170 u64 q_norm_va        ([256] f32)
;     0x178 u64 kv_k_rope_q8_va  ([max_seq, 2, 64]  s8)
;     0x180 u64 kv_k_rope_sc_va  ([max_seq, 2]      f32)
;     0x188 u64 kv_k_nope_fp4_va ([max_seq, 2, 96]  u8)
;     0x190 u64 kv_k_nope_sc_va  ([max_seq, 2, 6]   f16)
;     0x198 u64 kv_v_fp4_va      ([max_seq, 2, 128] u8)
;     0x1a0 u64 kv_v_sc_va       ([max_seq, 2, 8]   f16)
;     0x1a8 u64 state_va         ([+0]=start_pos, [+16]=B)
;     0x1b0 u64 rope_cos_va      ([max_seq, 32] f32)
;     0x1b8 u64 rope_sin_va      ([max_seq, 32] f32)
;     0x1c0 u64 v_mu_va          ([2, 256] f32 per-rank mu; 0 -> uncentered)
;     0x1c8 u32 kv_start_imm     (0 for full causal attention; <= start_pos)
; ============================================================================
align 256
k_attn_gate_256_fa2_fp4_nope_32_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)          ; raw ctaid.x (0..11)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)          ; raw ctaid.y
    S_S2R               R20, SR_LANEID,  CTRL_WR(3, 1)          ; lane (0..31)

    S_MOV_C0            R14, 0x1a8, CTRL_ALU(1)                 ; state_va
    S_MOV_C0            R15, 0x1ac, CTRL_ALU(6)
    S_LDG_E             R50, R14, 0,  CTRL_WR(4, 1)             ; start_pos (temp in R50)
    S_LDG_E             R54, R14, 16, CTRL_WR(4, 2)             ; B (persistent R54)

    S_SHF_R_U32_I       R21, R0, 5, CTRL_WAIT(1, 1)             ; warp_id (0..3)
    S_SHF_R_U32_I       R37, R0, 3, CTRL_ALU(6)                 ; r_k0 = tid >> 3 (0..15)

    ; Guard B == 0
    S_ISETP_U32_I       CMP_EQ, P0, R54, 0, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; --- Paired reverse-causal LPT CTA mapping (exact bijection for all B >= 1) ---
    S_IADD3_I           R3, R54, -1, RZ, CTRL_ALU(6)            ; B - 1
    S_SHF_R_U32_I       R4, R3,  5,  CTRL_ALU(6)                ; (B - 1) >> 5
    S_IADD3_I           R4, R4,  1,  RZ, CTRL_ALU(6)            ; N_q = ceil(B / 32)
    S_IMAD_I            R5, R4,  12, RZ, CTRL_ALU(1)            ; G = N_q * 12
    S_IMAD_I            R6, R2,  12, R1, CTRL_WAIT(6, 6)        ; g = ctaid.y*12 + ctaid.x

    S_ISETP_U32_R       CMP_GE, P0, R6, R5, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_I           R7, R5, -1, RZ, CTRL_ALU(6)             ; G - 1
    S_ISUB_R            R7, R7, R6, CTRL_ALU(1)                 ; rev = G - 1 - g
    S_IADD3_I           R8, R5, -160, RZ, CTRL_ALU(1)           ; G - 160
    S_ISETP_U32_I       CMP_GT, P0, R5, 160, CTRL_YLD(13)
    S_SEL_R             R8, R8, RZ, P0, CTRL_ALU(6)             ; rem_tail = max(0, G - 160)
    S_IADD3_I           R9, R6, -80, RZ, CTRL_ALU(6)            ; g - 80
    S_IADD3_R           R8, R8, R9, RZ, CTRL_ALU(1)             ; paired
    S_ISETP_U32_I       CMP_GE, P1, R6, 80,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R6, 160, CTRL_YLD(13)
    S_SEL_R             R9, R8, R7, P1, CTRL_ALU(6)
    S_SEL_R             R9, R9, R7, P2, CTRL_ALU(6)             ; lin

    S_MOV_I             R10, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9, 0xAAAAAAAB, R10, CTRL_ALU(6)
    S_SHF_R_U32_I       R23, R11, 3, CTRL_ALU(6)                ; q_blk (temp in R23)
    S_IMAD_I            R12, R23, 12, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R9, R12, CTRL_ALU(6)               ; h (persistent R22, 0..11)

    ; max_kv_cta (R25) = start_pos + min(q_blk*32 + 31, B - 1)
    S_SHL_I             R13, R23, 5, CTRL_ALU(6)                ; q_row_base = q_blk * 32
    S_IADD3_I           R14, R13, 31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R14, R3, CTRL_YLD(13)
    S_SEL_R             R14, R14, R3, P0, CTRL_ALU(6)
    S_IADD3_R           R25, R50, R14, RZ, CTRL_ALU(6)          ; max_kv_cta

    ; ========================================================================
    ; Phase 1: Fused Q-Norm(256) + RoPE64 + *0.0625f -> smem_Q (0x0000..0x3FFF)
    ; ========================================================================
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)                  ; q_norm_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R20, 4, R6, CTRL_WAIT(8, 6)
    %assign _k 0
    %rep 8
        S_LDG_E         (42+_k), R6, (_k*128), CTRL_WR(0, 1)
        %assign _k (_k + 1)
    %endrep

    S_SHF_R_U32_I       R74, R20, 3, CTRL_ALU(1)                ; l_c16 = lane >> 3
    S_LOP3_I            R75, R20, 6, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8,  R20, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R75, R75, 1, CTRL_ALU(1)                ; l_sub = (lane & 6) << 1
    S_ISETP_U32_I       CMP_EQ, P3, R8, 0, CTRL_YLD(13)         ; P3 = even lane

    S_NOP               CTRL_WAIT(1, 1)                         ; wait q_norm load (bar 0)

    S_MOV_C0            R66, 0x168, CTRL_ALU(1)                 ; qg_f32_va
    S_MOV_C0            R67, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R68, 0x1b0, CTRL_ALU(1)                 ; rope_cos_va
    S_MOV_C0            R69, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R70, 0x1b8, CTRL_ALU(1)                 ; rope_sin_va
    S_MOV_C0            R71, 0x1bc, CTRL_ALU(6)

    S_IMAD_I            R9,  R22, 512, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R66, R9,  4, R66, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R68, R20, 4, R68, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R70, R20, 4, R70, CTRL_ALU(6)

    S_SHL_I             R72, R21, 3, CTRL_ALU(6)                ; r_smem = w * 8
    S_IADD3_R           R73, R13, R72, RZ, CTRL_ALU(1)          ; t0 = q_row_base + w * 8
    S_MOV_I             R76, 8, CTRL_ALU(6)

.fp4_p1_lp:
    S_ISETP_U32_R       CMP_LT, P0, R73, R54, CTRL_YLD(13)
    S_BRA               .fp4_p1_zero, PRED_NP0, CTRL_ALU(5)

    S_IADD3_R           R2, R50, R73, RZ, CTRL_ALU(1)           ; pos = start_pos + t
    S_MOV_I             R3, 24576, CTRL_ALU(6)                  ; 6144 * 4 bytes
    S_IMAD_WIDE_U32_R   R4, R73, R3, R66, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R2,  128, R68, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R2,  128, R70, CTRL_ALU(6)

    S_LDG_E             R64, R6, 0, CTRL_WR(4, 1)               ; cos (bar 4)
    S_LDG_E             R65, R8, 0, CTRL_WR(4, 1)               ; sin (bar 4)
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
    FA2FP4_WARP_SUM_F32 R0, R1
    S_FMUL_I            R0, R0, FA2FP4_F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R0, R0, FA2FP4_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)
    S_FMUL_I            R0, R0, FA2FP4_F32_INV_SQRT256, CTRL_WAIT(1, 6)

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

    S_FMUL_R            R10, R56, R64, CTRL_WAIT(16, 1)         ; x0 * cos (wait bar 4)
    S_FMUL_R            R11, R56, R65, CTRL_ALU(6)              ; x0 * sin
    S_FFMA_NEGA_R       R56, R57, R65, R10, CTRL_ALU(1)         ; x0*cos - x1*sin
    S_FFMA_R            R57, R57, R64, R11, CTRL_ALU(6)         ; x0*sin + x1*cos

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
    S_BRA               .fp4_p1_store, PRED_PT, CTRL_ALU(5)

.fp4_p1_zero:
    %assign _k 0
    %rep 8
        S_MOV_I         (56+_k), 0, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep

.fp4_p1_store:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_LOP3_I            R4, R72, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R72, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R5,  1, CTRL_ALU(6)
    S_LOP3_R            R4, R4, R5, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R4, R74, R4, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R4, R4,  4, CTRL_ALU(1)
    S_SHL_I             R5, R72, 9, CTRL_ALU(6)
    S_IADD3_R           R4, R5, R4, R75, CTRL_ALU(6)            ; addr_even
    S_LOP3_I            R5, R4, 64, LOP3_XOR, CTRL_ALU(6)       ; addr_odd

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
    S_BRA               .fp4_p1_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Phase 2: Zero O[0..63] (R56..R119), init m/l, precompute SMEM & KV ptrs
    ; ========================================================================
    %assign _oi 56
    %rep 64
        S_MOV_I         _oi, FA2FP4_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    S_MOV_R             R19, R50, CTRL_ALU(1)                   ; save start_pos
    S_MOV_I             R50, FA2FP4_F32_NEG_1E20, CTRL_ALU(1)   ; m0
    S_MOV_I             R51, FA2FP4_F32_NEG_1E20, CTRL_ALU(1)   ; m2
    S_MOV_I             R52, FA2FP4_F32_ZERO,     CTRL_ALU(1)   ; l0
    S_MOV_I             R53, FA2FP4_F32_ZERO,     CTRL_ALU(1)   ; l2
    S_MOV_C0            R24, 0x1c8,               CTRL_ALU(6)   ; bc_start = kv_start_imm

    S_LOP3_I            R0, R20, 1, LOP3_AND, CTRL_ALU(1)       ; l01
    S_LOP3_I            R1, R20, 3, LOP3_AND, CTRL_ALU(1)       ; l03
    S_SHF_R_U32_I       R2, R20, 4, CTRL_ALU(1)                 ; bit4
    S_SHF_R_U32_I       R3, R20, 2, CTRL_ALU(6)
    S_LOP3_I            R3, R3,  3, LOP3_AND, CTRL_ALU(6)       ; qp

    ; q_row_0 (R55) = q_blk*32 + w*8 + bit4*4 + l01 (consumes temp q_blk in R23)
    S_SHL_I             R4,  R23, 5, CTRL_ALU(1)
    S_IMAD_I            R5,  R21, 8, R0, CTRL_ALU(6)
    S_IMAD_I            R5,  R2,  4, R5, CTRL_ALU(6)
    S_IADD3_R           R55, R4,  R5, RZ, CTRL_ALU(6)           ; q_row_0 (persistent R55)
    S_IADD3_R           R26, R19, R55, RZ, CTRL_ALU(6)          ; q_pos_0 (persistent R26)
    S_IADD3_I           R27, R26, 2,  RZ, CTRL_ALU(1)           ; q_pos_2 (persistent R27)

    S_IMAD_I            R8, R2,  4, R1, CTRL_ALU(6)             ; li = bit4*4 + l03 (0..7)
    S_IMAD_I            R6, R21, 8, R8, CTRL_ALU(1)             ; row_Q
    S_IMAD_I            R7, R3,  8, R8, CTRL_ALU(6)             ; row_K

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
    S_ISETP_U32_I       CMP_GE, P0, R22, 6, CTRL_ALU(1)
    S_MOV_I             R23, 1, CTRL_YLD(12)
    S_SEL_R             R23, R23, RZ, P0, CTRL_ALU(6)           ; kh (persistent R23)

    ; Precompute 64-bit K-NoPE FP4 ptr (R38:R39) and V FP4 ptr (R40:R41)
    ;   k_nope_off = r_k0*192 + kh*96  + c16*4  (<= 3,004)
    ;   v_fp4_off  = r_k0*256 + kh*128 + c16*4  (<= 3,996)
    S_SHL_I             R13, R12, 2, CTRL_ALU(6)                ; c16 * 4
    S_IMAD_I            R14, R37, 192, R13, CTRL_ALU(1)
    S_IMAD_I            R15, R37, 256, R13, CTRL_ALU(6)
    S_IMAD_I            R14, R23, 96,  R14, CTRL_ALU(1)
    S_IMAD_I            R15, R23, 128, R15, CTRL_ALU(6)

    S_MOV_C0            R38, 0x188, CTRL_ALU(1)                 ; kv_k_nope_fp4_va
    S_MOV_C0            R39, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x198, CTRL_ALU(1)                 ; kv_v_fp4_va
    S_MOV_C0            R41, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R14, 1,   R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R15, 1,   R40, CTRL_ALU(6)
    ; 64-bit advance by bc_start * {192, 256} (exact across >4 GiB boundary)
    S_IMAD_WIDE_U32_I   R38, R24, 192, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R24, 256, R40, CTRL_ALU(6)

    ; Empty-range guard if kv_start_imm > max_kv_cta:
    ; set l0=l2=1.0f and force v_mu_va=0 so epilogue stores exact 0.0h (no +mu, no NaN!)
    S_ISETP_U32_R       CMP_GT, P0, R24, R25, CTRL_YLD(13)
    S_BRA               .fp4_epilogue_empty, PRED_P0, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 3: Main Causal Asymmetric FP4-NoPE KV Loop
    ;   bc_start = kv_start_imm, +32, <= max_kv_cta
    ;   Entire outer loop AND all inner sub-loops strictly < 768 slots (12 KiB)
    ; ========================================================================
.fp4_kv_lp:
    ; --- 3a. Load & unpack K[32, 256] (RoPE Q8_0_64 + NoPE FP4-E2M1) -> smem_K ---
    S_MOV_R             R42, R38, CTRL_ALU(1)                   ; k_nope_ptr cur
    S_MOV_R             R43, R39, CTRL_ALU(1)
    S_IADD3_R           R16, R24, R37, RZ, CTRL_ALU(1)          ; k_pos0 = bc_start + r_k0
    S_MOV_R             R17, R30, CTRL_ALU(1)                   ; k_sts_cur = k_sts_addr
    S_MOV_I             R123, 0,  CTRL_ALU(6)                   ; half_idx = 0

.fp4_k_hlp:
    S_ISETP_U32_R       CMP_LE, P0, R16, R25, CTRL_ALU(1)       ; P0 = in-bounds KV row
    S_LOP3_I            R6, R20, 7, LOP3_AND, CTRL_ALU(1)       ; c16 = lane & 7
    S_LOP3_I            R7, R20, 4, LOP3_AND, CTRL_ALU(6)       ; (c16 >= 4) ? 4 : 0
    S_IMAD_I            R6, R6, 8, RZ, CTRL_ALU(1)              ; c16 * 8
    S_SHF_R_U32_I       R7, R7, 1, CTRL_ALU(6)                  ; sub2 = (c16 >> 2) * 2
    S_IMAD_I            R6, R23, 64, R6, CTRL_ALU(1)            ; kh*64 + c16*8
    S_IMAD_I            R7, R23, 12, R7, CTRL_ALU(1)            ; kh*12 + sub2

    ; 64-bit addresses for K RoPE Q8, K RoPE scale, and K NoPE FP16 scales
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)                 ; kv_k_rope_q8_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)                 ; kv_k_rope_sc_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R120, 0x190, CTRL_ALU(1)                ; kv_k_nope_sc_va (dedicated pair)
    S_MOV_C0            R121, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14,  R16, 128, R14,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12,  R16, 8,   R12,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R120, R16, 24,  R120, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14,  R6,  1,   R14,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12,  R23, 4,   R12,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R120, R7,  1,   R120, CTRL_ALU(6)       ; >= 6c before LDG, >26c after ISETP P0

    ; Issue all K half-tile loads upfront for maximum memory-level parallelism
    S_LDG_E_64          R0,  R14,  0,  CTRL_WR(0, 1), PRED_P0   ; K RoPE Q8 (8B, bar 0)
    S_LDG_E             R44, R12,  0,  CTRL_WR(1, 1), PRED_P0   ; K RoPE f32 scale (bar 1)
    S_LDG_E             R2,  R42,  0,  CTRL_WR(2, 1), PRED_P0   ; K NoPE g=1 FP4 (4B, bar 2)
    S_LDG_E             R3,  R42,  32, CTRL_WR(2, 1), PRED_P0   ; K NoPE g=2 FP4 (4B, bar 2)
    S_LDG_E             R4,  R42,  64, CTRL_WR(2, 1), PRED_P0   ; K NoPE g=3 FP4 (4B, bar 2)
    S_LDG_E_U16         R45, R120, 0,  CTRL_WR(3, 1), PRED_P0   ; K NoPE g=1 f16 sc (bar 3)
    S_LDG_E_U16         R46, R120, 4,  CTRL_WR(3, 1), PRED_P0   ; K NoPE g=2 f16 sc (bar 3)
    S_LDG_E_U16         R47, R120, 8,  CTRL_WR(3, 2), PRED_P0   ; K NoPE g=3 f16 sc (bar 3)

    S_MOV_I             R18, FA2FP4_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R19, FA2FP4_F32_F16_MIN, CTRL_ALU(1)
    S_MOV_I             R48, FA2FP4_F16X2_8,     CTRL_ALU(1)
    S_MOV_I             R49, FA2FP4_F16X2_NEG_9, CTRL_ALU(6)

    ; Unpack K RoPE g=0 (Q8_0_64 -> 4 FP16x2 -> STS.128 [R17+0] on rd_bar 4; preserves P0!)
    S_NOP               CTRL_WAIT(2, 1)                         ; wait K RoPE sc (bar 1)
    S_MOV_I             R44, 0, CTRL_ALU(6), PRED_NP0
    S_FSETP_R           CMP_EQ, P1, R44, R44, CTRL_YLD(13)      ; NaN -> +0.0f guard (P1!)
    S_SEL_R             R44, R44, RZ, P1, CTRL_ALU(6)
    S_FMUL_I            R44, R44, FA2FP4_F32_128, CTRL_ALU(6)
    S_FMIN_R            R44, R44, R18, CTRL_ALU(6)
    S_FMAX_R            R44, R44, R19, CTRL_ALU(6)
    S_F2F_F16_F32       R44, R44, CTRL_WR(1, 4)

    S_NOP               CTRL_WAIT(1, 1)                         ; wait K RoPE Q8 (bar 0)
    S_MOV_I             R0, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R1, 0, CTRL_ALU(6), PRED_NP0
    S_LOP3_I            R0, R0, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R1, R1, 0x80808080, LOP3_XOR, CTRL_ALU(6)

    S_PRMT_I            R44, R44, 0x1010, RZ, CTRL_WAIT(2, 1)   ; {s_eff_h, s_eff_h}
    S_PRMT_I            R8,  R0, 0x5150, R48, CTRL_ALU(1)
    S_PRMT_I            R9,  R0, 0x5352, R48, CTRL_ALU(1)
    S_PRMT_I            R10, R1, 0x5150, R48, CTRL_ALU(1)
    S_PRMT_I            R11, R1, 0x5352, R48, CTRL_ALU(6)
    S_HADD2_R           R8,  R8,  R49, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R9,  R9,  R49, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R10, R10, R49, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R11, R11, R49, CTRL_ALU(9)
    S_HMUL2_R           R8,  R8,  R44, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R9,  R9,  R44, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R10, R10, R44, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R11, R11, R44, CTRL_ALU(9)
    S_STS_128           R17, 0, R8, CTRL_RD(4, 2)               ; K RoPE g=0 (rd_bar 4)

    ; Drain K NoPE FP4 (bar 2) & FP16 scales (bar 3), OOB zero-fill on !P0
    S_NOP               CTRL_WAIT(12, 1)
    S_MOV_I             R2,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R3,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R4,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R45, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R46, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R47, 0, CTRL_ALU(1), PRED_NP0

    ; Compact 3-iteration loop over K NoPE g=1,2,3 (dims 64..255) for tight L0I$
    ; Start R12 = k_sts_cur; pre-increment by +128 AFTER WAIT(16) inside loop (0 WAR!)
    S_MOV_R             R12, R17, CTRL_ALU(1)
    S_MOV_I             R48, 3, CTRL_ALU(1)                     ; ng_cnt = 3
    S_MOV_I             R49, FA2FP4_F16X2_16384, CTRL_ALU(6)

.fp4_kn_lp:
    FA2FP4_UNPACK_8_E2M1 R2, R45, R49
    S_IADD3_I           R12, R12, 128, RZ, CTRL_ALU(6)          ; safe: rd_bar 4 already drained
    S_STS_128           R12, 0, R8, CTRL_RD(4, 2)
    ; Shift 3-entry register FIFO for next g=64 group
    S_MOV_R             R2,  R3,  CTRL_ALU(1)
    S_MOV_R             R3,  R4,  CTRL_ALU(1)
    S_MOV_R             R45, R46, CTRL_ALU(1)
    S_MOV_R             R46, R47, CTRL_ALU(1)
    S_IADD3_I           R48, R48, -1,  RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P3, R48, 0, CTRL_YLD(13)
    S_BRA               .fp4_kn_lp, PRED_P3, CTRL_ALU(5)

    S_NOP               CTRL_WAIT(16, 1)                        ; drain final STS rd_bar 4

    S_ISETP_U32_I       CMP_NE, P1, R123, 0, CTRL_YLD(13)
    S_BRA               .fp4_k_done, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R123, 1, CTRL_ALU(1)
    S_MOV_I             R18,  1, CTRL_ALU(1)
    S_IADD3_I           R16, R16, 16,   RZ, CTRL_ALU(1)
    S_IADD3_I           R17, R17, 8192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R18, 3072, R42, CTRL_ALU(6)        ; +16 rows * 192 B (64-bit)
    S_BRA               .fp4_k_hlp, PRED_PT, CTRL_ALU(5)

.fp4_k_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- 3b. S[8, 32] = Q[8, 256] @ K[32, 256]^T (4 groups x 8 k8-steps) ---
    %assign _si 42
    %rep 8
        S_MOV_I         _si, FA2FP4_F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep
    S_MOV_R             R16, R28, CTRL_ALU(1)                   ; q_cur
    S_MOV_R             R17, R29, CTRL_ALU(1)                   ; k_cur
    S_MOV_I             R18, 4,   CTRL_ALU(6)                   ; grp_cnt = 4

.fp4_qkt_grp:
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
            FA2FP4_HMMA_RC4 42, 0, 4, CTRL_WAIT(1, 2), CTRL_ALU(2)
            %if _c < 6
                FA2FP4_HMMA_RC4 42, 2, 6, CTRL_ALU(2), CTRL_RD(2, 2)
            %else
                FA2FP4_HMMA_RC4 42, 2, 6, CTRL_ALU(2), CTRL_ALU(2)
            %endif
        %else
            %if _c < 7
                S_LOP3_I    R120, R16, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R121, R17, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                S_LDS_128   R0,  R120, 0, CTRL_WR_WAIT(0, 4, 1)
                S_LDS_128   R4,  R121, 0, CTRL_WR(0, 2)
            %endif
            FA2FP4_HMMA_RC4 42, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
            %if _c < 7
                FA2FP4_HMMA_RC4 42, 10, 14, CTRL_ALU(2), CTRL_RD(3, 2)
            %else
                FA2FP4_HMMA_RC4 42, 10, 14, CTRL_ALU(2), CTRL_WR(3, 2)
            %endif
        %endif
        %assign _c (_c + 1)
    %endrep

    S_IADD3_I           R16, R16, 128, RZ, CTRL_WAIT(8, 1)
    S_IADD3_I           R17, R17, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R18, -1,  RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .fp4_qkt_grp, PRED_P0, CTRL_ALU(5)

    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    ; --- 3c. Causal Mask (kv_pos <= q_pos) + Online Softmax ---
    S_SHF_R_U32_I       R0, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R1, R20, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R6, R0,  8, R1, CTRL_ALU(6)
    S_IADD3_R           R6, R24, R6, RZ, CTRL_ALU(6)            ; k_col_0
    S_IADD3_I           R7, R6,  1,  RZ, CTRL_ALU(1)            ; k_col_1
    S_IADD3_I           R8, R6,  4,  RZ, CTRL_ALU(1)            ; k_col_4
    S_IADD3_I           R9, R6,  5,  RZ, CTRL_ALU(1)            ; k_col_5
    S_MOV_I             R10, FA2FP4_F32_NEG_1E20, CTRL_ALU(6)

    FA2FP4_MASK4        R26, R42, R43, R46, R47
    FA2FP4_MASK4        R27, R44, R45, R48, R49

    FA2FP4_SOFTMAX_ROW  R42, R43, R46, R47, R50, R52, 0
    FA2FP4_SOFTMAX_ROW  R44, R45, R48, R49, R51, R53, 2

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
    S_IADD3_R           R12, R12, R10, R11, CTRL_ALU(6)         ; addr_r0_c0
    S_LOP3_I            R13, R12, 8, LOP3_XOR, CTRL_ALU(1)      ; addr_r0_c4
    S_IADD3_I           R14, R12, 128, RZ, CTRL_ALU(6)
    S_LOP3_I            R14, R14, 16, LOP3_XOR, CTRL_ALU(6)     ; addr_r2_c0
    S_LOP3_I            R15, R14, 8,  LOP3_XOR, CTRL_ALU(1)     ; addr_r2_c4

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
    S_NOP               CTRL_WAIT(32, 1)                        ; drain P STS bar 5

    ; --- 3e/3f. Half-tiled V FP4-E2M1 unpack + O[8,256] += P[8,16] @ V[16,256] ---
    S_MOV_R             R42, R40, CTRL_ALU(1)                   ; v_fp4_ptr cur
    S_MOV_R             R43, R41, CTRL_ALU(1)
    S_IADD3_R           R16, R24, R37, RZ, CTRL_ALU(1)          ; k_pos0
    S_MOV_I             R123, 0,  CTRL_ALU(6)                   ; half_idx = 0

.fp4_v_hlp:
    S_ISETP_U32_R       CMP_LE, P0, R16, R25, CTRL_ALU(1)       ; P0 = in-bounds KV row
    S_LOP3_I            R7, R20, 4, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R7, R7,  1, CTRL_ALU(6)                 ; sub2 = (c16 >> 2) * 2
    S_IMAD_I            R7, R23, 16, R7, CTRL_ALU(1)            ; kh*16 + sub2
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(1)                 ; kv_v_sc_va
    S_MOV_C0            R15, 0x1a4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R16, 32, R14, CTRL_ALU(6)          ; 64-bit + k_pos * 32
    S_IMAD_WIDE_U32_I   R14, R7,  1,  R14, CTRL_ALU(6)          ; >= 6c before LDG, >26c after ISETP

    ; Issue all 4 V FP4 loads (bar 0) + 4 FP16 scale loads (bar 1) upfront
    S_LDG_E             R2,  R42, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R3,  R42, 32, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R4,  R42, 64, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R5,  R42, 96, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_U16         R44, R14, 0,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_U16         R45, R14, 4,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_U16         R46, R14, 8,  CTRL_WR(1, 1), PRED_P0
    S_LDG_E_U16         R47, R14, 12, CTRL_WR(1, 2), PRED_P0

    S_NOP               CTRL_WAIT(3, 1)                         ; wait V data (0) + scales (1)
    S_MOV_I             R2,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R3,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R4,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R5,  0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R44, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R45, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R46, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R47, 0, CTRL_ALU(1), PRED_NP0

    ; Compact 4-iteration loop over V g=0..3 (dims 0..255) for tight L0I$
    ; Start R12/R13 = v_sts_lo/hi - 128 (>= 0x5f80); pre-increment AFTER WAIT(16) (0 WAR!)
    S_IADD3_I           R12, R31, -128, RZ, CTRL_ALU(1)
    S_IADD3_I           R13, R32, -128, RZ, CTRL_ALU(1)
    S_MOV_I             R48, 4,   CTRL_ALU(1)                   ; g_cnt = 4
    S_MOV_I             R49, FA2FP4_F16X2_16384, CTRL_ALU(6)

.fp4_vn_lp:
    FA2FP4_UNPACK_8_E2M1 R2, R44, R49
    S_IADD3_I           R12, R12, 128, RZ, CTRL_ALU(1)          ; safe: rd_bar 4 already drained
    S_IADD3_I           R13, R13, 128, RZ, CTRL_ALU(6)
    S_STS_64            R12, 0, R8,  CTRL_RD(4, 1)
    S_STS_64            R13, 0, R10, CTRL_RD(4, 2)
    ; Shift 4-entry register FIFO for next g=64 group
    S_MOV_R             R2,  R3,  CTRL_ALU(1)
    S_MOV_R             R3,  R4,  CTRL_ALU(1)
    S_MOV_R             R4,  R5,  CTRL_ALU(1)
    S_MOV_R             R44, R45, CTRL_ALU(1)
    S_MOV_R             R45, R46, CTRL_ALU(1)
    S_MOV_R             R46, R47, CTRL_ALU(1)
    S_IADD3_I           R48, R48, -1,  RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P3, R48, 0, CTRL_YLD(13)
    S_BRA               .fp4_vn_lp, PRED_P3, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_WAIT(16, 6)                        ; drain V STS rd_bar 4 + sync CTA

    S_MOV_R             R120, R33, CTRL_ALU(1)                  ; v_lds_even
    S_MOV_R             R121, R34, CTRL_ALU(1)                  ; v_lds_odd
    S_SHL_I             R122, R123, 2, CTRL_ALU(1)              ; k4p = 0 (half 0) or 4 (half 1)
    S_MOV_I             R19,  4,   CTRL_ALU(6)                  ; 4 k4-steps = 16 KV rows

.fp4_pv_k4_lp:
    S_LOP3_R            R18, R36, R122, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R18, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R18, R35, R18, RZ, CTRL_ALU(6)

    S_LDS_64            R0,  R18,  0,   CTRL_WR_WAIT(0, 4, 1)   ; wait prev HMMA rd_bar 2
    S_LDS_64            R2,  R120, 0,   CTRL_WR(0, 1)
    S_LDS_64            R4,  R121, 0,   CTRL_WR(0, 1)
    S_LDS_64            R6,  R120, 128, CTRL_WR(0, 1)
    S_LDS_64            R8,  R121, 128, CTRL_WR(0, 2)

    S_LDS_64            R10, R120, 256, CTRL_WR(1, 1)
    S_LDS_64            R12, R121, 256, CTRL_WR(1, 1)
    S_LDS_64            R14, R120, 384, CTRL_WR(1, 1)
    S_LDS_64            R16, R121, 384, CTRL_WR(1, 2)

    FA2FP4_HMMA_RR4     56,  0, 2,  CTRL_WAIT(1, 2), CTRL_ALU(2)
    FA2FP4_HMMA_RR4     64,  0, 4,  CTRL_ALU(2),     CTRL_ALU(2)
    FA2FP4_HMMA_RR4     72,  0, 6,  CTRL_ALU(2),     CTRL_ALU(2)
    FA2FP4_HMMA_RR4     80,  0, 8,  CTRL_ALU(2),     CTRL_ALU(2)

    FA2FP4_HMMA_RR4     88,  0, 10, CTRL_WAIT(2, 2), CTRL_ALU(2)
    FA2FP4_HMMA_RR4     96,  0, 12, CTRL_ALU(2),     CTRL_ALU(2)
    FA2FP4_HMMA_RR4     104, 0, 14, CTRL_ALU(2),     CTRL_ALU(2)
    FA2FP4_HMMA_RR4     112, 0, 16, CTRL_ALU(2),     CTRL_RD(2, 2)

    S_IADD3_I           R120, R120, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R121, R121, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R122, R122, 1,    RZ, CTRL_ALU(1)
    S_IADD3_I           R19,  R19,  -1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R19, 0, CTRL_YLD(13)
    S_BRA               .fp4_pv_k4_lp, PRED_P0, CTRL_ALU(5)

    S_NOP               CTRL_WAIT(4, 1)                         ; drain final HMMA rd_bar 2

    ; CTA-uniform check for half 1 (skip if already did half 1 OR bc_start + 16 > max_kv_cta)
    S_ISETP_U32_I       CMP_NE, P1, R123, 0, CTRL_ALU(1)
    S_IADD3_I           R18, R24, 16, RZ, CTRL_YLD(12)
    S_BRA               .fp4_skip_h1, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P2, R18, R25, CTRL_YLD(13)
    S_BRA               .fp4_skip_h1, PRED_P2, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_I             R123, 1, CTRL_ALU(1)
    S_MOV_I             R19,  1, CTRL_ALU(1)
    S_IADD3_R           R16, R18, R37, RZ, CTRL_ALU(6)          ; k_pos1 = bc_start + 16 + r_k0
    S_IMAD_WIDE_U32_I   R42, R19, 4096, R42, CTRL_ALU(6)        ; +16 rows * 256 B (64-bit)
    S_BRA               .fp4_v_hlp, PRED_PT, CTRL_ALU(5)

.fp4_skip_h1:
    ; --- 3g. Advance bc_start += 32, K-NoPE += 6144 B, V += 8192 B (64-bit) ---
    S_MOV_I             R18, 1, CTRL_ALU(1)
    S_IADD3_I           R24, R24, 32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R18, 6144, R38, CTRL_ALU(1)        ; 32 * 192 B
    S_IMAD_WIDE_U32_I   R40, R18, 8192, R40, CTRL_ALU(6)        ; 32 * 256 B
    S_ISETP_U32_R       CMP_LE, P4, R24, R25, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .fp4_kv_lp, PRED_P4, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 4: Epilogue ((O / l + mu[kh, d]) * sigmoid(gate) -> FP16 out_f16)
    ; ========================================================================
    S_MOV_C0            R48, 0x1c0, CTRL_ALU(1)                 ; v_mu_va lo
    S_MOV_C0            R49, 0x1c4, CTRL_ALU(2)                 ; v_mu_va hi
    S_BRA               .fp4_epilogue, PRED_PT, CTRL_ALU(5)

.fp4_epilogue_empty:
    S_MOV_I             R52, FA2FP4_F32_ONE, CTRL_ALU(1)
    S_MOV_I             R53, FA2FP4_F32_ONE, CTRL_ALU(1)
    S_MOV_I             R48, 0, CTRL_ALU(1)                     ; suppress +mu when n_kv == 0
    S_MOV_I             R49, 0, CTRL_ALU(1)

.fp4_epilogue:
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    S_MUFU              MUFU_RCP, R52, R52, CTRL_WR(0, 1)       ; inv_l0
    S_MUFU              MUFU_RCP, R53, R53, CTRL_WR(1, 1)       ; inv_l2

    S_MOV_C0            R14, 0x160, CTRL_ALU(1)                 ; out_f16_va
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x168, CTRL_ALU(1)                 ; qg_f32_va
    S_MOV_C0            R17, 0x16c, CTRL_ALU(1)

    S_LOP3_R            R28, R48, R49, LOP3_OR, CTRL_ALU(1)
    S_SHF_R_U32_I       R0, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R1, R20, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_ALU(1)         ; P4 = (v_mu_va != 0 && non-empty)
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R19, R0, 8, R1, CTRL_ALU(6)             ; d_base = qp*8 + (lane & 2)
    S_IMAD_I            R29, R23, 256, R19, CTRL_ALU(6)         ; kh*256 + d_base
    S_IMAD_WIDE_U32_I   R46, R29, 4, R48, CTRL_WAIT(3, 6)       ; &v_mu[kh, d_base] (wait RCP 0,1)

    FA2FP4_EP_ROW       fp4ep0, 0, 0, R52
    FA2FP4_EP_ROW       fp4ep2, 2, 2, R53

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

%ifdef FA2FP4_STANDALONE
S_PAD_256
sass_kernels_end:
%endif
