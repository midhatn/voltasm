; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_fa2_q8_prefill_sm70.asm - Native Volta SM70 (GV100) Q8_0_64 KV
;                                   D=256 Causal Gated FlashAttention-2 Prefill
;
; Eliminates the >4,096-token B=8 prefill fallback under --kv-q8 by unpacking
; Q8_0_64 (signed int8, g=64 isolated RoPE/NoPE groups, FP32 scales) KV tiles
; online directly into XOR-swizzled FP16 SMEM inside the HMMA.884.F32.F32 loop.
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
;   - Online Q8_0_64 -> FP16 unpack (exact 1:1 match with g=64 128B row groups):
;       u = q_s8 ^ 0x80                (signed [-128..+127] -> unsigned [0..255])
;       PRMT(0x5150 / 0x5352, +8.0h)   -> exact FP16(8.0 + u / 128.0)
;       HADD2(-9.0h)                   -> exact FP16(q_s8 / 128.0) (0 rounding!)
;       HMUL2(FP16(clamp(sc*128, +-65504))) -> non-FTZ scaled FP16 (128x deeper
;                                              normal dynamic range vs unscaled!)
;   - Addressing: 100% 64-bit IMAD.WIDE.U32 for arbitrary context >= 262,144.
;   - L0I$ Law: outer KV loop AND all inner sub-loops strictly < 768 slots (12 KiB).
;   - Scoreboards: barriers 0..5 only (barrier 6 never used), 0 XU reuse.
; ============================================================================

%ifndef FA2Q8_F32_ZERO
%define FA2Q8_F32_ZERO          0x00000000  ; 0.0f
%define FA2Q8_F32_ONE           0x3f800000  ; 1.0f
%define FA2Q8_F32_LOG2E         0x3fb8aa3b  ; log2(e)
%define FA2Q8_F32_NEG_LOG2E     0xbfb8aa3b  ; -log2(e)
%define FA2Q8_F32_EPS_1E6       0x358637bd  ; 1.0e-6f
%define FA2Q8_F32_INV_256       0x3b800000  ; 1.0f / 256.0f
%define FA2Q8_F32_INV_SQRT256   0x3d800000  ; 1.0f / sqrt(256.0f) = 0.0625f
%define FA2Q8_F32_NEG_1E20      0xe0ad78ec  ; -1.0e20f
%define FA2Q8_F32_NEG_150       0xc3160000  ; -150.0f
%define FA2Q8_F32_128           0x43000000  ; 128.0f
%define FA2Q8_F32_F16_MAX       0x477fe000  ; +65504.0f
%define FA2Q8_F32_F16_MIN       0xc77fe000  ; -65504.0f
%define FA2Q8_F16X2_8           0x48004800  ; {+8.0h, +8.0h}
%define FA2Q8_F16X2_NEG_9       0xc880c880  ; {-9.0h, -9.0h}
%endif

global k_attn_gate_256_fa2_q8_32_sm70

; ----------------------------------------------------------------------------
; Helper macros (all FA2Q8_-prefixed, zero cross-module macro dependencies)
; ----------------------------------------------------------------------------
%macro FA2Q8_HMMA_RC4 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro FA2Q8_HMMA_RR4 5
    S_HMMA_884_F32_RR   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro FA2Q8_WARP_SUM_F32 2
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

; Cooperative load & online unpack of 16 KV rows x 256 dims from Q8_0_64 -> FP16 SMEM.
;   %1 = mode: 0 -> K (STS.128 to [R17 + g*128]), 1 -> V (2x STS.64 to [R31/R32 + g*128])
;   %2 = cbuf0 byte offset of FP32 scale base (0x180 for kv_k_sc_va, 0x190 for kv_v_sc_va)
; Inputs: R42:R43 = q8_row_ptr, R16 = k_pos, R23 = kh * 4, R25 = max_kv_cta,
;         R17 = k_sts_cur (mode 0) or R31/R32 = v_sts_lo/hi (mode 1).
; Clobbers: R0..R15, R18..R19, R44..R49, P0. Preserves R16, R17, R20..R43, R50..R123.
; All scoreboard barriers 0..5 are fully drained on exit.
%macro FA2Q8_LOAD_UNPACK_HALF 2
    S_ISETP_U32_R       CMP_LE, P0, R16, R25, CTRL_ALU(1)
    S_MOV_C0            R14, (%2),     CTRL_ALU(1)
    S_MOV_C0            R15, (%2 + 4), CTRL_ALU(6)
    ; 64-bit byte address: sc_base + k_pos * 32 + (kh * 4) * 4 (overflow-free to u32::MAX!)
    S_IMAD_WIDE_U32_I   R14, R16, 32, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R23, 4,  R14, CTRL_YLD(12)     ; >= 26c after ISETP, >= 12c before LDG

    ; 4 x 64-bit coalesced int8 loads (g=0..3, 8 bytes/thread) + 1 x 128-bit FP32 scale load
    S_LDG_E_64          R0,  R42, 0,   CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R2,  R42, 64,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R4,  R42, 128, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64          R6,  R42, 192, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R44, R14, 0,   CTRL_WR(1, 2), PRED_P0

    S_MOV_I             R18, FA2Q8_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R19, FA2Q8_F32_F16_MIN, CTRL_ALU(1)
    S_MOV_I             R48, FA2Q8_F16X2_8,     CTRL_ALU(1)
    S_MOV_I             R49, FA2Q8_F16X2_NEG_9, CTRL_ALU(6)

    ; Unpredicated wait on bar 1 (scales) before predicated OOB zero-fill
    S_NOP               CTRL_WAIT(2, 1)
    S_MOV_I             R44, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R45, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R46, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R47, 0, CTRL_ALU(6), PRED_NP0

    ; S_eff = clamp(scale_f32 * 128.0f, -65504.0f, +65504.0f) -> FP16 on distinct XU bars 1..4
    S_FMUL_I            R44, R44, FA2Q8_F32_128, CTRL_ALU(1)
    S_FMUL_I            R45, R45, FA2Q8_F32_128, CTRL_ALU(1)
    S_FMUL_I            R46, R46, FA2Q8_F32_128, CTRL_ALU(1)
    S_FMUL_I            R47, R47, FA2Q8_F32_128, CTRL_ALU(6)
    S_FMIN_R            R44, R44, R18, CTRL_ALU(1)
    S_FMIN_R            R45, R45, R18, CTRL_ALU(1)
    S_FMIN_R            R46, R46, R18, CTRL_ALU(1)
    S_FMIN_R            R47, R47, R18, CTRL_ALU(6)
    S_FMAX_R            R44, R44, R19, CTRL_ALU(1)
    S_FMAX_R            R45, R45, R19, CTRL_ALU(1)
    S_FMAX_R            R46, R46, R19, CTRL_ALU(1)
    S_FMAX_R            R47, R47, R19, CTRL_ALU(6)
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

%macro FA2Q8_MASK4 5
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

%macro FA2Q8_SOFTMAX_ROW 7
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

    S_MOV_I             R3, FA2Q8_F32_NEG_150, CTRL_ALU(1)
    S_FMUL_I            R2, R2, FA2Q8_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %1, %1, FA2Q8_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %2, %2, FA2Q8_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, FA2Q8_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, FA2Q8_F32_LOG2E, CTRL_ALU(3)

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

%macro FA2Q8_EP_ROW 4
    ; args: lbl, row_delta (0 or 2), o_row_off (0 or 2), inv_l_reg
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
        S_LDG_E_64      R4, R12, (_db*128 + 0),  CTRL_WR(5, 1)
        S_LDG_E_64      R6, R12, (_db*128 + 16), CTRL_WR(5, 2)

        %if _db == 0
            S_FMUL_R    R0, (_ob+0), %4, CTRL_ALU(1)
        %else
            S_FMUL_R    R0, (_ob+0), %4, CTRL_WAIT(16, 1)
        %endif
        S_FMUL_R        R1, (_ob+1), %4, CTRL_ALU(1)
        S_FMUL_R        R2, (_ob+4), %4, CTRL_ALU(1)
        S_FMUL_R        R3, (_ob+5), %4, CTRL_ALU(6)

        S_FMUL_I        R4, R4, FA2Q8_F32_NEG_LOG2E, CTRL_WAIT(32, 1)
        S_FMUL_I        R5, R5, FA2Q8_F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R6, R6, FA2Q8_F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R7, R7, FA2Q8_F32_NEG_LOG2E, CTRL_ALU(6)
        S_MUFU          MUFU_EX2, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_EX2, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_EX2, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_EX2, R7, R7, CTRL_WR(3, 4)
        S_FADD_I        R4, R4, FA2Q8_F32_ONE, CTRL_WAIT(1, 1)
        S_FADD_I        R5, R5, FA2Q8_F32_ONE, CTRL_WAIT(2, 1)
        S_FADD_I        R6, R6, FA2Q8_F32_ONE, CTRL_WAIT(4, 1)
        S_FADD_I        R7, R7, FA2Q8_F32_ONE, CTRL_WAIT(8, 6)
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
; k_attn_gate_256_fa2_q8_32_sm70
;   cbuf0 ABI:
;     0x160 u64 out_f16_va     ([B, 12, 256] f16)
;     0x168 u64 qg_f32_va      ([B, 6144] f32: h*512+0..255 raw Q, +256..511 gate)
;     0x170 u64 q_norm_va      ([256] f32)
;     0x178 u64 kv_k_q8_va     ([max_seq, 2, 256] s8)
;     0x180 u64 kv_k_sc_va     ([max_seq, 2, 4]   f32)
;     0x188 u64 kv_v_q8_va     ([max_seq, 2, 256] s8)
;     0x190 u64 kv_v_sc_va     ([max_seq, 2, 4]   f32)
;     0x198 u64 state_va       ([+0]=start_pos, [+16]=B)
;     0x1a0 u64 rope_cos_va    ([max_seq, 32] f32)
;     0x1a8 u64 rope_sin_va    ([max_seq, 32] f32)
;     0x1b0 u32 kv_start_imm   (0 for full causal attention; <= start_pos)
; ============================================================================
align 256
k_attn_gate_256_fa2_q8_32_sm70:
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

.q8_p1_lp:
    S_ISETP_U32_R       CMP_LT, P0, R73, R54, CTRL_YLD(13)
    S_BRA               .q8_p1_zero, PRED_NP0, CTRL_ALU(5)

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
    FA2Q8_WARP_SUM_F32  R0, R1
    S_FMUL_I            R0, R0, FA2Q8_F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R0, R0, FA2Q8_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)
    S_FMUL_I            R0, R0, FA2Q8_F32_INV_SQRT256, CTRL_WAIT(1, 6)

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
    S_BRA               .q8_p1_store, PRED_PT, CTRL_ALU(5)

.q8_p1_zero:
    %assign _k 0
    %rep 8
        S_MOV_I         (56+_k), 0, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep

.q8_p1_store:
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
    S_BRA               .q8_p1_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Phase 2: Zero O[0..63] (R56..R119), init m/l, precompute SMEM & Q8 ptrs
    ; ========================================================================
    %assign _oi 56
    %rep 64
        S_MOV_I         _oi, FA2Q8_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    S_MOV_R             R19, R50, CTRL_ALU(1)               ; save start_pos
    S_MOV_I             R50, FA2Q8_F32_NEG_1E20, CTRL_ALU(1) ; m0
    S_MOV_I             R51, FA2Q8_F32_NEG_1E20, CTRL_ALU(1) ; m2
    S_MOV_I             R52, FA2Q8_F32_ZERO,     CTRL_ALU(1) ; l0
    S_MOV_I             R53, FA2Q8_F32_ZERO,     CTRL_ALU(1) ; l2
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

    ; Persistent R23 = kh * 4 (0 if h < 6 else 4); Q8 byte offset = r_k0*512 + kh*256 + (tid&7)*8
    S_ISETP_U32_I       CMP_GE, P0, R22, 6, CTRL_ALU(1)
    S_MOV_I             R13, 256, CTRL_ALU(1)
    S_MOV_I             R23, 4,   CTRL_YLD(12)
    S_SEL_R             R13, R13, RZ, P0, CTRL_ALU(1)       ; kh * 256
    S_SEL_R             R23, R23, RZ, P0, CTRL_ALU(6)       ; kh * 4 (persistent R23!)
    S_IMAD_I            R14, R37, 512, R13, CTRL_ALU(6)
    S_IMAD_I            R14, R12, 8,   R14, CTRL_ALU(6)     ; thread row/lane byte offset (<= 7992)

    S_MOV_C0            R38, 0x178, CTRL_ALU(1)             ; kv_k_q8_va
    S_MOV_C0            R39, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x188, CTRL_ALU(1)             ; kv_v_q8_va
    S_MOV_C0            R41, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R14, 1,   R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R14, 1,   R40, CTRL_ALU(6)
    ; 64-bit advance by bc_start * 512 (no-op when kv_start_imm == 0!)
    S_IMAD_WIDE_U32_I   R38, R24, 512, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R24, 512, R40, CTRL_ALU(6)

    ; Empty-range guard if kv_start_imm > max_kv_cta: set l0=l2=1.0f so epilogue stores exact 0.0h
    S_ISETP_U32_R       CMP_GT, P0, R24, R25, CTRL_YLD(13)
    S_MOV_I             R52, FA2Q8_F32_ONE, CTRL_ALU(1), PRED_P0
    S_MOV_I             R53, FA2Q8_F32_ONE, CTRL_ALU(6), PRED_P0
    S_BRA               .q8_epilogue, PRED_P0, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 3: Main Causal Q8_0_64 KV Loop (bc_start = kv_start, +32, <= max_kv_cta)
    ;   Entire loop body kept strictly < 768 slots (12 KiB GV100 L0I$ cliff!)
    ; ========================================================================
.q8_kv_lp:
    ; --- 3a. Load & unpack K[32, 256] Q8_0_64 -> smem_K (0x4000..0x7FFF, 2 halves) ---
    S_MOV_R             R42, R38, CTRL_ALU(1)
    S_MOV_R             R43, R39, CTRL_ALU(1)
    S_IADD3_R           R16, R24, R37, RZ, CTRL_ALU(1)      ; k_pos0 = bc_start + r_k0
    S_MOV_R             R17, R30, CTRL_ALU(1)               ; k_sts_cur = k_sts_addr
    S_MOV_I             R123, 0,  CTRL_ALU(6)               ; half_idx = 0

.q8_k_hlp:
    FA2Q8_LOAD_UNPACK_HALF 0, 0x180

    S_ISETP_U32_I       CMP_NE, P1, R123, 0, CTRL_YLD(13)
    S_BRA               .q8_k_done, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R123, 1, CTRL_ALU(1)
    S_MOV_I             R18,  1, CTRL_ALU(1)
    S_IADD3_I           R16, R16, 16,   RZ, CTRL_ALU(1)
    S_IADD3_I           R17, R17, 8192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R18, 8192, R42, CTRL_ALU(6)    ; +16 rows * 512 B (64-bit)
    S_BRA               .q8_k_hlp, PRED_PT, CTRL_ALU(5)

.q8_k_done:
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- 3b. S[8, 32] = Q[8, 256] @ K[32, 256]^T (4 groups x 8 k8-steps) ---
    %assign _si 42
    %rep 8
        S_MOV_I         _si, FA2Q8_F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep
    S_MOV_R             R16, R28, CTRL_ALU(1)               ; q_cur
    S_MOV_R             R17, R29, CTRL_ALU(1)               ; k_cur
    S_MOV_I             R18, 4,   CTRL_ALU(6)               ; grp_cnt = 4

.q8_qkt_grp:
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
            FA2Q8_HMMA_RC4  42, 0, 4, CTRL_WAIT(1, 2), CTRL_ALU(2)
            %if _c < 6
                FA2Q8_HMMA_RC4 42, 2, 6, CTRL_ALU(2),  CTRL_RD(2, 2)
            %else
                FA2Q8_HMMA_RC4 42, 2, 6, CTRL_ALU(2),  CTRL_ALU(2)
            %endif
        %else
            %if _c < 7
                S_LOP3_I    R120, R16, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R121, R17, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                S_LDS_128   R0,  R120, 0, CTRL_WR_WAIT(0, 4, 1)
                S_LDS_128   R4,  R121, 0, CTRL_WR(0, 2)
            %endif
            FA2Q8_HMMA_RC4  42, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
            %if _c < 7
                FA2Q8_HMMA_RC4 42, 10, 14, CTRL_ALU(2), CTRL_RD(3, 2)
            %else
                FA2Q8_HMMA_RC4 42, 10, 14, CTRL_ALU(2), CTRL_WR(3, 2)
            %endif
        %endif
        %assign _c (_c + 1)
    %endrep

    S_IADD3_I           R16, R16, 128, RZ, CTRL_WAIT(8, 1)
    S_IADD3_I           R17, R17, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R18, -1,  RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .q8_qkt_grp, PRED_P0, CTRL_ALU(5)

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
    S_MOV_I             R10, FA2Q8_F32_NEG_1E20, CTRL_ALU(6)

    FA2Q8_MASK4         R26, R42, R43, R46, R47
    FA2Q8_MASK4         R27, R44, R45, R48, R49

    FA2Q8_SOFTMAX_ROW   R42, R43, R46, R47, R50, R52, 0
    FA2Q8_SOFTMAX_ROW   R44, R45, R48, R49, R51, R53, 2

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

.q8_v_hlp:
    FA2Q8_LOAD_UNPACK_HALF 1, 0x190
    S_BAR_SYNC          CTRL_ALU(6)

    S_MOV_R             R120, R33, CTRL_ALU(1)              ; v_lds_even
    S_MOV_R             R121, R34, CTRL_ALU(1)              ; v_lds_odd
    S_SHL_I             R122, R123, 2, CTRL_ALU(1)          ; k4p = 0 (half 0) or 4 (half 1)
    S_MOV_I             R19,  4,   CTRL_ALU(6)              ; 4 k4-steps = 16 KV rows

.q8_pv_k4_lp:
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

    FA2Q8_HMMA_RR4      56,  0, 2,  CTRL_WAIT(1, 2), CTRL_ALU(2)
    FA2Q8_HMMA_RR4      64,  0, 4,  CTRL_ALU(2),     CTRL_ALU(2)
    FA2Q8_HMMA_RR4      72,  0, 6,  CTRL_ALU(2),     CTRL_ALU(2)
    FA2Q8_HMMA_RR4      80,  0, 8,  CTRL_ALU(2),     CTRL_ALU(2)

    FA2Q8_HMMA_RR4      88,  0, 10, CTRL_WAIT(2, 2), CTRL_ALU(2)
    FA2Q8_HMMA_RR4      96,  0, 12, CTRL_ALU(2),     CTRL_ALU(2)
    FA2Q8_HMMA_RR4      104, 0, 14, CTRL_ALU(2),     CTRL_ALU(2)
    FA2Q8_HMMA_RR4      112, 0, 16, CTRL_ALU(2),     CTRL_RD(2, 2)

    S_IADD3_I           R120, R120, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R121, R121, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R122, R122, 1,    RZ, CTRL_ALU(1)
    S_IADD3_I           R19,  R19,  -1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R19, 0, CTRL_YLD(13)
    S_BRA               .q8_pv_k4_lp, PRED_P0, CTRL_ALU(5)

    S_NOP               CTRL_WAIT(4, 1)                     ; drain final HMMA rd_bar 2

    ; CTA-uniform check for half 1 (skip if already did half 1 OR bc_start + 16 > max_kv_cta)
    S_ISETP_U32_I       CMP_NE, P1, R123, 0, CTRL_ALU(1)
    S_IADD3_I           R18, R24, 16, RZ, CTRL_YLD(12)
    S_BRA               .q8_skip_h1, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P2, R18, R25, CTRL_YLD(13)
    S_BRA               .q8_skip_h1, PRED_P2, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_I             R123, 1, CTRL_ALU(1)
    S_MOV_I             R19,  1, CTRL_ALU(1)
    S_IADD3_R           R16, R18, R37, RZ, CTRL_ALU(6)      ; k_pos1 = bc_start + 16 + r_k0
    S_IMAD_WIDE_U32_I   R42, R19, 8192, R42, CTRL_ALU(6)    ; +16 rows * 512 B (64-bit)
    S_BRA               .q8_v_hlp, PRED_PT, CTRL_ALU(5)

.q8_skip_h1:
    ; --- 3g. Advance bc_start += 32, kv_k/v_q8_ptr += 16384 (32 * 512 B, 64-bit) ---
    S_MOV_I             R18, 1, CTRL_ALU(1)
    S_IADD3_I           R24, R24, 32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R18, 16384, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R18, 16384, R40, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, R24, R25, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .q8_kv_lp, PRED_P4, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 4: Epilogue (O / l * sigmoid(gate) -> FP16 out_f16)
    ; ========================================================================
.q8_epilogue:
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    S_MUFU              MUFU_RCP, R52, R52, CTRL_WR(0, 1)   ; inv_l0
    S_MUFU              MUFU_RCP, R53, R53, CTRL_WR(1, 1)   ; inv_l2

    S_MOV_C0            R14, 0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x168, CTRL_ALU(1)             ; qg_f32_va
    S_MOV_C0            R17, 0x16c, CTRL_ALU(1)

    S_SHF_R_U32_I       R0, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R1, R20, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R19, R0, 8, R1, CTRL_WAIT(3, 6)     ; d_base = qp*8 + (lane & 2)

    FA2Q8_EP_ROW        q8ep0, 0, 0, R52
    FA2Q8_EP_ROW        q8ep2, 2, 2, R53

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
