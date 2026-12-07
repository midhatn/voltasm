; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_df2_swa_hmma_sm70.asm - GQA-4 Cooperative HMMA.884 DFlash2 SWA Ring
;                                 FlashDecoding Attention (Volta SM70 / GV100)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
; Uniform 0x11 carveout (64 KiB SMEM / 64 KiB L1) compatible.
;
; Why this replaces scalar k_df2_swa_attn_b8_splitk_sm70 (4x KV traffic cut):
;   DFlash2 draft (TP=2) has NQ_local=16, NKV_local=4 (4:1 GQA), D=128, B<=8.
;   Scalar split-K launched grid=(16, 16, 1) (1 Q head/CTA), reloading every
;   FP16 KV entry 4x and unpacking token-by-token via HADD2.F32 + 5x SHFL.
;   This kernel maps 1 KV head per CTA: Br = 4 GQA heads x 8 tokens = 32,
;   Bc = 32, D = 128, 1x cooperative LDG.E.EF.128.SYS KV load into proven
;   0-bank-conflict (max_way=1) XOR-swizzled SMEM, HMMA.884.F32.F32 for both
;   QK^T and PV, O_f32 strictly in registers (R0..R31), V loads overlapped
;   across QK^T + online softmax + P pack, deferred l_row warp reduction
;   (0 SHFL for l inside the KV loop), and VOTE.ANY O-rescale skip when
;   corr == 1.0f across a warp's row group.
;
; Exports (2 kernels, DF2SWAH_ prefix -> zero macro collisions):
;   1. k_df2_swa_attn_b8_hmma_sm70
;        grid  = (4, split_k, 1)    [default split_k=16 -> 64 CTAs, 100% drop-in
;                                    with stock k_df2_swa_attn_b8_splitk_red_sm70;
;                                    split_k=20..60 -> 80..240 CTAs w/ hmma_red]
;        block = 128 (4 warps: warp w owns GQA head kh*4+w, all B<=8 tokens)
;        regs  = 96  (MaxR <= R93, +2 hidden = 96 -> 5 CTAs/SM reg capacity)
;        smem  = 0x4800 (18.0 KiB -> 3 CTAs/SM = 240 CTAs/wave @ 0x11 64 KiB!)
;          0x0000..0x1FFF (8 KiB): smem_Q [4, 8, 128] FP16 (XOR-swizzled)
;          0x2000..0x3FFF (8 KiB): smem_KV[32, 128]   FP16 (K & V XOR-swizzled)
;          0x4000..0x47FF (2 KiB): smem_P [4, 8, 32]  FP16 (XOR-swizzled)
;
;   2. k_df2_swa_attn_b8_hmma_red_sm70
;        grid  = (16, B, 1)         [B in 1..8]
;        block = 32 (1 warp)
;        regs  = 48 (MaxR <= R43)
;        smem  = 0x400
;        Generalized split-K / ring_cap / Far-KV log-sum-exp reducer + fused
;        Q8_1_F32 quantizer (superset of k_df2_swa_attn_b8_splitk_red_sm70).
; ============================================================================

%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_INV_SQRT128
%define F32_INV_SQRT128         0x3db504f3
%endif
%ifndef F32_LOG2E
%define F32_LOG2E               0x3fb8aa3b
%endif
%ifndef F32_NEG_INF
%define F32_NEG_INF             0xff800000
%endif
%ifndef F32_NEG_BIG
%define F32_NEG_BIG             0xf1800000
%endif
%ifndef F32_NEG_150
%define F32_NEG_150             0xc3160000
%endif

%define DF2SWAH_F32_127         0x42fe0000  ; +127.0f
%define DF2SWAH_F32_NEG_127     0xc2fe0000  ; -127.0f
%define DF2SWAH_F32_INV_127     0x3c010204  ; 1.0f / 127.0f
%define DF2SWAH_F32_MIN_AMAX    0x0da24260  ; 1.0e-30f zero-row guard

global k_df2_swa_attn_b8_hmma_sm70
global k_df2_swa_attn_b8_hmma_red_sm70

; ============================================================================
; Local helper macros (DF2SWAH_ prefix -> zero macro collisions)
; ============================================================================

; 4-step Volta HMMA.884.F32.F32.RC on 8x32 warp tile (A.ROW x B.COL)
%macro DF2SWAH_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; 4-step Volta HMMA.884.F32.F32.RR on 8x32 warp tile (A.ROW x B.ROW)
%macro DF2SWAH_HMMA_RR4 5
    S_HMMA_884_F32_RR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Unsigned 32-bit restoring shift-subtract division: num / den -> quot, rem
; Requires den >= 1, den < 2^31. Clobbers num, quot, rem, cnt, tmp, P6.
; args: label_id, num, den, quot, rem, cnt, tmp
%macro DF2SWAH_UDIVMOD 7
    S_MOV_I             %4, 0, CTRL_ALU(1)
    S_MOV_I             %5, 0, CTRL_ALU(1)
    S_MOV_I             %6, 32, CTRL_ALU(6)
.udm_%1:
    S_SHF_R_U32_I       %7, %2, 31, CTRL_ALU(1)
    S_SHL_I             %2, %2, 1,  CTRL_ALU(1)
    S_SHL_I             %5, %5, 1,  CTRL_ALU(6)
    S_LOP3_R            %5, %5, %7, LOP3_OR, CTRL_ALU(6)
    S_SHL_I             %4, %4, 1,  CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P6, %5, %3, CTRL_YLD(13)
    S_ISUB_R            %5, %5, %3, CTRL_ALU(1), PRED_P6
    S_IADD3_I           %4, %4, 1, RZ, CTRL_ALU(1), PRED_P6
    S_IADD3_I           %6, %6, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P6, %6, 0, CTRL_YLD(13)
    S_BRA               .udm_%1, PRED_P6, CTRL_ALU(5)
%endmacro

; One cooperative K+V load pass (8 rows across 128 threads, 1x LDG.E.128.EF each)
; Expects:
;   R32 = kh*128 + c16*8 (FP16 elem offset inside [4, 128] ring row)
;   R33 = row_local (tid >> 4, 0..7)
;   R35 = kh*512*256 + c16*16 (byte offset inside [4, 512, 128] Far-KV buf)
;   R36:R37 = kv_ring_k_va, R38:R39 = kv_ring_v_va
;   R80 = p_tile, R81 = p_end, R82 = slot_tile, R83 = W, R85 = p_far_end, R86 = s
; Outputs:
;   dst_k[0..3] <- K row (wr_bar=0, rd_bar=4)
;   dst_v[0..3] <- V row (wr_bar=5, rd_bar=4) [stays in-flight across QK^T!]
; Uses scratch R60:R61 (addr_k), R62:R63 (addr_v), R34 (slot/far tmp), P1, P2, P3.
; args: pass_idx(0..3), dst_k, dst_v, wait_bar4(0 or 16)
%macro DF2SWAH_LOAD_KV_PASS 4
    %assign _row_add ((%1) * 8)
    %if _row_add == 0
        S_IADD3_R       R34, R80, R33, RZ, CTRL_WAIT(%4, 6)
    %else
        S_IADD3_I       R34, R33, _row_add, RZ, CTRL_WAIT(%4, 6)
        S_IADD3_R       R34, R80, R34, RZ, CTRL_ALU(6)
    %endif
    ; Zero-init dst_k & dst_v before predicated LDG -> 0 NaN/Uninit on OOB rows!
    S_MOV_I             (%2+0), 0, CTRL_ALU(1)
    S_MOV_I             (%2+1), 0, CTRL_ALU(1)
    S_MOV_I             (%2+2), 0, CTRL_ALU(1)
    S_MOV_I             (%2+3), 0, CTRL_ALU(1)
    S_MOV_I             (%3+0), 0, CTRL_ALU(1)
    S_MOV_I             (%3+1), 0, CTRL_ALU(1)
    S_MOV_I             (%3+2), 0, CTRL_ALU(1)
    S_MOV_I             (%3+3), 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R34, R81, CTRL_ALU(1)   ; P1 = (tok < p_end)
    S_ISETP_U32_R       CMP_LT, P2, R34, R85, CTRL_YLD(13)  ; P2 = (tok < p_far_end)
    S_BRA               .lkv_far_%1, PRED_P2, CTRL_ALU(5)

    ; Ring path: slot = (slot_tile + row_local + pass*8) % W (exact for all W >= 1)
    %if _row_add == 0
        S_IADD3_R       R34, R82, R33, RZ, CTRL_ALU(6)
    %else
        S_IADD3_I       R34, R33, _row_add, RZ, CTRL_ALU(6)
        S_IADD3_R       R34, R82, R34, RZ, CTRL_ALU(6)
    %endif
.lkv_wrap_%1:
    S_ISETP_U32_R       CMP_GE, P3, R34, R83, CTRL_YLD(13)
    S_ISUB_R            R34, R34, R83, CTRL_ALU(6), PRED_P3
    S_BRA               .lkv_wrap_%1, PRED_P3, CTRL_ALU(5)

    S_IMAD_I            R34, R34, 512, R32, CTRL_ALU(6)     ; slot*4*128 + kh*128 + c16*8
    S_IMAD_WIDE_U32_I   R60, R34, 2, R36, CTRL_ALU(1)       ; &K_ring
    S_IMAD_WIDE_U32_I   R62, R34, 2, R38, CTRL_ALU(6)       ; &V_ring
    S_BRA               .lkv_issue_%1, PRED_PT, CTRL_ALU(5)

.lkv_far_%1:
    ; Far-KV path: ws_far_{k,v}16[kh, tok - (s - W), c16*8]
    S_ISUB_R            R60, R86, R83, CTRL_ALU(6)          ; far_lo = s - W
    S_ISUB_R            R34, R34, R60, CTRL_ALU(6)          ; far_idx = tok - far_lo
    S_IMAD_I            R34, R34, 256, R35, CTRL_ALU(1)     ; + kh*512*256 + c16*16
    S_MOV_C0            R60, 0x1a0, CTRL_ALU(1)             ; ws_far_k16_va
    S_MOV_C0            R61, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R62, 0x1a8, CTRL_ALU(1)             ; ws_far_v16_va
    S_MOV_C0            R63, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R34, 1, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R34, 1, R62, CTRL_ALU(6)

.lkv_issue_%1:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_LDG_E_128_EF      %2, R60, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1), PRED_P1
    S_LDG_E_128_EF      %3, R62, 0, CTRL_WR_RD_WAIT(5, 4, 0, 2), PRED_P1
%endmacro

; Context SWA + Far-KV + split-end mask for 1 column offset (both rows i0 & i1)
; Expects: R50=col0, R51=-inf, R52=pos_q0, R53=pos_q1, R80=p_tile, R81=p_end, R83=W, R85=p_far_end
; args: col_off, s_reg_i0, s_reg_i1
%macro DF2SWAH_MASK_CTX_COL 3
    %if (%1) == 0
        S_IADD3_R       R54, R80, R50, RZ, CTRL_ALU(6)
    %else
        S_IADD3_I       R54, R50, (%1), RZ, CTRL_ALU(6)
        S_IADD3_R       R54, R80, R54, RZ, CTRL_ALU(6)
    %endif
    S_ISUB_R            R55, R52, R54, CTRL_ALU(1)          ; pos_q0 - pk
    S_ISUB_R            R56, R53, R54, CTRL_ALU(6)          ; pos_q1 - pk
    S_ISETP_U32_R       CMP_GE, P0, R54, R81, CTRL_ALU(1)   ; OOB split end
    S_ISETP_U32_R       CMP_LT, P1, R54, R85, CTRL_ALU(1)   ; Far-KV always visible
    S_ISETP_U32_R       CMP_GE, P2, R55, R83, CTRL_ALU(1)   ; SWA expired (i0)
    S_ISETP_U32_R       CMP_GE, P3, R56, R83, CTRL_YLD(13)  ; SWA expired (i1)
    S_FSEL_R            %2, R51, %2, P2, CTRL_ALU(1), PRED_NP1
    S_FSEL_R            %3, R51, %3, P3, CTRL_ALU(6), PRED_NP1
    S_FSEL_R            %2, R51, %2, P0, CTRL_ALU(1)
    S_FSEL_R            %3, R51, %3, P0, CTRL_ALU(6)
%endmacro

; Online softmax for 1 warp row group (4 rows across 32 lanes, 8 lanes/row):
;   - 3-step SHFL.BFLY (2, 4, 8) row max
;   - VOTE.ANY O-rescale skip when m_new == m_old (corr == 1.0f) across all 32 lanes
;   - Deferred l_row warp reduction (accumulates per-lane partial l locally; 0 SHFL!)
; Clobbers R44..R50, P0, P1, bars 0..4 (NEVER touches bar 5 / R64..R79!).
; args: label_id, s0, s1, s2, s3, m_reg, l_reg, o_row_off(0 or 2)
%macro DF2SWAH_SOFTMAX_ROW 8
    S_FMAX_R            R44, %2, %3, CTRL_ALU(1)
    S_FMAX_R            R45, %4, %5, CTRL_ALU(6)
    S_FMAX_R            R44, R44, R45, CTRL_ALU(6)
    S_SHFL_BFLY         R45, R44, 2, CTRL_WR(0, 2)
    S_FMAX_R            R44, R44, R45, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R45, R44, 4, CTRL_WR(0, 2)
    S_FMAX_R            R44, R44, R45, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R45, R44, 8, CTRL_WR(0, 2)
    S_FMAX_R            R44, R44, R45, CTRL_WAIT(1, 6)      ; m_tile
    S_FMAX_R            R44, R44, %6, CTRL_ALU(6)           ; m_new

    ; VOTE.ANY O-rescale skip: if m_new == m_old for all 32 lanes -> corr == 1.0f!
    S_FSETP_R           CMP_GT, P1, R44, %6, CTRL_YLD(13)
    S_VOTE_ANY          R45, P0, P1, CTRL_YLD(13)
    S_MOV_I             R47, F32_NEG_150, CTRL_ALU(1)
    S_BRA               .sm_skip_%1, PRED_NP0, CTRL_ALU(5)

    S_FSUB_R            R46, %6, R44, CTRL_ALU(4)           ; m_old - m_new (<= 0)
    S_FMUL_I            R46, R46, F32_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R46, R46, R47, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R46, R46, CTRL_WR(0, 4)   ; corr (bar 0)
    S_MOV_R             %6, R44, CTRL_WAIT(1, 1)            ; m = m_new
    S_FMUL_R            %7, %7, R46, CTRL_ALU(1)            ; l_local *= corr
    %assign _dp 0
    %rep 4
        %assign _ob (_dp * 8 + (%8))
        S_FMUL_R        (_ob+0), (_ob+0), R46, CTRL_ALU(1)
        S_FMUL_R        (_ob+1), (_ob+1), R46, CTRL_ALU(1)
        S_FMUL_R        (_ob+4), (_ob+4), R46, CTRL_ALU(1)
        S_FMUL_R        (_ob+5), (_ob+5), R46, CTRL_ALU(1)
        %assign _dp (_dp + 1)
    %endrep

.sm_skip_%1:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FSUB_R            %2, %2, R44, CTRL_ALU(1)
    S_FSUB_R            %3, %3, R44, CTRL_ALU(1)
    S_FSUB_R            %4, %4, R44, CTRL_ALU(1)
    S_FSUB_R            %5, %5, R44, CTRL_ALU(4)
    S_FMUL_I            %2, %2, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %5, %5, F32_LOG2E, CTRL_ALU(4)
    S_FMAX_R            %2, %2, R47, CTRL_ALU(1)
    S_FMAX_R            %3, %3, R47, CTRL_ALU(1)
    S_FMAX_R            %4, %4, R47, CTRL_ALU(1)
    S_FMAX_R            %5, %5, R47, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, %2, %2, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, %3, %3, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, %5, %5, CTRL_WR(4, 2)
    ; Deferred l_row: accumulate 4-col partial sum locally (3 SHFLs hoisted to epilogue!)
    S_FADD_R            R48, %2, %3, CTRL_WAIT(6, 1)
    S_FADD_R            R49, %4, %5, CTRL_WAIT(24, 4)
    S_FADD_R            R48, R48, R49, CTRL_ALU(4)
    S_FADD_R            %7, %7, R48, CTRL_ALU(4)
%endmacro

; Prefetch 1 k4 slice of P[8, 4] and V[4, 128] (5x LDS.64, 0 bank conflicts!)
; args: k4(0..7), p_dst, v_dst, sp_reg, wr_bar, wait_mask
%macro DF2SWAH_PV_PREFETCH 6
    %assign _v_imm ((%1) * 0x200)
    %assign _p_xor ((%1) * 8)
    %if (%6) == 0
        S_LOP3_I        %4, R91, _p_xor, LOP3_XOR, CTRL_ALU(6)
    %else
        S_LOP3_I        %4, R91, _p_xor, LOP3_XOR, CTRL_WAIT(%6, 6)
    %endif
    S_LDS_64            %2,     %4,  0,      CTRL_WR(%5, 1)
    S_LDS_64            (%3+0), R89, _v_imm, CTRL_WR(%5, 1)
    S_LDS_64            (%3+2), R32, _v_imm, CTRL_WR(%5, 1)
    S_LDS_64            (%3+4), R33, _v_imm, CTRL_WR(%5, 1)
    S_LDS_64            (%3+6), R34, _v_imm, CTRL_WR(%5, 2)
%endmacro

; Quantize 4 FP32 regs (%1..%4) with inv_d (%5) -> 1 packed int8x4 u32 (%6)
; Clobbers %1..%4 and scratch %7..%10; uses XU bars 0..3 (must be drained!).
%macro DF2SWAH_QUANT4_S8 10
    S_FMUL_R            %1, %1, %5, CTRL_ALU(1)
    S_FMUL_R            %2, %2, %5, CTRL_ALU(1)
    S_FMUL_R            %3, %3, %5, CTRL_ALU(1)
    S_FMUL_R            %4, %4, %5, CTRL_ALU(4)
    S_MOV_I             %7, DF2SWAH_F32_NEG_127, CTRL_ALU(1)
    S_MOV_I             %8, DF2SWAH_F32_127,     CTRL_ALU(6)
    S_FMAX_R            %1, %1, %7, CTRL_ALU(1)
    S_FMAX_R            %2, %2, %7, CTRL_ALU(1)
    S_FMAX_R            %3, %3, %7, CTRL_ALU(1)
    S_FMAX_R            %4, %4, %7, CTRL_ALU(4)
    S_FMIN_R            %1, %1, %8, CTRL_ALU(1)
    S_FMIN_R            %2, %2, %8, CTRL_ALU(1)
    S_FMIN_R            %3, %3, %8, CTRL_ALU(1)
    S_FMIN_R            %4, %4, %8, CTRL_ALU(4)
    S_F2I_S32_RN        %7,  %1, CTRL_WR(0, 1)
    S_F2I_S32_RN        %8,  %2, CTRL_WR(1, 1)
    S_F2I_S32_RN        %9,  %3, CTRL_WR(2, 1)
    S_F2I_S32_RN        %10, %4, CTRL_WR(3, 4)
    S_PRMT_I            %7, %7, 0x0040, %8,  CTRL_WAIT(3, 1)
    S_PRMT_I            %9, %9, 0x0040, %10, CTRL_WAIT(12, 6)
    S_PRMT_I            %6, %7, 0x5410, %9,  CTRL_ALU(6)
%endmacro

; ============================================================================
; 1. k_df2_swa_attn_b8_hmma_sm70
;    grid = (4, split_k, 1), block = 128 (4 warps), regs = 96, smem = 0x4800
;    cbuf0 ABI (100% drop-in compatible with k_df2_swa_attn_b8_splitk_sm70):
;      c0[0x160] u64 sk_buf_va       O_part[16, 8, split_k, 128] f32
;                                    + ML_part @ +(split_k * 0x10000) [0x100000 when split_k=16]
;      c0[0x168] u64 q_blk_f32_va    [8, 2048] f32 post-norm post-RoPE block Q
;      c0[0x170] u64 kv_ring_k_va    [ring_cap, 4, 128] f16 circular ring K
;      c0[0x178] u64 kv_ring_v_va    [ring_cap, 4, 128] f16 circular ring V
;      c0[0x180] u64 k_blk_f16_va    [8, 4, 128] f16 ephemeral block K
;      c0[0x188] u64 v_blk_f16_va    [8, 4, 128] f16 ephemeral block V
;      c0[0x190] u64 state_va        ([+44]=df2_ctx_len s; 0 -> c0[0x198]=s_imm)
;      c0[0x198] u32 s_imm
;      c0[0x19c] u32 b_imm           optional B in 1..8 (0 -> 8; clamped <= 8)
;      c0[0x1a0] u64 ws_far_k16_va   [4, 512, 128] f16 (0 = disabled, exact SWA)
;      c0[0x1a8] u64 ws_far_v16_va   [4, 512, 128] f16
;      c0[0x1b0] u64 ws_far_nfar_va  [4] u32 chunk counts 0..32 per local kh
;      c0[0x1b8] u32 ring_cap        optional W >= 1 (0 -> 2048; pow2 or arbitrary!)
;      c0[0x1bc] u32 split_k         optional split_k >= 1 (0 -> 16, stock reducer ABI)
;      c0[0x1c0] u32 flags           optional bit 0: is_causal (0=bidir block, 1=causal j<=i)
; ============================================================================
align 256
k_df2_swa_attn_b8_hmma_sm70:
    S_S2R               R64, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R65, SR_CTAID_X, CTRL_WR(1, 1)      ; kh  (0..3)
    S_S2R               R66, SR_CTAID_Y, CTRL_WR(2, 1)      ; sk  (0..split_k-1)
    S_S2R               R67, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    ; Read s = state_va ? state[+44] : s_imm
    S_MOV_C0            R44, 0x190, CTRL_ALU(1)
    S_MOV_C0            R45, 0x194, CTRL_ALU(1)
    S_MOV_C0            R86, 0x198, CTRL_ALU(1)             ; s_imm
    S_MOV_C0            R83, 0x1b8, CTRL_ALU(1)             ; ring_cap (0 -> 2048)
    S_MOV_C0            R68, 0x1bc, CTRL_ALU(1)             ; split_k  (0 -> 16)
    S_MOV_C0            R69, 0x19c, CTRL_ALU(1)             ; b_imm    (0 -> 8)
    S_MOV_C0            R70, 0x1c0, CTRL_ALU(6)             ; flags
    S_LOP3_R            R46, R44, R45, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R46, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R83, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R68, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R69, 0, CTRL_YLD(13)
    S_LDG_E             R86, R44, 44, CTRL_WR(4, 2), PRED_P0
    S_SEL_I             R83, R83, 2048, P1, CTRL_ALU(1)     ; W = ring_cap ? ring_cap : 2048
    S_SEL_I             R68, R68, 16,   P2, CTRL_ALU(1)     ; split_k = c0[0x1bc] ? : 16
    S_SEL_I             R69, R69, 8,    P3, CTRL_ALU(6)     ; B = b_imm ? b_imm : 8
    S_ISETP_U32_I       CMP_LE, P3, R69, 8, CTRL_ALU(6)
    S_SEL_I             R69, R69, 8,    P3, CTRL_ALU(1)     ; clamp B <= 8
    S_LOP3_I            R70, R70, 1, LOP3_AND, CTRL_ALU(1)  ; is_causal (0 or 1)

    ; Wait SR bars 0..3 + s bar 4 (mask 31)
    ; Optional Pre-RoPE Far-KV prefix splice:
    ;   active iff ws_far_k16_va != 0 && ws_far_nfar_va != 0 && s > W && n_far > 0
    S_MOV_I             R85, 0, CTRL_WAIT(31, 1)            ; p_far_end = 0 (off)
    S_MOV_C0            R44, 0x1a0, CTRL_ALU(1)             ; ws_far_k16_va
    S_MOV_C0            R45, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R46, 0x1b0, CTRL_ALU(1)             ; ws_far_nfar_va
    S_MOV_C0            R47, 0x1b4, CTRL_ALU(6)
    S_LOP3_R            R48, R44, R45, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R49, R46, R47, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R48, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R49, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P2, R86, R83, CTRL_YLD(13)  ; s <= W
    S_BRA               .df2swah_stock_win, PRED_P0, CTRL_ALU(5)
    S_BRA               .df2swah_stock_win, PRED_P1, CTRL_ALU(5)
    S_BRA               .df2swah_stock_win, PRED_P2, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R46, R65, 4, R46, CTRL_ALU(6)       ; &ws_far_nfar[kh]
    S_LDG_E             R48, R46, 0, CTRL_WR(4, 2)          ; n_far
    S_ISETP_U32_I       CMP_LE, P0, R48, 32, CTRL_WAIT(16, 6)
    S_SEL_I             R48, R48, 32, P0, CTRL_ALU(6)       ; clamp <= 32
    S_ISETP_U32_I       CMP_EQ, P0, R48, 0, CTRL_YLD(13)
    S_BRA               .df2swah_stock_win, PRED_P0, CTRL_ALU(5)

    ; Active Far-KV window: lo = s - W, n_ctx = W, p_far_end = lo + min(n_far*16, W)
    S_ISUB_R            R48, R48, RZ, CTRL_ALU(6)
    S_SHL_I             R48, R48, 4, CTRL_ALU(6)            ; n_far * 16
    S_IMIN_U32_R        R48, R48, R83, CTRL_ALU(6)          ; clamp <= W
    S_ISUB_R            R50, R86, R83, CTRL_ALU(6)          ; lo = s - W
    S_IADD3_R           R85, R50, R48, RZ, CTRL_ALU(1)      ; p_far_end
    S_MOV_R             R51, R83, CTRL_ALU(6)               ; n_ctx = W
    S_BRA               .df2swah_calc_chunk, PRED_PT, CTRL_ALU(5)

.df2swah_stock_win:
    ; lo = (s > W - 1) ? (s - (W - 1)) : 0; n_ctx = s - lo (0..W-1)
    S_IADD3_I           R48, R83, -1, RZ, CTRL_ALU(6)       ; W - 1
    S_ISUB_R            R50, R86, R48, CTRL_ALU(1)          ; s - (W - 1)
    S_ISETP_U32_R       CMP_GT, P0, R86, R48, CTRL_ALU(6)
    S_SEL_I             R50, R50, 0, P0, CTRL_ALU(6)        ; lo
    S_ISUB_R            R51, R86, R50, CTRL_ALU(6)          ; n_ctx

.df2swah_calc_chunk:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; chunk = max(16, ceil(n_ctx / split_k))
    ; Fast path when split_k == 16: (n_ctx + 15) >> 4
    S_ISETP_U32_I       CMP_NE, P0, R68, 16, CTRL_YLD(13)
    S_BRA               .df2swah_div_sk, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R52, R51, 15, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R52, R52, 4, CTRL_ALU(6)
    S_BRA               .df2swah_chunk_clamp, PRED_PT, CTRL_ALU(5)

.df2swah_div_sk:
    S_IADD3_R           R53, R51, R68, RZ, CTRL_ALU(6)
    S_IADD3_I           R53, R53, -1, RZ, CTRL_ALU(6)       ; n_ctx + split_k - 1
    DF2SWAH_UDIVMOD     sk, R53, R68, R52, R54, R55, R56

.df2swah_chunk_clamp:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R52, 16, CTRL_ALU(6)
    S_SEL_I             R52, R52, 16, P0, CTRL_ALU(6)       ; chunk >= 16

    ; p_start (R80) = lo + sk * chunk; p_end (R81) = min(s, p_start + chunk)
    ; (R66, R52, R50 all even -> copy R50 into odd R53 to avoid 3-same-parity ALU bank note!)
    S_MOV_R             R53, R50, CTRL_ALU(6)
    S_IMAD_R            R80, R66, R52, R53, CTRL_ALU(6)     ; p_tile = p_start
    S_IADD3_R           R81, R80, R52, RZ, CTRL_ALU(6)      ; p_start + chunk
    S_IMIN_U32_R        R81, R81, R86, CTRL_ALU(6)          ; p_end

    ; Fast CTA-wide exit for inactive splits: (sk != 0) && (p_start >= s)
    S_ISETP_U32_I       CMP_NE, P0, R66, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R80, R86, CTRL_YLD(13)
    S_BRA               .df2swah_go, PRED_NP0, CTRL_ALU(5)
    S_EXIT              PRED_P1, CTRL_ALU(4)

.df2swah_go:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; Zero-init O_w[8, 128] = R0..R31 and {m0, l0, m1, l1} = R40..R43
    %assign _oi 0
    %rep 32
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R40, F32_NEG_BIG, CTRL_ALU(1)       ; m0
    S_MOV_I             R41, F32_ZERO,    CTRL_ALU(1)       ; l0 (deferred partial)
    S_MOV_I             R42, F32_NEG_BIG, CTRL_ALU(1)       ; m1
    S_MOV_I             R43, F32_ZERO,    CTRL_ALU(1)       ; l1 (deferred partial)

    ; Compute initial slot_tile (R82) = p_start % W (fast mask when W is power-of-2)
    S_IADD3_I           R52, R83, -1, RZ, CTRL_ALU(6)       ; W - 1
    S_LOP3_R            R53, R83, R52, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R53, 0, CTRL_YLD(13)
    S_BRA               .df2swah_mod_w, PRED_P0, CTRL_ALU(5)
    S_LOP3_R            R82, R80, R52, LOP3_AND, CTRL_ALU(6)
    S_BRA               .df2swah_mod_done, PRED_PT, CTRL_ALU(5)

.df2swah_mod_w:
    S_MOV_R             R53, R80, CTRL_ALU(6)
    DF2SWAH_UDIVMOD     rw, R53, R83, R54, R82, R55, R56

.df2swah_mod_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; Pack meta into R84:
    ;   bits 0..6  = tid (0..127)
    ;   bits 7..8  = kh  (0..3)
    ;   bits 9..12 = B   (1..8)
    ;   bit  13    = is_causal (0..1)
    ;   bit  14    = in_blk (initially 0)
    S_SHL_I             R52, R65, 7, CTRL_ALU(1)
    S_SHL_I             R53, R69, 9, CTRL_ALU(1)
    S_SHL_I             R54, R70, 13, CTRL_ALU(6)
    S_LOP3_R            R84, R64, R52, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R84, R84, R53, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R84, R84, R54, LOP3_OR, CTRL_ALU(1)

    ; --- Precompute XOR-swizzled SMEM bases (R87..R93, all proven max_way=1!) ---
    ; w = tid >> 5 (R71), qp = (lane >> 2) & 3 (R72), t = (lane & 3) + (lane >> 4)*4 (R73)
    S_SHF_R_U32_I       R71, R64, 5, CTRL_ALU(1)            ; w (0..3)
    S_SHF_R_U32_I       R72, R67, 2, CTRL_ALU(1)
    S_LOP3_I            R73, R67, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R74, R67, 4, CTRL_ALU(6)            ; lane >> 4 (0..1)
    S_LOP3_I            R72, R72, 3, LOP3_AND, CTRL_ALU(1)  ; qp (0..3)
    S_IMAD_I            R73, R74, 4, R73, CTRL_ALU(6)       ; t (0..7)

    ; R87 = s_q0 = w*0x800 + t*128 + t*16 = w*0x800 + t*144
    S_IMAD_I            R87, R71, 0x800, RZ, CTRL_ALU(6)
    S_IMAD_I            R87, R73, 144, R87, CTRL_ALU(1)

    ; R88 = s_k0 = 0x2000 + (qp*8 + t)*128 + ((lane&7) ^ ((lane>>4)*4))*16
    S_IMAD_I            R52, R72, 8, R73, CTRL_ALU(1)       ; row_k (0..31)
    S_LOP3_I            R53, R67, 7, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R54, R74, 2, CTRL_ALU(6)
    S_LOP3_R            R53, R53, R54, LOP3_XOR, CTRL_ALU(1) ; swz_k
    S_IMAD_I            R52, R52, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R88, R53, 16, R52, CTRL_ALU(6)
    S_IADD3_I           R88, R88, 0x2000, RZ, CTRL_ALU(1)

    ; R89 = s_v0 = 0x2000 + (lane&3)*128 + ((qp*2 + (lane>>4)) ^ swz_v0)*8
    ;       where swz_v0 = (lane&1) | ((lane&2) << 2)
    S_LOP3_I            R52, R67, 3, LOP3_AND, CTRL_ALU(1)  ; r = lane & 3
    S_LOP3_I            R53, R67, 1, LOP3_AND, CTRL_ALU(1)  ; r & 1
    S_LOP3_I            R54, R67, 2, LOP3_AND, CTRL_ALU(6)  ; r & 2
    S_SHL_I             R54, R54, 2, CTRL_ALU(1)            ; (r & 2) << 2
    S_IMAD_I            R55, R72, 2, R74, CTRL_ALU(6)       ; qp*2 + (lane>>4)
    S_LOP3_R            R53, R53, R54, LOP3_OR, CTRL_ALU(6) ; swz_v0
    S_LOP3_R            R55, R55, R53, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R52, R52, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R89, R55, 8, R52, CTRL_ALU(6)
    S_IADD3_I           R89, R89, 0x2000, RZ, CTRL_ALU(1)

    ; swz_p(m) = (m >> 2) | ((m & 3) << 1)
    ; R90 = s_p_st0 = 0x4000 + w*512 + m0*64 + ((qp*2) ^ swz_p(m0))*8 + ((lane>>1)&1)*4
    S_LOP3_I            R52, R67, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R52, R74, 4, R52, CTRL_ALU(6)       ; m0 = (lane&1) + (lane>>4)*4
    S_SHF_R_U32_I       R53, R52, 2, CTRL_ALU(1)            ; m0 >> 2
    S_LOP3_I            R54, R52, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R54, R54, 1, CTRL_ALU(1)
    S_SHL_I             R55, R72, 1, CTRL_ALU(6)            ; qp * 2
    S_LOP3_R            R53, R53, R54, LOP3_OR, CTRL_ALU(6) ; swz_p(m0)
    S_LOP3_R            R55, R55, R53, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R56, R67, 2, LOP3_AND, CTRL_ALU(6)  ; sub2 * 2
    S_SHL_I             R56, R56, 1, CTRL_ALU(1)            ; sub2 * 4
    S_IMAD_I            R90, R71, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            R90, R52, 64, R90, CTRL_ALU(6)
    S_IMAD_I            R90, R55, 8, R90, CTRL_ALU(6)
    S_IADD3_R           R90, R90, R56, RZ, CTRL_ALU(6)
    S_IADD3_I           R90, R90, 0x4000, RZ, CTRL_ALU(1)

    ; R91 = s_p_ld0 = 0x4000 + w*512 + t*64 + swz_p(t)*8
    S_SHF_R_U32_I       R53, R73, 2, CTRL_ALU(1)
    S_LOP3_I            R54, R73, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R54, R54, 1, CTRL_ALU(6)
    S_LOP3_R            R53, R53, R54, LOP3_OR, CTRL_ALU(6) ; swz_p(t)
    S_IMAD_I            R91, R71, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            R91, R73, 64, R91, CTRL_ALU(6)
    S_IMAD_I            R91, R53, 8, R91, CTRL_ALU(6)
    S_IADD3_I           R91, R91, 0x4000, RZ, CTRL_ALU(1)

    ; Cooperative loader bases: rl = tid>>4 (0..7), hi = (tid>>3)&1, c8 = tid&7
    S_SHF_R_U32_I       R52, R64, 4, CTRL_ALU(1)            ; rl
    S_SHF_R_U32_I       R53, R64, 3, CTRL_ALU(1)
    S_LOP3_I            R54, R64, 7, LOP3_AND, CTRL_ALU(6)  ; c8
    S_LOP3_I            R53, R53, 1, LOP3_AND, CTRL_ALU(6)  ; hi
    ; R92 = s_k_st_even = 0x2000 + hi*0x1000 + rl*128 + (c8 ^ rl)*16
    S_LOP3_R            R55, R54, R52, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R92, R53, 0x1000, RZ, CTRL_ALU(6)
    S_IMAD_I            R92, R52, 128, R92, CTRL_ALU(6)
    S_IMAD_I            R92, R55, 16, R92, CTRL_ALU(6)
    S_IADD3_I           R92, R92, 0x2000, RZ, CTRL_ALU(1)

    ; R93 = s_v_st_lo = 0x2000 + hi*0x1000 + rl*128 + ((c8*2) ^ swz_v)*8
    ;       where swz_v = ((rl&1) ^ hi) | ((rl&2) << 2)
    S_LOP3_I            R55, R52, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R56, R52, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R55, R55, R53, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R56, R56, 2, CTRL_ALU(1)
    S_SHL_I             R57, R54, 1, CTRL_ALU(6)            ; c8 * 2
    S_LOP3_R            R55, R55, R56, LOP3_OR, CTRL_ALU(6) ; swz_v
    S_LOP3_R            R57, R57, R55, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R93, R53, 0x1000, RZ, CTRL_ALU(6)
    S_IMAD_I            R93, R52, 128, R93, CTRL_ALU(6)
    S_IMAD_I            R93, R57, 8, R93, CTRL_ALU(6)
    S_IADD3_I           R93, R93, 0x2000, RZ, CTRL_ALU(1)

    ; --- Prologue Phase 1: Load Q[4, B<=8, 128] FP32 * inv_sqrt(128) -> FP16 smem_Q ---
    ; Warp w loads qh = kh*4 + w, 2 rows per iter (r_base = 0, 2, 4, 6; r_sub = lane>>4).
    ; Predicated on (row < B) -> ZERO OOB reads when caller maps only B rows!
    S_IMAD_I            R55, R65, 4, R71, CTRL_ALU(1)       ; qh = kh*4 + w
    S_LOP3_I            R56, R67, 15, LOP3_AND, CTRL_ALU(6) ; c16 = lane & 15
    S_IMAD_I            R57, R74, 2048, RZ, CTRL_ALU(6)     ; r_sub * 2048
    S_IMAD_I            R57, R55, 128, R57, CTRL_ALU(6)     ; + qh * 128
    S_IMAD_I            R57, R56, 8, R57, CTRL_ALU(6)       ; + c16 * 8
    S_MOV_C0            R60, 0x168, CTRL_ALU(1)             ; q_blk_f32_va
    S_MOV_C0            R61, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R57, 4, R60, CTRL_ALU(1)       ; &Q[r_sub, qh, c16*8]
    S_IMAD_I            R58, R71, 0x800, RZ, CTRL_ALU(6)
    S_IMAD_I            R58, R53, 0x400, R58, CTRL_ALU(1)   ; w*0x800 + hi*0x400
    S_MOV_I             R59, 0, CTRL_ALU(1)                 ; r_base = 0, 2, 4, 6
    S_MOV_I             R62, F32_INV_SQRT128, CTRL_ALU(1)
    S_MOV_I             R63, 1, CTRL_ALU(6)                 ; const 1

.df2swah_q_lp:
    S_IADD3_R           R55, R59, R74, RZ, CTRL_ALU(6)      ; row = r_base + r_sub
    S_MOV_I             R44, 0, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(1)
    S_MOV_I             R46, 0, CTRL_ALU(1)
    S_MOV_I             R47, 0, CTRL_ALU(1)
    S_MOV_I             R48, 0, CTRL_ALU(1)
    S_MOV_I             R49, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(1)
    S_MOV_I             R51, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R55, R69, CTRL_YLD(13)  ; row < B
    S_LDG_E_128         R44, R60, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R48, R60, 16, CTRL_WR(1, 2), PRED_P0

    ; Swizzled smem_Q addr = R58 + row*128 + (c8 ^ row)*16
    S_LOP3_R            R56, R54, R55, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R57, R55, 128, R58, CTRL_ALU(6)
    S_IMAD_I            R57, R56, 16, R57, CTRL_ALU(2)

    S_FMUL_R            R44, R44, R62, CTRL_WAIT(1, 1), PRED_P0
    S_FMUL_R            R45, R45, R62, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R46, R46, R62, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R47, R47, R62, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R48, R48, R62, CTRL_WAIT(2, 1), PRED_P0
    S_FMUL_R            R49, R49, R62, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R50, R50, R62, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R51, R51, R62, CTRL_ALU(4), PRED_P0

    S_F2F_F16_F32       R44, R44, CTRL_WR(0, 1), PRED_P0
    S_F2F_F16_F32       R45, R45, CTRL_WR(1, 1), PRED_P0
    S_F2F_F16_F32       R46, R46, CTRL_WR(2, 1), PRED_P0
    S_F2F_F16_F32       R47, R47, CTRL_WR(3, 4), PRED_P0
    S_PRMT_I            R44, R44, 0x5410, R45, CTRL_WAIT(3, 1), PRED_P0
    S_PRMT_I            R45, R46, 0x5410, R47, CTRL_WAIT(12, 1), PRED_P0

    S_F2F_F16_F32       R48, R48, CTRL_WR(0, 1), PRED_P0
    S_F2F_F16_F32       R49, R49, CTRL_WR(1, 1), PRED_P0
    S_F2F_F16_F32       R50, R50, CTRL_WR(2, 1), PRED_P0
    S_F2F_F16_F32       R51, R51, CTRL_WR(3, 4), PRED_P0
    S_PRMT_I            R46, R48, 0x5410, R49, CTRL_WAIT(3, 1), PRED_P0
    S_PRMT_I            R47, R50, 0x5410, R51, CTRL_WAIT(12, 6), PRED_P0

    S_STS_128           R57, 0, R44, CTRL_RD(4, 2)
    ; Advance Q pointer by 2 rows = 2 * 2048 * 4 = 16,384 B (bar 0,1 already waited!)
    S_IMAD_WIDE_U32_I   R60, R63, 16384, R60, CTRL_WAIT(16, 1)
    S_IADD3_I           R59, R59, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R59, 8, CTRL_YLD(13)
    S_BRA               .df2swah_q_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

; ============================================================================
; HOT KV TILE LOOP (Phase A: Ring/Far context; Phase B: sk==0 ephemeral block)
; Strictly < 768 slots (12 KiB GV100 L0I$ Law 5!)
; ============================================================================
.df2swah_ctx_lp:
    S_ISETP_U32_R       CMP_GE, P0, R80, R81, CTRL_YLD(13)  ; p_tile >= p_end?
    S_BRA               .df2swah_blk_chk, PRED_P0, CTRL_ALU(5)

    ; Setup cooperative loader temps in R32..R39 (S[0..7] dead here!)
    S_LOP3_I            R32, R84, 15, LOP3_AND, CTRL_ALU(1) ; c16 = tid & 15
    S_SHF_R_U32_I       R33, R84, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R84, 7, CTRL_ALU(6)
    S_LOP3_I            R33, R33, 7, LOP3_AND, CTRL_ALU(1)  ; row_local (0..7)
    S_LOP3_I            R34, R34, 3, LOP3_AND, CTRL_ALU(6)  ; kh (0..3)
    S_IMAD_I            R35, R34, 131072, RZ, CTRL_ALU(1)   ; kh * 512 * 256
    S_SHL_I             R60, R32, 4, CTRL_ALU(6)            ; c16 * 16
    S_IADD3_R           R35, R35, R60, RZ, CTRL_ALU(1)      ; far_off_base
    S_SHL_I             R32, R32, 3, CTRL_ALU(6)            ; c16 * 8
    S_IMAD_I            R32, R34, 128, R32, CTRL_ALU(1)     ; kh*128 + c16*8
    S_MOV_C0            R36, 0x170, CTRL_ALU(1)             ; kv_ring_k_va
    S_MOV_C0            R37, 0x174, CTRL_ALU(1)
    S_MOV_C0            R38, 0x178, CTRL_ALU(1)             ; kv_ring_v_va
    S_MOV_C0            R39, 0x17c, CTRL_ALU(6)

    ; 4 cooperative passes -> 32 K rows (R44..R59, bar 0) + 32 V rows (R64..R79, bar 5)!
    DF2SWAH_LOAD_KV_PASS 0, 44, 64, 0
    DF2SWAH_LOAD_KV_PASS 1, 48, 68, 16
    DF2SWAH_LOAD_KV_PASS 2, 52, 72, 16
    DF2SWAH_LOAD_KV_PASS 3, 56, 76, 16

    ; Drain bar 4 (V LDG addr read) + bar 0 (K LDG data), keep bar 5 (V HBM2 data) in flight!
    S_LOP3_I            R34, R92, 64, LOP3_XOR, CTRL_WAIT(17, 6) ; s_k_st_odd
    S_STS_128           R92, 0x000, R44, CTRL_RD(4, 1)
    S_STS_128           R34, 0x400, R48, CTRL_RD(4, 1)
    S_STS_128           R92, 0x800, R52, CTRL_RD(4, 1)
    S_STS_128           R34, 0xc00, R56, CTRL_RD(4, 2)
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    ; --- Shared Tile Compute Body: QK^T -> Mask -> Softmax -> P pack -> STS V -> PV ---
    ; Entry invariant: smem_K populated, V[0..3] in R64..R79 (bar 5 may be live).
.df2swah_tile_body:
    %assign _si 32
    %rep 8
        S_MOV_I         _si, F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep

    ; QK^T: S_w[8, 32] = Q_w[8, 128] @ K[32, 128]^T (8 iters x 16 k-elems, double-buffered hi=0/1)
    S_MOV_I             R60, 0, CTRL_ALU(6)                 ; c8 * 16 (0, 16, .., 112)
.df2swah_qk_lp:
    S_LOP3_R            R61, R87, R60, LOP3_XOR, CTRL_WAIT(4, 1)
    S_LOP3_R            R62, R88, R60, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R44, R61, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R48, R62, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R52, R61, 0x400, CTRL_WR(1, 1)
    S_LDS_128           R56, R62, 0x1000, CTRL_WR(1, 2)

    DF2SWAH_HMMA_RC4    32, 44, 48, CTRL_WAIT(1, 2), CTRL_ALU(2)
    DF2SWAH_HMMA_RC4    32, 46, 50, CTRL_ALU(2),     CTRL_ALU(2)
    DF2SWAH_HMMA_RC4    32, 52, 56, CTRL_WAIT(2, 2), CTRL_ALU(2)
    DF2SWAH_HMMA_RC4    32, 54, 58, CTRL_ALU(2),     CTRL_RD(2, 2)

    S_IADD3_I           R60, R60, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R60, 128, CTRL_YLD(13)
    S_BRA               .df2swah_qk_lp, PRED_P0, CTRL_ALU(5)

    ; Wait HMMA read barriers 2 & 3 (mask 12) + check unmasked fast path
    S_SHF_R_U32_I       R47, R84, 14, CTRL_WAIT(12, 1)
    S_SHF_R_U32_I       R45, R84, 9,  CTRL_ALU(1)
    S_IADD3_I           R48, R80, 31, RZ, CTRL_ALU(6)       ; p_tile + 31
    S_LOP3_I            R47, R47, 1,  LOP3_AND, CTRL_ALU(1) ; in_blk
    S_LOP3_I            R45, R45, 15, LOP3_AND, CTRL_ALU(6) ; B
    S_ISETP_U32_I       CMP_NE, P0, R47, 0, CTRL_ALU(1)     ; in_blk != 0 -> mask!
    S_ISETP_U32_R       CMP_GE, P1, R48, R81, CTRL_ALU(1)   ; partial tail -> mask!
    S_ISETP_U32_R       CMP_LT, P2, R48, R85, CTRL_YLD(13)  ; all 32 Far-KV -> no mask!
    S_BRA               .df2swah_mask_slow, PRED_P0, CTRL_ALU(5)
    S_BRA               .df2swah_mask_slow, PRED_P1, CTRL_ALU(5)
    S_BRA               .df2swah_mask_done, PRED_P2, CTRL_ALU(5)

    ; Check (s + B - 1) - p_tile < W (all 32 ring tokens visible to all i=0..B-1)
    S_IADD3_R           R49, R86, R45, RZ, CTRL_ALU(6)
    S_IADD3_I           R49, R49, -1, RZ, CTRL_ALU(6)
    S_ISUB_R            R49, R49, R80, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R49, R83, CTRL_YLD(13)
    S_BRA               .df2swah_mask_done, PRED_P2, CTRL_ALU(5)

.df2swah_mask_slow:
    S_LOP3_I            R44, R84, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R46, R84, 13, CTRL_ALU(6)
    S_LOP3_I            R46, R46, 1,  LOP3_AND, CTRL_ALU(1) ; is_causal
    S_LOP3_I            R48, R44, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R52, R44, 4,  CTRL_ALU(1)
    S_LOP3_I            R53, R44, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R54, R44, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R48, R52, 4, R48, CTRL_ALU(1)       ; i0
    S_IMAD_I            R50, R53, 2, R54, CTRL_ALU(6)       ; col0 = qp*8 + (lane&2)
    S_IADD3_I           R49, R48, 2, RZ, CTRL_ALU(1)        ; i1 = i0 + 2
    S_MOV_I             R51, F32_NEG_INF, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R47, 0, CTRL_YLD(13)
    S_BRA               .df2swah_mask_blk, PRED_P0, CTRL_ALU(5)

    ; Phase A context mask (exact split-end, Far-KV override, and SWA window W)
    S_IADD3_R           R52, R86, R48, RZ, CTRL_ALU(1)      ; pos_q0 = s + i0
    S_IADD3_R           R53, R86, R49, RZ, CTRL_ALU(6)      ; pos_q1 = s + i1
    DF2SWAH_MASK_CTX_COL 0, R32, R34
    DF2SWAH_MASK_CTX_COL 1, R33, R35
    DF2SWAH_MASK_CTX_COL 4, R36, R38
    DF2SWAH_MASK_CTX_COL 5, R37, R39
    S_BRA               .df2swah_mask_done, PRED_PT, CTRL_ALU(5)

.df2swah_mask_blk:
    ; Phase B ephemeral block mask: bidir (lim=B) or causal (lim=min(i+1, B))
    S_IADD3_I           R52, R48, 1, RZ, CTRL_ALU(1)        ; i0 + 1
    S_IADD3_I           R53, R49, 1, RZ, CTRL_ALU(6)        ; i1 + 1
    S_IMIN_U32_R        R52, R52, R45, CTRL_ALU(1)          ; min(i0+1, B)
    S_IMIN_U32_R        R53, R53, R45, CTRL_ALU(6)          ; min(i1+1, B)
    S_ISETP_U32_I       CMP_NE, P0, R46, 0, CTRL_ALU(6)     ; is_causal != 0
    S_SEL_R             R52, R52, R45, P0, CTRL_ALU(1)      ; lim0
    S_SEL_R             R53, R53, R45, P0, CTRL_ALU(6)      ; lim1
    %assign _bo 0
    %rep 4
        %if _bo == 0
            %assign _coff 0
            %assign _r0 32
            %assign _r1 34
        %elif _bo == 1
            %assign _coff 1
            %assign _r0 33
            %assign _r1 35
        %elif _bo == 2
            %assign _coff 4
            %assign _r0 36
            %assign _r1 38
        %else
            %assign _coff 5
            %assign _r0 37
            %assign _r1 39
        %endif
        %if _coff == 0
            S_ISETP_U32_R CMP_GE, P0, R50, R52, CTRL_ALU(1)
            S_ISETP_U32_R CMP_GE, P1, R50, R53, CTRL_YLD(13)
        %else
            S_IADD3_I     R54, R50, _coff, RZ, CTRL_ALU(6)
            S_ISETP_U32_R CMP_GE, P0, R54, R52, CTRL_ALU(1)
            S_ISETP_U32_R CMP_GE, P1, R54, R53, CTRL_YLD(13)
        %endif
        S_FSEL_R          _r0, R51, _r0, P0, CTRL_ALU(1)
        S_FSEL_R          _r1, R51, _r1, P1, CTRL_ALU(4)
        %assign _bo (_bo + 1)
    %endrep

.df2swah_mask_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; --- Online Softmax (2 row groups, VOTE.ANY O-rescale skip, deferred l_row!) ---
    DF2SWAH_SOFTMAX_ROW r0, R32, R33, R36, R37, R40, R41, 0
    DF2SWAH_SOFTMAX_ROW r1, R34, R35, R38, R39, R42, R43, 2

    ; --- Pack P_w[8, 32] FP32 -> FP16 into warp-private smem_P (0x4000, max_way=1!) ---
    S_F2F_F16_F32       R44, R32, CTRL_WR(0, 1)
    S_F2F_F16_F32       R45, R33, CTRL_WR(1, 1)
    S_F2F_F16_F32       R46, R36, CTRL_WR(2, 1)
    S_F2F_F16_F32       R47, R37, CTRL_WR(3, 1)
    S_LOP3_I            R52, R90, 8,  LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R53, R90, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R54, R90, 40, LOP3_XOR, CTRL_ALU(4)
    S_PRMT_I            R44, R44, 0x5410, R45, CTRL_WAIT(3, 1)
    S_PRMT_I            R46, R46, 0x5410, R47, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R48, R34, CTRL_WR(0, 1)
    S_F2F_F16_F32       R49, R35, CTRL_WR(1, 1)
    S_F2F_F16_F32       R50, R38, CTRL_WR(2, 1)
    S_F2F_F16_F32       R51, R39, CTRL_WR(3, 4)
    S_STS               R90, 0,   R44, CTRL_RD(4, 1)
    S_STS               R52, 0,   R46, CTRL_RD(4, 1)
    S_PRMT_I            R48, R48, 0x5410, R49, CTRL_WAIT(3, 1)
    S_PRMT_I            R50, R50, 0x5410, R51, CTRL_WAIT(12, 6)
    S_STS               R53, 128, R48, CTRL_RD(4, 1)
    S_STS               R54, 128, R50, CTRL_RD(4, 2)

    ; Wait all warps finished reading smem_K + drain STS P (bar 4) & V LDG (bar 5)!
    S_BAR_SYNC          CTRL_WAIT(48, 6)

    ; --- Store prefetched V[32, 128] FP16 -> smem_KV (0x2000, 8x STS.64, max_way=1!) ---
    S_LOP3_I            R52, R93, 8, LOP3_XOR, CTRL_ALU(6)  ; s_v_st_hi
    S_STS_64            R93, 0x000, R64, CTRL_RD(4, 1)
    S_STS_64            R52, 0x000, R66, CTRL_RD(4, 1)
    S_STS_64            R93, 0x400, R68, CTRL_RD(4, 1)
    S_STS_64            R52, 0x400, R70, CTRL_RD(4, 1)
    S_STS_64            R93, 0x800, R72, CTRL_RD(4, 1)
    S_STS_64            R52, 0x800, R74, CTRL_RD(4, 1)
    S_STS_64            R93, 0xc00, R76, CTRL_RD(4, 1)
    S_STS_64            R52, 0xc00, R78, CTRL_RD(4, 2)

    ; Precompute dp=1,2,3 LDS.64 bases into dead S regs (R32..R34) before BAR!
    S_LOP3_I            R32, R89, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R33, R89, 8,  LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R34, R89, 72, LOP3_XOR, CTRL_ALU(6)
    S_IADD3_I           R33, R33, 0x1000, RZ, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 0x1000, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    ; --- PV: O_w[8, 128] += P_w[8, 32] @ V[32, 128] (8x unrolled, double-buffered!) ---
    ; Buf 0 (even k4): P=R44:45, V=R46..53, sp=R35, wr=0, rd=2
    ; Buf 1 (odd  k4): P=R64:65, V=R66..73, sp=R36, wr=1, rd=3
    DF2SWAH_PV_PREFETCH 0, 44, 46, R35, 0, 0
    %assign _k4 0
    %rep 8
        %if _k4 < 7
            %if (_k4 & 1) == 0
                %if _k4 == 0
                    DF2SWAH_PV_PREFETCH (_k4+1), 64, 66, R36, 1, 0
                %else
                    DF2SWAH_PV_PREFETCH (_k4+1), 64, 66, R36, 1, 8
                %endif
            %else
                DF2SWAH_PV_PREFETCH (_k4+1), 44, 46, R35, 0, 4
            %endif
        %endif
        %if (_k4 & 1) == 0
            DF2SWAH_HMMA_RR4 0,  44, 46, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
            DF2SWAH_HMMA_RR4 8,  44, 48, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            DF2SWAH_HMMA_RR4 16, 44, 50, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            %if _k4 < 6
                DF2SWAH_HMMA_RR4 24, 44, 52, CTRL_ALU(2), CTRL_RD(2, 2)
            %else
                DF2SWAH_HMMA_RR4 24, 44, 52, CTRL_ALU(2), CTRL_ALU(2)
            %endif
        %else
            DF2SWAH_HMMA_RR4 0,  64, 66, CTRL_WAIT(2, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
            DF2SWAH_HMMA_RR4 8,  64, 68, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            DF2SWAH_HMMA_RR4 16, 64, 70, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            %if _k4 < 7
                DF2SWAH_HMMA_RR4 24, 64, 72, CTRL_ALU(2), CTRL_RD(3, 2)
            %else
                DF2SWAH_HMMA_RR4 24, 64, 72, CTRL_ALU(2), CTRL_WR(3, 2)
            %endif
        %endif
        %assign _k4 (_k4 + 1)
    %endrep

    ; Check if we just finished Phase B (in_blk == 1) -> exit to epilogue!
    S_SHF_R_U32_I       R47, R84, 14, CTRL_WAIT(12, 6)
    S_LOP3_I            R47, R47, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R47, 0, CTRL_YLD(13)
    S_BRA               .df2swah_epilogue, PRED_P0, CTRL_ALU(5)

    ; Advance p_tile += 32 and slot_tile = (slot_tile + 32) % W
    S_IADD3_I           R80, R80, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R82, R82, 32, RZ, CTRL_ALU(6)
.df2swah_slot_wrap:
    S_ISETP_U32_R       CMP_GE, P1, R82, R83, CTRL_YLD(13)
    S_ISUB_R            R82, R82, R83, CTRL_ALU(6), PRED_P1
    S_BRA               .df2swah_slot_wrap, PRED_P1, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .df2swah_ctx_lp, PRED_PT, CTRL_ALU(5)

; ============================================================================
; Phase B: Split 0 ONLY attends B (1..8) ephemeral draft block tokens [0..B-1]
; ============================================================================
.df2swah_blk_chk:
    S_S2R               R44, SR_CTAID_Y, CTRL_WR(0, 2)      ; sk
    S_ISETP_U32_I       CMP_NE, P0, R44, 0, CTRL_WAIT_YLD(1, 13)
    S_BRA               .df2swah_epilogue, PRED_P0, CTRL_ALU(5)

    ; Mark in_blk = 1 in meta (R84 |= 1 << 14)
    S_LOP3_I            R84, R84, 0x4000, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R32, R84, 15, LOP3_AND, CTRL_ALU(1) ; c16
    S_SHF_R_U32_I       R33, R84, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R84, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R84, 9,  CTRL_ALU(6)
    S_LOP3_I            R33, R33, 7,  LOP3_AND, CTRL_ALU(1) ; row_local (0..7)
    S_LOP3_I            R34, R34, 3,  LOP3_AND, CTRL_ALU(1) ; kh (0..3)
    S_LOP3_I            R35, R35, 15, LOP3_AND, CTRL_ALU(6) ; B (1..8)
    S_SHL_I             R32, R32, 3,  CTRL_ALU(6)
    S_IMAD_I            R32, R34, 128, R32, CTRL_ALU(6)     ; kh*128 + c16*8
    S_IMAD_I            R32, R33, 512, R32, CTRL_ALU(1)     ; row*4*128 + kh*128 + c16*8
    S_MOV_C0            R60, 0x180, CTRL_ALU(1)             ; k_blk_f16_va
    S_MOV_C0            R61, 0x184, CTRL_ALU(1)
    S_MOV_C0            R62, 0x188, CTRL_ALU(1)             ; v_blk_f16_va
    S_MOV_C0            R63, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R32, 2, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R32, 2, R62, CTRL_ALU(1)

    ; Zero all 32 K rows (R44..R59) and 32 V rows (R64..R79); load pass 0 iff row < B
    %assign _zi 0
    %rep 16
        S_MOV_I         (44+_zi), 0, CTRL_ALU(1)
        S_MOV_I         (64+_zi), 0, CTRL_ALU(1)
        %assign _zi (_zi + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P1, R33, R35, CTRL_YLD(13)  ; row_local < B
    S_LDG_E_128         R44, R60, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1), PRED_P1
    S_LDG_E_128         R64, R62, 0, CTRL_WR_RD_WAIT(5, 4, 0, 2), PRED_P1

    S_LOP3_I            R34, R92, 64, LOP3_XOR, CTRL_WAIT(17, 6)
    S_STS_128           R92, 0x000, R44, CTRL_RD(4, 1)
    S_STS_128           R34, 0x400, R48, CTRL_RD(4, 1)
    S_STS_128           R92, 0x800, R52, CTRL_RD(4, 1)
    S_STS_128           R34, 0xc00, R56, CTRL_RD(4, 2)
    S_BAR_SYNC          CTRL_WAIT(16, 6)
    S_BRA               .df2swah_tile_body, PRED_PT, CTRL_ALU(5)

; ============================================================================
; Epilogue: Deferred l_row warp reduction (3x SHFL.BFLY) + O_part/ML_part store
;   Exact layout:
;     slot = (qh * 8 + i) * split_k + sk
;     O_part  @ sk_buf_va + slot * 512 + d * 4   (STG.E.64, 0..127)
;     ML_part @ sk_buf_va + split_k * 0x10000 + slot * 8  ({m, l} f32)
;   Skips all STGs when i >= B (protects caller OOB canaries for B < 8!).
; ============================================================================
.df2swah_epilogue:
    ; Deferred 8-lane l0 (R41) & l1 (R43) sum reduction (xor masks 2, 4, 8)
    S_SHFL_BFLY         R44, R41, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R45, R43, 2, CTRL_WR(1, 2)
    S_FADD_R            R41, R41, R44, CTRL_WAIT(1, 1)
    S_FADD_R            R43, R43, R45, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R44, R41, 4, CTRL_WR(0, 1)
    S_SHFL_BFLY         R45, R43, 4, CTRL_WR(1, 2)
    S_FADD_R            R41, R41, R44, CTRL_WAIT(1, 1)
    S_FADD_R            R43, R43, R45, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         R44, R41, 8, CTRL_WR(0, 1)
    S_SHFL_BFLY         R45, R43, 8, CTRL_WR(1, 2)
    S_FADD_R            R41, R41, R44, CTRL_WAIT(1, 1)
    S_FADD_R            R43, R43, R45, CTRL_WAIT(2, 4)

    ; Recover sk, split_k, lane, w, kh, B
    S_S2R               R46, SR_CTAID_Y, CTRL_WR(0, 1)      ; sk
    S_MOV_C0            R47, 0x1bc, CTRL_ALU(1)             ; split_k (0 -> 16)
    S_LOP3_I            R48, R84, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R49, R84, 5,  CTRL_ALU(1)
    S_SHF_R_U32_I       R50, R84, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       R51, R84, 9,  CTRL_ALU(6)
    S_LOP3_I            R49, R49, 3,  LOP3_AND, CTRL_ALU(1) ; w (0..3)
    S_LOP3_I            R50, R50, 3,  LOP3_AND, CTRL_ALU(1) ; kh (0..3)
    S_LOP3_I            R51, R51, 15, LOP3_AND, CTRL_ALU(1) ; B (1..8)
    S_ISETP_U32_I       CMP_NE, P0, R47, 0, CTRL_ALU(6)
    S_SEL_I             R47, R47, 16, P0, CTRL_ALU(1)       ; split_k
    S_IMAD_I            R50, R50, 4, R49, CTRL_ALU(1)       ; qh = kh*4 + w

    ; i0, i1, col0 = qp*8 + (lane&2)
    S_LOP3_I            R52, R48, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R48, 4,  CTRL_ALU(1)
    S_LOP3_I            R54, R48, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R55, R48, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R52, R53, 4, R52, CTRL_ALU(1)       ; i0
    S_IMAD_I            R54, R54, 2, R55, CTRL_ALU(6)       ; col0
    S_IADD3_I           R53, R52, 2, RZ, CTRL_ALU(6)        ; i1 = i0 + 2

    ; slot0 = (qh*8 + i0) * split_k + sk, slot1 = (qh*8 + i1) * split_k + sk
    S_IMAD_I            R56, R50, 8, R52, CTRL_ALU(1)       ; qh*8 + i0 (even reg)
    S_IMAD_I            R57, R50, 8, R53, CTRL_WAIT(1, 6)   ; qh*8 + i1 (wait sk bar 0!)
    S_IMAD_R            R56, R56, R47, R46, CTRL_ALU(1)     ; slot0 (56=even,47=odd,46=even -> 0 bank note!)
    S_IMAD_R            R57, R57, R47, R46, CTRL_ALU(6)     ; slot1 (57=odd,47=odd,46=even -> 0 bank note!)

    S_MOV_C0            R60, 0x160, CTRL_ALU(1)             ; sk_buf_va
    S_MOV_C0            R61, 0x164, CTRL_ALU(1)
    S_MOV_C0            R62, 0x160, CTRL_ALU(1)
    S_MOV_C0            R63, 0x164, CTRL_ALU(1)
    S_MOV_C0            R64, 0x160, CTRL_ALU(1)
    S_MOV_C0            R65, 0x164, CTRL_ALU(6)
    ; o_ptr0 (R60:61) = sk_buf_va + slot0*512 + col0*4
    ; o_ptr1 (R62:63) = sk_buf_va + slot1*512 + col0*4
    S_IMAD_WIDE_U32_I   R60, R56, 512, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R57, 512, R62, CTRL_ALU(1)
    ; ml_base (R64:65) = sk_buf_va + split_k * 0x10000
    S_IMAD_WIDE_U32_I   R64, R47, 0x10000, R64, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R54, 4, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R54, 4, R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R66, R57, 8, R64, CTRL_ALU(1)       ; ml_ptr1
    S_IMAD_WIDE_U32_I   R64, R56, 8, R64, CTRL_ALU(6)       ; ml_ptr0

    ; Predicates: P0=(i0<B), P1=(i1<B), P2=((lane&14)==0 && i0<B), P3=((lane&14)==0 && i1<B)
    S_LOP3_I            R58, R48, 14, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R52, R51, CTRL_ALU(1)   ; i0 < B
    S_ISETP_U32_R       CMP_LT, P1, R53, R51, CTRL_ALU(1)   ; i1 < B
    S_ISETP_U32_I       CMP_EQ, P4, R58, 0,   CTRL_YLD(13)  ; row leader (lane in {0,1,16,17})

    ; Store O_part (16x STG.E.64, normal write-back -> stays hot in 6 MiB L2 for reducer!)
    %assign _dp 0
    %rep 4
        %assign _ob (_dp * 8)
        %assign _doff (_dp * 128)
        S_STG_E_64      R60, (_doff + 0),  (_ob + 0), CTRL_RD(5, 1), PRED_P0
        S_STG_E_64      R60, (_doff + 16), (_ob + 4), CTRL_RD(5, 1), PRED_P0
        S_STG_E_64      R62, (_doff + 0),  (_ob + 2), CTRL_RD(5, 1), PRED_P1
        S_STG_E_64      R62, (_doff + 16), (_ob + 6), CTRL_RD(5, 1), PRED_P1
        %assign _dp (_dp + 1)
    %endrep

    ; Store ML_part ({m0, l0} = R40:41, {m1, l1} = R42:43) from single leader lane per row
    S_BRA               .df2swah_exit, PRED_NP4, CTRL_ALU(5)
    S_STG_E_64          R64, 0, R40, CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R66, 0, R42, CTRL_RD(5, 2), PRED_P1

.df2swah_exit:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 2. k_df2_swa_attn_b8_hmma_red_sm70
;    Generalized log-sum-exp Split-K reducer + optional FP32 store + fused
;    Q8_1_F32 quantization (exact superset of k_df2_swa_attn_b8_splitk_red_sm70
;    supporting arbitrary split_k, ring_cap W, B=1..8, and Far-KV edge W!).
;    grid = (16, B, 1), block = 32 (1 warp), regs = 48 (MaxR <= R43), smem = 0x400
;    cbuf0:
;      c0[0x160] u64 out_f32_va      ([8, 2048] f32; 0 = skip)
;      c0[0x168] u64 out_qs_va       ([8, 2048] int8 Q8_1_F32; 0 = skip)
;      c0[0x170] u64 out_d_va        ([8, 64] f32 Q8_1_F32 scales)
;      c0[0x178] u64 sk_buf_va       (ACT_SK_OFF)
;      c0[0x180] u64 state_va        ([+44]=df2_ctx_len s; 0 -> c0[0x188]=s_imm)
;      c0[0x188] u32 s_imm
;      c0[0x18c] u32 ring_cap        optional W >= 1 (0 -> 2048)
;      c0[0x190] u32 split_k         optional split_k >= 1 (0 -> 16)
;      c0[0x194] u32 reserved        (0)
;      c0[0x198] u64 ws_far_nfar_va  optional [4] u32 (0 = stock window split count)
; ============================================================================
align 256
k_df2_swa_attn_b8_hmma_red_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; qh   (0..15)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; i    (0..B-1)

    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)
    S_MOV_C0            R3,  0x188, CTRL_ALU(1)             ; s_imm
    S_MOV_C0            R30, 0x18c, CTRL_ALU(1)             ; ring_cap (0 -> 2048)
    S_MOV_C0            R31, 0x190, CTRL_ALU(6)             ; split_k  (0 -> 16)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R6,  0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R30, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R31, 0, CTRL_YLD(13)
    S_LDG_E             R3, R4, 44, CTRL_WR(3, 2), PRED_P0  ; s = df2_ctx_len
    S_SEL_I             R30, R30, 2048, P1, CTRL_ALU(1)     ; W
    S_SEL_I             R31, R31, 16,   P2, CTRL_ALU(6)     ; split_k

    ; Optional Far-KV active check (matches Stage 1 exact split count even for tiny W!)
    S_MOV_C0            R4, 0x198, CTRL_WAIT(15, 1)         ; ws_far_nfar_va
    S_MOV_C0            R5, 0x19c, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P1, R3, R30, CTRL_YLD(13)
    S_BRA               .df2red_stock, PRED_P0, CTRL_ALU(5)
    S_BRA               .df2red_stock, PRED_P1, CTRL_ALU(5)

    S_SHF_R_U32_I       R6, R1, 2, CTRL_ALU(6)              ; kh = qh >> 2
    S_IMAD_WIDE_U32_I   R4, R6, 4, R4, CTRL_ALU(6)
    S_LDG_E             R6, R4, 0, CTRL_WR(3, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_WAIT_YLD(8, 13)
    S_BRA               .df2red_stock, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R4, R3, R30, CTRL_ALU(1)            ; lo = s - W
    S_MOV_R             R5, R30, CTRL_ALU(6)                ; n_ctx = W
    S_BRA               .df2red_chunk, PRED_PT, CTRL_ALU(5)

.df2red_stock:
    S_IADD3_I           R6, R30, -1, RZ, CTRL_ALU(6)        ; W - 1
    S_ISUB_R            R4, R3, R6, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P0, R3, R6, CTRL_ALU(6)
    S_SEL_I             R4, R4, 0, P0, CTRL_ALU(6)          ; lo
    S_ISUB_R            R5, R3, R4, CTRL_ALU(6)             ; n_ctx

.df2red_chunk:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R31, 16, CTRL_YLD(13)
    S_BRA               .df2red_div, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R5, R5, 15, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R5, 4,  CTRL_ALU(6)
    S_BRA               .df2red_clamp, PRED_PT, CTRL_ALU(5)

.df2red_div:
    S_IADD3_R           R16, R5, R31, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, -1, RZ, CTRL_ALU(6)
    DF2SWAH_UDIVMOD     rsk, R16, R31, R5, R17, R18, R19

.df2red_clamp:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R5, 16, CTRL_ALU(6)
    S_SEL_I             R5, R5, 16, P0, CTRL_ALU(6)         ; chunk >= 16

    ; slot_base (R6) = (qh * 8 + i) * split_k
    S_IMAD_I            R6, R1, 8, R2, CTRL_ALU(6)
    S_IMAD_R            R6, R6, R31, RZ, CTRL_ALU(6)

    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; sk_buf_va -> o_ptr
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; sk_buf_va -> ml_ptr
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_I             R15, 1,     CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R8,  R6,  512,     R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R0,  16,      R8,  CTRL_ALU(1) ; &O_part[slot_base, lane*4]
    S_IMAD_WIDE_U32_I   R10, R31, 0x10000, R10, CTRL_ALU(6) ; sk_buf_va + split_k * 0x10000
    S_IMAD_WIDE_U32_I   R10, R6,  8,       R10, CTRL_ALU(6) ; &ML_part[slot_base]

    ; Init from Split 0 (ALWAYS active!)
    S_LDG_E_128         R36, R8,  0, CTRL_WR(0, 1)          ; O[0..3]
    S_LDG_E_64          R40, R10, 0, CTRL_WR(1, 2)          ; m (R40), l (R41)
    S_IADD3_R           R13, R4, R5, RZ, CTRL_WAIT(3, 1)    ; p_cur = lo + chunk
    S_MOV_I             R14, 1, CTRL_ALU(1)                 ; sk = 1
    S_IMAD_WIDE_U32_I   R8,  R15, 512, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 8,   R10, CTRL_ALU(6)

.df2red_lp:
    S_ISETP_U32_R       CMP_GE, P0, R14, R31, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R13, R3,  CTRL_YLD(13)
    S_BRA               .df2red_done, PRED_P0, CTRL_ALU(5)
    S_BRA               .df2red_done, PRED_P1, CTRL_ALU(5)

    S_LDG_E_64          R24, R10, 0, CTRL_WR(0, 1)          ; m_s, l_s
    S_LDG_E_128         R20, R8,  0, CTRL_WR(1, 2)          ; o_s[0..3]

    S_FMAX_R            R26, R40, R24, CTRL_WAIT(1, 6)      ; m_new
    S_FSUB_R            R27, R40, R26, CTRL_ALU(1)
    S_FSUB_R            R28, R24, R26, CTRL_ALU(4)
    S_MOV_I             R29, F32_NEG_150, CTRL_ALU(1)
    S_FMUL_I            R27, R27, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R28, R28, F32_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R27, R27, R29, CTRL_ALU(1)
    S_FMAX_R            R28, R28, R29, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(2, 1)   ; a_old
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(3, 4)   ; a_new

    S_MOV_R             R40, R26, CTRL_WAIT(14, 1)
    S_FMUL_R            R41, R41, R27, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R27, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R27, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R27, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R27, CTRL_ALU(4)

    ; Use odd/even source pairings (R28=even, R29 copy=odd if needed) -> 0 bank notes!
    S_MOV_R             R29, R28, CTRL_ALU(6)
    S_FFMA_R            R41, R25, R28, R41, CTRL_ALU(1)     ; 25(o),28(e),41(o)
    S_FFMA_R            R36, R20, R29, R36, CTRL_ALU(1)     ; 20(e),29(o),36(e)
    S_FFMA_R            R37, R21, R28, R37, CTRL_ALU(1)     ; 21(o),28(e),37(o)
    S_FFMA_R            R38, R22, R29, R38, CTRL_ALU(1)     ; 22(e),29(o),38(e)
    S_FFMA_R            R39, R23, R28, R39, CTRL_ALU(1)     ; 23(o),28(e),39(o)

    S_IMAD_WIDE_U32_I   R8,  R15, 512, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 8,   R10, CTRL_ALU(1)
    S_IADD3_R           R13, R13, R5,  RZ,  CTRL_ALU(1)
    S_IADD3_I           R14, R14, 1,   RZ,  CTRL_ALU(6)
    S_BRA               .df2red_lp, PRED_PT, CTRL_ALU(5)

.df2red_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(0, 4)
    S_FMUL_R            R36, R36, R41, CTRL_WAIT(1, 1)
    S_FMUL_R            R37, R37, R41, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R41, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R41, CTRL_ALU(6)

    S_IMAD_I            R12, R2, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R12, R1, 128, R12, CTRL_ALU(6)
    S_IMAD_I            R12, R0, 4,   R12, CTRL_ALU(6)

    ; Optional FP32 store
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_BRA               .df2red_q81, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R36, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.df2red_q81:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R8, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Fused Q8_1_F32 quantization (8 lanes x 4 floats = 32-elem block, 1e-30f guard)
    S_FMAX_ABS_R        R16, RZ,  R36, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R37, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R38, CTRL_ALU(6)
    S_FMAX_ABS_R        R16, R16, R39, CTRL_ALU(6)
    S_SHFL_BFLY         R17, R16, 1, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R17, R16, 2, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R17, R16, 4, CTRL_WR(0, 4)
    S_FMAX_R            R16, R16, R17, CTRL_WAIT(1, 6)

    S_MOV_I             R17, DF2SWAH_F32_MIN_AMAX, CTRL_ALU(1)
    S_FMUL_I            R18, R16, DF2SWAH_F32_INV_127, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R16, R17, CTRL_YLD(13)
    S_MUFU              MUFU_RCP, R19, R16, CTRL_WR(0, 4)
    S_FMUL_I            R19, R19, DF2SWAH_F32_127, CTRL_WAIT(1, 6)
    S_SEL_I             R18, R18, 0, P1, CTRL_ALU(1)
    S_SEL_I             R19, R19, 0, P1, CTRL_ALU(6)

    DF2SWAH_QUANT4_S8   R36, R37, R38, R39, R19, R20, R24, R25, R26, R27

    S_IMAD_WIDE_U32_I   R4, R12, 1, R4, CTRL_ALU(1)
    S_SHF_R_U32_I       R9, R12, 5, CTRL_ALU(1)
    S_LOP3_I            R10, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R10, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R6, R9, 4, R6, CTRL_ALU(6)
    S_STG_E             R4, 0, R20, CTRL_RD(5, 1)
    S_STG_E             R6, 0, R18, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
