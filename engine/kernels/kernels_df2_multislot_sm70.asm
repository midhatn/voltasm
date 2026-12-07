; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; kernels_df2_multislot_sm70.asm - Clean-Room Volta SM70 (GV100) SASS
;   Batched Multi-Slot DFlash2 Draft Kernels (U = 2..4, B_blk = 8*U <= 32)
;
; Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so. Pure NASM -> SM70 SASS.
; Uniform 0x11 carveout (64 KiB SMEM / 64 KiB L1) compatible.
;
; Eliminates U serial DFlash2 draft graphs in joint speculative decode
; (U=4: 320 -> 91 QMDs/GPU/step, 4 -> 1 dual-GPU submits, 4x -> 1x reads of
; the 5L V100-FP6 drafter weights [3,340 -> 835 MB/GPU]) while reusing existing
; BN=16/BN=32 VFP6 & INT8 GEMMs, k_df2_ar_conv_res_norm_f32_sm70,
; k_df2_conv_prepare_q8_sm70, and k_df2_qk_norm_rope_ring_sm70 (Mode 3) with
; ZERO edits to existing kernels or toolchain/isa.py.
;
; Shared Descriptor Layouts (coherent LDG.E from BAR1 WC metadata region):
;   Df2CtxTokDesc (32 bytes, stride 32, up to 16 accepted context tokens):
;     +0x00 u64 kv_ring_k_va   slot 5L ring K base VA ([5, 2048, 4, 128] f16)
;     +0x08 u64 kv_ring_v_va   slot 5L ring V base VA (+0xA00000)
;     +0x10 u32 pos            absolute token position (ring_slot = pos & 2047)
;     +0x14 u32 src_tap_row    row index inside shared DF2_TAP_OFF
;     +0x18 u64 reserved       0
;
;   Df2SlotDesc (64 bytes, stride 64, up to 4 active draft slots):
;     +0x00 u64 kv_ring_k_va   slot layer-0 ring K base VA (+l*0x200000)
;     +0x08 u64 kv_ring_v_va   slot layer-0 ring V base VA (+l*0x200000)
;     +0x10 u32 ctx_len        post-ingest context length s_u
;     +0x14 u32 b_blk          draft block size (0 -> 8, clamped <= 8)
;     +0x18 u32 anchor_tok     anchor token ID (verify_ids[out_off + 0])
;     +0x1c u32 n_steps        Markov selector steps r_u - 1 (0..7)
;     +0x20 u32 mask_off       start row inside packed [N_mask, ...] buffers
;     +0x24 u32 out_off        start u32 index inside out_verify_ids_va
;     +0x28..0x3f              reserved (0)
;
; Exports (5 standalone DF2MS_-prefixed kernels, 0-ULP bit-exact vs single-slot):
;   1. k_df2_ms_gather_f16_sm70               grid=(ceil(cols/512), B, 1), blk=128, r=32, smem=0
;   2. k_df2_qk_norm_rope_ring_ms_sm70        grid=(20, B_ctx, 1),         blk=32,  r=48, smem=0
;   3. k_df2_swa_attn_b8_hmma_ms_sm70         grid=(4, active_sk, U),      blk=128, r=96, smem=0x4900
;   4. k_df2_swa_attn_b8_splitk_red_ms_sm70   grid=(16, 8, U),             blk=32,  r=48, smem=0
;   5. k_df2_selector_walk_ms_sm70            grid=(U, 1, 1),              blk=256, r=48, smem=0x1000
; ============================================================================

%define DF2MS_F32_ZERO          0x00000000
%define DF2MS_F32_INV_128       0x3c000000      ; 1.0f / 128.0f
%define DF2MS_F32_EPS_1E6       0x358637bd      ; 1.0e-6f
%define DF2MS_F32_INV_SQRT128   0x3db504f3      ; 1.0f / sqrt(128.0f)
%define DF2MS_F32_LOG2E         0x3fb8aa3b      ; log2(e)
%define DF2MS_F32_NEG_INF       0xff800000      ; -inf
%define DF2MS_F32_NEG_BIG       0xf1800000      ; -1.26765e30f
%define DF2MS_F32_NEG_150       0xc3160000      ; -150.0f
%define DF2MS_F32_F16_MAX       0x477fe000      ; +65504.0f
%define DF2MS_F32_F16_MIN       0xc77fe000      ; -65504.0f
%define DF2MS_SMEM_RING_KV      0x4800          ; 16 B slot ring {k_va, v_va} inside 0x4900

global k_df2_ms_gather_f16_sm70
global k_df2_qk_norm_rope_ring_ms_sm70
global k_df2_swa_attn_b8_hmma_ms_sm70
global k_df2_swa_attn_b8_splitk_red_ms_sm70
global k_df2_selector_walk_ms_sm70

; ============================================================================
; Self-contained DF2MS_ helper macros (zero cross-file macro dependencies)
; ============================================================================

; Clamp 4 FP32 values (%1..%4) to [-65504, +65504] with NaN -> 0.0f into
; tmp regs (%5..%8), convert via F2F.F16.F32, and pack into 2 u32 (%9, %10).
; %11 = +65504.0f, %12 = -65504.0f. Preserves %1..%4. Uses P0..P3, bars 0..3.
%macro DF2MS_CLAMP_PACK4_F16_COPY 12
    S_FSETP_R           CMP_EQ, P0, %1, %1, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P1, %2, %2, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P2, %3, %3, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P3, %4, %4, CTRL_YLD(13)
    S_SEL_R             %5, %1, RZ, P0, CTRL_ALU(1)
    S_SEL_R             %6, %2, RZ, P1, CTRL_ALU(1)
    S_SEL_R             %7, %3, RZ, P2, CTRL_ALU(1)
    S_SEL_R             %8, %4, RZ, P3, CTRL_ALU(6)
    S_FMIN_R            %5, %5, %11, CTRL_ALU(1)
    S_FMIN_R            %6, %6, %11, CTRL_ALU(1)
    S_FMIN_R            %7, %7, %11, CTRL_ALU(1)
    S_FMIN_R            %8, %8, %11, CTRL_ALU(6)
    S_FMAX_R            %5, %5, %12, CTRL_ALU(1)
    S_FMAX_R            %6, %6, %12, CTRL_ALU(1)
    S_FMAX_R            %7, %7, %12, CTRL_ALU(1)
    S_FMAX_R            %8, %8, %12, CTRL_ALU(6)
    S_F2F_F16_F32       %5, %5, CTRL_WR(0, 1)
    S_F2F_F16_F32       %6, %6, CTRL_WR(1, 1)
    S_F2F_F16_F32       %7, %7, CTRL_WR(2, 1)
    S_F2F_F16_F32       %8, %8, CTRL_WR(3, 4)
    S_PRMT_I            %9,  %5, 0x5410, %6, CTRL_WAIT(3, 1)
    S_PRMT_I            %10, %7, 0x5410, %8, CTRL_WAIT(12, 6)
%endmacro

; 5-step warp FP32 sum reduction (0-ULP match to TD_WARP_SUM_F32)
%macro DF2MS_WARP_SUM_F32 2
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

; 4-way pipelined warp FP32 sum reduction (0-ULP match to Q19_WARP_SUM4_F32)
%macro DF2MS_WARP_SUM4_F32 2
    %assign _df2ms_sh 16
    %rep 5
        S_SHFL_BFLY     (%2+0), (%1+0), _df2ms_sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     (%2+1), (%1+1), _df2ms_sh, CTRL_WR(1, 1)
        S_SHFL_BFLY     (%2+2), (%1+2), _df2ms_sh, CTRL_WR(2, 1)
        S_SHFL_BFLY     (%2+3), (%1+3), _df2ms_sh, CTRL_WR(3, 2)
        S_FADD_R        (%1+0), (%1+0), (%2+0), CTRL_WAIT(1, 1)
        S_FADD_R        (%1+1), (%1+1), (%2+1), CTRL_WAIT(2, 1)
        S_FADD_R        (%1+2), (%1+2), (%2+2), CTRL_WAIT(4, 1)
        S_FADD_R        (%1+3), (%1+3), (%2+3), CTRL_WAIT(8, 6)
        %assign _df2ms_sh (_df2ms_sh >> 1)
    %endrep
%endmacro

; Warp argmax reduction (0-ULP match to Q19_WARP_ARGMAX, lowest-index tie-break)
%macro DF2MS_WARP_ARGMAX 5
    %assign _df2ms_am (1 << ((%5) - 1))
    %rep %5
        S_SHFL_BFLY     %3, %1, _df2ms_am, CTRL_WR(0, 1)
        S_SHFL_BFLY     %4, %2, _df2ms_am, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P3, %3, %1, CTRL_WAIT_YLD(3, 13)
        S_SEL_R         %1, %3, %1, P3, CTRL_ALU(1)
        S_SEL_R         %2, %4, %2, P3, CTRL_ALU(6)
        %assign _df2ms_am (_df2ms_am >> 1)
    %endrep
%endmacro

; 4-step Volta HMMA.884.F32.F32.RC on 8x32 warp tile (A.ROW x B.COL)
%macro DF2MS_HMMA_RC4 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; 4-step Volta HMMA.884.F32.F32.RR on 8x32 warp tile (A.ROW x B.ROW)
%macro DF2MS_HMMA_RR4 5
    S_HMMA_884_F32_RR   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Unsigned 32-bit restoring shift-subtract division: num / den -> quot, rem
%macro DF2MS_UDIVMOD 7
    S_MOV_I             %4, 0, CTRL_ALU(1)
    S_MOV_I             %5, 0, CTRL_ALU(1)
    S_MOV_I             %6, 32, CTRL_ALU(6)
.df2ms_udm_%1:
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
    S_BRA               .df2ms_udm_%1, PRED_P6, CTRL_ALU(5)
%endmacro

; Cooperative circular-ring K+V load pass (8 rows across 128 threads, exact SWA)
; Expects: R32=kh*128+c16*8, R33=row_local(0..7), R36:37=ring_k, R38:39=ring_v,
;          R80=p_tile, R81=p_end, R82=slot_tile, R83=W.
; args: pass_idx(0..3), dst_k, dst_v, wait_bar4(0 or 16)
%macro DF2MS_LOAD_KV_PASS 4
    %assign _row_add ((%1) * 8)
    %if _row_add == 0
        S_IADD3_R       R34, R80, R33, RZ, CTRL_WAIT(%4, 6)
    %else
        S_IADD3_I       R34, R33, _row_add, RZ, CTRL_WAIT(%4, 6)
        S_IADD3_R       R34, R80, R34, RZ, CTRL_ALU(6)
    %endif
    S_MOV_I             (%2+0), 0, CTRL_ALU(1)
    S_MOV_I             (%2+1), 0, CTRL_ALU(1)
    S_MOV_I             (%2+2), 0, CTRL_ALU(1)
    S_MOV_I             (%2+3), 0, CTRL_ALU(1)
    S_MOV_I             (%3+0), 0, CTRL_ALU(1)
    S_MOV_I             (%3+1), 0, CTRL_ALU(1)
    S_MOV_I             (%3+2), 0, CTRL_ALU(1)
    S_MOV_I             (%3+3), 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R34, R81, CTRL_ALU(1)
    %if _row_add == 0
        S_IADD3_R       R34, R82, R33, RZ, CTRL_ALU(6)
    %else
        S_IADD3_I       R34, R33, _row_add, RZ, CTRL_ALU(6)
        S_IADD3_R       R34, R82, R34, RZ, CTRL_ALU(6)
    %endif
.df2ms_lkv_wrap_%1:
    S_ISETP_U32_R       CMP_GE, P3, R34, R83, CTRL_YLD(13)
    S_ISUB_R            R34, R34, R83, CTRL_ALU(6), PRED_P3
    S_BRA               .df2ms_lkv_wrap_%1, PRED_P3, CTRL_ALU(5)
    S_IMAD_I            R34, R34, 512, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R34, 2, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R34, 2, R38, CTRL_ALU(6)
    S_LDG_E_128_EF      %2, R60, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1), PRED_P1
    S_LDG_E_128_EF      %3, R62, 0, CTRL_WR_RD_WAIT(5, 4, 0, 2), PRED_P1
%endmacro

; Context SWA + split-end mask for 1 column offset (both rows i0 & i1)
%macro DF2MS_MASK_CTX_COL 3
    %if (%1) == 0
        S_IADD3_R       R54, R80, R50, RZ, CTRL_ALU(6)
    %else
        S_IADD3_I       R54, R50, (%1), RZ, CTRL_ALU(6)
        S_IADD3_R       R54, R80, R54, RZ, CTRL_ALU(6)
    %endif
    S_ISUB_R            R55, R52, R54, CTRL_ALU(1)
    S_ISUB_R            R56, R53, R54, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R54, R81, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P2, R55, R83, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P3, R56, R83, CTRL_YLD(13)
    S_FSEL_R            %2, R51, %2, P2, CTRL_ALU(1)
    S_FSEL_R            %3, R51, %3, P3, CTRL_ALU(6)
    S_FSEL_R            %2, R51, %2, P0, CTRL_ALU(1)
    S_FSEL_R            %3, R51, %3, P0, CTRL_ALU(6)
%endmacro

; Online softmax for 1 warp row group (0-ULP match to DF2SWAH_SOFTMAX_ROW)
%macro DF2MS_SOFTMAX_ROW 8
    S_FMAX_R            R44, %2, %3, CTRL_ALU(1)
    S_FMAX_R            R45, %4, %5, CTRL_ALU(6)
    S_FMAX_R            R44, R44, R45, CTRL_ALU(6)
    S_SHFL_BFLY         R45, R44, 2, CTRL_WR(0, 2)
    S_FMAX_R            R44, R44, R45, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R45, R44, 4, CTRL_WR(0, 2)
    S_FMAX_R            R44, R44, R45, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R45, R44, 8, CTRL_WR(0, 2)
    S_FMAX_R            R44, R44, R45, CTRL_WAIT(1, 6)
    S_FMAX_R            R44, R44, %6, CTRL_ALU(6)

    S_FSETP_R           CMP_GT, P1, R44, %6, CTRL_YLD(13)
    S_VOTE_ANY          R45, P0, P1, CTRL_YLD(13)
    S_MOV_I             R47, DF2MS_F32_NEG_150, CTRL_ALU(1)
    S_BRA               .df2ms_sm_skip_%1, PRED_NP0, CTRL_ALU(5)

    S_FSUB_R            R46, %6, R44, CTRL_ALU(4)
    S_FMUL_I            R46, R46, DF2MS_F32_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R46, R46, R47, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R46, R46, CTRL_WR(0, 4)
    S_MOV_R             %6, R44, CTRL_WAIT(1, 1)
    S_FMUL_R            %7, %7, R46, CTRL_ALU(1)
    %assign _dp 0
    %rep 4
        %assign _ob (_dp * 8 + (%8))
        S_FMUL_R        (_ob+0), (_ob+0), R46, CTRL_ALU(1)
        S_FMUL_R        (_ob+1), (_ob+1), R46, CTRL_ALU(1)
        S_FMUL_R        (_ob+4), (_ob+4), R46, CTRL_ALU(1)
        S_FMUL_R        (_ob+5), (_ob+5), R46, CTRL_ALU(1)
        %assign _dp (_dp + 1)
    %endrep

.df2ms_sm_skip_%1:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FSUB_R            %2, %2, R44, CTRL_ALU(1)
    S_FSUB_R            %3, %3, R44, CTRL_ALU(1)
    S_FSUB_R            %4, %4, R44, CTRL_ALU(1)
    S_FSUB_R            %5, %5, R44, CTRL_ALU(4)
    S_FMUL_I            %2, %2, DF2MS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, DF2MS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, DF2MS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %5, %5, DF2MS_F32_LOG2E, CTRL_ALU(4)
    S_FMAX_R            %2, %2, R47, CTRL_ALU(1)
    S_FMAX_R            %3, %3, R47, CTRL_ALU(1)
    S_FMAX_R            %4, %4, R47, CTRL_ALU(1)
    S_FMAX_R            %5, %5, R47, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, %2, %2, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, %3, %3, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, %5, %5, CTRL_WR(4, 2)
    S_FADD_R            R48, %2, %3, CTRL_WAIT(6, 1)
    S_FADD_R            R49, %4, %5, CTRL_WAIT(24, 4)
    S_FADD_R            R48, R48, R49, CTRL_ALU(4)
    S_FADD_R            %7, %7, R48, CTRL_ALU(4)
%endmacro

; Prefetch 1 k4 slice of P[8, 4] and V[4, 128] (5x LDS.64, 0 bank conflicts!)
%macro DF2MS_PV_PREFETCH 6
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

; ============================================================================
; 1. k_df2_ms_gather_f16_sm70
;    Dual-mode non-contiguous row gather into contiguous [B, cols] FP16:
;      mode=0 (Phase 2A): src_f32[ctx_desc[t].src_tap_row, col] -> clamped FP16
;                         ([-65504, +65504] + NaN->0; 0-ULP match to PR #7)
;      mode=1 (Phase 2C): src_f16[mask_map[t], col] -> raw FP16 copy
;    grid = (ceil(cols / 512), B, 1), block = 128 (4w), regs = 32, smem = 0
;      c0[0x160] u64 dst_f16_va
;      c0[0x168] u64 src_va
;      c0[0x170] u64 map_va       (mode=0: Df2CtxTokDesc*; mode=1: u32*)
;      c0[0x178] u64 state_va     (optional: mode=0 -> [+48], mode=1 -> [+16])
;      c0[0x180] u32 cols         (multiple of 4; e.g. 12800 or 5120)
;      c0[0x184] u32 mode         (0=F32->clamped F16, 1=F16->F16)
;      c0[0x188] u32 B_imm        (used when state_va == 0)
; ============================================================================
align 256
k_df2_ms_gather_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; cblk
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t (0..B-1)

    S_MOV_C0            R4, 0x178, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)              ; cols
    S_MOV_C0            R7, 0x184, CTRL_ALU(1)              ; mode
    S_MOV_C0            R8, 0x188, CTRL_ALU(6)              ; B_imm

    S_LOP3_R            R9, R4, R5, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R7, 0, CTRL_ALU(4)      ; P1 = (mode != 0)
    S_ISETP_U32_I       CMP_NE, P0, R9, 0, CTRL_YLD(13)     ; P0 = (state_va != 0)
    S_MOV_I             R10, 16, CTRL_ALU(1)
    S_MOV_I             R11, 48, CTRL_ALU(6)
    S_SEL_R             R10, R10, R11, P1, CTRL_ALU(6)      ; state byte off
    S_IMAD_WIDE_U32_I   R4, R10, 1, R4, CTRL_ALU(6)
    S_LDG_E             R8, R4, 0, CTRL_WR(3, 2), PRED_P0   ; B (bar 3)

    ; col (R3) = (cblk * 128 + tid) * 4
    S_IMAD_I            R3, R1, 128, R0, CTRL_WAIT(7, 6)    ; wait S2R(0..2)
    S_SHL_I             R3, R3, 2, CTRL_ALU(6)              ; col
    S_ISETP_U32_R       CMP_GE, P2, R3, R6, CTRL_WAIT(8, 1) ; col >= cols (wait bar 3)
    S_ISETP_U32_R       CMP_GE, P3, R2, R8, CTRL_YLD(12)    ; t >= B
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)

    ; Load src_row (R9): mode==0 -> map_va[t*32 + 0x14], mode==1 -> map_va[t*4]
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; map_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_SHL_I             R12, R2, 5, CTRL_ALU(1)             ; t * 32
    S_SHL_I             R13, R2, 2, CTRL_ALU(6)             ; t * 4
    S_IADD3_I           R12, R12, 0x14, RZ, CTRL_ALU(6)     ; t*32 + 0x14
    S_SEL_R             R12, R13, R12, P1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 1, R10, CTRL_ALU(6)
    S_LDG_E             R9, R10, 0, CTRL_WR(0, 2)           ; src_row (bar 0)

    ; dst_ptr (R4:5) = dst_f16_va + (t * cols + col) * 2
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)             ; src_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(6)
    S_IMAD_R            R12, R2, R6, R3, CTRL_ALU(6)        ; t*cols + col (2=E,6=E,3=O -> 0 bank)
    S_IMAD_WIDE_U32_I   R4, R12, 2, R4, CTRL_WAIT(1, 6)     ; wait src_row (bar 0)

    ; src_idx (R13) = src_row * cols + col (9=O, 6=E, 3=O -> 0 bank note!)
    S_IMAD_R            R13, R9, R6, R3, CTRL_ALU(6)
    S_BRA               .df2ms_gf_m1, PRED_P1, CTRL_ALU(5)

    ; --- Mode 0: F32 -> clamped FP16 ([-65504, 65504] + NaN->0) ---
    S_IMAD_WIDE_U32_I   R14, R13, 4, R14, CTRL_ALU(6)
    S_LDG_E_128         R16, R14, 0, CTRL_WR(4, 2)          ; R16..19 (bar 4)
    S_MOV_I             R26, DF2MS_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R27, DF2MS_F32_F16_MIN, CTRL_WAIT(16, 6)
    DF2MS_CLAMP_PACK4_F16_COPY R16, R17, R18, R19, R20, R21, R22, R23, R24, R25, R26, R27
    S_STG_E_64          R4, 0, R24, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.df2ms_gf_m1:
    ; --- Mode 1: raw FP16 -> FP16 4-elem copy ---
    S_IMAD_WIDE_U32_I   R14, R13, 2, R14, CTRL_ALU(6)
    S_LDG_E_64          R16, R14, 0, CTRL_WR(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_STG_E_64          R4, 0, R16, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 2. k_df2_qk_norm_rope_ring_ms_sm70
;    Batched multi-slot Phase 2A context 5L K-RMSNorm_128 + NeoX RoPE +
;    per-token slot W=2048 FP16 ring write. 0-ULP match to
;    k_df2_qk_norm_rope_ring_sm70 Mode 2.
;    grid = (20, B_ctx, 1), block = 32 (1w), regs = 48 (MaxR <= R41), smem = 0
;      c0[0x160] u64 fused_in_va   ([B_ctx, 5120] f32)
;      c0[0x168] u64 k_norm_va     ([5, 128] f32 stacked)
;      c0[0x170] u64 rope_cos_va   ([B_ctx, 64] f32, indexed by t)
;      c0[0x178] u64 rope_sin_va   ([B_ctx, 64] f32, indexed by t)
;      c0[0x180] u64 ctx_desc_va   (Df2CtxTokDesc[B_ctx], 32 B stride)
;      c0[0x188] u64 state_va      (optional: [+48] = B_ctx)
;      c0[0x190] u32 B_imm         (fallback B_ctx when state_va == 0)
; ============================================================================
align 256
k_df2_qk_norm_rope_ring_ms_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; l*4 + kh (0..19)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t (0..B_ctx-1)

    S_MOV_C0            R4, 0x188, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R7, 0x190, CTRL_ALU(6)              ; B_imm
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(13)
    S_LDG_E             R7, R4, 48, CTRL_WR(3, 2), PRED_P0  ; B_ctx (bar 3)

    S_WARPSYNC_ALL      CTRL_WAIT(15, 6)                    ; wait S2R(0..2) + B_ctx(3)
    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P1, R1, 20, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; Load Df2CtxTokDesc[t]: kv_ring_k_va (R6:7), kv_ring_v_va (R8:9), pos (R10)
    S_MOV_C0            R40, 0x180, CTRL_ALU(1)             ; ctx_desc_va
    S_MOV_C0            R41, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R2, 32, R40, CTRL_ALU(6)
    S_LDG_E_64          R6,  R40, 0,  CTRL_WR(3, 1)         ; kv_ring_k_va
    S_LDG_E_64          R8,  R40, 8,  CTRL_WR(3, 1)         ; kv_ring_v_va
    S_LDG_E             R10, R40, 16, CTRL_WR(3, 2)         ; pos (bar 3)

    ; Load full 128-dim NeoX RoPE pairs indexed by t (bar 4; R31=sin0, R30=sin1 avoids bank conflicts)
    S_MOV_C0            R34, 0x170, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R35, 0x174, CTRL_ALU(1)
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R37, 0x17c, CTRL_ALU(6)
    S_IMAD_I            R13, R2, 64, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R13, 4, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R13, 4, R36, CTRL_ALU(6)
    S_LDG_E             R28, R34, 0,   CTRL_WR(4, 1)        ; cos0
    S_LDG_E             R29, R34, 128, CTRL_WR(4, 1)        ; cos1
    S_LDG_E             R31, R36, 0,   CTRL_WR(4, 1)        ; sin0
    S_LDG_E             R30, R36, 128, CTRL_WR(4, 2)        ; sin1

    ; l (R11) = cta >> 2 (0..4), kh (R12) = cta & 3 (0..3)
    S_SHF_R_U32_I       R11, R1, 2, CTRL_ALU(1)
    S_LOP3_I            R12, R1, 3, LOP3_AND, CTRL_ALU(6)

    ; K src = fused_in + (t*5120 + l*1024 + kh*128 + lane)*4 (+2048 B = V src)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)             ; k_norm_va ([5, 128])
    S_MOV_C0            R15, 0x16c, CTRL_ALU(6)
    S_IMAD_I            R13, R2,  5120, R0,  CTRL_ALU(4)
    S_IMAD_I            R13, R11, 1024, R13, CTRL_ALU(6)
    S_IMAD_I            R13, R12, 128,  R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R13, 4, R4, CTRL_ALU(1)
    S_IMAD_I            R13, R11, 128, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R13, 4, R14, CTRL_ALU(6)

    S_LDG_E             R16, R4,  0,    CTRL_WR(0, 1)       ; K[0..3] (bar 0)
    S_LDG_E             R17, R4,  128,  CTRL_WR(0, 1)
    S_LDG_E             R18, R4,  256,  CTRL_WR(0, 1)
    S_LDG_E             R19, R4,  384,  CTRL_WR(0, 1)
    S_LDG_E_NC          R20, R14, 0,    CTRL_WR(1, 1)       ; immutable k_norm (bar 1)
    S_LDG_E_NC          R21, R14, 128,  CTRL_WR(1, 1)
    S_LDG_E_NC          R22, R14, 256,  CTRL_WR(1, 1)
    S_LDG_E_NC          R23, R14, 384,  CTRL_WR(1, 1)
    S_LDG_E             R24, R4,  2048, CTRL_WR(2, 1)       ; V[0..3] (bar 2)
    S_LDG_E             R25, R4,  2176, CTRL_WR(2, 1)
    S_LDG_E             R26, R4,  2304, CTRL_WR(2, 1)
    S_LDG_E             R27, R4,  2432, CTRL_WR(2, 2)

    ; Standard * w RMSNorm_128 on K (wait bar 0)
    S_FMUL_R            R32, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R32, R17, R17, R32, CTRL_ALU(6)
    S_FFMA_R            R32, R18, R18, R32, CTRL_ALU(6)
    S_FFMA_R            R32, R19, R19, R32, CTRL_ALU(6)
    DF2MS_WARP_SUM_F32  R32, R33
    S_FMUL_I            R32, R32, DF2MS_F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R32, R32, DF2MS_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R32, R32, CTRL_WR(0, 4)

    S_FMUL_R            R16, R16, R32, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R32, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R32, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    ; Full 128-dim NeoX RoPE (wait cos/sin bar 4 = mask 16)
    S_FMUL_R            R32, R16, R28, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R18, R28, CTRL_ALU(1)
    S_FMUL_R            R38, R17, R29, CTRL_ALU(1)
    S_FMUL_R            R39, R19, R29, CTRL_ALU(6)
    S_FFMA_NEGA_R       R32, R18, R31, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R16, R31, R33, CTRL_ALU(1)
    S_FFMA_NEGA_R       R38, R19, R30, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R17, R30, R39, CTRL_ALU(6)

    ; Ring dst (wait desc bar 3 = mask 8): slot = pos & 2047
    S_LOP3_I            R10, R10, 2047, LOP3_AND, CTRL_WAIT(8, 6)
    S_SHL_I             R13, R11, 11, CTRL_ALU(6)
    S_IADD3_R           R13, R13, R10, RZ, CTRL_ALU(6)
    S_IMAD_I            R13, R13, 4,   R12, CTRL_ALU(6)
    S_IMAD_I            R13, R13, 128, R0,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R13, 2,   R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R13, 2,   R8,  CTRL_ALU(6)

    ; Convert K' -> FP16 & store; wait V bar 2 (mask 4) before reusing bars 0..3
    S_NOP               CTRL_WAIT(4, 1)
    S_F2F_F16_F32       R32, R32, CTRL_WR(0, 1)
    S_F2F_F16_F32       R38, R38, CTRL_WR(1, 1)
    S_F2F_F16_F32       R33, R33, CTRL_WR(2, 1)
    S_F2F_F16_F32       R39, R39, CTRL_WR(3, 4)
    S_STG_E_U16         R6, 0,   R32, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R6, 64,  R38, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R6, 128, R33, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R6, 192, R39, CTRL_RD_WAIT(5, 8, 2)

    S_F2F_F16_F32       R24, R24, CTRL_WR(0, 1)
    S_F2F_F16_F32       R25, R25, CTRL_WR(1, 1)
    S_F2F_F16_F32       R26, R26, CTRL_WR(2, 1)
    S_F2F_F16_F32       R27, R27, CTRL_WR(3, 4)
    S_STG_E_U16         R8, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R8, 64,  R25, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R8, 128, R26, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R8, 192, R27, CTRL_RD_WAIT(5, 8, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3. k_df2_swa_attn_b8_hmma_ms_sm70
;    Batched multi-slot GQA-4 HMMA.884 Split-K FlashDecoding SWA Stage 1
;    (Br=32, Bc=32, D=128, exact 0-ULP match to k_df2_swa_attn_b8_hmma_sm70).
;    grid = (4, active_sk, n_slots), block = 128 (4w), regs = 96, smem = 0x4900
;      c0[0x160] u64 sk_buf_va       (slot u @ +u * sk_slot_stride)
;      c0[0x168] u64 q_blk_f32_va    ([n_slots*8, 2048] f32; slot u @ +u*0x10000)
;      c0[0x170] u64 k_blk_f16_va    ([n_slots*8, 512] f16;  slot u @ +u*0x2000)
;      c0[0x178] u64 v_blk_f16_va    ([n_slots*8, 512] f16;  slot u @ +u*0x2000)
;      c0[0x180] u64 slot_desc_va    (Df2SlotDesc[n_slots], 64 B stride)
;      c0[0x188] u32 n_slots         (1..4; early exit if ctaid.z >= n_slots)
;      c0[0x18c] u32 layer_idx       (0..4; adds layer_idx * 0x200000 to ring VAs)
;      c0[0x190] u32 ring_cap        (0 -> 2048)
;      c0[0x194] u32 split_k         (0 -> 16; early exit if ctaid.y >= split_k)
;      c0[0x198] u32 sk_slot_stride  (bytes per slot SK slab; 0 -> 0x110000)
;      c0[0x19c] u32 flags           (bit 0: is_causal, 0=bidir block)
; ============================================================================
align 256
k_df2_swa_attn_b8_hmma_ms_sm70:
    S_S2R               R64, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R65, SR_CTAID_X, CTRL_WR(1, 1)      ; kh  (0..3)
    S_S2R               R66, SR_CTAID_Y, CTRL_WR(2, 1)      ; sk  (0..split_k-1)
    S_S2R               R67, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)
    S_S2R               R85, SR_CTAID_Z, CTRL_WR(4, 2)      ; u   (0..n_slots-1)

    S_MOV_C0            R44, 0x188, CTRL_ALU(1)             ; n_slots
    S_MOV_C0            R83, 0x190, CTRL_ALU(1)             ; ring_cap (0 -> 2048)
    S_MOV_C0            R68, 0x194, CTRL_ALU(1)             ; split_k  (0 -> 16)
    S_MOV_C0            R70, 0x19c, CTRL_ALU(6)             ; flags
    S_ISETP_U32_I       CMP_NE, P1, R83, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R68, 0, CTRL_ALU(1)
    S_LOP3_I            R70, R70, 1, LOP3_AND, CTRL_YLD(12)
    S_SEL_I             R83, R83, 2048, P1, CTRL_ALU(1)     ; W
    S_SEL_I             R68, R68, 16,   P2, CTRL_WAIT(31, 6) ; split_k; wait S2R(0..4)

    S_ISETP_U32_R       CMP_GE, P0, R85, R44, CTRL_ALU(1)   ; u >= n_slots
    S_ISETP_U32_R       CMP_GE, P1, R66, R68, CTRL_YLD(12)  ; sk >= split_k
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; Read Df2SlotDesc[u] via coherent LDG.E
    S_MOV_C0            R44, 0x180, CTRL_ALU(1)             ; slot_desc_va
    S_MOV_C0            R45, 0x184, CTRL_ALU(1)
    S_MOV_C0            R46, 0x18c, CTRL_ALU(6)             ; layer_idx
    S_IMAD_WIDE_U32_I   R44, R85, 64, R44, CTRL_ALU(6)
    S_LDG_E_64          R48, R44, 0,  CTRL_WR(0, 1)         ; kv_ring_k_va
    S_LDG_E_64          R50, R44, 8,  CTRL_WR(0, 1)         ; kv_ring_v_va
    S_LDG_E             R86, R44, 16, CTRL_WR(1, 1)         ; ctx_len s_u
    S_LDG_E             R69, R44, 20, CTRL_WR(1, 2)         ; b_blk (0 -> 8)

    ; Add layer_idx * 0x200000 and stash {ring_k_va, ring_v_va} in SMEM[0x4800..0x480F] (tid==0)
    S_ISETP_U32_I       CMP_EQ, P4, R64, 0, CTRL_WAIT(1, 1) ; wait ring VAs (bar 0)
    S_IMAD_WIDE_U32_I   R48, R46, 0x200000, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R46, 0x200000, R50, CTRL_YLD(12)
    S_STS_128           RZ, DF2MS_SMEM_RING_KV, R48, CTRL_RD(5, 2), PRED_P4

    ; Finalize B = clamp(b_blk ? b_blk : 8, 1..8) after waiting bar 1 + STS bar 5
    S_ISETP_U32_I       CMP_NE, P3, R69, 0, CTRL_WAIT_YLD(34, 13)
    S_SEL_I             R69, R69, 8, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P3, R69, 8, CTRL_YLD(13)
    S_SEL_I             R69, R69, 8, P3, CTRL_ALU(6)

    ; Exact stock SWA window: lo = (s > W-1) ? (s - (W-1)) : 0; n_ctx = s - lo
    S_IADD3_I           R48, R83, -1, RZ, CTRL_ALU(6)
    S_ISUB_R            R50, R86, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P0, R86, R48, CTRL_YLD(13)
    S_SEL_I             R50, R50, 0, P0, CTRL_ALU(6)        ; lo
    S_ISUB_R            R51, R86, R50, CTRL_ALU(6)          ; n_ctx

    ; chunk = max(16, ceil(n_ctx / split_k))
    S_ISETP_U32_I       CMP_NE, P0, R68, 16, CTRL_YLD(13)
    S_BRA               .df2ms_swa_div_sk, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R52, R51, 15, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R52, R52, 4, CTRL_ALU(6)
    S_BRA               .df2ms_swa_chk_cl, PRED_PT, CTRL_ALU(5)

.df2ms_swa_div_sk:
    S_IADD3_R           R53, R51, R68, RZ, CTRL_ALU(6)
    S_IADD3_I           R53, R53, -1, RZ, CTRL_ALU(6)
    DF2MS_UDIVMOD       sk, R53, R68, R52, R54, R55, R56

.df2ms_swa_chk_cl:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R52, 16, CTRL_YLD(13)
    S_SEL_I             R52, R52, 16, P0, CTRL_ALU(6)       ; chunk >= 16

    ; p_start (R80) = lo + sk * chunk; p_end (R81) = min(s, p_start + chunk)
    S_MOV_R             R53, R50, CTRL_ALU(6)
    S_IMAD_R            R80, R66, R52, R53, CTRL_ALU(6)
    S_IADD3_R           R81, R80, R52, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R81, R81, R86, CTRL_ALU(6)

    ; Fast CTA-wide exit for inactive splits: (sk != 0) && (p_start >= s)
    S_ISETP_U32_I       CMP_NE, P0, R66, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R80, R86, CTRL_YLD(13)
    S_BRA               .df2ms_swa_go, PRED_NP0, CTRL_ALU(5)
    S_EXIT              PRED_P1, CTRL_ALU(4)

.df2ms_swa_go:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    %assign _oi 0
    %rep 32
        S_MOV_I         _oi, DF2MS_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R40, DF2MS_F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R41, DF2MS_F32_ZERO,    CTRL_ALU(1)
    S_MOV_I             R42, DF2MS_F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R43, DF2MS_F32_ZERO,    CTRL_ALU(1)

    ; slot_tile (R82) = p_start % W (fast mask for pow2 W=2048)
    S_IADD3_I           R52, R83, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R53, R83, R52, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R53, 0, CTRL_YLD(13)
    S_BRA               .df2ms_swa_modw, PRED_P0, CTRL_ALU(5)
    S_LOP3_R            R82, R80, R52, LOP3_AND, CTRL_ALU(6)
    S_BRA               .df2ms_swa_moddn, PRED_PT, CTRL_ALU(5)

.df2ms_swa_modw:
    S_MOV_R             R53, R80, CTRL_ALU(6)
    DF2MS_UDIVMOD       rw, R53, R83, R54, R82, R55, R56

.df2ms_swa_moddn:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; Pack meta into R84: tid[6:0], kh[8:7], B[12:9], is_causal[13], in_blk[14]=0
    S_SHL_I             R52, R65, 7, CTRL_ALU(1)
    S_SHL_I             R53, R69, 9, CTRL_ALU(1)
    S_SHL_I             R54, R70, 13, CTRL_ALU(6)
    S_LOP3_R            R84, R64, R52, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R84, R84, R53, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R84, R84, R54, LOP3_OR, CTRL_ALU(1)

    ; Precompute XOR-swizzled SMEM bases (R87..R93, max_way=1 = 0 bank conflicts!)
    S_SHF_R_U32_I       R71, R64, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R72, R67, 2, CTRL_ALU(1)
    S_LOP3_I            R73, R67, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R74, R67, 4, CTRL_ALU(6)
    S_LOP3_I            R72, R72, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R73, R74, 4, R73, CTRL_ALU(6)

    S_IMAD_I            R87, R71, 0x800, RZ, CTRL_ALU(6)
    S_IMAD_I            R87, R73, 144, R87, CTRL_ALU(1)

    S_IMAD_I            R52, R72, 8, R73, CTRL_ALU(1)
    S_LOP3_I            R53, R67, 7, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R54, R74, 2, CTRL_ALU(6)
    S_LOP3_R            R53, R53, R54, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R52, R52, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R88, R53, 16, R52, CTRL_ALU(6)
    S_IADD3_I           R88, R88, 0x2000, RZ, CTRL_ALU(1)

    S_LOP3_I            R52, R67, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R53, R67, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R54, R67, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R54, R54, 2, CTRL_ALU(1)
    S_IMAD_I            R55, R72, 2, R74, CTRL_ALU(6)
    S_LOP3_R            R53, R53, R54, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R55, R55, R53, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R52, R52, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R89, R55, 8, R52, CTRL_ALU(6)
    S_IADD3_I           R89, R89, 0x2000, RZ, CTRL_ALU(1)

    S_LOP3_I            R52, R67, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R52, R74, 4, R52, CTRL_ALU(6)
    S_SHF_R_U32_I       R53, R52, 2, CTRL_ALU(1)
    S_LOP3_I            R54, R52, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R54, R54, 1, CTRL_ALU(1)
    S_SHL_I             R55, R72, 1, CTRL_ALU(6)
    S_LOP3_R            R53, R53, R54, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R55, R55, R53, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R56, R67, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R56, R56, 1, CTRL_ALU(1)
    S_IMAD_I            R90, R71, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            R90, R52, 64, R90, CTRL_ALU(6)
    S_IMAD_I            R90, R55, 8, R90, CTRL_ALU(6)
    S_IADD3_R           R90, R90, R56, RZ, CTRL_ALU(6)
    S_IADD3_I           R90, R90, 0x4000, RZ, CTRL_ALU(1)

    S_SHF_R_U32_I       R53, R73, 2, CTRL_ALU(1)
    S_LOP3_I            R54, R73, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R54, R54, 1, CTRL_ALU(6)
    S_LOP3_R            R53, R53, R54, LOP3_OR, CTRL_ALU(6)
    S_IMAD_I            R91, R71, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            R91, R73, 64, R91, CTRL_ALU(6)
    S_IMAD_I            R91, R53, 8, R91, CTRL_ALU(6)
    S_IADD3_I           R91, R91, 0x4000, RZ, CTRL_ALU(1)

    S_SHF_R_U32_I       R52, R64, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R64, 3, CTRL_ALU(1)
    S_LOP3_I            R54, R64, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R53, R53, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R55, R54, R52, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R92, R53, 0x1000, RZ, CTRL_ALU(6)
    S_IMAD_I            R92, R52, 128, R92, CTRL_ALU(6)
    S_IMAD_I            R92, R55, 16, R92, CTRL_ALU(6)
    S_IADD3_I           R92, R92, 0x2000, RZ, CTRL_ALU(1)

    S_LOP3_I            R55, R52, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R56, R52, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R55, R55, R53, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R56, R56, 2, CTRL_ALU(1)
    S_SHL_I             R57, R54, 1, CTRL_ALU(6)
    S_LOP3_R            R55, R55, R56, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R57, R57, R55, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_I            R93, R53, 0x1000, RZ, CTRL_ALU(6)
    S_IMAD_I            R93, R52, 128, R93, CTRL_ALU(6)
    S_IMAD_I            R93, R57, 8, R93, CTRL_ALU(6)
    S_IADD3_I           R93, R93, 0x2000, RZ, CTRL_ALU(1)

    ; Load Q[u, 0..B-1, 4, 128] FP32 * inv_sqrt(128) -> FP16 smem_Q (slot u @ +u*0x10000)
    S_IMAD_I            R55, R65, 4, R71, CTRL_ALU(1)
    S_LOP3_I            R56, R67, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R57, R74, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R57, R55, 128, R57, CTRL_ALU(6)
    S_IMAD_I            R57, R56, 8, R57, CTRL_ALU(6)
    S_MOV_C0            R60, 0x168, CTRL_ALU(1)
    S_MOV_C0            R61, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R85, 0x10000, R60, CTRL_ALU(6) ; + u * 8 * 2048 * 4
    S_IMAD_WIDE_U32_I   R60, R57, 4, R60, CTRL_ALU(1)
    S_IMAD_I            R58, R71, 0x800, RZ, CTRL_ALU(6)
    S_IMAD_I            R58, R53, 0x400, R58, CTRL_ALU(1)
    S_MOV_I             R59, 0, CTRL_ALU(1)
    S_MOV_I             R62, DF2MS_F32_INV_SQRT128, CTRL_ALU(1)
    S_MOV_I             R63, 1, CTRL_ALU(6)

.df2ms_swa_qlp:
    S_IADD3_R           R55, R59, R74, RZ, CTRL_ALU(6)
    S_MOV_I             R44, 0, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(1)
    S_MOV_I             R46, 0, CTRL_ALU(1)
    S_MOV_I             R47, 0, CTRL_ALU(1)
    S_MOV_I             R48, 0, CTRL_ALU(1)
    S_MOV_I             R49, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(1)
    S_MOV_I             R51, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R55, R69, CTRL_YLD(13)
    S_LDG_E_128         R44, R60, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R48, R60, 16, CTRL_WR(1, 2), PRED_P0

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
    S_IMAD_WIDE_U32_I   R60, R63, 16384, R60, CTRL_WAIT(16, 1)
    S_IADD3_I           R59, R59, 2, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R59, 8, CTRL_YLD(13)
    S_BRA               .df2ms_swa_qlp, PRED_P1, CTRL_ALU(5)

    ; Publishes both smem_Q AND SMEM[DF2MS_SMEM_RING_KV] to all warps!
    S_BAR_SYNC          CTRL_ALU(6)

; --- Hot KV Tile Loop (strictly <= 450 slots << 768 12 KiB L0I$ Law 5!) ---
.df2ms_swa_ctxlp:
    S_ISETP_U32_R       CMP_GE, P0, R80, R81, CTRL_YLD(13)
    S_BRA               .df2ms_swa_blkchk, PRED_P0, CTRL_ALU(5)

    S_LDS_128           R36, RZ, DF2MS_SMEM_RING_KV, CTRL_WR(2, 1) ; ring_k (R36:37), ring_v (R38:39)
    S_LOP3_I            R32, R84, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R84, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R84, 7, CTRL_ALU(6)
    S_LOP3_I            R33, R33, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 3, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R32, R32, 3, CTRL_ALU(6)
    S_IMAD_I            R32, R34, 128, R32, CTRL_WAIT(4, 6) ; wait ring VAs bar 2!

    DF2MS_LOAD_KV_PASS  0, 44, 64, 0
    DF2MS_LOAD_KV_PASS  1, 48, 68, 16
    DF2MS_LOAD_KV_PASS  2, 52, 72, 16
    DF2MS_LOAD_KV_PASS  3, 56, 76, 16

    S_LOP3_I            R34, R92, 64, LOP3_XOR, CTRL_WAIT(17, 6)
    S_STS_128           R92, 0x000, R44, CTRL_RD(4, 1)
    S_STS_128           R34, 0x400, R48, CTRL_RD(4, 1)
    S_STS_128           R92, 0x800, R52, CTRL_RD(4, 1)
    S_STS_128           R34, 0xc00, R56, CTRL_RD(4, 2)
    S_BAR_SYNC          CTRL_WAIT(16, 6)

.df2ms_swa_tbody:
    %assign _si 32
    %rep 8
        S_MOV_I         _si, DF2MS_F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep

    S_MOV_I             R60, 0, CTRL_ALU(6)
.df2ms_swa_qklp:
    S_LOP3_R            R61, R87, R60, LOP3_XOR, CTRL_WAIT(4, 1)
    S_LOP3_R            R62, R88, R60, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R44, R61, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R48, R62, 0x000, CTRL_WR(0, 1)
    S_LDS_128           R52, R61, 0x400, CTRL_WR(1, 1)
    S_LDS_128           R56, R62, 0x1000, CTRL_WR(1, 2)

    DF2MS_HMMA_RC4      32, 44, 48, CTRL_WAIT(1, 2), CTRL_ALU(2)
    DF2MS_HMMA_RC4      32, 46, 50, CTRL_ALU(2),     CTRL_ALU(2)
    DF2MS_HMMA_RC4      32, 52, 56, CTRL_WAIT(2, 2), CTRL_ALU(2)
    DF2MS_HMMA_RC4      32, 54, 58, CTRL_ALU(2),     CTRL_RD(2, 2)

    S_IADD3_I           R60, R60, 16, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R60, 128, CTRL_YLD(13)
    S_BRA               .df2ms_swa_qklp, PRED_P0, CTRL_ALU(5)

    S_SHF_R_U32_I       R47, R84, 14, CTRL_WAIT(12, 1)
    S_SHF_R_U32_I       R45, R84, 9,  CTRL_ALU(1)
    S_IADD3_I           R48, R80, 31, RZ, CTRL_ALU(6)
    S_LOP3_I            R47, R47, 1,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R45, R45, 15, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R47, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R48, R81, CTRL_YLD(13)
    S_BRA               .df2ms_swa_mslow, PRED_P0, CTRL_ALU(5)
    S_BRA               .df2ms_swa_mslow, PRED_P1, CTRL_ALU(5)

    S_IADD3_R           R49, R86, R45, RZ, CTRL_ALU(6)
    S_IADD3_I           R49, R49, -1, RZ, CTRL_ALU(6)
    S_ISUB_R            R49, R49, R80, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R49, R83, CTRL_YLD(13)
    S_BRA               .df2ms_swa_mdone, PRED_P2, CTRL_ALU(5)

.df2ms_swa_mslow:
    S_LOP3_I            R44, R84, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R84, 13, CTRL_ALU(6)
    S_LOP3_I            R46, R46, 1,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R48, R44, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R52, R44, 4,  CTRL_ALU(1)
    S_LOP3_I            R53, R44, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R54, R44, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R48, R52, 4, R48, CTRL_ALU(1)
    S_IMAD_I            R50, R53, 2, R54, CTRL_ALU(6)
    S_IADD3_I           R49, R48, 2, RZ, CTRL_ALU(1)
    S_MOV_I             R51, DF2MS_F32_NEG_INF, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R47, 0, CTRL_YLD(13)
    S_BRA               .df2ms_swa_mblk, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R52, R86, R48, RZ, CTRL_ALU(1)
    S_IADD3_R           R53, R86, R49, RZ, CTRL_ALU(6)
    DF2MS_MASK_CTX_COL  0, R32, R34
    DF2MS_MASK_CTX_COL  1, R33, R35
    DF2MS_MASK_CTX_COL  4, R36, R38
    DF2MS_MASK_CTX_COL  5, R37, R39
    S_BRA               .df2ms_swa_mdone, PRED_PT, CTRL_ALU(5)

.df2ms_swa_mblk:
    S_IADD3_I           R52, R48, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R49, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R52, R52, R45, CTRL_ALU(1)
    S_IMIN_U32_R        R53, R53, R45, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R46, 0, CTRL_YLD(13)
    S_SEL_R             R52, R52, R45, P0, CTRL_ALU(1)
    S_SEL_R             R53, R53, R45, P0, CTRL_ALU(6)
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
        S_FSEL_R          _r1, R51, _r1, P1, CTRL_ALU(6)
        %assign _bo (_bo + 1)
    %endrep

.df2ms_swa_mdone:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    DF2MS_SOFTMAX_ROW   r0, R32, R33, R36, R37, R40, R41, 0
    DF2MS_SOFTMAX_ROW   r1, R34, R35, R38, R39, R42, R43, 2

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

    S_BAR_SYNC          CTRL_WAIT(48, 6)

    S_LOP3_I            R52, R93, 8, LOP3_XOR, CTRL_ALU(6)
    S_STS_64            R93, 0x000, R64, CTRL_RD(4, 1)
    S_STS_64            R52, 0x000, R66, CTRL_RD(4, 1)
    S_STS_64            R93, 0x400, R68, CTRL_RD(4, 1)
    S_STS_64            R52, 0x400, R70, CTRL_RD(4, 1)
    S_STS_64            R93, 0x800, R72, CTRL_RD(4, 1)
    S_STS_64            R52, 0x800, R74, CTRL_RD(4, 1)
    S_STS_64            R93, 0xc00, R76, CTRL_RD(4, 1)
    S_STS_64            R52, 0xc00, R78, CTRL_RD(4, 2)

    S_LOP3_I            R32, R89, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R33, R89, 8,  LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R34, R89, 72, LOP3_XOR, CTRL_ALU(6)
    S_IADD3_I           R33, R33, 0x1000, RZ, CTRL_ALU(1)
    S_IADD3_I           R34, R34, 0x1000, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    DF2MS_PV_PREFETCH   0, 44, 46, R35, 0, 0
    %assign _k4 0
    %rep 8
        %if _k4 < 7
            %if (_k4 & 1) == 0
                %if _k4 == 0
                    DF2MS_PV_PREFETCH (_k4+1), 64, 66, R36, 1, 0
                %else
                    DF2MS_PV_PREFETCH (_k4+1), 64, 66, R36, 1, 8
                %endif
            %else
                DF2MS_PV_PREFETCH (_k4+1), 44, 46, R35, 0, 4
            %endif
        %endif
        %if (_k4 & 1) == 0
            DF2MS_HMMA_RR4 0,  44, 46, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
            DF2MS_HMMA_RR4 8,  44, 48, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            DF2MS_HMMA_RR4 16, 44, 50, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            %if _k4 < 6
                DF2MS_HMMA_RR4 24, 44, 52, CTRL_ALU(2), CTRL_RD(2, 2)
            %else
                DF2MS_HMMA_RR4 24, 44, 52, CTRL_ALU(2), CTRL_ALU(2)
            %endif
        %else
            DF2MS_HMMA_RR4 0,  64, 66, CTRL_WAIT(2, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
            DF2MS_HMMA_RR4 8,  64, 68, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            DF2MS_HMMA_RR4 16, 64, 70, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            %if _k4 < 7
                DF2MS_HMMA_RR4 24, 64, 72, CTRL_ALU(2), CTRL_RD(3, 2)
            %else
                DF2MS_HMMA_RR4 24, 64, 72, CTRL_ALU(2), CTRL_WR(3, 2)
            %endif
        %endif
        %assign _k4 (_k4 + 1)
    %endrep

    S_SHF_R_U32_I       R47, R84, 14, CTRL_WAIT(12, 6)
    S_LOP3_I            R47, R47, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R47, 0, CTRL_YLD(13)
    S_BRA               .df2ms_swa_ep, PRED_P0, CTRL_ALU(5)

    S_IADD3_I           R80, R80, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R82, R82, 32, RZ, CTRL_ALU(6)
.df2ms_swa_swrap:
    S_ISETP_U32_R       CMP_GE, P1, R82, R83, CTRL_YLD(13)
    S_ISUB_R            R82, R82, R83, CTRL_ALU(6), PRED_P1
    S_BRA               .df2ms_swa_swrap, PRED_P1, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .df2ms_swa_ctxlp, PRED_PT, CTRL_ALU(5)

; --- Phase B: Split 0 ONLY attends B (1..8) ephemeral draft block tokens ---
.df2ms_swa_blkchk:
    S_S2R               R44, SR_CTAID_Y, CTRL_WR(0, 2)
    S_ISETP_U32_I       CMP_NE, P0, R44, 0, CTRL_WAIT_YLD(1, 13)
    S_BRA               .df2ms_swa_ep, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R84, R84, 0x4000, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R32, R84, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R84, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R84, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R84, 9,  CTRL_ALU(6)
    S_LOP3_I            R33, R33, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R32, R32, 3,  CTRL_ALU(6)
    S_IMAD_I            R32, R34, 128, R32, CTRL_ALU(6)
    S_IMAD_I            R32, R33, 512, R32, CTRL_ALU(1)
    S_MOV_C0            R60, 0x170, CTRL_ALU(1)             ; k_blk_f16_va
    S_MOV_C0            R61, 0x174, CTRL_ALU(1)
    S_MOV_C0            R62, 0x178, CTRL_ALU(1)             ; v_blk_f16_va
    S_MOV_C0            R63, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R85, 0x2000, R60, CTRL_ALU(1)  ; + u * 8 * 512 * 2
    S_IMAD_WIDE_U32_I   R62, R85, 0x2000, R62, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R32, 2, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R32, 2, R62, CTRL_ALU(1)

    %assign _zi 0
    %rep 16
        S_MOV_I         (44+_zi), 0, CTRL_ALU(1)
        S_MOV_I         (64+_zi), 0, CTRL_ALU(1)
        %assign _zi (_zi + 1)
    %endrep
    S_ISETP_U32_R       CMP_LT, P1, R33, R35, CTRL_YLD(13)
    S_LDG_E_128         R44, R60, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1), PRED_P1
    S_LDG_E_128         R64, R62, 0, CTRL_WR_RD_WAIT(5, 4, 0, 2), PRED_P1

    S_LOP3_I            R34, R92, 64, LOP3_XOR, CTRL_WAIT(17, 6)
    S_STS_128           R92, 0x000, R44, CTRL_RD(4, 1)
    S_STS_128           R34, 0x400, R48, CTRL_RD(4, 1)
    S_STS_128           R92, 0x800, R52, CTRL_RD(4, 1)
    S_STS_128           R34, 0xc00, R56, CTRL_RD(4, 2)
    S_BAR_SYNC          CTRL_WAIT(16, 6)
    S_BRA               .df2ms_swa_tbody, PRED_PT, CTRL_ALU(5)

; --- Epilogue ---
.df2ms_swa_ep:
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

    S_S2R               R46, SR_CTAID_Y, CTRL_WR(0, 1)      ; sk
    S_MOV_C0            R47, 0x194, CTRL_ALU(1)             ; split_k (0 -> 16)
    S_MOV_C0            R59, 0x198, CTRL_ALU(1)             ; sk_slot_stride (0 -> 0x110000)
    S_LOP3_I            R48, R84, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R49, R84, 5,  CTRL_ALU(1)
    S_SHF_R_U32_I       R50, R84, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       R51, R84, 9,  CTRL_ALU(6)
    S_LOP3_I            R49, R49, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R50, R50, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R51, R51, 15, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R47, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R59, 0, CTRL_YLD(12)
    S_SEL_I             R47, R47, 16, P0, CTRL_ALU(1)
    S_SEL_I             R59, R59, 0x110000, P1, CTRL_ALU(1)
    S_IMAD_I            R50, R50, 4, R49, CTRL_ALU(1)       ; qh

    S_LOP3_I            R52, R48, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R53, R48, 4,  CTRL_ALU(1)
    S_LOP3_I            R54, R48, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R55, R48, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R52, R53, 4, R52, CTRL_ALU(1)       ; i0
    S_IMAD_I            R54, R54, 2, R55, CTRL_ALU(6)       ; col0
    S_IADD3_I           R53, R52, 2, RZ, CTRL_ALU(6)        ; i1

    S_IMAD_I            R56, R50, 8, R52, CTRL_ALU(1)
    S_IMAD_I            R57, R50, 8, R53, CTRL_WAIT(1, 6)   ; wait sk bar 0
    S_IMAD_R            R56, R56, R47, R46, CTRL_ALU(1)     ; slot0
    S_IMAD_R            R57, R57, R47, R46, CTRL_ALU(6)     ; slot1

    ; sk_base (R64:65) = sk_buf_va + u * sk_slot_stride
    S_MOV_C0            R64, 0x160, CTRL_ALU(1)
    S_MOV_C0            R65, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R64, R85, R59, R64, CTRL_ALU(6)
    S_MOV_R             R60, R64, CTRL_ALU(1)
    S_MOV_R             R61, R65, CTRL_ALU(1)
    S_MOV_R             R62, R64, CTRL_ALU(1)
    S_MOV_R             R63, R65, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R60, R56, 512, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R57, 512, R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R64, R47, 0x10000, R64, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R60, R54, 4, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R54, 4, R62, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R66, R57, 8, R64, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R64, R56, 8, R64, CTRL_ALU(6)

    S_LOP3_I            R58, R48, 14, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R52, R51, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R53, R51, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R58, 0,   CTRL_YLD(13)

    %assign _dp 0
    %rep 4
        %assign _ob (_dp * 8)
        %assign _doff (_dp * 128)
        S_STG_E_64      R60, (_doff + 0),  (_ob + 0), CTRL_RD(5, 1), PRED_P0
        S_STG_E_64      R60, (_doff + 16), (_ob + 4), CTRL_RD(5, 1), PRED_P0
        S_STG_E_64      R62, (_doff + 0),  (_ob + 2), CTRL_RD(5, 1), PRED_P1
        %if _dp < 3
            S_STG_E_64  R62, (_doff + 16), (_ob + 6), CTRL_RD(5, 1), PRED_P1
        %else
            S_STG_E_64  R62, (_doff + 16), (_ob + 6), CTRL_RD(5, 2), PRED_P1
        %endif
        %assign _dp (_dp + 1)
    %endrep

    S_BRA               .df2ms_swa_exit, PRED_NP4, CTRL_ALU(5)
    S_STG_E_64          R64, 0, R40, CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R66, 0, R42, CTRL_RD(5, 2), PRED_P1

.df2ms_swa_exit:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 4. k_df2_swa_attn_b8_splitk_red_ms_sm70
;    Batched multi-slot Split-K=16 SWA Stage 2 log-sum-exp reducer with direct
;    clamped FP16 ([-65504, 65504] + NaN->0) and optional FP32 output.
;    0-ULP bit-exact match to k_df2_swa_attn_b8_splitk_red_sm70.
;    grid = (16, 8, n_slots), block = 32 (1w), regs = 48 (MaxR <= R42), smem = 0
;      c0[0x160] u64 out_f32_va      (optional [n_slots*8, 2048] f32; 0=skip)
;      c0[0x168] u64 out_f16_va      (optional [n_slots*8, 2048] f16; 0=skip)
;      c0[0x170] u64 sk_buf_va       (slot u @ +u * sk_slot_stride)
;      c0[0x178] u64 slot_desc_va    (Df2SlotDesc[n_slots], 64 B stride)
;      c0[0x180] u32 n_slots         (1..4)
;      c0[0x184] u32 sk_slot_stride  (0 -> 0x110000)
; ============================================================================
align 256
k_df2_swa_attn_b8_splitk_red_ms_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; qh   (0..15)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; i    (0..7)
    S_S2R               R16, SR_CTAID_Z, CTRL_WR(3, 2)      ; u    (0..n_slots-1)

    S_MOV_C0            R4, 0x178, CTRL_ALU(1)              ; slot_desc_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x180, CTRL_ALU(1)              ; n_slots
    S_MOV_C0            R17, 0x184, CTRL_ALU(6)             ; sk_slot_stride
    S_ISETP_U32_I       CMP_NE, P1, R17, 0, CTRL_WAIT_YLD(15, 13)
    S_SEL_I             R17, R17, 0x110000, P1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P0, R16, R6, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Read s_u (R3) & b_u (R7) from Df2SlotDesc[u]
    S_IMAD_WIDE_U32_I   R4, R16, 64, R4, CTRL_ALU(6)
    S_LDG_E             R3, R4, 16, CTRL_WR(0, 1)           ; ctx_len s_u
    S_LDG_E             R7, R4, 20, CTRL_WR(0, 2)           ; b_blk (0 -> 8)

    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_WAIT_YLD(1, 13)
    S_SEL_I             R7, R7, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P0, R7, 8, CTRL_YLD(13)
    S_SEL_I             R7, R7, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_YLD(13)    ; i >= b_u?
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Exact same lo & chunk as Stage 1 (W=2048, split_k=16)
    S_IADD3_I           R4, R3, -2047, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P0, R3, 2047, CTRL_YLD(13)
    S_SEL_I             R4, R4, 0, P0, CTRL_ALU(6)          ; lo
    S_ISUB_R            R5, R3, R4, CTRL_ALU(6)             ; n_ctx
    S_IADD3_I           R5, R5, 15, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R5, 4,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GE, P0, R5, 16, CTRL_YLD(13)
    S_SEL_I             R5, R5, 16, P0, CTRL_ALU(6)         ; chunk (16..128)

    ; slot_base (R6) = (qh * 8 + i) * 16
    S_IMAD_I            R6, R1, 8, R2, CTRL_ALU(6)
    S_SHL_I             R6, R6, 4, CTRL_ALU(6)

    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; sk_buf_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_I             R15, 1, CTRL_ALU(1)
    S_MOV_I             R12, 0x100000, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R8, R16, R17, R8, CTRL_ALU(6)       ; + u * sk_slot_stride
    S_MOV_R             R10, R8, CTRL_ALU(1)
    S_MOV_R             R11, R9, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R8,  R6,  512, R8,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R0,  16,  R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R15, R12, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R6,  8,   R10, CTRL_ALU(6)

    ; Init from Split 0 (always active)
    S_LDG_E_128         R36, R8,  0, CTRL_WR(0, 1)
    S_LDG_E_64          R40, R10, 0, CTRL_WR(1, 2)
    S_IADD3_R           R13, R4, R5, RZ, CTRL_WAIT(3, 1)
    S_MOV_I             R14, 1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R15, 512, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 8,   R10, CTRL_ALU(6)

.df2ms_red_lp:
    S_ISETP_U32_I       CMP_GE, P0, R14, 16, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R13, R3, CTRL_YLD(13)
    S_BRA               .df2ms_red_dn, PRED_P0, CTRL_ALU(5)
    S_BRA               .df2ms_red_dn, PRED_P1, CTRL_ALU(5)

    S_LDG_E_64          R24, R10, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R8,  0, CTRL_WR(1, 2)

    S_FMAX_R            R26, R40, R24, CTRL_WAIT(1, 6)
    S_FSUB_R            R27, R40, R26, CTRL_ALU(1)
    S_FSUB_R            R28, R24, R26, CTRL_ALU(6)
    S_FMUL_I            R27, R27, DF2MS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R28, R28, DF2MS_F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(3, 4)

    S_MOV_R             R40, R26, CTRL_WAIT(14, 1)
    S_FMUL_R            R41, R41, R27, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R27, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R27, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R27, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R27, CTRL_ALU(1)
    S_MOV_R             R29, R28, CTRL_ALU(6)

    S_FFMA_R            R41, R25, R28, R41, CTRL_ALU(1)
    S_FFMA_R            R36, R20, R29, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R21, R28, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R22, R29, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R23, R28, R39, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R8,  R15, 512, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R15, 8,   R10, CTRL_ALU(1)
    S_IADD3_R           R13, R13, R5,  RZ,  CTRL_ALU(1)
    S_IADD3_I           R14, R14, 1,   RZ,  CTRL_ALU(6)
    S_BRA               .df2ms_red_lp, PRED_PT, CTRL_ALU(5)

.df2ms_red_dn:
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(0, 4)
    S_FMUL_R            R36, R36, R41, CTRL_WAIT(1, 1)
    S_FMUL_R            R37, R37, R41, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R41, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R41, CTRL_ALU(6)

    ; elem_off (R12) = (u*8 + i)*2048 + qh*128 + lane*4
    S_IMAD_I            R12, R16, 8,    R2,  CTRL_ALU(6)
    S_IMAD_I            R12, R12, 2048, RZ,  CTRL_ALU(6)
    S_IMAD_I            R12, R1,  128,  R12, CTRL_ALU(6)
    S_IMAD_I            R12, R0,  4,    R12, CTRL_ALU(6)

    ; Optional FP32 store
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_BRA               .df2ms_red_f16, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R36, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.df2ms_red_f16:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_MOV_I             R28, DF2MS_F32_F16_MAX, CTRL_ALU(1)
    S_MOV_I             R29, DF2MS_F32_F16_MIN, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R12, 2, R4, CTRL_ALU(6)
    DF2MS_CLAMP_PACK4_F16_COPY R36, R37, R38, R39, R20, R21, R22, R23, R24, R25, R28, R29
    S_STG_E_64          R4, 0, R24, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 5. k_df2_selector_walk_ms_sm70
;    GPU-0 parallel multi-slot forward Markov selector walk (1 CTA per slot u).
;    0-ULP bit-exact match to k_df2_selector_walk_fast_sm70 on [0..n_steps]!
;    grid = (n_slots, 1, 1), block = 256 (8w), regs = 48 (MaxR <= R45), smem = 0x1000
;    SMEM layout:
;      0x000..0x1BF (448B): unary[n_steps, 16] f32
;      0x1C0..0x37F (448B): cand[n_steps, 16]  u32
;      0x600..0x7FF (512B): wsum[16, 8]        f32
;      0x800 (4B): pred_tok    u32
;      0x804 (4B): out_off     u32
;      0x808 (4B): n_steps     u32 (0..7)
;      0x80C (4B): h_sk_stride u32 (n_mask * 1024 bytes)
;    cbuf0 ABI:
;      c0[0x160] u64 out_verify_ids_va
;      c0[0x168] u64 unary_va          ([n_mask, 16] f32)
;      c0[0x170] u64 cand_id_va        ([n_mask, 16] u32)
;      c0[0x178] u64 h_proj_va         ([h_proj_sk, n_mask, 256] f32)
;      c0[0x180] u64 pred_cb_va        (planar Q8_0 [vocab_size, 256])
;      c0[0x188] u64 succ_emb_va       ([n_mask, 16, 256] f32)
;      c0[0x190] u64 slot_desc_va      (Df2SlotDesc[n_slots], 64 B stride)
;      c0[0x198] u32 vocab_size        (248320)
;      c0[0x19c] u32 n_slots           (1..4)
;      c0[0x1a0] u32 h_proj_sk         (0/1 = single-split, 10 = fast tree-sum, else loop)
;      c0[0x1a4] u32 n_mask            (0 -> 7; split stride = n_mask * 1024 B)
; ============================================================================
align 256
k_df2_selector_walk_ms_sm70:
    S_S2R               R36, SR_TID_X,   CTRL_WR(0, 1)      ; r (0..255)
    S_S2R               R37, SR_LANEID,  CTRL_WR(1, 1)      ; lane (0..31)
    S_S2R               R14, SR_CTAID_X, CTRL_WR(2, 2)      ; u (0..n_slots-1)

    S_MOV_C0            R8,  0x190, CTRL_ALU(1)             ; slot_desc_va
    S_MOV_C0            R9,  0x194, CTRL_ALU(1)
    S_MOV_C0            R15, 0x19c, CTRL_ALU(1)             ; n_slots
    S_MOV_C0            R28, 0x1a4, CTRL_ALU(6)             ; n_mask (0 -> 7)
    S_ISETP_U32_I       CMP_NE, P0, R28, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_I             R28, R28, 7, P0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P0, R14, R15, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Read Df2SlotDesc[u]: anchor (R10), n_steps (R11), mask_off (R24), out_off (R25)
    S_IMAD_WIDE_U32_I   R8, R14, 64, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8, 24, CTRL_WR(0, 1)          ; anchor_tok
    S_LDG_E             R11, R8, 28, CTRL_WR(0, 1)          ; n_steps
    S_LDG_E             R24, R8, 32, CTRL_WR(0, 1)          ; mask_off
    S_LDG_E             R25, R8, 36, CTRL_WR(0, 2)          ; out_off

    S_SHL_I             R28, R28, 10, CTRL_WAIT(1, 6)       ; h_sk_stride = n_mask * 1024
    S_ISETP_U32_I       CMP_LE, P0, R11, 7, CTRL_YLD(13)
    S_SEL_I             R11, R11, 7, P0, CTRL_ALU(6)        ; clamp n_steps <= 7

    ; Preload n_steps * 16 unary & cand entries starting at mask_off
    S_SHL_I             R15, R11, 4, CTRL_ALU(1)            ; n_cand = n_steps * 16 (<= 112)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; unary_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; cand_id_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R36, R15, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R24, 64, R4, CTRL_ALU(1)        ; + mask_off * 16 * 4
    S_IMAD_WIDE_U32_I   R6, R24, 64, R6, CTRL_YLD(12)
    S_IMAD_WIDE_U32_I   R4, R36, 4,  R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R36, 4,  R6, CTRL_ALU(6)
    S_LDG_E             R12, R4, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E             R13, R6, 0, CTRL_WR(0, 2), PRED_P0

    ; Write verify_ids[out_off] = anchor and stash slot metadata in SMEM[0x800..0x80F]
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)             ; out_verify_ids_va
    S_MOV_C0            R27, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R25, 4, R26, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R36, 0, CTRL_YLD(13)
    S_STG_E             R26, 0, R10, CTRL_RD(5, 1), PRED_P2
    S_STS               RZ, 0x800, R10, CTRL_RD(5, 1), PRED_P2 ; pred_tok
    S_STS               RZ, 0x804, R25, CTRL_RD(5, 1), PRED_P2 ; out_off
    S_STS               RZ, 0x808, R11, CTRL_RD(5, 1), PRED_P2 ; n_steps
    S_STS               RZ, 0x80c, R28, CTRL_RD(5, 1), PRED_P2 ; h_sk_stride

    S_SHL_I             R14, R36, 2, CTRL_WAIT(1, 6)        ; wait unary/cand bar 0
    S_STS               R14, 0x000, R12, CTRL_RD(5, 1), PRED_P0
    S_STS               R14, 0x1c0, R13, CTRL_RD(5, 2), PRED_P0

    ; Persistent base pointers (offset by mask_off!)
    S_MOV_C0            R40, 0x178, CTRL_ALU(1)             ; h_proj_va
    S_MOV_C0            R41, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x180, CTRL_ALU(1)             ; pred_cb_va
    S_MOV_C0            R43, 0x184, CTRL_ALU(1)
    S_MOV_C0            R34, 0x188, CTRL_ALU(1)             ; succ_emb_va
    S_MOV_C0            R35, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R15, 0x198, CTRL_ALU(1)             ; vocab_size
    S_SHF_R_U32_I       R38, R36, 5, CTRL_ALU(1)            ; warp_id (0..7)
    S_MOV_I             R33, 1, CTRL_ALU(6)

    S_IADD3_I           R39, R15, -1, RZ, CTRL_ALU(1)       ; vocab_size - 1
    S_IMAD_WIDE_U32_I   R44, R15, 256, R42, CTRL_ALU(6)     ; pred_cb + V*256
    S_IMAD_WIDE_U32_I   R44, R38, 2,   R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R36, 1,   R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R24, 1024, R40, CTRL_ALU(1)    ; + mask_off * 256 * 4
    S_IMAD_WIDE_U32_I   R34, R24, 16384, R34, CTRL_ALU(6)   ; + mask_off * 16 * 256 * 4
    S_IMAD_WIDE_U32_I   R40, R36, 4,   R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R36, 4,   R34, CTRL_ALU(6)

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_I             R31, 0, CTRL_ALU(6)                 ; step = 0..n_steps-1

.df2ms_sw_stlp:
    S_LDS               R11, RZ, 0x808, CTRL_WR(0, 2)       ; n_steps
    S_ISETP_U32_R       CMP_GE, P0, R31, R11, CTRL_WAIT_YLD(1, 13)
    S_BRA               .df2ms_sw_done, PRED_P0, CTRL_ALU(5)

    ; 1. Load pred_tok, h_sk_stride, and H[0, step, r]
    S_LDS               R8,  RZ, 0x800, CTRL_WR(0, 1)       ; pred_tok
    S_LDS               R28, RZ, 0x80c, CTRL_WR(0, 1)       ; h_sk_stride (n_mask * 1024)
    S_LDG_E             R30, R40, 0,    CTRL_WR(1, 2)       ; H[0, step, r]
    S_MOV_C0            R25, 0x1a0, CTRL_ALU(6)             ; h_proj_sk
    S_ISETP_U32_I       CMP_EQ, P1, R25, 10, CTRL_WAIT_YLD(1, 13) ; wait pred_tok & stride (bar 0)
    S_BRA               .df2ms_sw_nop10, PRED_NP1, CTRL_ALU(5)

    ; Fast path h_proj_sk == 10: overlap all 9 extra splits with pred lookup (exact tree-sum!)
    S_MOV_R             R26, R40, CTRL_ALU(1)
    S_MOV_R             R27, R41, CTRL_ALU(6)
    %assign _hs 16
    %rep 9
        %if _hs == 16
            S_IMAD_WIDE_U32_R R26, R33, R28, R26, CTRL_ALU(6)
        %else
            S_IMAD_WIDE_U32_R R26, R33, R28, R26, CTRL_WAIT(8, 6)
        %endif
        S_LDG_E         _hs, R26, 0, CTRL_WR_RD_WAIT(1, 3, 0, 2)
        %assign _hs (_hs + 1)
    %endrep
    S_NOP               CTRL_WAIT(8, 1)

.df2ms_sw_nop10:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IMIN_U32_R        R8,  R8,  R39, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R8,  256, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R8,  16,  R44, CTRL_ALU(6)
    S_LDG_E_S8_EF       R14, R10, 0, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R15, R12, 0, CTRL_WR(2, 2)
    S_F16_TO_F32_H0     R15, R15, CTRL_WAIT(4, 1)
    S_I2F_S32           R14, R14, CTRL_ALU(6)               ; >= 11c after HADD2 R15
    S_FMUL_R            R32, R14, R15, CTRL_ALU(6)          ; A_r
    S_BRA               .df2ms_sw_hgen, PRED_NP1, CTRL_ALU(5)

    ; Exact 10-split tree-sum matching k_df2_selector_walk_fast_sm70 (0-ULP!)
    S_FADD_R            R30, R30, R16, CTRL_WAIT(2, 1)
    S_FADD_R            R17, R17, R18, CTRL_ALU(1)
    S_FADD_R            R19, R19, R20, CTRL_ALU(1)
    S_FADD_R            R21, R21, R22, CTRL_ALU(1)
    S_FADD_R            R23, R23, R24, CTRL_ALU(6)
    S_FADD_R            R30, R30, R17, CTRL_ALU(1)
    S_FADD_R            R19, R19, R21, CTRL_ALU(6)
    S_FADD_R            R30, R30, R19, CTRL_ALU(6)
    S_FADD_R            R30, R30, R23, CTRL_ALU(6)
    S_BRA               .df2ms_sw_hdn, PRED_PT, CTRL_ALU(5)

.df2ms_sw_hgen:
    S_ISETP_U32_I       CMP_GT, P0, R25, 1, CTRL_WAIT_YLD(2, 13)
    S_BRA               .df2ms_sw_hdn, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R26, R40, CTRL_ALU(1)
    S_MOV_R             R27, R41, CTRL_ALU(1)
    S_MOV_I             R29, 1,   CTRL_ALU(6)
.df2ms_sw_hlp:
    S_ISETP_U32_R       CMP_GE, P0, R29, R25, CTRL_YLD(13)
    S_BRA               .df2ms_sw_hdn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R26, R33, R28, R26, CTRL_ALU(6)
    S_LDG_E             R16, R26, 0, CTRL_WR(1, 4)
    S_FADD_R            R30, R30, R16, CTRL_WAIT(2, 6)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .df2ms_sw_hlp, PRED_PT, CTRL_ALU(5)

.df2ms_sw_hdn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FMUL_R            R32, R32, R30, CTRL_ALU(6)          ; q_r = A_r * H_r

    ; 2. Evaluate all 16 candidates in 4 pipelined batches of 4
    S_MOV_I             R29, 0, CTRL_ALU(6)
.df2ms_sw_j4lp:
    S_ISETP_U32_I       CMP_GE, P1, R29, 16, CTRL_YLD(13)
    S_BRA               .df2ms_sw_jred, PRED_P1, CTRL_ALU(5)

    S_LDG_E             R16, R34, 0,    CTRL_WR(0, 1)
    S_LDG_E             R17, R34, 1024, CTRL_WR(0, 1)
    S_LDG_E             R18, R34, 2048, CTRL_WR(1, 1)
    S_LDG_E             R19, R34, 3072, CTRL_WR(1, 2)

    S_FMUL_R            R16, R16, R32, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R32, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R32, CTRL_WAIT(2, 1)
    S_FMUL_R            R19, R19, R32, CTRL_ALU(6)

    DF2MS_WARP_SUM4_F32 R16, R20

    S_IMAD_I            R24, R29, 8, R38, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R37, 0, CTRL_YLD(13)
    S_SHL_I             R24, R24, 2, CTRL_ALU(6)
    S_STS               R24, (0x600 + 0),  R16, CTRL_RD(5, 1), PRED_P2
    S_STS               R24, (0x600 + 32), R17, CTRL_RD(5, 1), PRED_P2
    S_STS               R24, (0x600 + 64), R18, CTRL_RD(5, 1), PRED_P2
    S_STS               R24, (0x600 + 96), R19, CTRL_RD(5, 2), PRED_P2

    S_IMAD_WIDE_U32_I   R34, R33, 4096, R34, CTRL_WAIT(32, 1)
    S_IADD3_I           R29, R29, 4, RZ, CTRL_ALU(6)
    S_BRA               .df2ms_sw_j4lp, PRED_PT, CTRL_ALU(5)

.df2ms_sw_jred:
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GE, P1, R36, 32, CTRL_YLD(13)
    S_BRA               .df2ms_sw_stnxt, PRED_P1, CTRL_ALU(5)

    S_SHL_I             R28, R31, 6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R37, 16, CTRL_YLD(13)
    S_MOV_I             R20, DF2MS_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_R             R21, R37, CTRL_ALU(1)
    S_SHL_I             R14, R37, 5, CTRL_ALU(1)
    S_IMAD_I            R15, R37, 4, R28, CTRL_ALU(6)
    S_LDS_128           R24, R14, 0x600, CTRL_WR(0, 1), PRED_P2
    S_LDS_128           R8,  R14, 0x610, CTRL_WR(1, 1), PRED_P2
    S_LDS               R22, R15, 0x000, CTRL_WR(2, 2), PRED_P2

    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1), PRED_P2
    S_FADD_R            R26, R26, R27, CTRL_ALU(1), PRED_P2
    S_FADD_R            R8,  R8,  R9,  CTRL_WAIT(2, 1), PRED_P2
    S_FADD_R            R10, R10, R11, CTRL_ALU(6), PRED_P2
    S_FADD_R            R24, R24, R26, CTRL_ALU(1), PRED_P2
    S_FADD_R            R8,  R8,  R10, CTRL_ALU(6), PRED_P2
    S_FADD_R            R24, R24, R8,  CTRL_ALU(6), PRED_P2
    S_FADD_R            R20, R24, R22, CTRL_WAIT(4, 6), PRED_P2

    DF2MS_WARP_ARGMAX   R20, R21, R24, R25, 4

    S_ISETP_U32_I       CMP_NE, P3, R37, 0, CTRL_YLD(13)
    S_BRA               .df2ms_sw_stnxt, PRED_P3, CTRL_ALU(5)
    S_IMAD_I            R15, R21, 4, R28, CTRL_ALU(6)
    S_LDS               R23, R15, 0x1c0, CTRL_WR(0, 1)      ; best_cid
    S_LDS               R25, RZ,  0x804, CTRL_WR(0, 2)      ; out_off
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)             ; out_verify_ids_va
    S_MOV_C0            R27, 0x164, CTRL_ALU(1)
    S_IADD3_I           R24, R31, 1, RZ, CTRL_WAIT(1, 6)    ; step + 1
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)      ; out_off + step + 1
    S_IMAD_WIDE_U32_I   R26, R24, 4, R26, CTRL_ALU(6)
    S_STS               RZ,  0x800, R23, CTRL_RD(5, 1)
    S_STG_E             R26, 0,     R23, CTRL_RD(5, 2)

.df2ms_sw_stnxt:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R33, 1024, R40, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 1, RZ, CTRL_ALU(6)
    S_BRA               .df2ms_sw_stlp, PRED_PT, CTRL_ALU(5)

.df2ms_sw_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
