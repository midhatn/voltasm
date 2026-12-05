; ============================================================================
; kernels_qwen38_sm70.asm - Hand-Assembled Volta SM70 (GV100) SASS Kernels
;                           for Qwen3.8-27B Dense Hybrid (GDN + Gated Attn)
;                           Dual-V100 --tp 2 Engine
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; All kernels support ANY batch size B >= 1 (both B=1 decode and B=512 prefill)
; via HBM2 state mirror:
;   state_va[+0]  = u32 start_pos
;   state_va[+16] = u32 batch_B
;
; Kernels:
;   1.  k_embed_q4_k_batch_q38       (raw GGUF Q4_K token_embd -> FP32 [B, 5120])
;   2.  k_rmsnorm_batch_f16_q38      (FP32 [B, 5120] -> FP16 [B, 5120], eps=1e-6)
;   3.  k_rmsnorm_last_f32_q38       (FP32 X[B-1, 5120] -> FP32 [5120], eps=1e-6)
;   4.  k_swiglu_batch_f16_q38       (SiLU(gate)*up -> FP16 [B, 8704])
;   5.  k_conv4_silu_batch_q38       (Causal Conv1D k=4 + SiLU + conv_state update)
;   6.  k_l2_norm_qk_batch_q38       (L2 norm eps=1e-6 on Q(8h)*1/sqrt(128) & K(8h))
;   7.  k_delta_gates_batch_q38      (Exact Kahan softplus -> g & sigmoid -> beta)
;   8.  k_delta128_prefill_sm70      (4 v-col/warp FP32 GDN recurrence, kh=vh&7)
;   9.  k_rmsnorm_swiglu_heads_f16_q38 (per-128-head RMSNorm * SiLU(z) -> FP16)
;  10.  k_qk_norm_rope_kv_256_batch_q38 (Q/K RMSNorm256 + RoPE64 + FP16 KV store)
;  11.  k_attn_gate_256_batch_f16_q38   (D=256 causal GQA + *sigmoid(gate) -> FP16)
;  12.  k_gemv_q6_k_lmhead_f32_q38      (Raw GGUF Q6_K last-token LM-head matvec)
;  13.  k_argmax_p1_q38 / k_argmax_p2_q38 (2-stage distributed argmax)
; ============================================================================

%define LOP3_OR3            0xfe
%define F32_EPS_1E6         0x358637bd  ; 1.0e-6f
%define F32_INV_5120        0x394ccccd  ; 1.0f / 5120.0f = 0.0001953125f -> wait! 1/5120 = 0x394ccccd!
%define F32_INV_256         0x3b800000  ; 1.0f / 256.0f
%define F32_INV_128         0x3c000000  ; 1.0f / 128.0f
%define F32_INV_SQRT128     0x3db504f3  ; 1.0f / sqrt(128.0f) = 0.0883883476f
%define F32_INV_SQRT256     0x3d800000  ; 1.0f / sqrt(256.0f) = 0.0625f
%define F32_LOG2E           0x3fb8aa3b  ; log2(e)
%define F32_NEG_LOG2E       0xbfb8aa3b  ; -log2(e)
%define F32_LN2             0x3f317218  ; ln(2)
%define F32_NEG_ONE         0xbf800000  ; -1.0f
%define F32_NEG_INF         0xff800000  ; -inf
%define F32_NEG_BIG         0xf1800000  ; -1.26765e30f (safe finite floor for online softmax)

global k_embed_q4_k_batch_q38
global k_rmsnorm_batch_f16_q38
global k_rmsnorm_last_f32_q38
global k_swiglu_batch_f16_q38
global k_conv4_silu_batch_q38
global k_l2_norm_qk_batch_q38
global k_delta_gates_batch_q38
global k_delta128_prefill_sm70
global k_rmsnorm_swiglu_heads_f16_q38
global k_qk_norm_rope_kv_256_batch_q38
global k_attn_gate_256_batch_f16_q38
global k_gemv_q6_k_lmhead_f32_q38
global k_argmax_p1_q38
global k_argmax_p2_q38

; Helper macro: warp-wide FP32 sum reduction via 5x SHFL.BFLY on %1 (scratch %2)
%macro WARP_SUM_F32 2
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

; Helper macro: 4-way batched warp FP32 sum reduction on %1..%1+3 (scratch %2..%2+3)
%macro WARP_SUM4_F32 2
    %assign _sh 16
    %rep 5
        S_SHFL_BFLY     (%2+0), (%1+0), _sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     (%2+1), (%1+1), _sh, CTRL_WR(1, 1)
        S_SHFL_BFLY     (%2+2), (%1+2), _sh, CTRL_WR(2, 1)
        S_SHFL_BFLY     (%2+3), (%1+3), _sh, CTRL_WR(3, 2)
        S_FADD_R        (%1+0), (%1+0), (%2+0), CTRL_WAIT(1, 1)
        S_FADD_R        (%1+1), (%1+1), (%2+1), CTRL_WAIT(2, 1)
        S_FADD_R        (%1+2), (%1+2), (%2+2), CTRL_WAIT(4, 1)
        S_FADD_R        (%1+3), (%1+3), (%2+3), CTRL_WAIT(8, 6)
        %assign _sh (_sh >> 1)
    %endrep
%endmacro

; ============================================================================
; 1. k_embed_q4_k_batch_q38
;    Looks up B tokens from raw GGUF Q4_K token_embd.weight ([248320, 5120],
;    20 SBs x 144B = 2880B/row) -> FP32 out[B, 5120].
;    Also writes state_va[+0] = start_pos, state_va[+16] = B (ctaid=0, tid=0).
;
;    grid = (5, B, 1), block = 128 (4 warps = 4 SBs/CTA -> 20 SBs = 5120 dims)
;    regs = 48, shmem = 0x400
;    c0[0x160] u64 out_f32_va
;    c0[0x168] u64 embd_va
;    c0[0x170] u64 tok_ids_va
;    c0[0x178] u64 state_va
;    c0[0x180] u32 B
;    c0[0x184] u32 start_pos
;    c0[0x188] u32 call_seq      (monotonic forward call index for C6, never reset!)
;    c0[0x18c] u32 conv_parity   (0 or 1 ping-pong conv_st parity for C3)
; ============================================================================
align 256
k_embed_q4_k_batch_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; sb_blk (0..4)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; tok_b  (0..B-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f32_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; embd_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; tok_ids_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; B
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)             ; start_pos
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; call_seq (dead until post bar-5 wait!)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; conv_parity (dead until post bar-5 wait!)
    S_MOV_C0            R18, 0x190, CTRL_ALU(6)             ; ce_call_seq (state_va[+60], Q18 SP-TP!)

    ; Write state_va[+0]=start_pos, [+16]=B, [+20]=call_seq, [+24]=conv_parity, [+60]=ce_call_seq
    S_LOP3_3R           R14, R0, R1, R2, LOP3_OR3, CTRL_WAIT(15, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_YLD(13)
    S_STG_E             R10, 0,  R13, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 16, R12, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 20, R16, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 24, R17, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 60, R18, CTRL_RD(5, 2), PRED_P0

    ; Load tok_id = tok_ids[tok_b]
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 4)           ; tok_id

    ; sb_local (R15) = ctaid.x * 4 + (tid >> 5) (0..19)
    S_SHF_R_U32_I       R15, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 4, R15, CTRL_ALU(6)

    ; global_sb (R14) = tok_id * 20 + sb_local
    S_IMAD_I            R14, R14, 20, R15, CTRL_WAIT(1, 6)
    ; blk_ptr (R6:R7) = embd_va + global_sb * 144
    S_IMAD_WIDE_U32_I   R6, R14, 144, R6, CTRL_ALU(6)

    ; Load Q4_K header (d_dmin, s0, s1, s2) — wait state STG bar 5 before overwriting R10..R13!
    S_LDG_E             R10, R6, 0,  CTRL_WR_WAIT(0, 32, 1)
    S_LDG_E             R11, R6, 4,  CTRL_WR(0, 1)
    S_LDG_E             R12, R6, 8,  CTRL_WR(0, 1)
    S_LDG_E             R13, R6, 12, CTRL_WR(0, 2)

    ; chunk64 (R14) = lane >> 3, j4 (R16) = (lane & 7) * 4
    S_SHF_R_U32_I       R14, R3, 3, CTRL_ALU(1)
    S_LOP3_I            R16, R3, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R16, R16, 2, CTRL_ALU(6)

    ; Load qs4 (R17) from blk + 16 + chunk64*32 + j4
    S_IMAD_I            R18, R14, 32, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R18, 1, R6, CTRL_ALU(6)
    S_LDG_E             R17, R20, 16, CTRL_WR(1, 2)

    ; Output base pointer (R4:R5) = out_f32_va + (tok_b*5120 + sb_local*256 + chunk64*64 + j4)*4
    S_IMAD_I            R19, R2, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R15, 256, R19, CTRL_ALU(6)
    S_IMAD_I            R19, R14, 64, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 4, R4, CTRL_ALU(2)         ; lo @ +0, hi @ +128B!

    ; Unpack d (R24) and dmin (R25)
    S_F16_TO_F32_H0     R24, R10, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R25, R10, CTRL_ALU(4)

    ; Branchless Q4_K scale/min unpack (identical to verified k_dq_q4_k_f16!)
    S_LOP3_I            R26, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R26, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P2, R14, 2, CTRL_YLD(13)

    S_SHF_R_U32_I       R27, R11, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R12, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R13, 16, CTRL_ALU(6)
    S_SEL_R             R11, R11, R27, P3, CTRL_ALU(1)
    S_SEL_R             R12, R12, R28, P3, CTRL_ALU(1)
    S_SEL_R             R13, R13, R29, P3, CTRL_ALU(6)

    S_LOP3_I            R26, R11, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R12, 63, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R11, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R12, 8, CTRL_ALU(6)
    S_LOP3_I            R28, R28, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R29, R29, 63, LOP3_AND, CTRL_ALU(6)

    S_LOP3_I            R30, R13, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R11, 6, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R13, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R12, 6, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(1)
    S_SHL_I             R33, R33, 4, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R31, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R32, R32, R33, LOP3_OR, CTRL_ALU(6)

    S_SHF_R_U32_I       R34, R13, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R11, 14, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R13, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R12, 14, CTRL_ALU(6)
    S_LOP3_I            R34, R34, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R35, R35, 4, CTRL_ALU(1)
    S_SHL_I             R37, R37, 4, CTRL_ALU(6)
    S_LOP3_R            R34, R34, R35, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R36, R36, R37, LOP3_OR, CTRL_ALU(6)

    S_SEL_R             R26, R30, R26, P2, CTRL_ALU(1)
    S_SEL_R             R27, R32, R27, P2, CTRL_ALU(1)
    S_SEL_R             R28, R34, R28, P2, CTRL_ALU(1)
    S_SEL_R             R29, R36, R29, P2, CTRL_ALU(6)

    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R28, R28, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R29, R29, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R28, R28, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R29, R29, F32_NEG_MAGIC_U32, CTRL_ALU(6)

    S_FMUL_R            R26, R26, R24, CTRL_ALU(1)          ; d1
    S_FMUL_R            R27, R27, R25, CTRL_ALU(1)          ; m1
    S_FMUL_R            R28, R28, R24, CTRL_ALU(1)          ; d2
    S_FMUL_R            R29, R29, R25, CTRL_ALU(6)          ; m2

    ; Low 4 weights -> R32..R35 -> STG.E.128 [R4 + 0]
    S_LOP3_I            R32, R17, 15, LOP3_AND, CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R33, R17, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R17, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R17, 24, CTRL_ALU(6)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R34, R34, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R35, R35, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R34, R34, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FFMA_NEGC_R       R32, R32, R26, R27, CTRL_ALU(1)
    S_FFMA_NEGC_R       R33, R33, R26, R27, CTRL_ALU(1)
    S_FFMA_NEGC_R       R34, R34, R26, R27, CTRL_ALU(1)
    S_FFMA_NEGC_R       R35, R35, R26, R27, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R32, CTRL_RD(5, 1)

    ; High 4 weights -> R36..R39 -> STG.E.128 [R4 + 128]
    S_SHF_R_U32_I       R36, R17, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R17, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R38, R17, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R39, R17, 28, CTRL_ALU(6)
    S_LOP3_I            R36, R36, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R36, R36, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R37, R37, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R38, R38, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R39, R39, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R37, R37, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R38, R38, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R39, R39, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FFMA_NEGC_R       R36, R36, R28, R29, CTRL_ALU(1)
    S_FFMA_NEGC_R       R37, R37, R28, R29, CTRL_ALU(1)
    S_FFMA_NEGC_R       R38, R38, R28, R29, CTRL_ALU(1)
    S_FFMA_NEGC_R       R39, R39, R28, R29, CTRL_ALU(6)
    S_STG_E_128         R4, 128, R36, CTRL_RD(5, 2)

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 2 & 3. k_rmsnorm_batch_f16_q38 & k_rmsnorm_last_f32_q38
;    dim = 5120, eps = 1e-6.
;    256 threads (8 warps): each thread owns 5 x 4 = 20 floats at offsets
;    (tid*4 + k*1024) for k = 0..4 (100% 128B coalesced LDG.E.128!).
;
;    k_rmsnorm_batch_f16_q38: grid = (B, 1, 1), block = 256, regs = 48, smem = 0x400
;      c0[0x160] u64 out_f16_va  ([B, 5120] f16)
;      c0[0x168] u64 x_f32_va    ([B, 5120] f32)
;      c0[0x170] u64 w_f32_va    ([5120] f32)
;      c0[0x178] u64 state_va    ([+16] = B)
;
;    k_rmsnorm_last_f32_q38:  grid = (1, 1, 1), block = 256, regs = 48, smem = 0x400
;      c0[0x160] u64 out_f32_va  ([5120] f32)
;      c0[0x168] u64 x_f32_va    ([B, 5120] f32 -> reads row B-1!)
;      c0[0x170] u64 w_f32_va    ([5120] f32)
;      c0[0x178] u64 state_va    ([+16] = B)
; ============================================================================
%macro DEFINE_RMSNORM_5120_Q38 2
    ; args: name, mode (0 = batch -> FP16, 1 = last row B-1 -> FP32)
align 256
%1:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)

    S_LDG_E             R12, R10, 16, CTRL_WR(3, 2)         ; B
%if %2 == 0
    ; Batch mode: token b = ctaid.x, guard b < B
    S_ISETP_U32_R       CMP_GE, P0, R1, R12, CTRL_WAIT_YLD(10, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    ; x_ptr = x_va + (b*5120 + tid*4)*4
    S_IMAD_I            R13, R1, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R0, 4, R13, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    ; out_ptr = out_f16_va + (b*5120 + tid*4)*2
    S_IMAD_WIDE_U32_I   R4, R14, 2, R4, CTRL_ALU(1)
%else
    ; Last-row mode: token b = B - 1 (wait B bar 3 + S2R R1 bar 1 = mask 10!)
    S_IADD3_I           R1, R12, -1, RZ, CTRL_WAIT(10, 6)
    S_IMAD_I            R13, R1, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R0, 4, R13, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    ; out_ptr = out_f32_va + tid*16
    S_IMAD_WIDE_U32_I   R4, R0, 16, R4, CTRL_ALU(1)
%endif
    ; w_ptr = w_va + tid*16
    S_IMAD_WIDE_U32_I   R8, R0, 16, R8, CTRL_ALU(6)

    ; Load all 20 x floats into R16..R35 (5x LDG.E.128, stride 4096B!)
    S_LDG_E_128         R16, R6, 0,     CTRL_WR(0, 1)
    S_LDG_E_128         R20, R6, 4096,  CTRL_WR(0, 1)
    S_LDG_E_128         R24, R6, 8192,  CTRL_WR(1, 1)
    S_LDG_E_128         R28, R6, 12288, CTRL_WR(1, 1)
    S_LDG_E_128         R32, R6, 16384, CTRL_WR(2, 4)

    ; Sum of squares across 20 elements into R15
    S_FMUL_R            R15, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R15, R17, R17, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R18, R18, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R19, R19, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R20, R20, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R21, R21, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R22, R22, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R23, R23, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R24, R24, R15, CTRL_WAIT(2, 6)
    S_FFMA_R            R15, R25, R25, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R26, R26, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R27, R27, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R28, R28, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R29, R29, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R30, R30, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R31, R31, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R32, R32, R15, CTRL_WAIT(4, 6)
    S_FFMA_R            R15, R33, R33, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R34, R34, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R35, R35, R15, CTRL_ALU(6)

    ; Warp reduce -> SMEM[warp_id*4] (8 warps)
    WARP_SUM_F32        R15, R36
    S_SHF_R_U32_I       R37, R0, 5, CTRL_ALU(6)             ; warp_id (0..7)
    S_SHL_I             R37, R37, 2, CTRL_ALU(6)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R2, 0, CTRL_YLD(13)
    S_STS               R37, 0, R15, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; All threads load 8 warp sums from SMEM[0..28] -> R15 = rsqrt(sum/5120 + 1e-6)
    S_LDS_128           R36, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_128           R40, RZ, 16, CTRL_WR(0, 4)
    S_FADD_R            R36, R36, R37, CTRL_WAIT(1, 1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(1)
    S_FADD_R            R40, R40, R41, CTRL_ALU(1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(6)
    S_FADD_R            R36, R36, R38, CTRL_ALU(1)
    S_FADD_R            R40, R40, R42, CTRL_ALU(6)
    S_FADD_R            R15, R36, R40, CTRL_ALU(6)
    ; 1.0f / 5120.0f = 0.0001953125f = 0x394ccccd? NO! Exact IEEE-754: 2^-12 * (4/5) = 0x394ccccd!
    S_FMUL_I            R15, R15, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R15, R15, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R15, R15, CTRL_WR(4, 4)   ; rms_scale in R15 (bar 4)

    ; Process 5 chunks of 4 floats: load w[k], scale x*rms*w, store FP16 (64b) or FP32 (128b)!
    %assign _ck 0
    %rep 5
        %assign _xr (16 + 4*_ck)
        %assign _woff (_ck * 4096)
        S_LDG_E_128     R36, R8, _woff, CTRL_WR(0, 2)
        %if _ck == 0
            S_FMUL_R    (_xr+0), (_xr+0), R15, CTRL_WAIT(16, 1) ; wait rms bar 4!
        %else
            S_FMUL_R    (_xr+0), (_xr+0), R15, CTRL_WAIT(32, 1) ; wait prev STG bar 5!
        %endif
        S_FMUL_R        (_xr+1), (_xr+1), R15, CTRL_ALU(1)
        S_FMUL_R        (_xr+2), (_xr+2), R15, CTRL_ALU(1)
        S_FMUL_R        (_xr+3), (_xr+3), R15, CTRL_ALU(6)
        S_FMUL_R        (_xr+0), (_xr+0), R36, CTRL_WAIT(1, 1)
        S_FMUL_R        (_xr+1), (_xr+1), R37, CTRL_ALU(1)
        S_FMUL_R        (_xr+2), (_xr+2), R38, CTRL_ALU(1)
        S_FMUL_R        (_xr+3), (_xr+3), R39, CTRL_ALU(6)
        %if %2 == 0
            DQ_PACK4_F16 (_xr+0), (_xr+1), (_xr+2), (_xr+3), R40, R41
            S_STG_E_64  R4, (_ck * 2048), R40, CTRL_RD(5, 2)
        %else
            S_STG_E_128 R4, (_ck * 4096), (_xr+0), CTRL_RD(5, 2)
        %endif
        %assign _ck (_ck + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

DEFINE_RMSNORM_5120_Q38 k_rmsnorm_batch_f16_q38, 0
DEFINE_RMSNORM_5120_Q38 k_rmsnorm_last_f32_q38,  1

; ============================================================================
; 4. k_swiglu_batch_f16_q38
;    out_f16[i] = SiLU(gate[i]) * up[i]  (4 elements per thread -> 512/CTA)
;    grid = (ceil(B * row_dim / 512), 1, 1), block = 128, regs = 40, smem = 0x400
;    c0[0x160] u64 out_f16_va
;    c0[0x168] u64 gate_f32_va
;    c0[0x170] u64 up_f32_va
;    c0[0x178] u64 state_va      ([+16] = B)
;    c0[0x180] u32 row_dim       (8704)
; ============================================================================
align 256
k_swiglu_batch_f16_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; up_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(6)             ; row_dim

    S_LDG_E             R13, R10, 16, CTRL_WR(2, 2)         ; B
    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R14, R14, 2, CTRL_ALU(6)            ; idx = (cta*128+tid)*4
    S_IMAD_R            R15, R13, R12, RZ, CTRL_WAIT(4, 6)  ; total = B * row_dim
    S_ISETP_U32_R       CMP_GE, P0, R14, R15, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R6, R14, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R14, 2, R4, CTRL_ALU(6)

    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 1)           ; gate[0..3]
    S_LDG_E_128         R20, R8, 0, CTRL_WR(1, 4)           ; up[0..3]

    ; exp(-gate[0..3]) via 4 distinct XU barriers 0..3 (wait bar 0 first -> clear!)
    S_FMUL_I            R24, R16, F32_NEG_LOG2E, CTRL_WAIT(1, 1)
    S_FMUL_I            R25, R17, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R26, R18, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R27, R19, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R24, R24, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(4, 4)

    S_FADD_I            R24, R24, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R27, R27, F32_ONE, CTRL_WAIT(16, 6)

    S_MUFU              MUFU_RCP, R24, R24, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R27, R27, CTRL_WR(4, 4)

    S_FMUL_R            R16, R16, R24, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R25, CTRL_WAIT(4, 1)
    S_FMUL_R            R18, R18, R26, CTRL_WAIT(8, 1)
    S_FMUL_R            R19, R19, R27, CTRL_WAIT(16, 6)

    S_FMUL_R            R16, R16, R20, CTRL_WAIT(2, 1)      ; wait up bar 1!
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    DQ_PACK4_F16        R16, R17, R18, R19, R28, R29
    S_STG_E_64          R4, 0, R28, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 5. k_conv4_silu_batch_q38
;    Causal depthwise Conv1D (k=4) + SiLU + in-place conv_state[3, 5120] update!
;    1 thread per channel (5120 threads = 40 CTAs x 128T), 100% coalesced!
;    Works identically for ANY B >= 1!
;
;    grid = (40, 1, 1), block = 128, regs = 40, smem = 0x400
;    c0[0x160] u64 qkv_out_va    ([B, 5120] f32)
;    c0[0x168] u64 qkv_in_va     ([B, 5120] f32)
;    c0[0x170] u64 conv_w_va     ([5120, 4] f32 -> w[ch*4 + 0..3])
;    c0[0x178] u64 conv_st_va    ([3, 5120] f32 -> st[0]=t-3, st[1]=t-2, st[2]=t-1)
;    c0[0x180] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_conv4_silu_batch_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; qkv_in_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; conv_w_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; conv_st_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    S_LDG_E             R14, R12, 16, CTRL_WR(2, 1)         ; B (bar 2)
    S_IMAD_I            R15, R1, 128, R0, CTRL_WAIT(3, 6)   ; ch (0..5119)

    ; Pointers for this channel
    S_IMAD_WIDE_U32_I   R4,  R15, 4,  R4,  CTRL_ALU(1)      ; &qkv_out[0, ch]
    S_IMAD_WIDE_U32_I   R6,  R15, 4,  R6,  CTRL_ALU(1)      ; &qkv_in[0, ch]
    S_IMAD_WIDE_U32_I   R8,  R15, 16, R8,  CTRL_ALU(1)      ; &conv_w[ch, 0..3]
    S_IMAD_WIDE_U32_I   R10, R15, 4,  R10, CTRL_ALU(6)      ; &conv_st[0, ch]

    ; Load w0..w3 (R16..R19) and history h0, h1, h2 (R20..R22)
    ; conv_st stride = 5120 * 4 = 20480 bytes!
    S_LDG_E_128         R16, R8,  0,     CTRL_WR(0, 1)      ; w0..w3
    S_LDG_E             R20, R10, 0,     CTRL_WR(1, 1)      ; h0 (t-3)
    S_LDG_E             R21, R10, 20480, CTRL_WR(1, 1)      ; h1 (t-2)
    S_LDG_E             R22, R10, 40960, CTRL_WR(1, 2)      ; h2 (t-1)

    S_MOV_I             R24, 0, CTRL_ALU(1)                 ; t = 0
    S_MOV_I             R25, 1, CTRL_WAIT(7, 6)             ; wait bars 0+1+2!

.cv_lp:
    S_ISETP_U32_R       CMP_GE, P0, R24, R14, CTRL_YLD(13)
    S_BRA               .cv_done, PRED_P0, CTRL_ALU(5)

    S_LDG_E             R23, R6, 0, CTRL_WR(0, 1)           ; h3 = qkv_in[t, ch]
    S_FMUL_R            R26, R16, R20, CTRL_ALU(6)          ; w0*h0
    S_FFMA_R            R26, R17, R21, R26, CTRL_ALU(6)     ; + w1*h1
    S_FFMA_R            R26, R18, R22, R26, CTRL_ALU(6)     ; + w2*h2
    S_FFMA_R            R26, R19, R23, R26, CTRL_WAIT(1, 6) ; + w3*h3 (wait h3 bar 0!)

    ; SiLU(y) = y / (1 + exp(-y))
    S_FMUL_I            R27, R26, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R27, R27, CTRL_WR(1, 4)
    S_FADD_I            R27, R27, F32_ONE, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_RCP, R27, R27, CTRL_WR(1, 4)
    S_FMUL_R            R26, R26, R27, CTRL_WAIT(2, 6)

    ; Store qkv_out[t, ch] (wait prev STG bar 5 before mutating R4/R26)
    S_STG_E             R4, 0, R26, CTRL_RD(5, 2)

    ; Shift history: h0=h1, h1=h2, h2=h3
    S_MOV_R             R20, R21, CTRL_ALU(1)
    S_MOV_R             R21, R22, CTRL_ALU(1)
    S_MOV_R             R22, R23, CTRL_ALU(1)
    ; Advance qkv_in & qkv_out by 20480 bytes (5120 * 4)
    S_IMAD_WIDE_U32_I   R6, R25, 20480, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R25, 20480, R4, CTRL_WAIT(32, 1)
    S_IADD3_I           R24, R24, 1, RZ, CTRL_ALU(6)
    S_BRA               .cv_lp, PRED_PT, CTRL_ALU(5)

.cv_done:
    ; Write updated conv_state[0..2, ch]
    S_STG_E             R10, 0,     R20, CTRL_RD(5, 1)
    S_STG_E             R10, 20480, R21, CTRL_RD(5, 1)
    S_STG_E             R10, 40960, R22, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 6. k_l2_norm_qk_batch_q38
;    In-place L2 norm (eps=1e-6) on 8 Q-heads (cols 0..1023, ALSO multiplied by
;    1/sqrt(128) = 0.088388348f!) and 8 K-heads (cols 1024..2047, scale=1.0f)
;    inside qkv_conv[B, 5120]!
;
;    grid = (16, B, 1), block = 32 (1 warp/head, 4 floats/lane LDG/STG.E.128)
;    regs = 32, smem = 0x400
;    c0[0x160] u64 qkv_va        ([B, 5120] f32)
;    c0[0x168] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_l2_norm_qk_batch_q38:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h (0..7=Q, 8..15=K)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t (0..B-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; qkv_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(6)

    S_LDG_E             R8, R6, 16, CTRL_WR(3, 2)           ; B
    S_ISETP_U32_R       CMP_GE, P0, R2, R8, CTRL_WAIT_YLD(12, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; ptr = qkv_va + (t*5120 + h*128 + lane*4) * 4
    S_IMAD_I            R9, R2, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R9, R1, 128, R9, CTRL_WAIT(2, 6)
    S_IMAD_I            R9, R0, 4, R9, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R4, R9, 4, R4, CTRL_ALU(6)

    S_LDG_E_128         R16, R4, 0, CTRL_WR(0, 2)

    ; P1 = (h < 8) -> Q-head gets scale 1/sqrt(128), K-head gets 1.0
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_MOV_I             R10, F32_INV_SQRT128, CTRL_ALU(1)
    S_MOV_I             R11, F32_ONE, CTRL_ALU(6)
    S_SEL_R             R10, R10, R11, P1, CTRL_ALU(2)

    S_FMUL_R            R12, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R12, R17, R17, R12, CTRL_ALU(6)
    S_FFMA_R            R12, R18, R18, R12, CTRL_ALU(6)
    S_FFMA_R            R12, R19, R19, R12, CTRL_ALU(6)
    WARP_SUM_F32        R12, R13
    S_FADD_I            R12, R12, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R12, R12, CTRL_WR(1, 4)
    S_FMUL_R            R12, R12, R10, CTRL_WAIT(2, 6)      ; rsqrt(sum+eps) * scale

    S_FMUL_R            R16, R16, R12, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R12, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R12, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R12, CTRL_ALU(6)
    S_STG_E_128         R4, 0, R16, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 7. k_delta_gates_batch_q38
;    In-place exact Kahan softplus + exp -> g in sa_va[t, 0..23] (stride 64!)
;    and sigmoid -> beta_sig in sb_va[t, 0..23] (stride 64!).
;
;    grid = (ceil(B/4), 1, 1), block = 128 (4 warps = 4 tokens/CTA, lanes 0..23)
;    regs = 32, smem = 0x400
;    c0[0x160] u64 sa_va         ([B, 64] f32, stride 64)
;    c0[0x168] u64 sb_va         ([B, 64] f32, stride 64)
;    c0[0x170] u64 acoef_va      ([24] f32)
;    c0[0x178] u64 dt_va         ([24] f32)
;    c0[0x180] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_delta_gates_batch_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)       ; vh (0..23 active)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sa_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sb_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; acoef_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; dt_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    S_LDG_E             R14, R12, 16, CTRL_WR(3, 1)         ; B
    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(7, 6)          ; warp_id (0..3)
    S_IMAD_I            R15, R1, 4, R3, CTRL_ALU(6)         ; t = cta*4 + warp

    S_ISETP_U32_I       CMP_GE, P0, R2, 24, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R15, R14, CTRL_WAIT_YLD(8, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; idx = t * 64 + vh
    S_IMAD_I            R14, R15, 64, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)       ; &sa[t, vh]
    S_IMAD_WIDE_U32_I   R6,  R14, 4, R6,  CTRL_ALU(1)       ; &sb[t, vh]
    S_IMAD_WIDE_U32_I   R8,  R2,  4, R8,  CTRL_ALU(1)       ; &A[vh]
    S_IMAD_WIDE_U32_I   R10, R2,  4, R10, CTRL_ALU(6)       ; &dt[vh]

    S_LDG_E             R16, R4,  0, CTRL_WR(0, 1)          ; alpha
    S_LDG_E             R17, R6,  0, CTRL_WR(0, 1)          ; beta
    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)          ; A
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)          ; dt_bias

    ; Exact Kahan softplus + beta_sig (Volta SM70 safe stalls >= 6c!)
    S_FADD_R            R16, R16, R19, CTRL_WAIT(1, 6)      ; x = alpha + dt_bias
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(6)           ; |x|
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(1, 1)   ; exp(-beta) (bar 1)
    S_FMUL_I            R20, R20, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)   ; u = exp(-|x|) (bar 2)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R21, R20, F32_ONE, CTRL_WAIT(4, 6)  ; 1 + u
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(1, 1)   ; beta_sig (bar 1)
    S_FADD_I            R22, R21, F32_NEG_ONE, CTRL_ALU(6)  ; (1+u) - 1
    S_MUFU              MUFU_RCP, R23, R21, CTRL_WR(2, 1)   ; 1/(1+u) (bar 2)
    S_FSUB_R            R22, R20, R22, CTRL_ALU(6)          ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, R20, R21, CTRL_WR(3, 1)   ; log2(1+u) (bar 3)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(4, 1)      ; lo / (1+u)
    S_FMAX_R            R16, R16, RZ, CTRL_ALU(6)           ; max(x, 0)
    S_FFMA_I            R20, R20, F32_LN2, R22, CTRL_WAIT(8, 6) ; ln(1+u)
    S_FADD_R            R16, R16, R20, CTRL_ALU(6)          ; softplus(x)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(6)          ; A * softplus(x)
    S_FMUL_I            R16, R16, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)   ; g = exp(...) (bar 2)

    S_STG_E             R6, 0, R17, CTRL_RD_WAIT(5, 2, 1)   ; store beta_sig
    S_STG_E             R4, 0, R16, CTRL_RD_WAIT(5, 4, 2)   ; store g
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 8. k_delta128_prefill_sm70
;    4 v_cols/warp x 4 warps/CTA = 16 v_cols/CTA -> grid = (192, 1, 1) for
;    Hv_local = 24 (3072 V-dims), Hk_local = 8 (kh = vh & 7!), d_state = 128!
;    Register-resident S[4][4] (R32..R47), 4-way batched SHFL.BFLY, 100%
;    coalesced LDG/STG.E.128! Works identically for ANY B >= 1!
;
;    grid = (192, 1, 1), block = 128, regs = 64, smem = 0x400
;    c0[0x160] u64 qkv_va        ([B, 5120] f32: Q@+0, K@+4096B, V@+8192B)
;    c0[0x168] u64 g_va          ([B, 64] f32, stride 64)
;    c0[0x170] u64 beta_va       ([B, 64] f32, stride 64)
;    c0[0x178] u64 ssm_state_va  ([24, 128, 128] f32, layout [vh, vc, k])
;    c0[0x180] u64 y_out_va      ([B, 3072] f32)
;    c0[0x188] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_delta128_prefill_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; g_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; beta_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; ssm_state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; y_out_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    S_LDG_E             R54, R14, 16, CTRL_WR(3, 2)         ; B (bar 3; >=2c before WAIT!)
    S_LOP3_I            R55, R54, 0xffffffe0, LOP3_AND, CTRL_WAIT(8, 6) ; t0 = B & ~31
    S_ISETP_U32_R       CMP_GE, P0, R55, R54, CTRL_YLD(13)  ; if B%32==0 -> WY handled all!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; v_col_base (R16) = ctaid.x * 16 + (tid >> 5) * 4  (0..3068)
    S_SHF_R_U32_I       R3,  R0, 5, CTRL_WAIT(7, 6)         ; warp_id (0..3)
    S_SHL_I             R3,  R3, 2, CTRL_ALU(6)             ; warp_id * 4
    S_IMAD_I            R16, R1, 16, R3, CTRL_ALU(6)        ; v_col_base
    S_SHF_R_U32_I       R17, R16, 7, CTRL_ALU(6)            ; vh = v_col_base >> 7 (0..23)
    S_LOP3_I            R18, R17, 7, LOP3_AND, CTRL_ALU(6)  ; kh = vh & 7 (0..7!)

    ; ssm_state ptr (R10:R11) = ssm_state_va + (v_col_base * 128 + lane * 4) * 4
    ; (Since v_col_base = vh*128 + vc0, v_col_base*128 is EXACT [vh, vc0, 0]!)
    S_SHL_I             R19, R16, 7, CTRL_ALU(6)            ; v_col_base * 128
    S_IMAD_I            R19, R2, 4, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R19, 4, R10, CTRL_ALU(6)

    ; Load 4 rows of S[vc0..vc0+3, lane*4..+3] into R32..R47 (stride 512B/row!)
    S_LDG_E_128         R32, R10, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R10, 512,  CTRL_WR(0, 1)
    S_LDG_E_128         R40, R10, 1024, CTRL_WR(1, 1)
    S_LDG_E_128         R44, R10, 1536, CTRL_WR(1, 2)

    ; Pre-offset pointers for t = 0:
    ;   q_ptr (R4:R5)   = qkv_va + kh*512 + lane*16   (k_ptr = q_ptr + 4096B!)
    ;   v_ptr (R14:R15) = qkv_va + 8192 + v_col_base*4
    ;   g_ptr (R6:R7)   = g_va + vh*4
    ;   b_ptr (R8:R9)   = beta_va + vh*4
    ;   y_ptr (R12:R13) = y_out_va + v_col_base*4
    S_SHL_I             R19, R18, 7, CTRL_ALU(6)            ; kh * 128
    S_IMAD_I            R19, R2, 4, R19, CTRL_ALU(6)        ; kh * 128 + lane * 4
    S_IADD3_I           R20, R16, 2048, RZ, CTRL_ALU(6)      ; 2048 + v_col_base (in floats!)
    S_IMAD_WIDE_U32_I   R14, R20, 4, R4, CTRL_ALU(1)        ; v_ptr (uses original R4:R5!)
    S_IMAD_WIDE_U32_I   R4,  R19, 4, R4, CTRL_ALU(1)        ; q_ptr (k is +4096B!)
    S_IMAD_WIDE_U32_I   R6,  R17, 4, R6, CTRL_ALU(1)        ; g_ptr
    S_IMAD_WIDE_U32_I   R8,  R17, 4, R8, CTRL_ALU(1)        ; b_ptr
    S_IMAD_WIDE_U32_I   R12, R16, 4, R12, CTRL_ALU(6)       ; y_ptr

    ; Advance pointers to t0 = B & ~31 (0 when B < 32!)
    S_IMAD_WIDE_U32_I   R4,  R55, 20480, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R55, 20480, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R55, 256,   R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R55, 256,   R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R55, 12288, R12, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_ALU(1)      ; P2 = (lane == 0)
    S_MOV_I             R56, 1, CTRL_WAIT(3, 6)             ; wait S bars 0+1 (B bar 3 already waited!)

.gd_lp:
    S_ISETP_U32_R       CMP_GE, P0, R55, R54, CTRL_YLD(13)
    S_BRA               .gd_done, PRED_P0, CTRL_ALU(5)

    ; Load q (R20..23), k (R24..27), v (R28..31), g (R52), beta (R53)
    S_LDG_E_128         R20, R4,  0,    CTRL_WR(0, 1)       ; q[0..3]
    S_LDG_E_128         R24, R4,  4096, CTRL_WR(1, 1)       ; k[0..3]
    S_LDG_E_128         R28, R14, 0,    CTRL_WR(2, 1)       ; v[0..3]
    S_LDG_E             R52, R6,  0,    CTRL_WR(3, 1)       ; g
    S_LDG_E             R53, R8,  0,    CTRL_WR(4, 2)       ; beta

    ; Decay S[0..3][0..3] *= g (wait g bar 3!)
    S_FMUL_R            R32, R32, R52, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R33, R52, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R52, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R52, CTRL_ALU(1)
    S_FMUL_R            R36, R36, R52, CTRL_ALU(1)
    S_FMUL_R            R37, R37, R52, CTRL_ALU(1)
    S_FMUL_R            R38, R38, R52, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R52, CTRL_ALU(1)
    S_FMUL_R            R40, R40, R52, CTRL_ALU(1)
    S_FMUL_R            R41, R41, R52, CTRL_ALU(1)
    S_FMUL_R            R42, R42, R52, CTRL_ALU(1)
    S_FMUL_R            R43, R43, R52, CTRL_ALU(1)
    S_FMUL_R            R44, R44, R52, CTRL_ALU(1)
    S_FMUL_R            R45, R45, R52, CTRL_ALU(1)
    S_FMUL_R            R46, R46, R52, CTRL_ALU(1)
    S_FMUL_R            R47, R47, R52, CTRL_ALU(6)

    ; sk[0..3] (R48..R51) = dot(S[c], k) (wait k bar 1!)
    S_FMUL_R            R48, R32, R24, CTRL_WAIT(2, 1)
    S_FMUL_R            R49, R36, R24, CTRL_ALU(1)
    S_FMUL_R            R50, R40, R24, CTRL_ALU(1)
    S_FMUL_R            R51, R44, R24, CTRL_ALU(6)
    S_FFMA_R            R48, R33, R25, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R37, R25, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R41, R25, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R45, R25, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R34, R26, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R38, R26, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R42, R26, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R46, R26, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R35, R27, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R39, R27, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R43, R27, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R47, R27, R51, CTRL_ALU(6)

    ; 4-way batched warp sum of sk[0..3] (R48..R51), scratch R57..R60
    ; Wait: before using bar 0..3 inside WARP_SUM4_F32, wait q(bar 0), v(bar 2), beta(bar 4)!
    S_NOP               CTRL_WAIT(21, 1)
    WARP_SUM4_F32       R48, R57

    ; delta[c] = beta * (v[c] - sk[c]) -> R48..R51
    S_FSUB_R            R48, R28, R48, CTRL_ALU(1)
    S_FSUB_R            R49, R29, R49, CTRL_ALU(1)
    S_FSUB_R            R50, R30, R50, CTRL_ALU(1)
    S_FSUB_R            R51, R31, R51, CTRL_ALU(6)
    S_FMUL_R            R48, R48, R53, CTRL_ALU(1)
    S_FMUL_R            R49, R49, R53, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R53, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R53, CTRL_ALU(6)

    ; Rank-1 state update: S[c, k] += delta[c] * k
    S_FFMA_R            R32, R48, R24, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R48, R25, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R48, R26, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R48, R27, R35, CTRL_ALU(1)
    S_FFMA_R            R36, R49, R24, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R49, R25, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R49, R26, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R49, R27, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R50, R24, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R50, R25, R41, CTRL_ALU(1)
    S_FFMA_R            R42, R50, R26, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R50, R27, R43, CTRL_ALU(1)
    S_FFMA_R            R44, R51, R24, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R51, R25, R45, CTRL_ALU(1)
    S_FFMA_R            R46, R51, R26, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R51, R27, R47, CTRL_ALU(6)

    ; Output y[0..3] (R48..R51) = dot(S[c], q) (q already scaled by 1/sqrt(128)!)
    S_FMUL_R            R48, R32, R20, CTRL_ALU(1)
    S_FMUL_R            R49, R36, R20, CTRL_ALU(1)
    S_FMUL_R            R50, R40, R20, CTRL_ALU(1)
    S_FMUL_R            R51, R44, R20, CTRL_ALU(6)
    S_FFMA_R            R48, R33, R21, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R37, R21, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R41, R21, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R45, R21, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R34, R22, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R38, R22, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R42, R22, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R46, R22, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R35, R23, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R39, R23, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R43, R23, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R47, R23, R51, CTRL_ALU(6)

    WARP_SUM4_F32       R48, R57

    ; Lane 0 stores y[0..3] (wait prev STG bar 5 before storing/advancing!)
    S_STG_E_128         R12, 0, R48, CTRL_RD(5, 2), PRED_P2

    ; Advance pointers for next token:
    ;   q_ptr, v_ptr += 20480B (5120*4)
    ;   g_ptr, b_ptr += 256B   (64*4)
    ;   y_ptr        += 12288B (3072*4)
    S_IMAD_WIDE_U32_I   R4,  R56, 20480, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R56, 20480, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R56, 256,   R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R56, 256,   R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R56, 12288, R12, CTRL_WAIT(32, 1)
    S_IADD3_I           R55, R55, 1, RZ, CTRL_ALU(6)
    S_BRA               .gd_lp, PRED_PT, CTRL_ALU(5)

.gd_done:
    ; Store updated S[0..3][0..3] back to ssm_state_va!
    S_STG_E_128         R10, 0,    R32, CTRL_RD(5, 1)
    S_STG_E_128         R10, 512,  R36, CTRL_RD(5, 1)
    S_STG_E_128         R10, 1024, R40, CTRL_RD(5, 1)
    S_STG_E_128         R10, 1536, R44, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 9. k_rmsnorm_swiglu_heads_f16_q38
;    Per-128-head RMSNorm(y, ssm_norm, eps=1e-6) * SiLU(z) -> FP16 [B, 3072]!
;    grid = (24, B, 1), block = 32 (1 warp/head, 4 floats/lane), regs = 40
;    c0[0x160] u64 out_f16_va    ([B, 3072] f16)
;    c0[0x168] u64 y_f32_va      ([B, 3072] f32)
;    c0[0x170] u64 z_f32_va      ([B, 3072] f32)
;    c0[0x178] u64 ssm_norm_va   ([128] f32)
;    c0[0x180] u64 state_va      ([+16] = B)
; ============================================================================
align 256
k_rmsnorm_swiglu_heads_f16_q38:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; vh (0..23)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t  (0..B-1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; y_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; z_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; ssm_norm_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    S_LDG_E             R14, R12, 16, CTRL_WR(3, 2)         ; B
    S_ISETP_U32_R       CMP_GE, P0, R2, R14, CTRL_WAIT_YLD(12, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; idx = t*3072 + vh*128 + lane*4
    S_IMAD_I            R15, R2, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 128, R15, CTRL_WAIT(2, 6)
    S_IMAD_I            R15, R0, 4, R15, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R4,  R15, 2,  R4,  CTRL_ALU(1)      ; out_f16 ptr
    S_IMAD_WIDE_U32_I   R6,  R15, 4,  R6,  CTRL_ALU(1)      ; y ptr
    S_IMAD_WIDE_U32_I   R8,  R15, 4,  R8,  CTRL_ALU(1)      ; z ptr
    S_IMAD_WIDE_U32_I   R10, R0,  16, R10, CTRL_ALU(6)      ; ssm_norm[lane*4..+3]

    S_LDG_E_128         R16, R6,  0, CTRL_WR(0, 1)          ; y[0..3]
    S_LDG_E_128         R20, R8,  0, CTRL_WR(1, 1)          ; z[0..3]
    S_LDG_E_128         R24, R10, 0, CTRL_WR(2, 4)          ; w[0..3]

    ; RMSNorm(y, eps=1e-6, dim=128)
    S_FMUL_R            R28, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R28, R17, R17, R28, CTRL_ALU(6)
    S_FFMA_R            R28, R18, R18, R28, CTRL_ALU(6)
    S_FFMA_R            R28, R19, R19, R28, CTRL_ALU(6)
    WARP_SUM_F32        R28, R29
    S_FMUL_I            R28, R28, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R28, R28, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R28, R28, CTRL_WR(0, 4)   ; rms_scale (bar 0)

    ; y_norm = y * rms * w
    S_FMUL_R            R16, R16, R28, CTRL_WAIT(1, 1)
    S_FMUL_R            R17, R17, R28, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R28, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R28, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R24, CTRL_WAIT(4, 1)      ; wait w bar 2!
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(6)

    ; SiLU(z) = z / (1 + exp(-z)) (wait z bar 1!)
    S_FMUL_I            R28, R20, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R29, R21, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R30, R22, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R31, R23, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R29, R29, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(3, 4)

    S_FADD_I            R28, R28, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R29, R29, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R30, R30, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R31, R31, F32_ONE, CTRL_WAIT(8, 6)

    S_MUFU              MUFU_RCP, R28, R28, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R29, R29, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R30, R30, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R31, R31, CTRL_WR(3, 4)

    S_FMUL_R            R20, R20, R28, CTRL_WAIT(1, 1)
    S_FMUL_R            R21, R21, R29, CTRL_WAIT(2, 1)
    S_FMUL_R            R22, R22, R30, CTRL_WAIT(4, 1)
    S_FMUL_R            R23, R23, R31, CTRL_WAIT(8, 6)

    S_FMUL_R            R16, R16, R20, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R21, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R22, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R23, CTRL_ALU(6)

    DQ_PACK4_F16        R16, R17, R18, R19, R32, R33
    S_STG_E_64          R4, 0, R32, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 10. k_qk_norm_rope_kv_256_batch_q38
;     Full Attention (D=256, rope_dim=64 split-half (i, i+32), 12 Q + 2 KV heads)
;     ctaid.x = 0..11  -> Q-head h: reads qg[t, h*512 + 0..255], RMSNorm256(q_norm),
;                         RoPE64(pos), writes q_out[t, h*256 + 0..255] (FP32)
;     ctaid.x = 12..13 -> KV-head kh = ctaid.x - 12: reads k[t, kh*256..],
;                         RMSNorm256(k_norm), RoPE64(pos), writes kv_k_f16[pos, kh, ..];
;                         AND reads v[t, kh*256..], writes kv_v_f16[pos, kh, ..] (FP16)!
;
;     Lane 0..31 owns elements (lane + k*32) for k = 0..7 -> lane holds BOTH
;     x[lane] and x[lane+32] for zero-SHFL RoPE64, and every LDG/STG is 100% coalesced!
;
;     grid = (14, B, 1), block = 32, regs = 48, smem = 0x400
;     c0[0x160] u64 qg_f32_va      ([B, 6144] f32)
;     c0[0x168] u64 k_f32_va       ([B, 512] f32)
;     c0[0x170] u64 v_f32_va       ([B, 512] f32)
;     c0[0x178] u64 q_out_f32_va   ([B, 3072] f32)
;     c0[0x180] u64 kv_k_f16_va    ([max_seq, 2, 256] f16)
;     c0[0x188] u64 kv_v_f16_va    ([max_seq, 2, 256] f16)
;     c0[0x190] u64 q_norm_va      ([256] f32)
;     c0[0x198] u64 k_norm_va      ([256] f32)
;     c0[0x1a0] u64 rope_cos_va    ([max_seq, 32] f32)
;     c0[0x1a8] u64 rope_sin_va    ([max_seq, 32] f32)
;     c0[0x1b0] u64 state_va       ([+0]=start_pos, [+16]=B)
; ============================================================================
align 256
k_qk_norm_rope_kv_256_batch_q38:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; 0..11=Q, 12..13=KV
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t (0..B-1)
    S_MOV_C0            R4, 0x1b0, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x1b4, CTRL_ALU(6)

    S_LDG_E             R6, R4, 0,  CTRL_WR(3, 1)           ; start_pos
    S_LDG_E             R7, R4, 16, CTRL_WR(3, 2)           ; B

    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_WAIT_YLD(12, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; pos (R6) = start_pos + t
    S_IADD3_R           R6, R6, R2, RZ, CTRL_ALU(6)

    ; Load rope_cos[pos, lane] (R32) & rope_sin[pos, lane] (R33) via dedicated R38:R39 & R40:R41 (0 MIO WAR!)
    S_MOV_C0            R38, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R39, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R40, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R41, 0x1ac, CTRL_ALU(6)
    S_IMAD_I            R12, R6, 32, R0, CTRL_WAIT(1, 6)    ; pos*32 + lane
    S_IMAD_WIDE_U32_I   R38, R12, 4, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R12, 4, R40, CTRL_ALU(6)
    S_LDG_E             R32, R38, 0, CTRL_WR(4, 1)          ; cos (bar 4)
    S_LDG_E             R33, R40, 0, CTRL_WR(4, 2)          ; sin (bar 4)

    ; Branch: P1 = (ctaid.x >= 12) -> KV head!
    S_ISETP_U32_I       CMP_GE, P1, R1, 12, CTRL_WAIT_YLD(2, 13)
    S_BRA               .qkr_kv, PRED_P1, CTRL_ALU(5)

    ; --- Q-head branch (h = R1 in 0..11) ---
    S_MOV_C0            R8,  0x160, CTRL_ALU(1)             ; qg_f32_va
    S_MOV_C0            R9,  0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; q_out_f32_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; q_norm_va
    S_MOV_C0            R13, 0x194, CTRL_ALU(6)

    ; src = qg_va + (t*6144 + h*512 + lane)*4
    S_IMAD_I            R14, R2, 6144, R0, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 512, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R14, 4, R8, CTRL_ALU(1)
    ; dst = q_out_va + (t*3072 + h*256 + lane)*4
    S_IMAD_I            R15, R2, 3072, R0, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 256, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R15, 4, R10, CTRL_ALU(1)
    ; norm = q_norm_va + lane*4
    S_IMAD_WIDE_U32_I   R12, R0, 4, R12, CTRL_ALU(6)

    ; Load 8 Q elements (stride 32 floats = 128B!) into R16..R23, norm weights into R24..R31
    %assign _k 0
    %rep 8
        S_LDG_E         (16+_k), R8,  (_k*128), CTRL_WR(0, 1)
        S_LDG_E         (24+_k), R12, (_k*128), CTRL_WR(1, 1)
        %assign _k (_k + 1)
    %endrep

    ; RMSNorm(256, eps=1e-6)
    S_FMUL_R            R34, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R34, R17, R17, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R18, R18, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R19, R19, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R20, R20, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R21, R21, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R22, R22, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R23, R23, R34, CTRL_ALU(6)
    WARP_SUM_F32        R34, R35
    S_FMUL_I            R34, R34, F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R34, R34, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R34, R34, CTRL_WR(0, 4)

    ; Scale x * rms * q_norm (wait rms bar 0 + norm bar 1 -> mask 3!)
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

    ; Split-half RoPE on (R16 = x[lane], R17 = x[lane+32]) using cos(R32), sin(R33) (bar 4)!
    ;   x0' = x0*cos - x1*sin
    ;   x1' = x0*sin + x1*cos
    S_FMUL_R            R36, R16, R32, CTRL_WAIT(16, 1)     ; x0*cos
    S_FMUL_R            R37, R16, R33, CTRL_ALU(6)          ; x0*sin
    S_FFMA_NEGA_R       R16, R17, R33, R36, CTRL_ALU(1)     ; x0*cos - x1*sin
    S_FFMA_R            R17, R17, R32, R37, CTRL_ALU(6)     ; x0*sin + x1*cos

    ; Store all 8 FP32 Q elements
    %assign _k 0
    %rep 8
        S_STG_E         R10, (_k*128), (16+_k), CTRL_RD(5, 1)
        %assign _k (_k + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.qkr_kv:
    ; --- KV-head branch (kh = ctaid.x - 12 in 0..1) ---
    S_IADD3_I           R1, R1, -12, RZ, CTRL_ALU(6)        ; kh (0..1)
    S_MOV_C0            R8,  0x168, CTRL_ALU(1)             ; k_f32_va
    S_MOV_C0            R9,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; v_f32_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)             ; k_norm_va
    S_MOV_C0            R13, 0x19c, CTRL_ALU(6)

    ; src_k/v = base + (t*512 + kh*256 + lane)*4
    S_IMAD_I            R14, R2, 512, R0, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 256, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)       ; k_src
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(1)       ; v_src
    S_IMAD_WIDE_U32_I   R12, R0,  4, R12, CTRL_ALU(6)       ; k_norm

    %assign _k 0
    %rep 8
        S_LDG_E         (16+_k), R8,  (_k*128), CTRL_WR(0, 1)
        S_LDG_E         (24+_k), R12, (_k*128), CTRL_WR(1, 1)
        %assign _k (_k + 1)
    %endrep

    ; RMSNorm(256, eps=1e-6) on K
    S_FMUL_R            R34, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R34, R17, R17, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R18, R18, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R19, R19, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R20, R20, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R21, R21, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R22, R22, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R23, R23, R34, CTRL_ALU(6)
    WARP_SUM_F32        R34, R35
    S_FMUL_I            R34, R34, F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R34, R34, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R34, R34, CTRL_WR(0, 4)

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

    ; RoPE64 on K (R16, R17)
    S_FMUL_R            R36, R16, R32, CTRL_WAIT(16, 1)
    S_FMUL_R            R37, R16, R33, CTRL_ALU(6)
    S_FFMA_NEGA_R       R16, R17, R33, R36, CTRL_ALU(1)
    S_FFMA_R            R17, R17, R32, R37, CTRL_ALU(6)

    ; Also load V[0..7] into R24..R31 while converting K to FP16!
    %assign _k 0
    %rep 8
        S_LDG_E         (24+_k), R10, (_k*128), CTRL_WR(4, 1)
        %assign _k (_k + 1)
    %endrep

    ; Compute kv_k_f16 and kv_v_f16 destination pointers:
    ;   dst_idx = pos*512 + kh*256 + lane  (in FP16 elements -> *2 bytes!)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)             ; kv_k_f16_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; kv_v_f16_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(6)
    S_IMAD_I            R15, R6, 512, R0, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 256, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R15, 2, R8,  CTRL_ALU(1)       ; kv_k ptr
    S_IMAD_WIDE_U32_I   R12, R15, 2, R12, CTRL_ALU(6)       ; kv_v ptr

    ; Convert K[0..7] -> FP16 (4 at a time on XU bars 0..3) & STG.E.U16 (stride 64B!)
    S_F2F_F16_F32       R16, R16, CTRL_WR(0, 1)
    S_F2F_F16_F32       R17, R17, CTRL_WR(1, 1)
    S_F2F_F16_F32       R18, R18, CTRL_WR(2, 1)
    S_F2F_F16_F32       R19, R19, CTRL_WR(3, 4)
    S_STG_E_U16         R8, 0,   R16, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R8, 64,  R17, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R8, 128, R18, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R8, 192, R19, CTRL_RD_WAIT(5, 8, 2)

    S_F2F_F16_F32       R20, R20, CTRL_WR(0, 1)
    S_F2F_F16_F32       R21, R21, CTRL_WR(1, 1)
    S_F2F_F16_F32       R22, R22, CTRL_WR(2, 1)
    S_F2F_F16_F32       R23, R23, CTRL_WR(3, 4)
    S_STG_E_U16         R8, 256, R20, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R8, 320, R21, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R8, 384, R22, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R8, 448, R23, CTRL_RD_WAIT(5, 8, 2)

    ; Wait V load (bar 4) -> convert V[0..7] -> FP16 & STG.E.U16 (stride 64B!)
    S_F2F_F16_F32       R24, R24, CTRL_WR_WAIT(0, 16, 1)
    S_F2F_F16_F32       R25, R25, CTRL_WR(1, 1)
    S_F2F_F16_F32       R26, R26, CTRL_WR(2, 1)
    S_F2F_F16_F32       R27, R27, CTRL_WR(3, 4)
    S_STG_E_U16         R12, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R12, 64,  R25, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R12, 128, R26, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R12, 192, R27, CTRL_RD_WAIT(5, 8, 2)

    S_F2F_F16_F32       R28, R28, CTRL_WR(0, 1)
    S_F2F_F16_F32       R29, R29, CTRL_WR(1, 1)
    S_F2F_F16_F32       R30, R30, CTRL_WR(2, 1)
    S_F2F_F16_F32       R31, R31, CTRL_WR(3, 4)
    S_STG_E_U16         R12, 256, R28, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R12, 320, R29, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R12, 384, R30, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R12, 448, R31, CTRL_RD_WAIT(5, 8, 2)

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 11. k_attn_gate_256_batch_f16_q38
;     Causal D=256 GQA (12 Q-heads / 2 KV-heads per GPU -> kh = qh >= 6 ? 1 : 0,
;     scale = 1/sqrt(256) = 0.0625f) + fused * sigmoid(gate) -> FP16 [B, 3072]!
;     1 warp per (qh, t), 4 warps/CTA = 4 tokens/CTA!
;     Each lane owns 8 contiguous dims [lane*8 .. lane*8+7] -> 1x LDG.E.128 per
;     KV pos for K, 1x LDG.E.128 for V, 1x STG.E.128 for final FP16 output!
;     Works identically for ANY B >= 1 and ANY start_pos >= 0!
;
;     grid = (12, ceil(B/4), 1), block = 128, regs = 64, smem = 0x400
;     c0[0x160] u64 out_f16_va     ([B, 3072] f16)
;     c0[0x168] u64 q_f32_va       ([B, 3072] f32)
;     c0[0x170] u64 qg_f32_va      ([B, 6144] f32 -> gate @ h*512 + 256)
;     c0[0x178] u64 kv_k_f16_va    ([max_seq, 2, 256] f16)
;     c0[0x180] u64 kv_v_f16_va    ([max_seq, 2, 256] f16)
;     c0[0x188] u64 state_va       ([+0]=start_pos, [+16]=B)
; ============================================================================
align 256
k_attn_gate_256_batch_f16_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; qh (0..11)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; tok_blk
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; q_f32_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; qg_f32_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; kv_k_f16_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; kv_v_f16_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    S_LDG_E             R50, R14, 0,  CTRL_WR(4, 1)         ; start_pos (bar 4)
    S_LDG_E             R51, R14, 16, CTRL_WR(4, 1)         ; B         (bar 4)

    ; t (R52) = ctaid.y * 4 + (tid >> 5)
    S_SHF_R_U32_I       R52, R0, 5, CTRL_WAIT(15, 6)
    S_IMAD_I            R52, R2, 4, R52, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R52, R51, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; end_pos (R53) = start_pos + t + 1  (causal loop p = 0..end_pos-1)
    S_IADD3_R           R53, R50, R52, RZ, CTRL_ALU(6)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(6)

    ; kh (R54) = (qh >= 6) ? 1 : 0
    S_ISETP_U32_I       CMP_GE, P1, R1, 6, CTRL_YLD(13)
    S_MOV_I             R54, 0, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(6)
    S_SEL_R             R54, R55, R54, P1, CTRL_ALU(6)

    ; Load q[t, qh, lane*8 .. +7] -> R16..R23, scale by 0.0625f
    S_IMAD_I            R56, R52, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R56, R1,  256, R56, CTRL_ALU(6)
    S_IMAD_I            R56, R3,  8,   R56, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R56, 4,   R6,  CTRL_ALU(1)     ; q_ptr
    S_IMAD_WIDE_U32_I   R4,  R56, 2,   R4,  CTRL_ALU(6)     ; out_f16_ptr
    S_LDG_E_128         R16, R6, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R20, R6, 16, CTRL_WR(0, 2)

    ; Gate ptr (R8:R9) = qg_va + (t*6144 + qh*512 + 256 + lane*8)*4
    S_IMAD_I            R57, R52, 6144, RZ, CTRL_ALU(6)
    S_IMAD_I            R57, R1,  512, R57, CTRL_ALU(6)
    S_IADD3_I           R57, R57, 256, RZ,  CTRL_ALU(6)
    S_IMAD_I            R57, R3,  8,   R57, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R57, 4,   R8,  CTRL_ALU(2)

    ; KV base pointers for p = 0: kv_base + (kh*256 + lane*8)*2
    S_IMAD_I            R58, R54, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R58, R3,  8,  R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R58, 2,  R10, CTRL_ALU(1)      ; kv_k_ptr
    S_IMAD_WIDE_U32_I   R12, R58, 2,  R12, CTRL_ALU(6)      ; kv_v_ptr

    ; Scale Q by 1/sqrt(256) = 0.0625f
    S_FMUL_I            R16, R16, F32_INV_SQRT256, CTRL_WAIT(1, 1)
    S_FMUL_I            R17, R17, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R18, R18, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R20, R20, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R21, R21, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R22, R22, F32_INV_SQRT256, CTRL_ALU(1)
    S_FMUL_I            R23, R23, F32_INV_SQRT256, CTRL_ALU(6)

    ; Init accumulators acc[0..7] = R24..R31 = 0, m (R32) = -1e30, l (R33) = 0, p (R54) = 0
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R32, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R54, 0, CTRL_ALU(6)                 ; p = 0

.at_lp:
    S_ISETP_U32_R       CMP_GE, P0, R54, R53, CTRL_YLD(13)
    S_BRA               .at_done, PRED_P0, CTRL_ALU(5)

    ; Load 8 FP16 K (R36..39) + 8 FP16 V (R40..43) via 2x LDG.E.128!
    S_LDG_E_128         R36, R10, 0, CTRL_WR(0, 1)          ; K packed f16x2 (bar 0)
    S_LDG_E_128         R40, R12, 0, CTRL_WR(1, 2)          ; V packed f16x2 (bar 1)

    ; Unpack 8 FP16 K -> R44..R49, R56, R57 (9c HADD2.F32 latency cleanly hidden!)
    S_F16_TO_F32_H0     R44, R36, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R45, R36, CTRL_ALU(1)
    S_F16_TO_F32_H0     R46, R37, CTRL_ALU(1)
    S_F16_TO_F32_H1     R47, R37, CTRL_ALU(1)
    S_F16_TO_F32_H0     R48, R38, CTRL_ALU(1)
    S_F16_TO_F32_H1     R49, R38, CTRL_ALU(1)
    S_F16_TO_F32_H0     R56, R39, CTRL_ALU(1)
    S_F16_TO_F32_H1     R57, R39, CTRL_ALU(9)               ; ensure ALL >= 9c!

    ; Dot product s = sum(q[0..7] * k[0..7]) -> R34
    S_FMUL_R            R34, R16, R44, CTRL_ALU(6)
    S_FFMA_R            R34, R17, R45, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R18, R46, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R19, R47, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R20, R48, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R21, R49, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R22, R56, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R23, R57, R34, CTRL_ALU(6)
    WARP_SUM_F32        R34, R35                            ; score s in R34

    ; Online softmax: m_new = max(m, s), alpha = exp((m - m_new)), w = exp((s - m_new))
    S_FMAX_R            R35, R32, R34, CTRL_ALU(6)          ; m_new
    S_FSUB_R            R58, R32, R35, CTRL_ALU(1)          ; m - m_new
    S_FSUB_R            R59, R34, R35, CTRL_ALU(6)          ; s - m_new
    S_FMUL_I            R58, R58, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R59, R59, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R58, R58, CTRL_WR(2, 1)   ; alpha (bar 2)
    S_MUFU              MUFU_EX2, R59, R59, CTRL_WR(3, 1)   ; w     (bar 3)

    ; Unpack 8 FP16 V -> R44..R49, R56, R57 (wait V bar 1!) while EX2 runs!
    S_F16_TO_F32_H0     R44, R40, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R45, R40, CTRL_ALU(1)
    S_F16_TO_F32_H0     R46, R41, CTRL_ALU(1)
    S_F16_TO_F32_H1     R47, R41, CTRL_ALU(1)
    S_F16_TO_F32_H0     R48, R42, CTRL_ALU(1)
    S_F16_TO_F32_H1     R49, R42, CTRL_ALU(1)
    S_F16_TO_F32_H0     R56, R43, CTRL_ALU(1)
    S_F16_TO_F32_H1     R57, R43, CTRL_ALU(9)

    ; Update m = m_new, l = l*alpha + w, acc[i] = acc[i]*alpha + w*v[i]
    S_MOV_R             R32, R35, CTRL_WAIT(12, 1)          ; wait alpha(bar2) + w(bar3)
    S_FFMA_R            R33, R33, R58, R59, CTRL_ALU(1)     ; l = l*alpha + w
    S_FMUL_R            R24, R24, R58, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R58, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R58, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R58, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R58, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R58, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R58, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R58, CTRL_ALU(6)

    S_FFMA_R            R24, R59, R44, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R59, R45, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R59, R46, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R59, R47, R27, CTRL_ALU(1)
    S_FFMA_R            R28, R59, R48, R28, CTRL_ALU(1)
    S_FFMA_R            R29, R59, R49, R29, CTRL_ALU(1)
    S_FFMA_R            R30, R59, R56, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R59, R57, R31, CTRL_ALU(1)

    ; Advance kv_k_ptr & kv_v_ptr by 1024B (2 KV heads * 256 f16 * 2B)
    S_IMAD_WIDE_U32_I   R10, R55, 1024, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R55, 1024, R12, CTRL_ALU(1)
    S_IADD3_I           R54, R54, 1, RZ, CTRL_ALU(6)
    S_BRA               .at_lp, PRED_PT, CTRL_ALU(5)

.at_done:
    ; Normalize by inv_l = 1/l AND multiply by sigmoid(gate[0..7]) -> FP16 STG.E.128!
    S_LDG_E_128         R36, R8, 0,  CTRL_WR(0, 1)          ; gate[0..3]
    S_LDG_E_128         R40, R8, 16, CTRL_WR(1, 1)          ; gate[4..7]
    S_MUFU              MUFU_RCP, R33, R33, CTRL_WR(4, 4)   ; inv_l (bar 4)

    S_FMUL_R            R24, R24, R33, CTRL_WAIT(16, 1)
    S_FMUL_R            R25, R25, R33, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R33, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R33, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R33, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R33, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R33, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R33, CTRL_ALU(6)

    ; First 4 sigmoid(gate[0..3]) (wait gate0..3 bar 0!)
    S_FMUL_I            R36, R36, F32_NEG_LOG2E, CTRL_WAIT(1, 1)
    S_FMUL_I            R37, R37, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R38, R38, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R39, R39, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R38, R38, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(4, 4)
    S_FADD_I            R36, R36, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R38, R38, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R39, R39, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R38, R38, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R39, R39, CTRL_WR(4, 4)
    S_FMUL_R            R24, R24, R36, CTRL_WAIT(1, 1)
    S_FMUL_R            R25, R25, R37, CTRL_WAIT(4, 1)
    S_FMUL_R            R26, R26, R38, CTRL_WAIT(8, 1)
    S_FMUL_R            R27, R27, R39, CTRL_WAIT(16, 6)

    ; Second 4 sigmoid(gate[4..7]) (wait gate4..7 bar 1!)
    S_FMUL_I            R40, R40, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R41, R41, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R42, R42, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R43, R43, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R40, R40, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R41, R41, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R42, R42, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R43, R43, CTRL_WR(4, 4)
    S_FADD_I            R40, R40, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R41, R41, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R42, R42, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R43, R43, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R40, R40, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R42, R42, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R43, R43, CTRL_WR(4, 4)
    S_FMUL_R            R28, R28, R40, CTRL_WAIT(1, 1)
    S_FMUL_R            R29, R29, R41, CTRL_WAIT(4, 1)
    S_FMUL_R            R30, R30, R42, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R31, R43, CTRL_WAIT(16, 6)

    ; Pack all 8 FP32 -> 4 FP16x2 regs (R44..R47) & 1x STG.E.128!
    DQ_PACK4_F16        R24, R25, R26, R27, R44, R45
    DQ_PACK4_F16        R28, R29, R30, R31, R46, R47
    S_STG_E_128         R4, 0, R44, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 12. k_gemv_q6_k_lmhead_f32_q38
;     Raw GGUF Q6_K last-token LM-head matvec: logits[row] = dot(W_q6k[row], x[5120])
;     1 warp per vocab row (4 warps/CTA = 4 rows/CTA), loops 20 SBs (5120 dims)!
;     Zero extra VRAM! ~0.6 ms/GPU for 124,160 vocab rows!
;
;     grid = ((M + 3)/4, 1, 1), block = 128, regs = 48, smem = 0x400
;     c0[0x160] u64 logits_va     ([M] f32)
;     c0[0x168] u64 w_q6k_va      ([M, 20*210=4200B] raw Q6_K)
;     c0[0x170] u64 x_f32_va      ([5120] f32)
;     c0[0x178] u32 M             (124160)
; ============================================================================
align 256
k_gemv_q6_k_lmhead_f32_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; logits_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_q6k_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; x_f32_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(6)             ; M

    S_SHF_R_U32_I       R3,  R0, 5, CTRL_WAIT(7, 6)
    S_IMAD_I            R11, R1, 4, R3, CTRL_ALU(6)         ; row = cta*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R11, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; h (R12) = lane >> 4 (0..1), j2 (R13) = (lane & 15) * 2 (0..30), is (R14) = j2 >> 4
    S_SHF_R_U32_I       R12, R2, 4, CTRL_ALU(1)
    S_LOP3_I            R13, R2, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R13, 1, CTRL_ALU(6)
    S_SHF_R_U32_I       R14, R13, 4, CTRL_ALU(1)

    ; Row base: w_ptr (R6:R7) = w_q6k_va + row * 4200
    S_IMAD_WIDE_U32_I   R6, R11, 4200, R6, CTRL_ALU(1)
    ; x base: x_ptr (R8:R9) = x_f32_va + (h*128 + j2)*4  (each SB adds +1024B!)
    S_IMAD_I            R15, R12, 128, R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)
    ; Precompute constant lane byte offsets inside 210B Q6_K block:
    ;   ql_off (R38) = h*64 + j2, qh_off (R39) = h*32 + j2, sc_off (R40) = h*8 + is
    S_IMAD_I            R38, R12, 64, R13, CTRL_ALU(1)
    S_IMAD_I            R39, R12, 32, R13, CTRL_ALU(1)
    S_IMAD_I            R40, R12, 8,  R14, CTRL_ALU(6)

    S_MOV_I             R41, 0, CTRL_ALU(1)                 ; acc = 0.0f
    S_MOV_I             R42, 0, CTRL_ALU(1)                 ; sb = 0
    S_MOV_I             R43, 1, CTRL_ALU(6)                 ; const 1

.lm_lp:
    S_ISETP_U32_I       CMP_GE, P1, R42, 20, CTRL_YLD(13)
    S_BRA               .lm_done, PRED_P1, CTRL_ALU(5)

    ; Load d_f16 (R10), ql0/ql1 (R20/21), qh0 (R22), sc0/2/4/6 (R24..27)
    S_LDG_E_U16_EF      R10, R6, 208, CTRL_WR(0, 1)
    S_IMAD_WIDE_U32_I   R16, R38, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R40, 1, R6, CTRL_ALU(6)
    S_LDG_E_U16_EF      R20, R16, 0,   CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R21, R16, 32,  CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R22, R18, 128, CTRL_WR(1, 1)
    S_LDG_E_S8_EF       R24, R28, 192, CTRL_WR(2, 1)
    S_LDG_E_S8_EF       R25, R28, 194, CTRL_WR(2, 1)
    S_LDG_E_S8_EF       R26, R28, 196, CTRL_WR(2, 1)
    S_LDG_E_S8_EF       R27, R28, 198, CTRL_WR(2, 1)

    ; Load 8 x floats (4 pairs at +0, +128, +256, +384 bytes -> 4x LDG.E.64!)
    S_LDG_E_64          R30, R8, 0,   CTRL_WR(3, 1)         ; x[0,1]
    S_LDG_E_64          R32, R8, 128, CTRL_WR(3, 1)         ; x[32,33]
    S_LDG_E_64          R34, R8, 256, CTRL_WR(4, 1)         ; x[64,65]
    S_LDG_E_64          R36, R8, 384, CTRL_WR(4, 2)         ; x[96,97]

    ; Unpack d (R10) and d*sc[0,2,4,6] (R24..R27)
    S_F16_TO_F32_H0     R10, R10, CTRL_WAIT(5, 4)           ; wait bar 0 + bar 2
    S_LOP3_I            R24, R24, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R10, CTRL_ALU(1)          ; d*sc0
    S_FMUL_R            R25, R25, R10, CTRL_ALU(1)          ; d*sc2
    S_FMUL_R            R26, R26, R10, CTRL_ALU(1)          ; d*sc4
    S_FMUL_R            R27, R27, R10, CTRL_ALU(6)          ; d*sc6

    ; First 4 weights: q1(l, l+1) * d*sc0 * x[0,1] + q2(l, l+1) * d*sc2 * x[32,33]
    S_LOP3_I            R16, R20, 15, LOP3_AND, CTRL_WAIT(2, 1) ; ql0_lo_0
    S_LOP3_I            R17, R22, 3,  LOP3_AND, CTRL_ALU(1)     ; qh0_0
    S_SHF_R_U32_I       R18, R20, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R22, 8,  CTRL_ALU(6)
    S_SHL_I             R17, R17, 4,  CTRL_ALU(1)
    S_LOP3_I            R18, R18, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 3,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(1)     ; q1_0
    S_SHL_I             R19, R19, 4,  CTRL_ALU(6)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)     ; q1_1
    S_LOP3_I            R16, R16, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R18, R18, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R16, R16, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R18, R18, F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R30, CTRL_WAIT(8, 1)          ; wait x0,x1 bar 3!
    S_FMUL_R            R18, R18, R31, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(6)
    S_FFMA_R            R41, R16, R24, R41, CTRL_ALU(1)         ; acc += (q1_0*x0 + q1_1*x1)*d*sc0

    ; q2_0, q2_1
    S_LOP3_I            R16, R21, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R22, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R21, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R22, 10, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 3,  LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4,  CTRL_ALU(1)
    S_SHL_I             R19, R19, 4,  CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R16, R16, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R18, R18, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R16, R16, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R18, R18, F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R32, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R33, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(6)
    S_FFMA_R            R41, R16, R25, R41, CTRL_ALU(1)

    ; q3_0, q3_1 (wait x64..97 bar 4!)
    S_SHF_R_U32_I       R16, R20, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R22, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R20, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R22, 12, CTRL_ALU(6)
    S_LOP3_I            R16, R16, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 3,  LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4,  CTRL_ALU(1)
    S_SHL_I             R19, R19, 4,  CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R16, R16, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R18, R18, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R16, R16, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R18, R18, F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R34, CTRL_WAIT(16, 1)
    S_FMUL_R            R18, R18, R35, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(6)
    S_FFMA_R            R41, R16, R26, R41, CTRL_ALU(1)

    ; q4_0, q4_1
    S_SHF_R_U32_I       R16, R21, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R22, 6,  CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R21, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R22, 14, CTRL_ALU(6)
    S_LOP3_I            R16, R16, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R17, R17, 3,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R18, R18, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 3,  LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4,  CTRL_ALU(1)
    S_SHL_I             R19, R19, 4,  CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_I            R16, R16, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R18, R18, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R16, R16, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R18, R18, F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R36, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R37, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(6)
    S_FFMA_R            R41, R16, R27, R41, CTRL_ALU(6)

    ; Advance w_ptr += 210B, x_ptr += 1024B, sb++
    S_IMAD_WIDE_U32_I   R6, R43, 210,  R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R43, 1024, R8, CTRL_ALU(1)
    S_IADD3_I           R42, R42, 1, RZ, CTRL_ALU(6)
    S_BRA               .lm_lp, PRED_PT, CTRL_ALU(5)

.lm_done:
    WARP_SUM_F32        R41, R16
    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R4, R11, 4, R4, CTRL_ALU(6)
    S_STG_E             R4, 0, R41, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 13a & 13b. k_argmax_p1_q38 & k_argmax_p2_q38
;     2-stage parallel argmax over M = 124,160 logits/GPU!
;     p1: grid = (256, 1, 1), block = 256, regs = 32, smem = 0x400
;       c0[0x160] u64 logits_va
;       c0[0x168] u64 part_val_va ([256] f32)
;       c0[0x170] u64 part_idx_va ([256] u32)
;       c0[0x178] u32 M           (124160)
;     p2: grid = (1, 1, 1), block = 256, regs = 32, smem = 0x400
;       c0[0x160] u64 part_val_va
;       c0[0x168] u64 part_idx_va
;       c0[0x170] u64 out_pair_va ([0]=f32 max_val, [4]=u32 global_tok_id)
;       c0[0x178] u32 vocab_off   (0 on GPU 0, 124160 on GPU 1)
; ============================================================================
%macro WARP_ARGMAX 4
    ; args: val_reg, idx_reg, tmp_v, tmp_i
    %assign _sh 16
    %rep 5
        S_SHFL_BFLY     %3, %1, _sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     %4, %2, _sh, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P3, %3, %1, CTRL_WAIT_YLD(3, 13)
        S_SEL_R         %1, %3, %1, P3, CTRL_ALU(1)
        S_SEL_R         %2, %4, %2, P3, CTRL_ALU(6)
        %assign _sh (_sh >> 1)
    %endrep
%endmacro

align 256
k_argmax_p1_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; logits_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; part_val_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; part_idx_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(6)             ; M

    ; Stride = 256 * 256 = 65536
    S_IMAD_I            R11, R1, 256, R0, CTRL_WAIT(7, 6)   ; idx
    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)       ; best_val
    S_MOV_I             R13, 0, CTRL_ALU(6)                 ; best_idx

.am1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R11, R10, CTRL_YLD(13)
    S_BRA               .am1_red, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R14, R11, 4, R4, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P1, R16, R12, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R12, R16, R12, P1, CTRL_ALU(1)
    S_SEL_R             R13, R11, R13, P1, CTRL_ALU(1)
    S_IADD3_I           R11, R11, 65536, RZ, CTRL_ALU(6)
    S_BRA               .am1_lp, PRED_PT, CTRL_ALU(5)

.am1_red:
    WARP_ARGMAX         R12, R13, R16, R17
    S_SHF_R_U32_I       R18, R0, 5, CTRL_ALU(6)             ; warp_id (0..7)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_YLD(13)
    S_STS               R18, 0,  R12, CTRL_RD(5, 1), PRED_P2
    S_STS               R18, 64, R13, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Warp 0 reduces 8 warp winners
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P1, R2, 8, CTRL_YLD(13)
    S_SHL_I             R18, R2, 2, CTRL_ALU(6)
    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(6)
    S_LDS               R12, R18, 0,  CTRL_WR(0, 1), PRED_P1
    S_LDS               R13, R18, 64, CTRL_WR(1, 4), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)
    WARP_ARGMAX         R12, R13, R16, R17
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(6)
    S_STG_E             R6, 0, R12, CTRL_RD(5, 1), PRED_P2
    S_STG_E             R8, 0, R13, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

align 256
k_argmax_p2_q38:
    S_S2R               R0, SR_TID_X,  CTRL_WR(0, 1)
    S_S2R               R2, SR_LANEID, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; part_val_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; part_idx_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; out_pair_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(6)             ; vocab_off

    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_WAIT(3, 1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(6)
    S_LDG_E             R12, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R13, R6, 0, CTRL_WR(1, 4)
    S_NOP               CTRL_WAIT(3, 1)
    WARP_ARGMAX         R12, R13, R16, R17

    S_SHF_R_U32_I       R18, R0, 5, CTRL_ALU(6)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R2, 0, CTRL_YLD(13)
    S_STS               R18, 0,  R12, CTRL_RD(5, 1), PRED_P2
    S_STS               R18, 64, R13, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P1, R2, 8, CTRL_YLD(13)
    S_SHL_I             R18, R2, 2, CTRL_ALU(6)
    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(6)
    S_LDS               R12, R18, 0,  CTRL_WR(0, 1), PRED_P1
    S_LDS               R13, R18, 64, CTRL_WR(1, 4), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)
    WARP_ARGMAX         R12, R13, R16, R17
    S_IADD3_R           R13, R13, R10, RZ, CTRL_ALU(6)      ; global_tok_id = local_idx + vocab_off
    S_STG_E             R8, 0, R12, CTRL_RD(5, 1), PRED_P2
    S_STG_E             R8, 4, R13, CTRL_RD(5, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
