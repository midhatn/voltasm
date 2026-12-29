; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_gdn_multislot_v2_sm70.asm - Pipelined Multi-Slot Fused 24-V-Head
;   Gated DeltaNet Decode Micro-Megakernel (V2) for NVIDIA Volta SM70 (GV100).
;   Pure x86-64 NASM -> Native Volta SM70 SASS Machine Code (zero nvcc/libc).
;
; Drop-in 0-ULP bit-exact replacement for k_gdn_decode_fused_multislot_sm70
; (same cbuf0 ABI 0x160..0x1c4, same 64 B GdnSlotDesc, same grid=(24,n_slots,1),
;  block=512, regs=64 [MaxR <= R61 -> 2 CTAs/SM = 160 resident CTAs], +0 B VRAM):
;
;   1. Early Stage-0 half=0 S-state streaming prefetch (4x LDG.E.128.EF -> R32..47,
;      bar 4, addr R50:51) issued BEFORE Stage 1A/1B, hiding ~350c HBM2 read latency.
;   2. Fused 16/16-warp Stage 1A + Stage 1B at B == 1 (T9 B=16, Sarathi decode):
;      warps 0..11 run Q/K/V Conv4+SiLU+L2Norm while warps 12..15 simultaneously
;      run W_alpha/W_beta dot products (zero idle warps; single shared BAR.SYNC).
;   3. 2x ping-pong software-pipelined 5-iter W_alpha/W_beta loop (bar 0 <-> bar 1,
;      LDG rd_bar=2, 6 concurrent LDG.E.64s, exact 0-ULP FP32 accumulation order).
;   4. Per-token s_qk_red[8, 8] (0x3100..0x31FF) deletes the 2nd BAR.SYNC/token
;      in Stage 1B (-1 BAR.SYNC @ B=1, -4 @ U=4, -8 @ B=8); shared Stage 1A-2
;      Kahan gates also eliminate the Stage 1A->1B BAR.SYNC for B >= 2.
;   5. Triple-overlapped half=0 -> half=1 transition: half=0 S STG (R32..47, R50:51,
;      bar 5) + half=1 S LDG (R16..31, R48:49, bar 4) + z load & SiLU(z) pre-stage
;      (R0..15, bars 0/2/3 -> SMEM s_z_silu @ 0x4100..0x50FF) all run in parallel.
;   6. Zero-LDG Stage 3 (RMSNorm + ssm_norm + s_z_silu -> out_f16) overlaps 100%
;      with half=1 S STG (bar 5 drained only before EXIT); staggered g / (k,v) waits
;      in Stage 2 hide k,v LDS behind 16x S*=g FMULs.
;
; SMEM layout (0x5100 = 20,736 B = 20.25 KiB; 2 * 20.25 = 40.5 <= 64 KiB 0x11):
;   0x0000..0x0FFF (4096 B): s_q[8, 128] f32       (t*512 + dim*4)
;   0x1000..0x1FFF (4096 B): s_k[8, 128] f32       (t*512 + dim*4)
;   0x2000..0x2FFF (4096 B): s_v[8, 128] f32       (t*512 + vc*4)
;   0x3000..0x3FFF (4096 B): s_y[8, 128] f32       (t*512 + vc*4)
;     (Stage 1 scratch aliasing s_y, strictly dead before Stage 2 BAR.SYNC:)
;     0x3000..0x307F (128 B): s_ab_a[8, 4] f32     (t*16 + s_sub*4)
;     0x3080..0x30FF (128 B): s_ab_b[8, 4] f32     (t*16 + s_sub*4)
;     0x3100..0x31FF (256 B): s_qk_red[8, 8] f32   (t*32 + w*4; LDS.128 +grp*16)
;   0x4000..0x401F ( 32 B): s_g[8] f32             (t*4)
;   0x4020..0x403F ( 32 B): s_beta[8] f32          (t*4)
;   0x4040..0x40BF (128 B): s_rms[8, 4] f32        (t*16 + s_sub*4)
;   0x40C0..0x40FF ( 64 B): s_desc                 (cached 64 B desc[slot_idx])
;   0x4100..0x50FF (4096 B): s_z_silu[8, 128] f32  (t*512 + vc*4, pre-staged!)
; ============================================================================

%ifndef GMS2_MACROS_DEFINED
%define GMS2_MACROS_DEFINED

%define GMS2_F32_ZERO           0x00000000
%define GMS2_F32_ONE            0x3f800000
%define GMS2_F32_NEG_ONE        0xbf800000
%define GMS2_F32_EPS_1E6        0x358637bd
%define GMS2_F32_INV_128        0x3c000000
%define GMS2_F32_INV_SQRT128    0x3db504f3
%define GMS2_F32_LOG2E          0x3fb8aa3b
%define GMS2_F32_NEG_LOG2E      0xbfb8aa3b
%define GMS2_F32_LN2            0x3f317218

%macro GMS2_MEMBAR_ALL_GPU 1
    dq 0x0000000000007992
    dq (0x000000000000a000 | (%1))
%endmacro

%macro GMS2_STG_E_STRONG_GPU 3-4 PRED_PT
    dq (0x0386 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 255) << 32))
    dq (0x0000000000114900 | (%3))
%endmacro

%macro GMS2_LDG_E_128_STRONG_GPU 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f4d00 | (%4))
%endmacro

%macro GMS2_WARP_SUM_F32 3
    %assign _gms2_wt (1 << (%3))
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_gms2_wt, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_gms2_wt, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_gms2_wt, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_gms2_wt, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_gms2_wt, 6)
%endmacro

%macro GMS2_KAHAN_GATES 11
    S_FADD_R            %5, %1, %4, CTRL_ALU(1)             ; x = raw_a + dt_bias
    S_FMUL_I            %7, %2, GMS2_F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_ABS_R        %8, RZ, %5, CTRL_ALU(6)             ; |x|
    S_MUFU              MUFU_EX2, %7, %7, CTRL_WR(1, 1)     ; exp(-raw_b) (bar 1)
    S_FMUL_I            %8, %8, GMS2_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, %8, %8, CTRL_WR(2, 4)     ; u = exp(-|x|) (bar 2)
    S_FADD_I            %7, %7, GMS2_F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            %9, %8, GMS2_F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, %7, %7, CTRL_WR(1, 1)     ; beta_sig (bar 1)
    S_FADD_I            %10, %9, GMS2_F32_NEG_ONE, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %11, %9, CTRL_WR(2, 1)    ; 1/(1+u) (bar 2)
    S_FSUB_R            %10, %8, %10, CTRL_ALU(6)           ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, %8, %9, CTRL_WR(3, 1)     ; log2(1+u) (bar 3)
    S_FMUL_R            %10, %10, %11, CTRL_WAIT(4, 1)      ; lo / (1+u)
    S_FMAX_R            %5, %5, RZ, CTRL_ALU(6)             ; max(x, 0)
    S_FFMA_I            %8, %8, GMS2_F32_LN2, %10, CTRL_WAIT(8, 6) ; ln(1+u)
    S_FADD_R            %5, %5, %8, CTRL_ALU(6)             ; softplus(x)
    S_FMUL_R            %5, %5, %3, CTRL_ALU(6)             ; A * softplus(x)
    S_FMUL_I            %5, %5, GMS2_F32_LOG2E, CTRL_ALU(6) ; log2(g) <= 0
    S_MUFU              MUFU_EX2, %6, %5, CTRL_WR(2, 4)     ; g = exp(...) (bar 2)
    S_NOP               CTRL_WAIT(6, 1)                     ; wait bar 1 + bar 2
%endmacro

; 0-ULP FP16x4 -> FP32 convert & accumulate into acc_a0(R28,E), acc_a1(R29,O),
; acc_b0(R30,E), acc_b1(R31,O) with 0 register-bank notes and 0 touch to R32..47 / bar 4.
; Args: %1=X_even, %2=X_odd, %3=Wa_even, %4=Wa_odd, %5=Wb_even, %6=Wb_odd, %7=wait_mask
%macro GMS2_AB_MAC4 7
    S_F16_TO_F32_H0     R0,  %1, CTRL_WAIT(%7, 1)           ; X0 (E)
    S_F16_TO_F32_H1     R14, %1, CTRL_ALU(1)                ; X1 (E)
    S_F16_TO_F32_H0     R1,  %3, CTRL_ALU(1)                ; Wa0 (O)
    S_F16_TO_F32_H1     R11, %3, CTRL_ALU(1)                ; Wa1 (O)
    S_F16_TO_F32_H0     R13, %5, CTRL_ALU(1)                ; Wb0 (O)
    S_F16_TO_F32_H1     R15, %5, CTRL_ALU(1)                ; Wb1 (O)
    S_F16_TO_F32_H0     R48, %2, CTRL_ALU(1)                ; X2 (E)
    S_F16_TO_F32_H1     %1,  %2, CTRL_ALU(1)                ; X3 (E)
    S_F16_TO_F32_H0     R49, %4, CTRL_ALU(1)                ; Wa2 (O)
    S_F16_TO_F32_H1     %4,  %4, CTRL_ALU(1)                ; Wa3 (O)
    S_F16_TO_F32_H0     %2,  %6, CTRL_ALU(1)                ; Wb2 (O)
    S_F16_TO_F32_H1     %6,  %6, CTRL_ALU(9)                ; Wb3 (O) (>=9c FP16x2 law!)

    S_FFMA_R            R28, R0,  R1,  R28, CTRL_ALU(1)
    S_FFMA_R            R29, R14, R11, R29, CTRL_ALU(1)
    S_FFMA_R            R30, R0,  R13, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R14, R15, R31, CTRL_ALU(4)
    S_FFMA_R            R28, R48, R49, R28, CTRL_ALU(1)
    S_FFMA_R            R29, %1,  %4,  R29, CTRL_ALU(1)
    S_FFMA_R            R30, R48, %2,  R30, CTRL_ALU(1)
    S_FFMA_R            R31, %1,  %6,  R31, CTRL_ALU(1)
%endmacro

%macro GMS2_PAD_256 0
    %rep 16
        %if (($ - $$) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

%endif ; GMS2_MACROS_DEFINED

global k_gdn_decode_fused_multislot_v2_sm70

align 256
k_gdn_decode_fused_multislot_v2_sm70:
    ; ---- Stage 0: Persistent Setup (R52..R61) + Load 64 B Descriptor -> SMEM ----
    S_S2R               R52, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..511) (E)
    S_S2R               R55, SR_CTAID_X, CTRL_WR(1, 1)      ; vh  (0..23)  (O)
    S_S2R               R56, SR_CTAID_Y, CTRL_WR(2, 1)      ; slot_idx     (E)
    S_S2R               R54, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31) (E)

    S_MOV_C0            R0,  0x1c4, CTRL_ALU(1)             ; n_slots
    S_MOV_C0            R2,  0x1b8, CTRL_ALU(1)             ; desc_va lo
    S_MOV_C0            R3,  0x1bc, CTRL_ALU(1)             ; desc_va hi
    S_MOV_I             R61, 1,     CTRL_WAIT(15, 6)        ; wait S2R(0..3); R61 = 1 (O)

    ; CTA-uniform bounds guards (safe before BAR.SYNC)
    S_ISETP_U32_R       CMP_GE, P0, R56, R0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GE, P0, R55, 24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R53, R52, 5, CTRL_ALU(1)            ; w = tid >> 5 (0..15) (O)
    S_LOP3_I            R57, R55, 7, LOP3_AND, CTRL_ALU(1)  ; kh = vh & 7 (0..7)   (O)

    ; Coalesced 64 B descriptor load by tid < 16 -> SMEM s_desc (0x40C0..0x40FF)
    S_ISETP_U32_I       CMP_GE, P0, R52, 16, CTRL_YLD(13)
    S_BRA               .gms2_desc_sync, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R4,  R56, 4, CTRL_ALU(6)            ; slot_idx * 16 dwords
    S_IADD3_R           R4,  R4,  R52, RZ, CTRL_ALU(6)      ; + tid
    S_IMAD_WIDE_U32_I   R2,  R4,  4,   R2, CTRL_ALU(6)      ; &desc[slot_idx].dw[tid]
    S_LDG_E             R6,  R2,  0, CTRL_WR(0, 1)
    S_SHL_I             R5,  R52, 2, CTRL_ALU(6)            ; tid * 4
    S_STS               R5,  0x40C0, R6, CTRL_RD_WAIT(5, 1, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gms2_desc_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Broadcast state_va (R2:R3), kv_post_va (R4:R5), ssm_state_va (R50:R51) from s_desc
    S_LDS_64            R2,  RZ, 0x40D8, CTRL_WR(0, 1)      ; state_va
    S_LDS_64            R4,  RZ, 0x40E0, CTRL_WR(1, 1)      ; kv_post_va
    S_LDS_64            R50, RZ, 0x40D0, CTRL_WR(2, 2)      ; ssm_state_va
    S_LDG_E_64          R58, R2, 16, CTRL_WR_WAIT(3, 1, 2)  ; R58=B, R59=call_seq (wait bar 0)
    S_MOV_C0            R6,  0x1c0, CTRL_WAIT(2, 6)         ; gdn_layer_id (wait bar 1)
    S_LOP3_R            R4,  R4, R5, LOP3_OR, CTRL_WAIT(8, 6) ; wait bar 3 (B, call_seq)

    ; CTA-uniform exit if B == 0; clamp B <= 8
    S_ISETP_U32_I       CMP_EQ, P0, R58, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R58, 8, CTRL_YLD(13)
    S_SEL_I             R58, R58, 8, P0, CTRL_ALU(6)

    ; R60 = spec_mode (kv_post_va != 0), R59 = epoch1 = call_seq*96 + layer*2 + 1
    S_IMAD_I            R59, R59, 96, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R4, 0, CTRL_ALU(6)
    S_IMAD_I            R59, R6,  2,  R59, CTRL_ALU(1)
    S_SEL_I             R60, R61, 0,  P0, CTRL_ALU(6)
    S_IADD3_I           R59, R59, 1,  RZ, CTRL_ALU(1)

    ; ---- Early half=0 S-State Streaming Prefetch (R32..R47, bar 4, .EF) ----
    ; Issued BEFORE Stage 1A/1B so ~350c HBM2 read latency overlaps 100% with Stage 1!
    ; INVARIANT: Stage 1A/1B/1A-2/1C NEVER touch R32..R47, R50:R51, or bar 4!
    S_IMAD_I            R0, R55, 128, RZ, CTRL_ALU(6)       ; vh * 128
    S_IMAD_I            R0, R53, 4,   R0, CTRL_ALU(6)       ; + w * 4 (half=0: 0..60)
    S_SHL_I             R0, R0,  7,   CTRL_ALU(6)           ; * 128
    S_IMAD_I            R0, R54, 4,   R0, CTRL_WAIT(4, 6)   ; + lane * 4; wait bar 2 (ssm_state_va)
    S_IMAD_WIDE_U32_I   R50, R0, 4, R50, CTRL_ALU(6)        ; ssm_ptr0 (R50:R51)
    S_LDG_E_128_EF      R32, R50, 0,    CTRL_WR(4, 1)       ; S col 0 (bar 4!)
    S_LDG_E_128_EF      R36, R50, 512,  CTRL_WR(4, 1)       ; S col 1 (bar 4!)
    S_LDG_E_128_EF      R40, R50, 1024, CTRL_WR(4, 1)       ; S col 2 (bar 4!)
    S_LDG_E_128_EF      R44, R50, 1536, CTRL_WR(4, 2)       ; S col 3 (bar 4!)

    ; ========================================================================
    ; STAGE 1 DISPATCH:
    ;   B == 1 (P5=1): Fused 16/16-warp Stage 1A+1B!
    ;     Warps 0..11 jump to Stage 1B (Q/K/V Conv4+SiLU+L2Norm) while
    ;     Warps 12..15 run Stage 1A (W_ab t=0) -> both meet at .gms2_qkv_bar1!
    ;   B >= 2 (P5=0): All 16 warps run Stage 1A (4 tokens x 4 K-slices),
    ;     then fall straight into Stage 1B (0 extra BAR.SYNC!).
    ;   Shared Stage 1A-2 (Kahan gates) runs once right after .gms2_qkv_end.
    ; ========================================================================
    S_ISETP_U32_I       CMP_EQ, P5, R58, 1, CTRL_ALU(1)     ; P5 = (B == 1) (CTA-uniform)
    S_ISETP_U32_I       CMP_LT, P0, R53, 12, CTRL_ALU(1)    ; w < 12
    S_LOP3_I            R10, R53, 3, LOP3_AND, CTRL_ALU(1)  ; s_sub = w & 3 (0..3)
    S_SHF_R_U32_I       R2,  R53, 2, CTRL_ALU(1)            ; t = w >> 2 (0..3)
    S_LDS               R3,  RZ, 0x40F8, CTRL_WR(0, 3)      ; tok_off (bar 0; >=4c for R2!)
    S_SEL_R             R2,  RZ, R2, P5, CTRL_WAIT_YLD(1, 13) ; if B==1, t=0; wait tok_off; P0/P5 >=12c
    S_BRA               .gms2_s1a_tlp, PRED_NP5, CTRL_ALU(5)
    S_BRA               .gms2_s1b_start, PRED_P0, CTRL_ALU(5) ; B==1 && w<12 -> Stage 1B in parallel!

    ; ========================================================================
    ; STAGE 1A: 2x Software-Pipelined 4-Way K-Split FP16 W_alpha + W_beta
    ;   5 ping-pong iterations (bar 0 <-> bar 1, LDG rd_bar=2) = 10 steps exact!
    ;   Uses R0..R31, R48..R49 & bars 0,1,2,3 ONLY (0 touch to R32..R47 / bar 4).
    ; ========================================================================
.gms2_s1a_tlp:
    S_ISETP_U32_R       CMP_GE, P0, R2, R58, CTRL_YLD(13)
    S_BRA               .gms2_s1a_done, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R4, 0x180, CTRL_ALU(1)              ; w_alpha_f16_va
    S_MOV_C0            R5, 0x184, CTRL_ALU(1)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)              ; w_beta_f16_va
    S_MOV_C0            R7, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)              ; x_f16_base_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_IADD3_R           R0, R3, R2, RZ, CTRL_ALU(6)         ; global_t = tok_off + t

    ; k0 = s_sub*1280 + lane*4
    S_IMAD_I            R14, R10, 1280, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R54, 4, R14, CTRL_ALU(6)       ; k0
    S_IMAD_I            R15, R55, 5120, R14, CTRL_ALU(1)    ; vh*5120 + k0
    S_IMAD_I            R14, R0,  5120, R14, CTRL_ALU(6)    ; (tok_off+t)*5120 + k0
    S_IMAD_WIDE_U32_I   R4,  R15, 2, R4, CTRL_ALU(1)        ; wa_ptr
    S_IMAD_WIDE_U32_I   R6,  R15, 2, R6, CTRL_ALU(1)        ; wb_ptr
    S_IMAD_WIDE_U32_I   R8,  R14, 2, R8, CTRL_ALU(6)        ; x_ptr

    S_MOV_I             R28, GMS2_F32_ZERO, CTRL_ALU(1)     ; acc_a0 (E)
    S_MOV_I             R29, GMS2_F32_ZERO, CTRL_ALU(1)     ; acc_a1 (O)
    S_MOV_I             R30, GMS2_F32_ZERO, CTRL_ALU(1)     ; acc_b0 (E)
    S_MOV_I             R31, GMS2_F32_ZERO, CTRL_ALU(1)     ; acc_b1 (O)
    S_MOV_I             R12, 0, CTRL_ALU(1)                 ; j = 0..4

    ; Prologue: prefetch step 0 (bar 0, rd_bar=2)
    S_LDG_E_64          R16, R8, 0, CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_LDG_E_64_NC       R18, R4, 0, CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_LDG_E_64_NC       R20, R6, 0, CTRL_WR_RD_WAIT(0, 2, 0, 2)

.gms2_ab_lp:
    ; Prefetch step 2j+1 (+256 B -> bar 1, rd_bar=2) overlapped w/ step 2j compute!
    S_LDG_E_64          R22, R8, 256, CTRL_WR_RD_WAIT(1, 2, 0, 1)
    S_LDG_E_64_NC       R24, R4, 256, CTRL_WR_RD_WAIT(1, 2, 0, 1)
    S_LDG_E_64_NC       R26, R6, 256, CTRL_WR_RD_WAIT(1, 2, 0, 2)

    GMS2_AB_MAC4        R16, R17, R18, R19, R20, R21, 1     ; wait bar 0 & MAC step 2j

    ; Wait rd_bar 2 (step 2j+1 addr read done), advance ptrs += 512, prefetch step 2j+2 if j+1<5
    S_IADD3_I           R12, R12, 1,   RZ, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R4,  R61, 512, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R61, 512, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 512, R8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P1, R12, 5, CTRL_YLD(13)    ; P1 = (j < 5); also >=6c for R4/R6/R8!
    S_LDG_E_64          R16, R8, 0, CTRL_WR_RD_WAIT(0, 2, 0, 1), PRED_P1
    S_LDG_E_64_NC       R18, R4, 0, CTRL_WR_RD_WAIT(0, 2, 0, 1), PRED_P1
    S_LDG_E_64_NC       R20, R6, 0, CTRL_WR_RD_WAIT(0, 2, 0, 2), PRED_P1

    GMS2_AB_MAC4        R22, R23, R24, R25, R26, R27, 2     ; wait bar 1 & MAC step 2j+1
    S_BRA               .gms2_ab_lp, PRED_P1, CTRL_ALU(5)

    ; Drain bar 0 + rd_bar 2 (safety on exit) & exact 5-step interleaved 32-lane warp reduction
    S_FADD_R            R24, R28, R29, CTRL_WAIT(5, 1)
    S_FADD_R            R25, R30, R31, CTRL_ALU(6)
    %assign _gms2absh 16
    %rep 5
        S_SHFL_BFLY     R20, R24, _gms2absh, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R25, _gms2absh, CTRL_WR(1, 4)
        S_FADD_R        R24, R24, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R25, R25, R21, CTRL_WAIT(2, 6)
        %assign _gms2absh (_gms2absh >> 1)
    %endrep

    ; Lane 0 stores s_ab_a[t, s_sub] (0x3000) & s_ab_b[t, s_sub] (0x3080) on bar 3
    S_SHL_I             R12, R2,  4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R54, 0, CTRL_ALU(6)
    S_IMAD_I            R12, R10, 4, R12, CTRL_YLD(12)
    S_STS               R12, 0x3000, R24, CTRL_RD(3, 1), PRED_P1
    S_STS               R12, 0x3080, R25, CTRL_RD(3, 2), PRED_P1
    S_IADD3_I           R2,  R2,  4, RZ,  CTRL_WAIT(8, 6)   ; wait bar 3; t += 4
    S_BRA               .gms2_s1a_tlp, PRED_PT, CTRL_ALU(5)

.gms2_s1a_done:
    ; If B == 1 (P5, warps 12..15 ONLY): set Stage 1B exit state & join warps 0..11 at .gms2_qkv_bar1!
    S_BRA               .gms2_s1b_start, PRED_NP5, CTRL_ALU(5)
    S_MOV_I             R48, 0, CTRL_ALU(1)                 ; t = 0
    S_ISETP_U32_I       CMP_NE, P3, RZ, 0, CTRL_ALU(1)      ; P3 = 0 (not Q/K)
    S_ISETP_U32_I       CMP_NE, P6, RZ, 0, CTRL_ALU(1)      ; P6 = 0 (not active Q/K/V)
    S_ISETP_U32_I       CMP_NE, P4, R60, 0, CTRL_YLD(12)    ; P4 = spec_mode
    S_BRA               .gms2_qkv_bar1, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; STAGE 1B: Unified Single-Pass Q + K + V Conv4 + SiLU + Q/K L2-Norm!
    ;   Per-token s_qk_red[t, 8] (0x3100 + t*32) -> ONLY 1 BAR.SYNC per token!
    ;   Uses R0..R31, R48 & bars 0,1,2,3 ONLY (0 touch to R32..R47 / R50:51 / bar 4).
    ; ========================================================================
.gms2_s1b_start:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    S_SHF_R_U32_I       R29, R52, 7, CTRL_ALU(1)            ; grp (0=Q, 1=K, 2=V, 3=idle)
    S_LOP3_I            R28, R52, 127, LOP3_AND, CTRL_ALU(1); dim (0..127)
    S_SHF_R_U32_I       R0,  R55, 3, CTRL_ALU(6)            ; vh >> 3 (0 iff vh < 8)
    S_ISETP_U32_I       CMP_NE, P4, R60, 0, CTRL_ALU(1)     ; P4 = spec_mode (CTA-uniform)
    S_ISETP_U32_I       CMP_EQ, P1, R0,  0, CTRL_ALU(1)     ; P1 = (vh < 8)
    S_ISETP_U32_I       CMP_LT, P3, R29, 2, CTRL_ALU(1)     ; P3 = (grp < 2)
    S_ISETP_U32_I       CMP_EQ, P0, R29, 2, CTRL_ALU(6)     ; P0 = (grp == 2) [V]

    S_SEL_I             R1, R61, 0, P3, CTRL_ALU(1)
    S_SEL_I             R2, R61, 0, P1, CTRL_ALU(1)
    S_SEL_I             R3, R61, 0, P0, CTRL_ALU(6)
    S_LOP3_R            R4, R60, R61, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R2, R2,  R4,  LOP3_OR,  CTRL_ALU(6)
    S_LOP3_R            R1, R1,  R2,  LOP3_AND, CTRL_ALU(6) ; is_qk_act
    S_LOP3_R            R14, R1, R3,  LOP3_OR,  CTRL_ALU(6) ; is_act

    S_ISETP_U32_I       CMP_NE, P3, R1,  0, CTRL_ALU(1)     ; P3 = is_qk_act
    S_ISETP_U32_I       CMP_NE, P6, R14, 0, CTRL_YLD(13)    ; P6 = is_act
    S_BRA               .gms2_qkv_tinit, PRED_NP6, CTRL_ALU(5)

    S_SEL_R             R10, R55, R57, P0, CTRL_ALU(1)
    S_SHL_I             R14, R3, 10, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R29, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R29, 0, CTRL_ALU(6)
    S_IMAD_I            R10, R10, 128, R28, CTRL_ALU(1)
    S_MOV_I             R11, GMS2_F32_ONE, CTRL_ALU(1)
    S_MOV_I             R12, GMS2_F32_INV_SQRT128, CTRL_ALU(1)
    S_SEL_I             R0,  R61, 0, P2, CTRL_ALU(6)
    S_SEL_R             R11, R11, R12, P1, CTRL_ALU(1)      ; L2_scale
    S_IMAD_I            R15, R29, 1024, R10, CTRL_ALU(1)    ; ch
    S_IADD3_R           R14, R14, R10, RZ, CTRL_ALU(1)      ; kv_rel
    S_LOP3_R            R0,  R0,  R60, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R0, 0, CTRL_ALU(1)      ; P5 = write kv_post (K or V)
    S_ISETP_U32_I       CMP_EQ, P2, R54, 0, CTRL_ALU(1)     ; P2 = (lane == 0)
    S_SHL_I             R30, R53, 2, CTRL_ALU(1)            ; w * 4 (advances += 32/tok)
    S_SHL_I             R31, R29, 4, CTRL_ALU(1)            ; grp * 16 (advances += 32/tok)
    S_SHL_I             R27, R29, 12, CTRL_ALU(6)           ; grp * 4096
    S_IMAD_I            R27, R28, 4, R27, CTRL_ALU(1)       ; + dim * 4

    ; Load conv_w_t[0..3, ch] -> EVEN regs (R16, R18, R20, R22) via _NC (bar 0)
    S_MOV_C0            R0, 0x190, CTRL_ALU(1)
    S_MOV_C0            R1, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R0, R15, 4, R0, CTRL_ALU(6)
    S_LDG_E_NC          R16, R0, 0,     CTRL_WR(0, 1)
    S_LDG_E_NC          R18, R0, 20480, CTRL_WR(0, 1)
    S_LDG_E_NC          R20, R0, 40960, CTRL_WR(0, 1)
    S_LDG_E_NC          R22, R0, 61440, CTRL_WR(0, 2)

    S_LDS_64            R2, RZ, 0x40D8, CTRL_WR(2, 1)       ; state_va
    S_LDS_64            R6, RZ, 0x40C0, CTRL_WR(2, 1)       ; conv_st0_va
    S_LDS_64            R8, RZ, 0x40C8, CTRL_WR(2, 2)       ; conv_st1 / conv_hist
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(6)

    S_BRA               .gms2_qkv_spec, PRED_P4, CTRL_ALU(5)

    ; Normal mode: conv_parity selects src (R4:R5) & dst (R8:R9)
    S_LDG_E             R10, R2, 24, CTRL_WR(2, 2)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_EQ, P1, R10, 0, CTRL_YLD(13)
    S_SEL_R             R4, R6, R8, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R9, P1, CTRL_ALU(1)
    S_SEL_R             R8, R8, R6, P1, CTRL_ALU(1)
    S_SEL_R             R9, R9, R7, P1, CTRL_ALU(6)
    S_BRA               .gms2_qkv_ld_h, PRED_PT, CTRL_ALU(5)

.gms2_qkv_spec:
    ; Mech-D mode: R24=prev_a, R25=curr_slot (preserves R0:R1 conv_w addr on bar 0 & R32..R47!)
    S_LDG_E_64          R24, R2, 32, CTRL_WR(2, 2)
    S_ISETP_U32_I       CMP_EQ, P1, R24, 0, CTRL_WAIT_YLD(4, 13)
    S_IMAD_WIDE_U32_I   R4, R24, 20480, R8, CTRL_ALU(6)
    S_SEL_R             R4, R6, R4, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R5, P1, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R25, R25, 15, CTRL_ALU(6)
    S_IADD3_R           R25, R25, R14, RZ, CTRL_ALU(1)
    S_LDS_64            R12, RZ, 0x40E0, CTRL_WR(2, 2)      ; kv_post_va
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R12, R25, 4, R12, CTRL_ALU(6)       ; kv_post_ptr

.gms2_qkv_ld_h:
    ; Load [h0, h1, h2] -> ODD regs (R17, R19, R21) on bar 1
    S_LDG_E             R17, R4, 0,     CTRL_WR(1, 1)
    S_LDG_E             R19, R4, 20480, CTRL_WR(1, 1)
    S_LDG_E             R21, R4, 40960, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 6)                     ; wait conv_w(0) + h0..2(1)

    S_BRA               .gms2_qkv_h_ok, PRED_NP4, CTRL_ALU(5)
    S_STG_E             R6, 0,     R17, CTRL_RD(3, 1), PRED_NP1
    S_STG_E             R6, 20480, R19, CTRL_RD(3, 1), PRED_NP1
    S_STG_E             R6, 40960, R21, CTRL_RD(3, 1), PRED_NP1
    S_STG_E             R8, 0,     R17, CTRL_RD(3, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(3, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(3, 2)
    S_IMAD_WIDE_U32_I   R8, R61, 61440, R8, CTRL_WAIT(8, 1)

.gms2_qkv_h_ok:
    S_LDS               R10, RZ, 0x40F8, CTRL_WR(0, 1)      ; tok_off
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; qkv_in_base_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(2)
    S_IMAD_I            R10, R10, 5120, R15, CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R6,  R10, 4,    R6,  CTRL_ALU(6)    ; qkv_in_ptr

    S_BRA               .gms2_qkv_tinit, PRED_NP4, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1b0, CTRL_ALU(1)              ; qk_buf_base_va
    S_MOV_C0            R5, 0x1b4, CTRL_ALU(1)
    S_SHL_I             R14, R56, 14, CTRL_ALU(6)
    S_IMAD_I            R14, R29, 8192, R14, CTRL_ALU(6)
    S_IMAD_I            R14, R57, 1024, R14, CTRL_ALU(6)
    S_IADD3_R           R14, R14, R28,  RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 4,    R4,  CTRL_ALU(6)    ; qk_out_ptr

.gms2_qkv_tinit:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_MOV_I             R48, 0, CTRL_ALU(6)                 ; t = 0 (R48, leaves R0..R3 free!)

.gms2_qkv_lp:
    S_ISETP_U32_R       CMP_GE, P0, R48, R58, CTRL_YLD(13)
    S_BRA               .gms2_qkv_end, PRED_P0, CTRL_ALU(5)

    S_BRA               .gms2_qkv_bar1, PRED_NP6, CTRL_ALU(5)

    ; h3 (O) on bar 1 (NEVER touches bar 4!)
    S_LDG_E             R23, R6, 0, CTRL_WR(1, 1)
    S_FMUL_R            R24, R16, R17, CTRL_ALU(6)
    S_FFMA_R            R24, R18, R19, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R20, R21, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R22, R23, R24, CTRL_WAIT(2, 6) ; wait h3 (bar 1)
    S_STG_E             R8, 0, R23, CTRL_RD(3, 1), PRED_P4  ; spec: raw h3 -> conv_hist[3+t]

    S_MOV_R             R17, R19, CTRL_ALU(1)
    S_MOV_R             R19, R21, CTRL_ALU(1)
    S_MOV_R             R21, R23, CTRL_ALU(1)

    ; Exact SiLU(y) -> R24 (bar 2)
    S_FMUL_I            R25, R24, GMS2_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(2, 4)
    S_FADD_I            R25, R25, GMS2_F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(2, 4)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(4, 6)

    S_BRA               .gms2_qkv_bar1, PRED_NP3, CTRL_ALU(5)
    S_FMUL_R            R25, R24, R24, CTRL_ALU(6)
    GMS2_WARP_SUM_F32   R25, R26, 0
    S_STS               R30, 0x3100, R25, CTRL_RD(3, 2), PRED_P2

.gms2_qkv_bar1:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; SINGLE BAR.SYNC per token! Makes s_qk_red[t, 0..7] (AND s_ab_a/b on t=0!) visible!
    S_BAR_SYNC          CTRL_WAIT(8, 6)                     ; drain bar 3 (conv_hist + s_qk_red)

    S_BRA               .gms2_qkv_store, PRED_NP3, CTRL_ALU(5)
    S_LDS_128           R0, R31, 0x3100, CTRL_WR(0, 2)      ; broadcast 4 warp sums -> R0..R3!
    S_FADD_R            R0, R0, R1, CTRL_WAIT(1, 1)
    S_FADD_R            R2, R2, R3, CTRL_ALU(6)
    S_FADD_R            R0, R0, R2, CTRL_ALU(6)
    S_FADD_I            R0, R0, GMS2_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)
    S_FMUL_R            R0, R0, R11, CTRL_WAIT(1, 6)        ; * L2_scale
    S_FMUL_R            R24, R24, R0, CTRL_ALU(6)           ; Q_post / K_post

.gms2_qkv_store:
    S_BRA               .gms2_qkv_nxt, PRED_NP6, CTRL_ALU(5)
    S_STS               R27, 0, R24, CTRL_RD(3, 1)          ; SMEM s_q / s_k / s_v
    S_BRA               .gms2_qkv_adv, PRED_NP4, CTRL_ALU(5)
    S_STG_E             R12, 0, R24, CTRL_RD(3, 1), PRED_P5 ; spec: kv_post
    S_STG_E             R4,  0, R24, CTRL_RD(3, 2), PRED_P3 ; spec vh<8: qk_buf_s
    S_IMAD_WIDE_U32_I   R8,  R61, 20480, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_I   R12, R61, 16384, R12, CTRL_ALU(1), PRED_P5
    S_IMAD_WIDE_U32_I   R4,  R61, 512,   R4,  CTRL_ALU(1), PRED_P3
.gms2_qkv_adv:
    S_IADD3_I           R27, R27, 512,   RZ,  CTRL_WAIT(8, 1)
    S_IADD3_I           R30, R30, 32,    RZ,  CTRL_ALU(1)   ; next s_qk_red[t+1] STS slot
    S_IADD3_I           R31, R31, 32,    RZ,  CTRL_ALU(1)   ; next s_qk_red[t+1] LDS slot
    S_IMAD_WIDE_U32_I   R6,  R61, 20480, R6,  CTRL_ALU(6)

.gms2_qkv_nxt:
    S_IADD3_I           R48, R48, 1, RZ, CTRL_ALU(6)
    S_BRA               .gms2_qkv_lp, PRED_PT, CTRL_ALU(5)

.gms2_qkv_end:
    ; Normal mode (!P4): save shifted (h0, h1, h2) -> conv_st_dst (V: all vh; Q/K: vh < 8 only)
    S_BRA               .gms2_kahan_start, PRED_P4, CTRL_ALU(5)
    S_BRA               .gms2_kahan_start, PRED_NP6, CTRL_ALU(5)
    S_SHF_R_U32_I       R0, R55, 3, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R29, 2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R0,  0, CTRL_ALU(6)
    S_SEL_I             R1, R61, 0, P0, CTRL_ALU(1)
    S_SEL_I             R2, R61, 0, P1, CTRL_ALU(6)
    S_LOP3_R            R1, R1, R2, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .gms2_kahan_start, PRED_P0, CTRL_ALU(5)
    S_STG_E             R8, 0,     R17, CTRL_RD(3, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(3, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(3, 2)
    S_NOP               CTRL_WAIT(8, 1)

    ; ========================================================================
    ; STAGE 1A-2: Shared Kahan Gates (lane 0) -> s_g / s_beta (+ gb_log)
    ;   B == 1: Warp 12 runs t=0 IN PARALLEL while warps 0..11 finish Q/K/V!
    ;   B >= 2: Warps w < B run t=w. s_ab_a/b visible via .gms2_qkv_bar1!
    ;   Uses R0..R27 & bars 0,1,2,3,5 ONLY (0 touch to R32..R47 / R50:51 / bar 4).
    ; ========================================================================
.gms2_kahan_start:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R58, 1, CTRL_ALU(1)     ; B == 1?
    S_ISETP_U32_I       CMP_EQ, P1, R53, 12, CTRL_ALU(6)    ; w == 12?
    S_SEL_I             R2, RZ, 1, P1, CTRL_ALU(6)          ; if B==1: t_k = (w==12) ? 0 : 1
    S_SEL_R             R2, R2, R53, P0, CTRL_ALU(6)        ; else:    t_k = w
    S_ISETP_U32_R       CMP_GE, P0, R2, R58, CTRL_YLD(13)
    S_BRA               .gms2_s1c_sync, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R54, 0, CTRL_YLD(13)
    S_BRA               .gms2_s1c_sync, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R0, R2, 4, CTRL_ALU(1)              ; t_k * 16
    S_MOV_C0            R6, 0x198, CTRL_ALU(1)              ; acoef_va
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1a0, CTRL_ALU(1)              ; dt_va
    S_MOV_C0            R9, 0x1a4, CTRL_ALU(6)
    S_LDS_128           R16, R0, 0x3000, CTRL_WR(0, 1)      ; ab_part_a[0..3]
    S_LDS_128           R20, R0, 0x3080, CTRL_WR(1, 1)      ; ab_part_b[0..3]
    S_IMAD_WIDE_U32_I   R6, R55, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R55, 4, R8, CTRL_ALU(6)
    S_LDG_E_NC          R24, R6, 0, CTRL_WR(2, 1)           ; A[vh] (bar 2, NOT bar 4!)
    S_LDG_E_NC          R25, R8, 0, CTRL_WR(2, 2)           ; dt[vh] (bar 2)

    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)          ; raw_a
    S_FADD_R            R20, R20, R22, CTRL_WAIT(4, 6)      ; raw_b; wait A/dt (bar 2)

    GMS2_KAHAN_GATES    R16, R20, R24, R25, R12, R26, R27, R0, R1, R14, R15
    S_SHL_I             R0, R2, 2, CTRL_ALU(6)
    S_STS               R0, 0x4000, R26, CTRL_RD(5, 1)      ; s_g[t_k]
    S_STS               R0, 0x4020, R27, CTRL_RD(5, 2)      ; s_beta[t_k]
    S_NOP               CTRL_WAIT(32, 1)

    ; If spec_mode != 0: store gb_log[curr_slot & 1, t_k, vh / 24+vh]
    S_ISETP_U32_I       CMP_EQ, P2, R60, 0, CTRL_YLD(13)
    S_BRA               .gms2_s1c_sync, PRED_P2, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x40D8, CTRL_WR(0, 1)       ; state_va
    S_LDS_64            R6, RZ, 0x40E8, CTRL_WR(1, 2)       ; gb_log_va
    S_LDG_E             R8, R4, 36, CTRL_WR_WAIT(2, 1, 2)   ; curr_slot
    S_LOP3_I            R8, R8, 1, LOP3_AND, CTRL_WAIT(6, 6)
    S_IMAD_I            R9, R8, 384, RZ,  CTRL_ALU(6)
    S_IMAD_I            R9, R2, 48,  R9,  CTRL_ALU(6)
    S_IADD3_R           R9, R9, R55, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R9, 4,   R6,  CTRL_ALU(6)
    S_STG_E             R6, 0,  R26, CTRL_RD(5, 1)          ; g
    S_STG_E             R6, 96, R27, CTRL_RD(5, 2)          ; beta
    S_NOP               CTRL_WAIT(32, 1)

    ; ========================================================================
    ; STAGE 1C: Optional spec_mode=1 Q/K flag1[kh, 0] Sync (SKIPPED in spec=0!)
    ;   half=0 S-state LDG (bar 4) has been flying since Stage 0!
    ; ========================================================================
.gms2_s1c_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BRA               .gms2_s2_start, PRED_NP4, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_GE, P0, R55, 8, CTRL_YLD(13)
    S_BRA               .gms2_s1c_cons, PRED_P0, CTRL_ALU(5)

    ; Producer (vh < 8): release qk_buf_s stores to L2 before flag1[kh, 0]
    GMS2_MEMBAR_ALL_GPU CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R52, 0, CTRL_YLD(13)
    S_BRA               .gms2_s2_start, PRED_P1, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x40F0, CTRL_WR(2, 2)       ; sync_va
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R57, 16, R4, CTRL_ALU(6)        ; &flag1[kh, 0]
    GMS2_MEMBAR_ALL_GPU CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    GMS2_STG_E_STRONG_GPU R4, R59, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BRA               .gms2_s2_start, PRED_PT, CTRL_ALU(5)

.gms2_s1c_cons:
    ; Consumer (vh >= 8): tid == 0 spins on flag1[kh, 0] >= epoch1
    S_ISETP_U32_I       CMP_NE, P1, R52, 0, CTRL_YLD(13)
    S_BRA               .gms2_s1c_f1ok, PRED_P1, CTRL_ALU(5)
    S_LDS_64            R4, RZ, 0x40F0, CTRL_WR(2, 2)       ; sync_va
    S_NOP               CTRL_WAIT(4, 6)
    S_IMAD_WIDE_U32_I   R4, R57, 16, R4, CTRL_ALU(6)        ; &flag1[kh, 0]

.gms2_f1_spin:
    GMS2_LDG_E_128_STRONG_GPU R8, R4, 0, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(4, 1)
    S_ISETP_U32_R       CMP_LT, P1, R8, R59, CTRL_YLD(13)
    S_BRA               .gms2_s1c_f1ok, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .gms2_f1_spin, PRED_PT, CTRL_ALU(5)

.gms2_s1c_f1ok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Warps w < B load Q_post (bar 3) & K_post (bar 1, NOT bar 4!) -> SMEM s_q / s_k
    S_ISETP_U32_R       CMP_GE, P1, R53, R58, CTRL_YLD(13)
    S_BRA               .gms2_s2_start, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1b4, CTRL_ALU(1)
    S_IMAD_I            R0, R57, 8, R53, CTRL_ALU(6)
    S_SHL_I             R0, R0,  7, CTRL_ALU(6)
    S_IMAD_I            R0, R54, 4, R0,  CTRL_ALU(6)
    S_IMAD_I            R0, R56, 16384, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0,  4, R4,  CTRL_ALU(6)
    GMS2_LDG_E_128_STRONG_GPU R8,  R4, 0,     CTRL_WR(3, 1) ; Q_post (bar 3)
    GMS2_LDG_E_128_STRONG_GPU R12, R4, 32768, CTRL_WR(1, 2) ; K_post (bar 1, NOT bar 4!)
    S_SHL_I             R1, R53, 9,  CTRL_ALU(6)
    S_IMAD_I            R1, R54, 16, R1, CTRL_ALU(6)
    S_STS_128           R1, 0x0000, R8,  CTRL_RD_WAIT(5, 8, 1) ; wait bar 3
    S_STS_128           R1, 0x1000, R12, CTRL_RD_WAIT(5, 2, 2) ; wait bar 1
    S_NOP               CTRL_WAIT(32, 1)

    ; ========================================================================
    ; STAGE 2: Unified Delta128 Recurrence + Triple-Overlapped half=0->1 Transition
    ;   Exact 0-ULP math & 0 register-bank conflicts vs k_gdn_decode_fused_b8_sm70.
    ; ========================================================================
.gms2_s2_start:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Wait half=0 S LDG (bar 4 = mask 16) + make s_q/s_k/s_v/s_g/s_beta visible!
    S_BAR_SYNC          CTRL_WAIT(16, 6)
    S_ISETP_U32_I       CMP_EQ, P2, R54, 0, CTRL_ALU(1)     ; P2 = (lane == 0)
    S_MOV_I             R59, 0, CTRL_ALU(6)                 ; R59 = half (0, then 1)

.gms2_s2_half_lp:
    S_MOV_I             R14, 1, CTRL_ALU(1)                 ; default phase = 1
    S_MOV_I             R13, 0, CTRL_ALU(1)                 ; t = 0
    S_MOV_R             R17, R58, CTRL_ALU(6)               ; t_end = B

    S_ISETP_U32_I       CMP_EQ, P0, R60, 0, CTRL_YLD(13)
    S_BRA               .gms2_s2_lp, PRED_P0, CTRL_ALU(5)

    ; spec_mode == 1: load prev_a (+32) & curr_slot (+36)
    S_LDS_64            R4, RZ, 0x40D8, CTRL_WR(0, 2)
    S_LDG_E_64          R10, R4, 32, CTRL_WR_WAIT(2, 1, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_WAIT_YLD(4, 13)
    S_BRA               .gms2_s2_lp, PRED_P0, CTRL_ALU(5)

    ; Enter Phase 0 (Mech-D lazy commit of prev_a tokens from prev_slot)
    S_MOV_I             R14, 0,   CTRL_ALU(1)
    S_MOV_R             R17, R10, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R11, R11, 1, LOP3_XOR, CTRL_ALU(1)
    S_LDS_64            R4, RZ, 0x40E0, CTRL_WR(0, 1)       ; kv_post_va
    S_LDS_64            R8, RZ, 0x40E8, CTRL_WR(0, 4)       ; gb_log_va
    S_SHL_I             R15, R11, 15, CTRL_WAIT(1, 6)
    S_IMAD_I            R16, R57, 128, R15, CTRL_ALU(1)
    S_IADD3_I           R20, R15, 1024, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R54, 4,   R16, CTRL_ALU(1)
    S_IMAD_I            R21, R55, 128, R20, CTRL_ALU(6)
    S_IMAD_I            R21, R59, 64,  R21, CTRL_ALU(6)
    S_IMAD_I            R21, R53, 4,   R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R21, 4,   R4,  CTRL_ALU(1)     ; v_log_ptr
    S_IMAD_WIDE_U32_I   R4,  R16, 4,   R4,  CTRL_ALU(1)     ; k_log_ptr
    S_IMAD_I            R22, R11, 384, R55, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R22, 4,   R8,  CTRL_ALU(6)     ; gb_log_ptr

.gms2_s2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R13, R17, CTRL_YLD(13)
    S_BRA               .gms2_s2_ph_end, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_EQ, P4, R14, 1, CTRL_YLD(13)
    S_BRA               .gms2_s2_ld_smem, PRED_P4, CTRL_ALU(5)

    ; Phase 0 load from kv_post[prev_slot] & gb_log[prev_slot] (staggered wait!)
    S_LDG_E_128         R24, R4, 0,  CTRL_WR_RD_WAIT(1, 0, 0, 1) ; k[0..3] (wr=1, rd=0)
    S_LDG_E_128         R28, R6, 0,  CTRL_WR_RD_WAIT(2, 0, 0, 1) ; v[0..3] (wr=2, rd=0)
    S_LDG_E             R18, R8, 0,  CTRL_WR_RD_WAIT(3, 0, 0, 1) ; g       (wr=3, rd=0)
    S_LDG_E             R19, R8, 96, CTRL_WR_RD_WAIT(3, 0, 0, 2) ; beta    (wr=3, rd=0)
    S_IMAD_WIDE_U32_I   R4, R61, 16384, R4, CTRL_WAIT(1, 1)      ; wait rd=0 -> advance ptrs!
    S_IMAD_WIDE_U32_I   R6, R61, 16384, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R61, 192,   R8, CTRL_ALU(1)
    S_BRA               .gms2_s2_step, PRED_PT, CTRL_ALU(5)

.gms2_s2_ld_smem:
    ; Phase 1 load 100% from SMEM (staggered wait: g first, k+v overlap 16x S*=g!)
    S_SHL_I             R10, R13, 9, CTRL_ALU(1)
    S_SHL_I             R11, R59, 8, CTRL_ALU(1)
    S_SHL_I             R12, R13, 2, CTRL_ALU(6)
    S_IADD3_R           R11, R10, R11, RZ, CTRL_ALU(6)
    S_IMAD_I            R10, R54, 16, R10, CTRL_ALU(1)      ; s_q_off
    S_IMAD_I            R11, R53, 16, R11, CTRL_ALU(6)      ; s_vy_off
    S_LDS_128           R24, R10, 0x1000, CTRL_WR(1, 1)     ; k[0..3] (bar 1)
    S_LDS_128           R28, R11, 0x2000, CTRL_WR(2, 1)     ; v[0..3] (bar 2)
    S_LDS               R18, R12, 0x4000, CTRL_WR(3, 1)     ; g       (bar 3)
    S_LDS               R19, R12, 0x4020, CTRL_WR(3, 2)     ; beta    (bar 3)

.gms2_s2_step:
    ; 1. S *= g (wait bar 3 ONLY -> hides k,v LDS/LDG latency behind 16x FMUL!)
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R18, CTRL_WAIT(8, 1)      ; wait g,beta (bar 3)
    %assign _gms2sr 33
    %rep 14
        S_FMUL_R        _gms2sr, _gms2sr, R18, CTRL_ALU(1)
        %assign _gms2sr (_gms2sr + 1)
    %endrep
    S_FMUL_R            R47, R47, R18, CTRL_ALU(4)

.gms2_s2_dot:
    ; Wait k (bar 1) & v (bar 2) before dot (bar 2 is already clear on q pass!)
    S_FMUL_R            R0,  R32, R24, CTRL_WAIT(6, 1)
    S_FMUL_R            R2,  R36, R24, CTRL_ALU(1)
    S_FMUL_R            R20, R40, R24, CTRL_ALU(1)
    S_FMUL_R            R48, R44, R24, CTRL_ALU(1)
    S_FMUL_R            R1,  R35, R27, CTRL_ALU(1)
    S_FMUL_R            R3,  R39, R27, CTRL_ALU(1)
    S_FMUL_R            R21, R43, R27, CTRL_ALU(1)
    S_FMUL_R            R49, R47, R27, CTRL_ALU(1)
    S_FFMA_R            R0,  R33, R25, R0,  CTRL_ALU(1)
    S_FFMA_R            R2,  R37, R25, R2,  CTRL_ALU(1)
    S_FFMA_R            R20, R41, R25, R20, CTRL_ALU(1)
    S_FFMA_R            R48, R45, R25, R48, CTRL_ALU(1)
    S_FFMA_R            R1,  R34, R26, R1,  CTRL_ALU(1)
    S_FFMA_R            R3,  R38, R26, R3,  CTRL_ALU(1)
    S_FFMA_R            R21, R42, R26, R21, CTRL_ALU(1)
    S_FFMA_R            R49, R46, R26, R49, CTRL_ALU(6)

    S_FADD_R            R0, R0,  R1,  CTRL_ALU(1)
    S_FADD_R            R1, R2,  R3,  CTRL_ALU(1)
    S_FADD_R            R2, R20, R21, CTRL_ALU(1)
    S_FADD_R            R3, R48, R49, CTRL_ALU(6)

    %assign _gms2ws 16
    %rep 5
        S_SHFL_BFLY     R15, R0, _gms2ws, CTRL_WR(0, 1)
        S_SHFL_BFLY     R16, R1, _gms2ws, CTRL_WR(1, 1)
        S_SHFL_BFLY     R22, R2, _gms2ws, CTRL_WR(2, 1)
        S_SHFL_BFLY     R23, R3, _gms2ws, CTRL_WR(3, 2)
        S_FADD_R        R0, R0, R15, CTRL_WAIT(1, 1)
        S_FADD_R        R1, R1, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R2, R2, R22, CTRL_WAIT(4, 1)
        S_FADD_R        R3, R3, R23, CTRL_WAIT(8, 6)
        %assign _gms2ws (_gms2ws >> 1)
    %endrep

    S_BRA               .gms2_s2_st_y, PRED_P5, CTRL_ALU(5)

    ; delta[0..3] = (v[0..3] - sk[0..3]) * beta (R19)
    S_FSUB_R            R0, R28, R0, CTRL_ALU(1)
    S_FSUB_R            R1, R29, R1, CTRL_ALU(1)
    S_FSUB_R            R2, R30, R2, CTRL_ALU(1)
    S_FSUB_R            R3, R31, R3, CTRL_ALU(6)
    S_FMUL_R            R0, R0, R19, CTRL_ALU(1)
    S_FMUL_R            R1, R1, R19, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R19, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R19, CTRL_ALU(6)

    ; Opposite-parity copies -> 0 register-bank conflicts on all 16 FFMAs
    S_MOV_R             R15, R0, CTRL_ALU(1)
    S_MOV_R             R16, R1, CTRL_ALU(1)
    S_MOV_R             R23, R2, CTRL_ALU(1)
    S_MOV_R             R22, R3, CTRL_ALU(6)

    S_FFMA_R            R32, R15, R24, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R0,  R25, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R15, R26, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R0,  R27, R35, CTRL_ALU(1)
    S_FFMA_R            R36, R1,  R24, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R16, R25, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R1,  R26, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R16, R27, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R23, R24, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R2,  R25, R41, CTRL_ALU(1)
    S_FFMA_R            R42, R23, R26, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R2,  R27, R43, CTRL_ALU(1)
    S_FFMA_R            R44, R3,  R24, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R22, R25, R45, CTRL_ALU(1)
    S_FFMA_R            R46, R3,  R26, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R22, R27, R47, CTRL_ALU(6)

    S_BRA               .gms2_s2_nxt, PRED_NP4, CTRL_ALU(5)

    ; Load q[0..3] on bar 1 (overlapped w/ ISETP + BRA; waited at .gms2_s2_dot!)
    S_LDS_128           R24, R10, 0x0000, CTRL_WR(1, 1)
    S_ISETP_U32_I       CMP_EQ, P5, RZ, 0, CTRL_YLD(13)
    S_BRA               .gms2_s2_dot, PRED_PT, CTRL_ALU(5)

.gms2_s2_st_y:
    ; Lane 0 stores y[t, half*64 + w*4..+3] -> SMEM s_y (bar 3, never touches bar 5!)
    S_STS_128           R11, 0x3000, R0, CTRL_RD(3, 2), PRED_P2
    S_NOP               CTRL_WAIT(8, 1)

.gms2_s2_nxt:
    S_IADD3_I           R13, R13, 1, RZ, CTRL_ALU(6)
    S_BRA               .gms2_s2_lp, PRED_PT, CTRL_ALU(5)

.gms2_s2_ph_end:
    ; Store S (bar 5) iff (phase == 0) || (spec_mode == 0)
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_ALU(1)
    S_LOP3_R            R0, R14, R60, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_YLD(13)
    S_BRA               .gms2_s2_half_chk, PRED_P1, CTRL_ALU(5)
    S_STG_E_128         R50, 0,    R32, CTRL_RD(5, 1)
    S_STG_E_128         R50, 512,  R36, CTRL_RD(5, 1)
    S_STG_E_128         R50, 1024, R40, CTRL_RD(5, 1)
    S_STG_E_128         R50, 1536, R44, CTRL_RD(5, 2)
    ; If phase == 1 (spec_mode == 0), DO NOT WAIT bar 5 -> overlap w/ half=1 LDG or Stage 3!
    S_BRA               .gms2_s2_half_chk, PRED_NP0, CTRL_ALU(5)
    ; Phase 0 -> Phase 1 on same half: MUST drain bar 5 before Phase 1 modifies R32..R47!
    S_MOV_I             R14, 1,   CTRL_WAIT(32, 1)
    S_MOV_I             R13, 0,   CTRL_ALU(1)
    S_MOV_R             R17, R58, CTRL_ALU(6)
    S_BRA               .gms2_s2_lp, PRED_PT, CTRL_ALU(5)

.gms2_s2_half_chk:
    ; If half == 1 -> enter Stage 3 IMMEDIATELY (overlaps half=1 S STG bar 5 w/ Stage 3!)
    S_ISETP_U32_I       CMP_NE, P0, R59, 0, CTRL_YLD(13)
    S_BRA               .gms2_s3_start, PRED_P0, CTRL_ALU(5)

    ; ---- Triple-Overlapped half=0 STG (bar 5) + half=1 LDG (bar 4) + z Pre-Stage ----
    ; R48:R49 = ssm_ptr1 (disjoint from R50:R51!), R16..R31 = S_half1 (disjoint from R32..R47!)
    S_IMAD_WIDE_U32_I   R48, R61, 32768, R50, CTRL_ALU(6)
    S_LDG_E_128_EF      R16, R48, 0,    CTRL_WR(4, 1)       ; half=1 S col 0 (bar 4!)
    S_LDG_E_128_EF      R20, R48, 512,  CTRL_WR(4, 1)       ; half=1 S col 1 (bar 4!)
    S_LDG_E_128_EF      R24, R48, 1024, CTRL_WR(4, 1)       ; half=1 S col 2 (bar 4!)
    S_LDG_E_128_EF      R28, R48, 1536, CTRL_WR(4, 2)       ; half=1 S col 3 (bar 4!)

    ; Overlapped Stage 3 z pre-stage: load z & compute exact SiLU(z) -> SMEM s_z_silu (0x4100)
    ; Uses R0..R15 & bars 0,2,3 ONLY (0 touch to R16..R31 / R32..R47 / R48..R51 / bars 4,5!)
    S_LOP3_I            R0, R53, 3, LOP3_AND, CTRL_ALU(1)   ; s_sub (E)
    S_SHF_R_U32_I       R1, R53, 2, CTRL_ALU(1)             ; w_tok (O)
    S_LDS               R3, RZ, 0x40F8, CTRL_WR(0, 1)       ; tok_off (O, bar 0)
    S_MOV_I             R6, 0, CTRL_ALU(4)                  ; t_base = 0 (E)
    S_IMAD_I            R2, R0,  32,  R54, CTRL_ALU(6)      ; vc = s_sub*32 + lane (E)
    S_IMAD_I            R8, R55, 128, R2,  CTRL_WAIT(1, 1)  ; vh*128 + vc (E); wait tok_off

.gms2_zpre_lp:
    S_IADD3_R           R7, R6, R1, RZ, CTRL_ALU(6)         ; t = t_base + w_tok (O)
    S_ISETP_U32_R       CMP_GE, P0, R7, R58, CTRL_YLD(13)
    S_BRA               .gms2_zpre_nxt, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R9, R3, R7, RZ, CTRL_ALU(1)         ; tok_off + t (O)
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)              ; z_f32_base_va lo
    S_MOV_C0            R5, 0x17c, CTRL_ALU(4)              ; z_f32_base_va hi
    S_IMAD_I            R9, R9, 3072, R8, CTRL_ALU(6)       ; idx
    S_IMAD_WIDE_U32_I   R4, R9, 4,    R4, CTRL_ALU(6)
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)           ; z (E, bar 0)
    S_SHL_I             R12, R7, 9, CTRL_ALU(6)             ; t * 512 (E)
    S_IMAD_I            R12, R2, 4, R12, CTRL_ALU(1)        ; s_z_off = t*512 + vc*4 (E)
    S_FMUL_I            R11, R10, GMS2_F32_NEG_LOG2E, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_EX2, R11, R11, CTRL_WR(2, 4)
    S_FADD_I            R11, R11, GMS2_F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R11, R11, CTRL_WR(2, 4)
    S_FMUL_R            R10, R10, R11, CTRL_WAIT(4, 6)      ; R10 = SiLU(z)
    S_STS               R12, 0x4100, R10, CTRL_RD(3, 2)
    S_NOP               CTRL_WAIT(8, 1)

.gms2_zpre_nxt:
    S_IADD3_I           R6, R6, 4, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R6, R58, CTRL_YLD(13)
    S_BRA               .gms2_zpre_lp, PRED_P0, CTRL_ALU(5)

    ; Drain BOTH half=0 S STG (bar 5=32) AND half=1 S LDG (bar 4=16) -> mask 48!
    S_MOV_R             R50, R48, CTRL_WAIT(48, 1)
    S_MOV_R             R51, R49, CTRL_ALU(1)
    %assign _gms2mv 0
    %rep 16
        S_MOV_R         (32 + _gms2mv), (16 + _gms2mv), CTRL_ALU(1)
        %assign _gms2mv (_gms2mv + 1)
    %endrep
    S_MOV_I             R59, 1, CTRL_ALU(6)                 ; half = 1
    S_BRA               .gms2_s2_half_lp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; STAGE 3: Zero-LDG In-CTA RMSNorm(128) * ssm_norm * s_z_silu -> FP16 out_f16!
    ;   Overlaps 100% with half=1 S STG (bar 5)! Uses R0..R31 & bars 0,1,2,3 ONLY!
    ; ========================================================================
.gms2_s3_start:
    S_BAR_SYNC          CTRL_ALU(6)                         ; all s_y + s_z_silu visible (bar 5 stays in flight!)
    S_LOP3_I            R28, R53, 3, LOP3_AND, CTRL_ALU(1)  ; s_sub (0..3)
    S_SHF_R_U32_I       R29, R53, 2, CTRL_ALU(1)            ; w_tok (0..3)
    S_MOV_C0            R6, 0x1a8, CTRL_ALU(1)              ; ssm_norm_va
    S_MOV_C0            R7, 0x1ac, CTRL_ALU(1)
    S_LDS               R30, RZ, 0x40F8, CTRL_WR(0, 2)      ; tok_off (bar 0)
    S_IMAD_I            R26, R28, 32, R54, CTRL_ALU(6)      ; vc = s_sub*32 + lane
    S_IMAD_WIDE_U32_I   R6,  R26, 4,  R6,  CTRL_ALU(6)
    S_LDG_E_NC          R22, R6,  0, CTRL_WR(1, 2)          ; ssm_norm[vc] (bar 1, L1 cached)
    S_MOV_I             R31, 0, CTRL_WAIT(3, 6)             ; t_base = 0; wait bars 0+1

.gms2_s3_lp:
    S_IADD3_R           R27, R31, R29, RZ, CTRL_ALU(6)      ; t = t_base + w_tok
    S_ISETP_U32_R       CMP_GE, P3, R27, R58, CTRL_YLD(13)
    S_BRA               .gms2_s3_bar, PRED_P3, CTRL_ALU(5)

    ; Load y (bar 0) & pre-staged SiLU(z) (bar 2) from SMEM -> warp sum_sq -> s_rms[t, s_sub]
    S_SHL_I             R0, R27, 9, CTRL_ALU(6)             ; t * 512
    S_IMAD_I            R0, R26, 4, R0, CTRL_ALU(6)         ; + vc * 4
    S_LDS               R20, R0, 0x3000, CTRL_WR(0, 1)      ; y (bar 0)
    S_LDS               R21, R0, 0x4100, CTRL_WR(2, 2)      ; SiLU(z) (bar 2, hides behind warp sum!)
    S_FMUL_R            R15, R20, R20, CTRL_WAIT(1, 6)      ; y^2
    GMS2_WARP_SUM_F32   R15, R23, 0

    S_SHL_I             R1, R27, 4, CTRL_ALU(1)             ; t * 16 (R1 != R0 LDS addr!)
    S_ISETP_U32_I       CMP_EQ, P0, R54, 0, CTRL_ALU(6)
    S_IMAD_I            R1, R28, 4, R1, CTRL_YLD(12)        ; t*16 + s_sub*4
    S_STS               R1, 0x4040, R15, CTRL_RD(3, 1), PRED_P0

    ; Precompute out_f16 index while s_rms STS drains
    S_IADD3_R           R24, R30, R27, RZ, CTRL_ALU(1)      ; tok_off + t
    S_IMAD_I            R25, R55, 128, R26, CTRL_ALU(6)     ; vh*128 + vc
    S_IMAD_I            R24, R24, 3072, R25, CTRL_ALU(1)    ; idx

.gms2_s3_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(12, 6)                    ; drain bar 3 (s_rms) + bar 2 (SiLU(z)); bar 5 in flight!

    S_BRA               .gms2_s3_nxt, PRED_P3, CTRL_ALU(5)

    S_SHL_I             R4, R27, 4, CTRL_ALU(6)             ; t * 16
    S_LDS_128           R0, R4, 0x4040, CTRL_WR(0, 2)       ; rms_part[0..3]
    S_FADD_R            R0, R0, R1, CTRL_WAIT(1, 1)
    S_FADD_R            R2, R2, R3, CTRL_ALU(6)
    S_FADD_R            R0, R0, R2, CTRL_ALU(6)
    S_FMUL_I            R0, R0, GMS2_F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R0, R0, GMS2_F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)     ; rms (bar 0)

    ; Exact 0-ULP order: (((y * rms) * ssm_norm) * SiLU(z)) -> FP16
    S_FMUL_R            R20, R20, R0,  CTRL_WAIT(1, 6)
    S_FMUL_R            R20, R20, R22, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R21, CTRL_WAIT(4, 6)      ; wait bar 2 (SiLU(z) LDS)
    S_F2F_F16_F32       R20, R20, CTRL_WR(0, 4)

    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_base_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R24, 2, R4, CTRL_ALU(6)
    S_STG_E_U16         R4, 0, R20, CTRL_RD_WAIT(3, 1, 2)   ; bar 3 (bar 5 still in flight!)
    S_NOP               CTRL_WAIT(8, 1)

.gms2_s3_nxt:
    S_IADD3_I           R31, R31, 4, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R31, R58, CTRL_YLD(13)
    S_BRA               .gms2_s3_lp, PRED_P0, CTRL_ALU(5)

    ; Drain half=1 S STG (bar 5 = mask 32) right before EXIT!
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    GMS2_PAD_256
