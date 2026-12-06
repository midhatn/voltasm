; ============================================================================
; kernels_gdn_decode_fused_sm70.asm - Experiment Q23 (M6-Lite Fused GDN Micro-Megakernel)
;   Pure x86-64 NASM -> Hand-Assembled Volta SM70 (GV100) Native SASS
;   Zero nvcc. Zero ptxas. Zero libcuda.so. Zero isa.py additions.
;
; Promoted Decode Micro-Megakernel (B <= 8, pure B=1 & --dflash2):
;
;   k_gdn_decode_fused_b8_sm70 (Q23_FUSED_GDN=1):
;      Fused 1-QMD 24-V-Head (8-Q/K-Head) Gated DeltaNet Decode Micro-Megakernel
;      supporting BOTH standard B=1..8 decode (spec_mode=0, double-buffered
;      conv_st0/1) AND --dflash2 Mechanism-D lazy-commit + read-only verify
;      (spec_mode=1, conv_hist + kv_post + gb_log; 100% flush_tail compatible!).
;      - Eliminates 144 QMDs (pure B=1..8) / 192 QMDs (--dflash2 verify)!
;      - Strictly fits Volta 12 KiB L0I$ (736/752 slots < 768)!
;      - Full 80/80 SM saturation: grid = (96, 1, 1) [4 CTAs/V-head x 24 heads],
;        block = 256 (8 warps/CTA), regs = 64 (MaxR <= R61 -> 4 CTAs/SM = 320
;        resident CTAs >> 96 -> 100% co-resident, 0 deadlock risk!),
;        smem = 0x2C00 (11 KiB, fits 0x11 64 KiB carveout at 5 CTAs/SM).
;      - Zero intermediate global round-trips for sa, sb, V_post, y_out;
;        only 10 KiB L2-hot sync scratch inside free G_ACT_VA tail (+0 MiB VRAM)
;        + 64 KiB L2-hot Q/K_post in unused ACT_BUFB_OFF.
;      - Writes out_f16 to disjoint ACT_BUFY_OFF (0 aliasing w/ read-only x_f16!).
;      - Strictly monotonic GPU-scope L2 flags: epoch = call_seq*96 + layer*2 + {1,2}.
; ============================================================================

; Guarded shared FP32 constants (collision-free standalone or in kernels_all_q38.asm)
%ifndef F32_ZERO
%define F32_ZERO            0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE             0x3f800000
%endif
%ifndef F32_NEG_ONE
%define F32_NEG_ONE         0xbf800000
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6         0x358637bd
%endif
%ifndef F32_INV_128
%define F32_INV_128         0x3c000000
%endif
%ifndef F32_INV_SQRT128
%define F32_INV_SQRT128     0x3db504f3
%endif
%ifndef F32_LOG2E
%define F32_LOG2E           0x3fb8aa3b
%endif
%ifndef F32_NEG_LOG2E
%define F32_NEG_LOG2E       0xbfb8aa3b
%endif
%ifndef F32_LN2
%define F32_LN2             0x3f317218
%endif

global k_gdn_decode_fused_b8_sm70

; ============================================================================
; Q23-Prefixed Volta SM70 Helper Macros (100% isa.py compliant, 0 collisions)
; ============================================================================

; GPU-scope memory fence (MEMBAR.ALL.GPU — isa.py:251)
%macro Q23_MEMBAR_ALL_GPU 1
    dq 0x0000000000007992
    dq (0x000000000000a000 | (%1))
%endmacro

; GPU-scope strong 32-bit global store (STG.E.STRONG.GPU [Ra], Rb — isa.py:253)
%macro Q23_STG_E_STRONG_GPU 3-4 PRED_PT
    dq (0x0386 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 255) << 32))
    dq (0x0000000000114900 | (%3))
%endmacro

; GPU-scope strong 128-bit global load (LDG.E.128.STRONG.GPU Rd, [Ra + imm24] — isa.py:252)
%macro Q23_LDG_E_128_STRONG_GPU 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f4d00 | (%4))
%endmacro

; Warp-level FP32 sum reduction using specified barrier %3 (default bar 0)
%macro Q23_WARP_SUM_F32 3
    %assign _q23_wt (1 << (%3))
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_q23_wt, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_q23_wt, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_q23_wt, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_q23_wt, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(%3, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(_q23_wt, 6)
%endmacro

; Kahan-exact GDN gate computation (100% bit-exact vs P3_KAHAN_GATES!)
;   Inputs:  raw_a (%1), raw_b (%2), A_coef (%3), dt_bias (%4)
;   Outputs: log2_g (%5), g_val (%6), beta_sig (%7)
;   Temps:   t0 (%8), t1 (%9), t2 (%10), t3 (%11) (uses MUFU bars 1, 2, 3 -> waits all!)
%macro Q23_KAHAN_GATES 11
    S_FADD_R            %5, %1, %4, CTRL_ALU(1)             ; x = raw_a + dt_bias
    S_FMUL_I            %7, %2, F32_NEG_LOG2E, CTRL_ALU(6)  ; -raw_b * log2(e)
    S_FMAX_ABS_R        %8, RZ, %5, CTRL_ALU(6)             ; |x|
    S_MUFU              MUFU_EX2, %7, %7, CTRL_WR(1, 1)     ; exp(-raw_b) (bar 1)
    S_FMUL_I            %8, %8, F32_NEG_LOG2E, CTRL_ALU(6)  ; -|x| * log2(e)
    S_MUFU              MUFU_EX2, %8, %8, CTRL_WR(2, 4)     ; u = exp(-|x|) (bar 2)
    S_FADD_I            %7, %7, F32_ONE, CTRL_WAIT(2, 1)    ; 1 + exp(-raw_b)
    S_FADD_I            %9, %8, F32_ONE, CTRL_WAIT(4, 6)    ; 1 + u
    S_MUFU              MUFU_RCP, %7, %7, CTRL_WR(1, 1)     ; beta_sig (bar 1)
    S_FADD_I            %10, %9, F32_NEG_ONE, CTRL_ALU(6)   ; (1+u) - 1
    S_MUFU              MUFU_RCP, %11, %9, CTRL_WR(2, 1)    ; 1/(1+u) (bar 2)
    S_FSUB_R            %10, %8, %10, CTRL_ALU(6)           ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, %8, %9, CTRL_WR(3, 1)     ; log2(1+u) (bar 3)
    S_FMUL_R            %10, %10, %11, CTRL_WAIT(4, 1)      ; lo / (1+u)
    S_FMAX_R            %5, %5, RZ, CTRL_ALU(6)             ; max(x, 0)
    S_FFMA_I            %8, %8, F32_LN2, %10, CTRL_WAIT(8, 6) ; ln(1+u)
    S_FADD_R            %5, %5, %8, CTRL_ALU(6)             ; softplus(x)
    S_FMUL_R            %5, %5, %3, CTRL_ALU(6)             ; A * softplus(x)
    S_FMUL_I            %5, %5, F32_LOG2E, CTRL_ALU(6)      ; log2(g) <= 0
    S_MUFU              MUFU_EX2, %6, %5, CTRL_WR(2, 4)     ; g = exp(...) (bar 2)
    S_NOP               CTRL_WAIT(6, 1)                     ; wait bar 1 + bar 2!
%endmacro

; ============================================================================
; KERNEL (Q23, Q23_FUSED_GDN=1): k_gdn_decode_fused_b8_sm70
;
; Fused 1-QMD 24-V-Head (8-Q/K-Head) Gated DeltaNet Decode Micro-Megakernel
;   Stages fused into 1 QMD (< 768 slots -> strictly inside 12 KiB L0I$!):
;     1A. W_ab FP16 dot products (4-way K-split across sub=0..3, 10x LDG.E.64,
;         0 redundancy, 0 register-bank conflicts!)
;     1B. Unique producer (vh<8 && sub==0): ALL 8 WARPS (w=0..3 Q, w=4..7 K,
;         1 float/thr, 128B coalesced) Conv4 + SiLU + SMEM L2-Norm -> 64 KiB L2 qk_buf
;     1C. Overlapped ssm_state prefetch (R32..R47) + CTA's V[vh, sub*32..+31]
;         Conv4 + SiLU -> SMEM s_v + flag1 GPU-scope L2 barrier + s_q/s_k load
;         + 4-sub ab_part reduce + Q23_KAHAN_GATES -> SMEM s_g/s_beta (+ gb_log)
;     2.  Unified Delta128 recurrence (Phase 0 Mech-D lazy commit if prev_a>0,
;         Phase 1 B-token normal/verify reading 100% from SMEM, shared dot+warp-sum
;         subroutine for sk & y, 0 register-bank conflicts!)
;     3.  Overlapped RMSNorm(128) partial sum_sq -> flag2 L2 barrier (overlapped
;         with z load + SiLU(z)!) -> 4-sub rsqrt -> FP16 out_f16 (disjoint ACT_BUFY!)
;
; Launch: grid = (96, 1, 1) [4 CTAs/V-head x 24 V-heads -> 80/80 SMs active!],
;         block = 256 (8 warps/CTA), regs = 64 (MaxR <= R61 -> 4 CTAs/SM = 320
;         resident CTAs >> 96 -> 100% co-resident, 0 deadlock risk!),
;         smem = 0x2C00 (11 KiB: s_q[4K], s_k[4K], s_v[1K], s_y[1K], s_gb[64B]).
;
; cbuf0 ABI:
;   0x160 u64 out_f16_va          ([B, 3072] f16 -> ACT_BUFY_OFF, disjoint from x_f16!)
;   0x168 u64 x_f16_va            ([B, 5120] f16 -> ACT_XF16_OFF, read-only!)
;   0x170 u64 qkv_in_va           ([B, 5120] f32 -> ACT_BUFA_OFF, read-only!)
;   0x178 u64 z_f32_va            ([B, 3072] f32 -> ACT_BUFC_OFF, read-only!)
;   0x180 u64 w_alpha_f16_va      ([24, 5120] f16, 10240 B/row)
;   0x188 u64 w_beta_f16_va       ([24, 5120] f16, 10240 B/row)
;   0x190 u64 conv_w_t_va         ([4, 5120] f32, transposed!)
;   0x198 u64 acoef_va            ([24] f32)
;   0x1a0 u64 dt_va               ([24] f32)
;   0x1a8 u64 ssm_norm_va         ([128] f32)
;   0x1b0 u64 conv_st0_va         ([3, 5120] f32; normal parity-0 / Mech-D conv_st)
;   0x1b8 u64 conv_st1_or_hist_va (normal: conv_st1 [3,5120]; Mech-D: conv_hist [11,5120])
;   0x1c0 u64 ssm_state_va        ([24, 128, 128] f32)
;   0x1c8 u64 qk_buf_va           (64 KiB L2 scratch -> ACT_BUFB_OFF)
;   0x1d0 u64 sync_va             (10 KiB L2 sync scratch -> G_ACT_VA + 0x41F1000)
;   0x1d8 u64 state_va            ([+16]=B, [+20]=call_seq, [+24]=conv_parity,
;                                  [+32]=prev_a, [+36]=curr_slot)
;   0x1e0 u64 kv_post_va          (Mech-D [2, 8, 4096] f32; 0 = normal decode!)
;   0x1e8 u64 gb_log_va           (Mech-D [2, 8, 48] f32; 0 = normal decode!)
;   0x1f0 u32 gdn_layer_id        (0..47 -> monotonic epoch = call_seq*96 + layer*2 + {1,2})
; ============================================================================
align 256
k_gdn_decode_fused_b8_sm70:
    ; ---- Stage 0: Setup Persistent Registers (R52..R61) ----
    S_S2R               R52, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R0,  SR_CTAID_X, CTRL_WR(1, 1)      ; cta (0..95)
    S_S2R               R54, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R2, 0x1d8, CTRL_ALU(1)              ; state_va lo
    S_MOV_C0            R3, 0x1dc, CTRL_ALU(6)              ; state_va hi
    S_LDG_E_64          R58, R2, 16, CTRL_WR(3, 2)          ; R58=B, R59=call_seq (bar 3)

    S_SHF_R_U32_I       R53, R52, 5, CTRL_WAIT(7, 1)        ; w = tid >> 5 (0..7)
    S_SHF_R_U32_I       R55, R0,  2, CTRL_ALU(1)            ; vh = cta >> 2 (0..23)
    S_LOP3_I            R56, R0,  3, LOP3_AND, CTRL_ALU(6)  ; sub = cta & 3 (0..3)
    S_LOP3_I            R57, R55, 7, LOP3_AND, CTRL_ALU(1)  ; kh = vh & 7 (0..7)

    S_MOV_C0            R4, 0x1e0, CTRL_ALU(1)              ; kv_post_va lo
    S_MOV_C0            R5, 0x1e4, CTRL_ALU(1)              ; kv_post_va hi
    S_MOV_C0            R6, 0x1f0, CTRL_ALU(1)              ; gdn_layer_id (0..47)
    S_MOV_I             R61, 1, CTRL_WAIT(8, 6)             ; wait state(3); R61 = const 1 (odd!)

    ; Exit if B == 0; clamp B <= 8
    S_ISETP_U32_I       CMP_EQ, P0, R58, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R58, 8, CTRL_YLD(13)
    S_SEL_I             R58, R58, 8, P0, CTRL_ALU(6)

    ; spec_mode (R60) = (kv_post_va != 0) ? 1 : 0; epoch1 (R59) = call_seq*96 + layer*2 + 1
    S_LOP3_R            R4, R4, R5, LOP3_OR, CTRL_ALU(1)
    S_IMAD_I            R59, R59, 96, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R4, 0, CTRL_ALU(1)
    S_IMAD_I            R59, R6,  2, R59, CTRL_ALU(6)
    S_SEL_I             R60, R61, 0, P0, CTRL_ALU(1)        ; R60 = spec_mode (0 or 1)
    S_IADD3_I           R59, R59, 1, RZ, CTRL_ALU(6)        ; R59 = epoch1

    ; ========================================================================
    ; STAGE 1A: 4-Way K-Split FP16 W_alpha + W_beta Dot Products (10x LDG.E.64)
    ;   Warp w (0..7) computes token t = w for K slice [sub*1280 .. sub*1280+1279]
    ;   X unpacked to EVEN regs (R24,26,28,30), W to ODD regs -> 0 bank conflicts!
    ; ========================================================================
    S_ISETP_U32_R       CMP_GE, P0, R53, R58, CTRL_YLD(13)
    S_BRA               .gdn_s1a_done, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R4, 0x180, CTRL_ALU(1)              ; w_alpha_f16_va
    S_MOV_C0            R5, 0x184, CTRL_ALU(1)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)              ; w_beta_f16_va
    S_MOV_C0            R7, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)              ; x_f16_va (read-only!)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(6)

    ; k0 = sub*1280 + lane*4 (FP16 elements -> *2 bytes!)
    S_IMAD_I            R14, R56, 1280, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R54, 4, R14, CTRL_ALU(6)       ; k0
    S_IMAD_I            R15, R55, 5120, R14, CTRL_ALU(1)    ; vh*5120 + k0
    S_IMAD_I            R14, R53, 5120, R14, CTRL_ALU(6)    ; w *5120 + k0
    S_IMAD_WIDE_U32_I   R4,  R15, 2, R4, CTRL_ALU(1)        ; wa_ptr
    S_IMAD_WIDE_U32_I   R6,  R15, 2, R6, CTRL_ALU(1)        ; wb_ptr
    S_IMAD_WIDE_U32_I   R8,  R14, 2, R8, CTRL_ALU(1)        ; x_ptr

    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)          ; acc_a0 (E)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)          ; acc_a1 (O)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)          ; acc_b0 (E)
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(1)          ; acc_b1 (O)
    S_MOV_I             R12, 0, CTRL_ALU(6)                 ; iter = 0..9

.gdn_ab_lp:
    S_LDG_E_64          R16, R8, 0, CTRL_WR(0, 1)           ; 4 FP16 X (L2 cached)
    S_LDG_E_64_EF       R18, R4, 0, CTRL_WR(1, 1)           ; 4 FP16 W_alpha (streaming)
    S_LDG_E_64_EF       R20, R6, 0, CTRL_WR(2, 2)           ; 4 FP16 W_beta  (streaming)

    ; X -> EVEN (R24, R26, R28, R30); Wa -> ODD (R25, R29, R11, R15); Wb -> ODD (R27, R31, R13, R23)
    S_F16_TO_F32_H0     R24, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R26, R16, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R17, CTRL_ALU(1)
    S_F16_TO_F32_H1     R30, R17, CTRL_ALU(1)
    S_F16_TO_F32_H0     R25, R18, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H1     R29, R18, CTRL_ALU(1)
    S_F16_TO_F32_H0     R11, R19, CTRL_ALU(1)
    S_F16_TO_F32_H1     R15, R19, CTRL_ALU(1)
    S_F16_TO_F32_H0     R27, R20, CTRL_WAIT(4, 1)
    S_F16_TO_F32_H1     R31, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R13, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R21, CTRL_ALU(9)               ; >=9c HADD2.F32 margin for ALL!

    S_FFMA_R            R36, R24, R25, R36, CTRL_ALU(1)     ; E, O, E -> 0 bank!
    S_FFMA_R            R37, R26, R29, R37, CTRL_ALU(1)     ; E, O, O -> 0 bank!
    S_FFMA_R            R38, R24, R27, R38, CTRL_ALU(1)     ; E, O, E -> 0 bank!
    S_FFMA_R            R39, R26, R31, R39, CTRL_ALU(4)     ; E, O, O -> 0 bank! (>=4c R36..39!)
    S_FFMA_R            R36, R28, R11, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R30, R15, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R28, R13, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R30, R23, R39, CTRL_ALU(1)

    ; Advance pointers by 256 B (bars 0..2 all waited -> R4,R6,R8 100% free!)
    S_IMAD_WIDE_U32_I   R4,  R61, 256, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R61, 256, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 256, R8, CTRL_ALU(1)
    S_IADD3_I           R12, R12, 1,   RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R12, 10, CTRL_YLD(13)
    S_BRA               .gdn_ab_lp, PRED_P1, CTRL_ALU(5)

    ; Interleaved 32-lane warp reduction of raw_a_part (R34) & raw_b_part (R35)
    S_FADD_R            R34, R36, R37, CTRL_ALU(1)
    S_FADD_R            R35, R38, R39, CTRL_ALU(6)
    %assign _q23absh 16
    %rep 5
        S_SHFL_BFLY     R20, R34, _q23absh, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R35, _q23absh, CTRL_WR(1, 4)
        S_FADD_R        R34, R34, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R35, R35, R21, CTRL_WAIT(2, 6)
        %assign _q23absh (_q23absh >> 1)
    %endrep

    ; Lane 0 stores ab_part_a/b (+0x400 / +0x1000) & waits bar 5 inside branch!
    S_ISETP_U32_I       CMP_NE, P1, R54, 0, CTRL_YLD(13)
    S_BRA               .gdn_s1a_done, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)              ; sync_va
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(1)
    S_IMAD_I            R12, R55, 8, R53, CTRL_ALU(6)       ; vh*8 + w
    S_IMAD_I            R12, R12, 4, R56, CTRL_ALU(6)       ; (vh*8 + w)*4 + sub
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4,  CTRL_ALU(6)
    S_STG_E             R4, 0x0400, R34, CTRL_RD(5, 1)      ; ab_part_a
    S_STG_E             R4, 0x1000, R35, CTRL_RD(5, 2)      ; ab_part_b
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 -> 0 WAR downstream!

.gdn_s1a_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; ========================================================================
    ; STAGE 1B: Unique Producer (vh < 8 && sub == 0) — ALL 8 WARPS (256 thrs!)
    ;   w=0..3 compute Q[kh, 0..127], w=4..7 compute K[kh, 0..127] (1 float/thr,
    ;   100% coalesced 128B, CTA-uniform SMEM L2-norm, 0 bank conflicts!)
    ; ========================================================================
    S_SHF_R_U32_I       R0, R55, 3, CTRL_ALU(6)             ; vh >> 3 (0 iff vh < 8)
    S_LOP3_R            R0, R0, R56, LOP3_OR, CTRL_ALU(6)   ; 0 iff (vh < 8 && sub == 0)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .gdn_s1b_sig, PRED_P0, CTRL_ALU(5)

    ; is_K (R29) = tid >> 7 (0=Q, 1=K); dim (R28) = tid & 127; ch (R15) = is_K*1024 + kh*128 + dim
    S_SHF_R_U32_I       R29, R52, 7, CTRL_ALU(1)            ; is_K (0..1)
    S_LOP3_I            R28, R52, 127, LOP3_AND, CTRL_ALU(6); dim  (0..127)
    S_IMAD_I            R15, R29, 1024, R28, CTRL_ALU(6)
    S_IMAD_I            R15, R57, 128,  R15, CTRL_ALU(6)    ; ch (0..2047)

    ; L2_scale (R11) = is_K ? 1.0 : 1/sqrt(128); R30=w*4; R31=is_K*16; P2=(lane==0); P5=(spec && is_K)
    S_ISETP_U32_I       CMP_EQ, P3, R29, 1, CTRL_ALU(1)     ; P3 = is_K
    S_ISETP_U32_I       CMP_EQ, P2, R54, 0, CTRL_ALU(1)     ; P2 = (lane == 0)
    S_LOP3_R            R10, R60, R29, LOP3_AND, CTRL_ALU(6); spec_mode & is_K
    S_ISETP_U32_I       CMP_NE, P5, R10, 0, CTRL_ALU(1)     ; P5 = write kv_post_k
    S_SHL_I             R30, R53, 2, CTRL_ALU(1)            ; w * 4 (SMEM STS off)
    S_SHL_I             R31, R29, 4, CTRL_ALU(1)            ; is_K * 16 (SMEM LDS.128 off)
    S_MOV_I             R11, F32_ONE, CTRL_ALU(1)
    S_MOV_I             R12, F32_INV_SQRT128, CTRL_YLD(13)
    S_SEL_R             R11, R11, R12, P3, CTRL_ALU(1)      ; R11 = L2_scale

    ; Load conv_w_t[0..3, ch] -> EVEN regs (R16, R18, R20, R22) via R0:R1 (0 WAR!)
    S_MOV_C0            R0, 0x190, CTRL_ALU(1)              ; conv_w_t_va
    S_MOV_C0            R1, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R0, R15, 4, R0, CTRL_ALU(6)
    S_LDG_E             R16, R0, 0,     CTRL_WR(0, 1)       ; w0 (E)
    S_LDG_E             R18, R0, 20480, CTRL_WR(0, 1)       ; w1 (E)
    S_LDG_E             R20, R0, 40960, CTRL_WR(0, 1)       ; w2 (E)
    S_LDG_E             R22, R0, 61440, CTRL_WR(0, 2)       ; w3 (E)

    ; Unified normal / Mech-D history source address -> R4:R5; dst / conv_hist -> R8:R9
    S_MOV_C0            R2, 0x1d8, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R3, 0x1dc, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)              ; conv_st0_va
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1b8, CTRL_ALU(1)              ; conv_st1 / conv_hist
    S_MOV_C0            R9, 0x1bc, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R15, 4, R6, CTRL_ALU(1)         ; st0 + ch*4
    S_IMAD_WIDE_U32_I   R8, R15, 4, R8, CTRL_ALU(1)         ; st1/hist + ch*4

    S_ISETP_U32_I       CMP_NE, P4, R60, 0, CTRL_YLD(13)    ; P4 = spec_mode
    S_BRA               .gdn_qk_spec, PRED_P4, CTRL_ALU(5)

    ; Normal mode: conv_parity selects src (R4:R5) & dst (R8:R9)
    S_LDG_E             R10, R2, 24, CTRL_WR(2, 2)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_WAIT(4, 6)
    S_ISETP_U32_I       CMP_EQ, P1, R10, 0, CTRL_YLD(13)
    S_SEL_R             R4, R6, R8, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R9, P1, CTRL_ALU(1)
    S_SEL_R             R8, R8, R6, P1, CTRL_ALU(1)
    S_SEL_R             R9, R9, R7, P1, CTRL_ALU(6)
    S_BRA               .gdn_qk_ld_h, PRED_PT, CTRL_ALU(5)

.gdn_qk_spec:
    ; Mech-D mode: R32=prev_a, R33=curr_slot (from R2:R3, 0 self-overwrite WAR!)
    S_LDG_E_64          R32, R2, 32, CTRL_WR(2, 2)
    S_ISETP_U32_I       CMP_EQ, P1, R32, 0, CTRL_WAIT_YLD(4, 13) ; P1 = (prev_a == 0)
    S_IMAD_WIDE_U32_I   R4, R32, 20480, R8, CTRL_ALU(6)     ; &conv_hist[prev_a, ch]
    S_SEL_R             R4, R6, R4, P1, CTRL_ALU(1)         ; src lo
    S_SEL_R             R5, R7, R5, P1, CTRL_ALU(1)         ; src hi
    ; Precompute kv_post_k_ptr (R12:R13) = kv_post_va + (((curr_slot&1)<<15) + kh*128 + dim)*4
    S_LOP3_I            R33, R33, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R33, R33, 15, CTRL_ALU(6)
    S_IMAD_I            R33, R57, 128, R33, CTRL_ALU(6)
    S_IADD3_R           R33, R33, R28, RZ,  CTRL_ALU(6)
    S_MOV_C0            R12, 0x1e0, CTRL_ALU(1)
    S_MOV_C0            R13, 0x1e4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R33, 4, R12, CTRL_ALU(6)       ; kv_post_k_ptr

.gdn_qk_ld_h:
    ; Load [h0, h1, h2] -> ODD regs (R17, R19, R21) on bar 1!
    S_LDG_E             R17, R4, 0,     CTRL_WR(1, 1)       ; h0 (O)
    S_LDG_E             R19, R4, 20480, CTRL_WR(1, 1)       ; h1 (O)
    S_LDG_E             R21, R4, 40960, CTRL_WR(1, 2)       ; h2 (O)
    S_WARPSYNC_ALL      CTRL_WAIT(3, 6)                     ; wait conv_w(0) + h0..2(1)! Frees R0:1, R4:5!

    S_BRA               .gdn_qk_h_ok, PRED_NP4, CTRL_ALU(5)
    ; Spec mode: commit h0..2 -> conv_st0 if prev_a>0 (!P1), save -> conv_hist[0..2], advance R8+=61440
    S_STG_E             R6, 0,     R17, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R6, 20480, R19, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R6, 40960, R21, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R8, 0,     R17, CTRL_RD(5, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(5, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R8, R61, 61440, R8, CTRL_WAIT(32, 1)

.gdn_qk_h_ok:
    ; Set qk_out_ptr (R4:R5) = qk_buf_va + (is_K*8192 + kh*1024 + dim)*4, qkv_in_ptr (R6:R7)
    S_MOV_C0            R4, 0x1c8, CTRL_ALU(1)              ; qk_buf_va
    S_MOV_C0            R5, 0x1cc, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; qkv_in_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_IMAD_I            R14, R29, 8192, R28, CTRL_ALU(6)    ; is_K*8192 + dim
    S_IMAD_I            R14, R57, 1024, R14, CTRL_ALU(6)    ; + kh*1024
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4, CTRL_ALU(1)        ; qk_out_ptr
    S_IMAD_WIDE_U32_I   R6,  R15, 4, R6, CTRL_ALU(1)        ; qkv_in_ptr
    S_MOV_I             R2,  0, CTRL_ALU(6)                 ; t = 0

.gdn_qk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R2, R58, CTRL_YLD(13)
    S_BRA               .gdn_qk_end, PRED_P0, CTRL_ALU(5)

    S_LDG_E             R23, R6, 0, CTRL_WR(4, 1)           ; h3 (O) = qkv_in[t, ch]
    ; Conv4: w=(E), h=(O) -> 0 bank conflicts!
    S_FMUL_R            R24, R16, R17, CTRL_ALU(6)
    S_FFMA_R            R24, R18, R19, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R20, R21, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R22, R23, R24, CTRL_WAIT(16, 6) ; wait h3 (bar 4)
    S_STG_E             R8, 0, R23, CTRL_RD(5, 1), PRED_P4  ; spec: raw h3 -> conv_hist[3+t]

    ; Shift history (h0, h1, h2) = (h1, h2, h3) (only reads R23, safe w/ bar 5!)
    S_MOV_R             R17, R19, CTRL_ALU(1)
    S_MOV_R             R19, R21, CTRL_ALU(1)
    S_MOV_R             R21, R23, CTRL_ALU(1)

    ; Exact SiLU(y) -> R24 (uses bar 2)
    S_FMUL_I            R25, R24, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(2, 4)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(2, 4)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(4, 6)

    ; 4-Warp CTA-Uniform SMEM L2-Norm (w=0..3 -> SMEM[0..15] Q; w=4..7 -> SMEM[16..31] K)
    S_FMUL_R            R25, R24, R24, CTRL_ALU(6)
    Q23_WARP_SUM_F32    R25, R26, 0
    S_STS               R30, 0, R25, CTRL_RD(5, 2), PRED_P2 ; lane 0 writes SMEM[w*4]
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits conv_hist STG + STS (bar 5)!
    S_LDS_128           R32, R31, 0, CTRL_WR(0, 2)          ; broadcast 4 warp sums (0-way!)
    S_BAR_SYNC          CTRL_WAIT(1, 6)                     ; wait LDS -> SMEM[0..31] free next t!
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)
    S_FADD_I            R32, R32, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R32, R32, CTRL_WR(0, 4)
    S_FMUL_R            R32, R32, R11, CTRL_WAIT(1, 6)      ; * L2_scale
    S_FMUL_R            R24, R24, R32, CTRL_ALU(6)          ; Q_post / K_post

    ; Branchless store to qk_buf_va (+ optional kv_post_k via PRED_P5!) & pointer advance
    S_STG_E             R4,  0, R24, CTRL_RD(5, 1)
    S_STG_E             R12, 0, R24, CTRL_RD(5, 2), PRED_P5
    S_IMAD_WIDE_U32_I   R4,  R61, 512,   R4,  CTRL_WAIT(32, 1) ; wait bar 5 -> frees R4, R12!
    S_IMAD_WIDE_U32_I   R6,  R61, 20480, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 20480, R8,  CTRL_ALU(1), PRED_P4
    S_IMAD_WIDE_U32_I   R12, R61, 16384, R12, CTRL_ALU(1), PRED_P5
    S_IADD3_I           R2,  R2,  1,     RZ,  CTRL_ALU(6)
    S_BRA               .gdn_qk_lp, PRED_PT, CTRL_ALU(5)

.gdn_qk_end:
    ; Normal mode (!P4): save final shifted (h0, h1, h2) -> conv_st_dst (R8:R9)!
    S_BRA               .gdn_s1b_sig, PRED_P4, CTRL_ALU(5)
    S_STG_E             R8, 0,     R17, CTRL_RD(5, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(5, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(5, 2)

.gdn_s1b_sig:
    ; Flush ALL 8 warps' Stage 1A (ab_part) + 1B (qk_buf) STGs to L2 BEFORE BAR.SYNC!
    Q23_MEMBAR_ALL_GPU  CTRL_WAIT(32, 6)                    ; wait bar 5 + per-warp GPU-scope release!
    S_ERRBAR            CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                         ; all 8 warps L2-visible before flag1!
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .gdn_s1c_start, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)              ; sync_va
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(1)
    S_IMAD_I            R6, R55, 4, R56, CTRL_ALU(6)        ; vh*4 + sub
    S_IMAD_WIDE_U32_I   R4, R6,  4, R4,  CTRL_ALU(6)
    Q23_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    Q23_STG_E_STRONG_GPU R4, R59, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdn_s1c_start:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; ========================================================================
    ; STAGE 1C: Overlapped ssm_state Prefetch (R32..R47) + CTA's own 32-ch V
    ;           Conv4+SiLU -> SMEM s_v + Wait flag1 + Load s_q/s_k + Kahan Gates!
    ; ========================================================================
    ; 1C-1: Compute persistent ssm_ptr (R50:R51) & prefetch S[4][4] -> R32..R47 (bars 0, 1)!
    S_IMAD_I            R0, R55, 128, RZ, CTRL_ALU(6)       ; vh * 128 (6c before IMAD!)
    S_IMAD_I            R1, R56, 32,  R0, CTRL_ALU(6)       ; + sub * 32
    S_IMAD_I            R0, R53, 4,   R1, CTRL_ALU(6)       ; v_col_base = vh*128 + sub*32 + w*4
    S_SHL_I             R0, R0,  7,   CTRL_ALU(6)           ; v_col_base * 128
    S_IMAD_I            R0, R54, 4,   R0, CTRL_ALU(6)       ; + lane * 4
    S_MOV_C0            R50, 0x1c0, CTRL_ALU(1)             ; ssm_state_va lo
    S_MOV_C0            R51, 0x1c4, CTRL_ALU(6)             ; ssm_state_va hi
    S_IMAD_WIDE_U32_I   R50, R0, 4, R50, CTRL_ALU(6)        ; persistent ssm_ptr!
    S_LDG_E_128         R32, R50, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R50, 512,  CTRL_WR(0, 1)
    S_LDG_E_128         R40, R50, 1024, CTRL_WR(1, 1)
    S_LDG_E_128         R44, R50, 1536, CTRL_WR(1, 2)

    ; 1C-2: Warp 0 ONLY runs Conv4+SiLU on this CTA's 32 unique V channels -> SMEM s_v!
    ;       Uses ONLY R0..R31 and bars 2, 3, 4, 5 (0 touch to S[R32..R47] or bars 0, 1!)
    S_ISETP_U32_I       CMP_NE, P0, R53, 0, CTRL_YLD(13)
    S_BRA               .gdn_s1c_wait, PRED_P0, CTRL_ALU(5)

    ; ch (R26) = 2048 + vh*128 + sub*32 + lane (128B coalesced!)
    S_IMAD_I            R15, R55, 128, RZ,   CTRL_ALU(1)
    S_IMAD_I            R14, R56, 32,  R54,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R14, RZ,   CTRL_ALU(6)    ; v_idx (0..3071)
    S_IADD3_I           R26, R15, 2048, RZ,  CTRL_ALU(6)    ; ch (2048..5119)

    ; Load conv_w -> EVEN (R16, R18, R20, R22) via R0:R1 (0 WAR!)
    S_MOV_C0            R0, 0x190, CTRL_ALU(1)              ; conv_w_t_va
    S_MOV_C0            R1, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R0, R26, 4, R0, CTRL_ALU(6)
    S_LDG_E             R16, R0, 0,     CTRL_WR(2, 1)       ; w0 (E, bar 2)
    S_LDG_E             R18, R0, 20480, CTRL_WR(2, 1)       ; w1 (E)
    S_LDG_E             R20, R0, 40960, CTRL_WR(2, 1)       ; w2 (E)
    S_LDG_E             R22, R0, 61440, CTRL_WR(2, 2)       ; w3 (E)

    S_MOV_C0            R2, 0x1d8, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R3, 0x1dc, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)              ; conv_st0
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1b8, CTRL_ALU(1)              ; conv_st1 / conv_hist
    S_MOV_C0            R9, 0x1bc, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R26, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R26, 4, R8, CTRL_ALU(1)

    S_ISETP_U32_I       CMP_NE, P4, R60, 0, CTRL_YLD(13)    ; P4 = spec_mode
    S_BRA               .gdn_v_spec, PRED_P4, CTRL_ALU(5)

    ; Normal mode V history
    S_LDG_E             R10, R2, 24, CTRL_WR(4, 2)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_WAIT(16, 6)
    S_ISETP_U32_I       CMP_EQ, P1, R10, 0, CTRL_YLD(13)
    S_SEL_R             R4, R6, R8, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R9, P1, CTRL_ALU(1)
    S_SEL_R             R8, R8, R6, P1, CTRL_ALU(1)
    S_SEL_R             R9, R9, R7, P1, CTRL_ALU(6)
    S_BRA               .gdn_v_ld_h, PRED_PT, CTRL_ALU(5)

.gdn_v_spec:
    ; Mech-D V history: R28=prev_a, R29=curr_slot (from R2:R3 -> 0 WAR!)
    S_LDG_E_64          R28, R2, 32, CTRL_WR(4, 2)
    S_ISETP_U32_I       CMP_EQ, P1, R28, 0, CTRL_WAIT_YLD(16, 13) ; P1 = (prev_a == 0)
    S_IMAD_WIDE_U32_I   R4, R28, 20480, R8, CTRL_ALU(6)
    S_SEL_R             R4, R6, R4, P1, CTRL_ALU(1)
    S_SEL_R             R5, R7, R5, P1, CTRL_ALU(1)
    ; kv_post_v_ptr (R10:R11) = kv_post_va + (((curr_slot&1)<<15) + 1024 + R15)*4
    S_LOP3_I            R29, R29, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R29, R29, 15, CTRL_ALU(6)
    S_IADD3_I           R29, R29, 1024, RZ, CTRL_ALU(6)
    S_IADD3_R           R29, R29, R15,  RZ, CTRL_ALU(6)
    S_MOV_C0            R10, 0x1e0, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1e4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R29, 4, R10, CTRL_ALU(6)       ; kv_post_v_ptr

.gdn_v_ld_h:
    ; Load [h0, h1, h2] -> ODD regs (R17, R19, R21) on bar 3!
    S_LDG_E             R17, R4, 0,     CTRL_WR(3, 1)
    S_LDG_E             R19, R4, 20480, CTRL_WR(3, 1)
    S_LDG_E             R21, R4, 40960, CTRL_WR(3, 2)
    S_WARPSYNC_ALL      CTRL_WAIT(12, 6)                    ; wait w(2) + h0..2(3)! Frees R0:1, R4:5!

    S_BRA               .gdn_v_h_ok, PRED_NP4, CTRL_ALU(5)
    S_STG_E             R6, 0,     R17, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R6, 20480, R19, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R6, 40960, R21, CTRL_RD(5, 1), PRED_NP1
    S_STG_E             R8, 0,     R17, CTRL_RD(5, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(5, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R8, R61, 61440, R8, CTRL_WAIT(32, 1)

.gdn_v_h_ok:
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; qkv_in_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R26, 4, R6, CTRL_ALU(1)         ; qkv_in + ch*4
    S_SHL_I             R27, R54, 2, CTRL_ALU(6)            ; lane * 4
    S_IADD3_I           R27, R27, 0x2000, RZ, CTRL_ALU(1)   ; SMEM s_v[0, lane]
    S_MOV_I             R2, 0, CTRL_ALU(6)                  ; t = 0

.gdn_v_lp:
    S_ISETP_U32_R       CMP_GE, P0, R2, R58, CTRL_YLD(13)
    S_BRA               .gdn_v_end, PRED_P0, CTRL_ALU(5)

    S_LDG_E             R23, R6, 0, CTRL_WR(4, 1)           ; h3 (O) = qkv_in[t, ch]
    S_FMUL_R            R24, R16, R17, CTRL_ALU(6)          ; E*O -> 0 bank!
    S_FFMA_R            R24, R18, R19, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R20, R21, R24, CTRL_ALU(6)
    S_FFMA_R            R24, R22, R23, R24, CTRL_WAIT(16, 6) ; wait h3 (bar 4)
    S_STG_E             R8,  0, R23, CTRL_RD(5, 1), PRED_P4 ; spec: conv_hist[3+t]

    ; Exact SiLU(y) -> R24 (uses bar 2)
    S_FMUL_I            R25, R24, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(2, 4)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(2, 4)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(4, 6)

    S_STS               R27, 0, R24, CTRL_RD(5, 1)          ; SMEM s_v[t, lane]
    S_STG_E             R10, 0, R24, CTRL_RD(5, 2), PRED_P4 ; spec: kv_post_v[curr_slot, t]

    S_MOV_R             R17, R19, CTRL_WAIT(32, 1)          ; wait bar 5 -> frees R8, R10, R23, R24, R27!
    S_MOV_R             R19, R21, CTRL_ALU(1)
    S_MOV_R             R21, R23, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R61, 20480, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 20480, R8,  CTRL_ALU(1), PRED_P4
    S_IMAD_WIDE_U32_I   R10, R61, 16384, R10, CTRL_ALU(1), PRED_P4
    S_IADD3_I           R27, R27, 128,   RZ,  CTRL_ALU(1)
    S_IADD3_I           R2,  R2,  1,     RZ,  CTRL_ALU(6)
    S_BRA               .gdn_v_lp, PRED_PT, CTRL_ALU(5)

.gdn_v_end:
    S_BRA               .gdn_s1c_wait, PRED_P4, CTRL_ALU(5)
    S_STG_E             R8, 0,     R17, CTRL_RD(5, 1)
    S_STG_E             R8, 20480, R19, CTRL_RD(5, 1)
    S_STG_E             R8, 40960, R21, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 before .gdn_s1c_wait!

.gdn_s1c_wait:
    ; 1C-3: tid == 0 waits flag1[vh, 0..3] >= epoch1 AND flag1[kh, 0] >= epoch1!
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .gdn_s1c_f1ok, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)              ; sync_va
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R57, 16, R4, CTRL_ALU(1)        ; &flag1[kh, 0]
    S_IMAD_WIDE_U32_I   R4, R55, 16, R4, CTRL_ALU(6)        ; &flag1[vh, 0]

.gdn_f1_spin:
    Q23_LDG_E_128_STRONG_GPU R8,  R4, 0, CTRL_WR(2, 1)      ; flag1[vh, 0..3]
    Q23_LDG_E_128_STRONG_GPU R12, R6, 0, CTRL_WR(2, 2)      ; flag1[kh, 0..3]
    S_NOP               CTRL_WAIT(4, 1)
    S_IMIN_U32_R        R8,  R8,  R9,  CTRL_ALU(6)
    S_IMIN_U32_R        R10, R10, R11, CTRL_ALU(6)
    S_IMIN_U32_R        R8,  R8,  R10, CTRL_ALU(6)
    S_IMIN_U32_R        R8,  R8,  R12, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R8, R59, CTRL_YLD(13)
    S_BRA               .gdn_s1c_f1ok, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .gdn_f1_spin, PRED_PT, CTRL_ALU(5)

.gdn_s1c_f1ok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(3, 6)                     ; wait S[4][4] (bars 0+1) + sync after flag1!

    ; 1C-4: Warps w < B load Q/K_post -> SMEM s_q/s_k AND lane 0 computes Kahan gates!
    S_ISETP_U32_R       CMP_GE, P0, R53, R58, CTRL_YLD(13)
    S_BRA               .gdn_s1c_done, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R4, 0x1c8, CTRL_ALU(1)              ; qk_buf_va
    S_MOV_C0            R5, 0x1cc, CTRL_ALU(1)
    S_IMAD_I            R0, R57, 8, R53, CTRL_ALU(6)        ; kh*8 + w
    S_SHL_I             R0, R0,  7, CTRL_ALU(6)
    S_IMAD_I            R0, R54, 4, R0,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0,  4, R4,  CTRL_ALU(6)
    Q23_LDG_E_128_STRONG_GPU R8,  R4, 0,     CTRL_WR(0, 1)  ; Q_post
    Q23_LDG_E_128_STRONG_GPU R12, R4, 32768, CTRL_WR(1, 2)  ; K_post

    S_SHL_I             R1, R53, 9,  CTRL_ALU(6)            ; w * 512 (6c before IMAD!)
    S_IMAD_I            R1, R54, 16, R1, CTRL_ALU(6)        ; s_q_off = w*512 + lane*16
    S_STS_128           R1, 0x0000, R8,  CTRL_RD_WAIT(5, 1, 1)
    S_STS_128           R1, 0x1000, R12, CTRL_RD_WAIT(5, 2, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 -> frees R1, R8..R15!

    ; Lane 0 reduces 4-sub ab_part_a/b -> Q23_KAHAN_GATES -> SMEM s_g[w], s_beta[w] (+ gb_log)!
    S_ISETP_U32_I       CMP_NE, P1, R54, 0, CTRL_YLD(13)
    S_BRA               .gdn_s1c_done, PRED_P1, CTRL_ALU(5)

    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)              ; sync_va
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R6, 0x198, CTRL_ALU(1)              ; acoef_va
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1a0, CTRL_ALU(1)              ; dt_va
    S_MOV_C0            R9, 0x1a4, CTRL_ALU(1)
    S_IMAD_I            R0, R55, 8,  R53, CTRL_ALU(6)       ; vh*8 + w
    S_IMAD_WIDE_U32_I   R4, R0,  16, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R55, 4,  R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R55, 4,  R8,  CTRL_ALU(6)

    Q23_LDG_E_128_STRONG_GPU R16, R4, 0x0400, CTRL_WR(0, 1) ; ab_part_a[0..3]
    Q23_LDG_E_128_STRONG_GPU R20, R4, 0x1000, CTRL_WR(1, 1) ; ab_part_b[0..3]
    S_LDG_E             R24, R6, 0, CTRL_WR(4, 1)           ; A[vh]
    S_LDG_E             R25, R8, 0, CTRL_WR(4, 2)           ; dt[vh]

    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)          ; raw_a
    S_FADD_R            R20, R20, R22, CTRL_WAIT(16, 6)     ; raw_b; wait A/dt (bar 4)

    Q23_KAHAN_GATES     R16, R20, R24, R25, R12, R26, R27, R0, R1, R2, R3
    S_SHL_I             R0, R53, 2, CTRL_ALU(6)
    S_STS               R0, 0x2800, R26, CTRL_RD(5, 1)      ; s_g[w]
    S_STS               R0, 0x2820, R27, CTRL_RD(5, 2)      ; s_beta[w]
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5!

    ; If spec_mode && sub == 0: store gb_log[curr_slot & 1, w, vh / 24+vh]!
    S_ISETP_U32_I       CMP_EQ, P2, R60, 0, CTRL_YLD(13)
    S_BRA               .gdn_s1c_done, PRED_P2, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P2, R56, 0, CTRL_YLD(13)
    S_BRA               .gdn_s1c_done, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1d8, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x1dc, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1e8, CTRL_ALU(1)              ; gb_log_va
    S_MOV_C0            R7, 0x1ec, CTRL_ALU(6)
    S_LDG_E             R8, R4, 36, CTRL_WR(0, 2)           ; curr_slot
    S_LOP3_I            R8, R8, 1, LOP3_AND, CTRL_WAIT(1, 6)
    S_IMAD_I            R9, R8,  384, RZ,  CTRL_ALU(6)
    S_IMAD_I            R9, R53, 48,  R9,  CTRL_ALU(6)
    S_IADD3_R           R9, R9,  R55, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R9,  4,   R6,  CTRL_ALU(6)
    S_STG_E             R6, 0,  R26, CTRL_RD(5, 1)          ; g
    S_STG_E             R6, 96, R27, CTRL_RD(5, 2)          ; beta
    S_NOP               CTRL_WAIT(32, 1)

.gdn_s1c_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                         ; ALL s_q/s_k/s_v/s_g/s_beta ready!

    ; ========================================================================
    ; STAGE 2: Unified Delta128 Recurrence (S[4][4] hot in R32..R47!)
    ;   Shared dot(S, R24..27) + 4-way warp sum for BOTH sk=S^T k & y=S^T q!
    ;   Zero bar-4 live-across-branch! Zero register-bank conflicts!
    ; ========================================================================
    S_ISETP_U32_I       CMP_EQ, P2, R54, 0, CTRL_ALU(1)     ; P2 = (lane == 0)
    S_MOV_I             R14, 1, CTRL_ALU(1)                 ; default phase = 1
    S_MOV_I             R13, 0, CTRL_ALU(1)                 ; t = 0
    S_MOV_R             R17, R58, CTRL_ALU(6)               ; t_end = B

    S_ISETP_U32_I       CMP_EQ, P0, R60, 0, CTRL_YLD(13)
    S_BRA               .gdn_s2_lp, PRED_P0, CTRL_ALU(5)

    ; spec_mode == 1: load prev_a (+32) & curr_slot (+36)
    S_MOV_C0            R4, 0x1d8, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1dc, CTRL_ALU(6)
    S_LDG_E_64          R10, R4, 32, CTRL_WR(0, 2)          ; R10=prev_a, R11=curr_slot
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_WAIT_YLD(1, 13)
    S_BRA               .gdn_s2_lp, PRED_P0, CTRL_ALU(5)

    ; Enter Phase 0 (Mech-D Lazy Commit of prev_a tokens from prev_slot = (curr_slot&1)^1)
    S_MOV_I             R14, 0,   CTRL_ALU(1)               ; phase = 0
    S_MOV_R             R17, R10, CTRL_ALU(1)               ; t_end = prev_a
    S_LOP3_I            R11, R11, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R11, R11, 1, LOP3_XOR, CTRL_ALU(6)  ; prev_slot

    S_MOV_C0            R4, 0x1e0, CTRL_ALU(1)              ; kv_post_va
    S_MOV_C0            R5, 0x1e4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1e8, CTRL_ALU(1)              ; gb_log_va
    S_MOV_C0            R9, 0x1ec, CTRL_ALU(6)

    S_SHL_I             R15, R11, 15, CTRL_ALU(6)           ; prev_slot * 32768
    S_IMAD_I            R16, R57, 128, R15, CTRL_ALU(1)     ; + kh*128
    S_IADD3_I           R20, R15, 1024, RZ, CTRL_ALU(6)     ; + 1024 (V start)
    S_IMAD_I            R16, R54, 4,   R16, CTRL_ALU(1)     ; K elem
    S_IMAD_I            R21, R55, 128, R20, CTRL_ALU(6)
    S_IMAD_I            R21, R56, 32,  R21, CTRL_ALU(6)
    S_IMAD_I            R21, R53, 4,   R21, CTRL_ALU(6)     ; V elem
    S_IMAD_WIDE_U32_I   R6,  R21, 4,   R4,  CTRL_ALU(1)     ; v_log_ptr (R6:R7)
    S_IMAD_WIDE_U32_I   R4,  R16, 4,   R4,  CTRL_ALU(1)     ; k_log_ptr (R4:R5)
    S_IMAD_I            R22, R11, 384, R55, CTRL_ALU(6)     ; prev_slot*384 + vh
    S_IMAD_WIDE_U32_I   R8,  R22, 4,   R8,  CTRL_ALU(6)     ; gb_log_ptr (R8:R9)

.gdn_s2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R13, R17, CTRL_YLD(13)
    S_BRA               .gdn_s2_ph_end, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_EQ, P4, R14, 1, CTRL_YLD(13)    ; P4 = (phase == 1)
    S_BRA               .gdn_s2_ld_smem, PRED_P4, CTRL_ALU(5)

    ; Phase 0 load from kv_post[prev_slot] & gb_log[prev_slot]
    S_LDG_E_128         R24, R4, 0,  CTRL_WR(1, 1)          ; k[0..3] (bar 1)
    S_LDG_E_128         R28, R6, 0,  CTRL_WR(2, 1)          ; v[0..3] (bar 2)
    S_LDG_E             R18, R8, 0,  CTRL_WR(3, 1)          ; g       (bar 3)
    S_LDG_E             R19, R8, 96, CTRL_WR(3, 2)          ; beta    (bar 3)
    S_NOP               CTRL_WAIT(14, 1)                    ; wait k, v, g, beta -> frees R4..R9!
    S_IMAD_WIDE_U32_I   R4, R61, 16384, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R61, 16384, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R61, 192,   R8, CTRL_ALU(1)
    S_BRA               .gdn_s2_step, PRED_PT, CTRL_ALU(5)

.gdn_s2_ld_smem:
    ; Phase 1 load 100% from SMEM (R10=s_q_off, R11=s_v_off preserved across step!)
    S_SHL_I             R10, R13, 9,  CTRL_ALU(1)           ; t * 512
    S_SHL_I             R11, R13, 7,  CTRL_ALU(1)           ; t * 128
    S_SHL_I             R12, R13, 2,  CTRL_ALU(6)           ; t * 4 (>=6c for R10, R11!)
    S_IMAD_I            R10, R54, 16, R10, CTRL_ALU(1)      ; s_q_off = t*512 + lane*16
    S_IMAD_I            R11, R53, 16, R11, CTRL_ALU(6)      ; s_v_off = t*128 + w*16
    S_LDS_128           R24, R10, 0x1000, CTRL_WR(1, 1)     ; k[0..3] (bar 1)
    S_LDS_128           R28, R11, 0x2000, CTRL_WR(2, 1)     ; v[0..3] (bar 2)
    S_LDS               R18, R12, 0x2800, CTRL_WR(3, 1)     ; g       (bar 3)
    S_LDS               R19, R12, 0x2820, CTRL_WR(3, 2)     ; beta    (bar 3)
    S_NOP               CTRL_WAIT(14, 1)

.gdn_s2_step:
    ; 1. S *= g (R18) & P5 = 0 (first call to .gdn_s2_dot computes sk = dot(S, k)!)
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_ALU(1)      ; P5 = 0 (sk pass)
    %assign _q23sr 32
    %rep 15
        S_FMUL_R        _q23sr, _q23sr, R18, CTRL_ALU(1)
        %assign _q23sr (_q23sr + 1)
    %endrep
    S_FMUL_R            R47, R47, R18, CTRL_ALU(4)          ; >=4c for R44..47!

.gdn_s2_dot:
    ; SHARED 0-bank-conflict dot(S[0..3], R24..27) + 4-way warp sum -> R0..R3!
    ;   acc_e (E: R0, R2, R20, R48) = S[0]*v[0] + S[1](O)*v[1](O) -> O,O,E (0 bank!)
    ;   acc_o (O: R1, R3, R21, R49) = S[3]*v[3] + S[2](E)*v[2](E) -> E,E,O (0 bank!)
    S_FMUL_R            R0,  R32, R24, CTRL_ALU(1)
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

    ; 4-way warp sum on R0..R3 using free temps R15, R16, R22, R23 (bars 0..3!)
    %assign _q23ws 16
    %rep 5
        S_SHFL_BFLY     R15, R0, _q23ws, CTRL_WR(0, 1)
        S_SHFL_BFLY     R16, R1, _q23ws, CTRL_WR(1, 1)
        S_SHFL_BFLY     R22, R2, _q23ws, CTRL_WR(2, 1)
        S_SHFL_BFLY     R23, R3, _q23ws, CTRL_WR(3, 2)
        S_FADD_R        R0, R0, R15, CTRL_WAIT(1, 1)
        S_FADD_R        R1, R1, R16, CTRL_WAIT(2, 1)
        S_FADD_R        R2, R2, R22, CTRL_WAIT(4, 1)
        S_FADD_R        R3, R3, R23, CTRL_WAIT(8, 6)
        %assign _q23ws (_q23ws >> 1)
    %endrep

    ; If P5 == 1: this was the y = dot(S, q) pass -> store SMEM s_y!
    S_BRA               .gdn_s2_st_y, PRED_P5, CTRL_ALU(5)

    ; 3. delta[0..3] (R0..R3) = (v[0..3] - sk[0..3]) * beta (R19)
    S_FSUB_R            R0, R28, R0, CTRL_ALU(1)
    S_FSUB_R            R1, R29, R1, CTRL_ALU(1)
    S_FSUB_R            R2, R30, R2, CTRL_ALU(1)
    S_FSUB_R            R3, R31, R3, CTRL_ALU(6)
    S_FMUL_R            R0, R0, R19, CTRL_ALU(1)
    S_FMUL_R            R1, R1, R19, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R19, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R19, CTRL_ALU(6)

    ; Opposite-parity copies (d0_o=R15, d1_e=R16, d2_o=R23, d3_e=R22) -> 0 bank conflicts on ALL 16 FFMAs!
    S_MOV_R             R15, R0, CTRL_ALU(1)
    S_MOV_R             R16, R1, CTRL_ALU(1)
    S_MOV_R             R23, R2, CTRL_ALU(1)
    S_MOV_R             R22, R3, CTRL_ALU(6)

    ; 4. Rank-1 state update: S[c] += delta[c] * k (j=0,2 use ODD delta; j=1,3 use EVEN delta!)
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

    ; If phase == 0 (!P4): skip y = dot(S, q)!
    S_BRA               .gdn_s2_nxt, PRED_NP4, CTRL_ALU(5)

    ; Phase 1: load q[t] from SMEM -> R24..27, set P5 = 1, jump back to .gdn_s2_dot!
    S_LDS_128           R24, R10, 0x0000, CTRL_WR(1, 2)     ; q[0..3] (bar 1)
    S_ISETP_U32_I       CMP_EQ, P5, RZ, 0, CTRL_WAIT_YLD(2, 13) ; P5 = 1, wait q (bar 1)!
    S_BRA               .gdn_s2_dot, PRED_PT, CTRL_ALU(5)

.gdn_s2_st_y:
    ; Lane 0 stores y[t, w*4..+3] directly into SMEM s_y (0x2400 + R11, R11 = t*128 + w*16!)
    S_STS_128           R11, 0x2400, R0, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.gdn_s2_nxt:
    S_IADD3_I           R13, R13, 1, RZ, CTRL_ALU(6)
    S_BRA               .gdn_s2_lp, PRED_PT, CTRL_ALU(5)

.gdn_s2_ph_end:
    ; Unified S store: store S iff (phase == 0) || (spec_mode == 0)!
    ;   P0 = (phase == 0); P1 = (phase == 1 && spec_mode == 1) -> skip store & enter Stage 3!
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_ALU(1)     ; P0 = phase 0
    S_LOP3_R            R0, R14, R60, LOP3_AND, CTRL_ALU(6) ; 1 iff (phase==1 && spec_mode==1)
    S_ISETP_U32_I       CMP_NE, P1, R0, 0, CTRL_YLD(13)
    S_BRA               .gdn_s3_start, PRED_P1, CTRL_ALU(5)
    S_STG_E_128         R50, 0,    R32, CTRL_RD(5, 1)
    S_STG_E_128         R50, 512,  R36, CTRL_RD(5, 1)
    S_STG_E_128         R50, 1024, R40, CTRL_RD(5, 1)
    S_STG_E_128         R50, 1536, R44, CTRL_RD(5, 2)
    S_BRA               .gdn_s3_start, PRED_NP0, CTRL_ALU(5)
    ; Transition Phase 0 -> Phase 1 (t = 0..B-1)
    S_MOV_I             R14, 1,   CTRL_WAIT(32, 1)
    S_MOV_I             R13, 0,   CTRL_ALU(1)
    S_MOV_R             R17, R58, CTRL_ALU(6)
    S_BRA               .gdn_s2_lp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; STAGE 3: Overlapped RMSNorm(128) * SiLU(z) -> FP16 out_f16 (ACT_BUFY!)
    ; ========================================================================
.gdn_s3_start:
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits s_y STS + S STGs!
    S_ISETP_U32_R       CMP_GE, P3, R53, R58, CTRL_YLD(13)  ; P3 = (w >= B)
    S_BRA               .gdn_s3_sig, PRED_P3, CTRL_ALU(5)

    ; Load y (R20) = s_y[w, lane] from SMEM (0x2400 + w*128 + lane*4)
    S_SHL_I             R0, R53, 7, CTRL_ALU(6)             ; w * 128 (6c before IMAD!)
    S_IMAD_I            R0, R54, 4, R0, CTRL_ALU(6)
    S_LDS               R20, R0, 0x2400, CTRL_WR(0, 4)      ; y (bar 0)
    S_FMUL_R            R21, R20, R20, CTRL_WAIT(1, 6)      ; y^2
    Q23_WARP_SUM_F32    R21, R22, 0                         ; 32-elem partial sum_sq!

    ; Lane 0 stores rms_part[vh, w, sub] @ sync_va + 0x1C00 + ((vh*8 + w)*4 + sub)*4
    S_ISETP_U32_I       CMP_NE, P0, R54, 0, CTRL_YLD(13)
    S_BRA               .gdn_s3_sig, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)              ; sync_va
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(1)
    S_IMAD_I            R0, R55, 8, R53, CTRL_ALU(6)
    S_IMAD_I            R0, R0,  4, R56, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0,  4, R4,  CTRL_ALU(6)
    S_STG_E             R4, 0x1C00, R21, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdn_s3_sig:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q23_MEMBAR_ALL_GPU  CTRL_ALU(6)                         ; flush ALL warps' rms_part STGs to L2!
    S_ERRBAR            CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                         ; all active warps L2-visible before flag2!

    ; Compute epoch2 (R59) = epoch1 + 1; tid == 0 signals flag2[vh, sub] = epoch2!
    S_IADD3_I           R59, R59, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .gdn_s3_ovl, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(1)
    S_IMAD_I            R6, R55, 4, R56, CTRL_ALU(6)
    S_IADD3_I           R6, R6, 128, RZ, CTRL_ALU(6)        ; +128 dwords = +0x200 bytes (flag2!)
    S_IMAD_WIDE_U32_I   R4, R6, 4, R4, CTRL_ALU(6)          ; &flag2[vh, sub]
    Q23_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    Q23_STG_E_STRONG_GPU R4, R59, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.gdn_s3_ovl:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; OVERLAPPED WITH flag2 PROPAGATION: Warps w < B load z + ssm_norm & compute SiLU(z)!
    S_BRA               .gdn_s3_wait, PRED_P3, CTRL_ALU(5)
    S_IMAD_I            R24, R53, 3072, RZ, CTRL_ALU(1)     ; w * 3072
    S_IMAD_I            R25, R55, 128,  RZ, CTRL_ALU(1)     ; vh * 128
    S_IMAD_I            R26, R56, 32,   R54, CTRL_ALU(6)    ; vc = sub*32 + lane (0..127)
    S_IADD3_R           R24, R24, R25,  RZ, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R26,  RZ, CTRL_ALU(6)     ; idx = w*3072 + vh*128 + vc
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)              ; z_f32_va
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1a8, CTRL_ALU(1)              ; ssm_norm_va
    S_MOV_C0            R7, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R24, 4, R4, CTRL_ALU(1)         ; &z[idx]
    S_IMAD_WIDE_U32_I   R6, R26, 4, R6, CTRL_ALU(6)         ; &ssm_norm[vc]
    S_LDG_E             R21, R4, 0, CTRL_WR(0, 1)           ; z (bar 0)
    S_LDG_E_NC          R22, R6, 0, CTRL_WR(1, 2)           ; ssm_norm (bar 1, read-only L1!)

    ; SiLU(z) = z / (1 + exp(-z)) into R21 (uses bar 2; wait bar 0 frees R4:5!)
    S_FMUL_I            R23, R21, F32_NEG_LOG2E, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_EX2, R23, R23, CTRL_WR(2, 4)
    S_FADD_I            R23, R23, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R23, R23, CTRL_WR(2, 4)
    S_FMUL_R            R21, R21, R23, CTRL_WAIT(4, 6)      ; R21 = SiLU(z)!

.gdn_s3_wait:
    ; tid == 0 spins on flag2[vh, 0..3] >= epoch2 (uses bar 3, preserves bar 1 ssm_norm & R6:7!)
    S_ISETP_U32_I       CMP_NE, P0, R52, 0, CTRL_YLD(13)
    S_BRA               .gdn_s3_f2ok, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R55, 16, R4, CTRL_ALU(6)

.gdn_f2_spin:
    Q23_LDG_E_128_STRONG_GPU R8, R4, 0x200, CTRL_WR(3, 2)   ; flag2[vh, 0..3] (bar 3)
    S_NOP               CTRL_WAIT(8, 1)
    S_IMIN_U32_R        R8,  R8,  R9,  CTRL_ALU(6)
    S_IMIN_U32_R        R10, R10, R11, CTRL_ALU(6)
    S_IMIN_U32_R        R8,  R8,  R10, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R8, R59, CTRL_YLD(13)
    S_BRA               .gdn_s3_f2ok, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .gdn_f2_spin, PRED_PT, CTRL_ALU(5)

.gdn_s3_f2ok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Warps w >= B exit cleanly!
    S_EXIT              PRED_P3, CTRL_ALU(4)

    ; Load all 4 sub partial sum_sq in 1x LDG.E.128.STRONG.GPU -> rsqrt -> out_f16!
    ; (Uses R0:1/R4:5 -> preserves R6:7 until bar 1 waited below!)
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)              ; sync_va
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(1)
    S_IMAD_I            R0, R55, 8, R53, CTRL_ALU(6)        ; vh*8 + w
    S_IMAD_WIDE_U32_I   R4, R0, 16, R4,  CTRL_ALU(6)
    Q23_LDG_E_128_STRONG_GPU R0, R4, 0x1C00, CTRL_WR(0, 2)  ; rms_part[0..3] (bar 0)

    S_FADD_R            R0, R0, R1, CTRL_WAIT(1, 1)
    S_FADD_R            R2, R2, R3, CTRL_ALU(6)
    S_FADD_R            R0, R0, R2, CTRL_ALU(6)             ; total 128-dim sum_sq
    S_FMUL_I            R0, R0, F32_INV_128, CTRL_ALU(6)
    S_FADD_I            R0, R0, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)     ; rms (bar 0)

    ; out = y (R20) * rms (R0) * ssm_norm (R22, bar 1) * SiLU(z) (R21) -> FP16 STG!
    S_FMUL_R            R20, R20, R0,  CTRL_WAIT(3, 6)      ; wait rms(0) + ssm_norm(1)
    S_FMUL_R            R20, R20, R22, CTRL_ALU(6)
    S_FMUL_R            R20, R20, R21, CTRL_ALU(6)
    S_F2F_F16_F32       R20, R20, CTRL_WR(0, 4)             ; FP16 (bar 0)

    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va (ACT_BUFY_OFF!)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R24, 2, R4, CTRL_ALU(6)
    S_STG_E_U16         R4, 0, R20, CTRL_RD_WAIT(5, 1, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
