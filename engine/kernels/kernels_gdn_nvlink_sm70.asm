; ============================================================================
; kernels_gdn_nvlink_sm70.asm - Track C SM70 SASS GDN + NVLink AllReduce
;   Pure NASM -> Native Volta SM70 (GV100 / Tesla V100) Machine Code.
;   Zero nvcc. Zero ptxas. Zero libcuda.so. Zero C/C++. Zero changes to dense/.
;
;   Cleanly separable kernels for strict 1-variable A/B testing:
;     1. C4-v2: k_gdn_wy_recur_32_v2_sm70
;        - grid=(24, 2, 1) [48 CTAs], block=256 (8 warps), regs=128, smem=0x8800 (34KB)
;        - 4x2 warp tiling over [32, 64] (V_tile=64), S_tile[64, 128] in R64..R95
;        - Native Volta HMMA.884.F32.F32.COL.ROW (hi=0x5200) -> eliminates smem_UT & STS.U16!
;        - Coalesced LDG.E.128 -> STS.128 staging of U_c (into smem_Uc) & K_d (into dead smem_A)
;        - Interleaved XOR address math inside RC HMMAs; compact loop body (< 10 KB L0 I-cache)
;
;     2. C3: k_conv4_silu_l2_fused_q38
;        - grid=(40, ceil(B/32), 1) [640 CTAs @ B=512], block=128, regs=64, smem=0x400
;        - 3-in-1 fused Conv4 + SiLU + L2-norm(Q/K) + race-free 2-buf conv_st save
;        - 1 warp = 1 full 128-dim head (4 contiguous floats/lane, 100% LDG/STG.E.128)
;        - Uses transposed conv_w [4, 5120] f32, bit-exact FP32 output, arbitrary B >= 1
;
;     3. C6: Fused Barrier-in-AR across ALL 128 slots (incl. Layer 63!):
;        - k_nvlink_ar_f16_res_rmsnorm_f16_v2      (grid=(B,1,1), block=128, regs=96 [max R91], 5 CTAs/SM)
;        - k_nvlink_ar_f16_res_rmsnorm_f16_v2_640  (grid=(B,1,1), block=640, regs=48 [max R43], 40w/SM=62.5%)
;        - k_nvlink_allreduce_batch_add_v2         (grid=(64,1,1), block=256, regs=40 [max R35], Layer 63)
;        - Monotonic expected_step = state_va[+20]*128 + c0[0x1a8] (0x198 for batch_add)
;        - Local X + self_part prefetched BEFORE barrier spin; local-flag 60c backoff; no Step-6 CCTL
;        - Default LDG.E.EF.128.SYS (0x000eed00); define -DAR_STRONG_PEER for instant STRONG.SYS fallback
;        - 2-accumulator sum_sq for 2x lower serial FFMA latency
;
;     4. C7: k_rmsnorm_swiglu_heads_4w_f16_q38
;        - grid=(6, B, 1) [3,072 CTAs @ B=512], block=128, regs=32 (max GP=R27), smem=0x400 (100% occupancy)
;        - Bit-exact FP32 input, 4 heads/CTA (1 warp/head)
; ============================================================================

global k_conv4_silu_l2_fused_q38
global k_nvlink_ar_f16_res_rmsnorm_f16_v2_640
global k_nvlink_allreduce_batch_add_v2

; ----------------------------------------------------------------------------
; Volta SM70 Native HMMA.884.F32.F32.COL.ROW (A.COL x B.ROW)
; Verified via CUDA 12.9.2 ptxas -arch=sm_70 + nvdisasm -hex:
;   STEP0: hi=0x5200|Rc, STEP1: 0xd200|Rc, STEP2: 0x15200|Rc, STEP3: 0x1d200|Rc
; ----------------------------------------------------------------------------
%ifndef S_HMMA_884_F32_CR_DEFINED
%define S_HMMA_884_F32_CR_DEFINED
%macro S_HMMA_884_F32_CR 6-7 PRED_PT
    ; args: step(0..3), Rd2, Ra2, Rb2, Rc2, ctrl [, pred]
    dq (0x0236 | (((%7) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000000005200 | (((%1) & 3) << 15) | ((%5) & 255) | (%6))
%endmacro
%endif

; Optional compile-time switch for C6 peer NVLink load cache/ordering mode
%macro S_AR_PEER_LDG128 4
%ifdef AR_STRONG_PEER
    S_LDG_E_128_STRONG_SYS %1, %2, %3, %4
%else
    S_LDG_E_128_EF         %1, %2, %3, %4
%endif
%endmacro

; ============================================================================
; 2. C3: k_conv4_silu_l2_fused_q38
;    3-in-1 Fused Conv4 (k=4) + SiLU + L2-Norm(Q/K) + Race-Free 2-Buf conv_st Save!
;    grid = (40, ceil(B/32), 1) [640 CTAs @ B=512 = 8.00 CTAs/SM!], block = 128 (4 warps)
;    regs = 64 (max GP=R59 <= R61, 8 CTAs/SM = 32 warps/SM), smem = 0x400
;    1 warp = 1 full 128-dim head (lane owns 4 contiguous floats -> 100% LDG/STG.E.128!).
;    Uses transposed conv_w_t [4, 5120] f32. Bit-exact FP32 output. Arbitrary B >= 1.
;    c0[0x160] u64 qkv_out_va    ([B, 5120] f32 = buf_b)
;    c0[0x168] u64 qkv_in_va     ([B, 5120] f32 = buf_a)
;    c0[0x170] u64 conv_w_t_va   ([4, 5120] f32, transposed at upload!)
;    c0[0x178] u64 conv_st0_va   ([3, 5120] f32, parity 0 buffer)
;    c0[0x180] u64 conv_st1_va   ([3, 5120] f32, parity 1 buffer @ G_ST_VA + 0x4B00000)
;    c0[0x188] u64 state_va      ([+16] = u32 B, [+24] = u32 conv_parity)
; ============================================================================
align 256
k_conv4_silu_l2_fused_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h (0..7=Q, 8..15=K, 16..39=V)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t_blk (0..ceil(B/32)-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; qkv_out_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; qkv_in_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)

    ; Load B (R10) and conv_parity (R13) from state_va
    S_LDG_E             R10, R14, 16, CTRL_WR(4, 1)         ; B (bar 4)
    S_LDG_E             R13, R14, 24, CTRL_WR(4, 1)         ; conv_parity (bar 4)

    ; Wait SR bars 0..3 (mask 15); compute t0 = t_blk*32 + warp_id*8, ch0 = h*128 + lane*4
    S_SHF_R_U32_I       R12, R0,  5, CTRL_WAIT(15, 6)       ; warp_id (0..3)
    S_SHL_I             R12, R12, 3, CTRL_ALU(6)            ; warp_id * 8
    S_IMAD_I            R2,  R2,  32, R12, CTRL_ALU(6)      ; t0 (multiple of 8!)

    ; Warp-uniform exit if t0 >= B (wait B/parity bar 4 = mask 16!)
    S_ISETP_U32_R       CMP_GE, P0, R2, R10, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; t_end (R14) = min(t0 + 8, B); P5 = (t_end == B) -> saves conv_st at exit!
    S_IADD3_I           R14, R2, 8, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R14, R14, R10, CTRL_ALU(6)          ; t_end
    S_ISETP_U32_R       CMP_EQ, P5, R14, R10, CTRL_ALU(1)   ; P5 = last active warp!
    S_ISETP_U32_I       CMP_LT, P4, R1,  16,  CTRL_ALU(1)   ; P4 = CTA-uniform Q/K head!
    S_ISETP_U32_I       CMP_LT, P1, R1,  8,   CTRL_YLD(13)  ; P1 = Q head (scale 1/sqrt(128))

    ; Precompute L2 scale in R11: 1/sqrt(128) for Q, 1.0 for K
    S_MOV_I             R11, F32_INV_SQRT128, CTRL_ALU(1)
    S_MOV_I             R12, F32_ONE, CTRL_ALU(6)
    S_SEL_R             R11, R11, R12, P1, CTRL_ALU(1)

    ; ch0 (R15) = h*128 + lane*4 (0..5116, step 4)
    S_SHL_I             R15, R1, 7, CTRL_ALU(6)             ; h * 128
    S_IMAD_I            R15, R3, 4, R15, CTRL_ALU(6)        ; ch0

    ; Load transposed conv_w_t[0..3, ch0..+3] via 4x coalesced LDG.E.128 -> R16..R31 (bar 0)!
    S_MOV_C0            R56, 0x170, CTRL_ALU(1)             ; conv_w_t_va
    S_MOV_C0            R57, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R15, 4, R56, CTRL_ALU(6)
    S_LDG_E_128         R16, R56, 0,     CTRL_WR(0, 1)      ; w0[0..3]
    S_LDG_E_128         R20, R56, 20480, CTRL_WR(0, 1)      ; w1[0..3]
    S_LDG_E_128         R24, R56, 40960, CTRL_WR(0, 1)      ; w2[0..3]
    S_LDG_E_128         R28, R56, 61440, CTRL_WR(0, 1)      ; w3[0..3]

    ; Select conv_st_src (R58:R59) and conv_st_dst (R8:R9) based on conv_parity (R13 & 1)!
    S_MOV_C0            R52, 0x178, CTRL_ALU(1)             ; conv_st0_va
    S_MOV_C0            R53, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x180, CTRL_ALU(1)             ; conv_st1_va
    S_MOV_C0            R55, 0x184, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    ; If parity==0: src=st0, dst=st1; else src=st1, dst=st0
    S_SEL_R             R58, R52, R54, P2, CTRL_ALU(1)
    S_SEL_R             R59, R53, R55, P2, CTRL_ALU(1)
    S_SEL_R             R8,  R54, R52, P2, CTRL_ALU(1)
    S_SEL_R             R9,  R55, R53, P2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R15, 4, R58, CTRL_ALU(1)       ; conv_st_src + ch0*4
    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8,  CTRL_ALU(6)       ; conv_st_dst + ch0*4

    ; Load initial 3-token history h0 (R32..35), h1 (R36..39), h2 (R40..43) on bar 1!
    ; Warp-uniform: t0 is a multiple of 8, so either t0==0 (conv_st_src) or t0>=8 (qkv_in[t0-3..t0-1])!
    S_ISETP_U32_I       CMP_EQ, P3, R2, 0, CTRL_YLD(13)
    S_BRA               .c3_from_st, PRED_P3, CTRL_ALU(5)

    ; t0 >= 8: h_ptr = qkv_in + ((t0 - 3)*5120 + ch0)*4
    S_IADD3_I           R52, R2, -3, RZ, CTRL_ALU(6)
    S_IMAD_I            R52, R52, 5120, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R52, 4, R6, CTRL_ALU(6)
    S_LDG_E_128         R32, R52, 0,     CTRL_WR(1, 1)      ; h0 = in[t0-3]
    S_LDG_E_128         R36, R52, 20480, CTRL_WR(1, 1)      ; h1 = in[t0-2]
    S_LDG_E_128         R40, R52, 40960, CTRL_WR(1, 2)      ; h2 = in[t0-1]
    S_BRA               .c3_hist_ok, PRED_PT, CTRL_ALU(5)

.c3_from_st:
    S_LDG_E_128         R32, R58, 0,     CTRL_WR(1, 1)      ; h0 = st_src[0]
    S_LDG_E_128         R36, R58, 20480, CTRL_WR(1, 1)      ; h1 = st_src[1]
    S_LDG_E_128         R40, R58, 40960, CTRL_WR(1, 2)      ; h2 = st_src[2]

.c3_hist_ok:
    ; Set out_ptr (R4:R5) and in_ptr (R6:R7) to [t0, ch0] (use R48 so R52:R53 live on bar 1 is untouched!)
    S_IMAD_I            R48, R2, 5120, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R48, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R48, 4, R6, CTRL_ALU(6)
    ; Preload first token h3 (t = t0) into R44..R47 (bar 4)!
    S_LDG_E_128         R44, R6, 0, CTRL_WR(4, 2)
    ; Wait w (bar 0) + h0..h2 (bar 1) = mask 3 before entering loop!
    S_MOV_I             R12, 1, CTRL_WAIT(3, 6)             ; const 1

    ; ========================================================================
    ; Pipelined Token Loop: t (R2) = t0 .. t_end (R14) - 1  (1..8 iterations)
    ; ========================================================================
.c3_lp:
    ; 1. First 3 taps: y = w0*h0 + w1*h1 + w2*h2 (overlaps h3 bar 4 load!)
    S_FMUL_R            R48, R16, R32, CTRL_ALU(1)
    S_FMUL_R            R49, R17, R33, CTRL_ALU(1)
    S_FMUL_R            R50, R18, R34, CTRL_ALU(1)
    S_FMUL_R            R51, R19, R35, CTRL_ALU(6)
    S_FFMA_R            R48, R20, R36, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R21, R37, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R22, R38, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R23, R39, R51, CTRL_ALU(6)
    S_FFMA_R            R48, R24, R40, R48, CTRL_ALU(1)
    S_FFMA_R            R49, R25, R41, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R26, R42, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R27, R43, R51, CTRL_ALU(6)

    ; 2. Wait h3 (bar 4 = mask 16 -> also frees in_ptr R6:R7!), tap 3: y += w3*h3
    S_FFMA_R            R48, R28, R44, R48, CTRL_WAIT(16, 1)
    S_FFMA_R            R49, R29, R45, R49, CTRL_ALU(1)
    S_FFMA_R            R50, R30, R46, R50, CTRL_ALU(1)
    S_FFMA_R            R51, R31, R47, R51, CTRL_ALU(1)

    ; Advance t (R2) and in_ptr (R6:R7); prefetch next token into R56..R59 (bar 4) if t < t_end!
    S_IADD3_I           R2,  R2,  1,     RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R12, 20480, R6, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R2, R14, CTRL_YLD(13)   ; P0 = has_next (warp-uniform!)
    S_LDG_E_128         R56, R6, 0, CTRL_WR(4, 1), PRED_P0

    ; Shift history window: h0=h1, h1=h2, h2=h3 (R44..R47 already waited!)
    S_MOV_R             R32, R36, CTRL_ALU(1)
    S_MOV_R             R33, R37, CTRL_ALU(1)
    S_MOV_R             R34, R38, CTRL_ALU(1)
    S_MOV_R             R35, R39, CTRL_ALU(1)
    S_MOV_R             R36, R40, CTRL_ALU(1)
    S_MOV_R             R37, R41, CTRL_ALU(1)
    S_MOV_R             R38, R42, CTRL_ALU(1)
    S_MOV_R             R39, R43, CTRL_ALU(1)
    S_MOV_R             R40, R44, CTRL_ALU(1)
    S_MOV_R             R41, R45, CTRL_ALU(1)
    S_MOV_R             R42, R46, CTRL_ALU(1)
    S_MOV_R             R43, R47, CTRL_ALU(1)

    ; 3. 4-wide SiLU: y = y / (1 + exp(-y)) (uses bars 0..3 ONLY, overlaps next_h3 bar 4!)
    S_FMUL_I            R52, R48, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R53, R49, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R54, R50, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R55, R51, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R52, R52, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R53, R53, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R54, R54, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R55, R55, CTRL_WR(3, 4)
    S_FADD_I            R52, R52, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R53, R53, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R54, R54, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R55, R55, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R52, R52, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R53, R53, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R54, R54, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R55, R55, CTRL_WR(3, 4)
    S_FMUL_R            R48, R48, R52, CTRL_WAIT(1, 1)
    S_FMUL_R            R49, R49, R53, CTRL_WAIT(2, 1)
    S_FMUL_R            R50, R50, R54, CTRL_WAIT(4, 1)
    S_FMUL_R            R51, R51, R55, CTRL_WAIT(8, 6)

    ; 4. Zero-divergence CTA-uniform L2-norm for Q (h<8) & K (8<=h<16) (0 SMEM, 0 BAR!)
    S_BRA               .c3_store, PRED_NP4, CTRL_ALU(5)
    S_FMUL_R            R52, R48, R48, CTRL_ALU(6)
    S_FFMA_R            R52, R49, R49, R52, CTRL_ALU(6)
    S_FFMA_R            R52, R50, R50, R52, CTRL_ALU(6)
    S_FFMA_R            R52, R51, R51, R52, CTRL_ALU(6)
    WARP_SUM_F32        R52, R53
    S_FADD_I            R52, R52, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R52, R52, CTRL_WR(0, 4)
    S_FMUL_R            R52, R52, R11, CTRL_WAIT(1, 6)      ; rsqrt(sum+eps) * scale
    S_FMUL_R            R48, R48, R52, CTRL_ALU(1)
    S_FMUL_R            R49, R49, R52, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R52, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R52, CTRL_ALU(6)

.c3_store:
    ; 5. Store bit-exact FP32 output via 128-bit STG.E.128!
    S_STG_E_128         R4, 0, R48, CTRL_RD(5, 2)
    S_BRA               .c3_exit_lp, PRED_NP0, CTRL_ALU(5)

    ; Advance out_ptr (wait STG bar 5 = mask 32) & move prefetched next_h3 (wait bar 4 = mask 16) -> R44..47
    S_IMAD_WIDE_U32_I   R4,  R12, 20480, R4, CTRL_WAIT(32, 1)
    S_MOV_R             R44, R56, CTRL_WAIT(16, 1)
    S_MOV_R             R45, R57, CTRL_ALU(1)
    S_MOV_R             R46, R58, CTRL_ALU(1)
    S_MOV_R             R47, R59, CTRL_ALU(2)
    S_BRA               .c3_lp, PRED_PT, CTRL_ALU(5)

.c3_exit_lp:
    ; 6. Race-free double-buffered conv_st save: ONLY the unique warp with t_end == B (P5)
    ;    writes its final shifted (h0, h1, h2) into conv_st_dst (disjoint from conv_st_src!).
    ;    Works identically for ANY B >= 1 (B=1, 2, 3, 5, 70, 512)!
    S_BRA               .c3_done, PRED_NP5, CTRL_ALU(5)
    S_STG_E_128         R8, 0,     R32, CTRL_RD(5, 1)
    S_STG_E_128         R8, 20480, R36, CTRL_RD(5, 1)
    S_STG_E_128         R8, 40960, R40, CTRL_RD(5, 2)

.c3_done:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3b. C6 High-Occupancy Variant: k_nvlink_ar_f16_res_rmsnorm_f16_v2_640
;     Exact same cbuf0 ABI as k_nvlink_ar_f16_res_rmsnorm_f16_v2!
;     grid = (B, 1, 1), block = 640 (20 warps, 8 elems/thread exact: 640*8=5120!)
;     regs = 48 (max GP=R43 <= R45 -> 2 CTAs/SM = 40 warps/SM = 62.5% occupancy!), smem = 0x400
; ============================================================================
align 256
k_nvlink_ar_f16_res_rmsnorm_f16_v2_640:
    S_S2R               R38, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..639)
    S_S2R               R39, SR_CTAID_X, CTRL_WR(1, 1)      ; b   (0..B-1)

    S_MOV_C0            R32, 0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R33, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x170, CTRL_ALU(1)             ; self_part_va (f16)
    S_MOV_C0            R35, 0x174, CTRL_ALU(1)
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)             ; peer_part_va (f16)
    S_MOV_C0            R37, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)

    S_LDG_E_64          R18, R16, 16, CTRL_WR(2, 2)         ; R18=B, R19=call_seq (bar 2)
    S_NOP               CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P0, R39, R18, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; 0. CTA 0 tid 0: fire posted NVLink signal to PEER's local sync flag IMMEDIATELY!
    S_IADD3_R           R20, R38, R39, RZ, CTRL_ALU(6)      ; tid + ctaid.x == 0 iff (cta==0 && tid==0)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(13)
    S_BRA               .ar640_pref, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R20, 0x1a8, CTRL_ALU(1)             ; ar_slot_id
    S_MOV_C0            R24, 0x198, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R25, 0x19c, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 128, R20, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R24, R21, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 inside branch!

.ar640_pref:
    S_WARPSYNC_ALL      CTRL_ALU(6)                         ; reconverge CTA 0 warp 0 cleanly!

    ; elem_off (R42) = b*5120 + tid*8
    S_IMAD_I            R20, R39, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R42, R38, 8, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 4, R32, CTRL_ALU(1)       ; x_ptr (f32)
    S_IMAD_WIDE_U32_I   R34, R42, 2, R34, CTRL_ALU(1)       ; self_ptr (f16)
    S_IMAD_WIDE_U32_I   R36, R42, 2, R36, CTRL_ALU(6)       ; peer_ptr (f16)

    ; 1. Issue ALL local HBM2 loads BEFORE barrier spin (hides cross-GPU skew!)
    S_LDG_E_128         R0, R32, 0,  CTRL_WR(2, 1)          ; X[0..3] (bar 2)
    S_LDG_E_128         R4, R32, 16, CTRL_WR(2, 1)          ; X[4..7] (bar 2)
    S_LDG_E_128         R8, R34, 0,  CTRL_WR(3, 1)          ; self_part[0..7] f16 (bar 3)

    ; 2. Fused Barrier Spin: ONLY tid==0 polls LOCAL my_flag_va!
    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_BRA               .ar640_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R20, 0x1a8, CTRL_ALU(1)             ; ar_slot_id
    S_MOV_C0            R22, 0x190, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R23, 0x194, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 128, R20, CTRL_ALU(6)     ; expected_step

.ar640_spin:
    S_LDG_E_STRONG_SYS  R26, R22, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R26, R21, CTRL_WAIT_YLD(1, 13)
    S_BRA               .ar640_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .ar640_spin, PRED_PT, CTRL_ALU(5)

.ar640_bar:
    ; Reconverge warp 0 BEFORE BAR.SYNC under Volta ITS (prevents divergent BAR.SYNC race!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; 3. Issue peer_part FP16 load (bar 0) + preload norm_w pointers!
    S_AR_PEER_LDG128    R12, R36, 0, CTRL_WR(0, 2)          ; peer_part[0..7] f16 (bar 0)

    ; Wait peer(0) + X(2) + self(3) = mask 13 -> unpack 16x HADD2.F32 (>=10c gap!)
    S_F16_TO_F32_H0     R16, R8,  CTRL_WAIT(13, 1)
    S_F16_TO_F32_H1     R17, R8,  CTRL_ALU(1)
    S_F16_TO_F32_H0     R18, R9,  CTRL_ALU(1)
    S_F16_TO_F32_H1     R19, R9,  CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R10, CTRL_ALU(1)
    S_F16_TO_F32_H1     R21, R10, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R11, CTRL_ALU(1)
    S_F16_TO_F32_H0     R24, R12, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R12, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R13, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R13, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R14, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R14, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R15, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R15, CTRL_ALU(9)

    ; Exact FP32 sum: x_new = x + (self + peer)
    S_FADD_R            R16, R16, R24, CTRL_ALU(1)
    S_FADD_R            R17, R17, R25, CTRL_ALU(1)
    S_FADD_R            R18, R18, R26, CTRL_ALU(1)
    S_FADD_R            R19, R19, R27, CTRL_ALU(1)
    S_FADD_R            R20, R20, R28, CTRL_ALU(1)
    S_FADD_R            R21, R21, R29, CTRL_ALU(1)
    S_FADD_R            R22, R22, R30, CTRL_ALU(1)
    S_FADD_R            R23, R23, R31, CTRL_ALU(6)

    S_FADD_R            R0, R0, R16, CTRL_ALU(1)
    S_FADD_R            R1, R1, R17, CTRL_ALU(1)
    S_FADD_R            R2, R2, R18, CTRL_ALU(1)
    S_FADD_R            R3, R3, R19, CTRL_ALU(1)
    S_FADD_R            R4, R4, R20, CTRL_ALU(1)
    S_FADD_R            R5, R5, R21, CTRL_ALU(1)
    S_FADD_R            R6, R6, R22, CTRL_ALU(1)
    S_FADD_R            R7, R7, R23, CTRL_ALU(6)

    S_STG_E_128         R32, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R32, 16, R4, CTRL_RD(5, 1)

    ; 2-accumulator sum_sq (R40, R41)
    S_FMUL_R            R40, R0, R0, CTRL_ALU(1)
    S_FMUL_R            R41, R1, R1, CTRL_ALU(6)
    S_FFMA_R            R40, R2, R2, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R3, R3, R41, CTRL_ALU(6)
    S_FFMA_R            R40, R4, R4, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R5, R5, R41, CTRL_ALU(6)
    S_FFMA_R            R40, R6, R6, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R7, R7, R41, CTRL_ALU(6)
    S_FADD_R            R40, R40, R41, CTRL_ALU(6)

    ; 20-Warp CTA Sum Reduction -> SMEM[0..76] (80 bytes << 0x400!)
    WARP_SUM_F32        R40, R16
    S_SHF_R_U32_I       R43, R38, 5, CTRL_ALU(1)            ; warp_id (0..19)
    S_LOP3_I            R17, R38, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHL_I             R43, R43, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R17, 0, CTRL_YLD(13)
    S_STS               R43, 0, R40, CTRL_RD(5, 2), PRED_P1

    ; Preload norm_w_va (R34:R35) before BAR.SYNC; wait bar 5 BEFORE reusing R32:R33 (X STG addr!)
    S_MOV_C0            R34, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R35, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R38, 32, R34, CTRL_ALU(1)      ; w_ptr = norm_w_va + tid*32
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X STGs + STS bar 5!

    S_MOV_C0            R32, 0x160, CTRL_ALU(1)             ; out_f16_va (safe after bar 5!)
    S_MOV_C0            R33, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 2, R32, CTRL_ALU(1)       ; out_ptr = out_f16_va + elem_off*2

    ; Load all 20 warp sums (SMEM[0..76], bar 0) + 8 norm_w floats (R8..R15, bar 4) in parallel!
    S_LDG_E_128         R8,  R34, 0,  CTRL_WR(4, 1)
    S_LDG_E_128         R12, R34, 16, CTRL_WR(4, 1)
    S_LDS_128           R16, RZ, 0,   CTRL_WR(0, 1)         ; warps 0..3
    S_LDS_128           R20, RZ, 16,  CTRL_WR(0, 1)         ; warps 4..7
    S_LDS_128           R24, RZ, 32,  CTRL_WR(0, 1)         ; warps 8..11
    S_LDS_128           R28, RZ, 48,  CTRL_WR(0, 1)         ; warps 12..15
    S_LDS_128           R36, RZ, 64,  CTRL_WR(0, 2)         ; warps 16..19 (R36..R39 now free!)

    ; Binary tree reduction of 20 floats -> R40
    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_ALU(1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(1)
    S_FADD_R            R36, R36, R37, CTRL_ALU(1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)

    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(1)
    S_FADD_R            R24, R24, R26, CTRL_ALU(1)
    S_FADD_R            R28, R28, R30, CTRL_ALU(1)
    S_FADD_R            R36, R36, R38, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_ALU(1)
    S_FADD_R            R24, R24, R28, CTRL_ALU(6)
    S_FADD_R            R16, R16, R24, CTRL_ALU(6)
    S_FADD_R            R40, R16, R36, CTRL_ALU(6)

    S_FMUL_I            R40, R40, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R40, R40, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R40, R40, CTRL_WR(0, 4)   ; rms_scale (bar 0)

    ; Pass 2: Scale x[0..7] * rms_scale * w[0..7] -> 1x STG.E.128 to out_f16!
    S_FMUL_R            R0, R0, R40, CTRL_WAIT(1, 1)        ; wait rms_scale bar 0
    S_FMUL_R            R1, R1, R40, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R40, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R40, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R40, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R40, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R40, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R40, CTRL_ALU(6)

    S_FMUL_R            R0, R0, R8,  CTRL_WAIT(16, 1)       ; wait norm_w bar 4
    S_FMUL_R            R1, R1, R9,  CTRL_ALU(1)
    S_FMUL_R            R2, R2, R10, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R11, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R12, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R13, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R14, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R15, CTRL_ALU(6)

    DQ_PACK4_F16        R0, R1, R2, R3, R16, R17
    DQ_PACK4_F16        R4, R5, R6, R7, R18, R19
    S_STG_E_128         R32, 0, R16, CTRL_RD(5, 2)

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3c. C6 Layer-63 Final AR: k_nvlink_allreduce_batch_add_v2
;     Fused Barrier-in-AR for Layer 63 AR #2 (FP32 partials -> X += self + peer).
;     Eliminates the 128th k_nvlink_barrier_only QMD & keeps call_seq monotonic!
;     grid = (64, 1, 1), block = 256, regs = 40 (max GP=R35 <= R37), smem = 0x400
;
;     c0[0x160] u64 x_va          ([B, dim] f32, updated in-place)
;     c0[0x168] u64 self_part_va  ([B, dim] f32)
;     c0[0x170] u64 peer_part_va  ([B, dim] f32, remote GPU via NVLink 2.0)
;     c0[0x178] u64 state_va      ([+16] = u32 B, [+20] = u32 monotonic call_seq)
;     c0[0x180] u32 dim           (5120)
;     c0[0x188] u64 my_flag_va    (local G_PEER_VA + PEER_SYNC_OFF)
;     c0[0x190] u64 peer_flag_va  (remote peer.G_PEER_VA + PEER_SYNC_OFF)
;     c0[0x198] u32 ar_slot_id    (128; expected_step = call_seq*128 + ar_slot_id)
; ============================================================================
align 256
k_nvlink_allreduce_batch_add_v2:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; cta (0..63)

    S_MOV_C0            R2,  0x160, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)             ; self_part_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; peer_part_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R30, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(6)             ; dim (5120)

    S_LDG_E_64          R28, R30, 16, CTRL_WR(2, 2)         ; R28=B, R29=call_seq (bar 2)
    S_IMAD_I            R9,  R1, 256, R0, CTRL_WAIT(3, 6)   ; cta*256 + tid
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)             ; i = (cta*256 + tid)*4
    S_IMAD_R            R8,  R28, R8, RZ, CTRL_WAIT(4, 6)   ; total = B * dim

    ; 0. CTA 0 tid 0: fire posted NVLink signal to PEER's local sync flag IMMEDIATELY!
    S_IADD3_R           R30, R0, R1, RZ, CTRL_ALU(6)        ; tid + cta == 0 iff (cta==0 && tid==0)
    S_ISETP_U32_I       CMP_NE, P0, R30, 0, CTRL_YLD(13)
    S_BRA               .arb2_pref, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R30, 0x198, CTRL_ALU(1)             ; ar_slot_id (128)
    S_MOV_C0            R34, 0x190, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R35, 0x194, CTRL_ALU(6)
    S_IMAD_I            R31, R29, 128, R30, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R34, R31, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 inside branch!

.arb2_pref:
    S_WARPSYNC_ALL      CTRL_ALU(6)                         ; reconverge CTA 0 warp 0 cleanly!

    ; Precompute iter-0 pointers (R10:11=x, R12:13=self, R14:15=peer) & prefetch local X + self BEFORE barrier!
    S_ISETP_U32_R       CMP_LT, P2, R9, R8, CTRL_ALU(1)     ; P2 = (i < total) for iter 0
    S_IMAD_WIDE_U32_I   R10, R9, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R9, 4, R6, CTRL_ALU(10)        ; >=13c P2 predicate RAW margin before @P2 LDG!
    S_LDG_E_128         R16, R10, 0, CTRL_WR(3, 1), PRED_P2 ; prefetch iter-0 X (bar 3)
    S_LDG_E_128         R20, R12, 0, CTRL_WR(4, 1), PRED_P2 ; prefetch iter-0 self (bar 4)

    ; Fused Barrier Spin: ONLY tid==0 polls LOCAL my_flag_va!
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .arb2_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R30, 0x198, CTRL_ALU(1)             ; ar_slot_id (128)
    S_MOV_C0            R32, 0x188, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R33, 0x18c, CTRL_ALU(6)
    S_IMAD_I            R31, R29, 128, R30, CTRL_ALU(6)     ; expected_step

.arb2_spin:
    S_LDG_E_STRONG_SYS  R28, R32, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R28, R31, CTRL_WAIT_YLD(1, 13)
    S_BRA               .arb2_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .arb2_spin, PRED_PT, CTRL_ALU(5)

.arb2_bar:
    ; Reconverge warp 0 BEFORE BAR.SYNC under Volta ITS (prevents divergent BAR.SYNC race!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Finish iter 0 (uses already-prefetched X in R16..19 [bar 3] & self in R20..23 [bar 4]!)
    S_BRA               .arb2_done, PRED_NP2, CTRL_ALU(5)
    S_AR_PEER_LDG128    R24, R14, 0, CTRL_WR(2, 4)          ; iter-0 peer (bar 2)

    S_FADD_R            R20, R20, R24, CTRL_WAIT(20, 1)     ; wait peer(2) + self(4) = mask 20
    S_FADD_R            R21, R21, R25, CTRL_ALU(1)
    S_FADD_R            R22, R22, R26, CTRL_ALU(1)
    S_FADD_R            R23, R23, R27, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_WAIT(8, 1)      ; wait X(3) = mask 8
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    S_STG_E_128         R10, 0, R16, CTRL_RD(5, 2)
    S_IADD3_I           R9, R9, 65536, RZ, CTRL_ALU(6)

    ; Remaining grid-stride iterations (i = i0 + 65536, ...)
.arb2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_BRA               .arb2_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R10, R9, 4, R2, CTRL_WAIT(32, 1)    ; wait prev STG bar 5
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R9, 4, R6, CTRL_ALU(6)

    S_LDG_E_128         R16, R10, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R12, 0, CTRL_WR(1, 1)
    S_AR_PEER_LDG128    R24, R14, 0, CTRL_WR(2, 4)

    S_FADD_R            R20, R20, R24, CTRL_WAIT(6, 1)      ; wait self(1) + peer(2)
    S_FADD_R            R21, R21, R25, CTRL_ALU(1)
    S_FADD_R            R22, R22, R26, CTRL_ALU(1)
    S_FADD_R            R23, R23, R27, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_WAIT(1, 1)      ; wait X(0)
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    S_STG_E_128         R10, 0, R16, CTRL_RD(5, 2)
    S_IADD3_I           R9, R9, 65536, RZ, CTRL_ALU(6)
    S_BRA               .arb2_lp, PRED_PT, CTRL_ALU(5)

.arb2_done:
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

