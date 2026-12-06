; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_q28_loop_adapter_sm70.asm - PR #5 (Q28) Adaptive-Depth
;   Looped-Qwen3.8-27B Pure Volta SM70 SASS Kernel Suite.
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100: Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; Eleven Standalone, Co-Include-Safe Volta SM70 SASS Kernels (strictly <= 64
; regs, 0 SMEM bank conflicts, T=1 bit-exact bypass):
;   [Baseline FP32 Kernels K1..K6 + Tier-0 80-SM Cooperative FP16 K1_v2..K3_v2
;    + Tier-1 TreeWY GDN Verify K10 + Tier-1 1-Warp Ballot Compact K11]
;   1. k_loop_workspace_entry_sm70
;      - grid=(B, 1, 1), block=512 (16w), regs=64 (MaxR<=R59), smem=0xA400
;      - FP32 RMSNorm(a; wa, 1e-5), RMSNorm(s; ws, 1e-5), RMS-matched s_hat (1e-6),
;        low-rank B_e(A_e[s_norm; a_norm]) (D<=5120, rank<=128, B=1..8),
;        v3.1 + v4/v4.1 delta_rms_match (flags&4: rms_match(Delta, a, 1e-6) +
;        tanh(gm)), pre-folded gate fast path (flags&8), clamped base+pass+rem.
;   2. k_loop_layer_mixer_sm70
;      - grid=(B, 1, 1), block=512 (16w), regs=64 (MaxR<=R59), smem=0x5400
;      - FP32 x_out = x + dk_eff*x + g_eff*Delta_eff (m_va = prev-pass exit s_{p-1},
;        RMSNorm eps=1e-5, v4/v4.1 flags&4: rms_match(Delta, x, 1e-6) + tanh(dk/g),
;        pre-folded gate fast path flags&8, D<=5120, rank<=128, B=1..8).
;   3. k_loop_lora_shared_a_add_sm70
;      - grid=(B, 1, 1), block=512 (16w), regs=64 (MaxR<=R59), smem=0x1200
;      - Fused shared-A rank-16 LoraGroup (up to 4 targets per launch!):
;        u = x @ A_cat^T (tiled 1024-elem SMEM -> arbitrary Cin),
;        y_g += (alpha/16) * B_g * diag(1 + pd_g[p'] + rd_g[r']) * u_g
;        accumulating into FP32 or FP16 y_g (unified 1-based default polarity
;        with K1/K2, exact rem_idx in 0-based mode, row/col TP=2, core + coda).
;   4. k_loop_cd_hidden_sm70
;      - grid=(B, 1, 1), block=256 (8w), regs=48 (MaxR<=R45), smem=0x100
;      - Zero-parameter LoopCD-Hidden (ref="first" or "prev", T>=2):
;        raw = m_T + omega*(m_T - m_ref), RMS-matched to m_T with eps=1e-6,
;        optional outlier-channel guard (flags&1, thresh=8.0f), omega=0 identity.
;   5. k_loop_gdn_chase_decay_sm70
;      - grid=(n_vheads*4, n_skip, n_layers), block=256 (8w), regs=48 (MaxR<=R45),
;        smem=0x0
;      - CHASE decay-only virtual GDN state bridge S^{(l,p)} *= prod(alpha_t)
;        PLUS optional Pass-0 4-tap conv1d ring-buffer mirror into skipped passes.
;   6. k_loop_echolock_riccati_sm70
;      - grid=(B, 1, 1), block=256 (8w), regs=64 (MaxR<=R59), smem=0x200
;      - Zero-logit-pass EchoLock halting metrics (sr_clean, exit_cos, rho_hat)
;        + optional Riccati contraction damper (rho_guard <= 0.58 on p >= 3).
; ============================================================================

; Guarded shared constants (100% standalone AND co-include safe)
%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6             0x358637bd      ; 1e-6f
%endif
%ifndef LOP3_AND
%define LOP3_AND                0xc0
%endif
%ifndef LOP3_OR
%define LOP3_OR                 0xfc
%endif
%ifndef LOP3_XOR
%define LOP3_XOR                0x3c
%endif

; Q28-local constants (100% Q28_-prefixed -> zero macro/constant collisions)
%define Q28_F32_EPS_1E5         0x3727c5ac      ;  1e-5f (RMSNorm eps)
%define Q28_F32_EIGHT           0x41000000      ;  8.0f (default outlier guard)
%define Q28_F32_RHO_DEF         0x3f147ae1      ;  0.58f (default Riccati rho)
%define Q28_F32_INF             0x7f800000      ;  +inf (disable outlier mask)
%define Q28_F32_NEG_HALF        0xbf000000      ; -0.5f
%define Q28_F32_NEG_ONE         0xbf800000      ; -1.0f
%define Q28_F32_1P5             0x3fc00000      ;  1.5f
%define Q28_F32_TWO             0x40000000      ;  2.0f
%define Q28_F32_NEG_2_LOG2E     0xc038aa3b      ; -2.0 / ln(2) = -2.88539004f
%define Q28_F32_LOG2E           0x3fb8aa3b      ;  1.0 / ln(2) =  1.44269502f
%define Q28_F32_NEG_80          0xc2a00000      ; -80.0f
%define Q28_F32_TANH_THRESH     0x3d800000      ;  0.0625f
%define Q28_F32_NEG_1_3         0xbeaaaaab      ; -1.0 / 3.0
%define Q28_F32_TWO_15          0x3e088889      ;  2.0 / 15.0
%define Q28_F32_1E_12           0x2b8cbccc      ;  1e-12f
%define Q28_F32_1E_36           0x03b8cbcd      ; ~1.08e-36f (safe RSQ floor)
%define Q28_F32_MAGIC_U32       0x4b400000      ; 2^23 + 2^22
%define Q28_F32_NEG_MAGIC_U32   0xcb400000      ; -(2^23 + 2^22)
%define Q28_F32_NEG_126         0xc2fc0000      ; -126.0f
%define Q28_F32_NEG_104         0xc2d00000      ; -104.0f (exp(-104) == 0.0f in FP32)
%define Q28_F32_NEG_150         0xc3160000      ; -150.0f (MUFU.EX2(-150) == 0.0f)
%define Q28_F32_LOG2E_LO        0x32a57060      ; log2(e) - f32(log2(e)) = 1.925963034e-8f (Cody-Waite!)
%define Q28_F32_LN2             0x3f317218      ; ln(2) = 0.69314718f
%define Q28_F32_SR_HALT_DEF     0x3e800000      ;  0.25f (EchoLock default)
%define Q28_F32_COS_HALT_DEF    0x3f59999a      ;  0.85f (EchoLock default)

%macro Q28_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

global k_loop_workspace_entry_sm70
global k_loop_layer_mixer_sm70
global k_loop_lora_shared_a_add_sm70
global k_loop_cd_hidden_sm70
global k_loop_gdn_chase_decay_sm70
global k_loop_echolock_riccati_sm70
global k_loop_treewy_gdn_verify_sm70
global k_loop_workspace_entry_v2_sm70
global k_loop_layer_mixer_v2_sm70
global k_loop_lora_shared_a_add_v2_sm70
global k_loop_ballot_compact_sm70

; ============================================================================
; SHARED Q28 VOLTA SM70 COHERENCY, BARRIER & MATH MACROS (isa.py-verified!)
; ============================================================================

; GPU-scope memory fence (MEMBAR.ALL.GPU - isa.py:251)
%macro Q28_MEMBAR_ALL_GPU 1-2 PRED_PT
    dq (0x0992 | (((%2) & 15) << 12))
    dq (0x000000000000a000 | (%1))
%endmacro

; GPU-scope atomic u32 add (ATOMG.E.ADD.STRONG.GPU PT, Rd, [Ra], Rb - isa.py:250)
%macro Q28_ATOMG_ADD_GPU 4-5 PRED_PT
    dq (0x03a8 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000001f41ff | (%4))
%endmacro

; GPU-scope strong 32-bit store (STG.E.STRONG.GPU [Ra+off], Rb - isa.py:253)
%macro Q28_STG_E_STRONG_GPU 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000114900 | (%4))
%endmacro

; GPU-scope strong 32-bit load (LDG.E.STRONG.GPU Rd, [Ra+off] - L1-bypassing L2-coherent!)
%macro Q28_LDG_E_STRONG_GPU 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f4900 | (%4))
%endmacro

; GPU-scope strong 128-bit load (LDG.E.128.STRONG.GPU Rd4, [Ra+off] - isa.py:252)
%macro Q28_LDG_E_128_STRONG_GPU 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f4d00 | (%4))
%endmacro

; L2 Sense-Reversing Atomic Grid Barrier (deadlock-free on <= 80 GV100 SMs!)
;   Args: %1=bar_ptr_even, %2=n_ctas_reg, %3=epoch_reg (updated +1 in-place),
;         %4=tid_reg, %5=tmp4_aligned (R(4k)..R(4k+3)), %6=unique label suffix
;   Clobbers: %5..%5+3, P0, P1, bars 0, 4. All bars must be drained before entry!
%macro Q28_GRID_BARRIER 6
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           (%5+3), %3, 1, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, %4, 0, CTRL_YLD(12)
    S_BRA               .q28_gb_wait_%6, PRED_NP0, CTRL_ALU(5)
    S_MOV_I             (%5+2), 1, CTRL_ALU(6)
    Q28_ATOMG_ADD_GPU   (%5+0), %1, (%5+2), CTRL_WR(0, 4)
    S_IADD3_I           (%5+0), (%5+0), 1, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_EQ, P1, (%5+0), %2, CTRL_YLD(13)
    S_BRA               .q28_gb_spin_%6, PRED_NP1, CTRL_ALU(5)
    Q28_STG_E_STRONG_GPU %1, 0, RZ, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    Q28_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    Q28_STG_E_STRONG_GPU %1, 4, (%5+3), CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    Q28_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_BRA               .q28_gb_wait_%6, PRED_PT, CTRL_ALU(5)
.q28_gb_spin_%6:
    Q28_LDG_E_128_STRONG_GPU %5, %1, 0, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_EQ, P1, (%5+1), %3, CTRL_WAIT_YLD(1, 13)
    S_BRA               .q28_gb_spin_%6, PRED_P1, CTRL_ALU(5)
.q28_gb_wait_%6:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_CCTL_IVALL        CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           %3, %3, 1, RZ, CTRL_ALU(6)
%endmacro

; Exact unsigned floor division q = floor(num / den) for 0 <= num < 2^22, 1 <= den <= 4096
;   Args: %1=q_dst, %2=num, %3=den, %4=t0, %5=t1, %6=t2 (distinct from %1,%2,%3)
;   Uses P4, bars 0, 1 (both waited internally).
%macro Q28_FLOOR_DIV_U32 6
    S_IADD3_I           %4, %2, Q28_F32_MAGIC_U32, RZ, CTRL_ALU(6)
    S_FADD_I            %4, %4, Q28_F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_IADD3_I           %5, %3, Q28_F32_MAGIC_U32, RZ, CTRL_ALU(6)
    S_FADD_I            %5, %5, Q28_F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %5, %5, CTRL_WR(0, 4)
    S_FMUL_R            %4, %4, %5, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        %1, %4, CTRL_WR(1, 4)
    S_IMAD_R            %6, %1, %3, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GT, P4, %6, %2, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P4
    S_IADD3_I           %4, %1, 1,  RZ, CTRL_ALU(6)
    S_IMAD_R            %6, %4, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, %6, %2, CTRL_YLD(13)
    S_SEL_R             %1, %4, %1, P4, CTRL_ALU(6)
%endmacro

; ============================================================================
; SHARED Q28 HELPER MACROS (100% Q28_-prefixed, 0 bank conflicts, 0 bank notes)
; ============================================================================

; Standard 5-shuffle warp-wide FP32 butterfly sum (result in %1, scratch %2, bar 0)
; Caller ensures %1 is >= 6c ready before entry.
%macro Q28_WARP_SUM_F32 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

; Bit-exact 6-shuffle 4-row warp butterfly reduction (warp_sum4)
;   Args: %1=v0, %2=v1, %3=v2, %4=v3, %5=lane, %6=s0, %7=s1, %8=t0, %9=t1
;   Result in %1: lanes 0..7=sum(v0), 8..15=sum(v1), 16..23=sum(v2), 24..31=sum(v3).
;   Clobbers %1, %2, %6, %7, %8, %9, P4, P5, bars 0..1.
%macro Q28_WARP_SUM4_F32 9
    S_LOP3_I            %6, %5, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %7, %5, 8,  LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P4, %6, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, %7, 0, CTRL_YLD(12)
    S_FSEL_R            %6, %1, %3, P4, CTRL_ALU(1)
    S_FSEL_R            %7, %2, %4, P4, CTRL_ALU(1)
    S_FSEL_R            %1, %3, %1, P4, CTRL_ALU(1)
    S_FSEL_R            %2, %4, %2, P4, CTRL_ALU(6)
    S_SHFL_BFLY         %8, %6, 16, CTRL_WR(0, 1)
    S_SHFL_BFLY         %9, %7, 16, CTRL_WR(1, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 1)
    S_FADD_R            %2, %2, %9, CTRL_WAIT(2, 6)
    S_FSEL_R            %6, %1, %2, P5, CTRL_ALU(1)
    S_FSEL_R            %1, %2, %1, P5, CTRL_ALU(6)
    S_SHFL_BFLY         %8, %6, 8,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 4,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 2,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %8, %1, 1,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %8, CTRL_WAIT(1, 6)
%endmacro

; Full 24-bit IEEE 1/sqrt(x) via MUFU.RSQ + 1 Newton-Raphson step (<1e-7 err)
;   Args: %1=dst, %2=x (not aliased to %1,%3,%4), %3=t0, %4=t1
;   Uses bar 2 (waited internally). Zero 3-source bank notes.
%macro Q28_RSQRT_NR 4
    S_MUFU              MUFU_RSQ, %1, %2, CTRL_WR(2, 4)
    S_FMUL_I            %3, %2, Q28_F32_NEG_HALF, CTRL_WAIT(4, 6)
    S_FMUL_R            %4, %1, %1, CTRL_ALU(6)
    S_FMUL_R            %4, %3, %4, CTRL_ALU(6)
    S_FADD_I            %4, %4, Q28_F32_1P5, CTRL_ALU(6)
    S_FMUL_R            %1, %1, %4, CTRL_ALU(6)
%endmacro

; Full 24-bit IEEE 1/x via MUFU.RCP + 1 Newton-Raphson step (<1e-7 err)
;   Args: %1=dst, %2=x (not aliased to %1,%3), %3=t0
;   Uses bar 2 (waited internally). Zero 3-source bank notes.
%macro Q28_RCP_NR 3
    S_MUFU              MUFU_RCP, %1, %2, CTRL_WR(2, 6)
    S_FMUL_R            %3, %2, %1, CTRL_WAIT(4, 6)
    S_FMUL_I            %3, %3, Q28_F32_NEG_ONE, CTRL_ALU(6)
    S_FADD_I            %3, %3, Q28_F32_TWO, CTRL_ALU(6)
    S_FMUL_R            %1, %1, %3, CTRL_ALU(6)
%endmacro

; Exact IEEE-safe tanh(x) on Volta SM70 (max abs err <= 1.2e-7 across all FP32!)
;   Args: %1=dst, %2=x (must not alias %3..%8), %3=a, %4=sbit, %5=t_exp,
;         %6=t_even, %7=t_odd, %8=t_even2
;   Uses P5, bars 2 & 3 (both waited internally). Zero 3-source bank notes when
;   %6/%8 are even and %7 is odd (or mixed parity).
%macro Q28_TANH_F32 8
    S_MOV_I             %6, Q28_F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             %7, Q28_F32_TANH_THRESH, CTRL_ALU(1)
    S_LOP3_I            %3, %2, 0x7fffffff, LOP3_AND, CTRL_ALU(1)   ; a = |x|
    S_LOP3_I            %4, %2, 0x80000000, LOP3_AND, CTRL_ALU(6)   ; sign bit (a ready 6c)
    S_FMUL_I            %5, %3, Q28_F32_NEG_2_LOG2E, CTRL_ALU(1)    ; -2*a/ln2
    S_FSETP_R           CMP_LT, P5, %3, %7, CTRL_ALU(1)             ; P5 = (a < 0.0625)
    S_FMIN_R            %8, %3, %7, CTRL_ALU(4)                     ; a_s = min(a, 0.0625)
    S_FMAX_R            %5, %5, %6, CTRL_ALU(6)                     ; clamp >= -80.0f
    S_FMUL_R            %6, %8, %8, CTRL_ALU(6)                     ; a_s^2
    S_MUFU              MUFU_EX2, %5, %5, CTRL_WR(2, 1)             ; e = exp(-2a) (bar 2)
    S_FMUL_R            %7, %8, %6, CTRL_ALU(1)                     ; a_s^3
    S_FMUL_I            %6, %6, Q28_F32_TWO_15, CTRL_ALU(6)         ; (2/15)*a_s^2
    S_FADD_I            %6, %6, Q28_F32_NEG_1_3, CTRL_ALU(6)        ; poly = (2/15)*a_s^2 - 1/3
    S_FFMA_R            %7, %7, %6, %8, CTRL_ALU(6)                 ; y_small = a_s^3*poly + a_s
    S_FADD_I            %6, %5, F32_ONE, CTRL_WAIT(4, 1)            ; 1 + e (wait bar 2)
    S_MOV_I             %8, F32_ONE, CTRL_ALU(6)                    ; 1.0f
    S_FSUB_R            %5, %8, %5, CTRL_ALU(1)                     ; 1 - e
    S_MUFU              MUFU_RCP, %6, %6, CTRL_WR(3, 6)             ; 1/(1+e) (bar 3)
    S_FMUL_R            %5, %5, %6, CTRL_WAIT(8, 6)                 ; y_exp (wait bar 3)
    S_FSEL_R            %1, %7, %5, P5, CTRL_ALU(6)                 ; y_abs
    S_LOP3_R            %1, %1, %4, LOP3_OR, CTRL_ALU(6)            ; restore sign
%endmacro


; ============================================================================
; KERNEL 1: k_loop_workspace_entry_sm70
;   grid=(B, 1, 1), block=512 (16w), regs=64 (MaxR<=R59), smem=0xA400 (41 KiB)
;   SMEM layout (0 bank conflicts, 0 extra SMEM for v4/v4.1 delta_rms_match!):
;     0x0000..0x4FFF : s_norm[5120] f32 (20 KiB, kept across Phase A & Phase B)
;     0x5000..0x9FFF : a_norm[5120] f32 in Phase A; reused for full Delta[5120]
;                      in Phase B1/B2!
;     0xA000..0xA1FF : z[128] f32 (512 B)
;     0xA200..0xA2BF : warp reductions [3 x 16] f32 (192 B)
;     0xA2C0..0xA2C3 : a_rms_1e6 f32 (4 B, for v4/v4.1 delta_rms_match)
;
;   cbuf0 ABI:
;     0x160 u64 x_out_va        [B, D] FP32 output (may alias a_va)
;     0x168 u64 a_va            [B, D] FP32 anchor a
;     0x170 u64 s_va            [B, D] FP32 prev pass exit s
;     0x178 u64 wa_va           [D] FP32 norm_a.weight
;     0x180 u64 ws_va           [D] FP32 norm_s.weight
;     0x188 u64 entry_a_va      [rank, 2*D] FP32 entry_a ([s_norm; a_norm])
;     0x190 u64 entry_b_va      [D, rank] FP32 entry_b
;     0x198 u64 gs_base_va      [D] (or [1]) FP32 g_state_base (or pre-folded gs_eff)
;     0x1a0 u64 gs_pass_va      Optional [T_max-1, D] FP32 (0 -> skip)
;     0x1a8 u64 gs_rem_va       Optional [T_max-1, D] FP32 (0 -> skip)
;     0x1b0 u64 gm_base_va      [D] (or [1]) FP32 g_mix_base (or pre-folded gm_eff)
;     0x1b8 u64 gm_pass_va      Optional [T_max-1, D] FP32 (0 -> skip)
;     0x1c0 u64 gm_rem_va       Optional [T_max-1, D] FP32 (0 -> skip)
;     0x1c8 u64 state_va        Optional ACT_STATE_OFF (!=0 reads B=[+16])
;     0x1d0 u32 D               Hidden dim (multiple of 4, <= 5120)
;     0x1d4 u32 rank            Low-rank bottleneck (multiple of 4, <= 128)
;     0x1d8 u32 B_imm           Immediate batch (1..8)
;     0x1dc u32 pass_idx        Recurrent pass p (1..T-1 if flags&2==0; 0..T-2 if flags&2!=0)
;     0x1e0 u32 total_passes    Total passes T (<=1 -> bit-exact bypass!)
;     0x1e4 u32 T_max           Effective trained depth cap (0 -> 8; max_tbl = T_max - 2)
;     0x1e8 f32 rms_eps         RMSNorm eps (0 -> 1e-5f; _rms_match always uses 1e-6f!)
;     0x1ec u32 flags           bit0=scalar gates; bit1=0-based pass_idx;
;                               bit2=delta_rms_match (v4/v4.1); bit3=prefolded gates
; ============================================================================
Q28_PAD_256
k_loop_workspace_entry_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..511)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)              ; lane (0..31)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)              ; tok (0..B-1)

    S_MOV_C0            R4,  0x1d0, CTRL_ALU(1)                     ; D
    S_MOV_C0            R5,  0x1d4, CTRL_ALU(1)                     ; rank
    S_MOV_C0            R7,  0x1e8, CTRL_ALU(1)                     ; rms_eps
    S_MOV_C0            R11, 0x1ec, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R16, 0x1c8, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x1cc, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x1d8, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R19, 0x1e0, CTRL_ALU(6)                     ; total_passes

    ; Resolve dynamic B (from state_va[+16] if != 0) & clamp <= 8
    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(12)
    S_LDG_E             R18, R16, 16, CTRL_WR(3, 2), PRED_P0        ; B (bar 3)

    ; Default rms_eps = 1e-5f if 0 (matching StandardRMSNorm / mlx.nn.RMSNorm!)
    S_ISETP_U32_I       CMP_NE, P1, R7, 0, CTRL_ALU(6)
    S_SEL_I             R7, R7, Q28_F32_EPS_1E5, P1, CTRL_WAIT(15, 6) ; wait bars 0..3

    ; Check B > 0, tok < B, 0 < D <= 5120, rank <= 128 (SMEM bounds guard!)
    S_ISETP_U32_I       CMP_LE, P0, R18, 8, CTRL_ALU(6)
    S_SEL_I             R18, R18, 8, P0, CTRL_ALU(6)                ; B = min(B, 8)
    S_ISETP_U32_R       CMP_GE, P0, R3, R18, CTRL_ALU(1)            ; tok >= B
    S_ISETP_U32_I       CMP_EQ, P1, R4, 0, CTRL_ALU(1)              ; D == 0
    S_ISETP_U32_I       CMP_GT, P2, R4, 5120, CTRL_ALU(1)           ; D > 5120 (SMEM guard)
    S_ISETP_U32_I       CMP_GT, P3, R5, 128, CTRL_YLD(12)           ; rank > 128 (SMEM guard)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)

    ; wid = tid >> 5
    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(6)

    ; Compute a_tok_va (R12:13) and x_out_tok_va (R14:15)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)                     ; a_va lo
    S_MOV_C0            R13, 0x16c, CTRL_ALU(1)                     ; a_va hi
    S_MOV_C0            R14, 0x160, CTRL_ALU(1)                     ; x_out_va lo
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)                     ; x_out_va hi
    S_IMAD_R            R20, R3, R4, RZ, CTRL_ALU(6)                ; tok * D
    S_IMAD_WIDE_U32_I   R12, R20, 4, R12, CTRL_ALU(1)               ; a_tok_va
    S_IMAD_WIDE_U32_I   R14, R20, 4, R14, CTRL_ALU(6)               ; x_out_tok_va

    ; T=1 bit-exact bypass: if total_passes <= 1
    S_ISETP_U32_I       CMP_LE, P0, R19, 1, CTRL_YLD(13)
    S_BRA               .q28_ent_bypass, PRED_P0, CTRL_ALU(5)

    ; Compute s_tok_va into R14:15 (reload x_out_tok_va later in Phase B)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)                     ; s_va lo
    S_MOV_C0            R15, 0x174, CTRL_ALU(6)                     ; s_va hi
    S_IMAD_WIDE_U32_I   R14, R20, 4, R14, CTRL_ALU(6)               ; s_tok_va

    ; Compute inv_D (R6) = 1.0f / float(D)
    S_IADD3_I           R21, R4, Q28_F32_MAGIC_U32, RZ, CTRL_ALU(6)
    S_FADD_I            R21, R21, Q28_F32_NEG_MAGIC_U32, CTRL_ALU(6)
    Q28_RCP_NR          R6, R21, R22

    ; ------------------------------------------------------------------------
    ; Pass 1: Accumulate sum(a^2) in (R16,R17) and sum(s^2) in (R18,R19)
    ; ------------------------------------------------------------------------
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; sum_a2 even
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; sum_a2 odd
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)                  ; sum_s2 even
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)                  ; sum_s2 odd
    S_SHF_R_U32_I       R21, R4, 2, CTRL_ALU(1)                     ; D4 = D >> 2
    S_MOV_R             R20, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_ent_p1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .q28_ent_p1_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R20, 16, R12, CTRL_ALU(1)              ; &a[idx4*4]
    S_IMAD_WIDE_U32_I   R32, R20, 16, R14, CTRL_ALU(6)              ; &s[idx4*4]
    S_LDG_E_128         R24, R22, 0, CTRL_WR(0, 1)                  ; a[0..3] (bar 0)
    S_LDG_E_128         R28, R32, 0, CTRL_WR(1, 2)                  ; s[0..3] (bar 1)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(1, 6)          ; wait bar 0
    ; Mixed parity FFMA: R24/R26(even) -> R17(odd), R25/R27(odd) -> R16(even)
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_WAIT(2, 6)         ; wait bar 1
    S_FFMA_R            R19, R28, R28, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R29, R29, R18, CTRL_ALU(4)
    S_FFMA_R            R19, R30, R30, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R31, R31, R18, CTRL_ALU(4)
    S_BRA               .q28_ent_p1_lp, PRED_PT, CTRL_ALU(5)
.q28_ent_p1_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)                                 ; ITS reconverge before SHFL!
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)                  ; local sum_a2
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)                  ; local sum_s2
    Q28_WARP_SUM_F32    R16, R24
    Q28_WARP_SUM_F32    R18, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)                    ; wid * 4
    S_STS               R24, 0xa200, R16, CTRL_RD(4, 1), PRED_P0    ; warp sum_a2
    S_STS               R24, 0xa240, R18, CTRL_RD(5, 2), PRED_P0    ; warp sum_s2
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; All threads sum 16 warp partials (0xA200 + lane*4 for lane<16, else 0)
    S_ISETP_U32_I       CMP_LT, P0, R1, 16, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0xa200, CTRL_WR(0, 1), PRED_P0
    S_LDS               R18, R24, 0xa240, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(3, 6)
    Q28_WARP_SUM_F32    R16, R25                                    ; total sum_a2
    Q28_WARP_SUM_F32    R18, R25                                    ; total sum_s2

    ; Dual-epsilon: RMSNorm uses rms_eps (1e-5f), _rms_match uses hardcoded 1e-6f!
    S_FMUL_R            R24, R16, R6, CTRL_ALU(1)                   ; mean_a2 (raw)
    S_FMUL_R            R25, R18, R6, CTRL_ALU(6)                   ; mean_s2 (raw)
    S_FADD_I            R28, R24, F32_EPS_1E6, CTRL_ALU(1)          ; mean_a2 + 1e-6f
    S_FADD_R            R24, R24, R7, CTRL_ALU(1)                   ; mean_a2 + rms_eps (norm_a)
    S_FADD_R            R25, R25, R7, CTRL_ALU(6)                   ; mean_s2 + rms_eps (norm_s)
    Q28_RSQRT_NR        R9,  R24, R26, R27                          ; a_inv_rms (R9, norm_a)
    Q28_RSQRT_NR        R10, R25, R26, R27                          ; s_inv_rms (R10, norm_s)
    Q28_RSQRT_NR        R29, R28, R26, R27                          ; a_inv_rms_1e6
    S_FMUL_R            R8,  R28, R29, CTRL_ALU(6)                  ; a_rms_1e6 (R8)
    ; Persist a_rms_1e6 in SMEM[0xA2C0] for v4/v4.1 delta_rms_match in Phase B
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(12)
    S_STS               R0, 0xa2c0, R8, CTRL_RD(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)

    ; ------------------------------------------------------------------------
    ; Pass 2: Compute s_norm -> SMEM[0x0000], a_norm -> SMEM[0x5000],
    ;         and accumulate sum(s_norm^2) in (R16, R17)
    ; ------------------------------------------------------------------------
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)
    S_MOV_C0            R44, 0x178, CTRL_ALU(1)                     ; wa_va lo
    S_MOV_C0            R45, 0x17c, CTRL_ALU(1)                     ; wa_va hi
    S_MOV_C0            R46, 0x180, CTRL_ALU(1)                     ; ws_va lo
    S_MOV_C0            R47, 0x184, CTRL_ALU(1)                     ; ws_va hi
    S_MOV_R             R20, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_ent_p2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .q28_ent_p2_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R48, R20, 16, R12, CTRL_ALU(1)              ; &a
    S_IMAD_WIDE_U32_I   R50, R20, 16, R44, CTRL_ALU(1)              ; &wa
    S_IMAD_WIDE_U32_I   R52, R20, 16, R14, CTRL_ALU(1)              ; &s
    S_IMAD_WIDE_U32_I   R54, R20, 16, R46, CTRL_ALU(6)              ; &ws
    S_LDG_E_128         R24, R48, 0, CTRL_WR(0, 1)                  ; a[0..3] (bar 0)
    S_LDG_E_128         R28, R50, 0, CTRL_WR(1, 1)                  ; wa[0..3] (bar 1)
    S_LDG_E_128         R32, R52, 0, CTRL_WR(2, 1)                  ; s[0..3] (bar 2)
    S_LDG_E_128         R36, R54, 0, CTRL_WR(3, 2)                  ; ws[0..3] (bar 3)
    S_SHL_I             R40, R20, 4, CTRL_WAIT(3, 6)                ; smem_off (wait bars 0,1)
    ; a_norm = (a * a_inv_rms) * wa -> R24..R27
    S_FMUL_R            R24, R24, R9, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R9, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R9, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R9, CTRL_ALU(4)
    S_FMUL_R            R24, R24, R28, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R29, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R30, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R31, CTRL_ALU(6)
    S_STS_128           R40, 0x5000, R24, CTRL_RD(4, 2)             ; a_norm -> SMEM[0x5000]
    ; s_norm = (s * s_inv_rms) * ws -> R32..R35 (wait bars 2,3 = mask 12)
    S_FMUL_R            R32, R32, R10, CTRL_WAIT(12, 1)
    S_FMUL_R            R33, R33, R10, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R10, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R10, CTRL_ALU(4)
    S_FMUL_R            R32, R32, R36, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R37, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R38, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R39, CTRL_ALU(6)
    S_STS_128           R40, 0x0000, R32, CTRL_RD(5, 1)             ; s_norm -> SMEM[0x0000]
    S_FFMA_R            R17, R32, R32, R17, CTRL_ALU(1)             ; even->odd R17
    S_FFMA_R            R16, R33, R33, R16, CTRL_ALU(4)             ; odd->even R16
    S_FFMA_R            R17, R34, R34, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R35, R35, R16, CTRL_ALU(4)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(48, 6)         ; wait STS bars 4,5
    S_BRA               .q28_ent_p2_lp, PRED_PT, CTRL_ALU(5)
.q28_ent_p2_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)                                 ; ITS reconverge before SHFL!
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0xa280, R16, CTRL_RD(4, 1), PRED_P0
    ; Zero z[0..127] at SMEM[0xA000..0xA1FF] concurrently before BAR.SYNC!
    S_ISETP_U32_I       CMP_LT, P1, R0, 128, CTRL_ALU(1)
    S_SHL_I             R25, R0, 2, CTRL_YLD(12)
    S_STS               R25, 0xa000, RZ, CTRL_RD(5, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Compute rms_scale (R8) = a_rms_1e6 * rsqrt(sum_sn2 * inv_D + 1e-6f)
    S_ISETP_U32_I       CMP_LT, P0, R1, 16, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0xa280, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R25
    S_FMUL_R            R24, R16, R6, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_EPS_1E6, CTRL_ALU(6)          ; _rms_match eps=1e-6f!
    Q28_RSQRT_NR        R25, R24, R26, R27                          ; sn_inv_rms_1e6
    S_FMUL_R            R8,  R8,  R25, CTRL_ALU(6)                  ; rms_scale (R8)

    ; ------------------------------------------------------------------------
    ; Pass 3 (Phase A): z[0..rank-1] = entry_a @ [s_norm; a_norm] -> SMEM[0xA000]
    ;   Each warp w owns rows r = w, w+16, w+32, ... < rank.
    ; ------------------------------------------------------------------------
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)                     ; entry_a_va lo
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)                     ; entry_a_va hi
    S_SHL_I             R47, R4, 3, CTRL_ALU(1)                     ; row_bytes = 2*D*4 (odd -> 0 bank note!)
    S_SHL_I             R46, R4, 2, CTRL_ALU(1)                     ; D_bytes = D*4
    S_MOV_R             R40, R2, CTRL_ALU(6)                        ; r = wid
.q28_ent_za_r_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R5, CTRL_YLD(13)
    S_BRA               .q28_ent_za_r_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R48, R40, R47, R44, CTRL_ALU(1)             ; row_s_base
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; acc_e
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; acc_o
    S_SHL_I             R41, R1, 2, CTRL_ALU(6)                     ; k = lane * 4
    S_IMAD_WIDE_U32_I   R50, R46, 1, R48, CTRL_ALU(6)               ; row_a_base = row_s + D*4
.q28_ent_za_k_lp:
    S_ISETP_U32_R       CMP_GE, P1, R41, R4, CTRL_YLD(13)
    S_BRA               .q28_ent_za_k_dn, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R42, R41, 2, CTRL_ALU(1)                    ; k * 4 (smem & byte off)
    S_IMAD_WIDE_U32_I   R52, R41, 4, R48, CTRL_ALU(1)               ; &A_e[r, k]
    S_IMAD_WIDE_U32_I   R54, R41, 4, R50, CTRL_ALU(6)               ; &A_e[r, D+k]
    S_LDS_128           R20, R42, 0x0000, CTRL_WR(0, 1)             ; s_norm (bar 0)
    S_LDG_E_128_EF      R24, R52, 0,      CTRL_WR(1, 1)             ; A_s    (bar 1)
    S_LDS_128           R28, R42, 0x5000, CTRL_WR(2, 1)             ; a_norm (bar 2)
    S_LDG_E_128_EF      R32, R54, 0,      CTRL_WR(3, 2)             ; A_a    (bar 3)
    S_IADD3_I           R41, R41, 128, RZ, CTRL_WAIT(3, 6)          ; wait bars 0,1
    S_FFMA_R            R17, R20, R24, R17, CTRL_ALU(1)             ; even*even+odd
    S_FFMA_R            R16, R21, R25, R16, CTRL_ALU(4)             ; odd*odd+even
    S_FFMA_R            R17, R22, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R23, R27, R16, CTRL_WAIT(12, 6)        ; wait bars 2,3
    S_FFMA_R            R17, R28, R32, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R29, R33, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R30, R34, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R31, R35, R16, CTRL_ALU(4)
    S_BRA               .q28_ent_za_k_lp, PRED_PT, CTRL_ALU(5)
.q28_ent_za_k_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)                                 ; ITS reconverge before SHFL!
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(1)
    S_SHL_I             R42, R40, 2, CTRL_YLD(12)                   ; r * 4
    S_STS               R42, 0xa000, R16, CTRL_RD(4, 2), PRED_P1    ; z[r]
    S_IADD3_I           R40, R40, 16, RZ, CTRL_WAIT(16, 6)          ; wait bar 4
    S_BRA               .q28_ent_za_r_lp, PRED_PT, CTRL_ALU(5)
.q28_ent_za_r_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; all z[0..127] ready!

    ; ------------------------------------------------------------------------
    ; Phase B1: Compute clamped (p', r') gate offsets, load z[lane*4..+3] ONCE
    ;           into R16..R19, compute ALL D elements of Delta = entry_b @ z
    ;           into dead SMEM[0x5000..0x9FFF] (0 extra SMEM, 0 BC!).
    ; Phase B2: If flags&4 (delta_rms_match), reduce sum(Delta^2) -> delta_scale
    ;           = a_rms_1e6 * rsqrt(mean(Delta^2) + 1e-6f); then flat 512-thread
    ;           coalesced update x_out = a + gs_eff*(s_hat - a) + gm_eff*Delta_eff.
    ; ------------------------------------------------------------------------
    ; Reload x_out_tok_va -> R14:15
    S_MOV_C0            R14, 0x160, CTRL_ALU(1)
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_IMAD_R            R20, R3, R4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 4, R14, CTRL_ALU(1)               ; x_out_tok_va

    ; Compute p_off (R9) = p' * stride and r_off (R10) = r' * stride
    S_MOV_C0            R20, 0x1dc, CTRL_ALU(1)                     ; pass_idx
    S_MOV_C0            R21, 0x1e0, CTRL_ALU(1)                     ; total_passes
    S_MOV_C0            R22, 0x1e4, CTRL_ALU(6)                     ; T_max
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_ALU(6)
    S_SEL_I             R22, R22, 8, P0, CTRL_ALU(6)                ; default T_max=8
    S_ISETP_U32_I       CMP_GT, P0, R22, 2, CTRL_ALU(1)
    S_IADD3_I           R23, R22, -2, RZ, CTRL_ALU(6)               ; T_max - 2
    S_SEL_I             R22, R23, 0, P0, CTRL_ALU(1)                ; max_tbl = max(T_max-2, 0)

    ; p_raw = (flags & 2) ? pass_idx : max(pass_idx - 1, 0)
    ; r_raw = (flags & 2) ? max(T - 2 - pass_idx, 0) : max(T - 1 - pass_idx, 0)
    S_LOP3_I            R23, R11, 2, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R23, 0, CTRL_ALU(6)             ; P1 = 0-based pass_idx
    S_SEL_I             R24, R24, 0, P0, CTRL_ALU(6)                ; max(p-1, 0)
    S_SEL_R             R24, R20, R24, P1, CTRL_ALU(6)              ; p_raw
    S_ISETP_U32_R       CMP_LT, P0, R24, R22, CTRL_ALU(6)
    S_SEL_R             R9,  R24, R22, P0, CTRL_ALU(1)              ; p'

    S_IADD3_I           R25, R20, 1, RZ, CTRL_ALU(1)                ; pass_idx + 1
    S_IADD3_I           R26, R20, 2, RZ, CTRL_ALU(6)                ; pass_idx + 2
    S_SEL_R             R25, R26, R25, P1, CTRL_ALU(6)              ; r_sub = 0-based ? p+2 : p+1
    S_ISUB_R            R26, R21, R25, CTRL_ALU(1)                  ; T - r_sub
    S_ISETP_U32_R       CMP_GT, P0, R21, R25, CTRL_ALU(6)
    S_SEL_I             R26, R26, 0, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R22, CTRL_ALU(6)
    S_SEL_R             R10, R26, R22, P0, CTRL_ALU(6)              ; r'

    ; Convert p', r' to byte offsets (D*4 per row for per-channel, 4 per row if scalar flags&1)
    S_LOP3_I            R26, R11, 1, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R27, R4, 2, CTRL_ALU(6)                     ; D * 4
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_ALU(6)             ; P0 = per-channel
    S_SEL_I             R27, R27, 4, P0, CTRL_ALU(6)                ; D*4 if per-chan else 4
    S_IMAD_R            R9,  R9,  R27, RZ, CTRL_ALU(1)              ; p_off
    S_IMAD_R            R10, R10, R27, RZ, CTRL_ALU(1)              ; r_off

    ; Load z[lane*4 .. lane*4+3] ONCE into R16..R19 (0 BC!)
    S_SHL_I             R20, R1, 4, CTRL_ALU(6)                     ; lane * 16
    S_LDS_128           R16, R20, 0xa000, CTRL_WR(0, 1)             ; z[lane*4..+3]

    ; Precompute lane*4 (R21) and B_row_bytes (R23)
    S_SHL_I             R21, R1, 2, CTRL_ALU(1)                     ; lane * 4
    S_SHL_I             R23, R5, 2, CTRL_ALU(6)                     ; B_row_bytes = rank * 4

    ; Phase B1: Compute ALL D elements of Delta -> SMEM[0x5000 + row*4]
    S_SHL_I             R48, R2, 5, CTRL_WAIT(1, 6)                 ; i_base = wid * 32 (wait z!)
.q28_ent_pb_blk:
    S_ISETP_U32_R       CMP_GE, P0, R48, R4, CTRL_YLD(13)
    S_BRA               .q28_ent_pb1_done, PRED_P0, CTRL_ALU(5)

    ; Inner loop: k4 = 0, 4, 8, ..., 28 (4 rows per iter via warp_sum4)
    S_MOV_I             R49, 0, CTRL_ALU(6)                         ; k4 = 0
.q28_ent_pb_k4:
    S_IADD3_R           R50, R48, R49, RZ, CTRL_ALU(6)              ; row0 = i_base + k4
    S_ISETP_U32_R       CMP_GE, P0, R50, R4, CTRL_YLD(13)
    S_BRA               .q28_ent_pb_k4_dn, PRED_P0, CTRL_ALU(5)

    ; Compute &entry_b[row0 + 0..3, lane*4] (guard lane*4 < rank -> P1)
    S_ISETP_U32_R       CMP_LT, P1, R21, R5, CTRL_ALU(1)
    S_MOV_C0            R52, 0x190, CTRL_ALU(1)                     ; entry_b_va lo
    S_MOV_C0            R53, 0x194, CTRL_ALU(6)                     ; entry_b_va hi
    S_IMAD_R            R51, R50, R23, RZ, CTRL_ALU(6)              ; row0 * rank * 4
    S_IADD3_R           R51, R51, R20, RZ, CTRL_ALU(6)              ; + lane * 16
    S_IMAD_WIDE_U32_I   R52, R51, 1, R52, CTRL_ALU(6)               ; ptr0 (R52:53)
    S_IMAD_WIDE_U32_I   R54, R23, 1, R52, CTRL_ALU(6)               ; ptr1 (R54:55)
    S_IMAD_WIDE_U32_I   R56, R23, 1, R54, CTRL_ALU(6)               ; ptr2 (R56:57)
    S_IMAD_WIDE_U32_I   R58, R23, 1, R56, CTRL_ALU(6)               ; ptr3 (R58:59)

    ; Zero B regs first (safe when !P1)
    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R25, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R27, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R28, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R30, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R31, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R32, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R33, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R34, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R35, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(6)

    S_LDG_E_128_EF      R24, R52, 0, CTRL_WR(0, 1), PRED_P1         ; row 0 (bar 0)
    S_LDG_E_128_EF      R28, R54, 0, CTRL_WR(1, 1), PRED_P1         ; row 1 (bar 1)
    S_LDG_E_128_EF      R32, R56, 0, CTRL_WR(2, 1), PRED_P1         ; row 2 (bar 2)
    S_LDG_E_128_EF      R36, R58, 0, CTRL_WR(3, 2), PRED_P1         ; row 3 (bar 3)

    ; Dot 4 rows with z (R16..R19), even*even->odd / odd*odd->even -> 0 bank notes!
    S_FMUL_R            R41, R24, R16, CTRL_WAIT(1, 1)              ; r0 j=0 (odd R41)
    S_FMUL_R            R40, R25, R17, CTRL_ALU(4)                  ; r0 j=1 (even R40)
    S_FFMA_R            R41, R26, R18, R41, CTRL_ALU(1)             ; r0 j=2
    S_FFMA_R            R40, R27, R19, R40, CTRL_WAIT(2, 4)         ; r0 j=3 (wait bar 1)
    S_FMUL_R            R43, R28, R16, CTRL_ALU(1)                  ; r1 j=0 (odd R43)
    S_FMUL_R            R42, R29, R17, CTRL_ALU(4)                  ; r1 j=1 (even R42)
    S_FFMA_R            R43, R30, R18, R43, CTRL_ALU(1)             ; r1 j=2
    S_FFMA_R            R42, R31, R19, R42, CTRL_WAIT(4, 4)         ; r1 j=3 (wait bar 2)
    S_FMUL_R            R45, R32, R16, CTRL_ALU(1)                  ; r2 j=0 (odd R45)
    S_FMUL_R            R44, R33, R17, CTRL_ALU(4)                  ; r2 j=1 (even R44)
    S_FFMA_R            R45, R34, R18, R45, CTRL_ALU(1)             ; r2 j=2
    S_FFMA_R            R44, R35, R19, R44, CTRL_WAIT(8, 4)         ; r2 j=3 (wait bar 3)
    S_FMUL_R            R47, R36, R16, CTRL_ALU(1)                  ; r3 j=0 (odd R47)
    S_FMUL_R            R46, R37, R17, CTRL_ALU(4)                  ; r3 j=1 (even R46)
    S_FFMA_R            R47, R38, R18, R47, CTRL_ALU(1)             ; r3 j=2
    S_FFMA_R            R46, R39, R19, R46, CTRL_ALU(4)             ; r3 j=3

    S_FADD_R            R40, R40, R41, CTRL_ALU(1)                  ; v0
    S_FADD_R            R42, R42, R43, CTRL_ALU(1)                  ; v1
    S_FADD_R            R44, R44, R45, CTRL_ALU(1)                  ; v2
    S_FADD_R            R46, R46, R47, CTRL_ALU(6)                  ; v3

    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM4_F32   R40, R42, R44, R46, R1, R24, R25, R26, R27

    ; Lanes {0, 8, 16, 24} store 4 Deltas into SMEM[0x5000 + (row0 + (lane>>3))*4] (0 BC!)
    S_LOP3_I            R24, R1, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R1, 3, CTRL_ALU(4)                     ; q = lane >> 3 (0..3)
    S_IADD3_R           R25, R50, R25, RZ, CTRL_ALU(1)              ; row = row0 + q
    S_ISETP_U32_I       CMP_EQ, P2, R24, 0, CTRL_ALU(6)             ; (lane & 7) == 0 (R25 ready 7c!)
    S_SHL_I             R25, R25, 2, CTRL_YLD(12)                   ; row * 4 (P2 ready 18c!)
    S_STS               R25, 0x5000, R40, CTRL_RD(4, 2), PRED_P2
    S_IADD3_I           R49, R49, 4, RZ, CTRL_WAIT(16, 6)           ; wait bar 4
    S_ISETP_U32_I       CMP_LT, P2, R49, 32, CTRL_YLD(13)
    S_BRA               .q28_ent_pb_k4, PRED_P2, CTRL_ALU(5)

.q28_ent_pb_k4_dn:
    S_IADD3_I           R48, R48, 512, RZ, CTRL_ALU(6)
    S_BRA               .q28_ent_pb_blk, PRED_PT, CTRL_ALU(5)

.q28_ent_pb1_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; ALL Delta[0..D-1] in SMEM[0x5000]!

    ; Optional v4/v4.1 delta_rms_match (flags & 4):
    ;   delta_scale (R7) = a_rms_1e6 * rsqrt(mean(Delta^2) + 1e-6f); else 1.0f
    S_MOV_I             R7, F32_ONE, CTRL_ALU(1)
    S_LOP3_I            R24, R11, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_YLD(13)
    S_BRA               .q28_ent_pb2_start, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; sum_d2 even
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; sum_d2 odd
    S_SHF_R_U32_I       R21, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_MOV_R             R20, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_ent_drms_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .q28_ent_drms_dn, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R22, R20, 4, CTRL_ALU(6)                    ; idx4 * 16
    S_LDS_128           R24, R22, 0x5000, CTRL_WR(0, 2)             ; Delta[0..3]
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(1, 6)
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_ALU(4)
    S_BRA               .q28_ent_drms_lp, PRED_PT, CTRL_ALU(5)
.q28_ent_drms_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0xa200, R16, CTRL_RD(4, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P0, R1, 16, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(6)
    S_LDS               R16, R24, 0xa200, CTRL_WR(0, 1), PRED_P0
    S_LDS               R29, R28, 0xa2c0, CTRL_WR(1, 2)             ; a_rms_1e6 (bar 1)
    S_NOP               CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R25
    S_FMUL_R            R24, R16, R6, CTRL_ALU(6)                   ; mean_d2
    S_FADD_I            R24, R24, F32_EPS_1E6, CTRL_ALU(6)          ; mean_d2 + 1e-6f
    Q28_RSQRT_NR        R25, R24, R26, R27                          ; d_inv_rms
    S_FMUL_R            R7,  R29, R25, CTRL_WAIT(2, 6)              ; delta_scale (wait bar 1!)

    ; Phase B2: Flat coalesced 512-thread loop i = tid; i < D; i += 512
.q28_ent_pb2_start:
    S_LOP3_I            R21, R11, 4, LOP3_AND, CTRL_ALU(1)          ; delta_rms_match flag
    S_LOP3_I            R22, R11, 1, LOP3_AND, CTRL_ALU(1)          ; scalar_gates flag
    S_LOP3_I            R23, R11, 8, LOP3_AND, CTRL_ALU(1)          ; prefolded_gates flag
    S_MOV_R             R48, R0, CTRL_ALU(6)                        ; i = tid
.q28_ent_pb2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R48, R4, CTRL_YLD(13)
    S_BRA               .q28_ent_pb_done, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_ALU(1)             ; P1 = scalar_gates
    S_ISETP_U32_I       CMP_EQ, P4, R23, 0, CTRL_ALU(6)             ; P4 = !prefolded_gates
    S_SEL_R             R51, RZ, R48, P1, CTRL_ALU(6)               ; g_idx = scalar ? 0 : i
    S_SHL_I             R24, R48, 2, CTRL_ALU(1)                    ; i * 4
    S_SHL_I             R51, R51, 2, CTRL_ALU(6)                    ; g_byte = g_idx * 4
    S_IMAD_WIDE_U32_I   R52, R48, 4, R12, CTRL_ALU(6)               ; &a[t, i]
    S_LDS               R26, R24, 0x0000, CTRL_WR(0, 1)             ; s_norm (bar 0)
    S_LDS               R27, R24, 0x5000, CTRL_WR(1, 1)             ; Delta  (bar 1)
    S_LDG_E             R28, R52, 0,      CTRL_WR(2, 2)             ; a[t,i] (bar 2)

    ; Load gs = gs_base + (!prefolded && gs_pass ? [p'] : 0) + (!prefolded && gs_rem ? [r'] : 0) -> R29
    S_MOV_C0            R54, 0x198, CTRL_ALU(1)                     ; gs_base_va
    S_MOV_C0            R55, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1a0, CTRL_ALU(1)                     ; gs_pass_va
    S_MOV_C0            R57, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1a8, CTRL_ALU(1)                     ; gs_rem_va
    S_MOV_C0            R59, 0x1ac, CTRL_ALU(6)
    S_LOP3_R            R30, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R31, R58, R59, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R30, 0, CTRL_ALU(1)             ; has gs_pass
    S_ISETP_U32_I       CMP_NE, P3, R31, 0, CTRL_ALU(1)             ; has gs_rem
    S_IADD3_R           R32, R9,  R51, RZ, CTRL_ALU(1)              ; p_off + g_byte
    S_IADD3_R           R33, R10, R51, RZ, CTRL_ALU(6)              ; r_off + g_byte
    S_IMAD_WIDE_U32_I   R54, R51, 1, R54, CTRL_ALU(1)               ; &gs_base[g_idx]
    S_IMAD_WIDE_U32_I   R56, R32, 1, R56, CTRL_ALU(1)               ; &gs_pass[p',g_idx]
    S_IMAD_WIDE_U32_I   R58, R33, 1, R58, CTRL_ALU(6)               ; &gs_rem[r',g_idx]
    S_MOV_I             R30, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R31, F32_ZERO, CTRL_ALU(1)
    S_SEL_I             R34, RZ, 1, P4, CTRL_ALU(1)                 ; 0 if !prefolded else 1
    S_SEL_I             R35, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R36, RZ, 1, P3, CTRL_ALU(6)
    S_LOP3_R            R35, R34, R35, LOP3_OR, CTRL_ALU(1)         ; 0 iff !prefolded && has_pass
    S_LOP3_R            R36, R34, R36, LOP3_OR, CTRL_ALU(4)         ; 0 iff !prefolded && has_rem
    S_ISETP_U32_I       CMP_EQ, P2, R35, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R36, 0, CTRL_YLD(12)
    S_LDG_E             R29, R54, 0, CTRL_WR(3, 1)                  ; gs_base (bar 3)
    S_LDG_E             R30, R56, 0, CTRL_WR(4, 1), PRED_P2         ; gs_pass (bar 4)
    S_LDG_E             R31, R58, 0, CTRL_WR(5, 2), PRED_P3         ; gs_rem  (bar 5)
    S_FADD_R            R29, R29, R30, CTRL_WAIT(24, 6)             ; wait bars 3,4
    S_FADD_R            R29, R29, R31, CTRL_WAIT(32, 6)             ; gs = base+pass+rem (wait bar 5)

    ; Load gm = gm_base + (!prefolded && gm_pass ? [p'] : 0) + (!prefolded && gm_rem ? [r'] : 0) -> R37
    S_MOV_C0            R54, 0x1b0, CTRL_ALU(1)                     ; gm_base_va
    S_MOV_C0            R55, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1b8, CTRL_ALU(1)                     ; gm_pass_va
    S_MOV_C0            R57, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1c0, CTRL_ALU(1)                     ; gm_rem_va
    S_MOV_C0            R59, 0x1c4, CTRL_ALU(6)
    S_LOP3_R            R38, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R39, R58, R59, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R38, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R39, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R51, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R32, 1, R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R33, 1, R58, CTRL_ALU(6)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(1)
    S_SEL_I             R35, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R36, RZ, 1, P3, CTRL_ALU(6)
    S_LOP3_R            R35, R34, R35, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R36, R34, R36, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R35, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R36, 0, CTRL_YLD(12)
    S_LDG_E             R37, R54, 0, CTRL_WR(3, 1)                  ; gm_base (bar 3)
    S_LDG_E             R38, R56, 0, CTRL_WR(4, 1), PRED_P2         ; gm_pass (bar 4)
    S_LDG_E             R39, R58, 0, CTRL_WR(5, 2), PRED_P3         ; gm_rem  (bar 5)

    ; Wait s_norm/Delta/a (bars 0,1,2 = mask 7) & finalize gm
    S_NOP               CTRL_WAIT(7, 6)
    S_FADD_R            R37, R37, R38, CTRL_WAIT(24, 6)             ; wait gm bars 3,4
    S_FADD_R            R37, R37, R39, CTRL_WAIT(32, 6)             ; gm (wait bar 5)

    ; Apply tanh(gs) and (if delta_rms_match) tanh(gm) unless prefolded (flags&8)
    S_ISETP_U32_I       CMP_NE, P2, R23, 0, CTRL_ALU(1)             ; prefolded?
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_YLD(12)            ; delta_rms_match?
    S_MOV_R             R40, R29, CTRL_ALU(6)                       ; default gs_eff = gs (prefolded)
    S_BRA               .q28_ent_pb2_comb, PRED_P2, CTRL_ALU(5)
    Q28_TANH_F32        R40, R29, R41, R42, R43, R44, R45, R46      ; R40 = tanh(gs) (even)
    S_BRA               .q28_ent_pb2_tanh_gm, PRED_P3, CTRL_ALU(5)
    S_BRA               .q28_ent_pb2_comb,    PRED_PT, CTRL_ALU(5)
.q28_ent_pb2_tanh_gm:
    Q28_TANH_F32        R37, R37, R41, R42, R43, R44, R45, R46      ; R37 = tanh(gm) (odd)

.q28_ent_pb2_comb:
    ; Delta_eff = Delta * delta_scale; s_hat = s_norm * rms_scale;
    ; out = a + gs_eff*(s_hat - a) + gm_eff*Delta_eff
    S_FMUL_R            R27, R27, R7,  CTRL_ALU(1)                  ; Delta_eff (odd R27)
    S_FMUL_R            R26, R26, R8,  CTRL_ALU(6)                  ; s_hat (even R26)
    S_FSUB_R            R31, R26, R28, CTRL_ALU(6)                  ; s_hat - a (odd R31)
    S_FFMA_R            R28, R40, R31, R28, CTRL_ALU(6)             ; a + gs_eff*(s_hat-a) ({40e,31o,28e})
    S_FFMA_R            R28, R37, R27, R28, CTRL_ALU(6)             ; + gm_eff*Delta_eff ({37o,27o,28e})

    S_IMAD_WIDE_U32_I   R52, R48, 4, R14, CTRL_ALU(6)               ; &x_out[t, i]
    S_STG_E             R52, 0, R28, CTRL_RD(4, 2)
    S_IADD3_I           R48, R48, 512, RZ, CTRL_WAIT(16, 6)         ; wait bar 4 before next iter
    S_BRA               .q28_ent_pb2_lp, PRED_PT, CTRL_ALU(5)

.q28_ent_pb_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)

    ; T=1 bit-exact bypass: if x_out_tok_va == a_tok_va -> EXIT; else copy a -> x_out
.q28_ent_bypass:
    S_LOP3_R            R20, R12, R14, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R21, R13, R15, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R20, R20, R21, LOP3_OR,  CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R21, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_MOV_R             R20, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_ent_cpy_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R20, 16, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R20, 16, R14, CTRL_ALU(6)
    S_LDG_E_128         R24, R22, 0, CTRL_WR(0, 2)
    S_STG_E_128         R28, 0, R24, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_ent_cpy_lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 2: k_loop_layer_mixer_sm70
;   grid=(B, 1, 1), block=512 (16w), regs=64 (MaxR<=R59), smem=0x5400 (21 KiB)
;   SMEM layout (0 bank conflicts, 0 extra SMEM for v4/v4.1 delta_rms_match!):
;     0x0000..0x4FFF : m_norm[5120] f32 in Phase A; reused for full Delta[5120]
;                      in Phase B1/B2!
;     0x5000..0x51FF : z[128] f32 (512 B)
;     0x5200..0x527F : warp reductions [2 x 16] f32 (128 B)
;     0x5280..0x5283 : x_rms_1e6 f32 (4 B, for v4/v4.1 delta_rms_match)
;
;   cbuf0 ABI:
;     0x160 u64 x_out_va        [B, D] FP32 output (may alias x_va)
;     0x168 u64 x_va            [B, D] FP32 current hidden state x
;     0x170 u64 m_va            [B, D] FP32 previous-pass exit state s_{p-1} (L39)
;     0x178 u64 wm_va           [D] FP32 core_steps.{j}.mixer.norm.weight
;     0x180 u64 mixer_a_va      [rank, D] FP32 core_steps.{j}.mixer.mix_a
;     0x188 u64 mixer_b_va      [D, rank] FP32 core_steps.{j}.mixer.mix_b
;     0x190 u64 kappa_base_va   [D] (or [1]) FP32 delta_kappa (or pre-folded dk_eff)
;     0x198 u64 kappa_pass_va   Optional [T_max-1, D] FP32 dkappa_pass (0 -> skip)
;     0x1a0 u64 kappa_rem_va    Optional [T_max-1, D] FP32 dkappa_rem  (0 -> skip)
;     0x1a8 u64 gamma_base_va   [D] (or [1]) FP32 gamma (or pre-folded g_eff)
;     0x1b0 u64 gamma_pass_va   Optional [T_max-1, D] FP32 gamma_pass (0 -> skip)
;     0x1b8 u64 gamma_rem_va    Optional [T_max-1, D] FP32 gamma_rem  (0 -> skip)
;     0x1c0 u64 state_va        Optional ACT_STATE_OFF (!=0 reads B=[+16])
;     0x1c8 u32 D               Hidden dim (multiple of 4, <= 5120)
;     0x1cc u32 rank            Low-rank bottleneck (multiple of 4, <= 128)
;     0x1d0 u32 B_imm           Immediate batch (1..8)
;     0x1d4 u32 pass_idx        Recurrent pass p (1..T-1 if flags&2==0; 0..T-2 if flags&2!=0)
;     0x1d8 u32 total_passes    Total passes T (<=1 -> bit-exact bypass!)
;     0x1dc u32 T_max           Effective trained depth cap (0 -> 8; max_tbl = T_max - 2)
;     0x1e0 f32 rms_eps         RMSNorm eps (0 -> 1e-5f; _rms_match always uses 1e-6f!)
;     0x1e4 u32 flags           bit0=scalar gates; bit1=0-based pass_idx;
;                               bit2=delta_rms_match (v4/v4.1); bit3=prefolded gates
; ============================================================================
Q28_PAD_256
k_loop_layer_mixer_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)

    S_MOV_C0            R4,  0x1c8, CTRL_ALU(1)                     ; D
    S_MOV_C0            R5,  0x1cc, CTRL_ALU(1)                     ; rank
    S_MOV_C0            R7,  0x1e0, CTRL_ALU(1)                     ; rms_eps
    S_MOV_C0            R11, 0x1e4, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R16, 0x1c0, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x1c4, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x1d0, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R19, 0x1d8, CTRL_ALU(6)                     ; total_passes

    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(12)
    S_LDG_E             R18, R16, 16, CTRL_WR(3, 2), PRED_P0

    S_ISETP_U32_I       CMP_NE, P1, R7, 0, CTRL_ALU(6)
    S_SEL_I             R7, R7, Q28_F32_EPS_1E5, P1, CTRL_WAIT(15, 6)

    S_ISETP_U32_I       CMP_LE, P0, R18, 8, CTRL_ALU(6)
    S_SEL_I             R18, R18, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R3, R18, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R4, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R4, 5120, CTRL_ALU(1)           ; D > 5120 (SMEM guard)
    S_ISETP_U32_I       CMP_GT, P3, R5, 128, CTRL_YLD(12)           ; rank > 128 (SMEM guard)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(6)

    ; x_tok_va (R12:13), x_out_tok_va (R14:15)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)                     ; x_va
    S_MOV_C0            R13, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x160, CTRL_ALU(1)                     ; x_out_va
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_IMAD_R            R20, R3, R4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R20, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R20, 4, R14, CTRL_ALU(6)

    ; T=1 bypass
    S_ISETP_U32_I       CMP_LE, P0, R19, 1, CTRL_YLD(13)
    S_BRA               .q28_mix_bypass, PRED_P0, CTRL_ALU(5)

    ; m_tok_va -> R14:15 temporarily
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)                     ; m_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 4, R14, CTRL_ALU(6)

    ; inv_D (R6)
    S_IADD3_I           R21, R4, Q28_F32_MAGIC_U32, RZ, CTRL_ALU(6)
    S_FADD_I            R21, R21, Q28_F32_NEG_MAGIC_U32, CTRL_ALU(6)
    Q28_RCP_NR          R6, R21, R22

    ; Pass 1: sum(m^2) in (R16,R17), plus piggybacked sum(x^2) in (R18,R19) when flags&4!
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_LOP3_I            R22, R11, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R22, 0, CTRL_YLD(12)            ; P2 = delta_rms_match
    S_MOV_R             R20, R0, CTRL_ALU(6)
    S_BRA               .q28_mix_p1_v4_lp, PRED_P2, CTRL_ALU(5)

.q28_mix_p1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .q28_mix_p1_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R20, 16, R14, CTRL_ALU(6)
    S_LDG_E_128         R24, R22, 0, CTRL_WR(0, 2)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(1, 6)
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_ALU(4)
    S_BRA               .q28_mix_p1_lp, PRED_PT, CTRL_ALU(5)

.q28_mix_p1_v4_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .q28_mix_p1_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R20, 16, R14, CTRL_ALU(1)              ; &m[idx4*4]
    S_IMAD_WIDE_U32_I   R32, R20, 16, R12, CTRL_ALU(6)              ; &x[idx4*4]
    S_LDG_E_128         R24, R22, 0, CTRL_WR(0, 1)                  ; m[0..3] (bar 0)
    S_LDG_E_128         R28, R32, 0, CTRL_WR(1, 2)                  ; x[0..3] (bar 1)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(1, 6)          ; wait bar 0
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_WAIT(2, 6)         ; wait bar 1
    S_FFMA_R            R19, R28, R28, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R29, R29, R18, CTRL_ALU(4)
    S_FFMA_R            R19, R30, R30, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R31, R31, R18, CTRL_ALU(4)
    S_BRA               .q28_mix_p1_v4_lp, PRED_PT, CTRL_ALU(5)

.q28_mix_p1_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)                                 ; ITS reconverge before SHFL!
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    Q28_WARP_SUM_F32    R18, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x5200, R16, CTRL_RD(4, 1), PRED_P0    ; warp sum_m2
    S_STS               R24, 0x5240, R18, CTRL_RD(4, 1), PRED_P0    ; warp sum_x2
    ; Zero z[0..127] at SMEM[0x5000..0x51FF] before BAR.SYNC
    S_ISETP_U32_I       CMP_LT, P1, R0, 128, CTRL_ALU(1)
    S_SHL_I             R25, R0, 2, CTRL_YLD(12)
    S_STS               R25, 0x5000, RZ, CTRL_RD(5, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P0, R1, 16, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x5200, CTRL_WR(0, 1), PRED_P0
    S_LDS               R18, R24, 0x5240, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(3, 6)
    Q28_WARP_SUM_F32    R16, R25
    Q28_WARP_SUM_F32    R18, R25
    S_FMUL_R            R24, R16, R6, CTRL_ALU(1)                   ; mean_m2
    S_FMUL_R            R25, R18, R6, CTRL_ALU(6)                   ; mean_x2
    S_FADD_R            R24, R24, R7, CTRL_ALU(1)                   ; mean_m2 + rms_eps (1e-5f)
    S_FADD_I            R25, R25, F32_EPS_1E6, CTRL_ALU(6)          ; mean_x2 + 1e-6f (_rms_match)
    Q28_RSQRT_NR        R8,  R24, R26, R27                          ; m_inv_rms (R8)
    Q28_RSQRT_NR        R28, R25, R26, R27                          ; x_inv_rms_1e6
    S_FMUL_R            R28, R25, R28, CTRL_ALU(6)                  ; x_rms_1e6
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(12)
    S_STS               R0, 0x5280, R28, CTRL_RD(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)

    ; Pass 2: m_norm = m * m_inv_rms * wm -> SMEM[0x0000]
    S_MOV_C0            R44, 0x178, CTRL_ALU(1)                     ; wm_va
    S_MOV_C0            R45, 0x17c, CTRL_ALU(1)
    S_MOV_R             R20, R0, CTRL_ALU(6)
.q28_mix_p2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .q28_mix_p2_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R48, R20, 16, R14, CTRL_ALU(1)              ; &m
    S_IMAD_WIDE_U32_I   R50, R20, 16, R44, CTRL_ALU(6)              ; &wm
    S_LDG_E_128         R24, R48, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R28, R50, 0, CTRL_WR(1, 2)
    S_SHL_I             R40, R20, 4, CTRL_WAIT(3, 6)
    S_FMUL_R            R24, R24, R8, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R8, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R8, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R8, CTRL_ALU(4)
    S_FMUL_R            R24, R24, R28, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R29, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R30, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R31, CTRL_ALU(6)
    S_STS_128           R40, 0x0000, R24, CTRL_RD(4, 2)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_mix_p2_lp, PRED_PT, CTRL_ALU(5)
.q28_mix_p2_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Pass 3 (Phase A): z[0..rank-1] = mixer_a @ m_norm -> SMEM[0x5000]
    S_MOV_C0            R44, 0x180, CTRL_ALU(1)                     ; mixer_a_va
    S_MOV_C0            R45, 0x184, CTRL_ALU(1)
    S_SHL_I             R47, R4, 2, CTRL_ALU(1)                     ; D * 4 (odd -> 0 bank note!)
    S_MOV_R             R40, R2, CTRL_ALU(6)                        ; r = wid
.q28_mix_za_r_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R5, CTRL_YLD(13)
    S_BRA               .q28_mix_za_r_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R48, R40, R47, R44, CTRL_ALU(1)             ; &A_m[r, 0]
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R41, R1, 2, CTRL_ALU(6)                     ; k = lane * 4
.q28_mix_za_k_lp:
    S_ISETP_U32_R       CMP_GE, P1, R41, R4, CTRL_YLD(13)
    S_BRA               .q28_mix_za_k_dn, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R42, R41, 2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R41, 4, R48, CTRL_ALU(6)
    S_LDS_128           R20, R42, 0x0000, CTRL_WR(0, 1)
    S_LDG_E_128_EF      R24, R52, 0,      CTRL_WR(1, 2)
    S_IADD3_I           R41, R41, 128, RZ, CTRL_WAIT(3, 6)
    S_FFMA_R            R17, R20, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R21, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R22, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R23, R27, R16, CTRL_ALU(4)
    S_BRA               .q28_mix_za_k_lp, PRED_PT, CTRL_ALU(5)
.q28_mix_za_k_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)                                 ; ITS reconverge before SHFL!
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(1)
    S_SHL_I             R42, R40, 2, CTRL_YLD(12)
    S_STS               R42, 0x5000, R16, CTRL_RD(4, 2), PRED_P1
    S_IADD3_I           R40, R40, 16, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_mix_za_r_lp, PRED_PT, CTRL_ALU(5)
.q28_mix_za_r_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; z ready; m_norm DEAD!

    ; Phase B: Reload x_out_tok_va -> R14:15, compute p_off (R9), r_off (R10)
    S_MOV_C0            R14, 0x160, CTRL_ALU(1)
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_IMAD_R            R20, R3, R4, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R20, 4, R14, CTRL_ALU(1)

    S_MOV_C0            R20, 0x1d4, CTRL_ALU(1)                     ; pass_idx
    S_MOV_C0            R21, 0x1d8, CTRL_ALU(1)                     ; total_passes
    S_MOV_C0            R22, 0x1dc, CTRL_ALU(6)                     ; T_max
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_ALU(6)
    S_SEL_I             R22, R22, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R22, 2, CTRL_ALU(1)
    S_IADD3_I           R23, R22, -2, RZ, CTRL_ALU(6)
    S_SEL_I             R22, R23, 0, P0, CTRL_ALU(1)                ; max_tbl

    S_LOP3_I            R23, R11, 2, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R23, 0, CTRL_ALU(6)             ; P1 = 0-based pass_idx
    S_SEL_I             R24, R24, 0, P0, CTRL_ALU(6)
    S_SEL_R             R24, R20, R24, P1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R24, R22, CTRL_ALU(6)
    S_SEL_R             R9,  R24, R22, P0, CTRL_ALU(1)              ; p'

    S_IADD3_I           R25, R20, 1, RZ, CTRL_ALU(1)                ; pass_idx + 1
    S_IADD3_I           R26, R20, 2, RZ, CTRL_ALU(6)                ; pass_idx + 2
    S_SEL_R             R25, R26, R25, P1, CTRL_ALU(6)              ; r_sub = 0-based ? p+2 : p+1
    S_ISUB_R            R26, R21, R25, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P0, R21, R25, CTRL_ALU(6)
    S_SEL_I             R26, R26, 0, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R22, CTRL_ALU(6)
    S_SEL_R             R10, R26, R22, P0, CTRL_ALU(6)              ; r'

    ; Convert p', r' to byte offsets (D*4 per row for per-channel, 4 per row if scalar flags&1)
    S_LOP3_I            R26, R11, 1, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R27, R4, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_ALU(6)
    S_SEL_I             R27, R27, 4, P0, CTRL_ALU(6)
    S_IMAD_R            R9,  R9,  R27, RZ, CTRL_ALU(1)              ; p_off
    S_IMAD_R            R10, R10, R27, RZ, CTRL_ALU(1)              ; r_off

    ; Load z[lane*4..+3] ONCE into R16..R19
    S_SHL_I             R20, R1, 4, CTRL_ALU(6)                     ; lane * 16
    S_LDS_128           R16, R20, 0x5000, CTRL_WR(0, 1)
    S_SHL_I             R21, R1, 2, CTRL_ALU(1)                     ; lane * 4
    S_SHL_I             R23, R5, 2, CTRL_ALU(6)                     ; rank * 4

    ; Phase B1: Compute ALL D elements of Delta -> dead SMEM[0x0000 + row*4] (0 BC!)
    S_SHL_I             R48, R2, 5, CTRL_WAIT(1, 6)                 ; i_base = wid * 32
.q28_mix_pb_blk:
    S_ISETP_U32_R       CMP_GE, P0, R48, R4, CTRL_YLD(13)
    S_BRA               .q28_mix_pb1_done, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R49, 0, CTRL_ALU(6)
.q28_mix_pb_k4:
    S_IADD3_R           R50, R48, R49, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R50, R4, CTRL_YLD(13)
    S_BRA               .q28_mix_pb_k4_dn, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P1, R21, R5, CTRL_ALU(1)
    S_MOV_C0            R52, 0x188, CTRL_ALU(1)                     ; mixer_b_va
    S_MOV_C0            R53, 0x18c, CTRL_ALU(6)
    S_IMAD_R            R51, R50, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R51, R51, R20, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R51, 1, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R23, 1, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R23, 1, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R23, 1, R56, CTRL_ALU(6)

    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R25, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R27, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R28, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R30, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R31, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R32, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R33, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R34, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R35, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(6)

    S_LDG_E_128_EF      R24, R52, 0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128_EF      R28, R54, 0, CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128_EF      R32, R56, 0, CTRL_WR(2, 1), PRED_P1
    S_LDG_E_128_EF      R36, R58, 0, CTRL_WR(3, 2), PRED_P1

    S_FMUL_R            R41, R24, R16, CTRL_WAIT(1, 1)
    S_FMUL_R            R40, R25, R17, CTRL_ALU(4)
    S_FFMA_R            R41, R26, R18, R41, CTRL_ALU(1)
    S_FFMA_R            R40, R27, R19, R40, CTRL_WAIT(2, 4)
    S_FMUL_R            R43, R28, R16, CTRL_ALU(1)
    S_FMUL_R            R42, R29, R17, CTRL_ALU(4)
    S_FFMA_R            R43, R30, R18, R43, CTRL_ALU(1)
    S_FFMA_R            R42, R31, R19, R42, CTRL_WAIT(4, 4)
    S_FMUL_R            R45, R32, R16, CTRL_ALU(1)
    S_FMUL_R            R44, R33, R17, CTRL_ALU(4)
    S_FFMA_R            R45, R34, R18, R45, CTRL_ALU(1)
    S_FFMA_R            R44, R35, R19, R44, CTRL_WAIT(8, 4)
    S_FMUL_R            R47, R36, R16, CTRL_ALU(1)
    S_FMUL_R            R46, R37, R17, CTRL_ALU(4)
    S_FFMA_R            R47, R38, R18, R47, CTRL_ALU(1)
    S_FFMA_R            R46, R39, R19, R46, CTRL_ALU(4)

    S_FADD_R            R40, R40, R41, CTRL_ALU(1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(1)
    S_FADD_R            R44, R44, R45, CTRL_ALU(1)
    S_FADD_R            R46, R46, R47, CTRL_ALU(6)

    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM4_F32   R40, R42, R44, R46, R1, R24, R25, R26, R27

    S_LOP3_I            R24, R1, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R1, 3, CTRL_ALU(4)                     ; q = lane >> 3
    S_IADD3_R           R25, R50, R25, RZ, CTRL_ALU(1)              ; row = row0 + q
    S_ISETP_U32_I       CMP_EQ, P2, R24, 0, CTRL_ALU(6)             ; (lane & 7) == 0 (R25 ready 7c!)
    S_SHL_I             R25, R25, 2, CTRL_YLD(12)                   ; row * 4 (P2 ready 18c!)
    S_STS               R25, 0x0000, R40, CTRL_RD(4, 2), PRED_P2
    S_IADD3_I           R49, R49, 4, RZ, CTRL_WAIT(16, 6)
    S_ISETP_U32_I       CMP_LT, P2, R49, 32, CTRL_YLD(13)
    S_BRA               .q28_mix_pb_k4, PRED_P2, CTRL_ALU(5)

.q28_mix_pb_k4_dn:
    S_IADD3_I           R48, R48, 512, RZ, CTRL_ALU(6)
    S_BRA               .q28_mix_pb_blk, PRED_PT, CTRL_ALU(5)

.q28_mix_pb1_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; ALL Delta[0..D-1] in SMEM[0x0000]!

    ; Optional v4/v4.1 delta_rms_match (flags & 4):
    ;   delta_scale (R8) = x_rms_1e6 * rsqrt(mean(Delta^2) + 1e-6f); else 1.0f
    S_MOV_I             R8, F32_ONE, CTRL_ALU(1)
    S_LOP3_I            R24, R11, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_YLD(13)
    S_BRA               .q28_mix_pb2_start, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_MOV_R             R20, R0, CTRL_ALU(6)
.q28_mix_drms_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .q28_mix_drms_dn, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R22, R20, 4, CTRL_ALU(6)
    S_LDS_128           R24, R22, 0x0000, CTRL_WR(0, 2)             ; Delta[0..3]
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(1, 6)
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_ALU(4)
    S_BRA               .q28_mix_drms_lp, PRED_PT, CTRL_ALU(5)
.q28_mix_drms_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x5200, R16, CTRL_RD(4, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P0, R1, 16, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(6)
    S_LDS               R16, R24, 0x5200, CTRL_WR(0, 1), PRED_P0
    S_LDS               R29, R28, 0x5280, CTRL_WR(1, 2)             ; x_rms_1e6 (bar 1)
    S_NOP               CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R25
    S_FMUL_R            R24, R16, R6, CTRL_ALU(6)                   ; mean_d2
    S_FADD_I            R24, R24, F32_EPS_1E6, CTRL_ALU(6)          ; mean_d2 + 1e-6f
    Q28_RSQRT_NR        R25, R24, R26, R27                          ; d_inv_rms
    S_FMUL_R            R8,  R29, R25, CTRL_WAIT(2, 6)              ; delta_scale (wait bar 1!)

    ; Phase B2: Flat coalesced 512-thread loop i = tid; i < D; i += 512
.q28_mix_pb2_start:
    S_LOP3_I            R21, R11, 4, LOP3_AND, CTRL_ALU(1)          ; delta_rms_match
    S_LOP3_I            R22, R11, 1, LOP3_AND, CTRL_ALU(1)          ; scalar_gates
    S_LOP3_I            R23, R11, 8, LOP3_AND, CTRL_ALU(1)          ; prefolded_gates
    S_MOV_R             R48, R0, CTRL_ALU(6)                        ; i = tid
.q28_mix_pb2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R48, R4, CTRL_YLD(13)
    S_BRA               .q28_mix_pb_done, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_ALU(1)             ; P1 = scalar_gates
    S_ISETP_U32_I       CMP_EQ, P4, R23, 0, CTRL_ALU(6)             ; P4 = !prefolded_gates
    S_SEL_R             R51, RZ, R48, P1, CTRL_ALU(6)               ; g_idx
    S_SHL_I             R24, R48, 2, CTRL_ALU(1)                    ; i * 4
    S_SHL_I             R51, R51, 2, CTRL_ALU(6)                    ; g_byte
    S_IMAD_WIDE_U32_I   R52, R48, 4, R12, CTRL_ALU(6)               ; &x[t, i]
    S_LDS               R27, R24, 0x0000, CTRL_WR(1, 1)             ; Delta (bar 1)
    S_LDG_E             R28, R52, 0,      CTRL_WR(2, 2)             ; x[t,i] (bar 2)

    ; Load kappa = base + (!prefolded && pass ? [p'] : 0) + (!prefolded && rem ? [r'] : 0) -> R29
    S_MOV_C0            R54, 0x190, CTRL_ALU(1)
    S_MOV_C0            R55, 0x194, CTRL_ALU(1)
    S_MOV_C0            R56, 0x198, CTRL_ALU(1)
    S_MOV_C0            R57, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R59, 0x1a4, CTRL_ALU(6)
    S_LOP3_R            R30, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R31, R58, R59, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R30, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R31, 0, CTRL_ALU(1)
    S_IADD3_R           R32, R9,  R51, RZ, CTRL_ALU(1)
    S_IADD3_R           R33, R10, R51, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R51, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R32, 1, R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R33, 1, R58, CTRL_ALU(6)
    S_MOV_I             R30, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R31, F32_ZERO, CTRL_ALU(1)
    S_SEL_I             R34, RZ, 1, P4, CTRL_ALU(1)                 ; 0 if !prefolded else 1
    S_SEL_I             R35, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R36, RZ, 1, P3, CTRL_ALU(6)
    S_LOP3_R            R35, R34, R35, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R36, R34, R36, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R35, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R36, 0, CTRL_YLD(12)
    S_LDG_E             R29, R54, 0, CTRL_WR(3, 1)
    S_LDG_E             R30, R56, 0, CTRL_WR(4, 1), PRED_P2
    S_LDG_E             R31, R58, 0, CTRL_WR(5, 2), PRED_P3
    S_FADD_R            R29, R29, R30, CTRL_WAIT(24, 6)
    S_FADD_R            R29, R29, R31, CTRL_WAIT(32, 6)             ; kappa (odd R29)

    ; Load gamma = base + (!prefolded && pass ? [p'] : 0) + (!prefolded && rem ? [r'] : 0) -> R37
    S_MOV_C0            R54, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R55, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R57, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R59, 0x1bc, CTRL_ALU(6)
    S_LOP3_R            R38, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R39, R58, R59, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R38, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R39, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R51, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R32, 1, R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R33, 1, R58, CTRL_ALU(6)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(1)
    S_SEL_I             R35, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R36, RZ, 1, P3, CTRL_ALU(6)
    S_LOP3_R            R35, R34, R35, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R36, R34, R36, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R35, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R36, 0, CTRL_YLD(12)
    S_LDG_E             R37, R54, 0, CTRL_WR(3, 1)
    S_LDG_E             R38, R56, 0, CTRL_WR(4, 1), PRED_P2
    S_LDG_E             R39, R58, 0, CTRL_WR(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(6, 6)                             ; wait Delta/x bars 1,2
    S_FADD_R            R37, R37, R38, CTRL_WAIT(24, 6)
    S_FADD_R            R37, R37, R39, CTRL_WAIT(32, 6)             ; gamma (odd R37)

    ; Apply tanh(kappa) & tanh(gamma) iff (flags & 4) != 0 && (flags & 8) == 0
    S_ISETP_U32_I       CMP_NE, P2, R21, 0, CTRL_ALU(1)             ; delta_rms_match
    S_ISETP_U32_I       CMP_EQ, P3, R23, 0, CTRL_ALU(6)             ; !prefolded
    S_SEL_I             R40, RZ, 1, P2, CTRL_ALU(1)
    S_SEL_I             R41, RZ, 1, P3, CTRL_ALU(6)
    S_LOP3_R            R40, R40, R41, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R40, 0, CTRL_YLD(13)            ; P2 = v4 && !prefolded
    S_BRA               .q28_mix_pb2_tanh, PRED_P2, CTRL_ALU(5)
    S_BRA               .q28_mix_pb2_comb, PRED_PT, CTRL_ALU(5)
.q28_mix_pb2_tanh:
    Q28_TANH_F32        R29, R29, R41, R42, R43, R44, R45, R46      ; kappa = tanh(dk) (odd)
    Q28_TANH_F32        R37, R37, R41, R42, R43, R44, R45, R46      ; gamma = tanh(g)  (odd)

.q28_mix_pb2_comb:
    ; Delta_eff = Delta * delta_scale; x_out = x + kappa*x + gamma*Delta_eff
    S_FMUL_R            R27, R27, R8,  CTRL_ALU(6)                  ; Delta_eff (odd R27)
    S_FFMA_R            R28, R29, R28, R28, CTRL_ALU(6)             ; x + kappa*x ({29o,28e})
    S_FFMA_R            R28, R37, R27, R28, CTRL_ALU(6)             ; + gamma*Delta_eff ({37o,27o,28e})

    S_IMAD_WIDE_U32_I   R52, R48, 4, R14, CTRL_ALU(6)
    S_STG_E             R52, 0, R28, CTRL_RD(4, 2)
    S_IADD3_I           R48, R48, 512, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_mix_pb2_lp, PRED_PT, CTRL_ALU(5)

.q28_mix_pb_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)

.q28_mix_bypass:
    S_LOP3_R            R20, R12, R14, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R21, R13, R15, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R20, R20, R21, LOP3_OR,  CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R21, R4, 2, CTRL_ALU(1)
    S_MOV_R             R20, R0, CTRL_ALU(6)
.q28_mix_cpy_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R22, R20, 16, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R20, 16, R14, CTRL_ALU(6)
    S_LDG_E_128         R24, R22, 0, CTRL_WR(0, 2)
    S_STG_E_128         R28, 0, R24, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_mix_cpy_lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 3: k_loop_lora_shared_a_add_sm70
;   Matching seventy's LoraGroup: shared u = x @ A_cat^T (rank=16 per target,
;   up to 4 fused targets per launch!) + y_g += scale * B_g @ diag(1+pd+rd) @ u_g
;   into FP32 or FP16 output buffers (row-split OR col-split TP=2 cleanly!).
;
;   grid=(B, 1, 1), block=512 (16w -> 1 warp per rank 0..15!),
;   regs=64 (MaxR<=R61), smem=0x1200 (4.5 KiB: 0x0000 x_tile[1024], 0x1000 u_gated[4][16])
;
;   cbuf0 ABI:
;     0x160 u64 x_va            [B, x_stride] FP32 (flags&1==0) or FP16 (flags&1==1)
;     0x168 u64 A_cat_va        [n_targets*16, Cin] FP32 concatenated lora_a
;     0x170 u64 state_va        Optional ACT_STATE_OFF (!=0 overrides B=[+16])
;     0x178 u32 Cin             Input dim (multiple of 4, arbitrary <= 65536)
;     0x17c u32 x_stride        Input row stride in elements (0 -> Cin)
;     0x180 u32 n_targets       Fused targets in [1..4]
;     0x184 u32 B_imm           Immediate batch (1..8)
;     0x188 u32 pass_idx        Recurrent pass p (1..T-1 if flags&4==0; 0..T-2 if flags&4!=0)
;     0x18c u32 total_passes    Total passes T (<=1 -> bit-exact EXIT, 0 writes unless flags&8!)
;     0x190 u32 table_rows      Effective trained slot count = min(rows, t_max-1) (0 -> 7)
;     0x194 f32 scale           alpha / 16.0f (e.g. 2.0f for alpha=32, r=16)
;     0x198 u32 flags           bit0: 1=x FP16; bit1: 1=y FP16; bit2: 1=0-based pass_idx (unified w/ K1/K2!); bit3: 1=run even if T<=1
;     0x19c u32 reserved        0
;     0x1a0 + g*40 (g=0..3)     Per-target descriptor (40 B each, ends 0x240):
;       +0  u64 y_va            [B, y_stride] FP32 or FP16 in-place accum
;       +8  u64 B_va            [Cout, 16] FP32 lora_b
;       +16 u64 pd_va           Optional [table_rows, 16] FP32 pass_delta (0->0)
;       +24 u64 rd_va           Optional [table_rows, 16] FP32 rem_delta  (0->0)
;       +32 u32 Cout            Output rows for target g (arbitrary >= 1!)
;       +36 u32 y_stride        Output row stride in elements (0 -> Cout)
; ============================================================================

; Helper macro: Gate u_raw (in R16, only lane g*8 active) for target %1 (0..3)
;   and store u_gated[g, wid] into SMEM[0x1000 + g*64 + wid*4] (1 active lane -> 0 BC!).
%macro Q28_LORA_GATE_STORE 1
    %assign _tbase (0x1a0 + (%1) * 40)
    S_ISETP_U32_I       CMP_LE, P0, R6, %1, CTRL_YLD(13)            ; n_targets <= g?
    S_BRA               .q28_lr_gs_skip_%1, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R1, ((%1) * 8), CTRL_ALU(1)     ; lane == g*8
    S_MOV_C0            R44, (_tbase + 16), CTRL_ALU(1)             ; pd_va lo
    S_MOV_C0            R45, (_tbase + 20), CTRL_ALU(1)             ; pd_va hi
    S_MOV_C0            R46, (_tbase + 24), CTRL_ALU(1)             ; rd_va lo
    S_MOV_C0            R47, (_tbase + 28), CTRL_ALU(6)             ; rd_va hi
    S_LOP3_R            R48, R44, R45, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R49, R46, R47, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R48, 0, CTRL_ALU(1)             ; has pd
    S_ISETP_U32_I       CMP_NE, P2, R49, 0, CTRL_ALU(6)             ; has rd
    S_SEL_I             R50, RZ, 1, P0, CTRL_ALU(1)
    S_SEL_I             R51, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R52, RZ, 1, P2, CTRL_ALU(6)
    S_LOP3_R            R51, R50, R51, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R52, R50, R52, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R51, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R52, 0, CTRL_ALU(1)
    S_IADD3_R           R53, R9,  R2, RZ, CTRL_ALU(1)               ; p'*16 + wid
    S_IADD3_R           R54, R10, R2, RZ, CTRL_ALU(6)               ; r'*16 + wid
    S_IMAD_WIDE_U32_I   R44, R53, 4, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R54, 4, R46, CTRL_ALU(6)
    S_MOV_I             R55, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R56, F32_ZERO, CTRL_ALU(6)
    S_LDG_E             R55, R44, 0, CTRL_WR(0, 1), PRED_P1         ; pd (bar 0)
    S_LDG_E             R56, R46, 0, CTRL_WR(1, 2), PRED_P2         ; rd (bar 1)
    S_FADD_I            R55, R55, F32_ONE, CTRL_WAIT(1, 6)          ; 1 + pd
    S_FADD_R            R55, R55, R56, CTRL_WAIT(2, 6)              ; 1 + pd + rd
    S_FMUL_R            R55, R55, R7, CTRL_ALU(6)                   ; scale * gate
    S_FMUL_R            R55, R55, R16, CTRL_ALU(6)                  ; u_gated
    S_SHL_I             R57, R2, 2, CTRL_ALU(6)                     ; wid * 4
    S_STS               R57, (0x1000 + (%1) * 64), R55, CTRL_RD(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)
.q28_lr_gs_skip_%1:
%endmacro

; Helper macro: Accumulate y_g += B_g @ u_gated[g] for target %1 (0..3)
;   4 lanes cooperate per output row -> 8 rows/warp -> 128 rows/CTA/iter!
%macro Q28_LORA_APPLY_TARGET 1
    %assign _tbase (0x1a0 + (%1) * 40)
    S_ISETP_U32_I       CMP_LE, P0, R6, %1, CTRL_YLD(13)
    S_BRA               .q28_lr_ap_skip_%1, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R44, (_tbase + 0),  CTRL_ALU(1)             ; y_va lo
    S_MOV_C0            R45, (_tbase + 4),  CTRL_ALU(1)             ; y_va hi
    S_MOV_C0            R46, (_tbase + 8),  CTRL_ALU(1)             ; B_va lo
    S_MOV_C0            R47, (_tbase + 12), CTRL_ALU(1)             ; B_va hi
    S_MOV_C0            R48, (_tbase + 32), CTRL_ALU(1)             ; Cout
    S_MOV_C0            R49, (_tbase + 36), CTRL_ALU(6)             ; y_stride
    S_ISETP_U32_I       CMP_EQ, P0, R48, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R49, 0, CTRL_YLD(12)
    S_BRA               .q28_lr_ap_skip_%1, PRED_P0, CTRL_ALU(5)
    S_SEL_R             R49, R49, R48, P1, CTRL_ALU(6)              ; y_stride = nz ? y_stride : Cout

    ; Advance y_va by tok * y_stride * (y_fp16 ? 2 : 4)
    S_LOP3_I            R50, R11, 2, LOP3_AND, CTRL_ALU(1)          ; y_fp16 flag
    S_MOV_I             R52, 2, CTRL_ALU(1)                         ; elem_bytes_f16 = 2
    S_IMAD_R            R51, R3, R49, RZ, CTRL_ALU(4)               ; tok * y_stride
    S_ISETP_U32_I       CMP_NE, P3, R50, 0, CTRL_ALU(6)             ; P3 = y_fp16!
    S_SEL_I             R52, R52, 4, P3, CTRL_ALU(6)                ; elem_bytes (2 or 4)
    S_IMAD_WIDE_U32_R   R44, R51, R52, R44, CTRL_ALU(1)             ; y_tok_va (R44:45)

    ; Load u_gated[g, k4*4..+3] ONCE into R24..R27 (0 BC multicast!)
    S_SHL_I             R53, R13, 4, CTRL_ALU(6)                    ; k4 * 16 (R13 = lane&3)
    S_LDS_128           R24, R53, (0x1000 + (%1) * 64), CTRL_WR(0, 2)

    ; row_base = wid * 8; loop += 128 while row_base < Cout
    S_SHL_I             R54, R2, 3, CTRL_WAIT(1, 6)                 ; row_base (wait u_gated!)
.q28_lr_ap_lp_%1:
    S_ISETP_U32_R       CMP_GE, P0, R54, R48, CTRL_YLD(13)
    S_BRA               .q28_lr_ap_skip_%1, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R55, R54, R12, RZ, CTRL_ALU(6)              ; row = row_base + (lane>>2)
    S_ISETP_U32_R       CMP_LT, P0, R55, R48, CTRL_ALU(1)           ; P0 = (row < Cout)
    S_SHL_I             R56, R55, 6, CTRL_ALU(6)                    ; row * 64 (16*4 B)
    S_IADD3_R           R56, R56, R53, RZ, CTRL_ALU(6)              ; + k4 * 16
    S_IMAD_WIDE_U32_I   R58, R56, 1, R46, CTRL_ALU(6)               ; &B_g[row, k4*4]
    S_MOV_I             R28, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R30, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R31, F32_ZERO, CTRL_ALU(6)
    S_LDG_E_128_EF      R28, R58, 0, CTRL_WR(0, 2), PRED_P0
    ; 4-element dot (even*even->odd R33, odd*odd->even R32 -> 0 bank notes!)
    S_FMUL_R            R33, R28, R24, CTRL_WAIT(1, 1)
    S_FMUL_R            R32, R29, R25, CTRL_ALU(4)
    S_FFMA_R            R33, R30, R26, R33, CTRL_ALU(1)
    S_FFMA_R            R32, R31, R27, R32, CTRL_ALU(4)
    S_FADD_R            R32, R32, R33, CTRL_ALU(6)
    ; Quad reduction across k4=0..3 (2 shuffles!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_SHFL_BFLY         R34, R32, 2, CTRL_WR(0, 2)
    S_FADD_R            R32, R32, R34, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R34, R32, 1, CTRL_WR(0, 2)
    S_FADD_R            R32, R32, R34, CTRL_WAIT(1, 6)              ; delta_y in R32

    ; Active writer guard P1 = P0 && (k4 == 0)
    S_SEL_I             R35, RZ, 1, P0, CTRL_ALU(4)
    S_LOP3_R            R35, R35, R13, LOP3_OR, CTRL_ALU(4)         ; 0 iff P0 && k4==0
    S_ISETP_U32_I       CMP_EQ, P1, R35, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R58, R55, R52, R44, CTRL_ALU(6)             ; &y_g[tok, row]
    S_BRA               .q28_lr_ap_f16_%1, PRED_P3, CTRL_ALU(5)

    ; FP32 in-place accumulate
    S_LDG_E             R36, R58, 0, CTRL_WR(1, 2), PRED_P1
    S_FADD_R            R36, R36, R32, CTRL_WAIT(2, 6), PRED_P1
    S_STG_E             R58, 0, R36, CTRL_RD(4, 2), PRED_P1
    S_IADD3_I           R54, R54, 128, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_lr_ap_lp_%1, PRED_PT, CTRL_ALU(5)

    ; FP16 in-place accumulate (HADD2.F32 >= 9c, F2F.F16.F32 stall >= 4c!)
.q28_lr_ap_f16_%1:
    S_MOV_I             R36, 0, CTRL_ALU(4)
    S_LDG_E_U16         R36, R58, 0, CTRL_WR(1, 2), PRED_P1
    S_F16_TO_F32_H0     R37, R36, CTRL_WAIT(2, 9)                   ; >= 9c HADD2.F32!
    S_FADD_R            R37, R37, R32, CTRL_ALU(6)
    S_F2F_F16_F32       R36, R37, CTRL_WR(2, 4)                     ; Phase 2B stall >= 4!
    S_STG_E_U16         R58, 0, R36, CTRL_RD_WAIT(4, 4, 2), PRED_P1
    S_IADD3_I           R54, R54, 128, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_lr_ap_lp_%1, PRED_PT, CTRL_ALU(5)

.q28_lr_ap_skip_%1:
%endmacro

Q28_PAD_256
k_loop_lora_shared_a_add_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..511)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)              ; lane (0..31)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)              ; tok (0..B-1)

    S_MOV_C0            R4,  0x178, CTRL_ALU(1)                     ; Cin
    S_MOV_C0            R5,  0x17c, CTRL_ALU(1)                     ; x_stride
    S_MOV_C0            R6,  0x180, CTRL_ALU(1)                     ; n_targets
    S_MOV_C0            R7,  0x194, CTRL_ALU(1)                     ; scale (alpha/16)
    S_MOV_C0            R11, 0x198, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R16, 0x170, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x174, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x184, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R19, 0x18c, CTRL_ALU(6)                     ; total_passes

    ; T=1 bit-exact bypass (unless flags&8 force-run is set): 0 memory writes!
    S_ISETP_U32_I       CMP_LE, P0, R19, 1, CTRL_ALU(1)
    S_LOP3_I            R21, R11, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R21, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R20, 0, CTRL_ALU(6)
    S_SEL_I             R21, RZ, 1, P0, CTRL_ALU(1)
    S_SEL_I             R22, RZ, 1, P2, CTRL_ALU(6)
    S_LOP3_R            R21, R21, R22, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LDG_E             R18, R16, 16, CTRL_WR(3, 2), PRED_P1

    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P1, R6, 4, CTRL_ALU(6)
    S_SEL_R             R5, R5, R4, P0, CTRL_ALU(1)                 ; x_stride = nz ? x_stride : Cin
    S_SEL_I             R6, R6, 4,  P1, CTRL_WAIT(15, 6)            ; n_targets = min(n, 4); wait bars 0..3

    S_ISETP_U32_I       CMP_LE, P0, R18, 8, CTRL_ALU(6)
    S_SEL_I             R18, R18, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R3, R18, CTRL_ALU(1)            ; tok >= B
    S_ISETP_U32_I       CMP_EQ, P1, R6, 0, CTRL_ALU(1)              ; n_targets == 0
    S_ISETP_U32_I       CMP_EQ, P2, R4, 0, CTRL_YLD(12)             ; Cin == 0
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)                      ; wid = tid >> 5 (0..15)
    S_SHF_R_U32_I       R12, R1, 2, CTRL_ALU(1)                     ; sub_row = lane >> 2 (0..7)
    S_LOP3_I            R13, R1, 3, LOP3_AND, CTRL_ALU(6)           ; k4 = lane & 3 (0..3)

    ; Compute clamped p'*16 (R9) and r'*16 (R10) for pd/rd table indexing
    S_MOV_C0            R20, 0x188, CTRL_ALU(1)                     ; pass_idx
    S_MOV_C0            R21, 0x190, CTRL_ALU(6)                     ; table_rows
    S_ISETP_U32_I       CMP_NE, P0, R21, 0, CTRL_ALU(6)
    S_SEL_I             R21, R21, 7, P0, CTRL_ALU(6)                ; default 7 rows
    S_IADD3_I           R21, R21, -1, RZ, CTRL_ALU(6)               ; max_idx = table_rows - 1

    ; UNIFIED with K1/K2:
    ;   flags & 4 == 0 (default 1-based p): p_raw = max(p-1, 0), r_raw = max(T-1-p, 0)
    ;   flags & 4 != 0 (0-based p_idx):     p_raw = p_idx,       r_raw = max(T-2-p_idx, 0)
    S_LOP3_I            R22, R11, 4, LOP3_AND, CTRL_ALU(1)          ; bit2: 0-based pass_idx
    S_IADD3_I           R23, R20, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_ALU(6)             ; P1 = 0-based
    S_SEL_I             R23, R23, 0, P0, CTRL_ALU(6)                ; max(p-1, 0)
    S_SEL_R             R23, R20, R23, P1, CTRL_ALU(6)              ; p_raw
    S_ISETP_U32_R       CMP_LT, P0, R23, R21, CTRL_ALU(6)
    S_SEL_R             R9,  R23, R21, P0, CTRL_ALU(1)              ; p'

    S_IADD3_I           R24, R20, 1, RZ, CTRL_ALU(1)                ; pass_idx + 1
    S_IADD3_I           R25, R20, 2, RZ, CTRL_ALU(6)                ; pass_idx + 2
    S_SEL_R             R24, R25, R24, P1, CTRL_ALU(6)              ; r_sub = 0-based ? p+2 : p+1
    S_ISUB_R            R25, R19, R24, CTRL_ALU(1)                  ; T - r_sub
    S_ISETP_U32_R       CMP_GT, P0, R19, R24, CTRL_ALU(6)
    S_SEL_I             R25, R25, 0, P0, CTRL_ALU(6)                ; max(T - r_sub, 0)
    S_ISETP_U32_R       CMP_LT, P0, R25, R21, CTRL_ALU(6)
    S_SEL_R             R10, R25, R21, P0, CTRL_ALU(6)              ; r'
    S_SHL_I             R9,  R9,  4, CTRL_ALU(1)                    ; p' * 16
    S_SHL_I             R10, R10, 4, CTRL_ALU(1)                    ; r' * 16

    ; Compute x_tok_va -> R14:15
    S_MOV_C0            R14, 0x160, CTRL_ALU(1)
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_MOV_I             R28, 2, CTRL_ALU(1)                         ; elem_bytes_f16 = 2
    S_LOP3_I            R26, R11, 1, LOP3_AND, CTRL_ALU(4)          ; x_fp16 flag
    S_ISETP_U32_I       CMP_NE, P4, R26, 0, CTRL_ALU(1)             ; P4 = x_fp16
    S_IMAD_R            R27, R3, R5, RZ, CTRL_ALU(6)                ; tok * x_stride
    S_SEL_I             R28, R28, 4, P4, CTRL_ALU(6)                ; x elem bytes (2 or 4)
    S_IMAD_WIDE_U32_R   R14, R27, R28, R14, CTRL_ALU(1)             ; x_tok_va (R14:15)

    ; Precompute A_row_base0 (R44:45) = A_cat_va + wid * Cin * 4, target_stride (R8) = 16 * Cin * 4
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)                     ; A_cat_va lo
    S_MOV_C0            R45, 0x16c, CTRL_ALU(1)                     ; A_cat_va hi
    S_SHL_I             R47, R4, 2, CTRL_ALU(6)                     ; Cin * 4 (odd -> 0 bank note!)
    S_IMAD_WIDE_U32_R   R44, R2, R47, R44, CTRL_ALU(1)              ; &A_cat[wid, 0]
    S_SHL_I             R8,  R47, 4, CTRL_ALU(1)                    ; 16 * Cin * 4

    ; Zero 4 pairs of target accumulators: R16..R23 (even/odd split -> 0 bank notes!)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; t0 even
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; t0 odd
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)                  ; t1 even
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)                  ; t1 odd
    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)                  ; t2 even
    S_MOV_I             R21, F32_ZERO, CTRL_ALU(1)                  ; t2 odd
    S_MOV_I             R22, F32_ZERO, CTRL_ALU(1)                  ; t3 even
    S_MOV_I             R23, F32_ZERO, CTRL_ALU(1)                  ; t3 odd
    S_MOV_I             R40, 0, CTRL_ALU(6)                         ; k_base = 0

    ; ------------------------------------------------------------------------
    ; Step 1: Tiled 1024-elem x load into SMEM[0x0000..0x0FFF] + A_cat dot
    ; ------------------------------------------------------------------------
.q28_lr_kchunk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R4, CTRL_YLD(13)
    S_BRA               .q28_lr_kchunk_dn, PRED_P0, CTRL_ALU(5)

    ; First 256 threads cooperatively load x[k_base + tid*4 .. +3] into SMEM[tid*16]
    S_SHL_I             R41, R0, 2, CTRL_ALU(6)                     ; tid * 4
    S_IADD3_R           R42, R40, R41, RZ, CTRL_ALU(6)              ; k_glob = k_base + tid*4
    S_ISETP_U32_I       CMP_LT, P0, R0, 256, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R42, R4, CTRL_ALU(6)
    S_SEL_I             R43, RZ, 1, P0, CTRL_ALU(1)
    S_SEL_I             R47, RZ, 1, P1, CTRL_ALU(6)
    S_LOP3_R            R43, R43, R47, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R43, 0, CTRL_ALU(1)             ; P1 = tid<256 && k_glob<Cin
    S_LOP3_I            R47, R11, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R47, 0, CTRL_ALU(6)             ; P2 = x_fp16
    S_MOV_I             R32, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R33, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R34, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R35, F32_ZERO, CTRL_ALU(4)
    S_BRA               .q28_lr_xf16_ld, PRED_P2, CTRL_ALU(5)

    ; FP32 x load
    S_IMAD_WIDE_U32_I   R48, R42, 4, R14, CTRL_ALU(6)
    S_LDG_E_128         R32, R48, 0, CTRL_WR(0, 2), PRED_P1
    S_SHL_I             R43, R0, 4, CTRL_WAIT(1, 6)
    S_STS_128           R43, 0x0000, R32, CTRL_RD(4, 2), PRED_P0
    S_BRA               .q28_lr_x_ready, PRED_PT, CTRL_ALU(5)

    ; FP16 x load + HADD2.F32 unpack (>= 9c!)
.q28_lr_xf16_ld:
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R42, 2, R14, CTRL_ALU(6)
    S_LDG_E_64          R28, R48, 0, CTRL_WR(0, 2), PRED_P1
    S_F16_TO_F32_H0     R32, R28, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R33, R28, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R29, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R29, CTRL_ALU(9)                       ; >= 9c HADD2.F32!
    S_SHL_I             R43, R0, 4, CTRL_ALU(6)
    S_STS_128           R43, 0x0000, R32, CTRL_RD(4, 2), PRED_P0

.q28_lr_x_ready:
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; chunk_len (R41) = min(Cin - k_base, 1024)
    S_ISUB_R            R41, R4, R40, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R41, 1024, CTRL_ALU(6)
    S_SEL_I             R41, R41, 1024, P0, CTRL_ALU(1)
    S_SHL_I             R42, R1, 2, CTRL_ALU(6)                     ; j = lane * 4
.q28_lr_j_lp:
    S_ISETP_U32_R       CMP_GE, P0, R42, R41, CTRL_YLD(13)
    S_BRA               .q28_lr_j_dn, PRED_P0, CTRL_ALU(5)

    ; Load x_tile[j..j+3] ONCE from SMEM (0 BC!)
    S_SHL_I             R43, R42, 2, CTRL_ALU(1)                    ; j * 4
    S_IADD3_R           R47, R40, R42, RZ, CTRL_ALU(6)              ; k_glob = k_base + j
    S_LDS_128           R24, R43, 0x0000, CTRL_WR(0, 1)             ; x[0..3] (bar 0)

    ; Target 0 (always active)
    S_IMAD_WIDE_U32_I   R48, R47, 4, R44, CTRL_ALU(6)               ; &A_cat[0*16+wid, k_glob]
    S_LDG_E_128_EF      R28, R48, 0, CTRL_WR(1, 2)                  ; A0 (bar 1)
    S_FFMA_R            R17, R24, R28, R17, CTRL_WAIT(3, 1)         ; wait bars 0,1
    S_FFMA_R            R16, R25, R29, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R30, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R31, R16, CTRL_ALU(4)

    ; Target 1 (if n_targets >= 2)
    S_ISETP_U32_I       CMP_LT, P1, R6, 2, CTRL_YLD(13)
    S_BRA               .q28_lr_j_next, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R50, R8, 1, R48, CTRL_ALU(6)                ; &A_cat[1*16+wid, k_glob]
    S_LDG_E_128_EF      R28, R50, 0, CTRL_WR(1, 2)
    S_FFMA_R            R19, R24, R28, R19, CTRL_WAIT(2, 1)
    S_FFMA_R            R18, R25, R29, R18, CTRL_ALU(4)
    S_FFMA_R            R19, R26, R30, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R27, R31, R18, CTRL_ALU(4)

    ; Target 2 (if n_targets >= 3)
    S_ISETP_U32_I       CMP_LT, P1, R6, 3, CTRL_YLD(13)
    S_BRA               .q28_lr_j_next, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R8, 1, R50, CTRL_ALU(6)
    S_LDG_E_128_EF      R28, R52, 0, CTRL_WR(1, 2)
    S_FFMA_R            R21, R24, R28, R21, CTRL_WAIT(2, 1)
    S_FFMA_R            R20, R25, R29, R20, CTRL_ALU(4)
    S_FFMA_R            R21, R26, R30, R21, CTRL_ALU(1)
    S_FFMA_R            R20, R27, R31, R20, CTRL_ALU(4)

    ; Target 3 (if n_targets >= 4)
    S_ISETP_U32_I       CMP_LT, P1, R6, 4, CTRL_YLD(13)
    S_BRA               .q28_lr_j_next, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R54, R8, 1, R52, CTRL_ALU(6)
    S_LDG_E_128_EF      R28, R54, 0, CTRL_WR(1, 2)
    S_FFMA_R            R23, R24, R28, R23, CTRL_WAIT(2, 1)
    S_FFMA_R            R22, R25, R29, R22, CTRL_ALU(4)
    S_FFMA_R            R23, R26, R30, R23, CTRL_ALU(1)
    S_FFMA_R            R22, R27, R31, R22, CTRL_ALU(4)

.q28_lr_j_next:
    S_IADD3_I           R42, R42, 128, RZ, CTRL_ALU(6)
    S_BRA               .q28_lr_j_lp, PRED_PT, CTRL_ALU(5)
.q28_lr_j_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; done reading x_tile
    S_IADD3_I           R40, R40, 1024, RZ, CTRL_ALU(6)
    S_BRA               .q28_lr_kchunk_lp, PRED_PT, CTRL_ALU(5)

.q28_lr_kchunk_dn:
    ; Combine even/odd accumulators & reduce all 4 targets via 6-shuffle warp_sum4!
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)                  ; u0
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)                  ; u1
    S_FADD_R            R20, R20, R21, CTRL_ALU(1)                  ; u2
    S_FADD_R            R22, R22, R23, CTRL_ALU(6)                  ; u3
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM4_F32   R16, R18, R20, R22, R1, R24, R25, R26, R27

    ; Gate & store u_gated[g, wid] into SMEM[0x1000 + g*64 + wid*4] (0 BC!)
    Q28_LORA_GATE_STORE 0
    Q28_LORA_GATE_STORE 1
    Q28_LORA_GATE_STORE 2
    Q28_LORA_GATE_STORE 3
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Step 2: Accumulate y_g += B_g @ u_gated[g] for g = 0..3
    Q28_LORA_APPLY_TARGET 0
    Q28_LORA_APPLY_TARGET 1
    Q28_LORA_APPLY_TARGET 2
    Q28_LORA_APPLY_TARGET 3

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 4: k_loop_cd_hidden_sm70
;   Zero-parameter Apple LoopCD-Hidden (ref="first" m_0 OR ref="prev" m_{T-2}):
;     Standard (flags&1 == 0):
;       raw = m_T + omega * (m_T - m_ref)
;       h   = raw * sqrt(mean(m_T^2) + 1e-6) / sqrt(mean(raw^2) + 1e-6)
;     Outlier-Guarded (flags&1 != 0, matching loop_guards.py):
;       keep_i = (|m_T[i]| <= outlier_thresh * sqrt(mean(m_T^2) + 1e-6))
;       RMS-match computed over kept channels (+ 1e-6); outlier channels exact m_T!
;   Exact degeneracy guard: if mean(raw^2) <= zero_thresh^2 (unless flags&2), h = m_T.
;   Exact identity: if omega == ±0.0f or m_prev_va == 0, h = m_T bit-exact!
;
;   grid=(B, 1, 1), block=256 (8w), regs=48 (MaxR<=R45), smem=0x100 (256 B)
;
;   cbuf0 ABI:
;     0x160 u64 h_out_va        [B, D] FP32 output (may alias m_t_va)
;     0x168 u64 m_t_va          [B, D] FP32 final pass exit m_T
;     0x170 u64 m_prev_va       [B, D] FP32 reference exit m_ref (m_0 or m_{T-2}; 0 -> identity)
;     0x178 u64 state_va        Optional ACT_STATE_OFF (!=0 overrides B=[+16])
;     0x180 u32 D               Hidden dim (multiple of 4)
;     0x184 u32 B_imm           Immediate batch (1..8)
;     0x188 f32 omega           Contrastive weight (0.15..0.25f; 0.0f -> identity!)
;     0x18c f32 zero_thresh     Degeneracy threshold (0 -> 1e-12f)
;     0x190 f32 outlier_thresh  Outlier RMS multiple when flags&1 (0 -> 8.0f)
;     0x194 u32 flags           bit0=outlier_guard; bit1=disable zero_thresh fallback
; ============================================================================
Q28_PAD_256
k_loop_cd_hidden_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)              ; lane (0..31)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)              ; tok (0..B-1)

    S_MOV_C0            R4,  0x180, CTRL_ALU(1)                     ; D
    S_MOV_C0            R5,  0x188, CTRL_ALU(1)                     ; omega (odd R5)
    S_MOV_C0            R6,  0x18c, CTRL_ALU(1)                     ; zero_thresh
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x184, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R44, 0x194, CTRL_ALU(1)                     ; flags (even R44)
    S_MOV_C0            R45, 0x190, CTRL_ALU(6)                     ; outlier_thresh (odd R45)

    S_LOP3_R            R19, R16, R17, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(12)
    S_LDG_E             R18, R16, 16, CTRL_WR(3, 2), PRED_P0

    S_ISETP_U32_I       CMP_NE, P1, R6, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R45, 0, CTRL_ALU(6)
    S_SEL_I             R6,  R6,  Q28_F32_1E_12, P1, CTRL_ALU(1)
    S_SEL_I             R45, R45, Q28_F32_EIGHT, P2, CTRL_WAIT(15, 6) ; wait bars 0..3

    S_ISETP_U32_I       CMP_LE, P0, R18, 8, CTRL_ALU(6)
    S_SEL_I             R18, R18, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R3, R18, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R4, 0, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)                      ; wid (0..7)

    ; Token pointers: h_out (R8:9), m_t (R10:11), m_prev (R12:13)
    S_MOV_C0            R8,  0x160, CTRL_ALU(1)                     ; h_out_va
    S_MOV_C0            R9,  0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)                     ; m_t_va
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)                     ; m_prev_va
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_IMAD_R            R19, R3, R4, RZ, CTRL_ALU(6)                ; tok * D
    S_LOP3_R            R20, R12, R13, LOP3_OR, CTRL_ALU(1)         ; mp_nz
    S_LOP3_I            R21, R5, 0x7fffffff, LOP3_AND, CTRL_ALU(4)  ; |omega|
    S_IMAD_WIDE_U32_I   R8,  R19, 4, R8,  CTRL_ALU(1)               ; h_out_tok
    S_IMAD_WIDE_U32_I   R10, R19, 4, R10, CTRL_ALU(1)               ; m_t_tok
    S_IMAD_WIDE_U32_I   R12, R19, 4, R12, CTRL_ALU(6)               ; m_prev_tok

    ; Identity bypass if omega == ±0.0f or m_prev_va == 0
    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R20, 0, CTRL_YLD(12)
    S_BRA               .q28_cd_ident, PRED_P0, CTRL_ALU(5)
    S_BRA               .q28_cd_ident, PRED_P1, CTRL_ALU(5)

    ; inv_D -> R7
    S_IADD3_I           R22, R4, Q28_F32_MAGIC_U32, RZ, CTRL_ALU(6)
    S_FADD_I            R22, R22, Q28_F32_NEG_MAGIC_U32, CTRL_ALU(6)
    Q28_RCP_NR          R7, R22, R23

    ; Branch to outlier-guarded path if (flags & 1) != 0
    S_LOP3_I            R22, R44, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .q28_cd_og_start, PRED_P0, CTRL_ALU(5)

    ; ------------------------------------------------------------------------
    ; Standard LoopCD-Hidden path (exact _rms_match(..., eps=1e-6f)!)
    ; ------------------------------------------------------------------------
    S_MOV_I             R14, F32_ZERO, CTRL_ALU(1)                  ; mt2 even
    S_MOV_I             R15, F32_ZERO, CTRL_ALU(1)                  ; mt2 odd
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)                  ; raw2 even
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)                  ; raw2 odd
    S_SHF_R_U32_I       R22, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_MOV_R             R21, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_cd_p1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R22, CTRL_YLD(13)
    S_BRA               .q28_cd_p1_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R38, R21, 16, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R21, 16, R12, CTRL_ALU(6)
    S_LDG_E_128         R24, R38, 0, CTRL_WR(0, 1)                  ; mt[0..3]
    S_LDG_E_128         R28, R40, 0, CTRL_WR(1, 2)                  ; mp[0..3]
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(3, 6)          ; wait bars 0,1
    S_FSUB_R            R28, R24, R28, CTRL_ALU(1)
    S_FSUB_R            R29, R25, R29, CTRL_ALU(1)
    S_FSUB_R            R30, R26, R30, CTRL_ALU(1)
    S_FSUB_R            R31, R27, R31, CTRL_ALU(4)
    S_FFMA_R            R15, R24, R24, R15, CTRL_ALU(1)
    S_FFMA_R            R14, R25, R25, R14, CTRL_ALU(1)
    S_MOV_R             R42, R5, CTRL_ALU(5)
    S_FFMA_R            R32, R5,  R28, R24, CTRL_ALU(1)
    S_FFMA_R            R33, R42, R29, R25, CTRL_ALU(1)
    S_FFMA_R            R34, R5,  R30, R26, CTRL_ALU(1)
    S_FFMA_R            R35, R42, R31, R27, CTRL_ALU(4)
    S_FFMA_R            R15, R26, R26, R15, CTRL_ALU(1)
    S_FFMA_R            R14, R27, R27, R14, CTRL_ALU(1)
    S_FFMA_R            R37, R32, R32, R37, CTRL_ALU(1)
    S_FFMA_R            R36, R33, R33, R36, CTRL_ALU(4)
    S_FFMA_R            R37, R34, R34, R37, CTRL_ALU(1)
    S_FFMA_R            R36, R35, R35, R36, CTRL_ALU(4)
    S_BRA               .q28_cd_p1_lp, PRED_PT, CTRL_ALU(5)
.q28_cd_p1_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R14, R14, R15, CTRL_ALU(1)
    S_FADD_R            R36, R36, R37, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R14, R24
    Q28_WARP_SUM_F32    R36, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x00, R14, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x20, R36, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P0, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R14, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(4)
    S_LDS               R14, R24, 0x00, CTRL_WR(0, 1), PRED_P0
    S_LDS               R36, R24, 0x20, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(3, 6)
    Q28_WARP_SUM_F32    R14, R25
    Q28_WARP_SUM_F32    R36, R25

    ; mean_mt2 (R14), mean_raw2 (R36)
    S_FMUL_R            R14, R14, R7, CTRL_ALU(1)                   ; mean_mt2
    S_FMUL_R            R36, R36, R7, CTRL_ALU(1)                   ; mean_raw2
    S_FMUL_R            R24, R6,  R6, CTRL_ALU(1)                   ; zero_thresh^2
    S_LOP3_I            R25, R44, 2, LOP3_AND, CTRL_ALU(4)          ; disable_zero_guard
    S_ISETP_U32_I       CMP_EQ, P3, R25, 0, CTRL_ALU(1)             ; guard enabled
    S_FSETP_R           CMP_LE, P4, R36, R24, CTRL_ALU(6)           ; mean_raw2 <= thresh^2
    S_SEL_I             R26, RZ, 1, P3, CTRL_ALU(1)
    S_SEL_I             R27, RZ, 1, P4, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R27, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P4, R26, 0, CTRL_ALU(1)             ; P4 = degenerate && guard_on
    ; Exact _rms_match(raw, m_t, eps=1e-6f):
    S_FADD_I            R14, R14, F32_EPS_1E6, CTRL_ALU(1)          ; mean_mt2 + 1e-6f
    S_FADD_I            R36, R36, F32_EPS_1E6, CTRL_YLD(12)         ; mean_raw2 + 1e-6f (P4 ready >=13c!)
    S_BRA               .q28_cd_ident, PRED_P4, CTRL_ALU(5)

    Q28_RSQRT_NR        R28, R36, R30, R31                          ; inv_raw_rms_1e6
    Q28_RSQRT_NR        R29, R14, R30, R31                          ; inv_mt_rms_1e6
    S_FMUL_R            R31, R14, R29, CTRL_ALU(6)                  ; mt_rms_1e6
    S_FMUL_R            R15, R31, R28, CTRL_ALU(6)                  ; scale = mt_rms / raw_rms

    ; Pass 2: out = (mt + omega*(mt - mp)) * scale
    S_MOV_R             R42, R5, CTRL_ALU(1)                        ; omega copy (even R42)
    S_MOV_R             R21, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_cd_p2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R22, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R38, R21, 16, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R21, 16, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R21, 16, R8,  CTRL_ALU(6)              ; &h_out[idx4*4]
    S_LDG_E_128         R24, R38, 0, CTRL_WR(0, 1)                  ; mt
    S_LDG_E_128         R28, R40, 0, CTRL_WR(1, 2)                  ; mp
    S_FSUB_R            R28, R24, R28, CTRL_WAIT(3, 1)              ; wait bars 0,1
    S_FSUB_R            R29, R25, R29, CTRL_ALU(1)
    S_FSUB_R            R30, R26, R30, CTRL_ALU(1)
    S_FSUB_R            R31, R27, R31, CTRL_ALU(4)
    S_FFMA_R            R32, R5,  R28, R24, CTRL_ALU(1)
    S_FFMA_R            R33, R42, R29, R25, CTRL_ALU(1)
    S_FFMA_R            R34, R5,  R30, R26, CTRL_ALU(1)
    S_FFMA_R            R35, R42, R31, R27, CTRL_ALU(4)
    S_FMUL_R            R32, R32, R15, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R15, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R15, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R15, CTRL_ALU(6)
    S_STG_E_128         R36, 0, R32, CTRL_RD(4, 2)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_cd_p2_lp, PRED_PT, CTRL_ALU(5)

    ; ------------------------------------------------------------------------
    ; Outlier-Guarded LoopCD-Hidden path (flags & 1 != 0, matches loop_guards.py)
    ; ------------------------------------------------------------------------
.q28_cd_og_start:
    ; Pass 1a: compute rms(m_t, 1e-6) -> lim (R43) = outlier_thresh * rms(m_t)
    S_MOV_I             R14, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R15, F32_ZERO, CTRL_ALU(1)
    S_SHF_R_U32_I       R22, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_MOV_R             R21, R0, CTRL_ALU(6)
.q28_cd_og_rms_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R22, CTRL_YLD(13)
    S_BRA               .q28_cd_og_rms_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R38, R21, 16, R10, CTRL_ALU(6)
    S_LDG_E_128         R24, R38, 0, CTRL_WR(0, 2)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(1, 6)
    S_FFMA_R            R15, R24, R24, R15, CTRL_ALU(1)
    S_FFMA_R            R14, R25, R25, R14, CTRL_ALU(4)
    S_FFMA_R            R15, R26, R26, R15, CTRL_ALU(1)
    S_FFMA_R            R14, R27, R27, R14, CTRL_ALU(4)
    S_BRA               .q28_cd_og_rms_lp, PRED_PT, CTRL_ALU(5)
.q28_cd_og_rms_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R14, R14, R15, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R14, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x60, R14, CTRL_RD(4, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R14, F32_ZERO, CTRL_ALU(4)
    S_LDS               R14, R24, 0x60, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R14, R25
    S_FMUL_R            R24, R14, R7, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_EPS_1E6, CTRL_ALU(6)          ; mean(mt^2) + 1e-6f
    Q28_RSQRT_NR        R28, R24, R30, R31
    S_FMUL_R            R28, R24, R28, CTRL_ALU(6)                  ; rms(m_t)
    S_FMUL_R            R43, R45, R28, CTRL_ALU(6)                  ; lim (R43, odd)

    ; Pass 1b: reduce kept-channel sum(mt^2), sum(raw^2), cnt_k
    S_MOV_I             R14, F32_ZERO, CTRL_ALU(1)                  ; sum_k_mt2 (even)
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)                  ; sum_k_raw2 (even)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)                  ; cnt_k (even)
    S_MOV_I             R22, F32_ONE,  CTRL_ALU(1)                  ; 1.0f (even)
    S_MOV_R             R21, R0, CTRL_ALU(6)                        ; i = tid
.q28_cd_og_p1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R4, CTRL_YLD(13)
    S_BRA               .q28_cd_og_p1_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R34, R21, 4, R10, CTRL_ALU(1)               ; &mt[i]
    S_IMAD_WIDE_U32_I   R40, R21, 4, R12, CTRL_ALU(6)               ; &mp[i]
    S_LDG_E             R24, R34, 0, CTRL_WR(0, 1)                  ; mt (bar 0, even)
    S_LDG_E             R28, R40, 0, CTRL_WR(1, 2)                  ; mp (bar 1, even)
    S_LOP3_I            R25, R24, 0x7fffffff, LOP3_AND, CTRL_WAIT(1, 6) ; |mt| (wait bar 0, 6c!)
    S_FSETP_R           CMP_LE, P2, R25, R43, CTRL_ALU(1)           ; P2 = keep_mask
    S_FSUB_R            R29, R24, R28, CTRL_WAIT(2, 6)              ; diff (odd, wait bar 1)
    S_FFMA_R            R30, R5,  R29, R24, CTRL_ALU(6)             ; raw (even; P2 ready 13c!)
    S_FFMA_R            R14, R24, R24, R14, CTRL_ALU(1), PRED_P2    ; {24e,14e} -> 0 BC!
    S_FFMA_R            R36, R30, R30, R36, CTRL_ALU(1), PRED_P2    ; {30e,36e} -> 0 BC!
    S_FADD_R            R38, R38, R22, CTRL_ALU(4), PRED_P2         ; cnt_k += 1.0f
    S_IADD3_I           R21, R21, 256, RZ, CTRL_ALU(6)
    S_BRA               .q28_cd_og_p1_lp, PRED_PT, CTRL_ALU(5)
.q28_cd_og_p1_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R14, R24
    Q28_WARP_SUM_F32    R36, R24
    Q28_WARP_SUM_F32    R38, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x00, R14, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x20, R36, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x40, R38, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P0, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R14, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(4)
    S_LDS               R14, R24, 0x00, CTRL_WR(0, 1), PRED_P0
    S_LDS               R36, R24, 0x20, CTRL_WR(1, 1), PRED_P0
    S_LDS               R38, R24, 0x40, CTRL_WR(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(7, 6)
    Q28_WARP_SUM_F32    R14, R25                                    ; sum_k_mt2
    Q28_WARP_SUM_F32    R36, R25                                    ; sum_k_raw2
    Q28_WARP_SUM_F32    R38, R25                                    ; cnt_k

    ; If cnt_k <= 0.0f -> copy m_t -> h_out bit-exact!
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_LE, P4, R38, R26, CTRL_YLD(13)
    S_BRA               .q28_cd_ident, PRED_P4, CTRL_ALU(5)

    Q28_RCP_NR          R27, R38, R29                               ; inv_cnt
    S_FMUL_R            R14, R14, R27, CTRL_ALU(1)                  ; ref_ms
    S_FMUL_R            R36, R36, R27, CTRL_ALU(1)                  ; src_ms
    S_FMUL_R            R24, R6,  R6,  CTRL_ALU(1)                  ; zero_thresh^2
    S_LOP3_I            R25, R44, 2, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P3, R25, 0, CTRL_ALU(1)
    S_FSETP_R           CMP_LE, P4, R36, R24, CTRL_ALU(6)
    S_SEL_I             R26, RZ, 1, P3, CTRL_ALU(1)
    S_SEL_I             R27, RZ, 1, P4, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R27, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P4, R26, 0, CTRL_ALU(1)
    S_FADD_I            R14, R14, F32_EPS_1E6, CTRL_ALU(1)          ; ref_ms + 1e-6f
    S_FADD_I            R36, R36, F32_EPS_1E6, CTRL_YLD(12)         ; src_ms + 1e-6f
    S_BRA               .q28_cd_ident, PRED_P4, CTRL_ALU(5)

    Q28_RSQRT_NR        R28, R36, R30, R31                          ; inv_src_rms
    Q28_RSQRT_NR        R29, R14, R30, R31                          ; inv_ref_rms
    S_FMUL_R            R31, R14, R29, CTRL_ALU(6)                  ; ref_rms
    S_FMUL_R            R15, R31, R28, CTRL_ALU(6)                  ; scale (odd)

    ; Pass 2b: write keep ? (mt + omega*(mt - mp))*scale : mt
    S_MOV_R             R21, R0, CTRL_ALU(6)                        ; i = tid
.q28_cd_og_p2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R4, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R34, R21, 4, R10, CTRL_ALU(1)               ; &mt[i]
    S_IMAD_WIDE_U32_I   R40, R21, 4, R12, CTRL_ALU(1)               ; &mp[i]
    S_IMAD_WIDE_U32_I   R36, R21, 4, R8,  CTRL_ALU(6)               ; &h_out[i]
    S_LDG_E             R24, R34, 0, CTRL_WR(0, 1)                  ; mt
    S_LDG_E             R28, R40, 0, CTRL_WR(1, 2)                  ; mp
    S_LOP3_I            R25, R24, 0x7fffffff, LOP3_AND, CTRL_WAIT(1, 6)
    S_FSETP_R           CMP_LE, P2, R25, R43, CTRL_ALU(1)           ; P2 = keep_mask
    S_FSUB_R            R29, R24, R28, CTRL_WAIT(2, 6)              ; diff (odd)
    S_FFMA_R            R30, R5,  R29, R24, CTRL_ALU(6)             ; raw (even)
    S_FMUL_R            R30, R30, R15, CTRL_ALU(6)                  ; h_scaled (even; P2 ready 19c!)
    S_FSEL_R            R30, R30, R24, P2, CTRL_ALU(6)              ; keep ? h_scaled : mt
    S_STG_E             R36, 0, R30, CTRL_RD(4, 2)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_cd_og_p2_lp, PRED_PT, CTRL_ALU(5)

.q28_cd_ident:
    S_LOP3_R            R20, R8, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R21, R9, R11, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R22, R4, 2, CTRL_ALU(1)
    S_MOV_R             R21, R0, CTRL_ALU(6)
.q28_cd_cpy_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R22, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R38, R21, 16, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R21, 16, R8,  CTRL_ALU(6)
    S_LDG_E_128         R24, R38, 0, CTRL_WR(0, 2)
    S_STG_E_128         R36, 0, R24, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_cd_cpy_lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 5: k_loop_gdn_chase_decay_sm70
;   Ultra-fast CHASE decay-only virtual GDN state bridge for skipped deeper
;   passes when --loop-passes auto runs T < T_max on easy tokens:
;     S_t^{(l,p)}[vh, r, c] = (prod_{t=0}^{B-1} alpha_t^{(l,0)}[vh]) * S_{t-1}^{(l,p)}[vh, r, c]
;
;   grid=(n_vheads*4, n_skip, n_layers), block=256 (8w), regs=48 (MaxR<=R45),
;   smem=0x0 (0 B -> 100% occupancy, 0 bank conflicts, < 0.05 ms for 12 layers!)
;
;   cbuf0 ABI:
;     0x160 u64 ssm_base_va         Base VA of first skipped pass S^{(l0, p_start)}
;     0x168 u64 alpha_va            [n_layers, B, alpha_stride] FP32 alpha[t, vh]
;     0x170 u64 state_va            Optional ACT_STATE_OFF (!=0 overrides B=[+16])
;     0x178 u32 ssm_pass_stride     Byte stride between consecutive skipped passes
;     0x17c u32 ssm_layer_stride    Byte stride between GDN layers (0 -> n_vheads * 65536)
;     0x180 u32 alpha_stride        Row stride of alpha_va in floats (0 -> 64)
;     0x184 u32 alpha_layer_stride  Element stride per layer in alpha_va (0 -> B*alpha_stride)
;     0x188 u32 n_vheads            Local V-heads (24 TP=2 / 48 TP=1; 0 -> 24)
;     0x18c u32 B_imm               Immediate batch (1..8; 0 -> EXIT)
;     0x190 u32 n_skip              Number of skipped passes (0 -> EXIT)
;     0x194 u32 active_mask         Bitmask of initialized skipped slots (if flags&1)
;     0x198 u32 flags               bit0: honor active_mask; bit1: alpha_va is log(alpha)
;     0x19c u32 conv_bytes          Optional 4-tap conv1d bytes/layer (mult of 16; e.g. 61440; 0 -> skip)
;     0x1a0 u64 conv_src_base_va    Optional Pass-0 core GDN conv1d base VA (0 -> skip)
;     0x1a8 u64 conv_dst_base_va    Optional first-skipped-pass conv1d base VA (0 -> skip)
;     0x1b0 u32 conv_pass_stride    Byte stride between skipped passes in conv_dst (e.g. 12*61440)
;     0x1b4 u32 conv_layer_stride   Byte stride between core GDN layers (0 -> conv_bytes)
; ============================================================================
Q28_PAD_256
k_loop_gdn_chase_decay_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)              ; lane (0..31)
    S_S2R               R2,  SR_CTAID_X, CTRL_WR(2, 1)              ; vh*4 + sub
    S_S2R               R3,  SR_CTAID_Y, CTRL_WR(3, 1)              ; skip_idx
    S_S2R               R4,  SR_CTAID_Z, CTRL_WR(4, 1)              ; layer_idx

    S_MOV_C0            R6,  0x170, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R8,  0x188, CTRL_ALU(1)                     ; n_vheads
    S_MOV_C0            R9,  0x18c, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)                     ; n_skip
    S_MOV_C0            R11, 0x198, CTRL_ALU(6)                     ; flags

    S_LOP3_R            R12, R6, R7, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_YLD(12)
    S_LDG_E             R9,  R6, 16, CTRL_WR(5, 2), PRED_P0         ; B (bar 5)

    S_ISETP_U32_I       CMP_NE, P1, R8, 0, CTRL_ALU(6)
    S_SEL_I             R8,  R8, 24, P1, CTRL_WAIT(63, 6)           ; default 24; wait bars 0..5

    ; Clamp B <= 8; unpack vh = cta_x >> 2, sub = cta_x & 3
    S_ISETP_U32_I       CMP_LE, P0, R9, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R5,  R2, 2, CTRL_ALU(1)                     ; vh (0..47)
    S_LOP3_I            R2,  R2, 3, LOP3_AND, CTRL_ALU(4)           ; sub (0..3)
    S_SEL_I             R9,  R9, 8, P0, CTRL_ALU(6)                 ; B = min(B, 8)

    S_ISETP_U32_I       CMP_EQ, P0, R9,  0, CTRL_ALU(1)             ; B == 0
    S_ISETP_U32_I       CMP_EQ, P1, R10, 0, CTRL_ALU(1)             ; n_skip == 0
    S_ISETP_U32_R       CMP_GE, P2, R5,  R8, CTRL_ALU(1)            ; vh >= n_vheads
    S_ISETP_U32_R       CMP_GE, P3, R3,  R10, CTRL_YLD(12)          ; skip_idx >= n_skip
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)

    ; Optional active_mask early exit (flags & 1 != 0 -> test (active_mask >> skip_idx) & 1)
    S_LOP3_I            R12, R11, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_ALU(1)
    S_MOV_C0            R13, 0x194, CTRL_YLD(12)                    ; active_mask
    S_BRA               .q28_ch_mask_chk, PRED_P0, CTRL_ALU(5)
    S_BRA               .q28_ch_mask_ok,  PRED_PT, CTRL_ALU(5)
.q28_ch_mask_chk:
    ; active_mask >> skip_idx (skip_idx in 0..31): SHF_L_U32_R 1 << skip_idx, then AND
    S_MOV_I             R14, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R14, R14, R3, RZ, CTRL_ALU(4)               ; 1 << skip_idx
    S_LOP3_R            R13, R13, R14, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R13, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

.q28_ch_mask_ok:
    ; Compute cumulative decay bar_alpha (R15) across t = 0..B-1
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)                     ; alpha_va lo
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)                     ; alpha_va hi
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)                     ; alpha_stride
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)                     ; alpha_layer_stride
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R13, 0, CTRL_ALU(6)
    S_SEL_I             R12, R12, 64, P0, CTRL_ALU(6)               ; default stride 64
    S_IMAD_R            R14, R9,  R12, RZ, CTRL_ALU(6)              ; B * alpha_stride
    S_SEL_R             R13, R13, R14, P1, CTRL_ALU(6)              ; alpha_layer_stride
    S_IMAD_R            R13, R4,  R13, R5, CTRL_ALU(6)              ; layer*lstride + vh
    S_IMAD_WIDE_U32_I   R6,  R13, 4,   R6, CTRL_ALU(1)              ; &alpha[layer, 0, vh]
    S_SHL_I             R12, R12, 2, CTRL_ALU(1)                    ; alpha_stride * 4 bytes

    S_LOP3_I            R14, R11, 2, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R14, 0, CTRL_ALU(1)             ; P2 = log_alpha mode
    S_MOV_I             R15, F32_ONE,  CTRL_ALU(1)                  ; prod = 1.0f
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(1)                  ; sum_log = 0.0f
    S_MOV_I             R14, 0, CTRL_ALU(6)                         ; t = 0
.q28_ch_alp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R14, R9, CTRL_YLD(13)
    S_BRA               .q28_ch_alp_dn, PRED_P0, CTRL_ALU(5)
    S_LDG_E             R16, R6, 0, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R6, R12, 1, R6, CTRL_WAIT(1, 6)             ; advance ptr (wait bar 0!)
    S_FMUL_R            R15, R15, R16, CTRL_ALU(1)                  ; prod *= a_t
    S_FADD_R            R13, R13, R16, CTRL_ALU(4)                  ; sum += log_a_t
    S_IADD3_I           R14, R14, 1, RZ, CTRL_ALU(6)
    S_BRA               .q28_ch_alp_lp, PRED_PT, CTRL_ALU(5)
.q28_ch_alp_dn:
    S_BRA               .q28_ch_exp_log, PRED_P2, CTRL_ALU(5)
    S_BRA               .q28_ch_scale_s, PRED_PT, CTRL_ALU(5)
.q28_ch_exp_log:
    S_FMUL_I            R13, R13, Q28_F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R15, R13, CTRL_WR(2, 4)
    S_NOP               CTRL_WAIT(4, 2)

.q28_ch_scale_s:
    ; Compute default ssm_layer_stride = n_vheads * 65536 before R8 is reused for wid
    S_SHL_I             R12, R8, 16, CTRL_ALU(1)                    ; n_vheads * 128*128*4
    ; Compute ssm_ptr (R6:7) for (layer_idx, skip_idx, vh, sub*32 + wid*4, lane*4)
    S_SHF_R_U32_I       R8,  R0, 5, CTRL_ALU(1)                     ; wid (0..7)
    S_SHL_I             R2,  R2, 5, CTRL_ALU(6)                     ; sub * 32
    S_IMAD_I            R8,  R8, 4, R2, CTRL_ALU(6)                 ; vc0 = sub*32 + wid*4
    S_IMAD_I            R5,  R5, 128, R8, CTRL_ALU(6)               ; vh*128 + vc0
    S_SHL_I             R5,  R5, 7, CTRL_ALU(6)                     ; (vh*128 + vc0)*128
    S_IMAD_I            R5,  R1, 4, R5, CTRL_ALU(1)                 ; + lane*4 (elem_off)

    S_MOV_C0            R6,  0x160, CTRL_ALU(1)                     ; ssm_base_va lo
    S_MOV_C0            R7,  0x164, CTRL_ALU(1)                     ; ssm_base_va hi
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; ssm_pass_stride
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)                     ; ssm_layer_stride
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_ALU(6)
    S_SEL_R             R11, R11, R12, P0, CTRL_ALU(6)              ; default n_vheads*65536
    S_IMAD_WIDE_U32_R   R6,  R3, R10, R6, CTRL_ALU(6)               ; + skip_idx * pass_stride
    S_IMAD_WIDE_U32_R   R6,  R4, R11, R6, CTRL_ALU(6)               ; + layer_idx * layer_stride
    S_IMAD_WIDE_U32_I   R6,  R5, 4,   R6, CTRL_ALU(6)               ; + elem_off * 4

    ; Stream 4 rows x 4 floats via LDG.E.128.EF -> FMUL bar_alpha -> STG.E.128!
    S_LDG_E_128_EF      R16, R6, 0,    CTRL_WR(0, 1)
    S_LDG_E_128_EF      R20, R6, 512,  CTRL_WR(0, 1)
    S_LDG_E_128_EF      R24, R6, 1024, CTRL_WR(1, 1)
    S_LDG_E_128_EF      R28, R6, 1536, CTRL_WR(1, 2)

    S_FMUL_R            R16, R16, R15, CTRL_WAIT(1, 1)              ; wait bar 0
    S_FMUL_R            R17, R17, R15, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R15, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R15, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R15, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R15, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R15, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R15, CTRL_ALU(6)
    S_STG_E_128         R6, 0,   R16, CTRL_RD(4, 1)
    S_STG_E_128         R6, 512, R20, CTRL_RD(4, 1)

    S_FMUL_R            R24, R24, R15, CTRL_WAIT(2, 1)              ; wait bar 1
    S_FMUL_R            R25, R25, R15, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R15, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R15, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R15, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R15, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R15, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R15, CTRL_ALU(6)
    S_STG_E_128         R6, 1024, R24, CTRL_RD(5, 1)
    S_STG_E_128         R6, 1536, R28, CTRL_RD(5, 2)

    S_NOP               CTRL_WAIT(48, 2)                            ; drain STG bars 4,5

    ; Optional P1-8: Mirror Pass-0 4-tap GDN conv1d ring buffer into skipped pass!
    ; Executed ONLY by cta_x == 0 per (skip_idx, layer_idx), AFTER active_mask check.
    S_S2R               R16, SR_CTAID_X, CTRL_WR(0, 1)              ; cta_x (bar 0)
    S_MOV_C0            R17, 0x19c, CTRL_ALU(1)                     ; conv_bytes
    S_MOV_C0            R18, 0x1a0, CTRL_ALU(1)                     ; conv_src_base_va lo
    S_MOV_C0            R19, 0x1a4, CTRL_ALU(1)                     ; conv_src_base_va hi
    S_MOV_C0            R20, 0x1a8, CTRL_ALU(1)                     ; conv_dst_base_va lo
    S_MOV_C0            R21, 0x1ac, CTRL_ALU(6)                     ; conv_dst_base_va hi
    S_LOP3_R            R22, R18, R19, LOP3_OR, CTRL_ALU(1)         ; src_nz
    S_LOP3_R            R23, R20, R21, LOP3_OR, CTRL_ALU(4)         ; dst_nz
    S_ISETP_U32_I       CMP_NE, P0, R16, 0, CTRL_WAIT(1, 1)         ; cta_x != 0? (wait bar 0)
    S_ISETP_U32_I       CMP_EQ, P1, R17, 0, CTRL_ALU(1)             ; conv_bytes == 0?
    S_ISETP_U32_I       CMP_EQ, P2, R22, 0, CTRL_ALU(1)             ; src == 0?
    S_ISETP_U32_I       CMP_EQ, P3, R23, 0, CTRL_YLD(12)            ; dst == 0?
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_MOV_C0            R22, 0x1b0, CTRL_ALU(1)                     ; conv_pass_stride
    S_MOV_C0            R23, 0x1b4, CTRL_ALU(6)                     ; conv_layer_stride
    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_ALU(6)
    S_SEL_R             R23, R23, R17, P0, CTRL_ALU(6)              ; default layer_stride = conv_bytes
    S_IMAD_WIDE_U32_R   R18, R4, R23, R18, CTRL_ALU(1)              ; src_layer_va ({4e,23o,18e})
    S_IMAD_WIDE_U32_R   R20, R3, R22, R20, CTRL_ALU(6)              ; dst_pass_va  ({3o,22e,20e})
    S_IMAD_WIDE_U32_R   R20, R4, R23, R20, CTRL_ALU(1)              ; dst_layer_va ({4e,23o,20e})
    S_SHL_I             R24, R0, 4, CTRL_ALU(6)                     ; off = tid * 16
.q28_ch_conv_lp:
    S_ISETP_U32_R       CMP_GE, P0, R24, R17, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6,  R24, 1, R18, CTRL_ALU(1)               ; &src[off]
    S_IMAD_WIDE_U32_I   R8,  R24, 1, R20, CTRL_ALU(6)               ; &dst[off]
    S_LDG_E_128_EF      R28, R6,  0, CTRL_WR(0, 2)
    S_STG_E_128         R8,  0, R28, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R24, R24, 4096, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_ch_conv_lp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 6: k_loop_echolock_riccati_sm70
;   Zero-logit-pass EchoLock halting metrics + Riccati contraction damper on
;   L39 core exit states (matching loop_guards.py bit-closely, < 3 us at D=5120!):
;     1. Optional Riccati damper (flags&1 && pass_idx >= min_riccati_pass &&
;        prev_delta_va != 0): if ||m_p - m_{p-1}|| > rho_guard * ||prev_delta||,
;        contracts m_p in-place to m_{p-1} + scale * (m_p - m_{p-1}).
;     2. EchoLock metrics (metrics_out_va != 0): computes outlier-cleaned
;        sr_clean = ||(m_p - m_{p-1})*keep|| / (||m_{p-1}*keep|| + 1e-6),
;        exit_cos = clamp(<m_p, m_{p-1}> / (||m_p||*||m_{p-1}||), -1, 1),
;        rho_hat, and damped_flag -> [B, 4] FP32.
;
;   grid=(B, 1, 1), block=256 (8w), regs=64 (MaxR<=R59), smem=0x200 (512 B)
;
;   cbuf0 ABI:
;     0x160 u64 cur_exit_va      [B, D] FP32 m_p (read/write if Riccati damps)
;     0x168 u64 prev_exit_va     [B, D] FP32 m_{p-1}
;     0x170 u64 prev_delta_va    Optional [B, D] FP32 m_{p-1}-m_{p-2}, or m_{p-2} if flags&4 (0 -> none)
;     0x178 u64 metrics_out_va   Optional [B, 4] FP32 [sr_clean, exit_cos, rho_hat, damped] (0 -> skip)
;     0x180 u64 state_va         Optional ACT_STATE_OFF (!=0 overrides B=[+16])
;     0x188 u32 D                Hidden dim (multiple of 4)
;     0x18c u32 B_imm            Immediate batch (1..8)
;     0x190 u32 pass_idx         Physical pass index p (1..T-1)
;     0x194 u32 min_riccati_pass Minimum pass_idx for Riccati (0 -> 3)
;     0x198 f32 outlier_thresh   Outlier RMS multiple (0 -> 8.0f; ignored if flags&2)
;     0x19c f32 rho_guard        Contraction cap (0 -> 0.58f)
;     0x1a0 u32 flags            bit0=enable Riccati damping; bit1=disable outlier mask; bit2=prev_delta_va holds m_{p-2}
; ============================================================================
Q28_PAD_256
k_loop_echolock_riccati_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)              ; lane (0..31)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)              ; tok (0..B-1)

    S_MOV_C0            R4,  0x188, CTRL_ALU(1)                     ; D
    S_MOV_C0            R6,  0x19c, CTRL_ALU(1)                     ; rho_guard
    S_MOV_C0            R7,  0x1a0, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x184, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x18c, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R45, 0x198, CTRL_ALU(6)                     ; outlier_thresh

    S_LOP3_R            R19, R16, R17, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(12)
    S_LDG_E             R18, R16, 16, CTRL_WR(3, 2), PRED_P0

    S_ISETP_U32_I       CMP_NE, P1, R6,  0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R45, 0, CTRL_ALU(6)
    S_SEL_I             R6,  R6,  Q28_F32_RHO_DEF, P1, CTRL_ALU(1)  ; default 0.58f
    S_SEL_I             R45, R45, Q28_F32_EIGHT,   P2, CTRL_WAIT(15, 6) ; wait bars 0..3

    S_ISETP_U32_I       CMP_LE, P0, R18, 8, CTRL_ALU(6)
    S_SEL_I             R18, R18, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R3, R18, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R4, 0, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    S_SHF_R_U32_I       R2, R0, 5, CTRL_ALU(1)                      ; wid (0..7)

    ; inv_D -> R5 (odd)
    S_IADD3_I           R20, R4, Q28_F32_MAGIC_U32, RZ, CTRL_ALU(6)
    S_FADD_I            R20, R20, Q28_F32_NEG_MAGIC_U32, CTRL_ALU(6)
    Q28_RCP_NR          R5,  R20, R21

    ; Token pointers: cur (R8:9), prev (R10:11), prev_delta (R12:13)
    S_MOV_C0            R8,  0x160, CTRL_ALU(1)
    S_MOV_C0            R9,  0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(1)
    S_IMAD_R            R19, R3, R4, RZ, CTRL_ALU(6)                ; tok * D
    S_LOP3_R            R20, R12, R13, LOP3_OR, CTRL_ALU(1)         ; pd_nz
    S_MOV_I             R14, F32_ZERO, CTRL_ALU(1)                  ; rho_hat = 0.0f
    S_MOV_I             R15, F32_ZERO, CTRL_ALU(1)                  ; damped = 0.0f
    S_IMAD_WIDE_U32_I   R8,  R19, 4, R8,  CTRL_ALU(1)               ; cur_tok_va
    S_IMAD_WIDE_U32_I   R10, R19, 4, R10, CTRL_ALU(1)               ; prev_tok_va
    S_IMAD_WIDE_U32_I   R12, R19, 4, R12, CTRL_ALU(6)               ; prev_delta_tok_va

    ; ------------------------------------------------------------------------
    ; Step 1: Compute rho_hat & optional Riccati contraction if prev_delta_va != 0
    ; ------------------------------------------------------------------------
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_BRA               .q28_er_echo, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R23, R7, 4, LOP3_AND, CTRL_ALU(4)           ; flags & 4: prev_delta_va holds m_{p-2}
    S_ISETP_U32_I       CMP_NE, P3, R23, 0, CTRL_ALU(1)             ; P3 = compute (prev - m_{p-2})
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; sum_d2 even
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; sum_d2 odd
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)                  ; sum_pd2 even
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)                  ; sum_pd2 odd
    S_SHF_R_U32_I       R22, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_MOV_R             R21, R0, CTRL_YLD(12)                       ; idx4 = tid (P3 ready >= 18c!)
.q28_er_r1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R22, CTRL_YLD(13)
    S_BRA               .q28_er_r1_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R21, 16, R8,  CTRL_ALU(1)              ; &cur
    S_IMAD_WIDE_U32_I   R38, R21, 16, R10, CTRL_ALU(1)              ; &prev
    S_IMAD_WIDE_U32_I   R40, R21, 16, R12, CTRL_ALU(6)              ; &pd
    S_LDG_E_128         R24, R36, 0, CTRL_WR(0, 1)                  ; cur (bar 0)
    S_LDG_E_128         R28, R38, 0, CTRL_WR(1, 1)                  ; prev (bar 1)
    S_LDG_E_128         R32, R40, 0, CTRL_WR(2, 2)                  ; pd (bar 2)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(3, 6)          ; wait bars 0,1
    S_FSUB_R            R24, R24, R28, CTRL_ALU(1)                  ; diff[0..3]
    S_FSUB_R            R25, R25, R29, CTRL_ALU(1)
    S_FSUB_R            R26, R26, R30, CTRL_ALU(1)
    S_FSUB_R            R27, R27, R31, CTRL_ALU(4)
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_WAIT(4, 6)         ; wait bar 2
    S_FSUB_R            R32, R28, R32, CTRL_ALU(1), PRED_P3         ; if flags&4: prev - m_{p-2}
    S_FSUB_R            R33, R29, R33, CTRL_ALU(1), PRED_P3
    S_FSUB_R            R34, R30, R34, CTRL_ALU(1), PRED_P3
    S_FSUB_R            R35, R31, R35, CTRL_ALU(4), PRED_P3
    S_FFMA_R            R19, R32, R32, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R33, R33, R18, CTRL_ALU(4)
    S_FFMA_R            R19, R34, R34, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R35, R35, R18, CTRL_ALU(4)
    S_BRA               .q28_er_r1_lp, PRED_PT, CTRL_ALU(5)
.q28_er_r1_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    Q28_WARP_SUM_F32    R18, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x00, R16, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x20, R18, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P0, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x00, CTRL_WR(0, 1), PRED_P0
    S_LDS               R18, R24, 0x20, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(3, 6)
    Q28_WARP_SUM_F32    R16, R25                                    ; sum_d2
    Q28_WARP_SUM_F32    R18, R25                                    ; sum_pd2

    ; n_step (R20) = sqrt(sum_d2), n_prev (R21) = sqrt(sum_pd2)
    S_MOV_I             R24, Q28_F32_1E_36, CTRL_ALU(1)
    S_MOV_I             R25, F32_ONE, CTRL_ALU(1)
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, R16, R24, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P1, R18, R24, CTRL_YLD(12)
    S_FSEL_R            R27, R16, R25, P0, CTRL_ALU(1)
    S_FSEL_R            R28, R18, R25, P1, CTRL_ALU(6)
    Q28_RSQRT_NR        R29, R27, R30, R31
    Q28_RSQRT_NR        R32, R28, R30, R31
    S_FMUL_R            R20, R16, R29, CTRL_ALU(1)
    S_FMUL_R            R21, R18, R32, CTRL_ALU(6)
    S_FSEL_R            R20, R20, R26, P0, CTRL_ALU(1)              ; n_step
    S_FSEL_R            R21, R21, R26, P1, CTRL_ALU(6)              ; n_prev

    ; rho_hat (R14) = (n_prev > 1e-12) ? (n_step / n_prev) : 0.0f
    S_MOV_I             R24, Q28_F32_1E_12, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R21, R24, CTRL_YLD(12)          ; P2 = (n_prev > 1e-12)
    S_FSEL_R            R27, R21, R25, P2, CTRL_ALU(6)              ; safe_np
    Q28_RCP_NR          R28, R27, R30
    S_FMUL_R            R28, R20, R28, CTRL_ALU(6)
    S_FSEL_R            R14, R28, R26, P2, CTRL_ALU(6)              ; rho_hat (R14)

    ; Check Riccati damp trigger: (flags&1) && (pass_idx >= min_riccati_pass) && (n_step > rho_guard * n_prev)
    S_MOV_C0            R29, 0x190, CTRL_ALU(1)                     ; pass_idx
    S_MOV_C0            R30, 0x194, CTRL_ALU(1)                     ; min_riccati_pass
    S_LOP3_I            R31, R7, 1, LOP3_AND, CTRL_ALU(6)           ; flags & 1
    S_ISETP_U32_I       CMP_NE, P0, R30, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R31, 0, CTRL_ALU(6)             ; P1 = damp enabled
    S_SEL_I             R30, R30, 3, P0, CTRL_ALU(6)                ; default min_pass = 3
    S_ISETP_U32_R       CMP_GE, P3, R29, R30, CTRL_ALU(1)           ; P3 = pass_idx >= min_pass
    S_FMUL_R            R32, R6, R21, CTRL_ALU(6)                   ; max_step = rho_guard * n_prev
    S_FSETP_R           CMP_GT, P4, R20, R32, CTRL_ALU(6)           ; P4 = n_step > max_step
    S_SEL_I             R33, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R34, RZ, 1, P3, CTRL_ALU(1)
    S_SEL_I             R35, RZ, 1, P4, CTRL_ALU(6)
    S_LOP3_R            R33, R33, R34, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R33, R33, R35, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R33, 0, CTRL_YLD(13)
    S_BRA               .q28_er_echo, PRED_P0, CTRL_ALU(5)

    ; Damp cur_exit in-place: cur = prev + scale * (cur - prev)
    ;   scale = P2 ? (max_step / max(n_step, 1e-12)) : 0.0f
    S_FMAX_R            R27, R20, R24, CTRL_ALU(6)                  ; max(n_step, 1e-12)
    Q28_RCP_NR          R28, R27, R30
    S_FMUL_R            R28, R32, R28, CTRL_ALU(6)                  ; max_step / n_step
    S_FSEL_R            R23, R28, R26, P2, CTRL_ALU(1)              ; damp_scale (odd R23)
    S_FSEL_R            R14, R6,  R26, P2, CTRL_ALU(1)              ; updated rho_hat
    S_MOV_I             R15, F32_ONE, CTRL_ALU(6)                   ; damped = 1.0f
    S_MOV_R             R20, R23, CTRL_ALU(1)                       ; even copy of damp_scale (R20)
    S_MOV_R             R21, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_er_r2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R22, CTRL_YLD(13)
    S_BRA               .q28_er_r2_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R21, 16, R8,  CTRL_ALU(1)              ; &cur
    S_IMAD_WIDE_U32_I   R38, R21, 16, R10, CTRL_ALU(6)              ; &prev
    S_LDG_E_128         R24, R36, 0, CTRL_WR(0, 1)                  ; cur
    S_LDG_E_128         R28, R38, 0, CTRL_WR(1, 2)                  ; prev
    S_FSUB_R            R24, R24, R28, CTRL_WAIT(3, 1)              ; diff[0..3]
    S_FSUB_R            R25, R25, R29, CTRL_ALU(1)
    S_FSUB_R            R26, R26, R30, CTRL_ALU(1)
    S_FSUB_R            R27, R27, R31, CTRL_ALU(4)
    ; cur_new = prev + scale * diff ({23o,24e,28e} / {20e,25o,29o} -> 0 bank notes!)
    S_FFMA_R            R24, R23, R24, R28, CTRL_ALU(1)
    S_FFMA_R            R25, R20, R25, R29, CTRL_ALU(1)
    S_FFMA_R            R26, R23, R26, R30, CTRL_ALU(1)
    S_FFMA_R            R27, R20, R27, R31, CTRL_ALU(6)
    S_STG_E_128         R36, 0, R24, CTRL_RD(4, 2)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_er_r2_lp, PRED_PT, CTRL_ALU(5)
.q28_er_r2_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ------------------------------------------------------------------------
    ; Step 2: EchoLock metrics (sr_clean, exit_cos, rho_hat, damped)
    ; ------------------------------------------------------------------------
.q28_er_echo:
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)                     ; metrics_out_va lo
    S_MOV_C0            R37, 0x17c, CTRL_ALU(6)                     ; metrics_out_va hi
    S_LOP3_R            R38, R36, R37, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R38, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    ; Pass E1: sum(cur^2), sum(prev^2), sum(cur*prev)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; c2 even
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; c2 odd
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)                  ; p2 even
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)                  ; p2 odd
    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)                  ; pc even
    S_MOV_I             R21, F32_ZERO, CTRL_ALU(1)                  ; pc odd
    S_SHF_R_U32_I       R22, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_MOV_R             R23, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_er_e1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R23, R22, CTRL_YLD(13)
    S_BRA               .q28_er_e1_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R23, 16, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R23, 16, R10, CTRL_ALU(6)
    S_LDG_E_128         R24, R36, 0, CTRL_WR(0, 1)                  ; cur (bar 0)
    S_LDG_E_128         R28, R38, 0, CTRL_WR(1, 2)                  ; prev (bar 1)
    S_IADD3_I           R23, R23, 256, RZ, CTRL_WAIT(1, 6)          ; wait bar 0
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_WAIT(2, 6)         ; wait bar 1
    S_FFMA_R            R19, R28, R28, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R29, R29, R18, CTRL_ALU(4)
    S_FFMA_R            R19, R30, R30, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R31, R31, R18, CTRL_ALU(4)
    S_FFMA_R            R21, R24, R28, R21, CTRL_ALU(1)             ; {24e,28e,21o}
    S_FFMA_R            R20, R25, R29, R20, CTRL_ALU(4)             ; {25o,29o,20e}
    S_FFMA_R            R21, R26, R30, R21, CTRL_ALU(1)
    S_FFMA_R            R20, R27, R31, R20, CTRL_ALU(4)
    S_BRA               .q28_er_e1_lp, PRED_PT, CTRL_ALU(5)
.q28_er_e1_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    Q28_WARP_SUM_F32    R18, R24
    Q28_WARP_SUM_F32    R20, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x40, R16, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x60, R18, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x80, R20, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P0, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R20, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x40, CTRL_WR(0, 1), PRED_P0
    S_LDS               R18, R24, 0x60, CTRL_WR(1, 1), PRED_P0
    S_LDS               R20, R24, 0x80, CTRL_WR(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(7, 6)
    Q28_WARP_SUM_F32    R16, R25                                    ; sum_c2
    Q28_WARP_SUM_F32    R18, R25                                    ; sum_p2
    Q28_WARP_SUM_F32    R20, R25                                    ; sum_pc

    ; lim (R43) = (flags&2) ? +inf : outlier_thresh * sqrt(sum_c2 * inv_D + 1e-6f)
    S_FMUL_R            R24, R16, R5, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_EPS_1E6, CTRL_ALU(6)
    Q28_RSQRT_NR        R28, R24, R30, R31
    S_FMUL_R            R28, R24, R28, CTRL_ALU(6)                  ; rms_cur
    S_FMUL_R            R43, R45, R28, CTRL_ALU(1)                  ; lim candidate
    S_LOP3_I            R25, R7, 2, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, Q28_F32_INF, CTRL_YLD(12)
    S_FSEL_R            R43, R26, R43, P0, CTRL_ALU(1)              ; lim (R43, odd)

    ; exit_cos (R44) = clamp(sum_pc / (norm_c * norm_p), -1, 1); 1.0 if both 0; 0.0 if one 0
    S_MOV_I             R24, Q28_F32_1E_36, CTRL_ALU(1)
    S_MOV_I             R25, F32_ONE, CTRL_ALU(1)
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, R16, R24, CTRL_ALU(1)           ; c_pos
    S_FSETP_R           CMP_GT, P1, R18, R24, CTRL_YLD(12)          ; p_pos
    S_FSEL_R            R27, R16, R25, P0, CTRL_ALU(1)
    S_FSEL_R            R28, R18, R25, P1, CTRL_ALU(6)
    Q28_RSQRT_NR        R29, R27, R30, R31                          ; inv_norm_c
    Q28_RSQRT_NR        R32, R28, R30, R31                          ; inv_norm_p
    S_FMUL_R            R33, R29, R32, CTRL_ALU(6)                  ; inv_nc * inv_np
    S_FMUL_R            R33, R20, R33, CTRL_ALU(6)                  ; raw_cos
    S_MOV_I             R34, Q28_F32_NEG_ONE, CTRL_ALU(6)
    S_FMAX_R            R33, R33, R34, CTRL_ALU(6)
    S_FMIN_R            R33, R33, R25, CTRL_ALU(6)                  ; clamped cos
    ; Resolve zero-norm corner cases: both_pos -> clamped, both_zero -> 1.0, else -> 0.0
    S_SEL_I             R34, RZ, 1, P0, CTRL_ALU(1)                 ; 0 if c_pos else 1
    S_SEL_I             R35, RZ, 1, P1, CTRL_ALU(6)                 ; 0 if p_pos else 1
    S_LOP3_R            R36, R34, R35, LOP3_OR, CTRL_ALU(1)         ; 0 iff both_pos
    S_LOP3_R            R37, R34, R35, LOP3_AND, CTRL_ALU(4)        ; 1 iff both_zero
    S_ISETP_U32_I       CMP_EQ, P2, R36, 0, CTRL_ALU(1)             ; both_pos
    S_ISETP_U32_I       CMP_NE, P3, R37, 0, CTRL_YLD(12)            ; both_zero
    S_FSEL_R            R44, R25, R26, P3, CTRL_ALU(6)              ; both_zero ? 1.0 : 0.0
    S_FSEL_R            R44, R33, R44, P2, CTRL_ALU(6)              ; exit_cos (R44, even)

    ; Pass E2: vectorized LDG.E.128 outlier-cleaned sum_df_clean2 (R16:R17), sum_pf_clean2 (R18:R19)
    ;   Same idx4=tid,tid+256,... mapping as Riccati STG.E.128 -> zero cross-thread global coherence hazard!
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; df2 even
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; df2 odd
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)                  ; pf2 even
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)                  ; pf2 odd
    S_SHF_R_U32_I       R22, R4, 2, CTRL_ALU(1)                     ; D >> 2
    S_MOV_R             R21, R0, CTRL_ALU(6)                        ; idx4 = tid
.q28_er_e2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R21, R22, CTRL_YLD(13)
    S_BRA               .q28_er_e2_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R21, 16, R8,  CTRL_ALU(1)              ; &cur[idx4*4]
    S_IMAD_WIDE_U32_I   R38, R21, 16, R10, CTRL_ALU(6)              ; &prev[idx4*4]
    S_LDG_E_128         R24, R36, 0, CTRL_WR(0, 1)                  ; cur[0..3] (bar 0)
    S_LDG_E_128         R28, R38, 0, CTRL_WR(1, 2)                  ; prev[0..3] (bar 1)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_WAIT(1, 1)          ; wait bar 0
    S_LOP3_I            R32, R24, 0x7fffffff, LOP3_AND, CTRL_ALU(1) ; |cur[0]|
    S_LOP3_I            R33, R25, 0x7fffffff, LOP3_AND, CTRL_ALU(1) ; |cur[1]|
    S_LOP3_I            R34, R26, 0x7fffffff, LOP3_AND, CTRL_ALU(1) ; |cur[2]|
    S_LOP3_I            R35, R27, 0x7fffffff, LOP3_AND, CTRL_ALU(4) ; |cur[3]|
    S_FSETP_R           CMP_LE, P1, R32, R43, CTRL_ALU(1)           ; keep[0]
    S_FSETP_R           CMP_LE, P2, R33, R43, CTRL_ALU(1)           ; keep[1]
    S_FSETP_R           CMP_LE, P3, R34, R43, CTRL_ALU(1)           ; keep[2]
    S_FSETP_R           CMP_LE, P4, R35, R43, CTRL_WAIT(2, 4)       ; keep[3] & wait bar 1
    S_FSUB_R            R24, R24, R28, CTRL_ALU(1)                  ; diff[0]
    S_FSUB_R            R25, R25, R29, CTRL_ALU(1)                  ; diff[1]
    S_FSUB_R            R26, R26, R30, CTRL_ALU(1)                  ; diff[2]
    S_FSUB_R            R27, R27, R31, CTRL_ALU(6)                  ; diff[3]; P1..P4 ready >=13c!
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1), PRED_P1    ; {24e,17o}
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(1), PRED_P2    ; {25o,16e}
    S_FFMA_R            R19, R28, R28, R19, CTRL_ALU(1), PRED_P1    ; {28e,19o}
    S_FFMA_R            R18, R29, R29, R18, CTRL_ALU(4), PRED_P2    ; {29o,18e}
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1), PRED_P3    ; {26e,17o}
    S_FFMA_R            R16, R27, R27, R16, CTRL_ALU(1), PRED_P4    ; {27o,16e}
    S_FFMA_R            R19, R30, R30, R19, CTRL_ALU(1), PRED_P3    ; {30e,19o}
    S_FFMA_R            R18, R31, R31, R18, CTRL_ALU(4), PRED_P4    ; {31o,18e}
    S_BRA               .q28_er_e2_lp, PRED_PT, CTRL_ALU(5)
.q28_er_e2_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    Q28_WARP_SUM_F32    R18, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0xa0, R16, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0xc0, R18, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LT, P0, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0xa0, CTRL_WR(0, 1), PRED_P0
    S_LDS               R18, R24, 0xc0, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(3, 6)
    Q28_WARP_SUM_F32    R16, R25                                    ; sum_df_clean2
    Q28_WARP_SUM_F32    R18, R25                                    ; sum_pf_clean2

    ; sr_clean = ||df_clean|| / (||pf_clean|| + 1e-6f)
    S_MOV_I             R24, Q28_F32_1E_36, CTRL_ALU(1)
    S_MOV_I             R25, F32_ONE, CTRL_ALU(1)
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P0, R16, R24, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P1, R18, R24, CTRL_YLD(12)
    S_FSEL_R            R27, R16, R25, P0, CTRL_ALU(1)
    S_FSEL_R            R28, R18, R25, P1, CTRL_ALU(6)
    Q28_RSQRT_NR        R29, R27, R30, R31
    Q28_RSQRT_NR        R32, R28, R30, R31
    S_FMUL_R            R27, R16, R29, CTRL_ALU(1)
    S_FMUL_R            R28, R18, R32, CTRL_ALU(6)
    S_FSEL_R            R27, R27, R26, P0, CTRL_ALU(1)              ; ||df_clean||
    S_FSEL_R            R28, R28, R26, P1, CTRL_ALU(6)              ; ||pf_clean||
    S_FADD_I            R28, R28, F32_EPS_1E6, CTRL_ALU(6)          ; ||pf_clean|| + 1e-6f
    Q28_RCP_NR          R29, R28, R30
    S_FMUL_R            R32, R27, R29, CTRL_ALU(1)                  ; R32 = sr_clean
    S_MOV_R             R33, R44, CTRL_ALU(1)                       ; R33 = exit_cos
    S_MOV_R             R34, R14, CTRL_ALU(1)                       ; R34 = rho_hat
    S_MOV_R             R35, R15, CTRL_ALU(1)                       ; R35 = damped_flag

    ; Thread 0 writes [sr_clean, exit_cos, rho_hat, damped_flag] to metrics_out_va + tok*16
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)
    S_MOV_C0            R37, 0x17c, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R3, 16, R36, CTRL_ALU(6)               ; &metrics_out[tok*4]
    S_STG_E_128         R36, 0, R32, CTRL_RD(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 7 (Tier-0): k_loop_workspace_entry_v2_sm70
;   80-SM Persistent Cooperative FP16 WorkspaceEntry (22.6x speedup, -94.5 MiB!)
;   - FP16 entry_a [rank, 2*D] & entry_b [D, rank] (LDG.E.64.EF + HADD2.F32)
;   - Strictly FP32 norms, pre-folded/on-the-fly (T,p) gates, tanh(), reductions
;   - Algebraic fusion of sum(s_norm^2) = s_inv_rms^2 * sum((s*ws)^2) -> ONLY
;     2 L2 sense-reversing barriers for v3.1 (3 for v4.1 delta_rms_match)!
;   - 100% resident deadlock-free across 80 GV100 SMs:
;     grid=(n_ctas, 1, 1) [default 80, 1..80], block=256 (8w),
;     regs=64 (MaxR<=R59), smem=0x3C00 (15 KiB <= 16 KiB).
;
;   SMEM layout (0x3C00 = 15,360 B, 0 bank conflicts):
;     0x0000..0x0FFF : z[8][128] f32 (t*512 + r*4)
;     0x1000..0x10FF : warp reduction scratch ([8][8] f32)
;     0x1200..0x121F : s_inv_rms[8] f32
;     0x1220..0x123F : a_inv_rms[8] f32
;     0x1240..0x125F : rms_scale[8] f32
;     0x1260..0x127F : a_rms_1e6[8] f32
;     0x1280..0x129F : delta_scale[8] f32 (1.0f for v3.1; rms_match for v4.1)
;     0x1300..0x130F : [rms_eps, p_off, r_off, 0]
;     0x1400..0x3BFF : Phase 2: acc_smem[8][256] f32 (t*1024 + tid*4)
;                      Phase 3/4: Delta_cta[8][320] f32 (t*1280 + local_c*4)
;
;   L2 coop_scratch_va (16 KiB = 0x4000, 64B-aligned, self-resetting epoch):
;     +0x0000 (64 B)    : barrier header [arr_cnt, epoch, 0, 0]
;     +0x0040 (2560 B)  : part_a2[80][8] f32 (cta*32 + t*4)
;     +0x0A40 (2560 B)  : part_s2[80][8] f32
;     +0x1440 (2560 B)  : part_sw2[80][8] f32 (reused in Phase 3 for part_d2)
;     +0x2840 (4096 B)  : z_global[8][128] f32 (t*512 + r*4)
;
;   cbuf0 ABI:
;     0x160 u64 x_out_va          [B, D] FP32 output (may alias a_va)
;     0x168 u64 a_va              [B, D] FP32 anchor a
;     0x170 u64 s_va              [B, D] FP32 prev pass exit s
;     0x178 u64 wa_va             [D] FP32 norm_a.weight
;     0x180 u64 ws_va             [D] FP32 norm_s.weight
;     0x188 u64 entry_a_fp16_va   [rank, 2*D] FP16 [A_s; A_a]
;     0x190 u64 entry_b_fp16_va   [D, rank] FP16
;     0x198 u64 gs_base_va        [D] or [1] FP32
;     0x1a0 u64 gs_pass_va        Optional [T_max-1, D] FP32
;     0x1a8 u64 gs_rem_va         Optional [T_max-1, D] FP32
;     0x1b0 u64 gm_base_va        [D] or [1] FP32
;     0x1b8 u64 gm_pass_va        Optional [T_max-1, D] FP32
;     0x1c0 u64 gm_rem_va         Optional [T_max-1, D] FP32
;     0x1c8 u64 state_va          Optional ACT_STATE_OFF (B=[+16], mask=[+68])
;     0x1d0 u64 coop_scratch_va   16 KiB L2 barrier/reduction scratch
;     0x1d8 u32 D                 Hidden dim (multiple of 4)
;     0x1dc u32 rank              Low-rank bottleneck (multiple of 4, <= 128)
;     0x1e0 u32 B_imm             Immediate batch (1..8)
;     0x1e4 u32 pass_idx          Recurrent pass p
;     0x1e8 u32 total_passes      Total passes T (<=1 -> 0-barrier bypass!)
;     0x1ec u32 T_max             Trained depth cap (0 -> 8)
;     0x1f0 f32 rms_eps           RMSNorm eps (0 -> 1e-5f)
;     0x1f4 u32 flags             bit0=scalar; bit1=0-based; bit2=v4.1 delta_rms_match;
;                                 bit3=prefolded gates; bit7=read active_mask from state[+68]
;     0x1f8 u32 n_ctas            Active cooperative CTAs (0 -> 80, max 80)
;     0x1fc u32 active_mask_imm   Per-slot CDB mask (0 -> 0xFF)
; ============================================================================
Q28_PAD_256
k_loop_workspace_entry_v2_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)              ; lane (0..31)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)              ; cta_id (0..n_ctas-1)

    S_MOV_C0            R4,  0x1d8, CTRL_ALU(1)                     ; D
    S_MOV_C0            R5,  0x1dc, CTRL_ALU(1)                     ; rank
    S_MOV_C0            R6,  0x1e0, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R7,  0x1f8, CTRL_ALU(1)                     ; n_ctas
    S_MOV_C0            R8,  0x1fc, CTRL_ALU(1)                     ; active_mask_imm
    S_MOV_C0            R11, 0x1f4, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R12, 0x1d0, CTRL_ALU(1)                     ; coop_scratch_va lo
    S_MOV_C0            R13, 0x1d4, CTRL_ALU(1)                     ; coop_scratch_va hi
    S_MOV_C0            R16, 0x1c8, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x1cc, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x1e8, CTRL_ALU(1)                     ; total_passes
    S_MOV_C0            R19, 0x1f0, CTRL_ALU(6)                     ; rms_eps

    ; Resolve dynamic B & optional active_mask from state_va
    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_ALU(1)             ; has state_va
    S_LOP3_I            R21, R11, 128, LOP3_AND, CTRL_ALU(4)        ; flags & 128
    S_ISETP_U32_I       CMP_NE, P1, R21, 0, CTRL_ALU(6)             ; read mask from state
    S_SEL_I             R22, RZ, 1, P0, CTRL_ALU(6)
    S_SEL_I             R22, R22, 1, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(12)            ; P1 = state!=0 && flags&128
    S_LDG_E             R6,  R16, 16, CTRL_WR(3, 1), PRED_P0        ; B (bar 3)
    S_LDG_E             R8,  R16, 68, CTRL_WR(4, 2), PRED_P1        ; active_mask (bar 4)

    ; Defaults: n_ctas=80 (clamped <=80), rms_eps=1e-5f, active_mask=0xFF if 0 && !P1
    S_ISETP_U32_I       CMP_NE, P2, R7, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R19, 0, CTRL_ALU(6)
    S_SEL_I             R7,  R7,  80, P2, CTRL_ALU(1)
    S_SEL_I             R19, R19, Q28_F32_EPS_1E5, P3, CTRL_WAIT(31, 6) ; wait bars 0..4
    S_ISETP_U32_I       CMP_LE, P2, R7, 80, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P3, R6, 8,  CTRL_ALU(6)
    S_SEL_I             R7,  R7,  80, P2, CTRL_ALU(1)
    S_SEL_I             R6,  R6,  8,  P3, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1fc, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R23, 0, CTRL_ALU(6)
    S_SEL_I             R23, R23, 0xff, P2, CTRL_ALU(6)
    S_SEL_R             R8,  R8,  R23, P1, CTRL_ALU(1)

    ; Guard: cta_id < n_ctas, B > 0, D > 0, rank <= 128
    S_SHF_R_U32_I       R2,  R0, 5, CTRL_ALU(1)                     ; wid (0..7)
    S_ISETP_U32_R       CMP_GE, P0, R3, R7, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R6, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R4, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P4, R5, 128, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P4, CTRL_ALU(4)

    ; Compute CTA channel slice [c_start (R14), c_len (R15)] (multiples of 4)
    ; chunks_per_cta = floor(((D>>2) + n_ctas - 1) / n_ctas); d_cta = chunks_per_cta << 2
    S_SHF_R_U32_I       R20, R4, 2, CTRL_ALU(6)                     ; D4 = D >> 2
    S_IADD3_R           R20, R20, R7, RZ, CTRL_ALU(6)               ; D4 + n_ctas
    S_IADD3_I           R20, R20, -1, RZ, CTRL_ALU(6)               ; D4 + n_ctas - 1
    Q28_FLOOR_DIV_U32   R21, R20, R7, R22, R23, R24                 ; chunks_per_cta
    S_SHL_I             R21, R21, 2, CTRL_ALU(6)                    ; d_cta
    S_IMAD_R            R14, R3, R21, RZ, CTRL_ALU(6)               ; cta_id * d_cta
    S_ISETP_U32_R       CMP_LT, P0, R14, R4, CTRL_ALU(6)
    S_SEL_R             R14, R14, R4, P0, CTRL_ALU(6)               ; c_start = min(..., D)
    S_IADD3_R           R22, R14, R21, RZ, CTRL_ALU(6)              ; c_start + d_cta
    S_ISETP_U32_R       CMP_LT, P0, R22, R4, CTRL_ALU(6)
    S_SEL_R             R22, R22, R4, P0, CTRL_ALU(6)               ; c_end = min(..., D)
    S_ISUB_R            R15, R22, R14, CTRL_ALU(6)                  ; c_len = c_end - c_start

    ; T <= 1 bit-exact bypass (0 grid barriers!)
    S_ISETP_U32_I       CMP_LE, P0, R18, 1, CTRL_YLD(13)
    S_BRA               .k1v2_bypass, PRED_P0, CTRL_ALU(5)

    ; Uniform coop_scratch_va != 0 guard (arbitrary c_len supported via SMEM fast path + fallback!)
    S_LOP3_R            R20, R12, R13, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R20, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    ; Read initial self-resetting barrier epoch from coop_scratch_va[+4] -> R10
    Q28_LDG_E_128_STRONG_GPU R24, R12, 0, CTRL_WR(0, 2)
    ; Compute inv_D = 1.0f / float(D) -> R9
    S_IADD3_I           R20, R4, Q28_F32_MAGIC_U32, RZ, CTRL_ALU(6)
    S_FADD_I            R20, R20, Q28_F32_NEG_MAGIC_U32, CTRL_ALU(6)
    Q28_RCP_NR          R9, R20, R21
    S_MOV_R             R10, R25, CTRL_WAIT(1, 6)                   ; my_epoch (wait bar 0!)

    ; Persist rms_eps to SMEM[0x1300]
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(12)
    S_STS               RZ, 0x1300, R19, CTRL_RD(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)

    ; ------------------------------------------------------------------------
    ; Phase 1: Per-CTA Partial Sums (sum_a2, sum_s2, sum_sw2) on [c_start, c_end)
    ; ------------------------------------------------------------------------
    S_SHF_R_U32_I       R21, R15, 2, CTRL_ALU(1)                    ; c_len4 = c_len >> 2
    S_MOV_C0            R44, 0x180, CTRL_ALU(1)                     ; ws_va lo
    S_MOV_C0            R45, 0x184, CTRL_ALU(6)                     ; ws_va hi
    S_IMAD_WIDE_U32_I   R44, R14, 4, R44, CTRL_ALU(1)               ; &ws[c_start]
    S_MOV_I             R41, 0, CTRL_ALU(6)                         ; t = 0 (odd R41 -> 0 bank note!)
.k1v2_p1_tok_lp:
    S_ISETP_U32_R       CMP_GE, P0, R41, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p1_dn, PRED_P0, CTRL_ALU(5)

    ; Check active_mask bit t (all threads uniform)
    S_MOV_I             R22, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R22, R22, R41, RZ, CTRL_ALU(4)
    S_LOP3_R            R22, R8, R22, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p1_tok_nxt, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R46, 0x168, CTRL_ALU(1)                     ; a_va
    S_MOV_C0            R47, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)                     ; s_va
    S_MOV_C0            R49, 0x174, CTRL_ALU(1)
    S_IMAD_R            R22, R41, R4, R14, CTRL_ALU(6)              ; t*D + c_start ({41o,4e,14e})
    S_IMAD_WIDE_U32_I   R46, R22, 4, R46, CTRL_ALU(1)               ; &a[t, c_start]
    S_IMAD_WIDE_U32_I   R48, R22, 4, R48, CTRL_ALU(1)               ; &s[t, c_start]
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; sum_a2_e
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; sum_a2_o
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)                  ; sum_s2_e
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)                  ; sum_s2_o
    S_MOV_I             R50, F32_ZERO, CTRL_ALU(1)                  ; sum_sw2_e
    S_MOV_I             R51, F32_ZERO, CTRL_ALU(1)                  ; sum_sw2_o
    S_MOV_R             R20, R0, CTRL_ALU(6)                        ; idx4 = tid
.k1v2_p1_k_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .k1v2_p1_k_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R20, 16, R46, CTRL_ALU(1)              ; &a
    S_IMAD_WIDE_U32_I   R54, R20, 16, R48, CTRL_ALU(1)              ; &s
    S_IMAD_WIDE_U32_I   R56, R20, 16, R44, CTRL_ALU(6)              ; &ws
    S_LDG_E_128         R24, R52, 0, CTRL_WR(0, 1)                  ; a[0..3]  (bar 0)
    S_LDG_E_128         R28, R54, 0, CTRL_WR(1, 1)                  ; s[0..3]  (bar 1)
    S_LDG_E_128         R32, R56, 0, CTRL_WR(2, 2)                  ; ws[0..3] (bar 2)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_WAIT(1, 6)          ; wait bar 0
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_WAIT(2, 6)         ; wait bar 1
    S_FFMA_R            R19, R28, R28, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R29, R29, R18, CTRL_ALU(4)
    S_FFMA_R            R19, R30, R30, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R31, R31, R18, CTRL_WAIT(4, 6)         ; wait bar 2
    S_FMUL_R            R36, R28, R32, CTRL_ALU(1)                  ; sw0 (even)
    S_FMUL_R            R37, R29, R33, CTRL_ALU(1)                  ; sw1 (odd)
    S_FMUL_R            R38, R30, R34, CTRL_ALU(1)                  ; sw2 (even)
    S_FMUL_R            R39, R31, R35, CTRL_ALU(6)                  ; sw3 (odd)
    S_FFMA_R            R51, R36, R36, R51, CTRL_ALU(1)             ; {36e,36e,51o}
    S_FFMA_R            R50, R37, R37, R50, CTRL_ALU(4)             ; {37o,37o,50e}
    S_FFMA_R            R51, R38, R38, R51, CTRL_ALU(1)
    S_FFMA_R            R50, R39, R39, R50, CTRL_ALU(4)
    S_BRA               .k1v2_p1_k_lp, PRED_PT, CTRL_ALU(5)
.k1v2_p1_k_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)                  ; sum_a2
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)                  ; sum_s2
    S_FADD_R            R50, R50, R51, CTRL_ALU(6)                  ; sum_sw2
    Q28_WARP_SUM_F32    R16, R24
    Q28_WARP_SUM_F32    R18, R24
    Q28_WARP_SUM_F32    R50, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)                    ; wid * 4
    S_STS               R24, 0x1000, R16, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x1020, R18, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x1040, R50, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Warp 0 reduces 8 warps and thread 0 writes partials to L2 scratch
    S_ISETP_U32_I       CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p1_tok_sync, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R50, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x1000, CTRL_WR(0, 1), PRED_P1
    S_LDS               R18, R24, 0x1020, CTRL_WR(1, 1), PRED_P1
    S_LDS               R50, R24, 0x1040, CTRL_WR(2, 2), PRED_P1
    S_NOP               CTRL_WAIT(7, 6)
    Q28_WARP_SUM_F32    R16, R25
    Q28_WARP_SUM_F32    R18, R25
    Q28_WARP_SUM_F32    R50, R25
    S_SHL_I             R25, R3, 5, CTRL_ALU(1)                     ; cta_id * 32
    S_SHL_I             R26, R41, 2, CTRL_ALU(6)                    ; t * 4
    S_IADD3_R           R25, R25, R26, RZ, CTRL_ALU(1)              ; cta*32 + t*4
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R25, 1, R12, CTRL_YLD(12)              ; scratch + cta*32 + t*4
    Q28_STG_E_STRONG_GPU R52, 0x0040, R16, CTRL_RD(4, 1), PRED_P1
    Q28_STG_E_STRONG_GPU R52, 0x0a40, R18, CTRL_RD(4, 1), PRED_P1
    Q28_STG_E_STRONG_GPU R52, 0x1440, R50, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(48, 1)
.k1v2_p1_tok_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
.k1v2_p1_tok_nxt:
    S_IADD3_I           R41, R41, 1, RZ, CTRL_ALU(6)
    S_BRA               .k1v2_p1_tok_lp, PRED_PT, CTRL_ALU(5)

.k1v2_p1_dn:
    ; === GRID BARRIER #1 ===
    Q28_GRID_BARRIER    R12, R7, R10, R0, R24, k1v2_b1

    ; ------------------------------------------------------------------------
    ; Phase 2a: All CTAs reduce n_ctas partials (warp wid -> token t=wid!)
    ; ------------------------------------------------------------------------
    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p2a_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R22, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R22, R22, R2, RZ, CTRL_ALU(4)
    S_LOP3_R            R22, R8, R22, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p2a_dn, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R50, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R26, R2, 2, CTRL_ALU(1)                     ; wid * 4
    S_MOV_R             R20, R1, CTRL_ALU(6)                        ; c = lane
.k1v2_p2a_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R7, CTRL_YLD(13)
    S_BRA               .k1v2_p2a_red, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R24, R20, 5, CTRL_ALU(6)                    ; c * 32
    S_IADD3_R           R24, R24, R26, RZ, CTRL_ALU(6)              ; c*32 + wid*4
    S_IMAD_WIDE_U32_I   R52, R24, 1, R12, CTRL_ALU(6)
    Q28_LDG_E_STRONG_GPU R28, R52, 0x0040, CTRL_WR(0, 1)
    Q28_LDG_E_STRONG_GPU R29, R52, 0x0a40, CTRL_WR(1, 1)
    Q28_LDG_E_STRONG_GPU R30, R52, 0x1440, CTRL_WR(2, 2)
    S_IADD3_I           R20, R20, 32, RZ, CTRL_WAIT(1, 6)
    S_FADD_R            R16, R16, R28, CTRL_WAIT(2, 6)
    S_FADD_R            R18, R18, R29, CTRL_WAIT(4, 6)
    S_FADD_R            R50, R50, R30, CTRL_ALU(6)
    S_BRA               .k1v2_p2a_lp, PRED_PT, CTRL_ALU(5)
.k1v2_p2a_red:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24                                    ; total sum_a2
    Q28_WARP_SUM_F32    R18, R24                                    ; total sum_s2
    Q28_WARP_SUM_F32    R50, R24                                    ; total sum_sw2
    S_LDS               R31, RZ, 0x1300, CTRL_WR(0, 2)              ; rms_eps
    S_FMUL_R            R24, R16, R9, CTRL_ALU(1)                   ; mean_a2
    S_FMUL_R            R25, R18, R9, CTRL_WAIT(1, 6)               ; mean_s2 (wait rms_eps)
    S_FADD_I            R28, R24, F32_EPS_1E6, CTRL_ALU(1)          ; mean_a2 + 1e-6
    S_FADD_R            R24, R24, R31, CTRL_ALU(1)                  ; mean_a2 + eps
    S_FADD_R            R25, R25, R31, CTRL_ALU(6)                  ; mean_s2 + eps
    Q28_RSQRT_NR        R32, R24, R36, R37                          ; a_inv_rms
    Q28_RSQRT_NR        R33, R25, R36, R37                          ; s_inv_rms
    Q28_RSQRT_NR        R34, R28, R36, R37                          ; a_inv_rms_1e6
    S_FMUL_R            R34, R28, R34, CTRL_ALU(1)                  ; a_rms_1e6
    S_FMUL_R            R35, R33, R33, CTRL_ALU(6)                  ; s_inv_rms^2
    S_FMUL_R            R35, R35, R50, CTRL_ALU(6)                  ; sum(s_norm^2)
    S_FMUL_R            R35, R35, R9,  CTRL_ALU(6)                  ; mean(s_norm^2)
    S_FADD_I            R35, R35, F32_EPS_1E6, CTRL_ALU(6)          ; + 1e-6
    Q28_RSQRT_NR        R38, R35, R36, R37                          ; s_norm_inv_rms_1e6
    S_FMUL_R            R38, R34, R38, CTRL_ALU(1)                  ; rms_scale
    S_MOV_I             R39, F32_ONE,  CTRL_ALU(1)                  ; default delta_scale=1.0
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_YLD(12)
    S_STS               R26, 0x1200, R33, CTRL_RD(4, 1), PRED_P1    ; s_inv_rms[wid]
    S_STS               R26, 0x1220, R32, CTRL_RD(4, 1), PRED_P1    ; a_inv_rms[wid]
    S_STS               R26, 0x1240, R38, CTRL_RD(4, 1), PRED_P1    ; rms_scale[wid]
    S_STS               R26, 0x1260, R34, CTRL_RD(4, 1), PRED_P1    ; a_rms_1e6[wid]
    S_STS               R26, 0x1280, R39, CTRL_RD(5, 2), PRED_P1    ; delta_scale[wid]
    S_NOP               CTRL_WAIT(48, 1)
.k1v2_p2a_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ------------------------------------------------------------------------
    ; Phase 2b: Cooperative FP16 A_e GEMV across all 80 CTAs (register-shared B=1..8!)
    ;   Each CTA owns rows r = cta_id, cta_id + n_ctas, ... < rank
    ; ------------------------------------------------------------------------
    S_MOV_R             R40, R3, CTRL_ALU(6)                        ; r = cta_id
.k1v2_p2b_r_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R5, CTRL_YLD(13)
    S_BRA               .k1v2_p2b_dn, PRED_P0, CTRL_ALU(5)

    ; Zero acc_smem[0..B-1][tid] at 0x1400 + t*1024 + tid*4
    S_SHL_I             R42, R0, 2, CTRL_ALU(1)                     ; tid * 4
    S_MOV_I             R41, 0, CTRL_ALU(6)                         ; t = 0
.k1v2_p2b_z_lp:
    S_ISETP_U32_R       CMP_GE, P0, R41, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p2b_z_dn, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R43, R41, 10, CTRL_ALU(6)                   ; t * 1024
    S_IADD3_R           R43, R43, R42, RZ, CTRL_ALU(6)
    S_STS               R43, 0x1400, RZ, CTRL_RD(4, 2)
    S_IADD3_I           R41, R41, 1, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k1v2_p2b_z_lp, PRED_PT, CTRL_ALU(5)
.k1v2_p2b_z_dn:

    ; Compute row_s_base = entry_a_fp16_va + r*(2*D)*2, row_a_base = row_s + D*2
    S_MOV_C0            R44, 0x188, CTRL_ALU(1)
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)
    S_SHL_I             R47, R4, 2, CTRL_ALU(1)                     ; 2*D*2 = D*4 bytes (odd R47 -> 0 bank note!)
    S_SHL_I             R46, R4, 1, CTRL_ALU(6)                     ; D*2 bytes
    S_IMAD_WIDE_U32_R   R44, R40, R47, R44, CTRL_ALU(6)             ; row_s_base ({40e,47o,44e})
    S_IMAD_WIDE_U32_I   R48, R46, 1, R44, CTRL_ALU(1)               ; row_a_base
    S_SHL_I             R41, R0, 2, CTRL_ALU(6)                     ; k = tid * 4
.k1v2_p2b_k_lp:
    S_ISETP_U32_R       CMP_GE, P0, R41, R4, CTRL_YLD(13)
    S_BRA               .k1v2_p2b_k_dn, PRED_P0, CTRL_ALU(5)

    ; Load ws[k..k+3], wa[k..k+3], A_s_fp16[r, k..k+3], A_a_fp16[r, k..k+3] ONCE!
    S_MOV_C0            R50, 0x180, CTRL_ALU(1)                     ; ws_va
    S_MOV_C0            R51, 0x184, CTRL_ALU(1)
    S_MOV_C0            R52, 0x178, CTRL_ALU(1)                     ; wa_va
    S_MOV_C0            R53, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R41, 4, R50, CTRL_ALU(1)               ; &ws[k]
    S_IMAD_WIDE_U32_I   R52, R41, 4, R52, CTRL_ALU(1)               ; &wa[k]
    S_IMAD_WIDE_U32_I   R54, R41, 2, R44, CTRL_ALU(1)               ; &A_s[r,k]
    S_IMAD_WIDE_U32_I   R56, R41, 2, R48, CTRL_ALU(6)               ; &A_a[r,k]
    S_LDG_E_64_EF       R20, R54, 0, CTRL_WR(0, 1)                  ; A_s packed (bar 0)
    S_LDG_E_64_EF       R22, R56, 0, CTRL_WR(1, 1)                  ; A_a packed (bar 1)
    S_LDG_E_128         R32, R50, 0, CTRL_WR(2, 1)                  ; ws (bar 2)
    S_LDG_E_128         R36, R52, 0, CTRL_WR(3, 2)                  ; wa (bar 3)
    ; Unpack A_s -> R24..R27, A_a -> R28..R31 (HADD2.F32 >= 9c!)
    S_NOP               CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R24, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R21, CTRL_WAIT(2, 1)                   ; wait bar 1 (A_a)
    S_F16_TO_F32_H0     R28, R22, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R22, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R23, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R23, CTRL_WAIT(4, 9)                   ; wait bar 2 (ws) + 9c!
    S_FMUL_R            R24, R24, R32, CTRL_ALU(1)                  ; ws*A_s[0..3]
    S_FMUL_R            R25, R25, R33, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R34, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R35, CTRL_WAIT(8, 6)              ; wait bar 3 (wa)
    S_FMUL_R            R28, R28, R36, CTRL_ALU(1)                  ; wa*A_a[0..3]
    S_FMUL_R            R29, R29, R37, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R38, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R39, CTRL_ALU(6)

    ; Inner token loop t = 0..B-1 reusing R24..R31 in registers!
    S_MOV_I             R43, 0, CTRL_ALU(6)                         ; t = 0
.k1v2_p2b_t_lp:
    S_ISETP_U32_R       CMP_GE, P1, R43, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p2b_t_dn, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R20, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R20, R20, R43, RZ, CTRL_ALU(4)
    S_LOP3_R            R20, R8, R20, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R20, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p2b_t_nxt, PRED_P1, CTRL_ALU(5)

    S_MOV_C0            R50, 0x170, CTRL_ALU(1)                     ; s_va
    S_MOV_C0            R51, 0x174, CTRL_ALU(1)
    S_MOV_C0            R52, 0x168, CTRL_ALU(1)                     ; a_va
    S_MOV_C0            R53, 0x16c, CTRL_ALU(1)
    S_IMAD_R            R20, R43, R4, R41, CTRL_ALU(1)              ; t*D + k
    S_SHL_I             R21, R43, 2, CTRL_ALU(1)                    ; t * 4
    S_SHL_I             R22, R43, 10, CTRL_ALU(6)                   ; t * 1024
    S_IADD3_R           R22, R22, R42, RZ, CTRL_ALU(1)              ; t*1024 + tid*4
    S_IMAD_WIDE_U32_I   R50, R20, 4, R50, CTRL_ALU(1)               ; &s[t, k]
    S_IMAD_WIDE_U32_I   R52, R20, 4, R52, CTRL_ALU(6)               ; &a[t, k]
    S_LDG_E_128         R32, R50, 0, CTRL_WR(0, 1)                  ; s (bar 0)
    S_LDG_E_128         R36, R52, 0, CTRL_WR(1, 1)                  ; a (bar 1)
    S_LDS               R54, R21, 0x1200, CTRL_WR(2, 1)             ; s_inv_rms[t] (bar 2)
    S_LDS               R55, R21, 0x1220, CTRL_WR(3, 1)             ; a_inv_rms[t] (bar 3)
    S_LDS               R56, R22, 0x1400, CTRL_WR(4, 2)             ; acc_old (bar 4)
    ; dot_s (R17 odd, R16 even) & dot_a (R19 odd, R18 even) -> 0 bank notes!
    S_FMUL_R            R17, R24, R32, CTRL_WAIT(1, 1)              ; wait bar 0 (s)
    S_FMUL_R            R16, R25, R33, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R34, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R35, R16, CTRL_WAIT(2, 4)         ; wait bar 1 (a)
    S_FMUL_R            R19, R28, R36, CTRL_ALU(1)
    S_FMUL_R            R18, R29, R37, CTRL_ALU(4)
    S_FFMA_R            R19, R30, R38, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R31, R39, R18, CTRL_ALU(4)
    S_FADD_R            R17, R16, R17, CTRL_ALU(1)                  ; dot_s (odd R17)
    S_FADD_R            R18, R18, R19, CTRL_WAIT(28, 6)             ; dot_a (even R18, wait bars 2,3,4)
    ; acc = acc_old + dot_s*s_inv_rms + dot_a*a_inv_rms ({17o,54e,56e}, {18e,55o,56e})
    S_FFMA_R            R56, R17, R54, R56, CTRL_ALU(6)
    S_FFMA_R            R56, R18, R55, R56, CTRL_ALU(6)
    S_STS               R22, 0x1400, R56, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
.k1v2_p2b_t_nxt:
    S_IADD3_I           R43, R43, 1, RZ, CTRL_ALU(6)
    S_BRA               .k1v2_p2b_t_lp, PRED_PT, CTRL_ALU(5)
.k1v2_p2b_t_dn:
    S_IADD3_I           R41, R41, 1024, RZ, CTRL_ALU(6)
    S_BRA               .k1v2_p2b_k_lp, PRED_PT, CTRL_ALU(5)

.k1v2_p2b_k_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    ; Reduce acc_smem[t][0..255] -> z_global[t][r] for each active t
    S_MOV_I             R43, 0, CTRL_ALU(6)                         ; t = 0
.k1v2_p2b_red_lp:
    S_ISETP_U32_R       CMP_GE, P0, R43, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p2b_r_nxt, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R22, R43, 10, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R42, RZ, CTRL_ALU(6)
    S_LDS               R16, R22, 0x1400, CTRL_WR(0, 2)
    S_WARPSYNC_ALL      CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x1000, R16, CTRL_RD(4, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p2b_red_sync, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x1000, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R25
    S_SHL_I             R25, R43, 9, CTRL_ALU(1)                    ; t * 512
    S_SHL_I             R26, R40, 2, CTRL_ALU(6)                    ; r * 4
    S_IADD3_R           R25, R25, R26, RZ, CTRL_ALU(1)              ; t*512 + r*4
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R25, 1, R12, CTRL_YLD(12)
    Q28_STG_E_STRONG_GPU R52, 0x2840, R16, CTRL_RD(4, 2), PRED_P1    ; z_global[t][r]
    S_NOP               CTRL_WAIT(16, 1)
.k1v2_p2b_red_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R43, R43, 1, RZ, CTRL_ALU(6)
    S_BRA               .k1v2_p2b_red_lp, PRED_PT, CTRL_ALU(5)

.k1v2_p2b_r_nxt:
    S_IADD3_R           R40, R40, R7, RZ, CTRL_ALU(6)               ; r += n_ctas
    S_BRA               .k1v2_p2b_r_lp, PRED_PT, CTRL_ALU(5)

.k1v2_p2b_dn:
    ; === GRID BARRIER #2 ===
    Q28_GRID_BARRIER    R12, R7, R10, R0, R24, k1v2_b2

    ; ------------------------------------------------------------------------
    ; Phase 3: Broadcast z_global -> SMEM[0x0000], Cooperative FP16 B_e GEMV
    ;          -> Delta_cta[8][320] at SMEM[0x1400], Optional v4.1 sum(Delta^2)
    ; ------------------------------------------------------------------------
    S_SHL_I             R21, R6, 7, CTRL_ALU(1)                     ; B * 128
    S_MOV_R             R20, R0, CTRL_ALU(6)                        ; idx = tid
.k1v2_p3_bz_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .k1v2_p3_bz_dn, PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R22, R20, 127, LOP3_AND, CTRL_ALU(4)        ; r = idx & 127
    S_ISETP_U32_R       CMP_LT, P1, R22, R5, CTRL_ALU(1)            ; r < rank?
    S_SHL_I             R23, R20, 2, CTRL_ALU(6)                    ; idx * 4
    S_IMAD_WIDE_U32_I   R52, R23, 1, R12, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_YLD(12)
    Q28_LDG_E_STRONG_GPU R24, R52, 0x2840, CTRL_WR(0, 2), PRED_P1
    S_STS               R23, 0x0000, R24, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k1v2_p3_bz_lp, PRED_PT, CTRL_ALU(5)
.k1v2_p3_bz_dn:
    ; Zero sum_d2_warp[8][8] at SMEM[0x1000..0x10FF]
    S_ISETP_U32_I       CMP_LT, P0, R0, 64, CTRL_ALU(1)
    S_SHL_I             R20, R0, 2, CTRL_YLD(12)
    S_STS               R20, 0x1000, RZ, CTRL_RD(4, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Cooperative B_e FP16 GEMV: 1 warp per local_row (wid, wid+8, ... < c_len)
    S_MOV_C0            R44, 0x190, CTRL_ALU(1)                     ; entry_b_fp16_va
    S_MOV_C0            R45, 0x194, CTRL_ALU(1)
    S_SHL_I             R46, R5, 1, CTRL_ALU(1)                     ; rank * 2 bytes/row
    S_SHL_I             R47, R1, 2, CTRL_ALU(1)                     ; lane * 4
    S_SHL_I             R48, R1, 3, CTRL_ALU(1)                     ; lane * 8 bytes (4 fp16)
    S_SHL_I             R49, R1, 4, CTRL_ALU(1)                     ; lane * 16 bytes (4 fp32)
    S_MOV_R             R40, R2, CTRL_ALU(6)                        ; local_row = wid
.k1v2_p3_row_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R15, CTRL_YLD(13)
    S_BRA               .k1v2_p3_row_dn, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R41, R14, R40, RZ, CTRL_ALU(6)              ; row = c_start + local_row
    S_IMAD_R            R42, R41, R46, R48, CTRL_ALU(6)             ; row*rank*2 + lane*8
    S_IMAD_WIDE_U32_I   R52, R42, 1, R44, CTRL_ALU(1)               ; &B_e[row, lane*4]
    S_ISETP_U32_R       CMP_LT, P1, R47, R5, CTRL_ALU(1)            ; lane*4 < rank
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_YLD(12)
    S_LDG_E_64_EF       R20, R52, 0, CTRL_WR(0, 2), PRED_P1         ; 4 FP16 weights ONCE!
    S_NOP               CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R24, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R21, CTRL_ALU(9)                       ; R24..R27 ready (9c)!

    S_MOV_I             R43, 0, CTRL_ALU(6)                         ; t = 0
.k1v2_p3_t_lp:
    S_ISETP_U32_R       CMP_GE, P1, R43, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p3_row_nxt, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R22, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R22, R22, R43, RZ, CTRL_ALU(4)
    S_LOP3_R            R22, R8, R22, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p3_t_nxt, PRED_P1, CTRL_ALU(5)

    S_SHL_I             R22, R43, 9, CTRL_ALU(6)                    ; t * 512
    S_IADD3_R           R22, R22, R49, RZ, CTRL_ALU(6)              ; t*512 + lane*16
    S_LDS_128           R28, R22, 0x0000, CTRL_WR(0, 2)             ; z[t, lane*4..+3]
    S_FMUL_R            R17, R24, R28, CTRL_WAIT(1, 1)
    S_FMUL_R            R16, R25, R29, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R30, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R31, R16, CTRL_ALU(4)
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R32                                    ; R16 = Delta[t, row]

    S_ISETP_U32_I       CMP_NE, P1, R1, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p3_t_nxt, PRED_P1, CTRL_ALU(5)
    ; Lane 0: store Delta -> SMEM[0x1400] iff local_row < 320 & accum d2 for ALL rows!
    S_ISETP_U32_I       CMP_LT, P1, R40, 320, CTRL_ALU(1)           ; SMEM fast-path guard
    S_IMAD_I            R32, R43, 1280, RZ, CTRL_ALU(1)             ; t * 1280
    S_SHL_I             R33, R40, 2, CTRL_ALU(6)                    ; local_row * 4
    S_IADD3_R           R32, R32, R33, RZ, CTRL_ALU(1)
    S_SHL_I             R34, R43, 5, CTRL_ALU(1)                    ; t * 32 (0-BC transpose!)
    S_SHL_I             R35, R2, 2, CTRL_ALU(6)                     ; wid * 4
    S_IADD3_R           R34, R34, R35, RZ, CTRL_YLD(12)             ; t*32 + wid*4 (P1 ready >= 12c!)
    S_STS               R32, 0x1400, R16, CTRL_RD(4, 1), PRED_P1
    S_LDS               R35, R34, 0x1000, CTRL_WR(1, 2)             ; old sum_d2 (odd R35)
    ; d2_new = Delta*Delta + old ({16e,16e,35o} -> 0 bank note!)
    S_FFMA_R            R35, R16, R16, R35, CTRL_WAIT(2, 6)
    S_STS               R34, 0x1000, R35, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(48, 1)
.k1v2_p3_t_nxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R43, R43, 1, RZ, CTRL_ALU(6)
    S_BRA               .k1v2_p3_t_lp, PRED_PT, CTRL_ALU(5)

.k1v2_p3_row_nxt:
    S_IADD3_I           R40, R40, 8, RZ, CTRL_ALU(6)
    S_BRA               .k1v2_p3_row_lp, PRED_PT, CTRL_ALU(5)
.k1v2_p3_row_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Optional v4.1 delta_rms_match (flags & 4): global reduce sum(Delta^2) -> delta_scale[t]
    S_LOP3_I            R20, R11, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p4_start, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p3_d2_b, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R2, RZ, CTRL_ALU(4)
    S_LOP3_R            R24, R8, R24, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p3_d2_b, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R2, 5, CTRL_ALU(1)                     ; wid * 32 (0-BC contiguous lanes 0..7!)
    S_SHL_I             R25, R1, 2, CTRL_ALU(6)                     ; lane * 4
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(1)
    S_SHL_I             R25, R2, 2, CTRL_ALU(1)                     ; wid * 4 (for scratch store)
    S_MOV_I             R16, F32_ZERO, CTRL_YLD(12)
    S_LDS               R16, R24, 0x1000, CTRL_WR(0, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R26
    S_SHL_I             R26, R3, 5, CTRL_ALU(6)                     ; cta_id * 32
    S_IADD3_R           R26, R26, R25, RZ, CTRL_ALU(1)              ; cta*32 + wid*4
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R26, 1, R12, CTRL_YLD(12)
    Q28_STG_E_STRONG_GPU R52, 0x1440, R16, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)
.k1v2_p3_d2_b:
    ; === GRID BARRIER #3 (v4.1 ONLY!) ===
    Q28_GRID_BARRIER    R12, R7, R10, R0, R24, k1v2_b3

    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p3_d2_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R2, RZ, CTRL_ALU(4)
    S_LOP3_R            R24, R8, R24, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p3_d2_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R25, R2, 2, CTRL_ALU(1)                     ; wid * 4
    S_MOV_R             R20, R1, CTRL_ALU(6)                        ; c = lane
.k1v2_p3_d2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R7, CTRL_YLD(13)
    S_BRA               .k1v2_p3_d2_fin, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R24, R20, 5, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R24, 1, R12, CTRL_ALU(6)
    Q28_LDG_E_STRONG_GPU R28, R52, 0x1440, CTRL_WR(0, 2)
    S_IADD3_I           R20, R20, 32, RZ, CTRL_WAIT(1, 6)
    S_FADD_R            R16, R16, R28, CTRL_ALU(6)
    S_BRA               .k1v2_p3_d2_lp, PRED_PT, CTRL_ALU(5)
.k1v2_p3_d2_fin:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_LDS               R26, R25, 0x1260, CTRL_WR(0, 2)             ; a_rms_1e6[wid]
    S_FMUL_R            R16, R16, R9, CTRL_ALU(6)                   ; mean(Delta^2)
    S_FADD_I            R16, R16, F32_EPS_1E6, CTRL_ALU(6)          ; + 1e-6f
    Q28_RSQRT_NR        R28, R16, R29, R30
    S_FMUL_R            R28, R26, R28, CTRL_WAIT(1, 6)              ; delta_scale
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_YLD(12)
    S_STS               R25, 0x1280, R28, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)
.k1v2_p3_d2_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ------------------------------------------------------------------------
    ; Phase 4: Flat Coalesced Epilogue on [c_start, c_end) across t = 0..B-1
    ;          (gates & tanh computed ONCE per channel across B=1..8!)
    ; ------------------------------------------------------------------------
.k1v2_p4_start:
    ; Compute clamped (p_off, r_off) -> SMEM[0x1304, 0x1308]
    S_MOV_C0            R20, 0x1e4, CTRL_ALU(1)                     ; pass_idx
    S_MOV_C0            R21, 0x1e8, CTRL_ALU(1)                     ; total_passes
    S_MOV_C0            R22, 0x1ec, CTRL_ALU(6)                     ; T_max
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_ALU(6)
    S_SEL_I             R22, R22, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R22, 2, CTRL_ALU(1)
    S_IADD3_I           R23, R22, -2, RZ, CTRL_ALU(6)
    S_SEL_I             R22, R23, 0, P0, CTRL_ALU(1)                ; max_tbl = max(T_max-2, 0)
    S_LOP3_I            R23, R11, 2, LOP3_AND, CTRL_ALU(1)          ; 0-based flag
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R23, 0, CTRL_ALU(6)             ; P1 = 0-based
    S_SEL_I             R24, R24, 0, P0, CTRL_ALU(6)
    S_SEL_R             R24, R20, R24, P1, CTRL_ALU(6)              ; p_raw
    S_ISETP_U32_R       CMP_LT, P0, R24, R22, CTRL_ALU(6)
    S_SEL_R             R16, R24, R22, P0, CTRL_ALU(1)              ; p'
    S_IADD3_I           R25, R20, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R20, 2, RZ, CTRL_ALU(6)
    S_SEL_R             R25, R26, R25, P1, CTRL_ALU(6)              ; r_sub
    S_ISUB_R            R26, R21, R25, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P0, R21, R25, CTRL_ALU(6)
    S_SEL_I             R26, R26, 0, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R22, CTRL_ALU(6)
    S_SEL_R             R17, R26, R22, P0, CTRL_ALU(1)              ; r'
    S_LOP3_I            R26, R11, 1, LOP3_AND, CTRL_ALU(1)          ; scalar_gates
    S_SHL_I             R27, R4, 2, CTRL_ALU(6)                     ; D * 4
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_ALU(6)
    S_SEL_I             R27, R27, 4, P0, CTRL_ALU(6)                ; row_bytes
    S_IMAD_R            R16, R16, R27, RZ, CTRL_ALU(1)              ; p_off
    S_IMAD_R            R17, R17, R27, RZ, CTRL_ALU(6)              ; r_off
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(12)
    S_STS               RZ, 0x1304, R16, CTRL_RD(4, 1), PRED_P0
    S_STS               RZ, 0x1308, R17, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_LDS               R16, RZ, 0x1304, CTRL_WR(0, 1)              ; p_off
    S_LDS               R17, RZ, 0x1308, CTRL_WR(1, 2)              ; r_off
    S_MOV_R             R40, R0, CTRL_WAIT(3, 6)                    ; local_c = tid
.k1v2_p4_c_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R15, CTRL_YLD(13)
    S_BRA               .k1v2_done, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R41, R14, R40, RZ, CTRL_ALU(1)              ; i = c_start + local_c
    S_LOP3_I            R22, R11, 1, LOP3_AND, CTRL_ALU(1)          ; scalar_gates
    S_LOP3_I            R23, R11, 8, LOP3_AND, CTRL_ALU(4)          ; prefolded
    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_ALU(1)             ; P1 = scalar
    S_ISETP_U32_I       CMP_EQ, P4, R23, 0, CTRL_ALU(6)             ; P4 = !prefolded
    S_SEL_R             R42, RZ, R41, P1, CTRL_ALU(6)               ; g_idx
    S_SHL_I             R42, R42, 2, CTRL_ALU(6)                    ; g_byte = g_idx * 4
    S_IADD3_R           R43, R16, R42, RZ, CTRL_ALU(1)              ; p_off + g_byte
    S_IADD3_R           R44, R17, R42, RZ, CTRL_ALU(1)              ; r_off + g_byte
    S_SEL_I             R45, RZ, 1, P4, CTRL_ALU(1)                 ; 0 if !prefolded else 1

    ; Load ws[i] -> R18
    S_MOV_C0            R52, 0x180, CTRL_ALU(1)
    S_MOV_C0            R53, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R41, 4, R52, CTRL_ALU(6)
    S_LDG_E             R18, R52, 0, CTRL_WR(0, 1)                  ; ws[i] (bar 0)

    ; Load gs = gs_base + (!prefolded && gs_pass) + (!prefolded && gs_rem) -> R19
    S_MOV_C0            R54, 0x198, CTRL_ALU(1)
    S_MOV_C0            R55, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R57, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R59, 0x1ac, CTRL_ALU(6)
    S_LOP3_R            R24, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R25, R58, R59, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_ALU(6)
    S_SEL_I             R24, R45, 1, P2, CTRL_ALU(1)                ; 0 iff !prefolded && has_pass
    S_SEL_I             R25, R45, 1, P3, CTRL_ALU(6)                ; 0 iff !prefolded && has_rem
    S_ISETP_U32_I       CMP_EQ, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R25, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R42, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R43, 1, R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R44, 1, R58, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R25, F32_ZERO, CTRL_YLD(12)
    S_LDG_E             R19, R54, 0, CTRL_WR(1, 1)                  ; gs_base (bar 1)
    S_LDG_E             R24, R56, 0, CTRL_WR(2, 1), PRED_P2         ; gs_pass (bar 2)
    S_LDG_E             R25, R58, 0, CTRL_WR(3, 2), PRED_P3         ; gs_rem  (bar 3)
    S_FADD_R            R19, R19, R24, CTRL_WAIT(6, 6)              ; wait bars 1,2
    S_FADD_R            R19, R19, R25, CTRL_WAIT(8, 6)              ; gs (bar 3)

    ; Load gm -> R20
    S_MOV_C0            R54, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R55, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R57, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R59, 0x1c4, CTRL_ALU(6)
    S_LOP3_R            R24, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R25, R58, R59, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_ALU(6)
    S_SEL_I             R24, R45, 1, P2, CTRL_ALU(1)
    S_SEL_I             R25, R45, 1, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R25, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R42, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R43, 1, R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R44, 1, R58, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R25, F32_ZERO, CTRL_YLD(12)
    S_LDG_E             R20, R54, 0, CTRL_WR(1, 1)                  ; gm_base
    S_LDG_E             R24, R56, 0, CTRL_WR(2, 1), PRED_P2
    S_LDG_E             R25, R58, 0, CTRL_WR(3, 2), PRED_P3
    S_FADD_R            R20, R20, R24, CTRL_WAIT(6, 6)
    S_FADD_R            R20, R20, R25, CTRL_WAIT(9, 6)              ; wait bar 0 (ws) & bar 3!

    ; Apply tanh(gs) and (if v4.1) tanh(gm) unless prefolded (flags&8)
    S_LOP3_I            R24, R11, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R23, 0, CTRL_ALU(1)             ; prefolded?
    S_ISETP_U32_I       CMP_NE, P3, R24, 0, CTRL_YLD(12)            ; v4.1?
    S_BRA               .k1v2_p4_tok_start, PRED_P2, CTRL_ALU(5)
    Q28_TANH_F32        R19, R19, R25, R26, R27, R28, R29, R30      ; gs_eff = tanh(gs) (odd R19)
    S_BRA               .k1v2_p4_tanh_gm, PRED_P3, CTRL_ALU(5)
    S_BRA               .k1v2_p4_tok_start, PRED_PT, CTRL_ALU(5)
.k1v2_p4_tanh_gm:
    Q28_TANH_F32        R20, R20, R25, R26, R27, R28, R29, R30      ; gm_eff = tanh(gm) (even R20)

.k1v2_p4_tok_start:
    ; Loop t = 0..B-1 reusing ws[i] (R18), gs_eff (R19), gm_eff (R20)!
    S_SHL_I             R46, R40, 2, CTRL_ALU(1)                    ; local_c * 4
    S_MOV_I             R47, 0, CTRL_ALU(6)                         ; t = 0
.k1v2_p4_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R47, R6, CTRL_YLD(13)
    S_BRA               .k1v2_p4_c_nxt, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R52, 0x168, CTRL_ALU(1)                     ; a_va
    S_MOV_C0            R53, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x170, CTRL_ALU(1)                     ; s_va
    S_MOV_C0            R55, 0x174, CTRL_ALU(1)
    S_MOV_C0            R56, 0x160, CTRL_ALU(1)                     ; x_out_va
    S_MOV_C0            R57, 0x164, CTRL_ALU(1)
    S_IMAD_R            R48, R47, R4, R41, CTRL_ALU(6)              ; t*D + i ({47o,4e,41o})
    S_IMAD_WIDE_U32_I   R52, R48, 4, R52, CTRL_ALU(1)               ; &a[t,i]
    S_IMAD_WIDE_U32_I   R54, R48, 4, R54, CTRL_ALU(1)               ; &s[t,i]
    S_IMAD_WIDE_U32_I   R56, R48, 4, R56, CTRL_ALU(6)               ; &x_out[t,i]
    S_LDG_E             R28, R52, 0, CTRL_WR(0, 1)                  ; a[t,i] (even R28, bar 0)

    ; Inactive CDB slot -> write a[t,i] unchanged!
    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R47, RZ, CTRL_ALU(4)
    S_LOP3_R            R24, R8, R24, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R24, 0, CTRL_YLD(13)
    S_BRA               .k1v2_p4_st, PRED_P1, CTRL_ALU(5)

    S_SHL_I             R25, R47, 2, CTRL_ALU(1)                    ; t * 4
    S_IMAD_I            R26, R47, 1280, RZ, CTRL_ALU(6)             ; t * 1280
    S_IADD3_R           R26, R26, R46, RZ, CTRL_ALU(1)              ; t*1280 + local_c*4
    S_ISETP_U32_I       CMP_GE, P1, R40, 320, CTRL_ALU(6)           ; warp-uniform fallback iff local_c >= 320
    S_LDG_E             R27, R54, 0, CTRL_WR(1, 1)                  ; s[t,i] (bar 1)
    S_LDS               R30, R25, 0x1200, CTRL_WR(3, 1)             ; s_inv_rms (bar 3)
    S_LDS               R31, R25, 0x1240, CTRL_WR(4, 1)             ; rms_scale (bar 4)
    S_LDS               R32, R25, 0x1280, CTRL_WR(5, 6)             ; delta_scale (bar 5, P1 ready >= 12c!)
    S_BRA               .k1v2_p4_recomp, PRED_P1, CTRL_ALU(5)
    S_LDS               R29, R26, 0x1400, CTRL_WR(2, 2)             ; Delta fast path (bar 2)
    S_BRA               .k1v2_p4_have_d, PRED_PT, CTRL_ALU(5)
.k1v2_p4_recomp:
    ; Arbitrary n_ctas fallback (local_c >= 320): dot(B_e[i, 0..rank-1], z[t, 0..rank-1])
    S_MOV_C0            R58, 0x190, CTRL_ALU(1)                     ; entry_b_fp16_va
    S_MOV_C0            R59, 0x194, CTRL_ALU(1)
    S_SHL_I             R24, R5, 1, CTRL_ALU(1)                     ; rank * 2 bytes/row (even R24)
    S_SHL_I             R33, R47, 9, CTRL_ALU(1)                    ; t * 512 (odd R33)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)                  ; acc_o (odd R29)
    S_MOV_I             R26, F32_ZERO, CTRL_ALU(1)                  ; acc_e (even R26)
    S_MOV_I             R35, 0, CTRL_ALU(6)                         ; r = 0
    S_IMAD_WIDE_U32_R   R58, R41, R24, R58, CTRL_ALU(6)             ; &B_e[i, 0] ({41o,24e,58e})
.k1v2_p4_rlp:
    S_ISETP_U32_R       CMP_GE, P1, R35, R5, CTRL_YLD(13)
    S_BRA               .k1v2_p4_rdn, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R48, R35, 2, R58, CTRL_ALU(1)               ; &B_e[i, r]
    S_SHL_I             R24, R35, 2, CTRL_ALU(6)                    ; r * 4
    S_IADD3_R           R24, R33, R24, RZ, CTRL_ALU(6)              ; t*512 + r*4 (uniform -> 0 BC!)
    S_LDG_E_64_EF       R22, R48, 0, CTRL_WR(2, 2)                  ; 4 FP16 weights (bar 2)
    S_NOP               CTRL_WAIT(4, 1)                             ; wait bar 2
    S_F16_TO_F32_H0     R36, R22, CTRL_ALU(1)                       ; 36e
    S_F16_TO_F32_H1     R37, R22, CTRL_ALU(1)                       ; 37o
    S_F16_TO_F32_H0     R38, R23, CTRL_ALU(1)                       ; 38e
    S_F16_TO_F32_H1     R39, R23, CTRL_ALU(1)                       ; 39o
    S_LDS_128           R48, R24, 0x0000, CTRL_WR(2, 9)             ; z[t, r..r+3] (bar 2, 9c HADD2 ready!)
    S_IADD3_I           R35, R35, 4, RZ, CTRL_WAIT(4, 6)            ; wait bar 2
    S_FFMA_R            R29, R36, R48, R29, CTRL_ALU(1)             ; {36e,48e,29o}
    S_FFMA_R            R26, R37, R49, R26, CTRL_ALU(4)             ; {37o,49o,26e}
    S_FFMA_R            R29, R38, R50, R29, CTRL_ALU(1)             ; {38e,50e,29o}
    S_FFMA_R            R26, R39, R51, R26, CTRL_ALU(4)             ; {39o,51o,26e}
    S_BRA               .k1v2_p4_rlp, PRED_PT, CTRL_ALU(5)
.k1v2_p4_rdn:
    S_FADD_R            R29, R29, R26, CTRL_ALU(6)                  ; Delta[t,i] (odd R29)
.k1v2_p4_have_d:
    S_FMUL_R            R27, R27, R30, CTRL_WAIT(10, 6)             ; s * s_inv_rms (wait 1,3)
    S_FMUL_R            R27, R27, R18, CTRL_ALU(6)                  ; s_norm = * ws
    S_FMUL_R            R27, R27, R31, CTRL_WAIT(16, 6)             ; s_hat (wait 4)
    S_FMUL_R            R29, R29, R32, CTRL_WAIT(37, 6)             ; Delta_eff (odd R29, wait 0,2,5)
    S_FSUB_R            R31, R27, R28, CTRL_ALU(6)                  ; s_hat - a (odd R31)
    ; out = a + gs_eff*(s_hat - a) + gm_eff*Delta_eff
    ; {19o,31o,28e} -> 0 bank note; {20e,29o,28e} -> 0 bank note!
    S_FFMA_R            R28, R19, R31, R28, CTRL_ALU(6)
    S_FFMA_R            R28, R20, R29, R28, CTRL_ALU(6)
.k1v2_p4_st:
    S_STG_E             R56, 0, R28, CTRL_RD_WAIT(4, 1, 2)          ; wait bar 0 if inactive!
    S_IADD3_I           R47, R47, 1, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k1v2_p4_t_lp, PRED_PT, CTRL_ALU(5)

.k1v2_p4_c_nxt:
    S_IADD3_I           R40, R40, 256, RZ, CTRL_ALU(6)
    S_BRA               .k1v2_p4_c_lp, PRED_PT, CTRL_ALU(5)

.k1v2_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)

    ; T <= 1 bit-exact bypass (0 barriers!): copy a -> x_out on [c_start, c_end) if distinct
.k1v2_bypass:
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)                     ; a_va
    S_MOV_C0            R45, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R46, 0x160, CTRL_ALU(1)                     ; x_out_va
    S_MOV_C0            R47, 0x164, CTRL_ALU(6)
    S_LOP3_R            R20, R44, R46, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R21, R45, R47, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R21, R15, 2, CTRL_ALU(1)                    ; c_len4
    S_MOV_I             R41, 0, CTRL_ALU(6)                         ; t = 0 (odd R41)
.k1v2_bp_t:
    S_ISETP_U32_R       CMP_GE, P0, R41, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R22, R41, R4, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R22, 4, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R22, 4, R46, CTRL_ALU(1)
    S_MOV_R             R20, R0, CTRL_ALU(6)
.k1v2_bp_k:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .k1v2_bp_t_nxt, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R20, 16, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R20, 16, R50, CTRL_ALU(6)
    S_LDG_E_128         R24, R52, 0, CTRL_WR(0, 2)
    S_STG_E_128         R54, 0, R24, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k1v2_bp_k, PRED_PT, CTRL_ALU(5)
.k1v2_bp_t_nxt:
    S_IADD3_I           R41, R41, 1, RZ, CTRL_ALU(6)
    S_BRA               .k1v2_bp_t, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 8 (Tier-0): k_loop_layer_mixer_v2_sm70
;   80-SM Persistent Cooperative FP16 LayerMixer + Optional Fused Downstream
;   input_layernorm Epilogue (saves 16 QMD launches/loop pass!) + Zero-Extra-SASS
;   DFlash2 ResidualTapBridge Reuse (kappa=0, gamma=1, rank=64, flags=0x09)!
;
;   grid=(n_ctas, 1, 1) [default 80, 1..80], block=256 (8w),
;   regs=64 (MaxR<=R59), smem=0x3C00 (15 KiB <= 16 KiB).
;
;   SMEM layout (0x3C00 = 15,360 B, 0 bank conflicts):
;     0x0000..0x0FFF : z[8][128] f32
;     0x1000..0x10FF : warp reduction scratch ([8][8] f32)
;     0x1200..0x121F : m_inv_rms[8] f32
;     0x1220..0x123F : x_rms_1e6[8] f32
;     0x1260..0x127F : xout_inv_rms[8] f32 (for fused input_layernorm)
;     0x1280..0x129F : delta_scale[8] f32
;     0x1300..0x130F : [rms_eps, p_off, r_off, ln_eps]
;     0x1400..0x3BFF : Phase 2: acc_smem[8][256] f32
;                      Phase 3/4a: Delta_cta[8][320] f32
;                      Phase 4b:   x_out_cta[8][320] f32 (zero HBM re-read!)
;
;   cbuf0 ABI:
;     0x160 u64 x_out_va          [B, D] FP32 output (may alias x_va)
;     0x168 u64 x_va              [B, D] FP32 current hidden state x
;     0x170 u64 m_va              [B, D] FP32 prev-pass exit s_{p-1} (or DFlash2 h_tap)
;     0x178 u64 wm_va             [D] FP32 mixer.norm.weight
;     0x180 u64 mixer_a_fp16_va   [rank, D] FP16 mix_a
;     0x188 u64 mixer_b_fp16_va   [D, rank] FP16 mix_b
;     0x190 u64 kappa_base_va     [D] or [1] FP32
;     0x198 u64 kappa_pass_va     Optional [T_max-1, D] FP32
;     0x1a0 u64 kappa_rem_va      Optional [T_max-1, D] FP32
;     0x1a8 u64 gamma_base_va     [D] or [1] FP32
;     0x1b0 u64 gamma_pass_va     Optional [T_max-1, D] FP32
;     0x1b8 u64 gamma_rem_va      Optional [T_max-1, D] FP32
;     0x1c0 u64 state_va          Optional ACT_STATE_OFF (B=[+16], mask=[+68])
;     0x1c8 u64 coop_scratch_va   16 KiB L2 barrier/reduction scratch
;     0x1d0 u32 D                 Hidden dim (multiple of 4)
;     0x1d4 u32 rank              Low-rank bottleneck (multiple of 4, <= 128)
;     0x1d8 u32 B_imm             Immediate batch (1..8)
;     0x1dc u32 pass_idx          Recurrent pass p
;     0x1e0 u32 total_passes      Total passes T (<=1 -> bypass)
;     0x1e4 u32 T_max             Trained depth cap (0 -> 8)
;     0x1e8 f32 rms_eps           Mixer RMSNorm eps (0 -> 1e-5f)
;     0x1ec u32 flags             bit0=scalar; bit1=0-based; bit2=v4.1 delta_rms_match;
;                                 bit3=prefolded; bit4=fused downstream input_layernorm;
;                                 bit5=LN unbaked (1+w); bit6=LN FP32 out (0=FP16);
;                                 bit7=read active_mask from state_va[+68]
;     0x1f0 u32 n_ctas            Active cooperative CTAs (0 -> 80, max 80)
;     0x1f4 u32 active_mask_imm   Per-slot CDB mask (0 -> 0xFF)
;     0x1f8 u64 ln_out_va         Optional [B, D] FP16/FP32 fused LN out (flags&16)
;     0x200 u64 ln_w_va           Optional [D] FP32 downstream input_layernorm.weight
;     0x208 f32 ln_eps            Optional LN eps (0 -> 1e-6f)
;     0x20c u32 reserved          0
; ============================================================================
Q28_PAD_256
k_loop_layer_mixer_v2_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)

    S_MOV_C0            R4,  0x1d0, CTRL_ALU(1)                     ; D
    S_MOV_C0            R5,  0x1d4, CTRL_ALU(1)                     ; rank
    S_MOV_C0            R6,  0x1d8, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R7,  0x1f0, CTRL_ALU(1)                     ; n_ctas
    S_MOV_C0            R8,  0x1f4, CTRL_ALU(1)                     ; active_mask_imm
    S_MOV_C0            R11, 0x1ec, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R12, 0x1c8, CTRL_ALU(1)                     ; coop_scratch_va lo
    S_MOV_C0            R13, 0x1cc, CTRL_ALU(1)                     ; coop_scratch_va hi
    S_MOV_C0            R16, 0x1c0, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x1c4, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x1e0, CTRL_ALU(1)                     ; total_passes
    S_MOV_C0            R19, 0x1e8, CTRL_ALU(6)                     ; rms_eps

    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_ALU(1)
    S_LOP3_I            R21, R11, 128, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R21, 0, CTRL_ALU(6)
    S_SEL_I             R22, RZ, 1, P0, CTRL_ALU(6)
    S_SEL_I             R22, R22, 1, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(12)
    S_LDG_E             R6,  R16, 16, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R8,  R16, 68, CTRL_WR(4, 2), PRED_P1

    S_ISETP_U32_I       CMP_NE, P2, R7, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R19, 0, CTRL_ALU(6)
    S_SEL_I             R7,  R7,  80, P2, CTRL_ALU(1)
    S_SEL_I             R19, R19, Q28_F32_EPS_1E5, P3, CTRL_WAIT(31, 6)
    S_ISETP_U32_I       CMP_LE, P2, R7, 80, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P3, R6, 8,  CTRL_ALU(6)
    S_SEL_I             R7,  R7,  80, P2, CTRL_ALU(1)
    S_SEL_I             R6,  R6,  8,  P3, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1f4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R23, 0, CTRL_ALU(6)
    S_SEL_I             R23, R23, 0xff, P2, CTRL_ALU(6)
    S_SEL_R             R8,  R8,  R23, P1, CTRL_ALU(1)

    S_SHF_R_U32_I       R2,  R0, 5, CTRL_ALU(1)                     ; wid (0..7)
    S_ISETP_U32_R       CMP_GE, P0, R3, R7, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R6, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R4, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P4, R5, 128, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P4, CTRL_ALU(4)

    ; Channel slice [c_start (R14), c_len (R15)]
    S_SHF_R_U32_I       R20, R4, 2, CTRL_ALU(6)
    S_IADD3_R           R20, R20, R7, RZ, CTRL_ALU(6)
    S_IADD3_I           R20, R20, -1, RZ, CTRL_ALU(6)
    Q28_FLOOR_DIV_U32   R21, R20, R7, R22, R23, R24
    S_SHL_I             R21, R21, 2, CTRL_ALU(6)
    S_IMAD_R            R14, R3, R21, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R14, R4, CTRL_ALU(6)
    S_SEL_R             R14, R14, R4, P0, CTRL_ALU(6)
    S_IADD3_R           R22, R14, R21, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R22, R4, CTRL_ALU(6)
    S_SEL_R             R22, R22, R4, P0, CTRL_ALU(6)
    S_ISUB_R            R15, R22, R14, CTRL_ALU(6)

    ; inv_D -> R9, ln_eps -> R26 (default 1e-6f)
    S_MOV_C0            R26, 0x208, CTRL_ALU(1)
    S_IADD3_I           R20, R4, Q28_F32_MAGIC_U32, RZ, CTRL_ALU(6)
    S_FADD_I            R20, R20, Q28_F32_NEG_MAGIC_U32, CTRL_ALU(6)
    Q28_RCP_NR          R9, R20, R21
    S_ISETP_U32_I       CMP_NE, P0, R26, 0, CTRL_ALU(6)
    S_SEL_I             R26, R26, F32_EPS_1E6, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(12)
    S_STS               RZ, 0x1300, R19, CTRL_RD(4, 1), PRED_P0     ; rms_eps
    S_STS               RZ, 0x130c, R26, CTRL_RD(5, 2), PRED_P0     ; ln_eps
    S_NOP               CTRL_WAIT(48, 1)

    ; T <= 1 bypass check (if flags&16 is also set, still run fused LN on x!)
    S_ISETP_U32_I       CMP_LE, P0, R18, 1, CTRL_YLD(13)
    S_BRA               .k2v2_bypass, PRED_P0, CTRL_ALU(5)

    S_LOP3_R            R20, R12, R13, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P2, R20, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    Q28_LDG_E_128_STRONG_GPU R24, R12, 0, CTRL_WR(0, 2)
    S_MOV_R             R10, R25, CTRL_WAIT(1, 6)                   ; my_epoch

    ; ------------------------------------------------------------------------
    ; Phase 1: Per-CTA sum_m2 & sum_x2 on [c_start, c_end)
    ; ------------------------------------------------------------------------
    S_SHF_R_U32_I       R21, R15, 2, CTRL_ALU(1)                    ; c_len4
    S_MOV_I             R41, 0, CTRL_ALU(6)                         ; t = 0 (odd R41)
.k2v2_p1_tok_lp:
    S_ISETP_U32_R       CMP_GE, P0, R41, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p1_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R22, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R22, R22, R41, RZ, CTRL_ALU(4)
    S_LOP3_R            R22, R8, R22, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p1_tok_nxt, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R46, 0x170, CTRL_ALU(1)                     ; m_va
    S_MOV_C0            R47, 0x174, CTRL_ALU(1)
    S_MOV_C0            R48, 0x168, CTRL_ALU(1)                     ; x_va
    S_MOV_C0            R49, 0x16c, CTRL_ALU(1)
    S_IMAD_R            R22, R41, R4, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R22, 4, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R22, 4, R48, CTRL_ALU(1)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)                  ; sum_m2_e
    S_MOV_I             R17, F32_ZERO, CTRL_ALU(1)                  ; sum_m2_o
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)                  ; sum_x2_e
    S_MOV_I             R19, F32_ZERO, CTRL_ALU(1)                  ; sum_x2_o
    S_MOV_R             R20, R0, CTRL_ALU(6)
.k2v2_p1_k_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .k2v2_p1_k_dn, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R20, 16, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R20, 16, R48, CTRL_ALU(6)
    S_LDG_E_128         R24, R52, 0, CTRL_WR(0, 1)                  ; m (bar 0)
    S_LDG_E_128         R28, R54, 0, CTRL_WR(1, 2)                  ; x (bar 1)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_WAIT(1, 6)
    S_FFMA_R            R17, R24, R24, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R27, R16, CTRL_WAIT(2, 6)
    S_FFMA_R            R19, R28, R28, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R29, R29, R18, CTRL_ALU(4)
    S_FFMA_R            R19, R30, R30, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R31, R31, R18, CTRL_ALU(4)
    S_BRA               .k2v2_p1_k_lp, PRED_PT, CTRL_ALU(5)
.k2v2_p1_k_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    Q28_WARP_SUM_F32    R18, R24
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x1000, R16, CTRL_RD(4, 1), PRED_P0
    S_STS               R24, 0x1020, R18, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p1_tok_sync, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x1000, CTRL_WR(0, 1), PRED_P1
    S_LDS               R18, R24, 0x1020, CTRL_WR(1, 2), PRED_P1
    S_NOP               CTRL_WAIT(3, 6)
    Q28_WARP_SUM_F32    R16, R25
    Q28_WARP_SUM_F32    R18, R25
    S_SHL_I             R25, R3, 5, CTRL_ALU(1)
    S_SHL_I             R26, R41, 2, CTRL_ALU(6)
    S_IADD3_R           R25, R25, R26, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R25, 1, R12, CTRL_YLD(12)
    Q28_STG_E_STRONG_GPU R52, 0x0040, R16, CTRL_RD(4, 1), PRED_P1
    Q28_STG_E_STRONG_GPU R52, 0x0a40, R18, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(48, 1)
.k2v2_p1_tok_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
.k2v2_p1_tok_nxt:
    S_IADD3_I           R41, R41, 1, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_p1_tok_lp, PRED_PT, CTRL_ALU(5)

.k2v2_p1_dn:
    ; === GRID BARRIER #1 ===
    Q28_GRID_BARRIER    R12, R7, R10, R0, R24, k2v2_b1

    ; ------------------------------------------------------------------------
    ; Phase 2a: Reduce m_inv_rms[t] & x_rms_1e6[t] (warp wid -> t = wid)
    ; ------------------------------------------------------------------------
    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p2a_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R22, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R22, R22, R2, RZ, CTRL_ALU(4)
    S_LOP3_R            R22, R8, R22, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p2a_dn, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R26, R2, 2, CTRL_ALU(1)
    S_MOV_R             R20, R1, CTRL_ALU(6)
.k2v2_p2a_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R7, CTRL_YLD(13)
    S_BRA               .k2v2_p2a_red, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R24, R20, 5, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R26, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R24, 1, R12, CTRL_ALU(6)
    Q28_LDG_E_STRONG_GPU R28, R52, 0x0040, CTRL_WR(0, 1)
    Q28_LDG_E_STRONG_GPU R29, R52, 0x0a40, CTRL_WR(1, 2)
    S_IADD3_I           R20, R20, 32, RZ, CTRL_WAIT(1, 6)
    S_FADD_R            R16, R16, R28, CTRL_WAIT(2, 6)
    S_FADD_R            R18, R18, R29, CTRL_ALU(6)
    S_BRA               .k2v2_p2a_lp, PRED_PT, CTRL_ALU(5)
.k2v2_p2a_red:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    Q28_WARP_SUM_F32    R18, R24
    S_LDS               R31, RZ, 0x1300, CTRL_WR(0, 2)              ; rms_eps
    S_FMUL_R            R24, R16, R9, CTRL_ALU(1)                   ; mean_m2
    S_FMUL_R            R25, R18, R9, CTRL_WAIT(1, 6)               ; mean_x2
    S_FADD_R            R24, R24, R31, CTRL_ALU(1)                  ; mean_m2 + rms_eps
    S_FADD_I            R25, R25, F32_EPS_1E6, CTRL_ALU(6)          ; mean_x2 + 1e-6f
    Q28_RSQRT_NR        R32, R24, R36, R37                          ; m_inv_rms
    Q28_RSQRT_NR        R33, R25, R36, R37                          ; x_inv_rms_1e6
    S_FMUL_R            R33, R25, R33, CTRL_ALU(1)                  ; x_rms_1e6
    S_MOV_I             R34, F32_ONE,  CTRL_ALU(1)                  ; default delta_scale=1.0
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_YLD(12)
    S_STS               R26, 0x1200, R32, CTRL_RD(4, 1), PRED_P1
    S_STS               R26, 0x1220, R33, CTRL_RD(4, 1), PRED_P1
    S_STS               R26, 0x1280, R34, CTRL_RD(5, 2), PRED_P1
    S_NOP               CTRL_WAIT(48, 1)
.k2v2_p2a_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ------------------------------------------------------------------------
    ; Phase 2b: Cooperative FP16 mix_a GEMV (register-shared across B=1..8!)
    ; ------------------------------------------------------------------------
    S_MOV_R             R40, R3, CTRL_ALU(6)                        ; r = cta_id
.k2v2_p2b_r_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R5, CTRL_YLD(13)
    S_BRA               .k2v2_p2b_dn, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R42, R0, 2, CTRL_ALU(1)                     ; tid * 4
    S_MOV_I             R41, 0, CTRL_ALU(6)
.k2v2_p2b_z_lp:
    S_ISETP_U32_R       CMP_GE, P0, R41, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p2b_z_dn, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R43, R41, 10, CTRL_ALU(6)
    S_IADD3_R           R43, R43, R42, RZ, CTRL_ALU(6)
    S_STS               R43, 0x1400, RZ, CTRL_RD(4, 2)
    S_IADD3_I           R41, R41, 1, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k2v2_p2b_z_lp, PRED_PT, CTRL_ALU(5)
.k2v2_p2b_z_dn:

    S_MOV_C0            R44, 0x180, CTRL_ALU(1)                     ; mixer_a_fp16_va
    S_MOV_C0            R45, 0x184, CTRL_ALU(1)
    S_SHL_I             R47, R4, 1, CTRL_ALU(6)                     ; D * 2 bytes/row (odd R47 -> 0 bank note!)
    S_IMAD_WIDE_U32_R   R44, R40, R47, R44, CTRL_ALU(1)             ; &A_m[r, 0] ({40e,47o,44e})
    S_SHL_I             R41, R0, 2, CTRL_ALU(6)                     ; k = tid * 4
.k2v2_p2b_k_lp:
    S_ISETP_U32_R       CMP_GE, P0, R41, R4, CTRL_YLD(13)
    S_BRA               .k2v2_p2b_k_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R50, 0x178, CTRL_ALU(1)                     ; wm_va
    S_MOV_C0            R51, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R41, 4, R50, CTRL_ALU(1)               ; &wm[k]
    S_IMAD_WIDE_U32_I   R54, R41, 2, R44, CTRL_ALU(6)               ; &A_m[r, k]
    S_LDG_E_64_EF       R20, R54, 0, CTRL_WR(0, 1)                  ; 4 FP16 weights
    S_LDG_E_128         R32, R50, 0, CTRL_WR(1, 2)                  ; wm[k..k+3]
    S_NOP               CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R24, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R21, CTRL_WAIT(2, 9)                   ; wait wm + 9c!
    S_FMUL_R            R24, R24, R32, CTRL_ALU(1)                  ; wm*A_m[0..3]
    S_FMUL_R            R25, R25, R33, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R34, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R35, CTRL_ALU(6)

    S_MOV_I             R43, 0, CTRL_ALU(6)                         ; t = 0
.k2v2_p2b_t_lp:
    S_ISETP_U32_R       CMP_GE, P1, R43, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p2b_t_dn, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R20, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R20, R20, R43, RZ, CTRL_ALU(4)
    S_LOP3_R            R20, R8, R20, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R20, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p2b_t_nxt, PRED_P1, CTRL_ALU(5)

    S_MOV_C0            R50, 0x170, CTRL_ALU(1)                     ; m_va
    S_MOV_C0            R51, 0x174, CTRL_ALU(1)
    S_IMAD_R            R20, R43, R4, R41, CTRL_ALU(1)              ; t*D + k
    S_SHL_I             R21, R43, 2, CTRL_ALU(1)
    S_SHL_I             R22, R43, 10, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R42, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R20, 4, R50, CTRL_ALU(6)
    S_LDG_E_128         R32, R50, 0, CTRL_WR(0, 1)                  ; m[t, k..k+3]
    S_LDS               R54, R21, 0x1200, CTRL_WR(1, 1)             ; m_inv_rms[t] (even R54)
    S_LDS               R56, R22, 0x1400, CTRL_WR(2, 2)             ; acc_old (even R56)
    S_FMUL_R            R17, R24, R32, CTRL_WAIT(1, 1)
    S_FMUL_R            R16, R25, R33, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R34, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R35, R16, CTRL_ALU(4)
    S_FADD_R            R17, R16, R17, CTRL_WAIT(6, 6)              ; dot_m (odd R17, wait 1,2)
    ; acc += dot_m * m_inv_rms ({17o, 54e, 56e} -> 0 bank note!)
    S_FFMA_R            R56, R17, R54, R56, CTRL_ALU(6)
    S_STS               R22, 0x1400, R56, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
.k2v2_p2b_t_nxt:
    S_IADD3_I           R43, R43, 1, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_p2b_t_lp, PRED_PT, CTRL_ALU(5)
.k2v2_p2b_t_dn:
    S_IADD3_I           R41, R41, 1024, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_p2b_k_lp, PRED_PT, CTRL_ALU(5)

.k2v2_p2b_k_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_I             R43, 0, CTRL_ALU(6)
.k2v2_p2b_red_lp:
    S_ISETP_U32_R       CMP_GE, P0, R43, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p2b_r_nxt, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R22, R43, 10, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R42, RZ, CTRL_ALU(6)
    S_LDS               R16, R22, 0x1400, CTRL_WR(0, 2)
    S_WARPSYNC_ALL      CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x1000, R16, CTRL_RD(4, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p2b_red_sync, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x1000, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R25
    S_SHL_I             R25, R43, 9, CTRL_ALU(1)
    S_SHL_I             R26, R40, 2, CTRL_ALU(6)
    S_IADD3_R           R25, R25, R26, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R25, 1, R12, CTRL_YLD(12)
    Q28_STG_E_STRONG_GPU R52, 0x2840, R16, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)
.k2v2_p2b_red_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R43, R43, 1, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_p2b_red_lp, PRED_PT, CTRL_ALU(5)

.k2v2_p2b_r_nxt:
    S_IADD3_R           R40, R40, R7, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_p2b_r_lp, PRED_PT, CTRL_ALU(5)

.k2v2_p2b_dn:
    ; === GRID BARRIER #2 ===
    Q28_GRID_BARRIER    R12, R7, R10, R0, R24, k2v2_b2

    ; ------------------------------------------------------------------------
    ; Phase 3: Broadcast z_global -> SMEM[0x0000], Cooperative FP16 mix_b GEMV
    ;          -> Delta_cta[8][320], Optional v4.1 sum(Delta^2)
    ; ------------------------------------------------------------------------
    S_SHL_I             R21, R6, 7, CTRL_ALU(1)
    S_MOV_R             R20, R0, CTRL_ALU(6)
.k2v2_p3_bz_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .k2v2_p3_bz_dn, PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R22, R20, 127, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P1, R22, R5, CTRL_ALU(1)
    S_SHL_I             R23, R20, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R23, 1, R12, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_YLD(12)
    Q28_LDG_E_STRONG_GPU R24, R52, 0x2840, CTRL_WR(0, 2), PRED_P1
    S_STS               R23, 0x0000, R24, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k2v2_p3_bz_lp, PRED_PT, CTRL_ALU(5)
.k2v2_p3_bz_dn:
    S_ISETP_U32_I       CMP_LT, P0, R0, 64, CTRL_ALU(1)
    S_SHL_I             R20, R0, 2, CTRL_YLD(12)
    S_STS               R20, 0x1000, RZ, CTRL_RD(4, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_MOV_C0            R44, 0x188, CTRL_ALU(1)                     ; mixer_b_fp16_va
    S_MOV_C0            R45, 0x18c, CTRL_ALU(1)
    S_SHL_I             R46, R5, 1, CTRL_ALU(1)
    S_SHL_I             R47, R1, 2, CTRL_ALU(1)
    S_SHL_I             R48, R1, 3, CTRL_ALU(1)
    S_SHL_I             R49, R1, 4, CTRL_ALU(1)
    S_MOV_R             R40, R2, CTRL_ALU(6)                        ; local_row = wid
.k2v2_p3_row_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R15, CTRL_YLD(13)
    S_BRA               .k2v2_p3_row_dn, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R41, R14, R40, RZ, CTRL_ALU(6)
    S_IMAD_R            R42, R41, R46, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R42, 1, R44, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R47, R5, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_YLD(12)
    S_LDG_E_64_EF       R20, R52, 0, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R24, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R21, CTRL_ALU(9)

    S_MOV_I             R43, 0, CTRL_ALU(6)
.k2v2_p3_t_lp:
    S_ISETP_U32_R       CMP_GE, P1, R43, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p3_row_nxt, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R22, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R22, R22, R43, RZ, CTRL_ALU(4)
    S_LOP3_R            R22, R8, R22, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p3_t_nxt, PRED_P1, CTRL_ALU(5)

    S_SHL_I             R22, R43, 9, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R49, RZ, CTRL_ALU(6)
    S_LDS_128           R28, R22, 0x0000, CTRL_WR(0, 2)
    S_FMUL_R            R17, R24, R28, CTRL_WAIT(1, 1)
    S_FMUL_R            R16, R25, R29, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R30, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R31, R16, CTRL_ALU(4)
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R32

    S_ISETP_U32_I       CMP_NE, P1, R1, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p3_t_nxt, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R40, 320, CTRL_ALU(1)
    S_IMAD_I            R32, R43, 1280, RZ, CTRL_ALU(1)
    S_SHL_I             R33, R40, 2, CTRL_ALU(6)
    S_IADD3_R           R32, R32, R33, RZ, CTRL_ALU(1)
    S_SHL_I             R34, R43, 5, CTRL_ALU(1)
    S_SHL_I             R35, R2, 2, CTRL_ALU(6)
    S_IADD3_R           R34, R34, R35, RZ, CTRL_YLD(12)
    S_STS               R32, 0x1400, R16, CTRL_RD(4, 1), PRED_P1
    S_LDS               R35, R34, 0x1000, CTRL_WR(1, 2)
    S_FFMA_R            R35, R16, R16, R35, CTRL_WAIT(2, 6)
    S_STS               R34, 0x1000, R35, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(48, 1)
.k2v2_p3_t_nxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R43, R43, 1, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_p3_t_lp, PRED_PT, CTRL_ALU(5)

.k2v2_p3_row_nxt:
    S_IADD3_I           R40, R40, 8, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_p3_row_lp, PRED_PT, CTRL_ALU(5)
.k2v2_p3_row_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Optional v4.1 delta_rms_match (flags & 4)
    S_LOP3_I            R20, R11, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p4_start, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p3_d2_b, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R2, RZ, CTRL_ALU(4)
    S_LOP3_R            R24, R8, R24, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p3_d2_b, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R2, 5, CTRL_ALU(1)
    S_SHL_I             R25, R1, 2, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(1)
    S_SHL_I             R25, R2, 2, CTRL_ALU(1)
    S_MOV_I             R16, F32_ZERO, CTRL_YLD(12)
    S_LDS               R16, R24, 0x1000, CTRL_WR(0, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R26
    S_SHL_I             R26, R3, 5, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R25, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R26, 1, R12, CTRL_YLD(12)
    Q28_STG_E_STRONG_GPU R52, 0x1440, R16, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)
.k2v2_p3_d2_b:
    ; === GRID BARRIER #3 (v4.1 ONLY!) ===
    Q28_GRID_BARRIER    R12, R7, R10, R0, R24, k2v2_b3

    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p3_d2_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R2, RZ, CTRL_ALU(4)
    S_LOP3_R            R24, R8, R24, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p3_d2_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R25, R2, 2, CTRL_ALU(1)
    S_MOV_R             R20, R1, CTRL_ALU(6)
.k2v2_p3_d2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R7, CTRL_YLD(13)
    S_BRA               .k2v2_p3_d2_fin, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R24, R20, 5, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R24, 1, R12, CTRL_ALU(6)
    Q28_LDG_E_STRONG_GPU R28, R52, 0x1440, CTRL_WR(0, 2)
    S_IADD3_I           R20, R20, 32, RZ, CTRL_WAIT(1, 6)
    S_FADD_R            R16, R16, R28, CTRL_ALU(6)
    S_BRA               .k2v2_p3_d2_lp, PRED_PT, CTRL_ALU(5)
.k2v2_p3_d2_fin:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_LDS               R26, R25, 0x1220, CTRL_WR(0, 2)             ; x_rms_1e6[wid]
    S_FMUL_R            R16, R16, R9, CTRL_ALU(6)
    S_FADD_I            R16, R16, F32_EPS_1E6, CTRL_ALU(6)
    Q28_RSQRT_NR        R28, R16, R29, R30
    S_FMUL_R            R28, R26, R28, CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_YLD(12)
    S_STS               R25, 0x1280, R28, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)
.k2v2_p3_d2_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ------------------------------------------------------------------------
    ; Phase 4a: Flat Coalesced Mixer Update + Save x_out to SMEM for Fused LN
    ; ------------------------------------------------------------------------
.k2v2_p4_start:
    S_MOV_C0            R20, 0x1dc, CTRL_ALU(1)                     ; pass_idx
    S_MOV_C0            R21, 0x1e0, CTRL_ALU(1)                     ; total_passes
    S_MOV_C0            R22, 0x1e4, CTRL_ALU(6)                     ; T_max
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_ALU(6)
    S_SEL_I             R22, R22, 8, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R22, 2, CTRL_ALU(1)
    S_IADD3_I           R23, R22, -2, RZ, CTRL_ALU(6)
    S_SEL_I             R22, R23, 0, P0, CTRL_ALU(1)
    S_LOP3_I            R23, R11, 2, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R23, 0, CTRL_ALU(6)
    S_SEL_I             R24, R24, 0, P0, CTRL_ALU(6)
    S_SEL_R             R24, R20, R24, P1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R24, R22, CTRL_ALU(6)
    S_SEL_R             R16, R24, R22, P0, CTRL_ALU(1)              ; p'
    S_IADD3_I           R25, R20, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R20, 2, RZ, CTRL_ALU(6)
    S_SEL_R             R25, R26, R25, P1, CTRL_ALU(6)
    S_ISUB_R            R26, R21, R25, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P0, R21, R25, CTRL_ALU(6)
    S_SEL_I             R26, R26, 0, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R22, CTRL_ALU(6)
    S_SEL_R             R17, R26, R22, P0, CTRL_ALU(1)              ; r'
    S_LOP3_I            R26, R11, 1, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R27, R4, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_ALU(6)
    S_SEL_I             R27, R27, 4, P0, CTRL_ALU(6)
    S_IMAD_R            R16, R16, R27, RZ, CTRL_ALU(1)
    S_IMAD_R            R17, R17, R27, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(12)
    S_STS               RZ, 0x1304, R16, CTRL_RD(4, 1), PRED_P0
    S_STS               RZ, 0x1308, R17, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_LDS               R16, RZ, 0x1304, CTRL_WR(0, 1)
    S_LDS               R17, RZ, 0x1308, CTRL_WR(1, 2)
    S_MOV_R             R40, R0, CTRL_WAIT(3, 6)                    ; local_c = tid
.k2v2_p4_c_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R15, CTRL_YLD(13)
    S_BRA               .k2v2_p4b_chk, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R41, R14, R40, RZ, CTRL_ALU(1)              ; i
    S_LOP3_I            R22, R11, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R11, 8, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R23, 0, CTRL_ALU(6)
    S_SEL_R             R42, RZ, R41, P1, CTRL_ALU(6)
    S_SHL_I             R42, R42, 2, CTRL_ALU(6)                    ; g_byte
    S_IADD3_R           R43, R16, R42, RZ, CTRL_ALU(1)
    S_IADD3_R           R44, R17, R42, RZ, CTRL_ALU(1)
    S_SEL_I             R45, RZ, 1, P4, CTRL_ALU(1)

    ; Load kappa -> R19
    S_MOV_C0            R54, 0x190, CTRL_ALU(1)
    S_MOV_C0            R55, 0x194, CTRL_ALU(1)
    S_MOV_C0            R56, 0x198, CTRL_ALU(1)
    S_MOV_C0            R57, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R59, 0x1a4, CTRL_ALU(6)
    S_LOP3_R            R24, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R25, R58, R59, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_ALU(6)
    S_SEL_I             R24, R45, 1, P2, CTRL_ALU(1)
    S_SEL_I             R25, R45, 1, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R25, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R42, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R43, 1, R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R44, 1, R58, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R25, F32_ZERO, CTRL_YLD(12)
    S_LDG_E             R19, R54, 0, CTRL_WR(1, 1)
    S_LDG_E             R24, R56, 0, CTRL_WR(2, 1), PRED_P2
    S_LDG_E             R25, R58, 0, CTRL_WR(3, 2), PRED_P3
    S_FADD_R            R19, R19, R24, CTRL_WAIT(6, 6)
    S_FADD_R            R19, R19, R25, CTRL_WAIT(8, 6)              ; kappa (odd R19)

    ; Load gamma -> R20
    S_MOV_C0            R54, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R55, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R57, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R58, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R59, 0x1bc, CTRL_ALU(6)
    S_LOP3_R            R24, R56, R57, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R25, R58, R59, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R25, 0, CTRL_ALU(6)
    S_SEL_I             R24, R45, 1, P2, CTRL_ALU(1)
    S_SEL_I             R25, R45, 1, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R25, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R42, 1, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R43, 1, R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R44, 1, R58, CTRL_ALU(1)
    S_MOV_I             R24, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R25, F32_ZERO, CTRL_YLD(12)
    S_LDG_E             R20, R54, 0, CTRL_WR(1, 1)
    S_LDG_E             R24, R56, 0, CTRL_WR(2, 1), PRED_P2
    S_LDG_E             R25, R58, 0, CTRL_WR(3, 2), PRED_P3
    S_FADD_R            R20, R20, R24, CTRL_WAIT(6, 6)
    S_FADD_R            R20, R20, R25, CTRL_WAIT(8, 6)              ; gamma (even R20)

    ; Apply tanh(kappa) & tanh(gamma) iff (flags&4) != 0 && (flags&8) == 0
    S_LOP3_I            R24, R11, 4, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R24, 0, CTRL_ALU(6)
    S_SEL_I             R24, R45, 1, P2, CTRL_ALU(6)                ; 0 iff v4.1 && !prefolded
    S_ISETP_U32_I       CMP_EQ, P2, R24, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p4_tok_start, PRED_NP2, CTRL_ALU(5)
    Q28_TANH_F32        R19, R19, R25, R26, R27, R28, R29, R30      ; tanh(kappa)
    Q28_TANH_F32        R20, R20, R25, R26, R27, R28, R29, R30      ; tanh(gamma)

.k2v2_p4_tok_start:
    S_SHL_I             R46, R40, 2, CTRL_ALU(1)                    ; local_c * 4
    S_MOV_I             R47, 0, CTRL_ALU(6)                         ; t = 0
.k2v2_p4_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R47, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p4_c_nxt, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R52, 0x168, CTRL_ALU(1)                     ; x_va
    S_MOV_C0            R53, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R56, 0x160, CTRL_ALU(1)                     ; x_out_va
    S_MOV_C0            R57, 0x164, CTRL_ALU(1)
    S_IMAD_R            R48, R47, R4, R41, CTRL_ALU(1)              ; t*D + i
    S_SHL_I             R25, R47, 2, CTRL_ALU(1)                    ; t * 4
    S_IMAD_I            R26, R47, 1280, RZ, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R46, RZ, CTRL_ALU(1)              ; t*1280 + local_c*4
    S_IMAD_WIDE_U32_I   R52, R48, 4, R52, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R56, R48, 4, R56, CTRL_ALU(6)
    S_LDG_E             R28, R52, 0, CTRL_WR(0, 1)                  ; x[t,i] (even R28)

    S_MOV_I             R24, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R24, R24, R47, RZ, CTRL_ALU(4)
    S_LOP3_R            R24, R8, R24, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R24, 0, CTRL_YLD(13)
    S_BRA               .k2v2_p4_st, PRED_P1, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_GE, P1, R40, 320, CTRL_ALU(6)           ; warp-uniform fallback iff local_c >= 320
    S_LDS               R30, R25, 0x1280, CTRL_WR(2, 6)             ; delta_scale (bar 2, P1 ready 6+6=12c!)
    S_BRA               .k2v2_p4_recomp, PRED_P1, CTRL_ALU(5)
    S_LDS               R29, R26, 0x1400, CTRL_WR(1, 2)             ; Delta fast path (bar 1)
    S_BRA               .k2v2_p4_have_d, PRED_PT, CTRL_ALU(5)
.k2v2_p4_recomp:
    ; Arbitrary n_ctas fallback (local_c >= 320): dot(mix_b[i, 0..rank-1], z[t, 0..rank-1])
    S_MOV_C0            R58, 0x188, CTRL_ALU(1)                     ; mixer_b_fp16_va
    S_MOV_C0            R59, 0x18c, CTRL_ALU(1)
    S_SHL_I             R24, R5, 1, CTRL_ALU(1)                     ; rank * 2 bytes/row (even R24)
    S_SHL_I             R33, R47, 9, CTRL_ALU(1)                    ; t * 512 (odd R33)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)                  ; acc_o (odd R29)
    S_MOV_I             R34, F32_ZERO, CTRL_ALU(1)                  ; acc_e (even R34)
    S_MOV_I             R35, 0, CTRL_ALU(6)                         ; r = 0
    S_IMAD_WIDE_U32_R   R58, R41, R24, R58, CTRL_ALU(6)             ; &mix_b[i, 0] ({41o,24e,58e})
.k2v2_p4_rlp:
    S_ISETP_U32_R       CMP_GE, P1, R35, R5, CTRL_YLD(13)
    S_BRA               .k2v2_p4_rdn, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R48, R35, 2, R58, CTRL_ALU(1)               ; &mix_b[i, r]
    S_SHL_I             R24, R35, 2, CTRL_ALU(6)                    ; r * 4
    S_IADD3_R           R24, R33, R24, RZ, CTRL_ALU(6)              ; t*512 + r*4 (uniform -> 0 BC!)
    S_LDG_E_64_EF       R22, R48, 0, CTRL_WR(1, 2)                  ; 4 FP16 weights (bar 1)
    S_NOP               CTRL_WAIT(2, 1)                             ; wait bar 1
    S_F16_TO_F32_H0     R36, R22, CTRL_ALU(1)                       ; 36e
    S_F16_TO_F32_H1     R37, R22, CTRL_ALU(1)                       ; 37o
    S_F16_TO_F32_H0     R38, R23, CTRL_ALU(1)                       ; 38e
    S_F16_TO_F32_H1     R39, R23, CTRL_ALU(1)                       ; 39o
    S_LDS_128           R48, R24, 0x0000, CTRL_WR(1, 9)             ; z[t, r..r+3] (bar 1, 9c HADD2 ready!)
    S_IADD3_I           R35, R35, 4, RZ, CTRL_WAIT(2, 6)            ; wait bar 1
    S_FFMA_R            R29, R36, R48, R29, CTRL_ALU(1)             ; {36e,48e,29o}
    S_FFMA_R            R34, R37, R49, R34, CTRL_ALU(4)             ; {37o,49o,34e}
    S_FFMA_R            R29, R38, R50, R29, CTRL_ALU(1)             ; {38e,50e,29o}
    S_FFMA_R            R34, R39, R51, R34, CTRL_ALU(4)             ; {39o,51o,34e}
    S_BRA               .k2v2_p4_rlp, PRED_PT, CTRL_ALU(5)
.k2v2_p4_rdn:
    S_FADD_R            R29, R29, R34, CTRL_ALU(6)                  ; Delta[t,i] (odd R29)
.k2v2_p4_have_d:
    S_FMUL_R            R29, R29, R30, CTRL_WAIT(7, 6)              ; Delta_eff (odd R29, wait 0,1,2)
    ; x_out = x + kappa*x + gamma*Delta_eff ({19o,28e,28e}, {20e,29o,28e})
    S_FFMA_R            R28, R19, R28, R28, CTRL_ALU(6)
    S_FFMA_R            R28, R20, R29, R28, CTRL_ALU(6)
.k2v2_p4_st:
    S_ISETP_U32_I       CMP_LT, P1, R40, 320, CTRL_ALU(1)           ; SMEM fast-path guard!
    S_STG_E             R56, 0, R28, CTRL_RD_WAIT(4, 1, 1)          ; write x_out[t,i]
    S_NOP               CTRL_YLD(11)                                ; P1 ready >= 12c!
    S_STS               R26, 0x1400, R28, CTRL_RD(5, 2), PRED_P1    ; keep x_out in SMEM iff local_c < 320
    S_IADD3_I           R47, R47, 1, RZ, CTRL_WAIT(48, 6)
    S_BRA               .k2v2_p4_t_lp, PRED_PT, CTRL_ALU(5)

.k2v2_p4_c_nxt:
    S_IADD3_I           R40, R40, 256, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_p4_c_lp, PRED_PT, CTRL_ALU(5)

    ; ------------------------------------------------------------------------
    ; Phase 4b: Optional Fused Downstream input_layernorm Epilogue (flags & 16)
    ;           ZERO extra HBM read of x_out (already in SMEM[0x1400]!)
    ; ------------------------------------------------------------------------
.k2v2_p4b_chk:
    ; Uniform guards BEFORE Barrier #4: (flags&16), coop_scratch_va, ln_out_va, ln_w_va all non-zero!
    S_LOP3_I            R20, R11, 16, LOP3_AND, CTRL_ALU(1)
    S_MOV_C0            R50, 0x1f8, CTRL_ALU(1)                     ; ln_out_va
    S_MOV_C0            R51, 0x1fc, CTRL_ALU(1)
    S_MOV_C0            R52, 0x200, CTRL_ALU(1)                     ; ln_w_va
    S_MOV_C0            R53, 0x204, CTRL_ALU(6)
    S_LOP3_R            R21, R12, R13, LOP3_OR, CTRL_ALU(1)         ; coop_scratch_va nz
    S_LOP3_R            R22, R50, R51, LOP3_OR, CTRL_ALU(1)         ; ln_out_va nz
    S_LOP3_R            R23, R52, R53, LOP3_OR, CTRL_ALU(4)         ; ln_w_va nz
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R21, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R22, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R23, 0, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Reduce sum(x_out[t, 0..c_len-1]^2) from SMEM[0x1400] (fast) / x_out_va (local_c>=320)
    S_MOV_C0            R50, 0x160, CTRL_ALU(1)                     ; x_out_va
    S_MOV_C0            R51, 0x164, CTRL_ALU(1)
    S_MOV_I             R40, 0, CTRL_ALU(6)                         ; t = 0
.k2v2_ln_s1_t:
    S_ISETP_U32_R       CMP_GE, P0, R40, R6, CTRL_YLD(13)
    S_BRA               .k2v2_ln_b4, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_IMAD_I            R42, R40, 1280, RZ, CTRL_ALU(1)             ; t * 1280
    S_MOV_R             R41, R0, CTRL_ALU(6)                        ; local_c = tid
.k2v2_ln_s1_c:
    S_ISETP_U32_R       CMP_GE, P0, R41, R15, CTRL_YLD(13)
    S_BRA               .k2v2_ln_s1_red, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_GE, P1, R41, 320, CTRL_YLD(13)
    S_BRA               .k2v2_ln_s1_hbm, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R43, R41, 2, CTRL_ALU(6)
    S_IADD3_R           R43, R42, R43, RZ, CTRL_ALU(6)
    S_LDS               R25, R43, 0x1400, CTRL_WR(0, 2)             ; x_out SMEM fast path (odd R25)
    S_BRA               .k2v2_ln_s1_acc, PRED_PT, CTRL_ALU(5)
.k2v2_ln_s1_hbm:
    S_IADD3_R           R43, R14, R41, RZ, CTRL_ALU(6)              ; i = c_start + local_c
    S_IMAD_R            R43, R40, R4, R43, CTRL_ALU(6)              ; t*D + i ({40e,4e,43o})
    S_IMAD_WIDE_U32_I   R54, R43, 4, R50, CTRL_ALU(6)               ; &x_out[t, i]
    S_LDG_E             R25, R54, 0, CTRL_WR(0, 2)                  ; x_out HBM fallback (odd R25)
.k2v2_ln_s1_acc:
    S_IADD3_I           R41, R41, 256, RZ, CTRL_WAIT(1, 6)
    S_FFMA_R            R16, R25, R25, R16, CTRL_ALU(6)             ; {25o,25o,16e}
    S_BRA               .k2v2_ln_s1_c, PRED_PT, CTRL_ALU(5)
.k2v2_ln_s1_red:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x1000, R16, CTRL_RD(4, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .k2v2_ln_s1_sync, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x1000, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R25
    S_SHL_I             R25, R3, 5, CTRL_ALU(1)
    S_SHL_I             R26, R40, 2, CTRL_ALU(6)
    S_IADD3_R           R25, R25, R26, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R25, 1, R12, CTRL_YLD(12)
    Q28_STG_E_STRONG_GPU R52, 0x0040, R16, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)
.k2v2_ln_s1_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R40, R40, 1, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_ln_s1_t, PRED_PT, CTRL_ALU(5)

.k2v2_ln_b4:
    ; === GRID BARRIER #4 (Fused input_layernorm ONLY!) ===
    Q28_GRID_BARRIER    R12, R7, R10, R0, R24, k2v2_b4

    ; Warp wid computes xout_inv_rms[wid] -> SMEM[0x1260 + wid*4]
    S_ISETP_U32_R       CMP_GE, P0, R2, R6, CTRL_YLD(13)
    S_BRA               .k2v2_ln_wr, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R25, R2, 2, CTRL_ALU(1)
    S_MOV_R             R20, R1, CTRL_ALU(6)
.k2v2_ln_r_lp:
    S_ISETP_U32_R       CMP_GE, P0, R20, R7, CTRL_YLD(13)
    S_BRA               .k2v2_ln_r_fin, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R24, R20, 5, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R24, 1, R12, CTRL_ALU(6)
    Q28_LDG_E_STRONG_GPU R28, R52, 0x0040, CTRL_WR(0, 2)
    S_IADD3_I           R20, R20, 32, RZ, CTRL_WAIT(1, 6)
    S_FADD_R            R16, R16, R28, CTRL_ALU(6)
    S_BRA               .k2v2_ln_r_lp, PRED_PT, CTRL_ALU(5)
.k2v2_ln_r_fin:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24
    S_LDS               R26, RZ, 0x130c, CTRL_WR(0, 2)              ; ln_eps
    S_FMUL_R            R16, R16, R9, CTRL_WAIT(1, 6)
    S_FADD_R            R16, R16, R26, CTRL_ALU(6)
    Q28_RSQRT_NR        R28, R16, R29, R30
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_YLD(12)
    S_STS               R25, 0x1260, R28, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)

.k2v2_ln_wr:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    ; Write ln_out_va[t, i] = x_out[t, i] * xout_inv_rms[t] * ln_w_eff[i]
    S_MOV_C0            R50, 0x1f8, CTRL_ALU(1)                     ; ln_out_va
    S_MOV_C0            R51, 0x1fc, CTRL_ALU(1)
    S_MOV_C0            R52, 0x200, CTRL_ALU(1)                     ; ln_w_va
    S_MOV_C0            R53, 0x204, CTRL_ALU(6)
    S_LOP3_R            R20, R50, R51, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R21, R11, 32, LOP3_AND, CTRL_ALU(1)         ; unbaked (1+w)
    S_LOP3_I            R22, R11, 64, LOP3_AND, CTRL_ALU(4)         ; FP32 out?
    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R22, 0, CTRL_ALU(1)
    S_MOV_R             R40, R0, CTRL_ALU(6)                        ; local_c = tid
.k2v2_ln_c_lp:
    S_ISETP_U32_R       CMP_GE, P0, R40, R15, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R41, R14, R40, RZ, CTRL_ALU(6)              ; i
    S_IMAD_WIDE_U32_I   R54, R41, 4, R52, CTRL_ALU(6)               ; &ln_w[i]
    S_LDG_E             R18, R54, 0, CTRL_WR(0, 2)                  ; ln_w[i] (bar 0)
    S_FADD_I            R19, R18, F32_ONE, CTRL_WAIT(1, 6)          ; 1 + ln_w[i]
    S_FSEL_R            R18, R19, R18, P3, CTRL_ALU(1)              ; ln_w_eff[i] ONCE!
    S_SHL_I             R46, R40, 2, CTRL_ALU(1)
    S_MOV_I             R47, 0, CTRL_ALU(6)                         ; t = 0
.k2v2_ln_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R47, R6, CTRL_YLD(13)
    S_BRA               .k2v2_ln_c_nxt, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R25, R47, 2, CTRL_ALU(1)
    S_IMAD_I            R26, R47, 1280, RZ, CTRL_ALU(1)
    S_IMAD_R            R48, R47, R4, R41, CTRL_ALU(1)              ; t*D + i
    S_ISETP_U32_I       CMP_GE, P1, R40, 320, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R46, RZ, CTRL_ALU(1)
    S_LDS               R29, R25, 0x1260, CTRL_WR(1, 6)             ; xout_inv_rms (bar 1, P1 ready >= 12c!)
    S_BRA               .k2v2_ln_x_hbm, PRED_P1, CTRL_ALU(5)
    S_LDS               R28, R26, 0x1400, CTRL_WR(0, 2)             ; x_out SMEM fast path (bar 0)
    S_BRA               .k2v2_ln_x_rdy, PRED_PT, CTRL_ALU(5)
.k2v2_ln_x_hbm:
    S_MOV_C0            R58, 0x160, CTRL_ALU(1)                     ; x_out_va
    S_MOV_C0            R59, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R58, R48, 4, R58, CTRL_ALU(6)
    S_LDG_E             R28, R58, 0, CTRL_WR(0, 2)                  ; x_out HBM fallback (bar 0)
.k2v2_ln_x_rdy:
    S_FMUL_R            R28, R28, R29, CTRL_WAIT(3, 6)
    S_FMUL_R            R28, R28, R18, CTRL_ALU(6)                  ; y_ln (FP32)
    S_BRA               .k2v2_ln_f32, PRED_P4, CTRL_ALU(5)
    S_F2F_F16_F32       R29, R28, CTRL_WR(2, 4)                     ; FP16 (bar 2, XU!)
    S_IMAD_WIDE_U32_I   R56, R48, 2, R50, CTRL_ALU(6)
    S_STG_E_U16         R56, 0, R29, CTRL_RD_WAIT(4, 4, 2)
    S_BRA               .k2v2_ln_t_nxt, PRED_PT, CTRL_WAIT(16, 5)
.k2v2_ln_f32:
    S_IMAD_WIDE_U32_I   R56, R48, 4, R50, CTRL_ALU(6)
    S_STG_E             R56, 0, R28, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
.k2v2_ln_t_nxt:
    S_IADD3_I           R47, R47, 1, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_ln_t_lp, PRED_PT, CTRL_ALU(5)
.k2v2_ln_c_nxt:
    S_IADD3_I           R40, R40, 256, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_ln_c_lp, PRED_PT, CTRL_ALU(5)

    ; T <= 1 bypass (0 barriers if flags&16==0; if flags&16!=0, also compute fused LN!)
.k2v2_bypass:
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)                     ; x_va
    S_MOV_C0            R45, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R46, 0x160, CTRL_ALU(1)                     ; x_out_va
    S_MOV_C0            R47, 0x164, CTRL_ALU(6)
    S_LOP3_I            R23, R11, 16, LOP3_AND, CTRL_ALU(4)         ; fused_ln?
    S_ISETP_U32_I       CMP_NE, P3, R23, 0, CTRL_ALU(1)
    S_LOP3_R            R20, R44, R46, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R21, R45, R47, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P4, R20, 0, CTRL_YLD(12)            ; P4 = x_out != x
    S_BRA               .k2v2_bp_copy, PRED_P4, CTRL_ALU(5)
    S_BRA               .k2v2_bp_ln,   PRED_P3, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k2v2_bp_copy:
    S_SHF_R_U32_I       R21, R15, 2, CTRL_ALU(1)
    S_MOV_I             R41, 0, CTRL_ALU(6)
.k2v2_bp_t:
    S_ISETP_U32_R       CMP_GE, P0, R41, R6, CTRL_YLD(13)
    S_BRA               .k2v2_bp_ln_chk, PRED_P0, CTRL_ALU(5)
    S_IMAD_R            R22, R41, R4, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R22, 4, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R50, R22, 4, R46, CTRL_ALU(1)
    S_MOV_R             R20, R0, CTRL_ALU(6)
.k2v2_bp_k:
    S_ISETP_U32_R       CMP_GE, P0, R20, R21, CTRL_YLD(13)
    S_BRA               .k2v2_bp_t_nxt, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R20, 16, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R20, 16, R50, CTRL_ALU(6)
    S_LDG_E_128         R24, R52, 0, CTRL_WR(0, 2)
    S_STG_E_128         R54, 0, R24, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R20, R20, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k2v2_bp_k, PRED_PT, CTRL_ALU(5)
.k2v2_bp_t_nxt:
    S_IADD3_I           R41, R41, 1, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_bp_t, PRED_PT, CTRL_ALU(5)
.k2v2_bp_ln_chk:
    S_BRA               .k2v2_bp_ln, PRED_P3, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k2v2_bp_ln:
    ; Guard coop_scratch_va, ln_out_va, ln_w_va BEFORE touching coop_scratch_va!
    S_MOV_C0            R50, 0x1f8, CTRL_ALU(1)
    S_MOV_C0            R51, 0x1fc, CTRL_ALU(1)
    S_MOV_C0            R52, 0x200, CTRL_ALU(1)
    S_MOV_C0            R53, 0x204, CTRL_ALU(6)
    S_LOP3_R            R20, R12, R13, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R21, R50, R51, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R22, R52, R53, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R21, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R22, 0, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    ; If c_len > 320 and x_out != x, flush bp_copy stores before Phase 4b HBM fallback
    S_ISETP_U32_I       CMP_GT, P0, R15, 320, CTRL_YLD(13)
    S_BRA               .k2v2_bpln_nof, PRED_NP0, CTRL_ALU(5)
    Q28_MEMBAR_ALL_GPU  CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
.k2v2_bpln_nof:
    ; Preload min(c_len, 320) channels of x into SMEM[0x1400] (ZERO SMEM overflow!) & init epoch
    Q28_LDG_E_128_STRONG_GPU R24, R12, 0, CTRL_WR(0, 2)
    S_ISETP_U32_I       CMP_LT, P1, R15, 320, CTRL_ALU(6)
    S_SEL_I             R49, R15, 320, P1, CTRL_WAIT(1, 1)          ; c_smem_lim = min(c_len, 320)
    S_MOV_R             R10, R25, CTRL_ALU(1)                       ; my_epoch
    S_MOV_I             R47, 0, CTRL_ALU(6)
.k2v2_bpln_t:
    S_ISETP_U32_R       CMP_GE, P0, R47, R6, CTRL_YLD(13)
    S_BRA               .k2v2_p4b_chk, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R26, R47, 1280, RZ, CTRL_ALU(1)
    S_MOV_R             R40, R0, CTRL_ALU(6)
.k2v2_bpln_c:
    S_ISETP_U32_R       CMP_GE, P0, R40, R49, CTRL_YLD(13)
    S_BRA               .k2v2_bpln_tnxt, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R41, R14, R40, RZ, CTRL_ALU(6)
    S_IMAD_R            R48, R47, R4, R41, CTRL_ALU(1)
    S_SHL_I             R27, R40, 2, CTRL_ALU(6)
    S_IADD3_R           R27, R26, R27, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R48, 4, R44, CTRL_ALU(6)
    S_LDG_E             R28, R52, 0, CTRL_WR(0, 2)
    S_STS               R27, 0x1400, R28, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R40, R40, 256, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k2v2_bpln_c, PRED_PT, CTRL_ALU(5)
.k2v2_bpln_tnxt:
    S_IADD3_I           R47, R47, 1, RZ, CTRL_ALU(6)
    S_BRA               .k2v2_bpln_t, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 9 (Tier-0): k_loop_lora_shared_a_add_v2_sm70
;   80-SM Persistent Cooperative FP16 Split-K Shared-A Rank-16 LoraGroup!
;   - ONLY ONE L2 Sense-Reversing Grid Barrier!
;   - FP16 A_cat [n_targets*16, Cin] & B_g [Cout, 16] (LDG.E.64.EF + HADD2.F32)
;   - Register-shared weights across B=1..8, 4 lanes/row -> 64 rows/CTA (5120
;     rows in ONE pass across 80 SMs!), 2-shuffle quad reduction, 0% divergence!
;   - grid=(n_ctas, 1, 1) [default 80, 1..80], block=256 (8w),
;     regs=64 (MaxR<=R59), smem=0x3000 (12 KiB <= 16 KiB).
;
;   SMEM layout (0x3000 = 12,288 B, 0 bank conflicts):
;     0x0000..0x07FF : u_gated[4][8][16] f32 (g*512 + t*64 + r*4)
;     0x0800..0x083F : warp reduction scratch [8] f32
;     0x0840..0x084F : [p_idx, r_idx, scale, 0]
;     0x1000..0x2FFF : Phase A acc_smem[8][256] f32 (t*1024 + tid*4)
;
;   cbuf0 ABI:
;     0x160 u64 x_va              [B, x_stride] FP32 (flags&1==0) or FP16 (flags&1==1)
;     0x168 u64 A_cat_fp16_va     [n_targets*16, Cin] FP16
;     0x170 u64 state_va          Optional ACT_STATE_OFF (B=[+16], mask=[+68])
;     0x178 u64 coop_scratch_va   16 KiB L2 barrier + split-K partials scratch
;     0x180 u32 Cin               Input dim (multiple of 4, <= 65536)
;     0x184 u32 x_stride          Input row stride in elements (0 -> Cin)
;     0x188 u32 n_targets         Fused targets in [1..4]
;     0x18c u32 B_imm             Immediate batch (1..8)
;     0x190 u32 pass_idx          Recurrent pass p
;     0x194 u32 total_passes      Total passes T (<=1 && !(flags&8) -> EXIT)
;     0x198 u32 table_rows        Effective trained slot count (0 -> 7)
;     0x19c f32 scale             alpha / 16.0f
;     0x1a0 u32 flags             bit0=x FP16; bit1=y FP16; bit2=0-based pass_idx;
;                                 bit3=run even if T<=1; bit4=read mask from state[+68]
;     0x1a4 u32 n_ctas            Active cooperative CTAs (0 -> 80, max 80)
;     0x1a8 u32 active_mask_imm   Per-slot CDB mask (0 -> 0xFF)
;     0x1ac u32 reserved          0
;     0x1b0 + g*40 (g=0..3)       Per-target descriptor (40 B each, ends 0x250):
;       +0  u64 y_va              [B, y_stride] FP32 or FP16 in-place accum
;       +8  u64 B_fp16_va         [Cout, 16] FP16 lora_b
;       +16 u64 pd_va             Optional [table_rows, 16] FP32 pass_delta
;       +24 u64 rd_va             Optional [table_rows, 16] FP32 rem_delta
;       +32 u32 Cout              Output rows (arbitrary >= 1)
;       +36 u32 y_stride          Output row stride in elements (0 -> Cout)
; ============================================================================

; Helper macro: Target g (0..3) reduces split_k partials & gates u_gated[g][t][r]
;   Active for threads tid in [g*16, g*16+15] (r = tid & 15)
%macro Q28_K3V2_GATE_TARGET 1
    %assign _tbase (0x1b0 + (%1) * 40)
    S_ISETP_U32_I       CMP_LE, P0, R6, %1, CTRL_YLD(13)            ; n_targets <= g?
    S_BRA               .k3v2_gt_sk_%1, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(4)                     ; tid >> 4
    S_ISETP_U32_I       CMP_NE, P0, R20, %1, CTRL_YLD(13)
    S_BRA               .k3v2_gt_sk_%1, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R21, R0, 15, LOP3_AND, CTRL_ALU(1)          ; r = tid & 15
    S_LDS               R22, RZ, 0x0840, CTRL_WR(0, 1)              ; p_idx
    S_LDS               R23, RZ, 0x0844, CTRL_WR(1, 1)              ; r_idx
    S_LDS               R24, RZ, 0x0848, CTRL_WR(2, 2)              ; scale
    S_MOV_C0            R44, (_tbase + 16), CTRL_ALU(1)             ; pd_va
    S_MOV_C0            R45, (_tbase + 20), CTRL_ALU(1)
    S_MOV_C0            R46, (_tbase + 24), CTRL_ALU(1)             ; rd_va
    S_MOV_C0            R47, (_tbase + 28), CTRL_ALU(6)
    S_LOP3_R            R25, R44, R45, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R26, R46, R47, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R25, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R26, 0, CTRL_WAIT(3, 6)         ; wait p_idx, r_idx
    S_SHL_I             R22, R22, 4, CTRL_ALU(1)                    ; p_idx * 16
    S_SHL_I             R23, R23, 4, CTRL_ALU(6)                    ; r_idx * 16
    S_IADD3_R           R22, R22, R21, RZ, CTRL_ALU(1)              ; p_idx*16 + r
    S_IADD3_R           R23, R23, R21, RZ, CTRL_ALU(6)              ; r_idx*16 + r
    S_IMAD_WIDE_U32_I   R44, R22, 4, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R23, 4, R46, CTRL_ALU(1)
    S_MOV_I             R27, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R28, F32_ZERO, CTRL_YLD(12)
    S_LDG_E             R27, R44, 0, CTRL_WR(3, 1), PRED_P1         ; pd
    S_LDG_E             R28, R46, 0, CTRL_WR(4, 2), PRED_P2         ; rd
    S_FADD_I            R27, R27, F32_ONE, CTRL_WAIT(8, 6)          ; 1 + pd
    S_FADD_R            R27, R27, R28, CTRL_WAIT(16, 6)             ; 1 + pd + rd
    S_FMUL_R            R27, R27, R24, CTRL_WAIT(4, 6)              ; gate_eff = (1+pd+rd)*scale

    ; Reduce split_k partials for each t = 0..B-1 -> SMEM[0x0000 + g*512 + t*64 + r*4]
    S_IMAD_R            R29, R0, R14, RZ, CTRL_ALU(1)               ; base_task = tid * split_k
    S_SHL_I             R30, R21, 2, CTRL_ALU(1)                    ; r * 4
    S_MOV_I             R31, 0, CTRL_ALU(6)                         ; t = 0
.k3v2_gt_t_%1:
    S_ISETP_U32_R       CMP_GE, P1, R31, R7, CTRL_YLD(13)
    S_BRA               .k3v2_gt_sk_%1, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(1)
    S_SHL_I             R32, R31, 2, CTRL_ALU(1)                    ; t * 4
    S_MOV_I             R33, 0, CTRL_ALU(6)                         ; ks = 0
.k3v2_gt_ks_%1:
    S_ISETP_U32_R       CMP_GE, P1, R33, R14, CTRL_YLD(13)
    S_BRA               .k3v2_gt_st_%1, PRED_P1, CTRL_ALU(5)
    S_IADD3_R           R34, R29, R33, RZ, CTRL_ALU(6)              ; task = base_task + ks
    S_SHL_I             R34, R34, 5, CTRL_ALU(6)                    ; task * 32
    S_IADD3_R           R34, R34, R32, RZ, CTRL_ALU(6)              ; task*32 + t*4
    S_IMAD_WIDE_U32_I   R52, R34, 1, R12, CTRL_ALU(6)
    Q28_LDG_E_STRONG_GPU R35, R52, 0x0040, CTRL_WR(0, 2)
    S_IADD3_I           R33, R33, 1, RZ, CTRL_WAIT(1, 6)
    S_FADD_R            R16, R16, R35, CTRL_ALU(6)
    S_BRA               .k3v2_gt_ks_%1, PRED_PT, CTRL_ALU(5)
.k3v2_gt_st_%1:
    S_FMUL_R            R16, R16, R27, CTRL_ALU(1)                  ; u_gated
    S_SHL_I             R34, R31, 6, CTRL_ALU(6)                    ; t * 64
    S_IADD3_R           R34, R34, R30, RZ, CTRL_ALU(6)              ; t*64 + r*4
    S_STS               R34, ((%1) * 512), R16, CTRL_RD(4, 2)
    S_IADD3_I           R31, R31, 1, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k3v2_gt_t_%1, PRED_PT, CTRL_ALU(5)
.k3v2_gt_sk_%1:
    S_WARPSYNC_ALL      CTRL_ALU(6)
%endmacro

; Helper macro: Cooperative 80-SM FP16 B_g GEMV accumulate for target g (0..3)
;   4 lanes per output row -> 64 rows/CTA -> 5120 rows in ONE pass across 80 SMs!
%macro Q28_K3V2_APPLY_TARGET 1
    %assign _tbase (0x1b0 + (%1) * 40)
    S_ISETP_U32_I       CMP_LE, P0, R6, %1, CTRL_YLD(13)
    S_BRA               .k3v2_ap_sk_%1, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R44, (_tbase + 0),  CTRL_ALU(1)             ; y_va
    S_MOV_C0            R45, (_tbase + 4),  CTRL_ALU(1)
    S_MOV_C0            R46, (_tbase + 8),  CTRL_ALU(1)             ; B_fp16_va
    S_MOV_C0            R47, (_tbase + 12), CTRL_ALU(1)
    S_MOV_C0            R48, (_tbase + 32), CTRL_ALU(1)             ; Cout
    S_MOV_C0            R49, (_tbase + 36), CTRL_ALU(6)             ; y_stride
    S_ISETP_U32_I       CMP_NE, P0, R49, 0, CTRL_ALU(6)
    S_SEL_R             R49, R49, R48, P0, CTRL_ALU(1)              ; y_stride = y_stride ? y_stride : Cout

    ; sub_id (R36) = lane >> 2 (0..7), quad (R37) = lane & 3 (0..3)
    ; row_warp_base (R40) = cta_id*64 + wid*8; grid_stride (R41) = n_ctas*64
    S_SHF_R_U32_I       R36, R1, 2, CTRL_ALU(1)
    S_LOP3_I            R37, R1, 3, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R40, R3, 6, CTRL_ALU(1)                     ; cta_id * 64
    S_SHL_I             R41, R8, 6, CTRL_ALU(1)                     ; n_ctas * 64
    S_SHL_I             R42, R2, 3, CTRL_ALU(6)                     ; wid * 8
    S_IADD3_R           R40, R40, R42, RZ, CTRL_ALU(1)              ; row_warp_base
    S_SHL_I             R38, R37, 3, CTRL_ALU(1)                    ; quad * 8 bytes (4 fp16)
    S_SHL_I             R39, R37, 4, CTRL_ALU(1)                    ; quad * 16 bytes (4 fp32)
    S_LOP3_I            R42, R11, 2, LOP3_AND, CTRL_ALU(4)          ; y_fp16 flag
    S_ISETP_U32_I       CMP_NE, P4, R42, 0, CTRL_ALU(1)             ; P4 = y is FP16
    S_ISETP_U32_I       CMP_EQ, P3, R37, 0, CTRL_ALU(6)             ; P3 = (quad == 0)
.k3v2_ap_lp_%1:
    S_ISETP_U32_R       CMP_GE, P0, R40, R48, CTRL_YLD(13)          ; warp-uniform row_warp_base >= Cout?
    S_BRA               .k3v2_ap_sk_%1, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R34, R40, R36, RZ, CTRL_ALU(6)              ; row = row_warp_base + sub_id (even R34!)
    S_ISETP_U32_R       CMP_LT, P1, R34, R48, CTRL_ALU(1)           ; P1 = (row < Cout)
    S_SHL_I             R50, R34, 5, CTRL_ALU(6)                    ; row * 32 bytes (16 fp16)
    S_IADD3_R           R50, R50, R38, RZ, CTRL_ALU(6)              ; row*32 + quad*8
    S_IMAD_WIDE_U32_I   R52, R50, 1, R46, CTRL_ALU(1)               ; &B_fp16[row, quad*4]
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_YLD(12)
    S_LDG_E_64_EF       R20, R52, 0, CTRL_WR(0, 2), PRED_P1         ; 4 FP16 weights ONCE!
    S_NOP               CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R24, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R21, CTRL_ALU(9)                       ; R24..R27 ready (9c)!

    ; P2 = (row < Cout) && (quad == 0)
    S_SEL_I             R50, RZ, 1, P1, CTRL_ALU(6)
    S_SEL_I             R50, R50, 1, P3, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R50, 0, CTRL_ALU(1)             ; P2 = writer lane!

    ; Loop t = 0..B-1 reusing B_fp16 weights in R24..R27!
    S_MOV_I             R51, 0, CTRL_ALU(6)                         ; t = 0
.k3v2_ap_t_%1:
    S_ISETP_U32_R       CMP_GE, P0, R51, R7, CTRL_YLD(13)
    S_BRA               .k3v2_ap_nxt_%1, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R22, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R22, R22, R51, RZ, CTRL_ALU(4)
    S_LOP3_R            R22, R9, R22, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)
    S_BRA               .k3v2_ap_tnxt_%1, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R22, R51, 6, CTRL_ALU(6)                    ; t * 64
    S_IADD3_R           R22, R22, R39, RZ, CTRL_ALU(6)              ; t*64 + quad*16
    S_LDS_128           R28, R22, ((%1) * 512), CTRL_WR(0, 2)       ; u_gated[g][t][quad*4..+3]
    S_FMUL_R            R17, R24, R28, CTRL_WAIT(1, 1)
    S_FMUL_R            R16, R25, R29, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R30, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R31, R16, CTRL_ALU(4)
    S_FADD_R            R16, R16, R17, CTRL_ALU(6)
    ; 2-shuffle quad reduction (4 lanes -> 16 rank elems!)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_SHFL_BFLY         R22, R16, 2, CTRL_WR(0, 2)
    S_FADD_R            R16, R16, R22, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R22, R16, 1, CTRL_WR(0, 2)
    S_FADD_R            R16, R16, R22, CTRL_WAIT(1, 6)              ; R16 = delta_y

    S_IMAD_R            R50, R51, R49, R34, CTRL_ALU(6)             ; t*y_stride + row ({51o,49o,34e} -> 0 bank note!)
    S_BRA               .k3v2_ap_f16_%1, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R50, 4, R44, CTRL_YLD(12)
    S_LDG_E             R22, R52, 0, CTRL_WR(1, 2), PRED_P2
    S_FADD_R            R22, R22, R16, CTRL_WAIT(2, 6)
    S_STG_E             R52, 0, R22, CTRL_RD(4, 2), PRED_P2
    S_BRA               .k3v2_ap_tnxt_%1, PRED_PT, CTRL_WAIT(16, 5)
.k3v2_ap_f16_%1:
    S_IMAD_WIDE_U32_I   R52, R50, 2, R44, CTRL_YLD(12)
    S_LDG_E_U16         R22, R52, 0, CTRL_WR(1, 2), PRED_P2
    S_F16_TO_F32_H0     R23, R22, CTRL_WAIT(2, 9)
    S_FADD_R            R23, R23, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R22, R23, CTRL_WR(2, 4)
    S_STG_E_U16         R52, 0, R22, CTRL_RD_WAIT(4, 4, 2), PRED_P2
    S_NOP               CTRL_WAIT(16, 1)
.k3v2_ap_tnxt_%1:
    S_IADD3_I           R51, R51, 1, RZ, CTRL_ALU(6)
    S_BRA               .k3v2_ap_t_%1, PRED_PT, CTRL_ALU(5)

.k3v2_ap_nxt_%1:
    S_IADD3_R           R40, R40, R41, RZ, CTRL_ALU(6)              ; row_warp_base += n_ctas*64
    S_BRA               .k3v2_ap_lp_%1, PRED_PT, CTRL_ALU(5)
.k3v2_ap_sk_%1:
%endmacro

Q28_PAD_256
k_loop_lora_shared_a_add_v2_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)

    S_MOV_C0            R4,  0x180, CTRL_ALU(1)                     ; Cin
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)                     ; x_stride
    S_MOV_C0            R6,  0x188, CTRL_ALU(1)                     ; n_targets
    S_MOV_C0            R7,  0x18c, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R8,  0x1a4, CTRL_ALU(1)                     ; n_ctas
    S_MOV_C0            R9,  0x1a8, CTRL_ALU(1)                     ; active_mask_imm
    S_MOV_C0            R11, 0x1a0, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)                     ; coop_scratch_va lo
    S_MOV_C0            R13, 0x17c, CTRL_ALU(1)                     ; coop_scratch_va hi
    S_MOV_C0            R16, 0x170, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x174, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x194, CTRL_ALU(6)                     ; total_passes

    ; T <= 1 bypass unless flags & 8 (control_t1 / coda)
    S_LOP3_I            R19, R11, 8, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R18, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R19, 0, CTRL_ALU(6)
    S_SEL_I             R20, RZ, 1, P0, CTRL_ALU(6)
    S_SEL_I             R20, R20, 1, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R20, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    ; Resolve dynamic B & optional active_mask from state_va
    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_ALU(1)
    S_LOP3_I            R21, R11, 16, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R21, 0, CTRL_ALU(6)
    S_SEL_I             R22, RZ, 1, P0, CTRL_ALU(6)
    S_SEL_I             R22, R22, 1, P1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(12)
    S_LDG_E             R7,  R16, 16, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R9,  R16, 68, CTRL_WR(4, 2), PRED_P1

    ; Defaults: x_stride=Cin, n_ctas=80 (<=80), B<=8, mask=0xFF if !P1 && 0
    S_ISETP_U32_I       CMP_NE, P2, R5, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R8, 0, CTRL_ALU(6)
    S_SEL_R             R5,  R5, R4, P2, CTRL_ALU(1)
    S_SEL_I             R8,  R8, 80, P3, CTRL_WAIT(31, 6)
    S_ISETP_U32_I       CMP_LE, P2, R8, 80, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P3, R7, 8,  CTRL_ALU(6)
    S_SEL_I             R8,  R8, 80, P2, CTRL_ALU(1)
    S_SEL_I             R7,  R7, 8,  P3, CTRL_ALU(1)
    S_MOV_C0            R23, 0x1a8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R23, 0, CTRL_ALU(6)
    S_SEL_I             R23, R23, 0xff, P2, CTRL_ALU(6)
    S_SEL_R             R9,  R9,  R23, P1, CTRL_ALU(1)

    S_SHF_R_U32_I       R2,  R0, 5, CTRL_ALU(1)                     ; wid (0..7)
    S_LOP3_R            R20, R12, R13, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_GE, P0, R3, R8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R7, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R4, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R6, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R20, 0, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P4, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P0, R6, 4, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Read initial barrier epoch -> R10
    Q28_LDG_E_128_STRONG_GPU R24, R12, 0, CTRL_WR(0, 2)

    ; Compute total_rows (R15) = n_targets * 16, split_k (R14) = max(1, floor(n_ctas / total_rows))
    S_SHL_I             R15, R6, 4, CTRL_WAIT(1, 6)
    S_MOV_R             R10, R25, CTRL_ALU(1)                       ; my_epoch
    Q28_FLOOR_DIV_U32   R14, R8, R15, R20, R21, R22
    S_ISETP_U32_I       CMP_GT, P0, R14, 0, CTRL_ALU(6)
    S_SEL_I             R14, R14, 1, P0, CTRL_ALU(6)                ; split_k >= 1

    ; ------------------------------------------------------------------------
    ; Phase A: Split-K Cooperative FP16 A_cat GEMV (register-shared B=1..8!)
    ; ------------------------------------------------------------------------
    S_IMAD_R            R40, R15, R14, RZ, CTRL_ALU(1)              ; n_tasks = total_rows * split_k
    S_SHF_R_U32_I       R20, R4, 2, CTRL_ALU(6)                     ; Cin4 = Cin >> 2
    S_IADD3_R           R20, R20, R14, RZ, CTRL_ALU(6)
    S_IADD3_I           R20, R20, -1, RZ, CTRL_ALU(6)
    Q28_FLOOR_DIV_U32   R41, R20, R14, R21, R22, R23                ; k_chunks
    S_SHL_I             R41, R41, 2, CTRL_ALU(1)                    ; k_slice = k_chunks * 4
    S_MOV_R             R42, R3, CTRL_ALU(6)                        ; task = cta_id
.k3v2_pa_task_lp:
    S_ISETP_U32_R       CMP_GE, P0, R42, R40, CTRL_YLD(13)
    S_BRA               .k3v2_pa_dn, PRED_P0, CTRL_ALU(5)

    ; row = floor(task / split_k), ks = task - row * split_k
    Q28_FLOOR_DIV_U32   R43, R42, R14, R20, R21, R22                ; row
    S_IMAD_R            R20, R43, R14, RZ, CTRL_ALU(6)
    S_ISUB_R            R44, R42, R20, CTRL_ALU(6)                  ; ks
    S_IMAD_R            R45, R44, R41, RZ, CTRL_ALU(6)              ; ks * k_slice
    S_ISETP_U32_R       CMP_LT, P0, R45, R4, CTRL_ALU(6)
    S_SEL_R             R45, R45, R4, P0, CTRL_ALU(6)               ; k_start
    S_IADD3_R           R46, R45, R41, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R46, R4, CTRL_ALU(6)
    S_SEL_R             R46, R46, R4, P0, CTRL_ALU(6)               ; k_end

    ; Zero acc_smem[0..B-1][tid] at 0x1000 + t*1024 + tid*4
    S_SHL_I             R47, R0, 2, CTRL_ALU(1)                     ; tid * 4
    S_MOV_I             R48, 0, CTRL_ALU(6)                         ; t = 0
.k3v2_pa_z_lp:
    S_ISETP_U32_R       CMP_GE, P0, R48, R7, CTRL_YLD(13)
    S_BRA               .k3v2_pa_z_dn, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R49, R48, 10, CTRL_ALU(6)
    S_IADD3_R           R49, R49, R47, RZ, CTRL_ALU(6)
    S_STS               R49, 0x1000, RZ, CTRL_RD(4, 2)
    S_IADD3_I           R48, R48, 1, RZ, CTRL_WAIT(16, 6)
    S_BRA               .k3v2_pa_z_lp, PRED_PT, CTRL_ALU(5)
.k3v2_pa_z_dn:

    ; row_base = A_cat_fp16_va + row * Cin * 2
    S_MOV_C0            R50, 0x168, CTRL_ALU(1)                     ; A_cat_fp16_va
    S_MOV_C0            R51, 0x16c, CTRL_ALU(1)
    S_SHL_I             R49, R4, 1, CTRL_ALU(1)                     ; Cin * 2 bytes/row
    S_SHL_I             R48, R0, 2, CTRL_ALU(6)                     ; tid * 4
    S_IMAD_WIDE_U32_R   R50, R43, R49, R50, CTRL_ALU(1)             ; row_base
    S_IADD3_R           R48, R45, R48, RZ, CTRL_ALU(1)              ; k = k_start + tid*4
    S_LOP3_I            R20, R11, 1, LOP3_AND, CTRL_ALU(4)          ; x_fp16 flag
    S_ISETP_U32_I       CMP_NE, P3, R20, 0, CTRL_ALU(6)             ; P3 = x is FP16
.k3v2_pa_k_lp:
    S_ISETP_U32_R       CMP_GE, P0, R48, R46, CTRL_YLD(13)
    S_BRA               .k3v2_pa_k_dn, PRED_P0, CTRL_ALU(5)

    ; Load 4 FP16 weights A_cat[row, k..k+3] ONCE across B=1..8!
    S_IMAD_WIDE_U32_I   R52, R48, 2, R50, CTRL_ALU(6)
    S_LDG_E_64_EF       R20, R52, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R24, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R21, CTRL_ALU(9)                       ; R24..R27 ready!

    ; Loop t = 0..B-1
    S_MOV_I             R49, 0, CTRL_ALU(6)                         ; t = 0
.k3v2_pa_t_lp:
    S_ISETP_U32_R       CMP_GE, P1, R49, R7, CTRL_YLD(13)
    S_BRA               .k3v2_pa_k_nxt, PRED_P1, CTRL_ALU(5)
    S_MOV_I             R20, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R20, R20, R49, RZ, CTRL_ALU(4)
    S_LOP3_R            R20, R9, R20, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R20, 0, CTRL_YLD(13)
    S_BRA               .k3v2_pa_t_nxt, PRED_P1, CTRL_ALU(5)

    S_MOV_C0            R52, 0x160, CTRL_ALU(1)                     ; x_va
    S_MOV_C0            R53, 0x164, CTRL_ALU(1)
    S_IMAD_R            R22, R49, R5, R48, CTRL_ALU(1)              ; t*x_stride + k ({49o,5o,48e})
    S_SHL_I             R23, R49, 10, CTRL_ALU(6)                   ; t * 1024
    S_IADD3_R           R23, R23, R47, RZ, CTRL_ALU(6)              ; t*1024 + tid*4
    S_LDS               R54, R23, 0x1000, CTRL_WR(2, 1)             ; acc_old (bar 2)
    S_BRA               .k3v2_pa_xf16, PRED_P3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R52, R22, 4, R52, CTRL_ALU(6)
    S_LDG_E_128         R28, R52, 0, CTRL_WR(1, 2)                  ; x[0..3] FP32 (bar 1)
    S_BRA               .k3v2_pa_dot, PRED_PT, CTRL_WAIT(2, 5)
.k3v2_pa_xf16:
    S_IMAD_WIDE_U32_I   R52, R22, 2, R52, CTRL_ALU(6)
    S_LDG_E_64          R20, R52, 0, CTRL_WR(1, 2)                  ; x[0..3] FP16 (bar 1)
    S_NOP               CTRL_WAIT(2, 1)
    S_F16_TO_F32_H0     R28, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R21, CTRL_ALU(9)
.k3v2_pa_dot:
    S_FMUL_R            R17, R24, R28, CTRL_ALU(1)
    S_FMUL_R            R16, R25, R29, CTRL_ALU(4)
    S_FFMA_R            R17, R26, R30, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R31, R16, CTRL_ALU(4)
    S_FADD_R            R16, R16, R17, CTRL_WAIT(4, 6)              ; wait acc_old (bar 2)
    S_FADD_R            R54, R54, R16, CTRL_ALU(6)
    S_STS               R23, 0x1000, R54, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
.k3v2_pa_t_nxt:
    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(6)
    S_BRA               .k3v2_pa_t_lp, PRED_PT, CTRL_ALU(5)

.k3v2_pa_k_nxt:
    S_IADD3_I           R48, R48, 1024, RZ, CTRL_ALU(6)
    S_BRA               .k3v2_pa_k_lp, PRED_PT, CTRL_ALU(5)

.k3v2_pa_k_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    ; Reduce acc_smem[t][0..255] -> coop_scratch[0x0040 + task*32 + t*4]
    S_MOV_I             R49, 0, CTRL_ALU(6)                         ; t = 0
.k3v2_pa_red_lp:
    S_ISETP_U32_R       CMP_GE, P0, R49, R7, CTRL_YLD(13)
    S_BRA               .k3v2_pa_task_nxt, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R23, R49, 10, CTRL_ALU(6)
    S_IADD3_R           R23, R23, R47, RZ, CTRL_ALU(6)
    S_LDS               R16, R23, 0x1000, CTRL_WR(0, 2)
    S_WARPSYNC_ALL      CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R24
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(1)
    S_SHL_I             R24, R2, 2, CTRL_YLD(12)
    S_STS               R24, 0x0800, R16, CTRL_RD(4, 2), PRED_P1
    S_WARPSYNC_ALL      CTRL_WAIT(16, 6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .k3v2_pa_red_sync, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P1, R1, 8, CTRL_ALU(1)
    S_SHL_I             R24, R1, 2, CTRL_YLD(12)
    S_MOV_I             R16, F32_ZERO, CTRL_ALU(4)
    S_LDS               R16, R24, 0x0800, CTRL_WR(0, 2), PRED_P1
    S_NOP               CTRL_WAIT(1, 6)
    Q28_WARP_SUM_F32    R16, R25
    S_SHL_I             R25, R42, 5, CTRL_ALU(1)                    ; task * 32
    S_SHL_I             R26, R49, 2, CTRL_ALU(6)                    ; t * 4
    S_IADD3_R           R25, R25, R26, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R1, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R25, 1, R12, CTRL_YLD(12)
    Q28_STG_E_STRONG_GPU R52, 0x0040, R16, CTRL_RD(4, 2), PRED_P1
    S_NOP               CTRL_WAIT(16, 1)
.k3v2_pa_red_sync:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(6)
    S_BRA               .k3v2_pa_red_lp, PRED_PT, CTRL_ALU(5)

.k3v2_pa_task_nxt:
    S_IADD3_R           R42, R42, R8, RZ, CTRL_ALU(6)               ; task += n_ctas
    S_BRA               .k3v2_pa_task_lp, PRED_PT, CTRL_ALU(5)

.k3v2_pa_dn:
    ; === SINGLE GRID BARRIER ===
    Q28_GRID_BARRIER    R12, R8, R10, R0, R24, k3v2_b1

    ; ------------------------------------------------------------------------
    ; Phase B1: Compute clamped (p_idx, r_idx, scale) -> SMEM[0x0840..0x0848]
    ;           and populate u_gated[4][8][16] at SMEM[0x0000..0x07FF]
    ; ------------------------------------------------------------------------
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)                     ; pass_idx
    S_MOV_C0            R21, 0x194, CTRL_ALU(1)                     ; total_passes
    S_MOV_C0            R22, 0x198, CTRL_ALU(1)                     ; table_rows
    S_MOV_C0            R27, 0x19c, CTRL_ALU(6)                     ; scale
    S_ISETP_U32_I       CMP_NE, P0, R22, 0, CTRL_ALU(6)
    S_SEL_I             R22, R22, 7, P0, CTRL_ALU(6)                ; default table_rows=7
    S_ISETP_U32_I       CMP_GT, P0, R22, 1, CTRL_ALU(1)
    S_IADD3_I           R23, R22, -1, RZ, CTRL_ALU(6)
    S_SEL_I             R22, R23, 0, P0, CTRL_ALU(1)                ; max_tbl = max(rows-1, 0)
    S_LOP3_I            R23, R11, 4, LOP3_AND, CTRL_ALU(1)          ; 0-based flag (flags&4)
    S_IADD3_I           R24, R20, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GT, P0, R20, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R23, 0, CTRL_ALU(6)             ; P1 = 0-based
    S_SEL_I             R24, R24, 0, P0, CTRL_ALU(6)
    S_SEL_R             R24, R20, R24, P1, CTRL_ALU(6)              ; p_raw
    S_ISETP_U32_R       CMP_LT, P0, R24, R22, CTRL_ALU(6)
    S_SEL_R             R16, R24, R22, P0, CTRL_ALU(1)              ; p_idx
    S_IADD3_I           R25, R20, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R20, 2, RZ, CTRL_ALU(6)
    S_SEL_R             R25, R26, R25, P1, CTRL_ALU(6)              ; r_sub
    S_ISUB_R            R26, R21, R25, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P0, R21, R25, CTRL_ALU(6)
    S_SEL_I             R26, R26, 0, P0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R26, R22, CTRL_ALU(6)
    S_SEL_R             R17, R26, R22, P0, CTRL_ALU(1)              ; r_idx
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(12)
    S_STS               RZ, 0x0840, R16, CTRL_RD(4, 1), PRED_P0
    S_STS               RZ, 0x0844, R17, CTRL_RD(4, 1), PRED_P0
    S_STS               RZ, 0x0848, R27, CTRL_RD(5, 2), PRED_P0
    S_WARPSYNC_ALL      CTRL_WAIT(48, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    Q28_K3V2_GATE_TARGET 0
    Q28_K3V2_GATE_TARGET 1
    Q28_K3V2_GATE_TARGET 2
    Q28_K3V2_GATE_TARGET 3
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; u_gated[4][8][16] ready!

    ; ------------------------------------------------------------------------
    ; Phase B2: Cooperative 80-SM FP16 B_g GEMV Accumulate (targets 0..3)
    ; ------------------------------------------------------------------------
    Q28_K3V2_APPLY_TARGET 0
    Q28_K3V2_APPLY_TARGET 1
    Q28_K3V2_APPLY_TARGET 2
    Q28_K3V2_APPLY_TARGET 3

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 10 (Tier-1): k_loop_treewy_gdn_verify_sm70
;   Tree-Structured WY Householder Gated DeltaNet Verification & Single-Path
;   In-Place Commit (arXiv:2608.20961) - 128x GDN rollback memory cut!
;   Evaluates ALL N <= 16 nodes of ANY topological verification tree (or
;   linear chain when parent_va == 0) against S_0 WITHOUT mutating S_0, and
;   optionally commits ONLY the winning path anc(win_node) in-place (win_node
;   == -1 leaves S_0 bit-exact untouched!).
;
;   grid=(n_vheads, 1, 1), block=128 (4w), regs=64 (MaxR<=R47, Volta +2 hw regs), smem=0x4C00 (19 KiB)
;   SMEM layout (0 bank conflicts!):
;     0x0000..0x1FFF : K_smem[16][128] f32 (8 KiB)
;     0x2000..0x3FFF : Q_smem[16][128] f32 (8 KiB)
;     0x4000..0x43FF : L_mat[16][16]   f32 (1 KiB)
;     0x4400..0x47FF : M_qk[16][16]    f32 (1 KiB)
;     0x4800..0x483F : parent[16]      i32
;     0x4840..0x487F : anc_mask[16]    u32
;     0x4880..0x48BF : ell2_hi[16]     f32 (cumulative log2 decay high part <= 0)
;     0x48C0..0x48FF : beta[16]        f32
;     0x4900..0x493F : gamma_init[16]  f32 (2^(ell2_hi+ell2_lo), <= 2 ULP Cody-Waite!)
;     0x4940..0x497F : win_gamma[16]   f32 (2^((ell2[win]-ell2[j])) for j in anc(win))
;     0x4980..0x49BF : ell2_lo[16]     f32 (Cody-Waite + Knuth TwoSum log2 low part)
;     0x4A00..0x4AFF : d_vec[4][16]    f32 (per-warp pseudo-value d[0..N-1])
;     0x4B00..0x4BFF : sq_vec[4][16]   f32 (per-warp S_0 q_i)
;
;   cbuf0 ABI:
;     0x160 u64 q_va           [N, q_stride] FP32
;     0x168 u64 k_va           [N, k_stride] FP32
;     0x170 u64 v_va           [N, v_stride] FP32
;     0x178 u64 g_va           [N, g_stride] FP32 (linear g if flags&3==0; ln(g) if 1; log2(g) if 2)
;     0x180 u64 beta_va        [N, b_stride] FP32
;     0x188 u64 ssm_state_va   [n_vheads, 128, 128] FP32 S_0 [vh, vc, k]
;     0x190 u64 y_out_va       Optional [N, y_stride] FP32 outputs (0 -> skip)
;     0x198 u64 parent_va      Optional [N] i32 topological parents (-1=root; 0 -> linear i-1)
;     0x1a0 u64 state_va       Optional ACT_STATE_OFF (reads N=[+16] when N_imm==0)
;     0x1a8 u32 N_imm          Tree node count 1..16 (0 -> state_va[+16])
;     0x1ac i32 win_node       Winning node to commit in-place (-1 -> do NOT mutate S_0!)
;     0x1b0 u32 n_vheads       Local V-heads (0 -> 24)
;     0x1b4 u32 n_kheads       Local K-heads pow2 (0 -> 8; kh = vh & (n_kheads - 1))
;     0x1b8 u32 q_stride       Q row stride in floats (0 -> n_kheads*128)
;     0x1bc u32 k_stride       K row stride in floats (0 -> n_kheads*128)
;     0x1c0 u32 v_stride       V row stride in floats (0 -> n_vheads*128)
;     0x1c4 u32 y_stride       Y row stride in floats (0 -> n_vheads*128)
;     0x1c8 u32 g_stride       g row stride in floats (0 -> 64)
;     0x1cc u32 b_stride       beta row stride in floats (0 -> 64)
;     0x1d0 u32 flags          bits 1:0: 0=linear g, 1=natural ln(g), 2=log2(g)
; ============================================================================
Q28_PAD_256
k_loop_treewy_gdn_verify_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..127)
    S_S2R               R1,  SR_LANEID,  CTRL_WR(1, 1)              ; lane (0..31)
    S_S2R               R3,  SR_CTAID_X, CTRL_WR(2, 1)              ; vh

    S_MOV_C0            R5,  0x1a8, CTRL_ALU(1)                     ; N_imm
    S_MOV_C0            R6,  0x1ac, CTRL_ALU(1)                     ; win_node (i32)
    S_MOV_C0            R7,  0x1d0, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R8,  0x1b8, CTRL_ALU(1)                     ; q_stride
    S_MOV_C0            R9,  0x1bc, CTRL_ALU(1)                     ; k_stride
    S_MOV_C0            R10, 0x1c0, CTRL_ALU(1)                     ; v_stride
    S_MOV_C0            R11, 0x1c4, CTRL_ALU(1)                     ; y_stride
    S_MOV_C0            R16, 0x1a0, CTRL_ALU(1)                     ; state_va lo
    S_MOV_C0            R17, 0x1a4, CTRL_ALU(1)                     ; state_va hi
    S_MOV_C0            R18, 0x1b0, CTRL_ALU(1)                     ; n_vheads
    S_MOV_C0            R19, 0x1b4, CTRL_ALU(6)                     ; n_kheads

    ; If N_imm == 0 && state_va != 0 -> read N from state_va[+16]
    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R5, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R20, 0, CTRL_ALU(6)
    S_SEL_I             R21, RZ, 1, P0, CTRL_ALU(1)
    S_SEL_I             R22, RZ, 1, P1, CTRL_ALU(6)
    S_LOP3_R            R21, R21, R22, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_YLD(12)
    S_LDG_E             R5,  R16, 16, CTRL_WR(3, 2), PRED_P0        ; N (bar 3)

    ; Default n_vheads=24, n_kheads=8
    S_ISETP_U32_I       CMP_NE, P1, R18, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R19, 0, CTRL_ALU(6)
    S_SEL_I             R18, R18, 24, P1, CTRL_ALU(1)
    S_SEL_I             R19, R19, 8,  P2, CTRL_WAIT(15, 6)          ; wait bars 0..3

    ; Clamp N <= 16; exit if N == 0 or vh >= n_vheads
    S_ISETP_U32_I       CMP_LE, P0, R5, 16, CTRL_ALU(6)
    S_SEL_I             R5,  R5, 16, P0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R5, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R3, R18, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; wid = tid >> 5; kh = vh & (n_kheads - 1)
    S_SHF_R_U32_I       R2,  R0, 5, CTRL_ALU(1)                     ; wid (0..3)
    S_IADD3_I           R20, R19, -1, RZ, CTRL_ALU(6)               ; n_kheads - 1
    S_LOP3_R            R4,  R3, R20, LOP3_AND, CTRL_ALU(1)         ; kh

    ; Default strides: q/k -> n_kheads*128, v/y -> n_vheads*128
    S_SHL_I             R21, R19, 7, CTRL_ALU(1)                    ; n_kheads * 128
    S_SHL_I             R22, R18, 7, CTRL_ALU(6)                    ; n_vheads * 128
    S_ISETP_U32_I       CMP_NE, P0, R8,  0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R9,  0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R10, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R11, 0, CTRL_ALU(6)
    S_SEL_R             R8,  R8,  R21, P0, CTRL_ALU(1)              ; q_stride
    S_SEL_R             R9,  R9,  R21, P1, CTRL_ALU(1)              ; k_stride
    S_SEL_R             R10, R10, R22, P2, CTRL_ALU(1)              ; v_stride
    S_SEL_R             R11, R11, R22, P3, CTRL_ALU(1)              ; y_stride

    ; ssm_vh_va (R14:15) = ssm_state_va + vh * 65536
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R3, 65536, R14, CTRL_ALU(6)

    ; ------------------------------------------------------------------------
    ; Stage 0a: Threads tid < N load parent[tid], lg2(g[tid]), beta[tid] -> SMEM
    ; ------------------------------------------------------------------------
    S_ISETP_U32_R       CMP_LT, P0, R0, R5, CTRL_YLD(13)            ; P0 = (tid < N)
    S_BRA               .q28_tw_ld_qk, PRED_NP0, CTRL_ALU(5)

    S_MOV_C0            R24, 0x198, CTRL_ALU(1)                     ; parent_va
    S_MOV_C0            R25, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x178, CTRL_ALU(1)                     ; g_va
    S_MOV_C0            R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x180, CTRL_ALU(1)                     ; beta_va
    S_MOV_C0            R29, 0x184, CTRL_ALU(1)
    S_MOV_C0            R30, 0x1c8, CTRL_ALU(1)                     ; g_stride
    S_MOV_C0            R31, 0x1cc, CTRL_ALU(6)                     ; b_stride
    S_ISETP_U32_I       CMP_NE, P1, R30, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R31, 0, CTRL_ALU(1)
    S_LOP3_R            R32, R24, R25, LOP3_OR, CTRL_ALU(4)         ; parent_nz
    S_SEL_I             R30, R30, 64, P1, CTRL_ALU(1)               ; default g_stride=64
    S_SEL_I             R31, R31, 64, P2, CTRL_ALU(1)               ; default b_stride=64
    S_ISETP_U32_I       CMP_NE, P3, R32, 0, CTRL_ALU(6)             ; P3 = has parent_va
    S_IMAD_R            R33, R0, R30, R3, CTRL_ALU(1)               ; tid*g_stride + vh
    S_IMAD_R            R34, R0, R31, R3, CTRL_ALU(6)               ; tid*b_stride + vh
    S_IMAD_WIDE_U32_I   R24, R0,  4, R24, CTRL_ALU(1)               ; &parent[tid]
    S_IMAD_WIDE_U32_I   R26, R33, 4, R26, CTRL_ALU(1)               ; &g[tid, vh]
    S_IMAD_WIDE_U32_I   R28, R34, 4, R28, CTRL_ALU(6)               ; &beta[tid, vh]
    S_IADD3_I           R35, R0, -1, RZ, CTRL_ALU(6)                ; default linear parent = tid-1
    S_LDG_E             R35, R24, 0, CTRL_WR(0, 1), PRED_P3         ; parent (bar 0)
    S_LDG_E             R36, R26, 0, CTRL_WR(1, 1)                  ; g_raw  (bar 1)
    S_LDG_E             R37, R28, 0, CTRL_WR(2, 2)                  ; beta   (bar 2)

    ; Convert g_raw (R36) -> compensated (lg2_hi=R38, lg2_lo=R47) depending on flags & 3:
    ;   0=linear g, 1=natural ln(g) with FMA-Dekker Cody-Waite split (<=2 ULP over [-80,0]!), 2=log2(g)
    S_LOP3_I            R39, R7, 3, LOP3_AND, CTRL_WAIT(2, 4)       ; wait bar 1 (g_raw)
    S_ISETP_U32_I       CMP_EQ, P1, R39, 0, CTRL_ALU(1)             ; linear g
    S_ISETP_U32_I       CMP_EQ, P2, R39, 1, CTRL_ALU(1)             ; natural ln(g)
    S_MOV_I             R40, Q28_F32_1E_36, CTRL_ALU(1)
    S_MOV_I             R46, F32_ZERO, CTRL_ALU(6)                  ; 0.0f
    S_FSETP_R           CMP_LE, P3, R36, R46, CTRL_ALU(1)           ; P3 = (g_raw <= 0.0f) for linear exact reset!
    S_FMAX_R            R40, R36, R40, CTRL_ALU(6)                  ; safe >0 for LG2
    S_MUFU              MUFU_LG2, R41, R40, CTRL_WR(3, 4)           ; log2(g) (bar 3)
    ; Clamp g_ln in [-104.0f, 0.0f] before Cody-Waite split (0 NaN on -inf, 0 Taylor blowup!)
    S_MOV_I             R40, Q28_F32_NEG_104, CTRL_ALU(6)           ; -104.0f (exp(-104)==0 in FP32)
    S_FMIN_R            R42, R36, R46, CTRL_ALU(6)                  ; min(g, 0.0f) (even R42)
    S_FMAX_R            R42, R42, R40, CTRL_ALU(1)                  ; g_clamped in [-104.0f, 0.0f]
    S_MOV_I             R43, Q28_F32_LOG2E, CTRL_ALU(1)             ; log2e_hi (odd R43)
    S_MOV_I             R44, Q28_F32_LOG2E_LO, CTRL_ALU(6)          ; log2e_lo (even R44)
    S_FMUL_R            R45, R42, R43, CTRL_ALU(6)                  ; y_hi = g*log2e_hi (odd R45)
    S_FFMA_NEGC_R       R47, R42, R43, R45, CTRL_ALU(6)             ; err = fma(g, hi, -y_hi) ({42e,43o,45o})
    S_FFMA_R            R47, R42, R44, R47, CTRL_WAIT(8, 6)         ; y_lo = fma(g, lo, err) ({42e,44e,47o}, wait bar 3)
    ; Clamp log2/linear modes to [-150.0f, 0.0f]; linear g<=0 -> exact -150.0f (2^-150 == 0.0f)!
    S_MOV_I             R40, Q28_F32_NEG_150, CTRL_ALU(6)           ; -150.0f
    S_FMIN_R            R41, R41, R46, CTRL_ALU(1)
    S_FMIN_R            R42, R36, R46, CTRL_ALU(6)
    S_FMAX_R            R41, R41, R40, CTRL_ALU(1)
    S_FMAX_R            R42, R42, R40, CTRL_ALU(6)
    S_FSEL_R            R41, R40, R41, P3, CTRL_ALU(6)
    S_FSEL_R            R38, R45, R42, P2, CTRL_ALU(1)              ; lg2_hi (ln or clamped log2)
    S_FSEL_R            R47, R47, R46, P2, CTRL_ALU(6)              ; lg2_lo (only for ln mode)
    S_FSEL_R            R38, R41, R38, P1, CTRL_ALU(6)

    S_SHL_I             R41, R0, 2, CTRL_WAIT(5, 6)                 ; tid*4 (wait bars 0,2)
    S_STS               R41, 0x4800, R35, CTRL_RD(4, 1)             ; parent[tid]
    S_STS               R41, 0x4880, R38, CTRL_RD(4, 1)             ; raw lg2_hi[tid]
    S_STS               R41, 0x4980, R47, CTRL_RD(4, 1)             ; raw lg2_lo[tid]
    S_STS               R41, 0x48c0, R37, CTRL_RD(5, 2)             ; beta[tid]
    S_NOP               CTRL_WAIT(48, 1)

.q28_tw_ld_qk:
    S_WARPSYNC_ALL      CTRL_ALU(6)                                 ; ITS reconverge tid<N!
    ; Stage 0b: All 128 threads cooperatively load K_smem[0..N-1][tid] & Q_smem[0..N-1][tid]
    S_MOV_C0            R24, 0x160, CTRL_ALU(1)                     ; q_va
    S_MOV_C0            R25, 0x164, CTRL_ALU(1)
    S_MOV_C0            R26, 0x168, CTRL_ALU(1)                     ; k_va
    S_MOV_C0            R27, 0x16c, CTRL_ALU(1)
    S_SHL_I             R28, R4, 7, CTRL_ALU(6)                     ; kh * 128
    S_IADD3_R           R28, R28, R0, RZ, CTRL_ALU(6)               ; kh * 128 + tid
    S_IMAD_WIDE_U32_I   R24, R28, 4, R24, CTRL_ALU(1)               ; &q[0, kh, tid]
    S_IMAD_WIDE_U32_I   R26, R28, 4, R26, CTRL_ALU(1)               ; &k[0, kh, tid]
    S_SHL_I             R29, R8, 2, CTRL_ALU(1)                     ; q_stride * 4
    S_SHL_I             R30, R9, 2, CTRL_ALU(1)                     ; k_stride * 4
    S_SHL_I             R31, R0, 2, CTRL_ALU(1)                     ; smem_off = tid * 4
    S_MOV_I             R32, 0, CTRL_ALU(6)                         ; i = 0
.q28_tw_qk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R32, R5, CTRL_YLD(13)
    S_BRA               .q28_tw_qk_dn, PRED_P0, CTRL_ALU(5)
    S_LDG_E             R34, R24, 0, CTRL_WR(0, 1)                  ; q (bar 0)
    S_LDG_E             R35, R26, 0, CTRL_WR(1, 2)                  ; k (bar 1)
    S_IMAD_WIDE_U32_I   R24, R29, 1, R24, CTRL_WAIT(1, 1)           ; wait bar 0
    S_STS               R31, 0x2000, R34, CTRL_RD(4, 1)             ; Q_smem
    S_IMAD_WIDE_U32_I   R26, R30, 1, R26, CTRL_WAIT(2, 1)           ; wait bar 1
    S_STS               R31, 0x0000, R35, CTRL_RD(5, 2)             ; K_smem
    S_IADD3_I           R31, R31, 512, RZ, CTRL_WAIT(48, 1)         ; wait STS bars 4,5
    S_IADD3_I           R32, R32, 1,   RZ, CTRL_ALU(6)
    S_BRA               .q28_tw_qk_lp, PRED_PT, CTRL_ALU(5)
.q28_tw_qk_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; parent/lg2/beta/K/Q ready!

    ; ------------------------------------------------------------------------
    ; Stage 0c: Thread 0 computes topological anc_mask[i], ell2[i], gamma_init[i],
    ;           and win_gamma[0..N-1] (<= 16 iterations!)
    ; ------------------------------------------------------------------------
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .q28_tw_topo_dn, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R24, 0, CTRL_ALU(6)                         ; i = 0
.q28_tw_topo_lp:
    S_ISETP_U32_R       CMP_GE, P0, R24, R5, CTRL_YLD(13)
    S_BRA               .q28_tw_win_init, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R25, R24, 2, CTRL_ALU(6)                    ; i * 4
    S_LDS               R26, R25, 0x4800, CTRL_WR(0, 1)             ; p = parent[i]
    S_LDS               R27, R25, 0x4880, CTRL_WR(1, 1)             ; lg2_hi_i
    S_LDS               R36, R25, 0x4980, CTRL_WR(4, 2)             ; lg2_lo_i (bar 4)
    S_MOV_I             R28, 1, CTRL_WAIT(1, 6)                     ; wait bar 0
    S_SHF_L_U32_R       R28, R28, R24, RZ, CTRL_ALU(1)              ; bit_i = 1 << i
    S_ISETP_S32_I       CMP_GE, P1, R26, 0, CTRL_ALU(1)             ; p >= 0?
    S_ISETP_S32_R       CMP_LT, P2, R26, R24, CTRL_ALU(6)           ; p < i? (topo guard)
    S_SEL_I             R29, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R30, RZ, 1, P2, CTRL_ALU(6)
    S_LOP3_R            R29, R29, R30, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R29, 0, CTRL_ALU(1)             ; P1 = has valid parent
    S_SHL_I             R31, R26, 2, CTRL_ALU(1)                    ; p * 4
    S_MOV_I             R32, 0, CTRL_ALU(1)                         ; p_mask = 0
    S_MOV_I             R33, F32_ZERO, CTRL_ALU(1)                  ; p_hi = 0.0f
    S_MOV_I             R37, F32_ZERO, CTRL_YLD(12)                 ; p_lo = 0.0f
    S_LDS               R32, R31, 0x4840, CTRL_WR(2, 1), PRED_P1    ; anc_mask[p]
    S_LDS               R33, R31, 0x4880, CTRL_WR(3, 1), PRED_P1    ; ell2_hi[p]
    S_LDS               R37, R31, 0x4980, CTRL_WR(5, 2), PRED_P1    ; ell2_lo[p] (bar 5)
    S_LOP3_R            R28, R28, R32, LOP3_OR, CTRL_WAIT(4, 1)     ; anc_mask[i] (wait bar 2)
    ; Knuth TwoSum(R27, R33) -> (s=R38, e=R40), ell2_lo = (R36 + R37) + e
    S_FADD_R            R38, R27, R33, CTRL_WAIT(10, 6)             ; s = a + b (wait bars 1,3)
    S_FSUB_R            R39, R38, R27, CTRL_ALU(6)                  ; v = s - a
    S_FSUB_R            R40, R38, R39, CTRL_ALU(1)                  ; s - v
    S_FSUB_R            R41, R33, R39, CTRL_ALU(6)                  ; b - v
    S_FSUB_R            R40, R27, R40, CTRL_WAIT(48, 6)             ; a - (s - v) (wait bars 4,5)
    S_FADD_R            R40, R40, R41, CTRL_ALU(1)                  ; err_twosum
    S_FADD_R            R36, R36, R37, CTRL_ALU(6)                  ; a_lo + b_lo
    S_FADD_R            R36, R36, R40, CTRL_ALU(6)                  ; ell2_lo raw
    ; FastTwoSum renormalization -> |ell2_lo| <= 0.5 ULP(ell2_hi)!
    S_FADD_R            R39, R38, R36, CTRL_ALU(6)                  ; ell2_hi_ren
    S_FSUB_R            R40, R39, R38, CTRL_ALU(6)                  ; ell2_hi_ren - s
    S_FSUB_R            R36, R36, R40, CTRL_ALU(1)                  ; ell2_lo_ren (even R36)
    S_MOV_R             R38, R39, CTRL_ALU(1)                       ; ell2_hi_ren (even R38)
    S_MOV_I             R34, Q28_F32_NEG_150, CTRL_ALU(6)
    S_FMAX_R            R35, R38, R34, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(0, 4)           ; 2^ell2_hi (odd R35; 0.0f if <= -150!)
    S_FMUL_I            R40, R36, Q28_F32_LN2, CTRL_WAIT(1, 6)      ; ell2_lo*ln2 (even R40, wait bar 0)
    S_FFMA_R            R35, R35, R40, R35, CTRL_ALU(6)             ; gamma_init[i] = fma(ex, lo*ln2, ex) <= 2 ULP!
    S_STS               R25, 0x4840, R28, CTRL_RD(4, 1)
    S_STS               R25, 0x4880, R38, CTRL_RD(4, 1)
    S_STS               R25, 0x4980, R36, CTRL_RD(4, 1)
    S_STS               R25, 0x4900, R35, CTRL_RD(5, 2)
    S_IADD3_I           R24, R24, 1, RZ, CTRL_WAIT(48, 6)
    S_BRA               .q28_tw_topo_lp, PRED_PT, CTRL_ALU(5)

.q28_tw_win_init:
    ; Precompute win_gamma[0..N-1] for win_node (if 0 <= win_node < N)
    S_ISETP_S32_I       CMP_GE, P1, R6, 0, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P2, R6, R5, CTRL_ALU(6)
    S_SEL_I             R24, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R25, RZ, 1, P2, CTRL_ALU(6)
    S_LOP3_R            R24, R24, R25, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R24, 0, CTRL_YLD(13)            ; P1 = valid win_node
    S_BRA               .q28_tw_topo_dn, PRED_NP1, CTRL_ALU(5)
    S_SHL_I             R25, R6, 2, CTRL_ALU(6)                     ; win_node * 4
    S_LDS               R26, R25, 0x4840, CTRL_WR(0, 1)             ; win_mask
    S_LDS               R27, R25, 0x4880, CTRL_WR(1, 1)             ; win_ell2_hi
    S_LDS               R34, R25, 0x4980, CTRL_WR(2, 2)             ; win_ell2_lo
    S_MOV_I             R24, 0, CTRL_WAIT(7, 6)                     ; j = 0
.q28_tw_wg_lp:
    S_ISETP_U32_R       CMP_GE, P0, R24, R5, CTRL_YLD(13)
    S_BRA               .q28_tw_topo_dn, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R28, R24, 2, CTRL_ALU(6)                    ; j * 4
    S_LDS               R29, R28, 0x4880, CTRL_WR(0, 1)             ; ell2_hi[j]
    S_LDS               R35, R28, 0x4980, CTRL_WR(1, 2)             ; ell2_lo[j]
    S_MOV_I             R30, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R30, R30, R24, RZ, CTRL_ALU(4)              ; 1 << j
    S_LOP3_R            R30, R26, R30, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R30, 0, CTRL_WAIT(3, 1)         ; j in anc(win)? (wait 0,1)
    ; Exact Knuth TwoDiff(R27=win_hi, R29=ell2_hi[j]) + FastTwoSum renormalization!
    S_FSUB_R            R31, R27, R29, CTRL_ALU(6)                  ; s = a_hi - b_hi
    S_FSUB_R            R39, R31, R27, CTRL_ALU(6)                  ; v = s - a_hi
    S_FSUB_R            R40, R31, R39, CTRL_ALU(1)                  ; s - v
    S_FADD_R            R41, R29, R39, CTRL_ALU(6)                  ; b_hi + v
    S_FSUB_R            R40, R27, R40, CTRL_ALU(1)                  ; a_hi - (s - v)
    S_FSUB_R            R36, R34, R35, CTRL_ALU(6)                  ; a_lo - b_lo
    S_FSUB_R            R40, R40, R41, CTRL_ALU(6)                  ; e = TwoDiff err
    S_FADD_R            R36, R36, R40, CTRL_ALU(6)                  ; d_lo
    S_FADD_R            R39, R31, R36, CTRL_ALU(6)                  ; d_hi_ren
    S_FSUB_R            R40, R39, R31, CTRL_ALU(6)                  ; d_hi_ren - s
    S_FSUB_R            R36, R36, R40, CTRL_ALU(1)                  ; d_lo_ren (even R36)
    S_MOV_I             R32, Q28_F32_NEG_150, CTRL_ALU(6)
    S_FMAX_R            R31, R39, R32, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(2, 4)           ; 2^d_hi (odd R31, bar 2)
    S_FMUL_I            R36, R36, Q28_F32_LN2, CTRL_WAIT(4, 6)      ; d_lo*ln2 (even R36, wait bar 2)
    S_FFMA_R            R31, R31, R36, R31, CTRL_ALU(1)             ; Gamma_{win,j} = fma(ex, lo*ln2, ex) <= 2 ULP!
    S_MOV_I             R33, F32_ZERO, CTRL_ALU(6)
    S_FSEL_R            R31, R31, R33, P2, CTRL_ALU(6)
    S_STS               R28, 0x4940, R31, CTRL_RD(4, 2)
    S_IADD3_I           R24, R24, 1, RZ, CTRL_WAIT(16, 6)
    S_BRA               .q28_tw_wg_lp, PRED_PT, CTRL_ALU(5)

.q28_tw_topo_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)                                 ; ITS reconverge tid==0!
    S_BAR_SYNC          CTRL_ALU(6)

    ; Load R12 = win_mask (0 if no commit), R13 = gamma_win (1.0f if no commit)
    S_MOV_I             R12, 0, CTRL_ALU(1)
    S_MOV_I             R13, F32_ONE, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GE, P1, R6, 0, CTRL_ALU(1)
    S_ISETP_S32_R       CMP_LT, P2, R6, R5, CTRL_ALU(6)
    S_SEL_I             R24, RZ, 1, P1, CTRL_ALU(1)
    S_SEL_I             R25, RZ, 1, P2, CTRL_ALU(6)
    S_LOP3_R            R24, R24, R25, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R24, 0, CTRL_ALU(1)
    S_SHL_I             R25, R6, 2, CTRL_YLD(12)
    S_LDS               R12, R25, 0x4840, CTRL_WR(0, 1), PRED_P1
    S_LDS               R13, R25, 0x4900, CTRL_WR(1, 2), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)

    ; ------------------------------------------------------------------------
    ; Stage 1: Exact Tree-Masked L_mat[16][16] & M_qk[16][16] (4 warps, 0 BC!)
    ; ------------------------------------------------------------------------
    S_MOV_R             R40, R2, CTRL_ALU(6)                        ; pidx = wid (0..255)
.q28_tw_gram_lp:
    S_ISETP_U32_I       CMP_GE, P0, R40, 256, CTRL_YLD(13)
    S_BRA               .q28_tw_gram_dn, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R41, R40, 4, CTRL_ALU(1)                    ; i = pidx >> 4
    S_LOP3_I            R42, R40, 15, LOP3_AND, CTRL_ALU(4)         ; j = pidx & 15
    S_ISETP_U32_R       CMP_LT, P0, R41, R5, CTRL_ALU(1)            ; i < N?
    S_ISETP_U32_R       CMP_LE, P1, R42, R41, CTRL_ALU(6)           ; j <= i?
    S_SEL_I             R43, RZ, 1, P0, CTRL_ALU(1)                 ; 0 if i < N else 1
    S_SEL_I             R44, RZ, 1, P1, CTRL_ALU(6)                 ; 0 if j <= i else 1
    S_LOP3_R            R43, R43, R44, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R43, 0, CTRL_YLD(13)
    S_BRA               .q28_tw_gram_nxt, PRED_P0, CTRL_ALU(5)

    ; Check (anc_mask[i] >> j) & 1 (warp-uniform!)
    S_SHL_I             R43, R41, 2, CTRL_ALU(6)                    ; i * 4
    S_LDS               R44, R43, 0x4840, CTRL_WR(0, 2)             ; anc_mask[i]
    S_MOV_I             R45, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R45, R45, R42, RZ, CTRL_WAIT(1, 4)          ; 1 << j
    S_LOP3_R            R44, R44, R45, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R44, 0, CTRL_YLD(13)
    S_BRA               .q28_tw_gram_zero, PRED_P0, CTRL_ALU(5)

    ; Active ancestor pair (i, j): warp-parallel 128-elem dot_qk & dot_kk (0 BC!)
    S_SHL_I             R44, R41, 9, CTRL_ALU(1)                    ; i * 512
    S_SHL_I             R45, R42, 9, CTRL_ALU(1)                    ; j * 512
    S_SHL_I             R46, R1,  4, CTRL_ALU(6)                    ; lane * 16
    S_IADD3_R           R44, R44, R46, RZ, CTRL_ALU(1)              ; i*512 + lane*16
    S_IADD3_R           R45, R45, R46, RZ, CTRL_ALU(6)              ; j*512 + lane*16
    S_LDS_128           R20, R44, 0x2000, CTRL_WR(0, 1)             ; Q[i] (bar 0)
    S_LDS_128           R24, R45, 0x0000, CTRL_WR(1, 1)             ; K[j] (bar 1)
    S_LDS_128           R28, R44, 0x0000, CTRL_WR(2, 2)             ; K[i] (bar 2)

    S_FMUL_R            R17, R20, R24, CTRL_WAIT(3, 1)              ; qk odd (wait 0,1)
    S_FMUL_R            R16, R21, R25, CTRL_ALU(4)                  ; qk even
    S_FFMA_R            R17, R22, R26, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R23, R27, R16, CTRL_WAIT(4, 4)         ; wait bar 2
    S_FMUL_R            R19, R28, R24, CTRL_ALU(1)                  ; kk odd
    S_FMUL_R            R18, R29, R25, CTRL_ALU(4)                  ; kk even
    S_FFMA_R            R19, R30, R26, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R31, R27, R18, CTRL_ALU(4)
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R24                                    ; dot_qk
    Q28_WARP_SUM_F32    R18, R24                                    ; dot_kk

    ; Gamma_ij = 2^(TwoDiff(ell2[i], ell2[j])) via Knuth TwoDiff + FastTwoSum (<= 2 ULP!)
    S_SHL_I             R44, R42, 2, CTRL_ALU(6)                    ; j * 4
    S_LDS               R20, R43, 0x4880, CTRL_WR(0, 1)             ; ell2_hi[i]
    S_LDS               R21, R44, 0x4880, CTRL_WR(1, 1)             ; ell2_hi[j]
    S_LDS               R22, R43, 0x48c0, CTRL_WR(2, 1)             ; beta[i]
    S_LDS               R24, R43, 0x4980, CTRL_WR(4, 1)             ; ell2_lo[i]
    S_LDS               R25, R44, 0x4980, CTRL_WR(5, 2)             ; ell2_lo[j]
    S_FSUB_R            R26, R20, R21, CTRL_WAIT(3, 6)              ; s = a_hi - b_hi (wait 0,1)
    S_FSUB_R            R27, R26, R20, CTRL_ALU(6)                  ; v = s - a_hi
    S_FSUB_R            R28, R26, R27, CTRL_ALU(1)                  ; s - v
    S_FADD_R            R29, R21, R27, CTRL_ALU(6)                  ; b_hi + v
    S_FSUB_R            R28, R20, R28, CTRL_WAIT(48, 6)             ; a_hi - (s - v) (wait 4,5)
    S_FSUB_R            R24, R24, R25, CTRL_ALU(1)                  ; a_lo - b_lo
    S_FSUB_R            R28, R28, R29, CTRL_ALU(6)                  ; e = TwoDiff err
    S_FADD_R            R24, R24, R28, CTRL_ALU(6)                  ; d_lo
    S_FADD_R            R27, R26, R24, CTRL_ALU(6)                  ; d_hi_ren
    S_FSUB_R            R28, R27, R26, CTRL_ALU(6)                  ; d_hi_ren - s
    S_FSUB_R            R24, R24, R28, CTRL_ALU(1)                  ; d_lo_ren (even R24)
    S_MOV_I             R23, Q28_F32_NEG_150, CTRL_ALU(6)
    S_FMAX_R            R20, R27, R23, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(3, 4)           ; 2^d_hi (even R20, bar 3)
    S_FMUL_I            R25, R24, Q28_F32_LN2, CTRL_WAIT(8, 6)      ; d_lo*ln2 (odd R25, wait bar 3)
    S_FFMA_R            R20, R20, R25, R20, CTRL_ALU(6)             ; Gamma_ij = fma(ex, lo*ln2, ex) <= 2 ULP!
    S_FMUL_R            R16, R16, R20, CTRL_ALU(1)                  ; M_qk[i,j]
    S_FMUL_R            R18, R18, R20, CTRL_ALU(6)                  ; Gamma_ij * dot_kk
    S_FMUL_R            R18, R18, R22, CTRL_WAIT(4, 6)              ; beta[i] * Gamma * kk (wait bar 2)
    S_ISETP_U32_R       CMP_LT, P1, R42, R41, CTRL_ALU(1)           ; j < i?
    S_MOV_I             R23, F32_ZERO, CTRL_YLD(12)
    S_FSEL_R            R18, R18, R23, P1, CTRL_ALU(6)              ; L_mat[i,j] = 0 if i==j
    S_SHL_I             R44, R40, 2, CTRL_ALU(1)                    ; pidx * 4
    S_ISETP_U32_I       CMP_EQ, P2, R1, 0, CTRL_YLD(12)
    S_STS               R44, 0x4000, R18, CTRL_RD(4, 1), PRED_P2    ; L_mat[i,j]
    S_STS               R44, 0x4400, R16, CTRL_RD(5, 2), PRED_P2    ; M_qk[i,j]
    S_NOP               CTRL_WAIT(48, 1)
    S_BRA               .q28_tw_gram_nxt, PRED_PT, CTRL_ALU(5)

.q28_tw_gram_zero:
    S_SHL_I             R44, R40, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R1, 0, CTRL_YLD(12)
    S_STS               R44, 0x4000, RZ, CTRL_RD(4, 1), PRED_P2
    S_STS               R44, 0x4400, RZ, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(48, 1)

.q28_tw_gram_nxt:
    S_IADD3_I           R40, R40, 4, RZ, CTRL_ALU(6)
    S_BRA               .q28_tw_gram_lp, PRED_PT, CTRL_ALU(5)
.q28_tw_gram_dn:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; L_mat & M_qk ready!

    ; ------------------------------------------------------------------------
    ; Stage 2+3+4 FUSED PER ROW vc (vc = wid, wid+4, ..., 124+wid):
    ;   100% coalesced S_0 load ONCE -> per-node (sk, sq, fwd-subst d, y_out)
    ;   -> optional single-path in-place commit S_new = gamma_win*S_0 + sum!
    ; ------------------------------------------------------------------------
    S_MOV_R             R40, R2, CTRL_ALU(6)                        ; vc = wid (0..127)
.q28_tw_vc_lp:
    S_ISETP_U32_I       CMP_GE, P0, R40, 128, CTRL_YLD(13)
    S_BRA               .q28_tw_done, PRED_P0, CTRL_ALU(5)

    ; Load S_0[vh, vc, lane*4..+3] -> R24..R27 (kept live until optional commit!)
    S_SHL_I             R41, R40, 9, CTRL_ALU(1)                    ; vc * 512
    S_SHL_I             R42, R1,  4, CTRL_ALU(6)                    ; lane * 16
    S_IADD3_R           R41, R41, R42, RZ, CTRL_ALU(6)              ; vc*512 + lane*16
    S_IMAD_WIDE_U32_I   R44, R41, 1, R14, CTRL_ALU(6)               ; &S_0[vh, vc, lane*4]
    S_LDG_E_128         R24, R44, 0, CTRL_WR(0, 2)                  ; S_0 row slice (bar 0)
    S_NOP               CTRL_WAIT(1, 1)                             ; wait S_0!

    ; Loop i = 0..N-1: compute sk_i, sq_i, d_i (fwd subst), and y_i!
    S_MOV_I             R41, 0, CTRL_ALU(6)                         ; i = 0
.q28_tw_node_lp:
    S_ISETP_U32_R       CMP_GE, P0, R41, R5, CTRL_YLD(13)
    S_BRA               .q28_tw_commit_chk, PRED_P0, CTRL_ALU(5)

    ; sk_i = dot(S_0[vc,:], K[i,:]), sq_i = dot(S_0[vc,:], Q[i,:])
    S_SHL_I             R42, R41, 9, CTRL_ALU(1)                    ; i * 512
    S_SHL_I             R43, R1,  4, CTRL_ALU(6)                    ; lane * 16
    S_IADD3_R           R42, R42, R43, RZ, CTRL_ALU(6)
    S_LDS_128           R28, R42, 0x0000, CTRL_WR(0, 1)             ; K[i] (bar 0)
    S_LDS_128           R32, R42, 0x2000, CTRL_WR(1, 2)             ; Q[i] (bar 1)
    S_FMUL_R            R17, R24, R28, CTRL_WAIT(1, 1)              ; sk odd (wait bar 0)
    S_FMUL_R            R16, R25, R29, CTRL_ALU(4)                  ; sk even
    S_FFMA_R            R17, R26, R30, R17, CTRL_ALU(1)
    S_FFMA_R            R16, R27, R31, R16, CTRL_WAIT(2, 4)         ; wait bar 1
    S_FMUL_R            R19, R24, R32, CTRL_ALU(1)                  ; sq odd
    S_FMUL_R            R18, R25, R33, CTRL_ALU(4)                  ; sq even
    S_FFMA_R            R19, R26, R34, R19, CTRL_ALU(1)
    S_FFMA_R            R18, R27, R35, R18, CTRL_ALU(4)
    S_FADD_R            R16, R16, R17, CTRL_ALU(1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    Q28_WARP_SUM_F32    R16, R28                                    ; R16 = sk_i
    Q28_WARP_SUM_F32    R18, R28                                    ; R18 = sq_i

    ; Lane 0 computes d_i via exact forward substitution & writes y_out[i, vh*128+vc]
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .q28_tw_node_nxt, PRED_P0, CTRL_ALU(5)

    ; Load v[i, vh*128+vc] -> R28, gamma_init[i] -> R29, beta[i] -> R30
    S_MOV_C0            R36, 0x170, CTRL_ALU(1)                     ; v_va
    S_MOV_C0            R37, 0x174, CTRL_ALU(1)
    S_SHL_I             R31, R3, 7, CTRL_ALU(1)                     ; vh * 128
    S_SHL_I             R32, R41, 2, CTRL_ALU(6)                    ; i * 4
    S_IADD3_R           R31, R31, R40, RZ, CTRL_ALU(6)              ; vh*128 + vc
    S_IMAD_R            R31, R41, R10, R31, CTRL_ALU(6)             ; i*v_stride + vh*128 + vc
    S_IMAD_WIDE_U32_I   R36, R31, 4, R36, CTRL_ALU(6)               ; &v[i, vh, vc]
    S_LDG_E             R28, R36, 0, CTRL_WR(0, 1)                  ; v_i (bar 0)
    S_LDS               R29, R32, 0x4900, CTRL_WR(1, 1)             ; gamma_i (bar 1)
    S_LDS               R30, R32, 0x48c0, CTRL_WR(2, 2)             ; beta_i  (bar 2)
    ; rhs = beta_i * (v_i - gamma_i * sk_i) -> R16 ({29o,16e,28e} -> 0 bank note!)
    S_FFMA_NEGA_R       R16, R29, R16, R28, CTRL_WAIT(3, 6)         ; v_i - gamma_i*sk_i (wait 0,1)
    S_FMUL_R            R16, R16, R30, CTRL_WAIT(4, 6)              ; d_i init = rhs (wait bar 2)

    ; Forward substitution: d_i -= sum_{j=0..i-1} L_mat[i, j] * d_vec[wid][j]
    S_SHL_I             R33, R2,  6, CTRL_ALU(1)                    ; wid * 64
    S_SHL_I             R34, R41, 6, CTRL_ALU(1)                    ; i * 64
    S_MOV_I             R35, 0, CTRL_ALU(6)                         ; j = 0
.q28_tw_fwd_lp:
    S_ISETP_U32_R       CMP_GE, P1, R35, R41, CTRL_YLD(13)
    S_BRA               .q28_tw_fwd_dn, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R36, R35, 2, CTRL_ALU(6)                    ; j * 4
    S_IADD3_R           R37, R34, R36, RZ, CTRL_ALU(1)              ; i*64 + j*4
    S_IADD3_R           R38, R33, R36, RZ, CTRL_ALU(6)              ; wid*64 + j*4
    S_LDS               R39, R37, 0x4000, CTRL_WR(0, 1)             ; L_mat[i,j] (odd R39)
    S_LDS               R30, R38, 0x4a00, CTRL_WR(1, 2)             ; d_vec[wid][j] (even R30)
    ; d_i -= L * d_j ({39o, 30e, 16e} -> 0 bank note!)
    S_FFMA_NEGA_R       R16, R39, R30, R16, CTRL_WAIT(3, 6)
    S_IADD3_I           R35, R35, 1, RZ, CTRL_ALU(6)
    S_BRA               .q28_tw_fwd_lp, PRED_PT, CTRL_ALU(5)
.q28_tw_fwd_dn:
    ; Store d_vec[wid][i] = R16
    S_IADD3_R           R38, R33, R32, RZ, CTRL_ALU(6)              ; wid*64 + i*4
    S_STS               R38, 0x4a00, R16, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)

    ; Optional y_out[i, vh*128+vc] = gamma_i * sq_i + sum_{j=0..i} M_qk[i, j] * d_vec[wid][j]
    S_MOV_C0            R36, 0x190, CTRL_ALU(1)                     ; y_out_va
    S_MOV_C0            R37, 0x194, CTRL_ALU(6)
    S_LOP3_R            R38, R36, R37, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P1, R38, 0, CTRL_YLD(13)
    S_BRA               .q28_tw_node_nxt, PRED_P1, CTRL_ALU(5)

    S_FMUL_R            R18, R18, R29, CTRL_ALU(1)                  ; y_acc = gamma_i * sq_i (even R18)
    S_MOV_I             R35, 0, CTRL_ALU(6)                         ; j = 0
.q28_tw_yout_lp:
    S_ISETP_U32_R       CMP_GT, P1, R35, R41, CTRL_YLD(13)          ; j > i?
    S_BRA               .q28_tw_yout_dn, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R38, R35, 2, CTRL_ALU(6)                    ; j * 4
    S_IADD3_R           R39, R34, R38, RZ, CTRL_ALU(1)              ; i*64 + j*4
    S_IADD3_R           R38, R33, R38, RZ, CTRL_ALU(6)              ; wid*64 + j*4
    S_LDS               R31, R39, 0x4400, CTRL_WR(0, 1)             ; M_qk[i,j] (odd R31)
    S_LDS               R30, R38, 0x4a00, CTRL_WR(1, 2)             ; d_vec[wid][j] (even R30)
    ; y_acc += M_qk * d_j ({31o, 30e, 18e} -> 0 bank note!)
    S_FFMA_R            R18, R31, R30, R18, CTRL_WAIT(3, 6)
    S_IADD3_I           R35, R35, 1, RZ, CTRL_ALU(6)
    S_BRA               .q28_tw_yout_lp, PRED_PT, CTRL_ALU(5)
.q28_tw_yout_dn:
    S_SHL_I             R30, R3, 7, CTRL_ALU(6)                     ; vh * 128 (even R30 -> 0 bank note!)
    S_IADD3_R           R30, R30, R40, RZ, CTRL_ALU(6)              ; vh*128 + vc
    S_IMAD_R            R30, R41, R11, R30, CTRL_ALU(6)             ; i*y_stride + vh*128 + vc ({41o,11o,30e})
    S_IMAD_WIDE_U32_I   R36, R30, 4, R36, CTRL_ALU(6)
    S_STG_E             R36, 0, R18, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)

.q28_tw_node_nxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R41, R41, 1, RZ, CTRL_ALU(6)
    S_BRA               .q28_tw_node_lp, PRED_PT, CTRL_ALU(5)

.q28_tw_commit_chk:
    ; Optional Single-Path In-Place Commit: S_new = gamma_win*S_0 + sum_{j in anc(win)} win_gamma[j]*d[j]*k_j
    S_ISETP_U32_I       CMP_EQ, P0, R12, 0, CTRL_YLD(13)            ; win_mask == 0 -> S_0 untouched!
    S_BRA               .q28_tw_vc_nxt, PRED_P0, CTRL_ALU(5)

    S_FMUL_R            R24, R24, R13, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R13, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R13, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R13, CTRL_ALU(1)
    S_SHL_I             R33, R2, 6, CTRL_ALU(1)                     ; wid * 64
    S_MOV_I             R41, 0, CTRL_ALU(6)                         ; j = 0
.q28_tw_com_lp:
    S_ISETP_U32_R       CMP_GE, P0, R41, R5, CTRL_YLD(13)
    S_BRA               .q28_tw_com_st, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R42, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R42, R42, R41, RZ, CTRL_ALU(4)              ; 1 << j
    S_LOP3_R            R42, R12, R42, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R42, 0, CTRL_YLD(13)
    S_BRA               .q28_tw_com_nxt, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R42, R41, 2, CTRL_ALU(1)                    ; j * 4
    S_SHL_I             R43, R41, 9, CTRL_ALU(1)                    ; j * 512
    S_SHL_I             R46, R1,  4, CTRL_ALU(6)                    ; lane * 16
    S_IADD3_R           R34, R33, R42, RZ, CTRL_ALU(1)              ; wid*64 + j*4
    S_IADD3_R           R43, R43, R46, RZ, CTRL_ALU(6)              ; j*512 + lane*16
    S_LDS               R35, R42, 0x4940, CTRL_WR(0, 1)             ; win_gamma[j] (bar 0)
    S_LDS               R36, R34, 0x4a00, CTRL_WR(1, 1)             ; d_vec[wid][j] (bar 1)
    S_LDS_128           R28, R43, 0x0000, CTRL_WR(2, 2)             ; K[j, lane*4..+3] (bar 2)
    S_FMUL_R            R35, R35, R36, CTRL_WAIT(3, 6)              ; coeff_o (odd R35)
    S_MOV_R             R36, R35, CTRL_ALU(6)                       ; coeff_e (even R36)
    ; S_0 += coeff * K[j] ({35o,28e,24e}, {36e,29o,25o}, {35o,30e,26e}, {36e,31o,27o} -> 0 bank notes!)
    S_FFMA_R            R24, R35, R28, R24, CTRL_WAIT(4, 1)         ; wait bar 2
    S_FFMA_R            R25, R36, R29, R25, CTRL_ALU(1)
    S_FFMA_R            R26, R35, R30, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R36, R31, R27, CTRL_ALU(4)
.q28_tw_com_nxt:
    S_IADD3_I           R41, R41, 1, RZ, CTRL_ALU(6)
    S_BRA               .q28_tw_com_lp, PRED_PT, CTRL_ALU(5)

.q28_tw_com_st:
    S_STG_E_128         R44, 0, R24, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)

.q28_tw_vc_nxt:
    S_IADD3_I           R40, R40, 4, RZ, CTRL_ALU(6)
    S_BRA               .q28_tw_vc_lp, PRED_PT, CTRL_ALU(5)

.q28_tw_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL


; ============================================================================
; KERNEL 11 (Tier-1): k_loop_ballot_compact_sm70
;   1-Warp Zero-Divergence Dynamic Depth Compaction (S_VOTE_ANY + S_POPC +
;   S_WARPSYNC_ALL, < 0.5 us, 0 host sync, 0 SMEM, < 2 KiB .rodata!).
;   Reads per-slot EchoLock / DeepConf halt flags (or raw K6 [B, 4] FP32
;   metrics + optional DeepConf conf[B]) for B <= 16 and writes dense
;   active_slot_lut[16], B_active, and active_bitmask directly to ACT_STATE_OFF!
;
;   grid=(1, 1, 1), block=32 (1w), regs=48 (MaxR<=R30, Volta +2 hw regs), smem=0x0
;
;   cbuf0 ABI:
;     0x160 u64 flags_or_metrics_va  [B] u32 halt flags (flags&1==0) OR
;                                    [B, 4] FP32 K6 [sr_clean, exit_cos, rho, damped] (flags&1!=0)
;     0x168 u64 conf_va              Optional [B] FP32 DeepConf confidence (flags&1!=0; 0->ignore)
;     0x170 u64 state_va             ACT_STATE_OFF: writes B_active->[+16] (unless flags&4),
;                                    B_active->[+64], active_bitmask->[+68],
;                                    active_slot_lut[16]->[+128..+191] (if lut_out_va==0)
;     0x178 u64 lut_out_va           Optional [16] u32 LUT override destination (0 -> state_va+128)
;     0x180 u32 B_imm                Candidate slots 1..16 (0 -> read state_va[+16])
;     0x184 f32 sr_halt              EchoLock sr_clean halt threshold (0 -> 0.25f)
;     0x188 f32 cos_halt             EchoLock exit_cos halt threshold (0 -> 0.85f)
;     0x18c f32 conf_min             DeepConf min confidence threshold (conf < conf_min -> kill)
;     0x190 u32 flags                bit0=K6 metrics+DeepConf mode; bit1=invert raw polarity
;                                    (1=nz active, 0=0 active); bit2=preserve state_va[+16]
; ============================================================================
Q28_PAD_256
k_loop_ballot_compact_sm70:
    S_S2R               R0,  SR_LANEID, CTRL_WR(0, 1)               ; lane (0..31)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)                     ; flags_or_metrics_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)                     ; conf_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)                     ; lut_out_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)                     ; B_imm
    S_MOV_C0            R11, 0x190, CTRL_ALU(1)                     ; flags
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; sr_halt
    S_MOV_C0            R13, 0x188, CTRL_ALU(1)                     ; cos_halt
    S_MOV_C0            R14, 0x18c, CTRL_ALU(6)                     ; conf_min

    ; Guard state_va != 0
    S_LOP3_R            R16, R6, R7, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R16, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; If B_imm == 0 -> load B from state_va[+16]
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_YLD(12)
    S_LDG_E             R10, R6, 16, CTRL_WR(1, 2), PRED_P0         ; B (bar 1)

    ; Default sr_halt=0.25f, cos_halt=0.85f, lut_va = lut_out_va ? lut_out_va : state_va+128
    S_ISETP_U32_I       CMP_NE, P1, R12, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R13, 0, CTRL_ALU(1)
    S_LOP3_R            R17, R8, R9, LOP3_OR, CTRL_ALU(4)
    S_SEL_I             R12, R12, Q28_F32_SR_HALT_DEF,  P1, CTRL_ALU(1)
    S_SEL_I             R13, R13, Q28_F32_COS_HALT_DEF, P2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 128, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R18, 1, R6, CTRL_ALU(6)                ; state_va + 128
    S_SEL_R             R8,  R26, R8, P3, CTRL_ALU(1)
    S_SEL_R             R9,  R27, R9, P3, CTRL_WAIT(3, 6)           ; wait bars 0,1

    ; Clamp B <= 16; P0 = (lane < B), R29 = (lane < B) ? 0 : 1 (never clobbered by R24:25 IMAD.WIDE!)
    S_ISETP_U32_I       CMP_LE, P1, R10, 16, CTRL_ALU(6)
    S_SEL_I             R10, R10, 16, P1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R0, R10, CTRL_ALU(6)            ; P0 = (lane < B)
    S_SEL_I             R29, RZ, 1, P0, CTRL_ALU(1)                 ; R29 = 0 if lane<B else 1
    S_MOV_I             R15, 0, CTRL_ALU(1)                         ; is_active = 0
    S_LOP3_I            R16, R11, 1, LOP3_AND, CTRL_ALU(4)          ; metrics_mode
    S_ISETP_U32_I       CMP_NE, P1, R16, 0, CTRL_YLD(13)
    S_BRA               .q28_bc_metrics, PRED_P1, CTRL_ALU(5)

    ; --- Mode 0: Raw u32 flags_va[lane] ---
    S_LOP3_R            R17, R2, R3, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R17, 0, CTRL_ALU(6)
    S_SEL_I             R18, R29, 1, P2, CTRL_ALU(6)                ; 0 iff lane<B && flags_va!=0
    S_ISETP_U32_I       CMP_EQ, P2, R18, 0, CTRL_ALU(1)             ; P2 = lane<B && flags_va!=0
    S_IMAD_WIDE_U32_I   R24, R0, 4, R2, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_YLD(12)
    S_LDG_E             R20, R24, 0, CTRL_WR(0, 2), PRED_P2         ; raw_flag (bar 0)
    S_LOP3_I            R21, R11, 2, LOP3_AND, CTRL_WAIT(1, 4)      ; invert_polarity
    S_ISETP_U32_I       CMP_NE, P3, R20, 0, CTRL_ALU(1)             ; raw != 0
    S_ISETP_U32_I       CMP_NE, P4, R21, 0, CTRL_ALU(6)             ; P4 = invert (nz active)
    S_SEL_I             R22, RZ, 1, P3, CTRL_ALU(6)                 ; normal: 1 if raw==0 else 0
    S_LOP3_I            R23, R22, 1, LOP3_XOR, CTRL_ALU(6)          ; invert: 1 ^ normal
    S_SEL_R             R22, R23, R22, P4, CTRL_ALU(6)              ; slot_active
    S_SEL_I             R15, R22, 0, P0, CTRL_ALU(6)                ; 0 if lane >= B
    S_BRA               .q28_bc_compact, PRED_PT, CTRL_ALU(5)

.q28_bc_metrics:
    ; --- Mode 1: Direct K6 [B, 4] FP32 metrics + optional DeepConf conf[B] ---
    S_MOV_I             R15, 1, CTRL_ALU(6)
    S_SEL_I             R15, R15, 0, P0, CTRL_ALU(1)                ; default active if lane < B
    S_LOP3_R            R17, R2, R3, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R17, 0, CTRL_ALU(6)
    S_SEL_I             R18, R29, 1, P2, CTRL_ALU(6)                ; 0 iff lane<B && metrics_va!=0
    S_ISETP_U32_I       CMP_EQ, P2, R18, 0, CTRL_ALU(1)             ; P2 = lane<B && metrics_va!=0
    S_IMAD_WIDE_U32_I   R24, R0, 16, R2, CTRL_ALU(1)                ; &metrics[lane*4]
    S_MOV_I             R20, F32_ONE,  CTRL_ALU(1)                  ; safe non-halt sr=1.0
    S_MOV_I             R21, F32_ZERO, CTRL_YLD(12)                 ; safe non-halt cos=0.0
    S_LDG_E_128         R20, R24, 0, CTRL_WR(0, 2), PRED_P2         ; [sr, cos, rho, damped]
    S_FSETP_R           CMP_LT, P3, R20, R12, CTRL_WAIT(1, 1)       ; sr < sr_halt
    S_FSETP_R           CMP_GE, P4, R21, R13, CTRL_ALU(6)           ; cos >= cos_halt
    S_SEL_R             R22, RZ, R15, P4, CTRL_ALU(6)               ; 0 if cos>=cos_halt else R15
    S_SEL_R             R15, R22, R15, P3, CTRL_ALU(1)              ; 0 iff sr<sr_halt && cos>=cos_halt

    ; Optional DeepConf conf[lane] < conf_min -> kill branch!
    S_LOP3_R            R17, R4, R5, LOP3_OR, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R17, 0, CTRL_ALU(6)
    S_SEL_I             R18, R29, 1, P2, CTRL_ALU(6)                ; 0 iff lane<B && conf_va!=0
    S_ISETP_U32_I       CMP_EQ, P2, R18, 0, CTRL_ALU(1)             ; P2 = lane<B && conf_va!=0
    S_IMAD_WIDE_U32_I   R24, R0, 4, R4, CTRL_ALU(1)
    S_MOV_R             R20, R14, CTRL_YLD(12)                      ; safe default conf = conf_min
    S_LDG_E             R20, R24, 0, CTRL_WR(1, 2), PRED_P2         ; conf (bar 1)
    S_FSETP_R           CMP_GE, P3, R20, R14, CTRL_WAIT(2, 6)       ; conf >= conf_min? (False for NaN -> kill!)
    S_SEL_R             R15, R15, RZ, P3, CTRL_ALU(6)

.q28_bc_compact:
    ; Zero-divergence 1-warp ballot + popc prefix compaction!
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R15, 0, CTRL_YLD(13)            ; P1 = is_active
    S_VOTE_ANY          R16, P2, P1, CTRL_ALU(6)                    ; R16 = active_bitmask
    S_MOV_I             R17, 1, CTRL_ALU(6)
    S_SHF_L_U32_R       R17, R17, R0, RZ, CTRL_ALU(4)               ; 1 << lane
    S_IADD3_I           R17, R17, -1, RZ, CTRL_ALU(4)               ; (1 << lane) - 1
    S_LOP3_R            R17, R16, R17, LOP3_AND, CTRL_ALU(6)        ; mask & ((1<<lane)-1)
    S_POPC              R18, R17, CTRL_WR(0, 4)                     ; dst_idx (bar 0, XU!)
    S_POPC              R19, R16, CTRL_WR(1, 4)                     ; B_active (bar 1, XU!)

    ; Active lanes write lut[dst_idx] = lane
    S_IMAD_WIDE_U32_I   R20, R18, 4, R8, CTRL_WAIT(1, 6)            ; wait bar 0!
    S_STG_E             R20, 0, R0, CTRL_RD(4, 2), PRED_P1

    ; Trailing lanes (B_active <= lane < 16) write sentinel 0xFFFFFFFF to lut[lane]
    S_ISETP_U32_I       CMP_LT, P2, R0, 16, CTRL_WAIT(2, 1)         ; wait bar 1!
    S_ISETP_U32_R       CMP_GE, P3, R0, R19, CTRL_ALU(6)
    S_SEL_I             R22, RZ, 1, P2, CTRL_ALU(6)                 ; 0 if lane<16 else 1
    S_SEL_I             R22, R22, 1, P3, CTRL_ALU(6)                ; 0 iff B_active <= lane < 16
    S_ISETP_U32_I       CMP_EQ, P4, R22, 0, CTRL_ALU(1)             ; P4 = B_active <= lane < 16
    S_IMAD_WIDE_U32_I   R24, R0, 4, R8, CTRL_ALU(1)
    S_MOV_I             R28, 0xffffffff, CTRL_YLD(12)
    S_STG_E             R24, 0, R28, CTRL_RD(5, 2), PRED_P4

    ; Lane 0 writes state_va[+64]=B_active, [+68]=mask, and (unless flags&4) [+16]=B_active
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)              ; lane == 0
    S_LOP3_I            R29, R11, 4, LOP3_AND, CTRL_ALU(4)          ; flags & 4
    S_LOP3_R            R30, R0, R29, LOP3_OR, CTRL_ALU(4)          ; 0 iff lane==0 && !(flags&4)
    S_ISETP_U32_I       CMP_EQ, P2, R30, 0, CTRL_YLD(12)            ; P2 = lane==0 && !(flags&4)
    S_STG_E             R6, 64, R19, CTRL_RD(4, 1), PRED_P0
    S_STG_E             R6, 68, R16, CTRL_RD(4, 1), PRED_P0
    S_STG_E             R6, 16, R19, CTRL_RD(4, 2), PRED_P2
    S_EXIT              PRED_PT, CTRL_WAIT(48, 5)
    S_END_KERNEL
    Q28_PAD_256
