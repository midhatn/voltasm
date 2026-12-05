; ============================================================================
; kernels_trackb_128x256_sm70.asm - Track B Volta SM70 (GV100) High-Throughput
;   8-Warp 128x256 Pure-FP16 GEMM, Two-Phase Hybrid Stream-K, and Fused
;   Dual-GEMM 128x128 In-Register SwiGLU->FP16 Kernels
;
; Zero nvcc. Zero ptxas. Zero cuBLAS. 100% hand-assembled SM70 SASS via NASM.
;
; Architecture (1-CTA/SM, block=256, regs=255, smem=0xC400, 64KB SMEM/64KB L1):
;   - SMEM Stage layout (stride 0x6100, 2 stages = 0xC200 <= 0xC400):
;       A = X (128x32 FP16): [0x0000..0x207F], 8 K=4 slices, stride 0x410
;       B = W (256x32 FP16): [0x2080..0x60FF], 8 K=4 slices, stride 0x810
;     Row-pair interleaved STS.64 -> 100% 1-way (0-conflict) STS.64 & LDS.128!
;   - 6 persistent 64-bit global pointers (R192..R203), stepped by +64 B/iter
;     via S_IMAD_WIDE_U32_I (100% 64-bit carry-safe, zero Xid 31 risk).
;   - Q5 3-barrier pipeline (bar 2 even LDS, bar 3 odd LDS, bar 4 rd=4 on last
;     HMMA of each K=4 slice) + BAR.SYNC.DEFER_BLOCKING + 8x !Y=0 yields.
;   - Main K-loop (.lp): ~9.4 KB < 12 KB Volta L0 I-Cache, 2c HMMA cadence!
;   - Verified 1-way (0-conflict) SMEM-staged epilogues:
;       * FP32 128x256 (4 passes x 32x256, pad16 stride=0x410 + XOR64, smem=0x8200)
;       * FP16 128x256 (2 passes x 64x256, 8B-chunk XOR swizzle, smem=0x8000)
;       * Dual-GEMM 128x128 SwiGLU->FP16 (1 single pass, 8B-XOR, smem=0x8000)
;       * Dual-GEMM 128x128 Partial FP32 (4 passes x 32x256, pad16+XOR64, smem=0x8200)
;
; Exported kernels:
;   1. k_gemm_f16_128x256_8w_sm70            (Phase B1 DP: FP32/res-add/FP16)
;   2. k_gemm_f16_128x256_8w_hsk_sm70        (Phase B2 Two-Phase Hybrid Stream-K)
;   3. k_streamk_fixup_128x256_sm70          (Phase B2 Coalesced Fixup)
;   4. k_dual_gemm_f16_128x128_8w_hsk_swiglu_sm70 (Phase B3-B Dual-GEMM SwiGLU)
;   5. k_dual_streamk_fixup_swiglu_sm70      (Phase B3-B Dual-GEMM SK Fixup)
; ============================================================================

%ifndef R128
%assign _tb_r 128
%rep 127
    %xdefine R%[_tb_r] _tb_r
    %assign _tb_r (_tb_r + 1)
%endrep
%endif

%define TB_F32_ZERO       0x00000000
%define TB_F32_ONE        0x3f800000
%define TB_F32_NEG_LOG2E  0xbfb8aa3b
%define TB_STAGE_STRIDE   0x6100
%define TB_STAGE_NEG_XOR  0xfffffe00    ; 0x6100 ^ 0xfffffe00 == -0x6100 (u32)

global k_gemm_f16_128x256_8w_sm70
global k_gemm_f16_128x256_8w_hsk_sm70
global k_streamk_fixup_128x256_sm70
global k_dual_gemm_f16_128x128_8w_hsk_swiglu_sm70
global k_dual_streamk_fixup_swiglu_sm70

; ============================================================================
; Local Verified SM70 Opcodes (1:1 verified vs CUDA 12.9.2 nvdisasm -b SM70)
; ============================================================================

; BAR.SYNC.DEFER_BLOCKING 0x0
%macro S_BAR_SYNC_DEFER 0-1 CTRL_ALU(5)
    dq 0x0000000000007b1d
    dq (0x0000000000010000 | (%1))
%endmacro

; LDG.E.128.CONSTANT.GPU Rd, [Ra + imm24]
%macro S_LDG_E_128_CONST_GPU 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001e4d00 | (%4))
%endmacro

; STG.E.EF.64.SYS [Ra + imm24], Rb
%macro S_STG_E_EF_64 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000000eb00 | (%4))
%endmacro

; STG.E.EF.128.SYS [Ra + imm24], Rb
%macro S_STG_E_EF_128 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000000ed00 | (%4))
%endmacro

; ============================================================================
; Shared Math & Packing Helpers
; ============================================================================

; Pack 4 FP32 regs (f0..f3) -> 2 packed FP16x2 regs (h01, h23) using scratch t0..t3
; Uses XU barriers 0..3 (must be clear on entry, guaranteed clear on exit).
%macro TB_PACK4_F16 10
    ; args: f0..f3 (%1..%4), t0..t3 (%5..%8), h01 (%9), h23 (%10)
    S_F2F_F16_F32       %5, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %6, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %7, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %8, %4, CTRL_WR(3, 4)
    S_PRMT_I            %9,  %5, 0x5410, %6, CTRL_WAIT(3, 1)
    S_PRMT_I            %10, %7, 0x5410, %8, CTRL_WAIT(12, 6)
%endmacro

; Compute 4x SiLU(g)*u and pack -> 2 FP16x2 regs (h01, h23).
; Clobbers g0..g3 and t0..t3. Uses SFU/XU barriers 0..3 (clear on entry/exit).
%macro TB_SWIGLU_PACK4_F16 14
    ; args: g0..g3 (%1..%4), u0..u3 (%5..%8), t0..t3 (%9..%12), h01 (%13), h23 (%14)
    S_FMUL_I            %9,  %1, TB_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %10, %2, TB_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %11, %3, TB_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %12, %4, TB_F32_NEG_LOG2E, CTRL_ALU(6)

    S_MUFU              MUFU_EX2, %9,  %9,  CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, %10, %10, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, %11, %11, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, %12, %12, CTRL_WR(3, 4)

    S_FADD_I            %9,  %9,  TB_F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            %10, %10, TB_F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            %11, %11, TB_F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            %12, %12, TB_F32_ONE, CTRL_WAIT(8, 6)

    S_MUFU              MUFU_RCP, %9,  %9,  CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, %10, %10, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, %11, %11, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, %12, %12, CTRL_WR(3, 4)

    S_FMUL_R            %1,  %1,  %9,  CTRL_WAIT(1, 1)
    S_FMUL_R            %2,  %2,  %10, CTRL_WAIT(2, 1)
    S_FMUL_R            %3,  %3,  %11, CTRL_WAIT(4, 1)
    S_FMUL_R            %4,  %4,  %12, CTRL_WAIT(8, 6)

    S_FMUL_R            %1,  %1,  %5,  CTRL_ALU(1)
    S_FMUL_R            %2,  %2,  %6,  CTRL_ALU(1)
    S_FMUL_R            %3,  %3,  %7,  CTRL_ALU(1)
    S_FMUL_R            %4,  %4,  %8,  CTRL_ALU(6)

    S_F2F_F16_F32       %9,  %1,  CTRL_WR(0, 1)
    S_F2F_F16_F32       %10, %2,  CTRL_WR(1, 1)
    S_F2F_F16_F32       %11, %3,  CTRL_WR(2, 1)
    S_F2F_F16_F32       %12, %4,  CTRL_WR(3, 4)

    S_PRMT_I            %13, %9,  0x5410, %10, CTRL_WAIT(3, 1)
    S_PRMT_I            %14, %11, 0x5410, %12, CTRL_WAIT(12, 6)
%endmacro

; Exact integer floor division q = floor(x / d) for 0 <= x <= 65535, 1 <= d <= 512.
; (S_F2I_S32_RN emits SM70 F2I.NTZ truncation; +/-1 correction yields exact floor even under +/-2 ULP MUFU.RCP.)
; q (%1), tmp1 (%5), tmp2 (%6) must not alias x (%2), d (%3), rcp_d (%4).
; Uses bar 0 and P4 (bar 0 clear on entry/exit).
%macro TB_EXACT_DIV_U32 6
    S_I2F_S32           %5, %2, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_F2I_S32_RN        %1, %5, CTRL_WR(0, 4)
    S_IMAD_R            %5, %1, %3, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_GT, P4, %5, %2, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P4
    S_IADD3_I           %6, %1, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            %5, %6, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, %5, %2, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(6), PRED_P4
%endmacro

; Compute rcp_f32 = 1.0f / float(d) using bar 0 (clear on entry/exit).
%macro TB_RCP_U32 2
    ; args: rcp_dst (%1), d_reg (%2)
    S_I2F_S32           %1, %2, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %1, %1, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
%endmacro

; ============================================================================
; Shared Precompute: TID (R232) -> row_g (R218), k_chunk (R219),
;   sts_A0 (R214), sts_B0 (R215), lds_A0 (R216), lds_B0 (R217)
; args: is_dual (0 = 128x256 B-warp stride 0x200; 1 = dual128 B-warp stride 0x100)
; Clobbers R233..R243.
; ============================================================================
%macro TB_PRECOMP_SMEM_OFFS 1
    S_LOP3_I            R219, R232, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk = tid & 3
    S_SHF_R_U32_I       R233, R232, 2, CTRL_ALU(6)                  ; u = tid >> 2 (0..63)

    S_LOP3_I            R234, R233, 1, LOP3_AND, CTRL_ALU(1)        ; u0 = b2
    S_SHF_R_U32_I       R235, R233, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R236, R233, 2, CTRL_ALU(6)
    S_LOP3_I            R235, R235, 1, LOP3_AND, CTRL_ALU(1)        ; u1 = b3
    S_LOP3_I            R236, R236, 1, LOP3_AND, CTRL_ALU(1)        ; u2 = b4
    S_LOP3_I            R237, R233, 0x39, LOP3_AND, CTRL_ALU(1)     ; u & 0x39
    S_LOP3_I            R238, R233, 0x3c, LOP3_AND, CTRL_ALU(6)     ; u & 0x3c

    ; row_g (R218) = (u & 0x39) | (u1 << 2) | (u2 << 1)
    S_IMAD_I            R218, R235, 4, R237, CTRL_ALU(1)
    ; sts_slot (R239) = (u & 0x3c) | (u0 << 1) | u1
    S_IMAD_I            R239, R234, 2, R238, CTRL_ALU(6)
    S_IMAD_I            R218, R236, 2, R218, CTRL_ALU(1)
    S_IADD3_R           R239, R239, R235, RZ, CTRL_ALU(6)

    ; sts_A0 (R214) = k_chunk * 0x820 + sts_slot * 8
    ; sts_B0 (R215) = 0x2080 + k_chunk * 0x1020 + sts_slot * 8
    S_SHL_I             R240, R239, 3, CTRL_ALU(6)                  ; sts_slot * 8
    S_IMAD_I            R214, R219, 0x820, R240, CTRL_ALU(1)
    S_IMAD_I            R215, R219, 0x1020, R240, CTRL_ALU(6)
    S_IADD3_I           R215, R215, 0x2080, RZ, CTRL_ALU(1)

    ; lds_A0 (R216) = warp_n * 0x200 + ((lane & 7) | ((lane >> 1) & 8)) * 16
    ; lds_B0 (R217) = 0x2080 + warp_m * (0x200 or 0x100) + ((lane & 3) | ((lane >> 1) & 0xC)) * 16
    S_SHF_R_U32_I       R234, R232, 7, CTRL_ALU(1)                  ; warp_n (0..1)
    S_SHF_R_U32_I       R235, R232, 5, CTRL_ALU(1)
    S_LOP3_I            R236, R232, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_LOP3_I            R235, R235, 3, LOP3_AND, CTRL_ALU(1)        ; warp_m (0..3)
    S_SHF_R_U32_I       R237, R236, 1, CTRL_ALU(1)                  ; lane >> 1
    S_LOP3_I            R238, R236, 7, LOP3_AND, CTRL_ALU(1)        ; lane & 7
    S_LOP3_I            R239, R236, 3, LOP3_AND, CTRL_ALU(6)        ; lane & 3

    S_LOP3_I            R240, R237, 8, LOP3_AND, CTRL_ALU(1)        ; (lane >> 1) & 8
    S_LOP3_I            R241, R237, 12, LOP3_AND, CTRL_ALU(6)       ; (lane >> 1) & 0xC
    S_LOP3_R            R238, R238, R240, LOP3_OR, CTRL_ALU(1)      ; idx_A (0..15)
    S_LOP3_R            R239, R239, R241, LOP3_OR, CTRL_ALU(6)      ; idx_B (0..15)

    S_SHL_I             R238, R238, 4, CTRL_ALU(1)                  ; idx_A * 16
    S_SHL_I             R239, R239, 4, CTRL_ALU(6)                  ; idx_B * 16
    S_IMAD_I            R216, R234, 0x200, R238, CTRL_ALU(1)        ; lds_A0
%if %1 == 0
    S_IMAD_I            R217, R235, 0x200, R239, CTRL_ALU(6)
%else
    S_IMAD_I            R217, R235, 0x100, R239, CTRL_ALU(6)
%endif
    S_IADD3_I           R217, R217, 0x2080, RZ, CTRL_ALU(6)         ; lds_B0
%endmacro

; ============================================================================
; Core 8-Warp 128x256 / Dual-128x128 HMMA.884 Mainloop Macros
;
; Register Map during Mainloop (0 spills, <= R231):
;   R0..R127    : 128 FP32 accumulators (16 subtiles x 8 regs)
;   R128..R135  : LDG X prefetch staging (X0: R128..131, X1: R132..135; bar 0)
;   R136..R151  : LDG W prefetch staging (W0..W3: R136..151; bar 1)
;   R160..R175  : Even-slice LDS.128 frags (A0:160, A1:164, B0:168, B1:172; bar 2)
;   R176..R191  : Odd-slice  LDS.128 frags (A0:176, A1:180, B0:184, B1:188; bar 3)
;   R192..R203  : 6 persistent 64-bit global ptrs (X0, X1, W0, W1, W2, W3)
;   R204, R205  : Active SMEM STS base ptrs (A, B)
;   R206, R207  : Active SMEM LDS base ptrs (A, B)
;   R208, R209  : Signed stage deltas (+0x6100 / -0x6100) for STS and LDS
;   R210        : Constant 1 (for 64-bit IMAD.WIDE.U32 pointer stepping)
;   R211, R212  : k_iters (= k_steps - 1), k_ctr (= 0..k_iters)
;   P0, P1      : Row bounds predicates (n0 < B, n1 < B)
;   P6          : CTA-uniform interior fast-path ((bn+1)*128 <= B)
;   P3          : K-loop continuation predicate (k_ctr < k_iters)
; ============================================================================

; Emit 1 generic interleaved instruction by kind code:
;   0 = none
;   1 = S_LDS_128               a1, a2, a3, a4
;   2 = S_LDG_E_128_CONST_GPU   a1, a2, a3, a4, a5
;   3 = S_STS_64                a1, a2, a3, a4
;   4 = S_IMAD_WIDE_U32_I       a1, R210, 64, a1, a4
;   5 = S_IADD3_R               a1, a1, a2, RZ, a4
;   6 = S_LOP3_I                a1, a1, a2, LOP3_XOR, a4
;   7 = S_BAR_SYNC_DEFER        a4
;   8 = S_IADD3_I               a1, a1, 1, RZ, a4
;   9 = S_ISETP_U32_R           CMP_LT, P3, a1, a2, a4
%macro TB_EMIT_AUX 6
    ; args: kind(%1), a1(%2), a2(%3), a3(%4), a4(%5), a5(%6)
%if %1 == 1
    S_LDS_128               %2, %3, %4, %5
%elif %1 == 2
    S_LDG_E_128_CONST_GPU   %2, %3, %4, %5, %6
%elif %1 == 3
    S_STS_64                %2, %3, %4, %5
%elif %1 == 4
    S_IMAD_WIDE_U32_I       %2, R210, 64, %2, %5
%elif %1 == 5
    S_IADD3_R               %2, %2, %3, RZ, %5
%elif %1 == 6
    S_LOP3_I                %2, %2, %3, LOP3_XOR, %5
%elif %1 == 7
    S_BAR_SYNC_DEFER        %5
%elif %1 == 8
    S_IADD3_I               %2, %2, 1, RZ, %5
%elif %1 == 9
    S_ISETP_U32_R           CMP_LT, P3, %2, %3, %5
%endif
%endmacro

; 4-step HMMA.884 with 0, 1, or 2 interleaved non-HMMA ops (exact 2c HMMA cadence!)
%macro TB_HMMA_4STEP 5
    ; args: acc, ax, bw, c0, c3
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro TB_HMMA_4STEP_OP1 11
    ; args: acc, ax, bw, c0, c3, kind, a1, a2, a3, a4, a5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), (((%4) & ~0x00001e0000000000) | (1 << 41) | CTRL_REUSE_AB)
    TB_EMIT_AUX       %6, %7, %8, %9, %10, %11
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro TB_HMMA_4STEP_OP2 17
    ; args: acc, ax, bw, c0, c3, k1,a1,a2,a3,a4,a5, k2,b1,b2,b3,b4,b5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), (((%4) & ~0x00001e0000000000) | (1 << 41) | CTRL_REUSE_AB)
    TB_EMIT_AUX       %6,  %7,  %8,  %9,  %10, %11
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(1) | CTRL_REUSE_AB)
    TB_EMIT_AUX       %12, %13, %14, %15, %16, %17
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; ============================================================================
; One K=4 Slice (64 HMMA.884.F32.F32.ROW.COL, Gray-code .reuse order)
;   args:
;     %1 = cur_a_base (160 even, 176 odd)
;     %2 = cur_b_base (168 even, 184 odd)
;     %3 = wait_mask  (4 for bar 2, 8 for bar 3)
;     %4 = do_lds     (1 = prefetch next slice via 4x LDS.128, 0 = none)
;     %5 = nxt_a_base (176 or 160)
;     %6 = nxt_b_base (184 or 168)
;     %7 = lds_bar    (3 or 2)
;     %8 = off_a      (slice_next * 0x410)
;     %9 = off_b      (slice_next * 0x810)
;    %10 = b1_off     (0x100 for 128x256, 0x400 for dual 128x128)
;    %11 = aux_mode   (0=none, 1=slice0 LDG X+W01, 2=slice1 LDG W23,
;                      5=slice5 STS+ptr_step, 7=slice7 flip+BAR_DEFER+nextLDS+loop)
;    %12 = is_final   (0 = normal rd=4 + !Y=0 yield, 1 = tail final HMMA)
; ============================================================================
%macro TB_SLICE_K4 12
    %assign _a0 (%1 + 0)
    %assign _a1 (%1 + 2)
    %assign _a2 (%1 + 4)
    %assign _a3 (%1 + 6)
    %assign _b0 (%2 + 0)
    %assign _b1 (%2 + 2)
    %assign _b2 (%2 + 4)
    %assign _b3 (%2 + 6)

    ; ---- (0): acc=0, A0 x B0 (wait current slice LDS barrier!) ----
%if %11 == 7
    TB_HMMA_4STEP_OP2 0, _a0, _b0, CTRL_WAIT(%3, 2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        5, R204, R208, 0, CTRL_WAIT(32, 1), PRED_PT, \
        5, R205, R208, 0, CTRL_ALU(1), PRED_PT
%elif %12 == 1
    TB_HMMA_4STEP     0, _a0, _b0, CTRL_WAIT((%3) | 16, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
%else
    TB_HMMA_4STEP     0, _a0, _b0, CTRL_WAIT(%3, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (1): acc=8, A1 x B0 ----
    ; (In aux_mode==7: fire BAR.SYNC.DEFER_BLOCKING immediately after bar 3 + bar 5 drained in (0),
    ;  giving ~60 cycles / 28 HMMAs of free warp-skew overlap before blocking LDS.128 in (8)!)
%if %11 == 7
    TB_HMMA_4STEP_OP2 8, _a1, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        7, 0, 0, 0, CTRL_ALU(5), PRED_PT, \
        6, R208, TB_STAGE_NEG_XOR, 0, CTRL_ALU(1), PRED_PT
%elif %4 == 1
    TB_HMMA_4STEP_OP1 8, _a1, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        1, (%5 + 0), R206, (%8 + 0x000), CTRL_WR_WAIT(%7, 16, 1), PRED_PT
%else
    TB_HMMA_4STEP     8, _a1, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (2): acc=16, A2 x B0 ----
%if %11 == 7
    TB_HMMA_4STEP_OP2 16, _a2, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        5, R206, R209, 0, CTRL_ALU(1), PRED_PT, \
        5, R207, R209, 0, CTRL_ALU(1), PRED_PT
%elif %4 == 1
    TB_HMMA_4STEP_OP1 16, _a2, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        1, (%5 + 4), R206, (%8 + 0x100), CTRL_WR(%7, 1), PRED_PT
%else
    TB_HMMA_4STEP     16, _a2, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (3): acc=24, A3 x B0 (keep A3 reuse into B1!) ----
%if %11 == 7
    TB_HMMA_4STEP_OP1 24, _a3, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), \
        6, R209, TB_STAGE_NEG_XOR, 0, CTRL_ALU(1), PRED_PT
%elif %4 == 1
    TB_HMMA_4STEP_OP1 24, _a3, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), \
        1, (%6 + 0), R207, (%9 + 0x000), CTRL_WR(%7, 1), PRED_PT
%else
    TB_HMMA_4STEP     24, _a3, _b0, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
%endif

    ; ---- (4): acc=56, A3 x B1 ----
%if %4 == 1
    TB_HMMA_4STEP_OP1 56, _a3, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        1, (%6 + 4), R207, (%9 + %10), CTRL_WR(%7, 1), PRED_PT
%else
    TB_HMMA_4STEP     56, _a3, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (5): acc=48, A2 x B1 ----
%if %11 == 5
    TB_HMMA_4STEP_OP2 48, _a2, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R204, 0x000, R128, CTRL_RD_WAIT(5, 1, 1), PRED_PT, \
        3, R204, 0x410, R130, CTRL_RD(5, 1), PRED_PT
%else
    TB_HMMA_4STEP     48, _a2, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (6): acc=40, A1 x B1 ----
%if %11 == 1
    TB_HMMA_4STEP_OP1 40, _a1, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        2, R128, R192, 0, CTRL_WR(0, 1), PRED_P0
%elif %11 == 5
    TB_HMMA_4STEP_OP2 40, _a1, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R204, 0x200, R132, CTRL_RD(5, 1), PRED_PT, \
        3, R204, 0x610, R134, CTRL_RD(5, 1), PRED_PT
%else
    TB_HMMA_4STEP     40, _a1, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (7): acc=32, A0 x B1 (keep A0 reuse into B2!) ----
%if %11 == 1
    TB_HMMA_4STEP_OP1 32, _a0, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), \
        2, R132, R194, 0, CTRL_WR(0, 1), PRED_P1
%elif %11 == 5
    TB_HMMA_4STEP_OP2 32, _a0, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), \
        4, R192, 0, 0, CTRL_ALU(1), PRED_PT, \
        4, R194, 0, 0, CTRL_ALU(1), PRED_PT
%else
    TB_HMMA_4STEP     32, _a0, _b1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
%endif

    ; ---- (8): acc=64, A0 x B2 ----
    ; (In aux_mode==7: first next-stage LDS.128 triggers deferred barrier block after ~60c overlap,
    ;  and still leaves 43 cycles >= 28c Volta LDS latency before next iter Slice 0 WAIT(bar 2)!)
%if %11 == 1
    TB_HMMA_4STEP_OP1 64, _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        2, R136, R196, 0, CTRL_WR(1, 1), PRED_PT
%elif %11 == 2
    TB_HMMA_4STEP_OP1 64, _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        2, R144, R200, 0, CTRL_WR(1, 1), PRED_PT
%elif %11 == 5
    TB_HMMA_4STEP_OP2 64, _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R205, 0x000, R136, CTRL_RD_WAIT(5, 2, 1), PRED_PT, \
        3, R205, 0x810, R138, CTRL_RD(5, 1), PRED_PT
%elif %11 == 7
    TB_HMMA_4STEP_OP1 64, _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        1, (%5 + 0), R206, 0x000, CTRL_WR_WAIT(%7, 16, 1), PRED_PT
%else
    TB_HMMA_4STEP     64, _a0, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (9): acc=72, A1 x B2 ----
%if %11 == 1
    TB_HMMA_4STEP_OP1 72, _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        2, R140, R198, 0, CTRL_WR(1, 1), PRED_PT
%elif %11 == 2
    TB_HMMA_4STEP_OP1 72, _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        2, R148, R202, 0, CTRL_WR(1, 1), PRED_PT
%elif %11 == 5
    TB_HMMA_4STEP_OP2 72, _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R205, 0x200, R140, CTRL_RD(5, 1), PRED_PT, \
        3, R205, 0xa10, R142, CTRL_RD(5, 1), PRED_PT
%elif %11 == 7
    TB_HMMA_4STEP_OP1 72, _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        1, (%5 + 4), R206, 0x100, CTRL_WR(%7, 1), PRED_PT
%else
    TB_HMMA_4STEP     72, _a1, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (10): acc=80, A2 x B2 ----
%if %11 == 5
    TB_HMMA_4STEP_OP2 80, _a2, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        3, R205, 0x400, R144, CTRL_RD(5, 1), PRED_PT, \
        3, R205, 0xc10, R146, CTRL_RD(5, 1), PRED_PT
%elif %11 == 7
    TB_HMMA_4STEP_OP1 80, _a2, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        1, (%6 + 0), R207, 0x000, CTRL_WR(%7, 1), PRED_PT
%else
    TB_HMMA_4STEP     80, _a2, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (11): acc=88, A3 x B2 (keep A3 reuse into B3!) ----
%if %11 == 5
    TB_HMMA_4STEP_OP2 88, _a3, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), \
        3, R205, 0x600, R148, CTRL_RD(5, 1), PRED_PT, \
        3, R205, 0xe10, R150, CTRL_RD(5, 1), PRED_PT
%elif %11 == 7
    TB_HMMA_4STEP_OP1 88, _a3, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A), \
        1, (%6 + 4), R207, %10, CTRL_WR(%7, 1), PRED_PT
%else
    TB_HMMA_4STEP     88, _a3, _b2, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
%endif

    ; ---- (12): acc=120, A3 x B3 ----
%if %11 == 5
    TB_HMMA_4STEP_OP2 120, _a3, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        4, R196, 0, 0, CTRL_ALU(1), PRED_PT, \
        4, R198, 0, 0, CTRL_ALU(1), PRED_PT
%else
    TB_HMMA_4STEP     120, _a3, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (13): acc=112, A2 x B3 ----
%if %11 == 5
    TB_HMMA_4STEP_OP2 112, _a2, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        4, R200, 0, 0, CTRL_ALU(1), PRED_PT, \
        4, R202, 0, 0, CTRL_ALU(1), PRED_PT
%elif %11 == 7
    TB_HMMA_4STEP_OP1 112, _a2, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        8, R212, 0, 0, CTRL_ALU(1), PRED_PT
%else
    TB_HMMA_4STEP     112, _a2, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (14): acc=104, A1 x B3 ----
%if %11 == 7
    TB_HMMA_4STEP_OP1 104, _a1, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B), \
        9, R212, R211, 0, CTRL_ALU(1), PRED_PT
%else
    TB_HMMA_4STEP     104, _a1, _b3, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
%endif

    ; ---- (15): acc=96, A0 x B3 (last HMMA of slice: rd=4 + !Y=0 yield!) ----
%if %12 == 0
    TB_HMMA_4STEP     96, _a0, _b3, CTRL_ALU(2), SASS_CTRL(2, 0, 7, 4, 0)
%else
    TB_HMMA_4STEP     96, _a0, _b3, CTRL_ALU(2), CTRL_ALU(2)
%endif
%endmacro

; ============================================================================
; Prologue Stage 0 + Main K-Loop (.lp, ~9.4 KB < 12 KB L0 I-Cache) + Tail
;   args: b1_off (0x100 or 0x400), unique_lbl_prefix
; ============================================================================
%macro TB_RUN_KLOOP 2
    ; --- Stage 0 Prologue ---
    S_LDG_E_128_CONST_GPU R128, R192, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128_CONST_GPU R132, R194, 0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128_CONST_GPU R136, R196, 0, CTRL_WR(1, 1)
    S_LDG_E_128_CONST_GPU R140, R198, 0, CTRL_WR(1, 1)
    S_LDG_E_128_CONST_GPU R144, R200, 0, CTRL_WR(1, 1)
    S_LDG_E_128_CONST_GPU R148, R202, 0, CTRL_WR(1, 2)

    S_IMAD_WIDE_U32_I   R192, R210, 64, R192, CTRL_WAIT(3, 1)
    S_IMAD_WIDE_U32_I   R194, R210, 64, R194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R196, R210, 64, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R198, R210, 64, R198, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R200, R210, 64, R200, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R202, R210, 64, R202, CTRL_ALU(1)

    S_BRA               .%2_p0_noz, PRED_P6, CTRL_ALU(5)
    S_MOV_I             R128, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R129, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R130, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R131, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R132, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R133, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R134, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R135, 0, CTRL_ALU(6), PRED_NP1
.%2_p0_noz:
    S_STS_64            R204, 0x000, R128, CTRL_RD(5, 1)
    S_STS_64            R204, 0x410, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0x610, R134, CTRL_RD(5, 1)
    S_STS_64            R205, 0x000, R136, CTRL_RD(5, 1)
    S_STS_64            R205, 0x810, R138, CTRL_RD(5, 1)
    S_STS_64            R205, 0x200, R140, CTRL_RD(5, 1)
    S_STS_64            R205, 0xa10, R142, CTRL_RD(5, 1)
    S_STS_64            R205, 0x400, R144, CTRL_RD(5, 1)
    S_STS_64            R205, 0xc10, R146, CTRL_RD(5, 1)
    S_STS_64            R205, 0x600, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0xe10, R150, CTRL_RD(5, 2)

    S_BAR_SYNC_DEFER    CTRL_WAIT(32, 6)

    ; Flip STS pointers to Stage 1 (+0x6100) while LDS pointers stay at Stage 0
    S_IADD3_R           R204, R204, R208, RZ, CTRL_ALU(1)
    S_IADD3_R           R205, R205, R208, RZ, CTRL_ALU(1)
    S_LOP3_I            R208, R208, TB_STAGE_NEG_XOR, LOP3_XOR, CTRL_ALU(1)

    ; Prefetch Slice 0 (even) from Stage 0 -> bar 2
    S_LDS_128           R160, R206, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R164, R206, 0x100, CTRL_WR(2, 1)
    S_LDS_128           R168, R207, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R172, R207, %1,    CTRL_WR(2, 2)

    S_ISETP_U32_R       CMP_LT, P3, R212, R211, CTRL_YLD(13)
    S_BRA               .%2_tail, PRED_NP3, CTRL_ALU(5)

    ; --- Hot K=32 Mainloop (~9.4 KB < 12 KB Volta L0 I-Cache, 8x !Y=0 yields) ---
.%2_lp:
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x0410, 0x0810, %1, 1, 0
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x0820, 0x1020, %1, 2, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x0c30, 0x1830, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x1040, 0x2040, %1, 0, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x1450, 0x2850, %1, 0, 0

    S_BRA               .%2_lp_noz, PRED_P6, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(1, 1)
    S_MOV_I             R128, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R129, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R130, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R131, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R132, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R133, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R134, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R135, 0, CTRL_ALU(6), PRED_NP1
.%2_lp_noz:
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x1860, 0x3060, %1, 5, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x1c70, 0x3870, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 0, 160, 168, 2, 0x0000, 0x0000, %1, 7, 0
    S_BRA               .%2_lp, PRED_P3, CTRL_ALU(5)

    ; --- Final K=32 Tail Stage (no LDG/STS/BAR) ---
.%2_tail:
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x0410, 0x0810, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x0820, 0x1020, %1, 0, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x0c30, 0x1830, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x1040, 0x2040, %1, 0, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x1450, 0x2850, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 1, 160, 168, 2, 0x1860, 0x3060, %1, 0, 0
    TB_SLICE_K4 160, 168, 4, 1, 176, 184, 3, 0x1c70, 0x3870, %1, 0, 0
    TB_SLICE_K4 176, 184, 8, 0, 160, 168, 2, 0x0000, 0x0000, %1, 0, 1

    ; Drain all barriers + >=24c tensor-latency pad + CTA sync before epilogue SMEM reuse!
    S_NOP               CTRL_WAIT_YLD(63, 12)
    S_NOP               CTRL_YLD(12)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; ============================================================================
; Epilogue 1: 1-Way FP32 SMEM-Staged 128x256 (4 passes x 32x256, pad16+XOR64)
;   Also supports Dual-GEMM Partial FP32 (is_dual=1: [0..127]=gate, [128..255]=up)!
;   Inputs (preserved/read-only from R210..R231; uses ONLY R128..R209):
;     R128:R129 = dst_base_va (row 0, col 0 of this 128x256 tile)
;     R130      = row_stride_bytes (ldY_eff * 4 or 1024)
;     R131      = n_base (bn * 128 or 0)
;     R132      = n_limit (B or B - bn * 128)
;     R133      = tid (0..255)
;     P5        = (add_res == 1)  (set to 0 if support_res == 0)
;   args: is_dual (0 or 1), support_res (0 or 1), unique_lbl
; ============================================================================
%macro TB_EPILOGUE_FP32 3
    ; Compute warp, lane, warp_n, warp_m
    S_SHF_R_U32_I       R135, R133, 5, CTRL_ALU(1)                  ; warp (0..7)
    S_LOP3_I            R134, R133, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_SHF_R_U32_I       R136, R135, 2, CTRL_ALU(1)                  ; warp_n (0..1)
    S_LOP3_I            R137, R135, 3, LOP3_AND, CTRL_ALU(1)        ; warp_m (0..3)

    ; row_p_base (R141) = (lane&1) + ((lane>>2)&1)*8 + ((lane>>4)&1)*16
    ; m_base     (R142) = warp_m*(64 or 32) + ((lane>>1)&1)*2 + ((lane>>3)&1)*8
    ; xor64      (R143) = ((lane>>2)&1) << 6
    S_LOP3_I            R141, R134, 1, LOP3_AND, CTRL_ALU(1)        ; l0
    S_LOP3_I            R142, R134, 2, LOP3_AND, CTRL_ALU(1)        ; l1*2
    S_SHF_R_U32_I       R200, R134, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R201, R134, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R202, R134, 4, CTRL_ALU(6)
    S_LOP3_I            R200, R200, 1, LOP3_AND, CTRL_ALU(1)        ; l2
    S_LOP3_I            R201, R201, 1, LOP3_AND, CTRL_ALU(1)        ; l3
    S_LOP3_I            R202, R202, 1, LOP3_AND, CTRL_ALU(6)        ; l4

    S_IMAD_I            R141, R200, 8, R141, CTRL_ALU(1)
    S_IMAD_I            R142, R201, 8, R142, CTRL_ALU(1)
    S_SHL_I             R143, R200, 6, CTRL_ALU(6)                  ; xor64 = l2 << 6
    S_IMAD_I            R141, R202, 16, R141, CTRL_ALU(1)           ; row_p_base
%if %1 == 0
    S_IMAD_I            R142, R137, 64, R142, CTRL_ALU(6)           ; m_base (128x256)
%else
    S_IMAD_I            R142, R137, 32, R142, CTRL_ALU(6)           ; m_base (dual 128)
%endif

    ; ep_a0 (R138) = row_p_base * 0x410 + ((m_base*4) ^ xor64)
    ; ep_a1 (R139) = row_p_base * 0x410 + (((m_base+16)*4) ^ xor64)
    S_IMAD_I            R200, R141, 0x410, RZ, CTRL_ALU(1)
    S_SHL_I             R201, R142, 2, CTRL_ALU(6)                  ; m_base * 4
    S_IADD3_I           R202, R201, 64, RZ, CTRL_ALU(1)             ; (m_base+16) * 4
    S_LOP3_R            R201, R201, R143, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R202, R202, R143, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_R           R138, R200, R201, RZ, CTRL_ALU(6)           ; ep_a0
    S_IADD3_R           R139, R200, R202, RZ, CTRL_ALU(1)           ; ep_a1

    ; lds_ep (R140) = (warp*4)*0x410 + ((lane*16) ^ (((warp>>1)&1) << 6))
    S_SHF_R_U32_I       R200, R135, 1, CTRL_ALU(1)
    S_SHL_I             R201, R134, 4, CTRL_ALU(6)                  ; lane * 16
    S_LOP3_I            R200, R200, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R200, R200, 6, CTRL_ALU(6)                  ; ((warp>>1)&1) << 6
    S_LOP3_R            R200, R201, R200, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_I            R140, R135, 0x1040, R200, CTRL_ALU(1)       ; lds_ep (4*0x410=0x1040)

    ; Add lane*16 byte offset into dst_base_va (R128:R129) once!
    S_IMAD_WIDE_U32_I   R128, R201, 1, R128, CTRL_ALU(1)
    ; R143 = n_base + warp * 4
    S_IMAD_I            R143, R135, 4, R131, CTRL_ALU(6)

    ; 4 passes (p = 0..3): 32 rows x 256 cols per pass
    %assign _p 0
    %rep 4
        %assign _twn (_p >> 1)
        %assign _r4  (_p & 1)
        %if _p == 0
            S_ISETP_U32_I   CMP_EQ, P0, R136, _twn, CTRL_YLD(13)
        %else
            S_ISETP_U32_I   CMP_EQ, P0, R136, _twn, CTRL_WAIT_YLD(32, 13)
        %endif

        ; 32x 1-way STS.64 (under PRED_P0)
        %assign _r6 0
        %rep 2
            %assign _r5 0
            %rep 2
                %assign _r3 0
                %rep 2
                    %assign _r2 0
                    %rep 2
                        %assign _r1 0
                        %rep 2
                            %assign _reg ((_r6 << 6) | (_r5 << 5) | (_r4 << 4) | (_r3 << 3) | (_r2 << 2) | (_r1 << 1))
                            %if %1 == 0
                                %assign _imm ((_r3 * 4 + _r1 * 2) * 0x410 + (_r6 * 32 + _r5 * 4) * 4)
                            %else
                                %assign _imm ((_r3 * 4 + _r1 * 2) * 0x410 + _r6 * 512 + _r5 * 16)
                            %endif
                            %if _r2 == 0
                                %assign _sbase R138
                            %else
                                %assign _sbase R139
                            %endif
                            %if _r6 == 1 && _r5 == 1 && _r3 == 1 && _r2 == 1 && _r1 == 1
                                S_STS_64 _sbase, _imm, _reg, CTRL_RD(5, 2), PRED_P0
                            %else
                                S_STS_64 _sbase, _imm, _reg, CTRL_RD(5, 1), PRED_P0
                            %endif
                            %assign _r1 (_r1 + 1)
                        %endrep
                        %assign _r2 (_r2 + 1)
                    %endrep
                    %assign _r3 (_r3 + 1)
                %endrep
                %assign _r5 (_r5 + 1)
            %endrep
            %assign _r6 (_r6 + 1)
        %endrep

        ; Wait bar 5 (both current STS.64 and prev pass STG.128!) & sync CTA
        S_BAR_SYNC      CTRL_WAIT(32, 6)

        ; 8x 1-way LDS.128 (4 rows x 2 halves of 128 floats)
        S_LDS_128       R144, R140, (0 * 0x410 + 0x000), CTRL_WR(0, 1)
        S_LDS_128       R148, R140, (0 * 0x410 + 0x200), CTRL_WR(0, 1)
        S_LDS_128       R152, R140, (1 * 0x410 + 0x000), CTRL_WR(0, 1)
        S_LDS_128       R156, R140, (1 * 0x410 + 0x200), CTRL_WR(0, 1)
        S_LDS_128       R160, R140, (2 * 0x410 + 0x000), CTRL_WR(1, 1)
        S_LDS_128       R164, R140, (2 * 0x410 + 0x200), CTRL_WR(1, 1)
        S_LDS_128       R168, R140, (3 * 0x410 + 0x000), CTRL_WR(1, 1)
        S_LDS_128       R172, R140, (3 * 0x410 + 0x200), CTRL_WR(1, 2)

        ; Compute 4 global row indices & predicates P0..P3 (n_glob < n_limit)
        S_IADD3_I       R200, R143, (_p * 32 + 0), RZ, CTRL_ALU(1)
        S_IADD3_I       R201, R143, (_p * 32 + 1), RZ, CTRL_ALU(1)
        S_IADD3_I       R202, R143, (_p * 32 + 2), RZ, CTRL_ALU(1)
        S_IADD3_I       R203, R143, (_p * 32 + 3), RZ, CTRL_ALU(6)

        S_ISETP_U32_R   CMP_LT, P0, R200, R132, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P1, R201, R132, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P2, R202, R132, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P3, R203, R132, CTRL_ALU(1)

        ; 4 global row pointers (R176:177 .. R182:183)
        S_IMAD_WIDE_U32_R R176, R200, R130, R128, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R178, R201, R130, R128, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R180, R202, R130, R128, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R182, R203, R130, R128, CTRL_ALU(6)

        ; Wait LDS bars 0+1 and sync before next pass overwrites SMEM
        %if _p < 3
            S_BAR_SYNC  CTRL_WAIT(3, 6)
        %else
            S_NOP       CTRL_WAIT(3, 1)
        %endif

        %if %2 == 1
            S_BRA       .%3_p%[_p]_st, PRED_NP5, CTRL_ALU(5)
            S_LDG_E_128 R184, R176, 0,   CTRL_WR(2, 1), PRED_P0
            S_LDG_E_128 R188, R176, 512, CTRL_WR(2, 1), PRED_P0
            S_LDG_E_128 R192, R178, 0,   CTRL_WR(3, 1), PRED_P1
            S_LDG_E_128 R196, R178, 512, CTRL_WR(3, 2), PRED_P1
            S_FADD_R    R144, R144, R184, CTRL_WAIT(4, 1), PRED_P0
            S_FADD_R    R145, R145, R185, CTRL_ALU(1), PRED_P0
            S_FADD_R    R146, R146, R186, CTRL_ALU(1), PRED_P0
            S_FADD_R    R147, R147, R187, CTRL_ALU(1), PRED_P0
            S_FADD_R    R148, R148, R188, CTRL_ALU(1), PRED_P0
            S_FADD_R    R149, R149, R189, CTRL_ALU(1), PRED_P0
            S_FADD_R    R150, R150, R190, CTRL_ALU(1), PRED_P0
            S_FADD_R    R151, R151, R191, CTRL_ALU(1), PRED_P0
            S_FADD_R    R152, R152, R192, CTRL_WAIT(8, 1), PRED_P1
            S_FADD_R    R153, R153, R193, CTRL_ALU(1), PRED_P1
            S_FADD_R    R154, R154, R194, CTRL_ALU(1), PRED_P1
            S_FADD_R    R155, R155, R195, CTRL_ALU(1), PRED_P1
            S_FADD_R    R156, R156, R196, CTRL_ALU(1), PRED_P1
            S_FADD_R    R157, R157, R197, CTRL_ALU(1), PRED_P1
            S_FADD_R    R158, R158, R198, CTRL_ALU(1), PRED_P1
            S_FADD_R    R159, R159, R199, CTRL_ALU(1), PRED_P1
            S_LDG_E_128 R184, R180, 0,   CTRL_WR(2, 1), PRED_P2
            S_LDG_E_128 R188, R180, 512, CTRL_WR(2, 1), PRED_P2
            S_LDG_E_128 R192, R182, 0,   CTRL_WR(3, 1), PRED_P3
            S_LDG_E_128 R196, R182, 512, CTRL_WR(3, 2), PRED_P3
            S_FADD_R    R160, R160, R184, CTRL_WAIT(4, 1), PRED_P2
            S_FADD_R    R161, R161, R185, CTRL_ALU(1), PRED_P2
            S_FADD_R    R162, R162, R186, CTRL_ALU(1), PRED_P2
            S_FADD_R    R163, R163, R187, CTRL_ALU(1), PRED_P2
            S_FADD_R    R164, R164, R188, CTRL_ALU(1), PRED_P2
            S_FADD_R    R165, R165, R189, CTRL_ALU(1), PRED_P2
            S_FADD_R    R166, R166, R190, CTRL_ALU(1), PRED_P2
            S_FADD_R    R167, R167, R191, CTRL_ALU(1), PRED_P2
            S_FADD_R    R168, R168, R192, CTRL_WAIT(8, 1), PRED_P3
            S_FADD_R    R169, R169, R193, CTRL_ALU(1), PRED_P3
            S_FADD_R    R170, R170, R194, CTRL_ALU(1), PRED_P3
            S_FADD_R    R171, R171, R195, CTRL_ALU(1), PRED_P3
            S_FADD_R    R172, R172, R196, CTRL_ALU(1), PRED_P3
            S_FADD_R    R173, R173, R197, CTRL_ALU(1), PRED_P3
            S_FADD_R    R174, R174, R198, CTRL_ALU(1), PRED_P3
            S_FADD_R    R175, R175, R199, CTRL_ALU(6), PRED_P3
.%3_p%[_p]_st:
        %endif

        ; 8x coalesced STG.E.EF.128.SYS
        S_STG_E_EF_128  R176, 0,   R144, CTRL_RD(5, 1), PRED_P0
        S_STG_E_EF_128  R176, 512, R148, CTRL_RD(5, 1), PRED_P0
        S_STG_E_EF_128  R178, 0,   R152, CTRL_RD(5, 1), PRED_P1
        S_STG_E_EF_128  R178, 512, R156, CTRL_RD(5, 1), PRED_P1
        S_STG_E_EF_128  R180, 0,   R160, CTRL_RD(5, 1), PRED_P2
        S_STG_E_EF_128  R180, 512, R164, CTRL_RD(5, 1), PRED_P2
        S_STG_E_EF_128  R182, 0,   R168, CTRL_RD(5, 1), PRED_P3
        S_STG_E_EF_128  R182, 512, R172, CTRL_RD(5, 2), PRED_P3

        %assign _p (_p + 1)
    %endrep
%endmacro

; ============================================================================
; Epilogue 2: 1-Way FP16 SMEM-Staged 128x256 (2 passes x 64x256, 8B-XOR, 0x8000)
;   Inputs: R128:R129 = Y_f16_va + bm*256*2, R130 = ldY_eff*2, R131 = bn*128,
;           R132 = B, R133 = tid (0..255)
;   Converts R0..R127 -> packed half2 in R0..R63, writes 1-way STS.32, reads
;   1-way LDS.64, stores L2-warm coalesced STG.E.64.SYS (P2 Stage 1 Design F)!
; ============================================================================
%macro TB_EPILOGUE_FP16_128x256 0
    ; 1. Convert all 128 FP32 accs R0..R127 -> 64 packed half2 regs R0..R63
    %assign _g 0
    %rep 32
        TB_PACK4_F16 (_g+0), (_g+1), (_g+2), (_g+3), R144, R145, R146, R147, (_g/2 + 0), (_g/2 + 1)
        %assign _g (_g + 4)
    %endrep

    ; 2. Compute warp, lane, warp_n, warp_m, row_p_base, sw_c8
    S_SHF_R_U32_I       R135, R133, 5, CTRL_ALU(1)                  ; warp (0..7)
    S_LOP3_I            R134, R133, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_SHF_R_U32_I       R136, R135, 2, CTRL_ALU(1)                  ; warp_n (0..1)
    S_LOP3_I            R137, R135, 3, LOP3_AND, CTRL_ALU(1)        ; warp_m (0..3)

    S_LOP3_I            R140, R134, 1, LOP3_AND, CTRL_ALU(1)        ; l0
    S_SHF_R_U32_I       R141, R134, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R142, R134, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R143, R134, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R144, R134, 4, CTRL_ALU(6)
    S_LOP3_I            R141, R141, 1, LOP3_AND, CTRL_ALU(1)        ; l1
    S_LOP3_I            R142, R142, 1, LOP3_AND, CTRL_ALU(1)        ; l2
    S_LOP3_I            R143, R143, 1, LOP3_AND, CTRL_ALU(1)        ; l3
    S_LOP3_I            R144, R144, 1, LOP3_AND, CTRL_ALU(6)        ; l4

    ; row_p_base (R145) = l0 + l2*8 + l4*16
    S_IMAD_I            R145, R142, 8, R140, CTRL_ALU(1)
    ; sw_c8 (R146) = l0 | (l2 << 2) | (l4 << 3)
    S_IMAD_I            R146, R142, 4, R140, CTRL_ALU(1)
    ; c8_0 (R147) = warp_m * 16 + l3 * 2
    S_IMAD_I            R147, R137, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R145, R144, 16, R145, CTRL_ALU(1)           ; row_p_base
    S_IMAD_I            R146, R144, 8, R146, CTRL_ALU(1)            ; sw_c8
    S_IMAD_I            R147, R143, 2, R147, CTRL_ALU(6)            ; c8_0

    ; row_p_off (R145) = row_p_base * 512 + l1 * 4
    S_SHL_I             R145, R145, 9, CTRL_ALU(1)
    S_SHL_I             R141, R141, 2, CTRL_ALU(6)
    S_IADD3_R           R145, R145, R141, RZ, CTRL_ALU(6)

    ; Precompute 8 STS.32 base addresses R148..R155 for idx = (r6<<2)|(r5<<1)|r2
    ; c8_delta = r6*8 + r2*4 + r5
    %assign _idx 0
    %rep 8
        %assign _d (((_idx >> 2) & 1) * 8 + (_idx & 1) * 4 + ((_idx >> 1) & 1))
        S_IADD3_I       R200, R147, _d, RZ, CTRL_ALU(6)
        S_LOP3_R        R200, R200, R146, LOP3_XOR, CTRL_ALU(6)
        S_IMAD_I        (R148 + _idx), R200, 8, R145, CTRL_ALU(1)
        %assign _idx (_idx + 1)
    %endrep

    ; Precompute 2 LDS.64 base addresses: R156 (par=0), R157 (par=1)
    ; sw_even = (warp & 3) << 2, sw_odd = sw_even | 1
    S_LOP3_I            R200, R135, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R200, R200, 2, CTRL_ALU(6)                  ; (warp & 3) << 2
    S_LOP3_R            R201, R134, R200, LOP3_XOR, CTRL_ALU(1)     ; l ^ sw_even
    S_LOP3_I            R202, R200, 1, LOP3_OR, CTRL_ALU(6)         ; sw_odd
    S_LOP3_R            R202, R134, R202, LOP3_XOR, CTRL_ALU(1)     ; l ^ sw_odd
    S_SHL_I             R203, R135, 12, CTRL_ALU(6)                 ; (warp * 8) * 512
    S_IMAD_I            R156, R201, 8, R203, CTRL_ALU(1)            ; lds_base_even
    S_IADD3_I           R203, R203, 512, RZ, CTRL_ALU(6)            ; (warp * 8 + 1) * 512
    S_IMAD_I            R157, R202, 8, R203, CTRL_ALU(1)            ; lds_base_odd

    ; Add lane*8 byte offset into dst_base_va (R128:R129) once!
    S_SHL_I             R204, R134, 3, CTRL_ALU(6)                  ; lane * 8
    S_IMAD_WIDE_U32_I   R128, R204, 1, R128, CTRL_ALU(1)
    ; R143 = n_base + warp * 8
    S_IMAD_I            R143, R135, 8, R131, CTRL_ALU(6)

    ; 3. Two passes (p = 0, 1): 64 rows x 256 cols per pass
    %assign _p 0
    %rep 2
        %if _p == 0
            S_ISETP_U32_I   CMP_EQ, P0, R136, _p, CTRL_YLD(13)
        %else
            S_ISETP_U32_I   CMP_EQ, P0, R136, _p, CTRL_WAIT_YLD(32, 13)
        %endif

        ; 64x 1-way STS.32 (under PRED_P0)
        %assign _idx 0
        %rep 8
            %assign _r6 ((_idx >> 2) & 1)
            %assign _r5 ((_idx >> 1) & 1)
            %assign _r2 (_idx & 1)
            %assign _r4 0
            %rep 2
                %assign _r3 0
                %rep 2
                    %assign _r1 0
                    %rep 2
                        %assign _reg (((_r6 << 6) | (_r5 << 5) | (_r4 << 4) | (_r3 << 3) | (_r2 << 2) | (_r1 << 1)) / 2)
                        %assign _imm ((_r4 * 32 + _r3 * 4 + _r1 * 2) * 512)
                        %if _idx == 7 && _r4 == 1 && _r3 == 1 && _r1 == 1
                            S_STS (R148 + _idx), _imm, _reg, CTRL_RD(5, 2), PRED_P0
                        %else
                            S_STS (R148 + _idx), _imm, _reg, CTRL_RD(5, 1), PRED_P0
                        %endif
                        %assign _r1 (_r1 + 1)
                    %endrep
                    %assign _r3 (_r3 + 1)
                %endrep
                %assign _r4 (_r4 + 1)
            %endrep
            %assign _idx (_idx + 1)
        %endrep

        S_BAR_SYNC      CTRL_WAIT(32, 6)

        ; 16x 1-way LDS.64 (8 rows x 2 halves of 128 FP16 = 256 B) into R160..R191
        %assign _dr2 0
        %rep 4
            ; even row dr = _dr2*2 (R156)
            %assign _re (160 + _dr2 * 8)
            %assign _ro (160 + _dr2 * 8 + 4)
            %if _dr2 < 2
                %assign _lbar 0
            %else
                %assign _lbar 1
            %endif
            S_LDS_64    (_re + 0), R156, (_dr2 * 1024 + 0),   CTRL_WR(_lbar, 1)
            S_LDS_64    (_re + 2), R156, (_dr2 * 1024 + 256), CTRL_WR(_lbar, 1)
            S_LDS_64    (_ro + 0), R157, (_dr2 * 1024 + 0),   CTRL_WR(_lbar, 1)
            %if _dr2 == 3
                S_LDS_64 (_ro + 2), R157, (_dr2 * 1024 + 256), CTRL_WR(_lbar, 2)
            %else
                S_LDS_64 (_ro + 2), R157, (_dr2 * 1024 + 256), CTRL_WR(_lbar, 1)
            %endif
            %assign _dr2 (_dr2 + 1)
        %endrep

        ; Wait LDS bars 0+1; sync before Pass 1 overwrites SMEM!
        %if _p == 0
            S_BAR_SYNC  CTRL_WAIT(3, 6)
        %else
            S_NOP       CTRL_WAIT(3, 1)
        %endif

        ; Store 8 rows in 2 groups of 4 rows (coalesced STG.E.EF.64.SYS)
        %assign _grp 0
        %rep 2
            %assign _dr0 (_grp * 4)
            %assign _rb  (160 + _grp * 16)
            S_IADD3_I   R200, R143, (_p * 64 + _dr0 + 0), RZ, CTRL_ALU(1)
            S_IADD3_I   R201, R143, (_p * 64 + _dr0 + 1), RZ, CTRL_ALU(1)
            S_IADD3_I   R202, R143, (_p * 64 + _dr0 + 2), RZ, CTRL_ALU(1)
            S_IADD3_I   R203, R143, (_p * 64 + _dr0 + 3), RZ, CTRL_ALU(6)

            %if _grp == 1
                S_ISETP_U32_R CMP_LT, P0, R200, R132, CTRL_WAIT(32, 1)
            %else
                S_ISETP_U32_R CMP_LT, P0, R200, R132, CTRL_ALU(1)
            %endif
            S_ISETP_U32_R CMP_LT, P1, R201, R132, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P2, R202, R132, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P3, R203, R132, CTRL_ALU(1)

            S_IMAD_WIDE_U32_R R192, R200, R130, R128, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R194, R201, R130, R128, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R196, R202, R130, R128, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R198, R203, R130, R128, CTRL_ALU(6)

            S_STG_E_64    R192, 0,   (_rb + 0),  CTRL_RD(5, 1), PRED_P0
            S_STG_E_64    R192, 256, (_rb + 2),  CTRL_RD(5, 1), PRED_P0
            S_STG_E_64    R194, 0,   (_rb + 4),  CTRL_RD(5, 1), PRED_P1
            S_STG_E_64    R194, 256, (_rb + 6),  CTRL_RD(5, 1), PRED_P1
            S_STG_E_64    R196, 0,   (_rb + 8),  CTRL_RD(5, 1), PRED_P2
            S_STG_E_64    R196, 256, (_rb + 10), CTRL_RD(5, 1), PRED_P2
            S_STG_E_64    R198, 0,   (_rb + 12), CTRL_RD(5, 1), PRED_P3
            S_STG_E_64    R198, 256, (_rb + 14), CTRL_RD(5, 2), PRED_P3
            %assign _grp (_grp + 1)
        %endrep

        %assign _p (_p + 1)
    %endrep
%endmacro

; ============================================================================
; Epilogue 3: 1-Way Dual-GEMM 128x128 In-Register SwiGLU -> FP16 (1 SINGLE PASS!)
;   R[g] (g=0..63) = gate[n,m], R[g+64] = EXACT matching up[n,m]!
;   Inputs (preserves R210..R231):
;     R128:R129 = out_f16_va + bm*128*2
;     R130      = ldY_eff * 2 (bytes)
;     R131      = bn * 128
;     R132      = B
;     R133      = tid (0..255)
; ============================================================================
%macro TB_EPILOGUE_DUAL_SWIGLU_FP16 0
    ; 1. Compute 64x SiLU(R[g])*R[g+64] -> 32 packed half2 regs in R160..R191!
    %assign _g 0
    %rep 16
        TB_SWIGLU_PACK4_F16 (_g+0), (_g+1), (_g+2), (_g+3), \
                            (_g+64), (_g+65), (_g+66), (_g+67), \
                            R144, R145, R146, R147, \
                            (160 + _g/2 + 0), (160 + _g/2 + 1)
        %assign _g (_g + 4)
    %endrep

    ; 2. Compute 4 STS.32 base addresses (R148..R151) & 4 LDS.64 bases (R152..R155)
    S_SHF_R_U32_I       R135, R133, 5, CTRL_ALU(1)                  ; warp (0..7)
    S_LOP3_I            R134, R133, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_SHF_R_U32_I       R136, R135, 2, CTRL_ALU(1)                  ; warp_n (0..1)
    S_LOP3_I            R137, R135, 3, LOP3_AND, CTRL_ALU(1)        ; warp_m (0..3)

    S_LOP3_I            R140, R134, 1, LOP3_AND, CTRL_ALU(1)        ; l0
    S_SHF_R_U32_I       R141, R134, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R142, R134, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R143, R134, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R144, R134, 4, CTRL_ALU(6)
    S_LOP3_I            R141, R141, 1, LOP3_AND, CTRL_ALU(1)        ; l1
    S_LOP3_I            R142, R142, 1, LOP3_AND, CTRL_ALU(1)        ; l2
    S_LOP3_I            R143, R143, 1, LOP3_AND, CTRL_ALU(1)        ; l3
    S_LOP3_I            R144, R144, 1, LOP3_AND, CTRL_ALU(6)        ; l4

    ; row_p_base (R145) = warp_n*64 + l0 + l2*8 + l4*16
    S_IMAD_I            R145, R136, 64, R140, CTRL_ALU(1)
    ; sw_c8 (R146) = l0 | (l2 << 2) | (l4 << 3)
    S_IMAD_I            R146, R142, 4, R140, CTRL_ALU(1)
    ; c8_0 (R147) = warp_m * 8 + l3 * 2
    S_IMAD_I            R147, R137, 8, RZ, CTRL_ALU(6)
    S_IMAD_I            R145, R142, 8, R145, CTRL_ALU(1)
    S_IMAD_I            R146, R144, 8, R146, CTRL_ALU(1)
    S_IMAD_I            R147, R143, 2, R147, CTRL_ALU(6)
    S_IMAD_I            R145, R144, 16, R145, CTRL_ALU(6)

    ; row_p_off (R145) = row_p_base * 256 + l1 * 4
    S_SHL_I             R145, R145, 8, CTRL_ALU(1)
    S_SHL_I             R141, R141, 2, CTRL_ALU(6)
    S_IADD3_R           R145, R145, R141, RZ, CTRL_ALU(6)

    ; 4 STS.32 bases R148..R151 for idx = (r5<<1)|r2 -> c8_delta = r2*4 + r5
    %assign _idx 0
    %rep 4
        %assign _d ((_idx & 1) * 4 + ((_idx >> 1) & 1))
        S_IADD3_I       R200, R147, _d, RZ, CTRL_ALU(6)
        S_LOP3_R        R200, R200, R146, LOP3_XOR, CTRL_ALU(6)
        S_IMAD_I        (R148 + _idx), R200, 8, R145, CTRL_ALU(1)
        %assign _idx (_idx + 1)
    %endrep

    ; 4 LDS.64 bases R152..R155 for (hi8 in 0..1, par in 0..1)
    ; sw(hi8, par) = par | (((warp*2 + hi8) & 3) << 2)
    ; row_start(hi8, par) = warp*16 + hi8*8 + par
    S_SHL_I             R200, R135, 1, CTRL_ALU(6)                  ; warp * 2
    S_LOP3_I            R201, R200, 3, LOP3_AND, CTRL_ALU(1)        ; (warp*2) & 3
    S_IADD3_I           R202, R200, 1, RZ, CTRL_ALU(6)              ; warp*2 + 1
    S_SHL_I             R201, R201, 2, CTRL_ALU(1)                  ; sw(0, 0)
    S_LOP3_I            R202, R202, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R202, R202, 2, CTRL_ALU(6)                  ; sw(1, 0)

    S_LOP3_R            R203, R134, R201, LOP3_XOR, CTRL_ALU(1)     ; l ^ sw(0,0)
    S_LOP3_I            R204, R201, 1, LOP3_OR, CTRL_ALU(1)         ; sw(0,1)
    S_LOP3_R            R205, R134, R202, LOP3_XOR, CTRL_ALU(1)     ; l ^ sw(1,0)
    S_LOP3_I            R206, R202, 1, LOP3_OR, CTRL_ALU(6)         ; sw(1,1)
    S_LOP3_R            R204, R134, R204, LOP3_XOR, CTRL_ALU(1)     ; l ^ sw(0,1)
    S_LOP3_R            R206, R134, R206, LOP3_XOR, CTRL_ALU(1)     ; l ^ sw(1,1)

    S_SHL_I             R207, R135, 12, CTRL_ALU(6)                 ; (warp*16)*256
    S_IMAD_I            R152, R203, 8, R207, CTRL_ALU(1)            ; lds(0,0)
    S_IADD3_I           R208, R207, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R153, R204, 8, R208, CTRL_ALU(1)            ; lds(0,1)
    S_IADD3_I           R208, R207, 2048, RZ, CTRL_ALU(6)           ; +8*256
    S_IMAD_I            R154, R205, 8, R208, CTRL_ALU(1)            ; lds(1,0)
    S_IADD3_I           R208, R207, 2304, RZ, CTRL_ALU(6)           ; +9*256
    S_IMAD_I            R155, R206, 8, R208, CTRL_ALU(1)            ; lds(1,1)

    ; 3. 32x 1-way STS.32 of R160..R191 into SMEM [0x0000..0x7FFF]
    %assign _idx 0
    %rep 4
        %assign _r5 ((_idx >> 1) & 1)
        %assign _r2 (_idx & 1)
        %assign _r4 0
        %rep 2
            %assign _r3 0
            %rep 2
                %assign _r1 0
                %rep 2
                    %assign _reg (160 + (((_r5 << 5) | (_r4 << 4) | (_r3 << 3) | (_r2 << 2) | (_r1 << 1)) / 2))
                    %assign _imm ((_r4 * 32 + _r3 * 4 + _r1 * 2) * 256)
                    %if _idx == 3 && _r4 == 1 && _r3 == 1 && _r1 == 1
                        S_STS (R148 + _idx), _imm, _reg, CTRL_RD(5, 2)
                    %else
                        S_STS (R148 + _idx), _imm, _reg, CTRL_RD(5, 1)
                    %endif
                    %assign _r1 (_r1 + 1)
                %endrep
                %assign _r3 (_r3 + 1)
            %endrep
            %assign _r4 (_r4 + 1)
        %endrep
        %assign _idx (_idx + 1)
    %endrep

    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; 4. 16x 1-way LDS.64 (16 rows per warp, full 128-col row per warp!) into R160..R191
    %assign _hi8 0
    %rep 2
        %assign _dr2 0
        %rep 4
            %assign _re (160 + (_hi8 * 8 + _dr2 * 2) * 2)
            %assign _ro (_re + 2)
            S_LDS_64    _re, (R152 + _hi8 * 2 + 0), (_dr2 * 512), CTRL_WR(_hi8, 1)
            %if _hi8 == 1 && _dr2 == 3
                S_LDS_64 _ro, (R152 + _hi8 * 2 + 1), (_dr2 * 512), CTRL_WR(_hi8, 2)
            %else
                S_LDS_64 _ro, (R152 + _hi8 * 2 + 1), (_dr2 * 512), CTRL_WR(_hi8, 1)
            %endif
            %assign _dr2 (_dr2 + 1)
        %endrep
        %assign _hi8 (_hi8 + 1)
    %endrep

    ; Add lane*8 byte offset into dst_base_va (R128:R129) & R143 = n_base + warp*16
    S_SHL_I             R204, R134, 3, CTRL_ALU(1)                  ; lane * 8
    S_IMAD_I            R143, R135, 16, R131, CTRL_ALU(6)           ; n_base + warp*16
    S_IMAD_WIDE_U32_I   R128, R204, 1, R128, CTRL_ALU(6)

    ; 5. 4 groups of 4 rows -> 16x coalesced STG.E.EF.64.SYS
    %assign _grp 0
    %rep 4
        %assign _dr0 (_grp * 4)
        %assign _rb  (160 + _grp * 8)
        S_IADD3_I       R200, R143, (_dr0 + 0), RZ, CTRL_ALU(1)
        S_IADD3_I       R201, R143, (_dr0 + 1), RZ, CTRL_ALU(1)
        S_IADD3_I       R202, R143, (_dr0 + 2), RZ, CTRL_ALU(1)
        S_IADD3_I       R203, R143, (_dr0 + 3), RZ, CTRL_ALU(6)

        %if _grp == 0
            S_ISETP_U32_R   CMP_LT, P0, R200, R132, CTRL_WAIT(1, 1)
        %elif _grp == 2
            S_ISETP_U32_R   CMP_LT, P0, R200, R132, CTRL_WAIT(34, 1)
        %else
            S_ISETP_U32_R   CMP_LT, P0, R200, R132, CTRL_WAIT(32, 1)
        %endif
        S_ISETP_U32_R   CMP_LT, P1, R201, R132, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P2, R202, R132, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P3, R203, R132, CTRL_ALU(1)

        S_IMAD_WIDE_U32_R R192, R200, R130, R128, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R194, R201, R130, R128, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R196, R202, R130, R128, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R198, R203, R130, R128, CTRL_ALU(6)

        S_STG_E_EF_64   R192, 0, (_rb + 0), CTRL_RD(5, 1), PRED_P0
        S_STG_E_EF_64   R194, 0, (_rb + 2), CTRL_RD(5, 1), PRED_P1
        S_STG_E_EF_64   R196, 0, (_rb + 4), CTRL_RD(5, 1), PRED_P2
        S_STG_E_EF_64   R198, 0, (_rb + 6), CTRL_RD(5, 2), PRED_P3
        %assign _grp (_grp + 1)
    %endrep
%endmacro

; ============================================================================
; KERNEL 1: k_gemm_f16_128x256_8w_sm70
;   Phase B1 Data-Parallel 8-Warp 128x256 Pure-FP16 GEMM
;   Targets: ffn_down, gdn_qkv, gdn_out, att_o (M % 256 == 0, K % 32 == 0)
;   Drop-in identical cbuf0 ABI to k_gemm_f16_128x128_4w_sm70 (supports
;   out_flag == 0 FP32, 1 FP32 residual add, 2 FP16 Q7b output!).
;   grid = (ceil(B/128), M/256, 1) [swizzle_xy=1], block=256, regs=255, smem=0xC400
; ============================================================================
align 256
k_gemm_f16_128x256_8w_sm70:
    S_S2R               R232, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R225, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R226, SR_CTAID_Y, CTRL_WR(2, 1)

    ; Zero all 128 FP32 accumulators while S2R/LDG complete
    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, TB_F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_C0            R244, 0x178, CTRL_ALU(1)                    ; state_va (even 2-reg pair!)
    S_MOV_C0            R245, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R246, 0x184, CTRL_ALU(1)                    ; K (preserved across PRECOMP!)
    S_MOV_C0            R247, 0x188, CTRL_ALU(1)                    ; W_row_stride (= K*2)
    S_MOV_C0            R248, 0x194, CTRL_ALU(6)                    ; swizzle_xy
    S_LDG_E             R220, R244, 16, CTRL_WR(4, 1)               ; batch_B (bar 4)
    S_MOV_I             R210, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R248, 0, CTRL_YLD(13)

    ; Apply swizzle_xy: bm -> R225, bn -> R226 (wait tid+ctaid_x+ctaid_y = mask 7)
    S_MOV_R             R248, R225, CTRL_WAIT(7, 6)
    S_SEL_R             R225, R226, R248, P2, CTRL_ALU(1)           ; bm
    S_SEL_R             R226, R248, R226, P2, CTRL_ALU(6)           ; bn

    ; Precompute SMEM STS/LDS offsets & (row_g=R218, k_chunk=R219) [clobbers R233..R243]
    TB_PRECOMP_SMEM_OFFS 0

    S_MOV_R             R204, R214, CTRL_ALU(1)                     ; R_sts_A
    S_MOV_R             R205, R215, CTRL_ALU(1)                     ; R_sts_B
    S_MOV_R             R206, R216, CTRL_ALU(1)                     ; R_lds_A
    S_MOV_R             R207, R217, CTRL_ALU(1)                     ; R_lds_B
    S_MOV_I             R208, TB_STAGE_STRIDE, CTRL_ALU(1)          ; R_stg_sts = +0x6100
    S_MOV_I             R209, TB_STAGE_STRIDE, CTRL_ALU(1)          ; R_stg_lds = +0x6100

    ; Row indices & bounds predicates P0 (n0<B), P1 (n1<B), P6 ((bn+1)*128<=B)
    S_IMAD_I            R233, R226, 128, R218, CTRL_ALU(1)          ; n0
    S_IMAD_I            R234, R225, 256, R218, CTRL_ALU(1)          ; m0
    S_IADD3_I           R238, R226, 1, RZ, CTRL_ALU(6)
    S_IADD3_I           R239, R233, 64, RZ, CTRL_ALU(1)             ; n1 = n0 + 64
    S_SHL_I             R238, R238, 7, CTRL_ALU(6)                  ; (bn+1)*128

    S_ISETP_U32_R       CMP_LT, P0, R233, R220, CTRL_WAIT(16, 1)    ; wait B (bar 4)
    S_ISETP_U32_R       CMP_LT, P1, R239, R220, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R238, R220, CTRL_ALU(1)

    ; 6 persistent 64-bit global pointers (R192..R203)
    S_SHL_I             R240, R219, 4, CTRL_ALU(6)                  ; k_chunk * 16 bytes
    S_MOV_C0            R192, 0x170, CTRL_ALU(1)                    ; X_va
    S_MOV_C0            R193, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R194, R239, R247, R192, CTRL_ALU(1)         ; X_va + n1*stride
    S_IMAD_WIDE_U32_R   R192, R233, R247, R192, CTRL_ALU(6)         ; X_va + n0*stride
    S_IMAD_WIDE_U32_I   R194, R240, 1, R194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R192, R240, 1, R192, CTRL_ALU(1)

    S_IADD3_I           R241, R234, 64,  RZ, CTRL_ALU(1)            ; m1
    S_IADD3_I           R242, R234, 128, RZ, CTRL_ALU(1)            ; m2
    S_IADD3_I           R243, R234, 192, RZ, CTRL_ALU(1)            ; m3
    S_MOV_C0            R196, 0x168, CTRL_ALU(1)                    ; W_va
    S_MOV_C0            R197, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R198, R241, R247, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R200, R242, R247, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R202, R243, R247, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R196, R234, R247, R196, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R198, R240, 1, R198, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R200, R240, 1, R200, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R202, R240, 1, R202, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R196, R240, 1, R196, CTRL_ALU(6)

    ; k_iters (R211) = (K >> 5) - 1, k_ctr (R212) = 0
    S_SHF_R_U32_I       R211, R246, 5, CTRL_ALU(6)
    S_IADD3_I           R211, R211, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R212, 0, CTRL_ALU(6)

    ; ---- Execute 8-Warp 128x256 K-loop ----
    TB_RUN_KLOOP        0x100, dp256

    ; ---- Epilogue Dispatch: FP32 (flag 0/1) vs FP16 (flag 2) ----
    S_S2R               R133, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R128, 0x160, CTRL_ALU(1)                    ; Y_va
    S_MOV_C0            R129, 0x164, CTRL_ALU(1)
    S_MOV_C0            R130, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R134, 0x18c, CTRL_ALU(1)                    ; out_flag (0/1/2)
    S_MOV_C0            R135, 0x190, CTRL_ALU(6)                    ; ldY

    S_ISETP_U32_I       CMP_NE, P4, R135, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R134, 1, CTRL_ALU(1)            ; P5 = residual add
    S_ISETP_U32_I       CMP_EQ, P6, R134, 2, CTRL_YLD(13)           ; P6 = FP16 output
    S_SEL_R             R130, R135, R130, P4, CTRL_ALU(1)           ; ldY_eff
    S_SHL_I             R131, R226, 7, CTRL_ALU(1)                  ; n_base = bn * 128
    S_MOV_R             R132, R220, CTRL_WAIT(1, 6)                 ; n_limit = B (wait tid bar 0)

    S_BRA               .dp256_ep_f16, PRED_P6, CTRL_ALU(5)

    ; FP32 epilogue (supports both out_flag==0 and out_flag==1)
    S_SHL_I             R136, R225, 10, CTRL_ALU(1)                 ; bm * 256 * 4
    S_SHL_I             R130, R130, 2, CTRL_ALU(6)                  ; ldY_eff * 4
    S_IMAD_WIDE_U32_I   R128, R136, 1, R128, CTRL_ALU(6)
    TB_EPILOGUE_FP32    0, 1, dp256_f32
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.dp256_ep_f16:
    ; FP16 epilogue (out_flag == 2, Q7b NVLink partial output!)
    S_SHL_I             R136, R225, 9, CTRL_ALU(1)                  ; bm * 256 * 2
    S_SHL_I             R130, R130, 1, CTRL_ALU(6)                  ; ldY_eff * 2
    S_IMAD_WIDE_U32_I   R128, R136, 1, R128, CTRL_ALU(6)
    TB_EPILOGUE_FP16_128x256
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 2: k_gemm_f16_128x256_8w_hsk_sm70
;   Phase B2 Two-Phase Hybrid Stream-K 8-Warp 128x256 Pure-FP16 GEMM
;   Targets: gdn_gate (3072x5120), att_q (6144x5120), att_k/v (512x5120)
;   Phase 1 (DP): M_dp = floor(M_tiles / P_m) * P_m full-K tiles -> direct Y
;   Phase 2 (SK): M_rem = M_tiles % P_m remainder tiles split across P_m CTAs
;                 (seg_k_start==0 -> direct Y; seg_k_start>0 -> SK_PART[ctaid])
;   grid = (80, 1, 1), block = 256, regs = 255, smem = 0xC400
; ============================================================================
align 256
k_gemm_f16_128x256_8w_hsk_sm70:
    S_S2R               R232, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R221, SR_CTAID_X, CTRL_WR(1, 1)             ; ctaid (0..79)
    S_MOV_C0            R244, 0x178, CTRL_ALU(1)                    ; state_va (even 2-reg pair!)
    S_MOV_C0            R245, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R246, 0x180, CTRL_ALU(1)                    ; M (preserved across PRECOMP!)
    S_MOV_C0            R247, 0x184, CTRL_ALU(6)                    ; K (preserved across PRECOMP!)
    S_LDG_E             R220, R244, 16, CTRL_WR(4, 2)               ; B (bar 4)
    S_MOV_I             R210, 1, CTRL_ALU(1)

    ; Precompute immutable Stage-0 SMEM offsets (R214..R219) once [clobbers R233..R243]
    S_NOP               CTRL_WAIT(3, 1)                             ; wait tid + ctaid
    TB_PRECOMP_SMEM_OFFS 0

    ; Compute N_tiles = ceil(B/128), P_m = 80 // N_tiles, sk_id = ctaid // N_tiles, bn = ctaid % N_tiles
    S_SHF_R_U32_I       R231, R246, 8, CTRL_WAIT(16, 1)             ; M_tiles = M >> 8 (wait B!)
    S_SHF_R_U32_I       R230, R247, 5, CTRL_ALU(1)                  ; K_tiles = K >> 5
    S_IADD3_I           R233, R220, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R233, R233, 7, CTRL_ALU(6)                  ; N_tiles (>= 1)

    TB_RCP_U32          R234, R233                                  ; 1.0f / N_tiles
    S_MOV_I             R235, 80, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R236, R235, R233, R234, R237, R238          ; P_m = 80 // N_tiles
    S_IMAD_R            R239, R236, R233, RZ, CTRL_ALU(6)           ; active_ctas = P_m * N_tiles
    S_ISETP_U32_R       CMP_GE, P0, R221, R239, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_EXACT_DIV_U32    R240, R221, R233, R234, R237, R238          ; sk_id = ctaid // N_tiles
    S_IMAD_R            R241, R240, R233, RZ, CTRL_ALU(6)
    S_ISUB_R            R241, R221, R241, CTRL_ALU(6)               ; bn = ctaid - sk_id * N_tiles
    S_IMAD_I            R220, R241, 65536, R220, CTRL_ALU(1)        ; R220 = B | (bn << 16)

    ; M_dp = (M_tiles // P_m) * P_m, M_rem = M_tiles - M_dp
    TB_RCP_U32          R234, R236                                  ; 1.0f / P_m
    TB_EXACT_DIV_U32    R242, R231, R236, R234, R237, R238          ; M_tiles // P_m
    S_IMAD_R            R229, R242, R236, RZ, CTRL_ALU(6)           ; R229 = M_dp
    S_ISUB_R            R243, R231, R229, CTRL_ALU(6)               ; M_rem

    ; Phase 2 SK iteration range [iter_cur=R222, iter_end=R223)
    ; T_sk = M_rem * K_tiles, q = T_sk // P_m, rem = T_sk % P_m
    S_IMAD_R            R244, R243, R230, RZ, CTRL_ALU(6)           ; T_sk
    TB_EXACT_DIV_U32    R245, R244, R236, R234, R237, R238          ; q
    S_IMAD_R            R246, R245, R236, RZ, CTRL_ALU(6)
    S_ISUB_R            R246, R244, R246, CTRL_ALU(6)               ; rem

    S_IMIN_U32_R        R247, R240, R246, CTRL_ALU(1)               ; min(sk_id, rem)
    S_IADD3_I           R248, R240, 1, RZ, CTRL_ALU(6)              ; sk_id + 1
    S_IMIN_U32_R        R249, R248, R246, CTRL_ALU(6)               ; min(sk_id + 1, rem)
    S_IMAD_R            R222, R240, R245, R247, CTRL_ALU(1)         ; iter_cur
    S_IMAD_R            R223, R248, R245, R249, CTRL_ALU(1)         ; iter_end

    ; Phase 1 DP state: R227 = dp_bm = sk_id, R226 = P_m (step!), R228 = 0 (DP phase)
    S_MOV_R             R227, R240, CTRL_ALU(1)                     ; dp_bm = sk_id
    S_MOV_R             R226, R236, CTRL_ALU(1)                     ; P_m
    S_MOV_I             R228, 0, CTRL_ALU(6)                        ; is_sk = 0

    ; ==================== Two-Phase Outer Work Loop ====================
.hsk_work_lp:
    S_ISETP_U32_I       CMP_NE, P0, R228, 0, CTRL_YLD(13)
    S_BRA               .hsk_phase2, PRED_P0, CTRL_ALU(5)

    ; --- Phase 1 (DP): full K tile bm = R227 while dp_bm < M_dp ---
    S_ISETP_U32_R       CMP_LT, P0, R227, R229, CTRL_YLD(13)
    S_BRA               .hsk_enter_p2, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R225, R227, CTRL_ALU(1)                     ; bm = dp_bm
    S_IADD3_R           R227, R227, R226, RZ, CTRL_ALU(1)           ; dp_bm += P_m
    S_MOV_I             R245, 0, CTRL_ALU(1)                        ; seg_k_start = 0
    S_IADD3_I           R211, R230, -1, RZ, CTRL_ALU(1)             ; k_iters = K_tiles - 1
    S_BRA               .hsk_run_seg, PRED_PT, CTRL_ALU(5)

.hsk_enter_p2:
    S_MOV_I             R228, 1, CTRL_ALU(6)                        ; switch to SK Phase 2

.hsk_phase2:
    S_ISETP_U32_R       CMP_GE, P0, R222, R223, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; bm_rel = iter_cur // K_tiles, seg_k_start = iter_cur - bm_rel * K_tiles
    TB_RCP_U32          R234, R230                                  ; 1.0f / K_tiles
    TB_EXACT_DIV_U32    R242, R222, R230, R234, R237, R238          ; bm_rel
    S_IMAD_R            R243, R242, R230, RZ, CTRL_ALU(6)           ; tile_start
    S_ISUB_R            R245, R222, R243, CTRL_ALU(1)               ; seg_k_start
    S_IADD3_R           R244, R243, R230, RZ, CTRL_ALU(6)           ; tile_end
    S_IMIN_U32_R        R224, R223, R244, CTRL_ALU(6)               ; seg_end = min(iter_end, tile_end)
    S_ISUB_R            R211, R224, R222, CTRL_ALU(6)               ; k_steps
    S_IADD3_I           R211, R211, -1, RZ, CTRL_ALU(1)             ; k_iters = k_steps - 1
    S_IADD3_R           R225, R229, R242, RZ, CTRL_ALU(1)           ; bm = M_dp + bm_rel
    S_MOV_R             R222, R224, CTRL_ALU(1)                     ; iter_cur = seg_end

.hsk_run_seg:
    ; Pack seg_k_start (R245) into R221 upper 16 bits (keep ctaid in low 16 bits)
    S_LOP3_I            R221, R221, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R221, R245, 65536, R221, CTRL_ALU(1)

    ; Zero accumulators R0..R127
    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, TB_F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    ; Reset SMEM pointers to Stage 0
    S_MOV_R             R204, R214, CTRL_ALU(1)
    S_MOV_R             R205, R215, CTRL_ALU(1)
    S_MOV_R             R206, R216, CTRL_ALU(1)
    S_MOV_R             R207, R217, CTRL_ALU(1)
    S_MOV_I             R208, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R209, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R212, 0, CTRL_ALU(1)

    ; Unpack B (R233), bn (R234); compute 6 global pointers R192..R203
    S_LOP3_I            R233, R220, 0xffff, LOP3_AND, CTRL_ALU(1)   ; B
    S_SHF_R_U32_I       R234, R220, 16, CTRL_ALU(1)                 ; bn
    S_MOV_C0            R236, 0x188, CTRL_ALU(6)                    ; W_row_stride

    S_IMAD_I            R237, R234, 128, R218, CTRL_ALU(1)          ; n0
    S_IMAD_I            R238, R225, 256, R218, CTRL_ALU(1)          ; m0
    S_IADD3_I           R239, R234, 1, RZ, CTRL_ALU(6)
    S_IADD3_I           R240, R237, 64, RZ, CTRL_ALU(1)             ; n1
    S_SHL_I             R239, R239, 7, CTRL_ALU(6)                  ; (bn+1)*128

    S_ISETP_U32_R       CMP_LT, P0, R237, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R240, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R239, R233, CTRL_ALU(1)

    ; k_byte_off (R241) = seg_k_start * 64 + k_chunk * 16
    S_SHL_I             R241, R245, 6, CTRL_ALU(1)
    S_SHL_I             R242, R219, 4, CTRL_ALU(6)
    S_IADD3_R           R241, R241, R242, RZ, CTRL_ALU(6)

    S_MOV_C0            R192, 0x170, CTRL_ALU(1)                    ; X_va
    S_MOV_C0            R193, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R194, R240, R236, R192, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R192, R237, R236, R192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R194, R241, 1, R194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R192, R241, 1, R192, CTRL_ALU(1)

    S_IADD3_I           R242, R238, 64,  RZ, CTRL_ALU(1)
    S_IADD3_I           R243, R238, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R244, R238, 192, RZ, CTRL_ALU(1)
    S_MOV_C0            R196, 0x168, CTRL_ALU(1)                    ; W_va
    S_MOV_C0            R197, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R198, R242, R236, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R200, R243, R236, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R202, R244, R236, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R196, R238, R236, R196, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R198, R241, 1, R198, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R200, R241, 1, R200, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R202, R241, 1, R202, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R196, R241, 1, R196, CTRL_ALU(6)

    ; ---- Execute 8-Warp 128x256 K-loop ----
    TB_RUN_KLOOP        0x100, hsk256

    ; ---- Segment Epilogue: Direct Y (seg_k_start==0) vs SK_PART[ctaid] (seg_k_start!=0) ----
    S_S2R               R133, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R128, 0x160, CTRL_ALU(1)                    ; Y_va
    S_MOV_C0            R129, 0x164, CTRL_ALU(1)
    S_MOV_C0            R136, 0x198, CTRL_ALU(1)                    ; sk_va
    S_MOV_C0            R137, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R130, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R138, 0x190, CTRL_ALU(1)                    ; ldY

    S_SHF_R_U32_I       R139, R221, 16, CTRL_ALU(1)                 ; seg_k_start
    S_LOP3_I            R140, R221, 0xffff, LOP3_AND, CTRL_ALU(1)   ; ctaid
    S_SHF_R_U32_I       R141, R220, 16, CTRL_ALU(1)                 ; bn
    S_LOP3_I            R132, R220, 0xffff, LOP3_AND, CTRL_ALU(6)   ; B

    S_ISETP_U32_I       CMP_NE, P4, R138, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R139, 0, CTRL_YLD(13)           ; P1 = partial!
    S_SEL_R             R130, R138, R130, P4, CTRL_ALU(6)           ; ldY_eff
    S_SHL_I             R130, R130, 2, CTRL_ALU(1)                  ; ldY_eff * 4

    ; Direct Y tile base: Y_va + bm*256*4
    S_SHL_I             R142, R225, 10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R142, 1, R128, CTRL_ALU(1)
    S_SHL_I             R131, R141, 7, CTRL_ALU(1)                  ; bn * 128

    ; Partial SK_PART[ctaid] base: sk_va + ctaid * 131072 (128 KB)
    S_IMAD_WIDE_U32_I   R136, R140, 131072, R136, CTRL_ALU(6)
    S_ISUB_R            R143, R132, R131, CTRL_ALU(1)               ; B - bn*128
    S_MOV_I             R144, 1024, CTRL_ALU(6)                     ; partial row stride = 256*4

    S_SEL_R             R128, R136, R128, P1, CTRL_ALU(1)
    S_SEL_R             R129, R137, R129, P1, CTRL_ALU(1)
    S_SEL_R             R130, R144, R130, P1, CTRL_ALU(1)
    S_SEL_R             R131, RZ,   R131, P1, CTRL_ALU(1)
    S_SEL_R             R132, R143, R132, P1, CTRL_WAIT(1, 6)       ; wait tid (bar 0)

    TB_EPILOGUE_FP32    0, 0, hsk256_ep
    ; Wait final STG bar 5 & sync CTA before next segment reuses SMEM!
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .hsk_work_lp, PRED_PT, CTRL_ALU(5)

    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 3: k_streamk_fixup_128x256_sm70
;   Deterministic Coalesced Fixup for k_gemm_f16_128x256_8w_hsk_sm70
;   grid = (M / 32, ceil(B / 128), 1), block = 256, regs = 64, smem = 0x400
;   ctaid_x = bm*8 + half*4 + sub (bm=>>3, half=(>>2)&1, sub=&3)
;   c0[0x160] u64 Y_va, c0[0x168] u64 sk_va, c0[0x170] u64 state_va,
;   c0[0x178] u32 M,    c0[0x17c] u32 ldY,   c0[0x180] u32 K
; ============================================================================
align 256
k_streamk_fixup_128x256_sm70:
    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R33, SR_CTAID_X, CTRL_WR(1, 1)              ; bm*8 + half*4 + sub
    S_S2R               R34, SR_CTAID_Y, CTRL_WR(2, 1)              ; bn
    S_MOV_C0            R36, 0x170, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R37, 0x174, CTRL_ALU(1)
    S_MOV_C0            R38, 0x178, CTRL_ALU(1)                     ; M
    S_MOV_C0            R39, 0x17c, CTRL_ALU(1)                     ; ldY
    S_MOV_C0            R52, 0x180, CTRL_ALU(6)                     ; K
    S_LDG_E             R48, R36, 16, CTRL_WR(3, 2)                 ; B (bar 3)

    S_SHF_R_U32_I       R40, R33, 3, CTRL_WAIT(15, 1)               ; bm (wait tid+ctaid+B)
    S_SHF_R_U32_I       R53, R33, 2, CTRL_ALU(1)
    S_LOP3_I            R41, R33, 3, LOP3_AND, CTRL_ALU(6)          ; sub (0..3)
    S_LOP3_I            R53, R53, 1, LOP3_AND, CTRL_ALU(1)          ; half (0..1)

    ; Early exit 1: bn*128 + sub*32 >= B
    S_SHL_I             R42, R34, 7, CTRL_ALU(1)                    ; bn * 128
    S_SHL_I             R43, R41, 5, CTRL_ALU(6)                    ; sub * 32
    S_IADD3_R           R44, R42, R43, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R44, R48, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Compute N_tiles (R49), P_m (R50), M_dp (R51), M_rem (R45), K_tiles (R52)
    S_SHF_R_U32_I       R44, R38, 8, CTRL_ALU(1)                    ; M_tiles = M >> 8
    S_SHF_R_U32_I       R52, R52, 5, CTRL_ALU(1)                    ; K_tiles = K >> 5
    S_IADD3_I           R49, R48, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R49, R49, 7, CTRL_ALU(6)                    ; N_tiles

    TB_RCP_U32          R45, R49                                    ; 1.0f / N_tiles
    S_MOV_I             R46, 80, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R50, R46, R49, R45, R36, R37                ; P_m = 80 // N_tiles

    TB_RCP_U32          R45, R50                                    ; 1.0f / P_m
    TB_EXACT_DIV_U32    R46, R44, R50, R45, R36, R37                ; M_tiles // P_m
    S_IMAD_R            R51, R46, R50, RZ, CTRL_ALU(6)              ; M_dp

    ; Early exit 2: DP tile (bm < M_dp) -> no fixup needed!
    S_ISETP_U32_R       CMP_LT, P0, R40, R51, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISUB_R            R46, R44, R51, CTRL_ALU(6)                  ; M_rem
    S_IMAD_R            R46, R46, R52, RZ, CTRL_ALU(6)              ; T_sk = M_rem * K_tiles
    TB_EXACT_DIV_U32    R54, R46, R50, R45, R36, R37                ; q = T_sk // P_m
    S_IMAD_R            R55, R54, R50, RZ, CTRL_ALU(6)
    S_ISUB_R            R55, R46, R55, CTRL_ALU(6)                  ; rem = T_sk % P_m
    S_IADD3_I           R56, R54, 1, RZ, CTRL_ALU(6)                ; q1 = q + 1
    S_IMAD_R            R57, R55, R56, RZ, CTRL_ALU(6)              ; cut = rem * (q + 1)

    ; pos_first (R44) = (bm - M_dp) * K_tiles, pos_last (R46) = pos_first + K_tiles - 1
    S_ISUB_R            R44, R40, R51, CTRL_ALU(6)                  ; bm_rel
    S_IMAD_R            R44, R44, R52, RZ, CTRL_ALU(6)              ; pos_first
    S_IADD3_R           R46, R44, R52, RZ, CTRL_ALU(6)
    S_IADD3_I           R46, R46, -1, RZ, CTRL_ALU(6)               ; pos_last

    ; sk_first (R47) = find_sk(pos_first)
    S_ISETP_U32_R       CMP_LT, P0, R44, R57, CTRL_YLD(13)
    S_BRA               .fx256_f_hi, PRED_NP0, CTRL_ALU(5)
    TB_RCP_U32          R45, R56
    TB_EXACT_DIV_U32    R47, R44, R56, R45, R36, R37
    S_BRA               .fx256_f_ok, PRED_PT, CTRL_ALU(5)
.fx256_f_hi:
    S_ISUB_R            R44, R44, R57, CTRL_ALU(6)
    TB_RCP_U32          R45, R54
    TB_EXACT_DIV_U32    R47, R44, R54, R45, R36, R37
    S_IADD3_R           R47, R47, R55, RZ, CTRL_ALU(6)
.fx256_f_ok:

    ; sk_last (R33) = find_sk(pos_last)
    S_ISETP_U32_R       CMP_LT, P0, R46, R57, CTRL_YLD(13)
    S_BRA               .fx256_l_hi, PRED_NP0, CTRL_ALU(5)
    TB_RCP_U32          R45, R56
    TB_EXACT_DIV_U32    R33, R46, R56, R45, R36, R37
    S_BRA               .fx256_l_ok, PRED_PT, CTRL_ALU(5)
.fx256_l_hi:
    S_ISUB_R            R46, R46, R57, CTRL_ALU(6)
    TB_RCP_U32          R45, R54
    TB_EXACT_DIV_U32    R33, R46, R54, R45, R36, R37
    S_IADD3_R           R33, R33, R55, RZ, CTRL_ALU(6)
.fx256_l_ok:

    ; Early exit 3: unsplit tile (sk_first >= sk_last)
    S_ISETP_U32_R       CMP_GE, P0, R47, R33, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Row/col addressing: warp(0..7) -> 4 rows, lane(0..31) -> float4 in half(0..1)
    S_SHF_R_U32_I       R44, R32, 5, CTRL_ALU(1)                    ; warp
    S_LOP3_I            R45, R32, 31, LOP3_AND, CTRL_ALU(6)         ; lane
    S_IMAD_I            R41, R44, 4, R43, CTRL_ALU(6)               ; n_loc0 = sub*32 + warp*4
    S_IADD3_R           R42, R42, R41, RZ, CTRL_ALU(6)              ; n_glob0 = bn*128 + n_loc0
    S_IADD3_I           R43, R42, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R44, R42, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R46, R42, 3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R42, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R43, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R44, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R46, R48, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R39, 0, CTRL_YLD(13)
    S_SEL_R             R38, R39, R38, P4, CTRL_ALU(6)              ; ldY_eff
    S_SHL_I             R39, R38, 2, CTRL_ALU(1)                    ; Y_stride_bytes = ldY_eff * 4

    ; half_lane_bytes (R36) = half*512 + lane*16
    S_SHL_I             R36, R45, 4, CTRL_ALU(1)                    ; lane * 16
    S_SHL_I             R53, R53, 9, CTRL_ALU(6)                    ; half * 512
    S_IADD3_R           R36, R36, R53, RZ, CTRL_ALU(1)              ; half*512 + lane*16
    S_SHL_I             R46, R40, 10, CTRL_ALU(6)                   ; bm * 1024 (bm*256*4)
    S_IADD3_R           R46, R46, R36, RZ, CTRL_ALU(1)              ; Y col_bytes
    S_IMAD_I            R36, R41, 1024, R36, CTRL_ALU(6)            ; sk_tile_off = n_loc0*1024 + half*512 + lane*16

    S_MOV_R             R43, R33, CTRL_ALU(1)                       ; R43 = sk_last
    S_IADD3_I           R44, R47, 1, RZ, CTRL_ALU(1)                ; R44 = sk_cur = sk_first + 1
    S_MOV_R             R45, R49, CTRL_ALU(1)                       ; R45 = N_tiles (step = N_tiles * 131072B)
    S_MOV_R             R47, R39, CTRL_ALU(6)                       ; R47 = Y_stride_bytes

    S_IMAD_R            R50, R44, R49, R34, CTRL_ALU(6)             ; c_start = sk_cur * N_tiles + bn

    S_MOV_C0            R40, 0x168, CTRL_ALU(1)                     ; sk_va
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R50, 131072, R40, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R36, 1, R40, CTRL_ALU(1)

    S_MOV_C0            R32, 0x160, CTRL_ALU(1)                     ; Y_va
    S_MOV_C0            R33, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R32, R42, R47, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R46, 1, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R47, 1, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R47, 1, R34, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R47, 1, R36, CTRL_ALU(6)

    S_LDG_E_128         R0,  R32, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R4,  R34, 0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R8,  R36, 0, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_128         R12, R38, 0, CTRL_WR(0, 2), PRED_P3
    S_NOP               CTRL_WAIT(1, 1)

.fx256_lp:
    S_LDG_E_128         R16, R40, 0,    CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128         R20, R40, 1024, CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128         R24, R40, 2048, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128         R28, R40, 3072, CTRL_WR(1, 2), PRED_P3
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, R44, R43, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I   R40, R45, 131072, R40, CTRL_ALU(1)

    S_FADD_R            R0,  R0,  R16, CTRL_ALU(1), PRED_P0
    S_FADD_R            R1,  R1,  R17, CTRL_ALU(1), PRED_P0
    S_FADD_R            R2,  R2,  R18, CTRL_ALU(1), PRED_P0
    S_FADD_R            R3,  R3,  R19, CTRL_ALU(1), PRED_P0
    S_FADD_R            R4,  R4,  R20, CTRL_ALU(1), PRED_P1
    S_FADD_R            R5,  R5,  R21, CTRL_ALU(1), PRED_P1
    S_FADD_R            R6,  R6,  R22, CTRL_ALU(1), PRED_P1
    S_FADD_R            R7,  R7,  R23, CTRL_ALU(1), PRED_P1
    S_FADD_R            R8,  R8,  R24, CTRL_ALU(1), PRED_P2
    S_FADD_R            R9,  R9,  R25, CTRL_ALU(1), PRED_P2
    S_FADD_R            R10, R10, R26, CTRL_ALU(1), PRED_P2
    S_FADD_R            R11, R11, R27, CTRL_ALU(1), PRED_P2
    S_FADD_R            R12, R12, R28, CTRL_ALU(1), PRED_P3
    S_FADD_R            R13, R13, R29, CTRL_ALU(1), PRED_P3
    S_FADD_R            R14, R14, R30, CTRL_ALU(1), PRED_P3
    S_FADD_R            R15, R15, R31, CTRL_ALU(6), PRED_P3
    S_BRA               .fx256_lp, PRED_P4, CTRL_ALU(5)

    S_STG_E_EF_128      R32, 0, R0,  CTRL_RD(5, 1), PRED_P0
    S_STG_E_EF_128      R34, 0, R4,  CTRL_RD(5, 1), PRED_P1
    S_STG_E_EF_128      R36, 0, R8,  CTRL_RD(5, 1), PRED_P2
    S_STG_E_EF_128      R38, 0, R12, CTRL_RD(5, 2), PRED_P3
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 4: k_dual_gemm_f16_128x128_8w_hsk_swiglu_sm70
;   Phase B3-B Fused Dual-GEMM (ffn_gate + ffn_up) + In-Register SwiGLU -> FP16!
;   Loads X (128x32) ONCE, computes BOTH gate (R0..R63) & up (R64..R127)
;   at IDENTICAL (n, m) coordinates!
;     - Phase 1 (DP, 240/272 tiles @ B=512): In-register SiLU(R[g])*R[g+64] ->
;       1-pass 1-way 8B-XOR SMEM -> coalesced FP16 STG.E.EF.64.SYS directly to out_f16!
;     - Phase 2 (SK, 32/272 tiles @ B=512): Writes 128x256 FP32 [gate|up] partials
;       to sk_head_va[(bm-M_dp)*N_tiles+bn] (seg_k_start==0) or sk_part_va[ctaid]
;       (seg_k_start>0) for k_dual_streamk_fixup_swiglu_sm70!
;   grid = (80, 1, 1), block = 256, regs = 255, smem = 0xC400
;   c0[0x160] u64 out_f16_va (MUST NOT alias X_va! e.g. ACT_BUFB_OFF)
;   c0[0x168] u64 W_gate_va  ([M, K] FP16)
;   c0[0x170] u64 X_va       ([B, K] FP16, e.g. ACT_XF16_OFF)
;   c0[0x178] u64 state_va   ([+16] = u32 B)
;   c0[0x180] u32 M          (8704, multiple of 128)
;   c0[0x184] u32 K          (5120, multiple of 32)
;   c0[0x188] u32 W_row_stride (K * 2)
;   c0[0x18c] u32 ldY        (0 -> defaults to M)
;   c0[0x190] u64 W_up_va    ([M, K] FP16)
;   c0[0x198] u64 sk_part_va (ACT_SK_OFF: 80 * 128 KB = 10 MiB)
;   c0[0x1a0] u64 sk_head_va (ACT_BUFA_OFF: < 80 * 128 KB)
; ============================================================================
align 256
k_dual_gemm_f16_128x128_8w_hsk_swiglu_sm70:
    S_S2R               R232, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R221, SR_CTAID_X, CTRL_WR(1, 1)             ; ctaid (0..79)
    S_MOV_C0            R244, 0x178, CTRL_ALU(1)                    ; state_va (even 2-reg pair!)
    S_MOV_C0            R245, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R246, 0x180, CTRL_ALU(1)                    ; M (preserved across PRECOMP!)
    S_MOV_C0            R247, 0x184, CTRL_ALU(6)                    ; K (preserved across PRECOMP!)
    S_LDG_E             R220, R244, 16, CTRL_WR(4, 2)               ; B (bar 4)
    S_MOV_I             R210, 1, CTRL_ALU(1)

    ; Precompute immutable Stage-0 SMEM offsets (is_dual=1 -> B-warp stride 0x100!) [clobbers R233..R243]
    S_NOP               CTRL_WAIT(3, 1)
    TB_PRECOMP_SMEM_OFFS 1

    ; M_tiles = M >> 7 (68 for M=8704), K_tiles = K >> 5 (160 for K=5120)
    S_SHF_R_U32_I       R231, R246, 7, CTRL_WAIT(16, 1)             ; M_tiles (wait B!)
    S_SHF_R_U32_I       R230, R247, 5, CTRL_ALU(1)                  ; K_tiles
    S_IADD3_I           R233, R220, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R233, R233, 7, CTRL_ALU(6)                  ; N_tiles

    TB_RCP_U32          R234, R233
    S_MOV_I             R235, 80, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R236, R235, R233, R234, R237, R238          ; P_m = 80 // N_tiles
    S_IMAD_R            R239, R236, R233, RZ, CTRL_ALU(6)           ; active_ctas = P_m * N_tiles
    S_ISETP_U32_R       CMP_GE, P0, R221, R239, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_EXACT_DIV_U32    R240, R221, R233, R234, R237, R238          ; sk_id
    S_IMAD_R            R241, R240, R233, RZ, CTRL_ALU(6)
    S_ISUB_R            R241, R221, R241, CTRL_ALU(6)               ; bn
    S_IMAD_I            R220, R241, 65536, R220, CTRL_ALU(1)        ; R220 = B | (bn << 16)
    ; Pack N_tiles in upper 16 bits of R226 (low 16 bits = P_m)!
    S_IMAD_I            R226, R233, 65536, R236, CTRL_ALU(1)        ; R226 = P_m | (N_tiles << 16)

    ; M_dp = (M_tiles // P_m) * P_m (60 @ B=512!), M_rem = M_tiles - M_dp (8 @ B=512!)
    TB_RCP_U32          R234, R236
    TB_EXACT_DIV_U32    R242, R231, R236, R234, R237, R238
    S_IMAD_R            R229, R242, R236, RZ, CTRL_ALU(6)           ; M_dp
    S_ISUB_R            R243, R231, R229, CTRL_ALU(6)               ; M_rem

    ; Phase 2 SK iteration range [R222, R223)
    S_IMAD_R            R244, R243, R230, RZ, CTRL_ALU(6)           ; T_sk
    TB_EXACT_DIV_U32    R245, R244, R236, R234, R237, R238          ; q
    S_IMAD_R            R246, R245, R236, RZ, CTRL_ALU(6)
    S_ISUB_R            R246, R244, R246, CTRL_ALU(6)               ; rem

    S_IMIN_U32_R        R247, R240, R246, CTRL_ALU(1)
    S_IADD3_I           R248, R240, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R249, R248, R246, CTRL_ALU(6)
    S_IMAD_R            R222, R240, R245, R247, CTRL_ALU(1)         ; iter_cur
    S_IMAD_R            R223, R248, R245, R249, CTRL_ALU(1)         ; iter_end

    S_MOV_R             R227, R240, CTRL_ALU(1)                     ; dp_bm = sk_id
    S_MOV_I             R228, 0, CTRL_ALU(6)                        ; is_sk = 0

    ; ==================== Dual-GEMM Two-Phase Outer Loop ====================
.dual_work_lp:
    S_ISETP_U32_I       CMP_NE, P0, R228, 0, CTRL_YLD(13)
    S_BRA               .dual_phase2, PRED_P0, CTRL_ALU(5)

    ; --- Phase 1 (DP): full-K unsplit tile -> direct in-register SwiGLU->FP16! ---
    S_ISETP_U32_R       CMP_LT, P0, R227, R229, CTRL_YLD(13)
    S_BRA               .dual_enter_p2, PRED_NP0, CTRL_ALU(5)
    S_MOV_R             R225, R227, CTRL_ALU(1)                     ; bm = dp_bm
    S_LOP3_I            R236, R226, 0xffff, LOP3_AND, CTRL_ALU(6)   ; P_m
    S_IADD3_R           R227, R227, R236, RZ, CTRL_ALU(1)           ; dp_bm += P_m
    S_MOV_I             R245, 0, CTRL_ALU(1)                        ; seg_k_start = 0
    S_IADD3_I           R211, R230, -1, RZ, CTRL_ALU(1)             ; k_iters = K_tiles - 1
    S_BRA               .dual_run_seg, PRED_PT, CTRL_ALU(5)

.dual_enter_p2:
    S_MOV_I             R228, 1, CTRL_ALU(6)

.dual_phase2:
    S_ISETP_U32_R       CMP_GE, P0, R222, R223, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    TB_RCP_U32          R234, R230
    TB_EXACT_DIV_U32    R242, R222, R230, R234, R237, R238          ; bm_rel
    S_IMAD_R            R243, R242, R230, RZ, CTRL_ALU(6)
    S_ISUB_R            R245, R222, R243, CTRL_ALU(1)               ; seg_k_start
    S_IADD3_R           R244, R243, R230, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R224, R223, R244, CTRL_ALU(6)
    S_ISUB_R            R211, R224, R222, CTRL_ALU(6)
    S_IADD3_I           R211, R211, -1, RZ, CTRL_ALU(1)
    S_IADD3_R           R225, R229, R242, RZ, CTRL_ALU(1)           ; bm = M_dp + bm_rel
    S_MOV_R             R222, R224, CTRL_ALU(1)

.dual_run_seg:
    S_LOP3_I            R221, R221, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R221, R245, 65536, R221, CTRL_ALU(1)

    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, TB_F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_R             R204, R214, CTRL_ALU(1)
    S_MOV_R             R205, R215, CTRL_ALU(1)
    S_MOV_R             R206, R216, CTRL_ALU(1)
    S_MOV_R             R207, R217, CTRL_ALU(1)
    S_MOV_I             R208, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R209, TB_STAGE_STRIDE, CTRL_ALU(1)
    S_MOV_I             R212, 0, CTRL_ALU(1)

    S_LOP3_I            R233, R220, 0xffff, LOP3_AND, CTRL_ALU(1)   ; B
    S_SHF_R_U32_I       R234, R220, 16, CTRL_ALU(1)                 ; bn
    S_MOV_C0            R236, 0x188, CTRL_ALU(6)                    ; W_row_stride

    S_IMAD_I            R237, R234, 128, R218, CTRL_ALU(1)          ; n0
    S_IMAD_I            R238, R225, 128, R218, CTRL_ALU(1)          ; m0 (128-row tile!)
    S_IADD3_I           R239, R234, 1, RZ, CTRL_ALU(6)
    S_IADD3_I           R240, R237, 64, RZ, CTRL_ALU(1)             ; n1
    S_SHL_I             R239, R239, 7, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_LT, P0, R237, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R240, R233, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LE, P6, R239, R233, CTRL_ALU(1)

    ; k_byte_off = seg_k_start * 64 + k_chunk * 16
    S_SHL_I             R241, R245, 6, CTRL_ALU(1)
    S_SHL_I             R242, R219, 4, CTRL_ALU(6)
    S_IADD3_R           R241, R241, R242, RZ, CTRL_ALU(6)

    ; X pointers (R192:193, R194:195)
    S_MOV_C0            R192, 0x170, CTRL_ALU(1)
    S_MOV_C0            R193, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R194, R240, R236, R192, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R192, R237, R236, R192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R194, R241, 1, R194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R192, R241, 1, R192, CTRL_ALU(1)

    ; W_gate pointers (R196:197 = m0, R198:199 = m0+64)
    ; W_up   pointers (R200:201 = m0, R202:203 = m0+64)
    S_IADD3_I           R242, R238, 64, RZ, CTRL_ALU(1)             ; m1 = m0 + 64
    S_MOV_C0            R196, 0x168, CTRL_ALU(1)                    ; W_gate_va
    S_MOV_C0            R197, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R200, 0x190, CTRL_ALU(1)                    ; W_up_va
    S_MOV_C0            R201, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R198, R242, R236, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R196, R238, R236, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R202, R242, R236, R200, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R200, R238, R236, R200, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R198, R241, 1, R198, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R196, R241, 1, R196, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R202, R241, 1, R202, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R200, R241, 1, R200, CTRL_ALU(6)

    ; ---- Execute 8-Warp Dual-GEMM K-loop (B1_OFF = 0x400 -> W_up!) ----
    TB_RUN_KLOOP        0x400, dual128

    ; ---- Epilogue Dispatch: Phase 1 DP (SwiGLU->FP16) vs Phase 2 SK (FP32 Partial) ----
    S_S2R               R133, SR_TID_X, CTRL_WR(0, 1)
    S_ISETP_U32_I       CMP_NE, P0, R228, 0, CTRL_YLD(13)
    S_BRA               .dual_ep_sk, PRED_P0, CTRL_ALU(5)

    ; Phase 1 DP: In-Register SiLU(R[g])*R[g+64] -> 1-pass FP16 -> out_f16!
    S_MOV_C0            R128, 0x160, CTRL_ALU(1)                    ; out_f16_va
    S_MOV_C0            R129, 0x164, CTRL_ALU(1)
    S_MOV_C0            R130, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R134, 0x18c, CTRL_ALU(6)                    ; ldY
    S_ISETP_U32_I       CMP_NE, P4, R134, 0, CTRL_YLD(13)
    S_SEL_R             R130, R134, R130, P4, CTRL_ALU(6)           ; ldY_eff
    S_SHL_I             R130, R130, 1, CTRL_ALU(1)                  ; ldY_eff * 2
    S_SHL_I             R135, R225, 8, CTRL_ALU(1)                  ; bm * 128 * 2
    S_SHF_R_U32_I       R131, R220, 16, CTRL_ALU(1)                 ; bn
    S_LOP3_I            R132, R220, 0xffff, LOP3_AND, CTRL_ALU(6)   ; B
    S_IMAD_WIDE_U32_I   R128, R135, 1, R128, CTRL_ALU(1)
    S_SHL_I             R131, R131, 7, CTRL_WAIT(1, 6)              ; bn * 128 (wait tid bar 0)

    TB_EPILOGUE_DUAL_SWIGLU_FP16
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .dual_work_lp, PRED_PT, CTRL_ALU(5)

.dual_ep_sk:
    ; Phase 2 SK: write 128x256 FP32 [gate|up] partial to:
    ;   seg_k_start == 0 -> sk_head_va[((bm - M_dp) * N_tiles + bn) * 131072]
    ;   seg_k_start != 0 -> sk_part_va[ctaid * 131072]
    S_MOV_C0            R128, 0x1a0, CTRL_ALU(1)                    ; sk_head_va
    S_MOV_C0            R129, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R136, 0x198, CTRL_ALU(1)                    ; sk_part_va
    S_MOV_C0            R137, 0x19c, CTRL_ALU(1)

    S_SHF_R_U32_I       R139, R221, 16, CTRL_ALU(1)                 ; seg_k_start
    S_LOP3_I            R140, R221, 0xffff, LOP3_AND, CTRL_ALU(1)   ; ctaid
    S_SHF_R_U32_I       R141, R220, 16, CTRL_ALU(1)                 ; bn
    S_LOP3_I            R132, R220, 0xffff, LOP3_AND, CTRL_ALU(1)   ; B
    S_SHF_R_U32_I       R142, R226, 16, CTRL_ALU(1)                 ; N_tiles
    S_ISUB_R            R143, R225, R229, CTRL_ALU(6)               ; bm_rel = bm - M_dp

    S_IMAD_R            R143, R143, R142, R141, CTRL_ALU(1)         ; head_idx = bm_rel*N_tiles + bn
    S_ISETP_U32_I       CMP_NE, P1, R139, 0, CTRL_YLD(13)           ; P1 = tail partial (sk_part_va)
    S_IMAD_WIDE_U32_I   R128, R143, 131072, R128, CTRL_ALU(1)       ; sk_head_va + head_idx*128KB
    S_IMAD_WIDE_U32_I   R136, R140, 131072, R136, CTRL_ALU(6)       ; sk_part_va + ctaid*128KB

    S_SHL_I             R144, R141, 7, CTRL_ALU(6)                  ; bn * 128
    S_ISUB_R            R132, R132, R144, CTRL_ALU(1)               ; n_limit = B - bn*128
    S_SEL_R             R128, R136, R128, P1, CTRL_ALU(1)
    S_SEL_R             R129, R137, R129, P1, CTRL_ALU(1)
    S_MOV_I             R130, 1024, CTRL_ALU(1)                     ; row stride = 256*4
    S_MOV_I             R131, 0, CTRL_WAIT(1, 6)                    ; n_base = 0 (wait tid bar 0)

    TB_EPILOGUE_FP32    1, 0, dual128_sk
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .dual_work_lp, PRED_PT, CTRL_ALU(5)

    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 5: k_dual_streamk_fixup_swiglu_sm70
;   Deterministic Coalesced Dual-GEMM SK Fixup + SiLU(gate_sum)*up_sum -> FP16!
;   grid = (M / 32, ceil(B / 128), 1), block = 256, regs = 64, smem = 0x400
;   ctaid_x = bm*4 + sub (bm=>>2, sub=&3 -> 32 rows x 128 cols per CTA!)
;   c0[0x160] u64 out_f16_va, c0[0x168] u64 sk_part_va, c0[0x170] u64 state_va,
;   c0[0x178] u32 M,          c0[0x17c] u32 ldY,        c0[0x180] u32 K,
;   c0[0x188] u64 sk_head_va
; ============================================================================
align 256
k_dual_streamk_fixup_swiglu_sm70:
    S_S2R               R40, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..255)
    S_S2R               R41, SR_CTAID_X, CTRL_WR(1, 1)              ; bm*4 + sub
    S_S2R               R42, SR_CTAID_Y, CTRL_WR(2, 1)              ; bn
    S_MOV_C0            R44, 0x170, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R45, 0x174, CTRL_ALU(1)
    S_MOV_C0            R46, 0x178, CTRL_ALU(1)                     ; M
    S_MOV_C0            R47, 0x17c, CTRL_ALU(1)                     ; ldY
    S_MOV_C0            R52, 0x180, CTRL_ALU(6)                     ; K
    S_LDG_E             R48, R44, 16, CTRL_WR(3, 2)                 ; B (bar 3)

    S_SHF_R_U32_I       R43, R41, 2, CTRL_WAIT(15, 1)               ; bm (wait tid+ctaid+B)
    S_LOP3_I            R41, R41, 3, LOP3_AND, CTRL_ALU(6)          ; sub (0..3)

    ; Early exit 1: bn*128 + sub*32 >= B
    S_SHL_I             R44, R42, 7, CTRL_ALU(1)                    ; bn * 128
    S_SHL_I             R45, R41, 5, CTRL_ALU(6)                    ; sub * 32
    S_IADD3_R           R49, R44, R45, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R49, R48, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; N_tiles (R49), P_m (R50), M_dp (R51), K_tiles (R52)
    S_SHF_R_U32_I       R53, R46, 7, CTRL_ALU(1)                    ; M_tiles = M >> 7
    S_SHF_R_U32_I       R52, R52, 5, CTRL_ALU(1)                    ; K_tiles = K >> 5
    S_IADD3_I           R49, R48, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R49, R49, 7, CTRL_ALU(6)                    ; N_tiles

    TB_RCP_U32          R54, R49
    S_MOV_I             R55, 80, CTRL_ALU(6)
    TB_EXACT_DIV_U32    R50, R55, R49, R54, R56, R57                ; P_m = 80 // N_tiles

    TB_RCP_U32          R59, R50
    TB_EXACT_DIV_U32    R55, R53, R50, R59, R56, R57                ; M_tiles // P_m
    S_IMAD_R            R51, R55, R50, RZ, CTRL_ALU(6)              ; M_dp

    ; Early exit 2: Phase 1 DP tile (bm < M_dp) already completed in-register!
    S_ISETP_U32_R       CMP_LT, P0, R43, R51, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; T_sk, q (R54), rem (R55), q1 (R56), cut (R57)
    S_ISUB_R            R58, R53, R51, CTRL_ALU(6)                  ; M_rem
    S_IMAD_R            R58, R58, R52, RZ, CTRL_ALU(6)              ; T_sk
    TB_EXACT_DIV_U32    R54, R58, R50, R59, R56, R57                ; q (zero alias with rcp_d R59!)
    S_IMAD_R            R55, R54, R50, RZ, CTRL_ALU(6)
    S_ISUB_R            R55, R58, R55, CTRL_ALU(6)                  ; rem
    S_IADD3_I           R56, R54, 1, RZ, CTRL_ALU(6)                ; q1 = q + 1
    S_IMAD_R            R57, R55, R56, RZ, CTRL_ALU(6)              ; cut = rem * (q + 1)

    ; bm_rel (R51), pos_first (R53), pos_last (R58)
    S_ISUB_R            R51, R43, R51, CTRL_ALU(6)                  ; bm_rel
    S_IMAD_R            R53, R51, R52, RZ, CTRL_ALU(6)              ; pos_first
    S_IADD3_R           R58, R53, R52, RZ, CTRL_ALU(6)
    S_IADD3_I           R58, R58, -1, RZ, CTRL_ALU(6)               ; pos_last

    ; sk_first (R59) = find_sk(pos_first)
    S_ISETP_U32_R       CMP_LT, P0, R53, R57, CTRL_YLD(13)
    S_BRA               .dfx_f_hi, PRED_NP0, CTRL_ALU(5)
    TB_RCP_U32          R52, R56
    TB_EXACT_DIV_U32    R59, R53, R56, R52, R32, R33
    S_BRA               .dfx_f_ok, PRED_PT, CTRL_ALU(5)
.dfx_f_hi:
    S_ISUB_R            R53, R53, R57, CTRL_ALU(6)
    TB_RCP_U32          R52, R54
    TB_EXACT_DIV_U32    R59, R53, R54, R52, R32, R33
    S_IADD3_R           R59, R59, R55, RZ, CTRL_ALU(6)
.dfx_f_ok:

    ; sk_last (R50) = find_sk(pos_last)
    S_ISETP_U32_R       CMP_LT, P0, R58, R57, CTRL_YLD(13)
    S_BRA               .dfx_l_hi, PRED_NP0, CTRL_ALU(5)
    TB_RCP_U32          R52, R56
    TB_EXACT_DIV_U32    R50, R58, R56, R52, R32, R33
    S_BRA               .dfx_l_ok, PRED_PT, CTRL_ALU(5)
.dfx_l_hi:
    S_ISUB_R            R58, R58, R57, CTRL_ALU(6)
    TB_RCP_U32          R52, R54
    TB_EXACT_DIV_U32    R50, R58, R54, R52, R32, R33
    S_IADD3_R           R50, R50, R55, RZ, CTRL_ALU(6)
.dfx_l_ok:

    ; Row/col predicates P0..P3: warp(0..7) -> 4 rows, lane(0..31) -> 4 cols
    S_SHF_R_U32_I       R52, R40, 5, CTRL_ALU(1)                    ; warp
    S_LOP3_I            R53, R40, 31, LOP3_AND, CTRL_ALU(6)         ; lane
    S_IMAD_I            R41, R52, 4, R45, CTRL_ALU(6)               ; n_loc0 = sub*32 + warp*4
    S_IADD3_R           R44, R44, R41, RZ, CTRL_ALU(6)              ; n_glob0 = bn*128 + n_loc0
    S_IADD3_I           R54, R44, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R55, R44, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R56, R44, 3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R44, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R54, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R55, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R56, R48, CTRL_ALU(1)

    ; Effective ldY_bytes (R46) = (ldY ? ldY : M) * 2
    S_ISETP_U32_I       CMP_NE, P4, R47, 0, CTRL_YLD(13)
    S_SEL_R             R46, R47, R46, P4, CTRL_ALU(6)
    S_SHL_I             R46, R46, 1, CTRL_ALU(1)                    ; out_f16 row stride bytes

    ; Tile offset inside 128x256 FP32 scratch: sk_off (R54) = n_loc0*1024 + lane*16
    S_SHL_I             R54, R53, 4, CTRL_ALU(6)                    ; lane * 16
    S_IMAD_I            R54, R41, 1024, R54, CTRL_ALU(1)            ; sk_off

    ; head_idx (R51) = bm_rel * N_tiles + bn
    S_IMAD_R            R51, R51, R49, R42, CTRL_ALU(6)

    ; Load initial gate (R0..R15) & up (R16..R31) from SK_HEAD[head_idx]
    S_MOV_C0            R56, 0x188, CTRL_ALU(1)                     ; sk_head_va
    S_MOV_C0            R57, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R51, 131072, R56, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R54, 1, R56, CTRL_ALU(6)

    S_LDG_E_128         R0,  R56, 0,    CTRL_WR(0, 1), PRED_P0      ; gate r0
    S_LDG_E_128         R16, R56, 512,  CTRL_WR(0, 1), PRED_P0      ; up   r0
    S_LDG_E_128         R4,  R56, 1024, CTRL_WR(0, 1), PRED_P1      ; gate r1
    S_LDG_E_128         R20, R56, 1536, CTRL_WR(0, 1), PRED_P1      ; up   r1
    S_LDG_E_128         R8,  R56, 2048, CTRL_WR(1, 1), PRED_P2      ; gate r2
    S_LDG_E_128         R24, R56, 2560, CTRL_WR(1, 1), PRED_P2      ; up   r2
    S_LDG_E_128         R12, R56, 3072, CTRL_WR(1, 1), PRED_P3      ; gate r3
    S_LDG_E_128         R28, R56, 3584, CTRL_WR(1, 2), PRED_P3      ; up   r3

    ; Setup SK_PART loop: sk_cur (R59) = sk_first + 1 .. sk_last (R50)
    S_IADD3_I           R59, R59, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P4, R59, R50, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(3, 1)                             ; wait head LDGs (bars 0+1)
    S_BRA               .dfx_swiglu, PRED_P4, CTRL_ALU(5)

    S_IMAD_R            R55, R59, R49, R42, CTRL_ALU(6)             ; c_start = sk_cur*N_tiles + bn
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)                     ; sk_part_va
    S_MOV_C0            R57, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R55, 131072, R56, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R54, 1, R56, CTRL_ALU(6)

.dfx_lp:
    ; Row 0 & Row 1 gate+up
    S_LDG_E_128         R32, R56, 0,    CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R36, R56, 512,  CTRL_WR(0, 2), PRED_P0
    S_FADD_R            R0,  R0,  R32, CTRL_WAIT(1, 1), PRED_P0
    S_FADD_R            R1,  R1,  R33, CTRL_ALU(1), PRED_P0
    S_FADD_R            R2,  R2,  R34, CTRL_ALU(1), PRED_P0
    S_FADD_R            R3,  R3,  R35, CTRL_ALU(1), PRED_P0
    S_FADD_R            R16, R16, R36, CTRL_ALU(1), PRED_P0
    S_FADD_R            R17, R17, R37, CTRL_ALU(1), PRED_P0
    S_FADD_R            R18, R18, R38, CTRL_ALU(1), PRED_P0
    S_FADD_R            R19, R19, R39, CTRL_ALU(1), PRED_P0

    S_LDG_E_128         R32, R56, 1024, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R36, R56, 1536, CTRL_WR(0, 2), PRED_P1
    S_FADD_R            R4,  R4,  R32, CTRL_WAIT(1, 1), PRED_P1
    S_FADD_R            R5,  R5,  R33, CTRL_ALU(1), PRED_P1
    S_FADD_R            R6,  R6,  R34, CTRL_ALU(1), PRED_P1
    S_FADD_R            R7,  R7,  R35, CTRL_ALU(1), PRED_P1
    S_FADD_R            R20, R20, R36, CTRL_ALU(1), PRED_P1
    S_FADD_R            R21, R21, R37, CTRL_ALU(1), PRED_P1
    S_FADD_R            R22, R22, R38, CTRL_ALU(1), PRED_P1
    S_FADD_R            R23, R23, R39, CTRL_ALU(1), PRED_P1

    S_LDG_E_128         R32, R56, 2048, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_128         R36, R56, 2560, CTRL_WR(0, 2), PRED_P2
    S_FADD_R            R8,  R8,  R32, CTRL_WAIT(1, 1), PRED_P2
    S_FADD_R            R9,  R9,  R33, CTRL_ALU(1), PRED_P2
    S_FADD_R            R10, R10, R34, CTRL_ALU(1), PRED_P2
    S_FADD_R            R11, R11, R35, CTRL_ALU(1), PRED_P2
    S_FADD_R            R24, R24, R36, CTRL_ALU(1), PRED_P2
    S_FADD_R            R25, R25, R37, CTRL_ALU(1), PRED_P2
    S_FADD_R            R26, R26, R38, CTRL_ALU(1), PRED_P2
    S_FADD_R            R27, R27, R39, CTRL_ALU(1), PRED_P2

    S_LDG_E_128         R32, R56, 3072, CTRL_WR(0, 1), PRED_P3
    S_LDG_E_128         R36, R56, 3584, CTRL_WR(0, 2), PRED_P3
    S_IADD3_I           R59, R59, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, R59, R50, CTRL_ALU(6)
    S_FADD_R            R12, R12, R32, CTRL_WAIT(1, 1), PRED_P3
    S_FADD_R            R13, R13, R33, CTRL_ALU(1), PRED_P3
    S_FADD_R            R14, R14, R34, CTRL_ALU(1), PRED_P3
    S_FADD_R            R15, R15, R35, CTRL_ALU(1), PRED_P3
    S_FADD_R            R28, R28, R36, CTRL_ALU(1), PRED_P3
    S_FADD_R            R29, R29, R37, CTRL_ALU(1), PRED_P3
    S_FADD_R            R30, R30, R38, CTRL_ALU(1), PRED_P3
    S_FADD_R            R31, R31, R39, CTRL_ALU(1), PRED_P3
    S_IMAD_WIDE_U32_I   R56, R49, 131072, R56, CTRL_ALU(6)          ; + N_tiles * 128 KB
    S_BRA               .dfx_lp, PRED_P4, CTRL_ALU(5)

.dfx_swiglu:
    ; Compute 4 rows x 4 cols SiLU(gate)*up -> packed half4 in R32..R39!
    TB_SWIGLU_PACK4_F16 R0,  R1,  R2,  R3,  R16, R17, R18, R19, R54, R55, R56, R57, R32, R33
    TB_SWIGLU_PACK4_F16 R4,  R5,  R6,  R7,  R20, R21, R22, R23, R54, R55, R56, R57, R34, R35
    TB_SWIGLU_PACK4_F16 R8,  R9,  R10, R11, R24, R25, R26, R27, R54, R55, R56, R57, R36, R37
    TB_SWIGLU_PACK4_F16 R12, R13, R14, R15, R28, R29, R30, R31, R54, R55, R56, R57, R38, R39

    ; Compute 4 global FP16 row pointers: out_f16_va + n_glob*ldY_bytes + bm*256 + lane*8
    S_SHL_I             R54, R43, 8, CTRL_ALU(1)                    ; bm * 128 * 2
    S_SHL_I             R55, R53, 3, CTRL_ALU(6)                    ; lane * 8
    S_IADD3_R           R54, R54, R55, RZ, CTRL_ALU(1)              ; col_bytes
    S_MOV_C0            R50, 0x160, CTRL_ALU(1)                     ; out_f16_va
    S_MOV_C0            R51, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R50, R44, R46, R50, CTRL_ALU(6)             ; + n_glob0 * ldY_bytes
    S_IMAD_WIDE_U32_I   R50, R54, 1, R50, CTRL_ALU(6)               ; row 0 ptr
    S_IMAD_WIDE_U32_I   R52, R46, 1, R50, CTRL_ALU(6)               ; row 1 ptr
    S_IMAD_WIDE_U32_I   R54, R46, 1, R52, CTRL_ALU(6)               ; row 2 ptr
    S_IMAD_WIDE_U32_I   R56, R46, 1, R54, CTRL_ALU(6)               ; row 3 ptr

    S_STG_E_EF_64       R50, 0, R32, CTRL_RD(5, 1), PRED_P0
    S_STG_E_EF_64       R52, 0, R34, CTRL_RD(5, 1), PRED_P1
    S_STG_E_EF_64       R54, 0, R36, CTRL_RD(5, 1), PRED_P2
    S_STG_E_EF_64       R56, 0, R38, CTRL_RD(5, 2), PRED_P3
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
