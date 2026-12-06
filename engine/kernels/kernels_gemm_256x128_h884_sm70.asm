; ============================================================================
; kernels_gemm_256x128_h884_sm70.asm - Experiment Q20 Part A:
;   Native Volta SM70 HMMA.884.F16.F16 (h884) 256(N)x128(M) 8-Warp HSK Kernels
;   for the 128 RMSNorm'd Projections (64x ffn_gu_dual + 48x gdn_qkv_gate + 16x att_qkv)
;
; Real-Data Silicon Proof (Q18 Phase 2B on Live Qwen3.8-27B):
;   - max|partial_dot| <= 53.93 (1,200x below FP16 max 65,504), 100% bit-exact greedy!
;   - +105 MHz / +8.14% TDP clock lift under Dual-V100 300 W TDP cap!
;
; Zero nvcc. Zero ptxas. Zero cuBLAS. 100% hand-assembled SM70 SASS via NASM.
;
; Architectural Invariants (Audited vs nvdisasm -b SM70 & libcublasLt.so.12.9.2.10):
;   - Native HMMA.884.F16.F16.STEP0/STEP1 (lo=0x0236, hi=0x0400/0x8400), 64 acc regs R0..R63
;   - MaxR = R181 (QMD regs = 192 <= 200 <= 252; 1 CTA/SM, 0xC400 SMEM, 0x11 64KB carveout)
;   - Strict STEP0-only AUX schedule (0 AUX after STEP1 except final @P0 BRA)
;   - K-loop sizes: 5.05 KiB (F16), 6.19 KiB (Q5K), 6.22 KiB (Q6K), 6.39 KiB (MXU) << 12 KiB!
;   - Phase 2B Safety Rules:
;       1. OOB X_f16[B..255] staging regs explicitly zeroed under !P3..NP6 (0 NaN leakage!)
;       2. EVERY S_F2F_F16_F32 enforces CTRL_WR(bar, stall >= 4) (0 XU scoreboard race!)
;       3. Preserves Q18-hardened SP-TP (Q20_SP_INIT/WAIT_AG + F16 L2 phase-lock),
;          Warp-Gated Half-N Helper, and warp-uniform deterministic FP32 SK reduction
;          (MEMBAR.ALL.GPU -> ERRBAR -> BAR.SYNC -> ATOMG + LDG.E.128.STRONG.GPU)!
;   - 100% 1-way (0 bank conflict) STS.64 & LDS.64 epilogues!
;
; Exported Kernels (5):
;   1. k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70
;   2. k_dual_gemm_q5k_soa16_256x128_8w_hsk_h884_swiglu_sm70
;   3. k_dual_gemm_q6k_soa16_256x128_8w_hsk_h884_swiglu_sm70
;   4. k_dual_gemm_mixed_soa16_256x128_8w_hsk_h884_swiglu_sm70
;   5. k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70 (2/3-way CTA fusion + out_flag=0/1/2!)
; ============================================================================

%ifndef R128
%assign _q20_r 128
%rep 127
    %xdefine R%[_q20_r] _q20_r
    %assign _q20_r (_q20_r + 1)
%endrep
%endif

%define Q20_F32_ZERO           0x00000000
%define Q20_F32_ONE            0x3f800000
%define Q20_F32_NEG_1P5        0xbfc00000
%define Q20_F32_NEG_LOG2E      0xbfb8aa3b
%define Q20_F32_MAGIC_U32      0x4b000000
%define Q20_F32_NEG_MAGIC_U32  0xcb000000
%define Q20_STAGE_STRIDE       0x6100

global k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70
global k_dual_gemm_q5k_soa16_256x128_8w_hsk_h884_swiglu_sm70
global k_dual_gemm_q6k_soa16_256x128_8w_hsk_h884_swiglu_sm70
global k_dual_gemm_mixed_soa16_256x128_8w_hsk_h884_swiglu_sm70
global k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70

; ============================================================================
; SECTION 0: VERIFIED VOLTA SM70 OPCODE MACROS & SHARED MATH HELPERS
; ============================================================================

; Native Volta SM70 HMMA.884.F16.F16.STEP0/1 (A.ROW x B.COL -> FP16x2 accum in D/C)
; Verified bit-for-bit vs CUDA 12.9.2 ptxas -arch=sm_70 & libcublasLt volta_h884gemm_256x128_ldg8_tn!
%macro Q20_S_HMMA_884_F16_RC 6-7 PRED_PT
    ; args: step(0..1), Rd2, Ra2, Rb2, Rc2, ctrl [, pred]
    dq (0x0236 | (((%7) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000000000400 | (((%1) & 1) << 15) | ((%5) & 255) | (%6))
%endmacro

%macro Q20_S_BAR_SYNC_DEFER 0-1 CTRL_ALU(5)
    dq 0x0000000000007b1d
    dq (0x0000000000010000 | (%1))
%endmacro

%macro Q20_S_LDG_E_128_CG 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001e4d00 | (%4))
%endmacro

%macro Q20_S_CS2R_SRZ 2-3 PRED_PT
    dq (0x0805 | (((%3) & 15) << 12) | (((%1) & 255) << 16))
    dq (0x000000000001ff00 | (%2))
%endmacro

%macro Q20_S_P2R 4-5 PRED_PT
    dq (0x0803 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (%4)
%endmacro

%macro Q20_S_P2R_B1 4-5 PRED_PT
    dq (0x0803 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000000001000 | (%4))
%endmacro

%macro Q20_S_R2P 3-4 PRED_PT
    dq (0x0804 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 0xffffffff) << 32))
    dq (%3)
%endmacro

%macro Q20_S_R2P_B1 3-4 PRED_PT
    dq (0x0804 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 0xffffffff) << 32))
    dq (0x0000000000001000 | (%3))
%endmacro

%macro Q20_S_IADD3_CARRY_R 6-7 PRED_PT
    dq (0x0210 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000007f1e000 | (((%2) & 7) << 17) | ((%5) & 255) | (%6))
%endmacro

%macro Q20_S_IADD3_X_I 6-7 PRED_PT
    dq (0x0810 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000007fe400 | (((%5) & 7) << 23) | ((%4) & 255) | (%6))
%endmacro

%macro Q20_S_ATOMG_ADD_GPU 4-5 PRED_PT
    dq (0x03a8 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000001f41ff | (%4))
%endmacro

%macro Q20_S_LDG_E_128_STRONG_GPU 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f4d00 | (%4))
%endmacro

%macro Q20_S_STG_E_STRONG_GPU 3-4 PRED_PT
    dq (0x0386 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 255) << 32))
    dq (0x0000000000114900 | (%3))
%endmacro

%macro Q20_S_MEMBAR_ALL_GPU 1-2 PRED_PT
    dq (0x0992 | (((%2) & 15) << 12))
    dq (0x000000000000a000 | (%1))
%endmacro

; Zero R0..R63 (64 FP16x2 accumulators!) via 32x CS2R R(2k), SRZ (512 B, 0 SMEM, 0 waits!)
%macro Q20_ZERO_ACC_64 0
    %assign _qz 0
    %rep 32
        Q20_S_CS2R_SRZ  _qz, CTRL_ALU(2)
        %assign _qz (_qz + 2)
    %endrep
%endmacro

; Pack 4 FP32 regs (f0..f3) -> 2 packed FP16x2 regs (h01, h23) using scratch t0..t3.
; Phase 2B Safety Rule: EVERY S_F2F_F16_F32 enforces CTRL_WR(bar, 4)!
%macro Q20_PACK4_F16 10
    S_F2F_F16_F32       %5, %1, CTRL_WR(0, 4)
    S_F2F_F16_F32       %6, %2, CTRL_WR(1, 4)
    S_F2F_F16_F32       %7, %3, CTRL_WR(2, 4)
    S_F2F_F16_F32       %8, %4, CTRL_WR(3, 4)
    S_PRMT_I            %9,  %5, 0x5410, %6, CTRL_WAIT(3, 1)
    S_PRMT_I            %10, %7, 0x5410, %8, CTRL_WAIT(12, 8)
%endmacro

; Compute 4x SiLU(g)*u (FP32) and pack -> 2 FP16x2 regs (h01, h23).
; Phase 2B Safety Rule: EVERY S_F2F_F16_F32 enforces CTRL_WR(bar, 4)!
%macro Q20_SWIGLU_PACK4_F16 14
    S_FMUL_I            %9,  %1, Q20_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %10, %2, Q20_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %11, %3, Q20_F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %12, %4, Q20_F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, %9,  %9,  CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, %10, %10, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, %11, %11, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, %12, %12, CTRL_WR(3, 4)
    S_FADD_I            %9,  %9,  Q20_F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            %10, %10, Q20_F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            %11, %11, Q20_F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            %12, %12, Q20_F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, %9,  %9,  CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, %10, %10, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, %11, %11, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, %12, %12, CTRL_WR(3, 4)
    S_FMUL_R            %1,  %1,  %5, CTRL_ALU(1)
    S_FMUL_R            %2,  %2,  %6, CTRL_ALU(1)
    S_FMUL_R            %3,  %3,  %7, CTRL_ALU(1)
    S_FMUL_R            %4,  %4,  %8, CTRL_ALU(6)
    S_FMUL_R            %1,  %1,  %9,  CTRL_WAIT(1, 1)
    S_FMUL_R            %2,  %2,  %10, CTRL_WAIT(2, 1)
    S_FMUL_R            %3,  %3,  %11, CTRL_WAIT(4, 1)
    S_FMUL_R            %4,  %4,  %12, CTRL_WAIT(8, 6)
    Q20_PACK4_F16       %1, %2, %3, %4, %9, %10, %11, %12, %13, %14
%endmacro


%macro Q20_EXACT_DIV_U32 6
    S_I2F_S32           %5, %2, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_F2I_S32_RN        %1, %5, CTRL_WR(0, 4)
    S_IMAD_R            %5, %1, %3, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_GT, P6, %5, %2, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P6
    S_IADD3_I           %6, %1, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            %5, %6, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P6, %5, %2, CTRL_YLD(13)
    S_SEL_R             %1, %6, %1, P6, CTRL_ALU(6)
%endmacro

%macro Q20_RCP_U32 2
    S_I2F_S32           %1, %2, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %1, %1, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
%endmacro

%macro Q20_PRECOMP_SMEM_256x128 1
    ; --- 1. SMEM_A sts_A0 (R156), row_g (R160), k_chunk (R161) ---
    S_LOP3_I            R161, R147, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk = tid & 3
    S_SHF_R_U32_I       R168, R147, 2, CTRL_ALU(6)                  ; u = tid >> 2 (0..63)

    S_LOP3_I            R169, R168, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R170, R168, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R171, R168, 2, CTRL_ALU(6)
    S_LOP3_I            R170, R170, 1, LOP3_AND, CTRL_ALU(1)        ; u1
    S_LOP3_I            R171, R171, 1, LOP3_AND, CTRL_ALU(1)        ; u2
    S_LOP3_I            R172, R168, 0x39, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R173, R168, 0x3c, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R160, R170, 4, R172, CTRL_ALU(1)
    S_IMAD_I            R174, R169, 2, R173, CTRL_ALU(6)
    S_IMAD_I            R160, R171, 2, R160, CTRL_ALU(1)            ; row_g (0..63)
    S_IADD3_R           R174, R174, R170, RZ, CTRL_ALU(6)           ; sts_slot_A (0..63)
    S_SHL_I             R174, R174, 3, CTRL_ALU(6)                  ; sts_slot_A * 8
    S_IMAD_I            R156, R161, 0x1020, R174, CTRL_ALU(1)       ; sts_A0

    ; --- 2. SMSP-isolated sub_tile & ltid ---
    S_SHF_R_U32_I       R168, R147, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R169, R147, 1, CTRL_ALU(1)
    S_LOP3_I            R170, R147, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R168, R168, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0..1)
    S_LOP3_3I           R169, R169, 0x60, R170, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid (0..127)

    ; --- 2a. Quant SOA16 sts_B0_q (R157) = 0x4080 + sub_tile*0x200 + half*0x1040 + sts_slot_q*8 ---
    S_SHF_R_U32_I       R170, R169, 1, CTRL_ALU(1)                  ; row_ld (0..63)
    S_LOP3_I            R171, R169, 1, LOP3_AND, CTRL_ALU(6)        ; half (0..1)
    S_LOP3_I            R172, R170, 1, LOP3_AND, CTRL_ALU(1)        ; r0
    S_SHF_R_U32_I       R173, R170, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R174, R170, 2, CTRL_ALU(1)
    S_LOP3_I            R175, R170, 0x38, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R173, R173, 1, LOP3_AND, CTRL_ALU(1)        ; r1
    S_LOP3_I            R174, R174, 1, LOP3_AND, CTRL_ALU(6)        ; r2
    S_IMAD_I            R175, R173, 4, R175, CTRL_ALU(6)
    S_IMAD_I            R175, R172, 2, R175, CTRL_ALU(6)
    S_IADD3_R           R175, R175, R174, RZ, CTRL_ALU(6)           ; sts_slot_q
    S_SHL_I             R175, R175, 3, CTRL_ALU(6)
    S_IMAD_I            R157, R168, 0x200, R175, CTRL_ALU(6)
    S_IMAD_I            R157, R171, 0x1040, R157, CTRL_ALU(6)
    S_IADD3_I           R157, R157, 0x4080, RZ, CTRL_ALU(1)         ; sts_B0_q

    ; --- 2b. Coalesced F16 sts_B0_f16 (R148) = 0x4080 + sub_tile*0x200 + k_chunk_w*0x820 + sts_slot_w0*8 ---
    S_LOP3_I            R170, R169, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk_w = ltid & 3
    S_SHF_R_U32_I       R171, R169, 2, CTRL_ALU(6)                  ; uw = ltid >> 2 (0..31)
    S_LOP3_I            R172, R171, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R173, R171, 1, CTRL_ALU(1)
    S_LOP3_I            R174, R171, 0x1c, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R173, R173, 1, LOP3_AND, CTRL_ALU(6)        ; u1
    S_IMAD_I            R174, R172, 2, R174, CTRL_ALU(6)
    S_IADD3_R           R174, R174, R173, RZ, CTRL_ALU(6)           ; sts_slot_w0 (0..31)
    S_SHL_I             R174, R174, 3, CTRL_ALU(6)
    S_IMAD_I            R148, R168, 0x200, R174, CTRL_ALU(6)
    S_IMAD_I            R148, R170, 0x820, R148, CTRL_ALU(6)
    S_IADD3_I           R148, R148, 0x4080, RZ, CTRL_ALU(1)         ; sts_B0_f16

    ; --- 3. SMEM LDS offsets: lds_A0 (R158), lds_B0 (R159) ---
    S_SHF_R_U32_I       R170, R147, 6, CTRL_ALU(1)                  ; warp_n = tid >> 6 (0..3)
    S_SHF_R_U32_I       R171, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R172, R147, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_LOP3_I            R171, R171, 1, LOP3_AND, CTRL_ALU(1)        ; warp_m = (tid >> 5) & 1
    S_SHF_R_U32_I       R173, R172, 1, CTRL_ALU(1)                  ; lane >> 1
    S_LOP3_I            R174, R172, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R175, R172, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R176, R173, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R177, R173, 12, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R174, R174, R176, LOP3_OR, CTRL_ALU(1)      ; idx_A (0..15)
    S_LOP3_R            R175, R175, R177, LOP3_OR, CTRL_ALU(6)      ; idx_B (0..15)
    S_SHL_I             R174, R174, 4, CTRL_ALU(1)
    S_SHL_I             R175, R175, 4, CTRL_ALU(6)
    S_IMAD_I            R158, R170, 0x200, R174, CTRL_ALU(1)        ; lds_A0
%if %1 == 0
    S_IMAD_I            R159, R171, 0x200, R175, CTRL_ALU(6)        ; single 256x128: wm*0x200
%else
    S_IMAD_I            R159, R171, 0x100, R175, CTRL_ALU(6)        ; dual 256x(64+64): wm*0x100
%endif
    S_IADD3_I           R159, R159, 0x4080, RZ, CTRL_ALU(6)         ; lds_B0
%endmacro

%macro Q20_P0_FFMA4_PACK 8
    S_FFMA_R            %1, %1, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %2, %2, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %3, %3, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %4, %4, %5, %6, CTRL_ALU(6)
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 4)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 4)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 4)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %7, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %8, %3, 0x5410, %4, CTRL_WAIT(12, 6)
%endmacro

%macro Q20_P0_UNPACK_Q5K 0
    S_F2F_F16_F32       R92, R92, CTRL_WR(0, 4)
    S_F2F_F16_F32       R93, R93, CTRL_WR(1, 4)
    S_PRMT_I            R92, R92, 0x1010, R92, CTRL_WAIT(1, 1)
    S_PRMT_I            R93, R93, 0x1010, R93, CTRL_WAIT(2, 6)
    S_SHF_R_U32_2R      R168, RZ, 27, R80, CTRL_ALU(1)
    S_SHF_R_U32_2R      R169, RZ, 16, R80, CTRL_ALU(1)
    S_SHF_R_U32_I       R170, R80, 5, CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 26, R80, CTRL_ALU(1)
    S_SHF_R_U32_I       R172, R80, 15, CTRL_ALU(1)
    S_SHF_R_U32_I       R173, R80, 4, CTRL_ALU(1)
    S_SHF_R_U32_2R      R174, RZ, 27, R81, CTRL_ALU(1)
    S_SHF_R_U32_2R      R175, RZ, 16, R81, CTRL_ALU(6)
    S_LOP3_3I           R168, R168, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R172, R172, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R168, R169, 0x03e00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03e00000, R170, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R172, R173, 0x03e00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x03e00000, R174, LOP3_AB_OR_C, CTRL_ALU(6)
    S_HFMA2_R           R84, R168, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R85, R170, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R86, R172, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R87, R174, R92, R93, CTRL_ALU(6)
    S_SHF_R_U32_I       R168, R81, 5, CTRL_ALU(1)
    S_SHF_R_U32_2R      R169, RZ, 26, R81, CTRL_ALU(1)
    S_SHF_R_U32_I       R170, R81, 15, CTRL_ALU(1)
    S_SHF_R_U32_I       R171, R81, 4, CTRL_ALU(1)
    S_SHF_R_U32_2R      R172, RZ, 30, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 19, R82, CTRL_ALU(1)
    S_SHF_R_U32_I       R174, R82, 8, CTRL_ALU(1)
    S_SHF_R_U32_2R      R175, RZ, 29, R82, CTRL_ALU(6)
    S_LOP3_3I           R168, R168, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R172, R172, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R168, R169, 0x03e00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03e00000, R170, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R172, R173, 0x03e00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x03e00000, R174, LOP3_AB_OR_C, CTRL_ALU(6)
    S_HFMA2_R           R88, R168, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R89, R170, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R90, R172, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R91, R174, R92, R93, CTRL_ALU(6)
%endmacro

%macro Q20_P0_UNPACK_Q6K 0
    S_F2F_F16_F32       R92, R92, CTRL_WR(0, 4)
    S_F2F_F16_F32       R93, R93, CTRL_WR(1, 4)
    S_PRMT_I            R92, R92, 0x1010, R92, CTRL_WAIT(1, 1)
    S_PRMT_I            R93, R93, 0x1010, R93, CTRL_WAIT(2, 6)
    S_SHF_R_U32_2R      R168, RZ, 28, R80, CTRL_ALU(1)
    S_SHF_R_U32_2R      R169, RZ, 18, R80, CTRL_ALU(1)
    S_SHF_R_U32_I       R170, R80, 8, CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 30, R80, CTRL_ALU(1)
    S_SHF_R_U32_I       R172, R80, 20, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 12, R81, CTRL_ALU(1)
    S_SHF_R_U32_I       R174, R81, 2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R175, RZ, 24, R81, CTRL_ALU(6)
    S_LOP3_3I           R168, R168, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R172, R172, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R168, R169, 0x03f00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03f00000, R170, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R172, R173, 0x03f00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x03f00000, R174, LOP3_AB_OR_C, CTRL_ALU(6)
    S_HFMA2_R           R84, R168, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R85, R170, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R86, R172, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R87, R174, R92, R93, CTRL_ALU(6)
    S_SHF_R_U32_I       R168, R81, 14, CTRL_ALU(1)
    S_SHF_R_U32_I       R169, R81, 4, CTRL_ALU(1)
    S_SHF_R_U32_2R      R170, RZ, 28, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 18, R82, CTRL_ALU(1)
    S_SHF_R_U32_I       R172, R82, 8, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 30, R82, CTRL_ALU(1)
    S_SHF_R_U32_I       R174, R82, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R175, R80, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R176, R81, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R177, R82, 6,  CTRL_ALU(6)
    S_LOP3_3I           R168, R168, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R172, R172, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R168, R169, 0x03f00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03f00000, R170, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R172, R173, 0x03f00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x00300000, R174, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R174, R176, 0x00c00000, R174, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R174, R177, 0x03000000, R174, LOP3_AB_OR_C, CTRL_ALU(6)
    S_HFMA2_R           R88, R168, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R89, R170, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R90, R172, R92, R93, CTRL_ALU(1)
    S_HFMA2_R           R91, R174, R92, R93, CTRL_ALU(6)
%endmacro

%macro Q20_PROLOGUE_STAGE0_256x128 2
    ; Unpack X bounds predicates P3..P6 from R137 byte 0!
    Q20_S_R2P            R137, 0x78, CTRL_YLD(12)

    ; Zero OOB X staging registers ONCE (predicated LDG inside K-loop leaves them 0 forever!)
    S_MOV_I             R64, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R65, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R66, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R67, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R68, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R69, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R70, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R71, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R72, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R73, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R74, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R75, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R76, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R77, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R78, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R79, 0, CTRL_ALU(6), PRED_NP6

    ; Walk single X pointer R128:R129 across X0, X1, X2, X3 -> bar 0 (rd=5 before each step!)
    Q20_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    Q20_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    Q20_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    Q20_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    Q20_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT(32, 6)
    Q20_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(6)

%if %1 == 0
    ; F16: 2x coalesced LDG.E.128 -> R84..R91 (bar 1)
    Q20_S_LDG_E_128_CG   R84, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    Q20_S_LDG_E_128_CG   R88, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R130, R139, 64, R130, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R132, R139, 64, R132, CTRL_ALU(6)
    ; Store X -> Stage 0 (wait bar 0) & W -> Stage 0 (wait bar 1)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 1)
    S_STS_64            R141, 0x000, R84, CTRL_RD_WAIT(5, 2, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x100, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0x510, R90, CTRL_RD(5, 2)
%elif %1 == 1
    ; Q5K_SOA16: 1x coalesced LDG.E.128.EF -> R80..R83 (bar 1)
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R130, R139, 2048, R130, CTRL_WAIT(32, 1)
    ; Store X -> Stage 0 first (wait bar 0 -> frees bar 0 for Q20_P0_UNPACK_Q5K!)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    ; Wait W (bar 1), 1x SHFL.BFLY(1) -> sc=R92, bias=R93
    S_SHFL_BFLY         R94, R83, 1, CTRL_WR_WAIT(1, 2, 4)
    S_SEL_R             R92, R83, R94, P1, CTRL_WAIT(2, 1)
    S_SEL_R             R93, R94, R83, P1, CTRL_ALU(6)
    Q20_P0_UNPACK_Q5K
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
%elif %1 == 2
    ; Q6K_SOA16: 1x coalesced LDG.E.128.EF -> R80..R83 (bar 1, 0 SHFL!)
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R130, R139, 2048, R130, CTRL_WAIT(32, 1)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    S_IADD3_I           R92, R83, 0x4000, RZ, CTRL_WAIT(2, 6)
    S_LOP3_I            R92, R92, 0xffff8000, LOP3_AND, CTRL_ALU(6)
    S_FMUL_I            R93, R92, Q20_F32_NEG_1P5, CTRL_ALU(6)
    Q20_P0_UNPACK_Q6K
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
%else
    ; MXU (Unified Mixed): unpack W preds P3=is_f16, P4=is_q5, P5=half0 from R137.B1!
    Q20_S_R2P_B1         R137, 0x38, CTRL_YLD(12)
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_NP3
    Q20_S_LDG_E_128_CG   R84, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P3
    Q20_S_LDG_E_128_CG   R88, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R130, R139, R136, R130, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R132, R139, 64,   R132, CTRL_ALU(1)
    ; Store X -> Stage 0 first (wait bar 0 -> clears bar 0!)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    ; Wait W (bar 1); F16 warps (P3) skip quant unpack completely!
    S_BRA               %%mxu_p0_wsts, PRED_P3, CTRL_WAIT(2, 5)
    S_SHFL_BFLY         R94, R83, 1, CTRL_WR(1, 1)
    S_IADD3_I           R95, R83, 0x4000, RZ, CTRL_ALU(6)
    S_LOP3_I            R95, R95, 0xffff8000, LOP3_AND, CTRL_ALU(6)
    S_SEL_R             R92, R83, R94, P5, CTRL_WAIT(2, 1)
    S_SEL_R             R93, R94, R83, P5, CTRL_ALU(6)
    S_SEL_R             R92, R92, R95, P4, CTRL_ALU(1)
    S_FMUL_I            R95, R95, Q20_F32_NEG_1P5, CTRL_ALU(6)
    S_SEL_R             R93, R93, R95, P4, CTRL_ALU(6)
    Q20_P0_UNPACK_Q6K
%%mxu_p0_wsts:
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R145, 0x000, R88, CTRL_RD(5, 1)
    S_STS_64            R145, 0x410, R90, CTRL_RD(5, 2)
%endif

    ; Wait all STS.64 (bar 5), sync CTA, flip STS -> Stage 1, set R144 = +0x6100, load Slice 0 LDS!
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_I             R144, Q20_STAGE_STRIDE, CTRL_ALU(6)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_ALU(1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(1)
%if %1 == 3
    S_IADD3_R           R145, R145, R144, RZ, CTRL_ALU(1)
%endif
    S_LDS_128           R96, R142, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R104, R143, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R100, R142, 0x100, CTRL_WR(2, 1)
    S_LDS_128           R108, R143, (%2),  CTRL_WR(2, 2)
%endmacro

; Native Volta HMMA.884.F16.F16 256x128 K-loop (F16)
; Strict STEP0-only AUX (0 AUX after STEP1 except final @P0 BRA), F2F stall==4!
%macro Q20_KLOOP_256x128_F16 2
%2:
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    Q20_S_R2P            R137, 0x78, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISUB_R            R144, RZ, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x810, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x410, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x910, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x410 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x1020, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x820, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x1120, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x820 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R84, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_I   R130, R139, 64, R130, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R88, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_I   R132, R139, 64, R132, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x1830, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0xc30, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x1930, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0xc30 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x2040, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1040, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x2140, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1040 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x2850, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1450, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x2950, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1450 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 2)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x3060, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1860, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x3160, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1860 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x000, R84, CTRL_RD_WAIT(5, 2, 2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x100, R88, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x510, R90, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x3870, CTRL_WR_RD_WAIT(3, 5, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1c70, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x3970, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1c70 + %1), CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISUB_R            R142, R142, R144, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISUB_R            R143, R143, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_BAR_SYNC_DEFER CTRL_ALU(5)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x0, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x0, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x100, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x0 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(2, 0, 7, 4, 0)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

; Native Volta HMMA.884.F16.F16 256x128 K-loop (Q5K — Optimal Schedule)
; Strict STEP0-only AUX, F2F stall==4 sole-AUX (5c), ALL F2F gaps >= 25c, ALL LDG_W >= 263c!
%macro Q20_KLOOP_256x128_Q5K 2
%2:
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    Q20_S_R2P            R137, 0x78, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISUB_R            R144, RZ, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x810, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x410, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x910, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x410 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_I   R130, R139, 2048, R130, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x1020, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x820, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x1120, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x820 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x1830, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0xc30, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x1930, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0xc30 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHFL_BFLY         R94, R83, 1, CTRL_WR_WAIT(1, 2, 2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R168, RZ, 27, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R169, RZ, 16, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SEL_R             R92, R83, R94, P1, CTRL_WAIT(2, 1)
    S_SEL_R             R93, R94, R83, P1, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_F2F_F16_F32       R92, R92, CTRL_WR(1, 4)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_F2F_F16_F32       R93, R93, CTRL_WR(5, 4)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R170, R80, 5, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R171, RZ, 26, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R172, R80, 15, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x2040, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1040, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x2140, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1040 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_PRMT_I            R92, R92, 0x1010, R92, CTRL_WAIT(2, 1)
    S_PRMT_I            R93, R93, 0x1010, R93, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R173, R80, 4, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R174, RZ, 27, R81, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R175, RZ, 16, R81, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R168, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R170, R170, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R172, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R174, R174, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R169, 0x03e00000, R168, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R170, R171, 0x03e00000, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R173, 0x03e00000, R172, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R174, R175, 0x03e00000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x2850, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1450, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x2950, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1450 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R84, R168, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R85, R170, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R86, R172, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R87, R174, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R168, R81, 5, CTRL_ALU(1)
    S_SHF_R_U32_2R      R169, RZ, 26, R81, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R170, R81, 15, CTRL_ALU(1)
    S_SHF_R_U32_I       R171, R81, 4, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R172, RZ, 30, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 19, R82, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R174, R82, 8, CTRL_ALU(1)
    S_SHF_R_U32_2R      R175, RZ, 29, R82, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R168, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R172, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003e0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R169, 0x03e00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03e00000, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R173, 0x03e00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x03e00000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x3060, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1860, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x3160, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1860 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R88, R168, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R89, R170, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R90, R172, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R91, R174, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x3870, CTRL_WR_RD_WAIT(3, 5, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1c70, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x3970, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1c70 + %1), CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISUB_R            R142, R142, R144, CTRL_ALU(1)
    S_ISUB_R            R143, R143, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_BAR_SYNC_DEFER CTRL_ALU(5)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x0, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x0, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x100, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x0 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(2, 0, 7, 4, 0)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

; Native Volta HMMA.884.F16.F16 256x128 K-loop (Q6K — Optimal Schedule)
; Strict STEP0-only AUX, F2F stall==4 sole-AUX (5c), ALL F2F gaps >= 25c, ALL LDG_W >= 263c!
%macro Q20_KLOOP_256x128_Q6K 2
%2:
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    Q20_S_R2P            R137, 0x78, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISUB_R            R144, RZ, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x810, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x410, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x910, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x410 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_I   R130, R139, 2048, R130, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x1020, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x820, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x1120, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x820 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x1830, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0xc30, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x1930, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0xc30 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_I           R92, R83, 0x4000, RZ, CTRL_WAIT(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_I            R92, R92, 0xffff8000, LOP3_AND, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_FMUL_I            R93, R92, 0xbfc00000, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_F2F_F16_F32       R92, R92, CTRL_WR(1, 4)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_F2F_F16_F32       R93, R93, CTRL_WR(5, 4)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R168, RZ, 28, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R169, RZ, 18, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R170, R80, 8, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_PRMT_I            R92, R92, 0x1010, R92, CTRL_WAIT(2, 1)
    S_PRMT_I            R93, R93, 0x1010, R93, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x2040, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1040, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x2140, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1040 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R171, RZ, 30, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R172, R80, 20, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R173, RZ, 12, R81, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R174, R81, 2, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R175, RZ, 24, R81, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R168, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R172, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R169, 0x03f00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03f00000, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R173, 0x03f00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x03f00000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R84, R168, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R85, R170, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R86, R172, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x2850, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1450, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x2950, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1450 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R87, R174, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R168, R81, 14, CTRL_ALU(1)
    S_SHF_R_U32_I       R169, R81, 4, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R170, RZ, 28, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 18, R82, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R172, R82, 8, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 30, R82, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R174, R82, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R175, R80, 10, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R176, R81, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R177, R82, 6,  CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R168, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R172, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R169, 0x03f00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03f00000, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R173, 0x03f00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x00300000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R174, R176, 0x00c00000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R174, R177, 0x03000000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x3060, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1860, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x3160, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1860 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R88, R168, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R89, R170, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R90, R172, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R91, R174, R92, R93, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x3870, CTRL_WR_RD_WAIT(3, 5, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1c70, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x3970, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1c70 + %1), CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISUB_R            R142, R142, R144, CTRL_ALU(1)
    S_ISUB_R            R143, R143, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_BAR_SYNC_DEFER CTRL_ALU(5)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x0, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x0, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x100, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x0 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(2, 0, 7, 4, 0)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

; Native Volta HMMA.884.F16.F16 256x128 K-loop (MXU — Optimal Schedule)
; Strict STEP0-only AUX, F2F stall==4 sole-AUX (5c), ALL F2F gaps >= 25c, ALL LDG_W >= 263c!
%macro Q20_KLOOP_256x128_MXU 2
%2:
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    Q20_S_R2P_B1         R137, 0x38, CTRL_ALU(1)
    S_ISUB_R            R144, RZ, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x810, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x410, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x910, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x410 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R84, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P3
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R88, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P3
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_R2P            R137, 0x78, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R130, R139, R136, R130, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_I   R132, R139, 64, R132, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x1020, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x820, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x1120, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x820 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT(32, 2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_R2P_B1         R137, 0x38, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x1830, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0xc30, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x1930, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0xc30 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHFL_BFLY         R94, R83, 1, CTRL_WR_WAIT(1, 2, 2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_IADD3_I           R95, R83, 0x4000, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_I            R95, R95, 0xffff8000, LOP3_AND, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SEL_R             R92, R83, R94, P5, CTRL_WAIT(2, 1), PRED_NP3
    S_SEL_R             R93, R94, R83, P5, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SEL_R             R92, R92, R95, P4, CTRL_ALU(1)
    S_FMUL_I            R95, R95, 0xbfc00000, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SEL_R             R93, R93, R95, P4, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_F2F_F16_F32       R92, R92, CTRL_WR(1, 4), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_F2F_F16_F32       R93, R93, CTRL_WR(5, 4), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R168, RZ, 28, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x2040, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1040, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x2140, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1040 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_PRMT_I            R92, R92, 0x1010, R92, CTRL_WAIT(2, 1), PRED_NP3
    S_PRMT_I            R93, R93, 0x1010, R93, CTRL_WAIT(32, 2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R169, RZ, 18, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R170, R80, 8, CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 30, R80, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R172, R80, 20, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 12, R81, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R174, R81, 2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R175, RZ, 24, R81, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R168, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R172, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R169, 0x03f00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03f00000, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R173, 0x03f00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x03f00000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R84, R168, R92, R93, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R85, R170, R92, R93, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R86, R172, R92, R93, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x2850, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1450, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x2950, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1450 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R87, R174, R92, R93, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R168, R81, 14, CTRL_ALU(1)
    S_SHF_R_U32_I       R169, R81, 4, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_2R      R170, RZ, 28, R82, CTRL_ALU(1)
    S_SHF_R_U32_2R      R171, RZ, 18, R82, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R172, R82, 8, CTRL_ALU(1)
    S_SHF_R_U32_2R      R173, RZ, 30, R82, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R174, R82, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R175, R80, 10, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_SHF_R_U32_I       R176, R81, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R177, R82, 6,  CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R168, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R170, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R172, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R174, 0x000003f0, R138, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R168, R169, 0x03f00000, R168, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R170, R171, 0x03f00000, R170, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LOP3_3I           R172, R173, 0x03f00000, R172, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R174, R175, 0x00300000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R174, R176, 0x00c00000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LOP3_3I           R174, R177, 0x03000000, R174, LOP3_AB_OR_C, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x3060, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x1860, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x3160, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1860 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R88, R168, R92, R93, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R89, R170, R92, R93, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R90, R172, R92, R93, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HFMA2_R           R91, R174, R92, R93, CTRL_ALU(2), PRED_NP3
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 1, 2)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112, R142, 0x3870, CTRL_WR_RD_WAIT(3, 5, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120, R143, 0x1c70, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x3970, CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1c70 + %1), CTRL_WR_RD_WAIT(3, 5, 0, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x000, R84, CTRL_RD_WAIT(5, 2, 2)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R145, 0x000, R88, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_STS_64            R145, 0x410, R90, CTRL_RD(5, 2)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R145, R145, R144, RZ, CTRL_ALU(1)
    S_ISUB_R            R142, R142, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_ISUB_R            R143, R143, R144, CTRL_ALU(2)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    Q20_S_BAR_SYNC_DEFER CTRL_ALU(5)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96, R142, 0x0, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104, R143, 0x0, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x100, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x0 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(2, 0, 7, 4, 0)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

%macro Q20_KLOOP_HELPER_256x128 2
%2:
    Q20_S_R2P            R137, 0x78, CTRL_YLD(12)
    S_ISUB_R            R144, RZ, R144, CTRL_ALU(1)
    ; Walk single X pointer R128:R129 across X0..X3 -> bar 0
    Q20_S_LDG_E_128_CG   R64, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    Q20_S_LDG_E_128_CG   R68, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    Q20_S_LDG_E_128_CG   R72, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    S_IMAD_WIDE_U32_R   R128, R139, R134, R128, CTRL_WAIT(32, 6)
    Q20_S_LDG_E_128_CG   R76, R128, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    Q20_S_IADD3_CARRY_R  R128, P2, R128, R135, RZ, CTRL_WAIT(32, 6)
    Q20_S_IADD3_X_I      R129, R129, -1, RZ, P2, CTRL_ALU(6)

%if %1 == 0
    Q20_S_LDG_E_128_CG   R84, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    Q20_S_LDG_E_128_CG   R88, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R130, R139, 64, R130, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R132, R139, 64, R132, CTRL_ALU(6)
    ; Wait bar 0 (LDG_X) | bar 1 (LDG_W >=190c!) | bar 2 (Prologue LDS) BEFORE first STS!
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 1)
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x100, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0x510, R90, CTRL_RD(5, 2)
%elif %1 == 1
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R130, R139, 2048, R130, CTRL_WAIT(32, 1)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    S_SHFL_BFLY         R94, R83, 1, CTRL_WR(1, 4)
    S_SEL_R             R92, R83, R94, P1, CTRL_WAIT(2, 1)
    S_SEL_R             R93, R94, R83, P1, CTRL_ALU(6)
    Q20_P0_UNPACK_Q5K
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
%elif %1 == 2
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R130, R139, 2048, R130, CTRL_WAIT(32, 1)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    S_IADD3_I           R92, R83, 0x4000, RZ, CTRL_ALU(6)
    S_LOP3_I            R92, R92, 0xffff8000, LOP3_AND, CTRL_ALU(6)
    S_FMUL_I            R93, R92, Q20_F32_NEG_1P5, CTRL_ALU(6)
    Q20_P0_UNPACK_Q6K
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R141, 0x820, R88, CTRL_RD(5, 1)
    S_STS_64            R141, 0xc30, R90, CTRL_RD(5, 2)
%else
    Q20_S_R2P_B1         R137, 0x38, CTRL_YLD(12)
    Q20_S_LDG_E_128_CG   R80, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_NP3
    Q20_S_LDG_E_128_CG   R84, R130, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P3
    Q20_S_LDG_E_128_CG   R88, R132, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R130, R139, R136, R130, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R132, R139, 64,   R132, CTRL_ALU(1)
    S_STS_64            R140, 0x000, R64, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R140, 0x810, R66, CTRL_RD(5, 1)
    S_STS_64            R140, 0x200, R68, CTRL_RD(5, 1)
    S_STS_64            R140, 0xa10, R70, CTRL_RD(5, 1)
    S_STS_64            R140, 0x400, R72, CTRL_RD(5, 1)
    S_STS_64            R140, 0xc10, R74, CTRL_RD(5, 1)
    S_STS_64            R140, 0x600, R76, CTRL_RD(5, 1)
    S_STS_64            R140, 0xe10, R78, CTRL_RD(5, 2)
    S_BRA               %%mxu_hlp_wsts, PRED_P3, CTRL_ALU(5)
    S_SHFL_BFLY         R94, R83, 1, CTRL_WR(1, 1)
    S_IADD3_I           R95, R83, 0x4000, RZ, CTRL_ALU(6)
    S_LOP3_I            R95, R95, 0xffff8000, LOP3_AND, CTRL_ALU(6)
    S_SEL_R             R92, R83, R94, P5, CTRL_WAIT(2, 1)
    S_SEL_R             R93, R94, R83, P5, CTRL_ALU(6)
    S_SEL_R             R92, R92, R95, P4, CTRL_ALU(1)
    S_FMUL_I            R95, R95, Q20_F32_NEG_1P5, CTRL_ALU(6)
    S_SEL_R             R93, R93, R95, P4, CTRL_ALU(6)
    Q20_P0_UNPACK_Q6K
%%mxu_hlp_wsts:
    S_STS_64            R141, 0x000, R84, CTRL_RD(5, 1)
    S_STS_64            R141, 0x410, R86, CTRL_RD(5, 1)
    S_STS_64            R145, 0x000, R88, CTRL_RD(5, 1)
    S_STS_64            R145, 0x410, R90, CTRL_RD(5, 2)
%endif

    S_IADD3_R           R140, R140, R144, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R141, R141, R144, RZ, CTRL_ALU(1)
%if %1 == 3
    S_IADD3_R           R145, R145, R144, RZ, CTRL_ALU(1)
%endif
    S_IADD3_I           R146, R146, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

%macro Q20_BRANCH_DEAD_HALF_N 2
    S_ISETP_U32_I       CMP_GE, P2, R147, 128, CTRL_YLD(13)
    S_BRA               %%not_dead_half, PRED_NP2, CTRL_ALU(5)
%if %1 == 0
    S_SHL_I             R168, R152, 8, CTRL_ALU(6)
%else
    S_LOP3_I            R168, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R168, R168, 8, CTRL_ALU(6)
%endif
    S_IADD3_I           R168, R168, 128, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R168, R149, CTRL_YLD(13)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%%not_dead_half:
%endmacro

; Final-stage Drain Tail for 256x128 HMMA.884.F16.F16 (284 insns = 4.44 KiB!)
%macro Q20_TAIL_256x128 1
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112,   R142, 0x810, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120,   R143, 0x410, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x910, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x410 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,   R142, 0x1020, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104,   R143, 0x820, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x1120, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x820 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112,   R142, 0x1830, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120,   R143, 0xc30, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x1930, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0xc30 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,   R142, 0x2040, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104,   R143, 0x1040, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x2140, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1040 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112,   R142, 0x2850, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120,   R143, 0x1450, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x2950, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1450 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_LDS_128           R96,   R142, 0x3060, CTRL_WR_WAIT(2, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R104,   R143, 0x1860, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R100, R142, 0x3160, CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R108, R143, (0x1860 + %1), CTRL_WR(2, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, SASS_CTRL(4, 0, 7, 4, 0)
    Q20_S_HMMA_884_F16_RC 0,   0,  96, 104,   0, (CTRL_WAIT(4, 2) | CTRL_REUSE_AB)
    S_LDS_128           R112,   R142, 0x3870, CTRL_WR_WAIT(3, 16, 2)
    Q20_S_HMMA_884_F16_RC 1,   2,  96, 104,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4,  98, 104,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R120,   R143, 0x1c70, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,   6,  98, 104,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 100, 104,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R116, R142, 0x3970, CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  10, 100, 104,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 102, 104,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_LDS_128           R124, R143, (0x1c70 + %1), CTRL_WR(3, 2)
    Q20_S_HMMA_884_F16_RC 1,  14, 102, 104,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 102, 106,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 102, 106,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 100, 106,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 100, 106,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20,  98, 106,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22,  98, 106,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16,  96, 106,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18,  96, 106,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32,  96, 108,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34,  96, 108,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36,  98, 108,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38,  98, 108,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 100, 108,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 100, 108,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 102, 108,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 102, 108,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 102, 110,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 102, 110,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 100, 110,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 100, 110,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52,  98, 110,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54,  98, 110,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48,  96, 110,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50,  96, 110,  50, CTRL_ALU(4)
    Q20_S_HMMA_884_F16_RC 0,   0, 112, 120,   0, (CTRL_WAIT(8, 4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,   2, 112, 120,   2, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   4, 114, 120,   4, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,   6, 114, 120,   6, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,   8, 116, 120,   8, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  10, 116, 120,  10, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  12, 118, 120,  12, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  14, 118, 120,  14, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  28, 118, 122,  28, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  30, 118, 122,  30, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  24, 116, 122,  24, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  26, 116, 122,  26, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  20, 114, 122,  20, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  22, 114, 122,  22, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  16, 112, 122,  16, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  18, 112, 122,  18, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  32, 112, 124,  32, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  34, 112, 124,  34, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  36, 114, 124,  36, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  38, 114, 124,  38, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  40, 116, 124,  40, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  42, 116, 124,  42, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  44, 118, 124,  44, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  46, 118, 124,  46, (CTRL_ALU(4) | CTRL_REUSE_A)
    Q20_S_HMMA_884_F16_RC 0,  60, 118, 126,  60, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  62, 118, 126,  62, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  56, 116, 126,  56, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  58, 116, 126,  58, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  52, 114, 126,  52, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  54, 114, 126,  54, (CTRL_ALU(4) | CTRL_REUSE_B)
    Q20_S_HMMA_884_F16_RC 0,  48, 112, 126,  48, (CTRL_ALU(4) | CTRL_REUSE_AB)
    Q20_S_HMMA_884_F16_RC 1,  50, 112, 126,  50, CTRL_ALU(6)
    ; Drain tensor pipeline (>= 24c) + CTA barrier before epilogue reuses SMEM!
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_WAIT(28, 10)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro


; ============================================================================
; SECTION 3: VERIFIED 1-WAY (0 BANK CONFLICT) h884 256x128 EPILOGUES & SK REDUCTION
;   All epilogues preserve R147..R167 (persistent HSK state) & R178..R181 (SP-TP)!
; ============================================================================

; Shared 1-way 32-KiB SMEM stage helper (2 passes x 128 rows x 128 FP16 = 256B/row)
; Precomputes:
;   R72 = warp_n_hi (0..1)
;   R79 = n_base + warp*16
;   R112..R119 = 8 STS.64 base offsets for (r5<<2)|(r1<<1)|r4
;   R120..R127 = 8 LDS.64 base offsets for hi8*4 + m (hi8=0..1, m=0..3)
; args: %1 = is_dual (0=single 128 cols; 1=dual [64 gate | 64 up] SK partial)
%macro Q20_EP_STAGE_PRECOMP_256x128 1
    S_SHF_R_U32_I       R71, R147, 5, CTRL_ALU(1)                   ; warp (0..7)
    S_LOP3_I            R70, R147, 31, LOP3_AND, CTRL_ALU(6)        ; lane (0..31)
    S_SHF_R_U32_I       R72, R71, 2, CTRL_ALU(1)                    ; warp_n_hi (0..1)
    S_SHF_R_U32_I       R73, R71, 1, CTRL_ALU(1)
    S_LOP3_I            R74, R71, 1, LOP3_AND, CTRL_ALU(6)          ; warp_m (0..1)
    S_LOP3_I            R73, R73, 1, LOP3_AND, CTRL_ALU(1)          ; warp_n_lo (0..1)

    ; Extract lane bits: l0, l1, l2, l3, l4
    S_LOP3_I            R75, R70, 1, LOP3_AND, CTRL_ALU(1)          ; l0
    S_SHF_R_U32_I       R76, R70, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R77, R70, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R78, R70, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R168, R70, 4, CTRL_ALU(6)
    S_LOP3_I            R76, R76, 1, LOP3_AND, CTRL_ALU(1)          ; l1
    S_LOP3_I            R77, R77, 1, LOP3_AND, CTRL_ALU(1)          ; l2
    S_LOP3_I            R78, R78, 1, LOP3_AND, CTRL_ALU(1)          ; l3
    S_LOP3_I            R168, R168, 1, LOP3_AND, CTRL_ALU(6)        ; l4

    ; r_loc (R169) = warp_n_lo*64 + l4*16 + l2*8 + l1*2 + l0
    ; sw    (R170) = l0 | (l1 << 2) | (l2 << 3)
    ; c8_0  (R171) = warp_m*(16 or 8) + l3*2
    S_IMAD_I            R169, R73, 64, R75, CTRL_ALU(1)
    S_IMAD_I            R170, R76, 4,  R75, CTRL_ALU(1)
%if %1 == 0
    S_IMAD_I            R171, R74, 16, RZ,  CTRL_ALU(6)
%else
    S_IMAD_I            R171, R74, 8,  RZ,  CTRL_ALU(6)
%endif
    S_IMAD_I            R169, R76, 2,  R169, CTRL_ALU(1)
    S_IMAD_I            R170, R77, 8,  R170, CTRL_ALU(1)            ; sw
    S_IMAD_I            R171, R78, 2,  R171, CTRL_ALU(6)            ; c8_0
    S_IMAD_I            R169, R77, 8,  R169, CTRL_ALU(6)
    S_IMAD_I            R169, R168, 16, R169, CTRL_ALU(6)           ; r_loc
    S_SHL_I             R169, R169, 8, CTRL_ALU(6)                  ; r_loc * 256

    ; 8 STS.64 bases R112..R119 for idx = (r5<<2)|(r1<<1)|r4
    %assign _idx 0
    %rep 8
        %if %1 == 0
            %assign _d (((_idx >> 2) & 1)*8 + ((_idx >> 1) & 1)*4 + (_idx & 1))
        %else
            %assign _d (((_idx >> 2) & 1)*16 + ((_idx >> 1) & 1)*4 + (_idx & 1))
        %endif
        S_IADD3_I       R172, R171, _d, RZ, CTRL_ALU(6)
        S_LOP3_R        R172, R172, R170, LOP3_XOR, CTRL_ALU(6)
        S_IMAD_I        (R112 + _idx), R172, 8, R169, CTRL_ALU(1)
        %assign _idx (_idx + 1)
    %endrep

    ; 8 LDS.64 bases R120..R127 for (hi8 in 0..1, m in 0..3):
    ; row = warp*16 + hi8*8 + m -> sw = (m&1) | ((m&2)<<1) | (hi8<<3)
    S_SHL_I             R172, R71, 12, CTRL_ALU(6)                  ; (warp*16)*256
    %assign _hi8 0
    %rep 2
        %assign _m 0
        %rep 4
            %assign _sw ((_m & 1) | ((_m & 2) << 1) | (_hi8 << 3))
            S_LOP3_I    R173, R70, _sw, LOP3_XOR, CTRL_ALU(6)
            S_IADD3_I   R174, R172, ((_hi8*8 + _m) * 256), RZ, CTRL_ALU(6)
            S_IMAD_I    (R120 + _hi8*4 + _m), R173, 8, R174, CTRL_ALU(1)
            %assign _m (_m + 1)
        %endrep
        %assign _hi8 (_hi8 + 1)
    %endrep

    S_IMAD_I            R79, R71, 16, R67, CTRL_ALU(6)              ; n_base + warp*16
%endmacro

; Emit 32x 1-way STS.64 of R0..R63 under PRED_P0!
%macro Q20_EP_EMIT_32_STS64 0
    %assign _idx 0
    %rep 8
        %assign _r5 ((_idx >> 2) & 1)
        %assign _r1 ((_idx >> 1) & 1)
        %assign _r4 (_idx & 1)
        %assign _r3 0
        %rep 2
            %assign _r2 0
            %rep 2
                %assign _reg ((_r5 << 5) | (_r4 << 4) | (_r3 << 3) | (_r2 << 2) | (_r1 << 1))
                %assign _imm ((_r3 * 32 + _r2 * 4) * 256)
                %if _idx == 7 && _r3 == 1 && _r2 == 1
                    S_STS_64 (R112 + _idx), _imm, _reg, CTRL_RD(5, 2), PRED_P0
                %else
                    S_STS_64 (R112 + _idx), _imm, _reg, CTRL_RD(5, 1), PRED_P0
                %endif
                %assign _r2 (_r2 + 1)
            %endrep
            %assign _r3 (_r3 + 1)
        %endrep
        %assign _idx (_idx + 1)
    %endrep
%endmacro

; Epilogue A: 1-Way FP32 SMEM-Staged 256x128 (ONLY 2 PASSES x 32 STS.64, converts FP16->FP32 on readback!)
;   Supports Single-GEMM FP32 (is_dual=0) AND Dual-GEMM Partial FP32 [64 gate|64 up] (is_dual=1)!
;   Inputs (R147 = tid preserved; clobbers R64..R145, R168..R177):
;     R64:R65 = dst_base_va (row 0, col 0 of this 256x128 tile)
;     R66     = row_stride_bytes (ldY * 4, or 512 for partial slot)
;     R67     = n_base (bn * 256, or 0 for partial slot)
;     R68     = n_limit (B, or B - bn * 256 for partial slot)
;     P5      = (out_flag == 1 residual add) [ignored if support_res == 0]
;   args: %1 = is_dual (0 or 1), %2 = support_res (0 or 1), %3 = unique_lbl
%macro Q20_EPILOGUE_FP32_256x128 3
    Q20_EP_STAGE_PRECOMP_256x128 %1

    ; Add lane*16 byte offset to FP32 dst_base_va (R64:R65) once!
    S_SHL_I             R168, R70, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R168, 1, R64, CTRL_ALU(1)

    ; 2 passes (p = 0..1): warp_n_hi == p active (128 rows x 128 FP16 = 32 KiB)
    %assign _p 0
    %rep 2
        %if _p == 0
            S_ISETP_U32_I CMP_EQ, P0, R72, _p, CTRL_YLD(13)
        %else
            S_ISETP_U32_I CMP_EQ, P0, R72, _p, CTRL_WAIT_YLD(32, 13)
        %endif

        Q20_EP_EMIT_32_STS64
        S_BAR_SYNC      CTRL_WAIT(32, 6)

        ; 4 sub-batches x 4 rows = 16 rows/warp (unpack FP16->FP32 via HADD2.F32 -> STG.E.128!)
        %assign _g 0
        %rep 4
            %assign _hi8 (_g >> 1)
            %assign _m4  ((_g & 1) * 4)
            %assign _lb  (R120 + _hi8 * 4)
            %if _g > 0
                S_LDS_64 R96,  (_lb + 0), (_m4 * 256), CTRL_WR_WAIT(0, 32, 1)
            %else
                S_LDS_64 R96,  (_lb + 0), (_m4 * 256), CTRL_WR(0, 1)
            %endif
            S_LDS_64    R100, (_lb + 1), (_m4 * 256), CTRL_WR(0, 1)
            S_LDS_64    R104, (_lb + 2), (_m4 * 256), CTRL_WR(1, 1)
            S_LDS_64    R108, (_lb + 3), (_m4 * 256), CTRL_WR(1, 2)

            S_IADD3_I   R168, R79, (_p*128 + _hi8*8 + _m4 + 0), RZ, CTRL_ALU(1)
            S_IADD3_I   R169, R79, (_p*128 + _hi8*8 + _m4 + 1), RZ, CTRL_ALU(1)
            S_IADD3_I   R170, R79, (_p*128 + _hi8*8 + _m4 + 2), RZ, CTRL_ALU(1)
            S_IADD3_I   R171, R79, (_p*128 + _hi8*8 + _m4 + 3), RZ, CTRL_ALU(6)

            S_ISETP_U32_R CMP_LT, P0, R168, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P1, R169, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P2, R170, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P3, R171, R68, CTRL_ALU(1)

            S_IMAD_WIDE_U32_R R128, R168, R66, R64, CTRL_WAIT(32, 1)
            S_IMAD_WIDE_U32_R R130, R169, R66, R64, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R132, R170, R66, R64, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R134, R171, R66, R64, CTRL_ALU(6)

            ; Unpack 4 rows x 4 FP16 -> 16 FP32 in-place in R96..R111 (wait LDS bars 0+1 = mask 3!)
            S_F16_TO_F32_H1 R99,  R97,  CTRL_WAIT(3, 1)
            S_F16_TO_F32_H0 R98,  R97,  CTRL_ALU(1)
            S_F16_TO_F32_H1 R97,  R96,  CTRL_ALU(1)
            S_F16_TO_F32_H0 R96,  R96,  CTRL_ALU(1)
            S_F16_TO_F32_H1 R103, R101, CTRL_ALU(1)
            S_F16_TO_F32_H0 R102, R101, CTRL_ALU(1)
            S_F16_TO_F32_H1 R101, R100, CTRL_ALU(1)
            S_F16_TO_F32_H0 R100, R100, CTRL_ALU(1)
            S_F16_TO_F32_H1 R107, R105, CTRL_ALU(1)
            S_F16_TO_F32_H0 R106, R105, CTRL_ALU(1)
            S_F16_TO_F32_H1 R105, R104, CTRL_ALU(1)
            S_F16_TO_F32_H0 R104, R104, CTRL_ALU(1)
            S_F16_TO_F32_H1 R111, R109, CTRL_ALU(1)
            S_F16_TO_F32_H0 R110, R109, CTRL_ALU(1)
            S_F16_TO_F32_H1 R109, R108, CTRL_ALU(1)
            S_F16_TO_F32_H0 R108, R108, CTRL_ALU(9)

            %if %2 != 0
                S_BRA   .%3_st_%[_p]_%[_g], PRED_NP5, CTRL_ALU(5)
                S_LDG_E_128 R80, R128, 0, CTRL_WR(2, 1), PRED_P0
                S_LDG_E_128 R84, R130, 0, CTRL_WR(2, 1), PRED_P1
                S_LDG_E_128 R88, R132, 0, CTRL_WR(3, 1), PRED_P2
                S_LDG_E_128 R92, R134, 0, CTRL_WR(3, 2), PRED_P3
                S_FADD_R R96,  R96,  R80, CTRL_WAIT(4, 1), PRED_P0
                S_FADD_R R97,  R97,  R81, CTRL_ALU(1), PRED_P0
                S_FADD_R R98,  R98,  R82, CTRL_ALU(1), PRED_P0
                S_FADD_R R99,  R99,  R83, CTRL_ALU(1), PRED_P0
                S_FADD_R R100, R100, R84, CTRL_ALU(1), PRED_P1
                S_FADD_R R101, R101, R85, CTRL_ALU(1), PRED_P1
                S_FADD_R R102, R102, R86, CTRL_ALU(1), PRED_P1
                S_FADD_R R103, R103, R87, CTRL_ALU(1), PRED_P1
                S_FADD_R R104, R104, R88, CTRL_WAIT(8, 1), PRED_P2
                S_FADD_R R105, R105, R89, CTRL_ALU(1), PRED_P2
                S_FADD_R R106, R106, R90, CTRL_ALU(1), PRED_P2
                S_FADD_R R107, R107, R91, CTRL_ALU(1), PRED_P2
                S_FADD_R R108, R108, R92, CTRL_ALU(1), PRED_P3
                S_FADD_R R109, R109, R93, CTRL_ALU(1), PRED_P3
                S_FADD_R R110, R110, R94, CTRL_ALU(1), PRED_P3
                S_FADD_R R111, R111, R95, CTRL_ALU(6), PRED_P3
.%3_st_%[_p]_%[_g]:
            %endif

            %if _g == 3 && _p == 0
                S_BAR_SYNC CTRL_ALU(6)
            %endif
            S_STG_E_128 R128, 0, R96,  CTRL_RD(5, 1), PRED_P0
            S_STG_E_128 R130, 0, R100, CTRL_RD(5, 1), PRED_P1
            S_STG_E_128 R132, 0, R104, CTRL_RD(5, 1), PRED_P2
            S_STG_E_128 R134, 0, R108, CTRL_RD(5, 2), PRED_P3
            %assign _g (_g + 1)
        %endrep
        %assign _p (_p + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

; Epilogue B: 1-Way Direct FP16 SMEM-Staged 256x128 (ZERO F2F! ZERO PRMT! 2 Passes x 32 STS.64!)
;   Used by Single-GEMM out_flag == 2 (gdn_qkv_gate -> FP16 buf_a & FP16 buf_c)!
;   Inputs (R147 = tid preserved):
;     R64:R65 = dst_f16_base_va
;     R66     = row_stride_bytes (ldY * 2)
;     R67     = n_base (bn * 256)
;     R68     = n_limit (B)
%macro Q20_EPILOGUE_FP16_256x128 0
    Q20_EP_STAGE_PRECOMP_256x128 0

    ; Add lane*8 byte offset to FP16 dst_f16_base_va (R64:R65) once!
    S_SHL_I             R168, R70, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R168, 1, R64, CTRL_ALU(1)

    %assign _p 0
    %rep 2
        %if _p == 0
            S_ISETP_U32_I CMP_EQ, P0, R72, _p, CTRL_YLD(13)
        %else
            S_ISETP_U32_I CMP_EQ, P0, R72, _p, CTRL_WAIT_YLD(32, 13)
        %endif

        Q20_EP_EMIT_32_STS64
        S_BAR_SYNC      CTRL_WAIT(32, 6)

        %assign _g 0
        %rep 4
            %assign _hi8 (_g >> 1)
            %assign _m4  ((_g & 1) * 4)
            %assign _lb  (R120 + _hi8 * 4)
            %if _g > 0
                S_LDS_64 R96,  (_lb + 0), (_m4 * 256), CTRL_WR_WAIT(0, 32, 1)
            %else
                S_LDS_64 R96,  (_lb + 0), (_m4 * 256), CTRL_WR(0, 1)
            %endif
            S_LDS_64    R98,  (_lb + 1), (_m4 * 256), CTRL_WR(0, 1)
            S_LDS_64    R100, (_lb + 2), (_m4 * 256), CTRL_WR(1, 1)
            S_LDS_64    R102, (_lb + 3), (_m4 * 256), CTRL_WR(1, 2)

            S_IADD3_I   R168, R79, (_p*128 + _hi8*8 + _m4 + 0), RZ, CTRL_ALU(1)
            S_IADD3_I   R169, R79, (_p*128 + _hi8*8 + _m4 + 1), RZ, CTRL_ALU(1)
            S_IADD3_I   R170, R79, (_p*128 + _hi8*8 + _m4 + 2), RZ, CTRL_ALU(1)
            S_IADD3_I   R171, R79, (_p*128 + _hi8*8 + _m4 + 3), RZ, CTRL_ALU(6)

            S_ISETP_U32_R CMP_LT, P0, R168, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P1, R169, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P2, R170, R68, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P3, R171, R68, CTRL_ALU(1)

            S_IMAD_WIDE_U32_R R128, R168, R66, R64, CTRL_WAIT(32, 1)
            S_IMAD_WIDE_U32_R R130, R169, R66, R64, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R132, R170, R66, R64, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R134, R171, R66, R64, CTRL_ALU(6)

            %if _g == 3 && _p == 0
                S_BAR_SYNC CTRL_WAIT(3, 6)
            %else
                S_NOP   CTRL_WAIT(3, 1)
            %endif

            ; Normal write-back STG.E.64 (L2-hot for conv4 / norm_gate!)
            S_STG_E_64  R128, 0, R96,  CTRL_RD(5, 1), PRED_P0
            S_STG_E_64  R130, 0, R98,  CTRL_RD(5, 1), PRED_P1
            S_STG_E_64  R132, 0, R100, CTRL_RD(5, 1), PRED_P2
            S_STG_E_64  R134, 0, R102, CTRL_RD(5, 2), PRED_P3
            %assign _g (_g + 1)
        %endrep
        %assign _p (_p + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

; Epilogue C: 1-Way Dual-GEMM 256x(64 gate + 64 up) In-Register FP32 SwiGLU -> FP16 (1 SINGLE PASS!)
;   Inputs (R147 = tid preserved; clobbers R0..R63, R64..R145, R168..R177):
;     R64:R65 = out_f16_base_va (row 0, col 0 of this 256x64 tile)
;     R66     = row_stride_bytes (ldY * 2)
;     R67     = n_base (bn * 256)
;     R68     = n_limit (B)
%macro Q20_EPILOGUE_DUAL_SWIGLU_256x64 0
    ; 1. Unpack FP16x2 (gate=R[2g..2g+1], up=R[2g+32..2g+33]) -> exact FP32 SwiGLU -> pack FP16x2 in R0..R31!
    %assign _g 0
    %rep 16
        S_F16_TO_F32_H0 R80, (_g*2 + 0),  CTRL_ALU(1)
        S_F16_TO_F32_H1 R81, (_g*2 + 0),  CTRL_ALU(1)
        S_F16_TO_F32_H0 R82, (_g*2 + 1),  CTRL_ALU(1)
        S_F16_TO_F32_H1 R83, (_g*2 + 1),  CTRL_ALU(1)
        S_F16_TO_F32_H0 R84, (_g*2 + 32), CTRL_ALU(1)
        S_F16_TO_F32_H1 R85, (_g*2 + 32), CTRL_ALU(1)
        S_F16_TO_F32_H0 R86, (_g*2 + 33), CTRL_ALU(1)
        S_F16_TO_F32_H1 R87, (_g*2 + 33), CTRL_ALU(9)
        Q20_SWIGLU_PACK4_F16 R80, R81, R82, R83, R84, R85, R86, R87, R88, R89, R90, R91, (_g*2 + 0), (_g*2 + 1)
        %assign _g (_g + 1)
    %endrep

    ; 2. 1-way 8B-XOR SMEM layout: 256 rows x 128 B = 32 KiB (1 SINGLE PASS! ONLY 16x STS.64!)
    S_SHF_R_U32_I       R71, R147, 5, CTRL_ALU(1)                   ; warp (0..7)
    S_LOP3_I            R70, R147, 31, LOP3_AND, CTRL_ALU(6)        ; lane (0..31)
    S_SHF_R_U32_I       R72, R71, 1, CTRL_ALU(1)                    ; warp_n (0..3)
    S_LOP3_I            R73, R71, 1, LOP3_AND, CTRL_ALU(1)          ; warp_m (0..1)

    S_LOP3_I            R75, R70, 1, LOP3_AND, CTRL_ALU(1)          ; l0
    S_SHF_R_U32_I       R76, R70, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R77, R70, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R78, R70, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R168, R70, 4, CTRL_ALU(6)
    S_LOP3_I            R76, R76, 1, LOP3_AND, CTRL_ALU(1)          ; l1
    S_LOP3_I            R77, R77, 1, LOP3_AND, CTRL_ALU(1)          ; l2
    S_LOP3_I            R78, R78, 1, LOP3_AND, CTRL_ALU(1)          ; l3
    S_LOP3_I            R168, R168, 1, LOP3_AND, CTRL_ALU(6)        ; l4

    ; r_loc (R169) = warp_n*64 + l4*16 + l2*8 + l1*2 + l0
    ; sw    (R170) = l0 | (l1 << 2) | (l2 << 3)
    ; c8_0  (R171) = warp_m*8 + l3*2
    S_IMAD_I            R169, R72, 64, R75, CTRL_ALU(1)
    S_IMAD_I            R170, R76, 4,  R75, CTRL_ALU(1)
    S_IMAD_I            R171, R73, 8,  RZ,  CTRL_ALU(6)
    S_IMAD_I            R169, R76, 2,  R169, CTRL_ALU(1)
    S_IMAD_I            R170, R77, 8,  R170, CTRL_ALU(1)
    S_IMAD_I            R171, R78, 2,  R171, CTRL_ALU(6)
    S_IMAD_I            R169, R77, 8,  R169, CTRL_ALU(6)
    S_IMAD_I            R169, R168, 16, R169, CTRL_ALU(6)
    S_SHL_I             R169, R169, 7, CTRL_ALU(6)                  ; r_loc * 128

    ; 4 STS.64 bases R112..R115 for idx = (r1<<1)|r4 -> c8_delta = 4*r1 + r4
    %assign _idx 0
    %rep 4
        %assign _d (((_idx >> 1) & 1)*4 + (_idx & 1))
        S_IADD3_I       R172, R171, _d, RZ, CTRL_ALU(6)
        S_LOP3_R        R172, R172, R170, LOP3_XOR, CTRL_ALU(6)
        S_IMAD_I        (R112 + _idx), R172, 8, R169, CTRL_ALU(1)
        %assign _idx (_idx + 1)
    %endrep

    ; 16x 1-way STS.64 of R0..R31 into SMEM [0..0x7FFF]
    %assign _idx 0
    %rep 4
        %assign _r1 ((_idx >> 1) & 1)
        %assign _r4 (_idx & 1)
        %assign _r3 0
        %rep 2
            %assign _r2 0
            %rep 2
                %assign _reg ((_r4 << 4) | (_r3 << 3) | (_r2 << 2) | (_r1 << 1))
                %assign _imm ((_r3 * 32 + _r2 * 4) * 128)
                %if _idx == 3 && _r3 == 1 && _r2 == 1
                    S_STS_64 (R112 + _idx), _imm, _reg, CTRL_RD(5, 2)
                %else
                    S_STS_64 (R112 + _idx), _imm, _reg, CTRL_RD(5, 1)
                %endif
                %assign _r2 (_r2 + 1)
            %endrep
            %assign _r3 (_r3 + 1)
        %endrep
        %assign _idx (_idx + 1)
    %endrep

    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; 3. Readback 256 rows x 128 B = 32 rows/warp (hw=lane>>4, c8=lane&15):
    ; row = warp*32 + q*8 + k*2 + hw -> sw(row) = hw | ((k&1)<<2) | ((q&1)<<3)
    ; Precompute 4 LDS.64 bases R120..R123 for (q_bit = q&1, k_bit = k&1):
    S_LOP3_I            R168, R70, 15, LOP3_AND, CTRL_ALU(1)        ; c8 = lane & 15
    S_SHF_R_U32_I       R169, R70, 4, CTRL_ALU(6)                   ; hw = lane >> 4 (0..1)
    S_SHL_I             R170, R71, 12, CTRL_ALU(1)                  ; (warp*32)*128
    S_SHL_I             R171, R169, 7, CTRL_ALU(6)                  ; hw * 128
    S_IADD3_R           R170, R170, R171, RZ, CTRL_ALU(6)           ; (warp*32 + hw)*128

    %assign _qb 0
    %rep 2
        %assign _kb 0
        %rep 2
            S_LOP3_I    R172, R169, ((_qb << 3) | (_kb << 2)), LOP3_OR, CTRL_ALU(6)
            S_LOP3_R    R172, R168, R172, LOP3_XOR, CTRL_ALU(6)
            S_IMAD_I    (R120 + _qb*2 + _kb), R172, 8, R170, CTRL_ALU(6)
            %if (_qb*8 + _kb*2) > 0
                S_IADD3_I (R120 + _qb*2 + _kb), (R120 + _qb*2 + _kb), ((_qb*8 + _kb*2) * 128), RZ, CTRL_ALU(1)
            %endif
            %assign _kb (_kb + 1)
        %endrep
        %assign _qb (_qb + 1)
    %endrep

    ; Add c8*8 byte offset to out_f16_base_va (R64:R65) once!
    S_SHL_I             R168, R168, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R168, 1, R64, CTRL_ALU(1)
    S_IMAD_I            R79, R71, 32, R67, CTRL_ALU(6)
    S_IADD3_R           R79, R79, R169, RZ, CTRL_ALU(6)             ; n_base + warp*32 + hw

    ; 4 groups (q = 0..3) x 4 rows (k = 0..3) = 16 STG.E.64/thread!
    %assign _q 0
    %rep 4
        %assign _qb (_q & 1)
        %assign _q2 ((_q >> 1) * 16 * 128)
        %assign _l0 (R120 + _qb*2 + 0)
        %assign _l1 (R120 + _qb*2 + 1)
        %if _q > 0
            S_LDS_64    R96,  _l0, (_q2 + 0),   CTRL_WR_WAIT(0, 32, 1)
        %else
            S_LDS_64    R96,  _l0, (_q2 + 0),   CTRL_WR(0, 1)
        %endif
        S_LDS_64        R98,  _l1, (_q2 + 0),   CTRL_WR(0, 1)
        S_LDS_64        R100, _l0, (_q2 + 512), CTRL_WR(1, 1)
        S_LDS_64        R102, _l1, (_q2 + 512), CTRL_WR(1, 2)

        S_IADD3_I       R168, R79, (_q*8 + 0), RZ, CTRL_ALU(1)
        S_IADD3_I       R169, R79, (_q*8 + 2), RZ, CTRL_ALU(1)
        S_IADD3_I       R170, R79, (_q*8 + 4), RZ, CTRL_ALU(1)
        S_IADD3_I       R171, R79, (_q*8 + 6), RZ, CTRL_ALU(6)

        S_ISETP_U32_R   CMP_LT, P0, R168, R68, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P1, R169, R68, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P2, R170, R68, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P3, R171, R68, CTRL_ALU(1)

        S_IMAD_WIDE_U32_R R112, R168, R66, R64, CTRL_WAIT(32, 1)
        S_IMAD_WIDE_U32_R R114, R169, R66, R64, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R116, R170, R66, R64, CTRL_ALU(1)
        S_IMAD_WIDE_U32_R R118, R171, R66, R64, CTRL_ALU(6)

        S_NOP           CTRL_WAIT(3, 1)
        S_STG_E_64      R112, 0, R96,  CTRL_RD(5, 1), PRED_P0
        S_STG_E_64      R114, 0, R98,  CTRL_RD(5, 1), PRED_P1
        S_STG_E_64      R116, 0, R100, CTRL_RD(5, 1), PRED_P2
        S_STG_E_64      R118, 0, R102, CTRL_RD(5, 2), PRED_P3
        %assign _q (_q + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%endmacro


%macro Q20_SK_COMPUTE_CTAS 0
    Q20_RCP_U32          R110, R166                                  ; rcp(W_sk)
    S_IMAD_R            R111, R104, R105, RZ, CTRL_ALU(6)           ; x_first = t_sk * K_steps
    S_IADD3_R           R112, R111, R105, RZ, CTRL_ALU(1)           ; x_last + 1 = (t_sk+1) * K_steps
    S_IADD3_I           R111, R111, 1, RZ, CTRL_ALU(6)              ; x_first + 1
    S_IMAD_R            R111, R111, R109, RZ, CTRL_ALU(1)
    S_IMAD_R            R112, R112, R109, RZ, CTRL_ALU(6)
    S_IADD3_I           R111, R111, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R112, R112, -1, RZ, CTRL_ALU(6)
    Q20_EXACT_DIV_U32    R106, R111, R166, R110, R113, R114          ; c_first
    Q20_EXACT_DIV_U32    R107, R112, R166, R110, R113, R114          ; c_last
    S_ISUB_R            R108, R107, R106, CTRL_ALU(6)
    S_IADD3_I           R108, R108, 1, RZ, CTRL_ALU(6)              ; n_ctas = c_last - c_first + 1
%endmacro

%macro Q20_SK_ATOMIC_ARRIVE 1
    S_NOP               CTRL_WAIT(32, 1)                            ; drain THIS warp's partial STG rd_bar 5
    Q20_S_MEMBAR_ALL_GPU CTRL_ALU(5)                                 ; flush THIS warp's partial writes to L2 BEFORE BAR.SYNC!
    S_ERRBAR            CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)                                 ; ALL 8 warps' partials globally visible in L2 BEFORE Warp 0 ATOMG!
    S_ISETP_U32_I       CMP_EQ, P1, R147, 0, CTRL_YLD(13)           ; P1 = (tid == 0)
    S_MOV_I             R98, 1, CTRL_ALU(6)
    Q20_S_ATOMG_ADD_GPU  R99, R96, R98, CTRL_WR(0, 4), PRED_P1    ; old = atomicAdd(&ctr[t_sk], 1)
    S_MOV_I             R100, 0, CTRL_WAIT(1, 6)
    S_STS               R100, 0, R99, CTRL_RD(5, 2), PRED_P1       ; broadcast old via SMEM[0]
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS               R99, R100, 0, CTRL_WR(0, 4)
    S_IADD3_I           R99, R99, 1, RZ, CTRL_WAIT(1, 6)          ; arrived = old + 1
    S_ISETP_U32_R       CMP_EQ, P0, R99, R108, CTRL_YLD(13)        ; P0 = (arrived == n_ctas)
    S_BRA               %1, PRED_NP0, CTRL_ALU(5)                   ; non-last CTA exits immediately!
    ; LAST CTA: self-reset sk_ctr_va[t_sk] = 0 (GPU scope) + L1 invalidate + BAR.SYNC!
    Q20_S_STG_E_STRONG_GPU R96, RZ, CTRL_RD(5, 2), PRED_P1
    S_CCTL_IVALL        CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

%macro Q20_SP_INIT 4
    S_MOV_R             R179, R168, CTRL_ALU(1)                     ; save M_tiles
    S_MOV_C0            R180, %3, CTRL_ALU(1)                       ; my_rank (0 or 1)
    S_MOV_I             R178, 0, CTRL_ALU(1)                        ; sp_flags = 0
    S_MOV_I             R181, 0, CTRL_ALU(1)                        ; expected_ag = 0
    S_MOV_C0            R170, %1, CTRL_ALU(1)                       ; ag_flag_va_lo
    S_MOV_C0            R171, (%1 + 4), CTRL_ALU(1)                 ; ag_flag_va_hi
    S_MOV_C0            R172, 0x178, CTRL_ALU(1)                    ; state_va_lo
    S_MOV_C0            R173, 0x17c, CTRL_ALU(6)                    ; state_va_hi
    S_LOP3_R            R174, R170, R171, LOP3_OR, CTRL_ALU(1)      ; ag_flag_va != 0?
    S_LOP3_R            R175, R172, R173, LOP3_OR, CTRL_ALU(6)      ; state_va != 0?
    S_ISETP_U32_I       CMP_EQ, P0, R174, 0, CTRL_YLD(13)
    S_BRA               .%4_off, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R175, 0, CTRL_YLD(13)
    S_BRA               .%4_off, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R151, 2, CTRL_YLD(13)           ; require N_tiles == 2!
    S_BRA               .%4_off, PRED_P0, CTRL_ALU(5)
    ; SP-TP ACTIVE: load ce_call_seq from state_va[+60], compute expected_ag = seq*127 + slot_k
    S_LDG_E             R174, R172, 60, CTRL_WR_RD_WAIT(0, 5, 0, 2) ; R174 = ce_call_seq
    S_MOV_C0            R175, %2, CTRL_ALU(6)                       ; ag_slot_k (1..127)
    S_MOV_I             R178, 1, CTRL_WAIT(33, 6)                   ; sp_active = 1; wait bar 0+5!
    S_IMAD_I            R181, R174, 127, R175, CTRL_ALU(6)          ; expected_ag
.%4_off:
%endmacro

%macro Q20_SP_WAIT_AG 2
    S_LOP3_I            R170, R178, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .%2_done, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P0, R147, 0, CTRL_YLD(13)           ; only tid==0 polls!
    S_BRA               .%2_bar, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R170, %1, CTRL_ALU(1)                       ; ag_flag_va_lo
    S_MOV_C0            R171, (%1 + 4), CTRL_ALU(6)                 ; ag_flag_va_hi
.%2_spin:
    S_LDG_E_STRONG_SYS  R172, R170, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R172, R181, CTRL_WAIT_YLD(1, 13)
    S_BRA               .%2_bar, PRED_NP1, CTRL_ALU(5)
    %rep 16
        S_NOP           CTRL_YLD(15)
    %endrep
    S_BRA               .%2_spin, PRED_PT, CTRL_ALU(5)
.%2_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_CCTL_IVALL        CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LOP3_I            R178, R178, 2, LOP3_OR, CTRL_ALU(6)         ; ag_done = 1!
.%2_done:
%endmacro

%macro Q20_LOAD_BATCH_B 5
    S_MOV_C0            %3, 0x178, CTRL_ALU(1)
    S_MOV_C0            %4, 0x17c, CTRL_ALU(1)
    S_MOV_C0            %1, %2,    CTRL_ALU(6)
    S_LOP3_R            %5, %3, %4, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, %5, 0, CTRL_YLD(13)
    S_LDG_E             %1, %3, 16, CTRL_WR(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)
%endmacro

%macro Q20_RESOLVE_SEG_SINGLE 1
    S_MOV_C0            R172, 0x160, CTRL_ALU(1)                    ; Y0_va
    S_MOV_C0            R173, 0x164, CTRL_ALU(1)
    S_MOV_C0            R170, 0x168, CTRL_ALU(1)                    ; W0_va
    S_MOV_C0            R171, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R76, 0x180, CTRL_ALU(1)                    ; M_total
    S_MOV_C0            R174, 0x190, CTRL_ALU(1)                    ; ldY0
    S_MOV_C0            R77, 0x1b0, CTRL_ALU(1)                    ; bm_split1
    S_MOV_C0            R78, 0x1b4, CTRL_ALU(1)                    ; bm_split2
    S_MOV_C0            R79, 0x1cc, CTRL_ALU(6)                    ; qt_packed

    S_ISETP_U32_I       CMP_NE, P0, R174, 0, CTRL_YLD(13)
    S_SEL_R             R174, R174, R76, P0, CTRL_ALU(1)           ; ldY0 ? ldY0 : M_total
    S_MOV_R             R175, R168, CTRL_ALU(1)                     ; bm_local = bm

%if %1 == 0
    S_MOV_I             R176, 0, CTRL_ALU(1)
%elif %1 == 3
    S_LOP3_I            R176, R79, 0xff, LOP3_AND, CTRL_ALU(1)
%else
    S_ISETP_U32_I       CMP_NE, P5, R79, 0, CTRL_YLD(13)           ; P5 = (qt_packed != 0)
    S_LOP3_I            R80, R79, 0xff, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R81, %1, CTRL_ALU(6)
    S_SEL_R             R176, R80, R81, P5, CTRL_ALU(1)
%endif

    ; Check seg1: (bm_split1 != 0) && (bm >= bm_split1)
    S_ISETP_U32_I       CMP_NE, P0, R77, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R168, R77, CTRL_ALU(1)
    S_MOV_I             R82, 1, CTRL_YLD(13)
    S_SEL_R             R80, R82, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R81, R82, RZ, P1, CTRL_ALU(6)
    S_LOP3_R            R80, R80, R81, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R80, 0, CTRL_YLD(13)           ; P2 = is_seg1

    S_MOV_C0            R83, 0x1b8, CTRL_ALU(1)                    ; W1_va
    S_MOV_C0            R84, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R85, 0x1c0, CTRL_ALU(1)                    ; Y1_va
    S_MOV_C0            R86, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R87, 0x1c8, CTRL_ALU(6)                    ; ldY1
    S_ISETP_U32_I       CMP_NE, P0, R87, 0, CTRL_YLD(13)
    S_SEL_R             R87, R87, R76, P0, CTRL_ALU(1)
    S_ISUB_R            R88, R168, R77, CTRL_ALU(6)               ; bm - bm_split1
    S_SEL_R             R170, R83, R170, P2, CTRL_ALU(1)
    S_SEL_R             R171, R84, R171, P2, CTRL_ALU(1)
    S_SEL_R             R172, R85, R172, P2, CTRL_ALU(1)
    S_SEL_R             R173, R86, R173, P2, CTRL_ALU(1)
    S_SEL_R             R174, R87, R174, P2, CTRL_ALU(1)
    S_SEL_R             R175, R88, R175, P2, CTRL_ALU(1)
%if %1 == 3
    S_SHF_R_U32_I       R89, R79, 8, CTRL_ALU(6)
    S_LOP3_I            R89, R89, 0xff, LOP3_AND, CTRL_ALU(6)
    S_SEL_R             R176, R89, R176, P2, CTRL_ALU(1)
%elif %1 != 0
    S_SHF_R_U32_I       R89, R79, 8, CTRL_ALU(6)
    S_LOP3_I            R89, R89, 0xff, LOP3_AND, CTRL_ALU(6)
    S_MOV_I             R90, %1, CTRL_ALU(6)
    S_SEL_R             R89, R89, R90, P5, CTRL_ALU(6)
    S_SEL_R             R176, R89, R176, P2, CTRL_ALU(1)
%endif

    ; Check seg2: (bm_split2 != 0) && (bm >= bm_split2)
    S_ISETP_U32_I       CMP_NE, P0, R78, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R168, R78, CTRL_YLD(13)
    S_SEL_R             R80, R82, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R81, R82, RZ, P1, CTRL_ALU(6)
    S_LOP3_R            R80, R80, R81, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R80, 0, CTRL_YLD(13)           ; P3 = is_seg2

    S_MOV_C0            R83, 0x1d0, CTRL_ALU(1)                    ; W2_va
    S_MOV_C0            R84, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R85, 0x1d8, CTRL_ALU(1)                    ; Y2_va
    S_MOV_C0            R86, 0x1dc, CTRL_ALU(1)
    S_MOV_C0            R87, 0x1e0, CTRL_ALU(6)                    ; ldY2
    S_ISETP_U32_I       CMP_NE, P0, R87, 0, CTRL_YLD(13)
    S_SEL_R             R87, R87, R76, P0, CTRL_ALU(1)
    S_ISUB_R            R88, R168, R78, CTRL_ALU(6)               ; bm - bm_split2
    S_SEL_R             R170, R83, R170, P3, CTRL_ALU(1)
    S_SEL_R             R171, R84, R171, P3, CTRL_ALU(1)
    S_SEL_R             R172, R85, R172, P3, CTRL_ALU(1)
    S_SEL_R             R173, R86, R173, P3, CTRL_ALU(1)
    S_SEL_R             R174, R87, R174, P3, CTRL_ALU(1)
    S_SEL_R             R175, R88, R175, P3, CTRL_ALU(1)
%if %1 == 3
    S_SHF_R_U32_I       R89, R79, 16, CTRL_ALU(6)
    S_LOP3_I            R89, R89, 0xff, LOP3_AND, CTRL_ALU(6)
    S_SEL_R             R176, R89, R176, P3, CTRL_ALU(1)
%elif %1 != 0
    S_SHF_R_U32_I       R89, R79, 16, CTRL_ALU(6)
    S_LOP3_I            R89, R89, 0xff, LOP3_AND, CTRL_ALU(6)
    S_MOV_I             R90, %1, CTRL_ALU(6)
    S_SEL_R             R89, R89, R90, P5, CTRL_ALU(6)
    S_SEL_R             R176, R89, R176, P3, CTRL_ALU(1)
%endif
%endmacro

%macro Q20_SETUP_XW_SINGLE 1
    Q20_ZERO_ACC_64

    S_MOV_I             R138, 0x3c003c00, CTRL_ALU(1)               ; Q20-ZeroDC-Lite-HFMA2 [1.0h, 1.0h]
    S_MOV_I             R139, 1, CTRL_ALU(1)
    S_MOV_R             R140, R156, CTRL_ALU(1)                     ; sts_A0
    S_MOV_R             R142, R158, CTRL_ALU(1)                     ; lds_A0
    S_MOV_R             R143, R159, CTRL_ALU(1)                     ; lds_B0
    S_IADD3_I           R146, R98, -1, RZ, CTRL_ALU(1)             ; k_rem = k_len - 1

    ; X bounds predicates P3..P6 -> pack into R137 byte 0!
    S_IMAD_I            R101, R96, 256, R160, CTRL_ALU(6)          ; n0 = bn*256 + row_g
    S_IADD3_I           R102, R101, 64,  RZ, CTRL_ALU(1)            ; n1
    S_IADD3_I           R103, R101, 128, RZ, CTRL_ALU(1)            ; n2
    S_IADD3_I           R104, R101, 192, RZ, CTRL_ALU(6)            ; n3
    S_ISETP_U32_R       CMP_LT, P3, R101, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R102, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R103, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, R104, R149, CTRL_YLD(13)
    Q20_S_P2R            R137, RZ, 0x78, CTRL_ALU(6)

    ; Single walking X ptr R128:R129 = X_va + n0*ldX_bytes + k_start*64 + k_chunk*16
    S_MOV_C0            R128, 0x170, CTRL_ALU(1)
    S_MOV_C0            R129, 0x174, CTRL_ALU(1)
    S_SHL_I             R105, R97, 6, CTRL_ALU(1)                  ; k_start * 64
    S_SHL_I             R106, R161, 4, CTRL_ALU(6)                  ; k_chunk * 16
    S_IADD3_R           R105, R105, R106, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R128, R101, R100, R128, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R105, 1,    R128, CTRL_ALU(1)

    ; R134 = 64 * ldX_bytes, R135 = (64 - 192 * ldX_bytes) u32
    S_SHL_I             R134, R100, 6, CTRL_ALU(6)
    S_IMAD_I            R106, R134, 3, RZ, CTRL_ALU(6)
    S_MOV_I             R107, 64, CTRL_ALU(6)
    S_ISUB_R            R135, R107, R106, CTRL_ALU(1)

    ; SMSP-isolated sub_tile (R108) & ltid (R109)
    S_SHF_R_U32_I       R108, R147, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R109, R147, 1, CTRL_ALU(1)
    S_LOP3_I            R110, R147, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R108, R108, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0..1)
    S_LOP3_3I           R109, R109, 0x60, R110, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid (0..127)

%if %1 == 0
    ; Coalesced F16 W pointers: k_chunk_w = ltid & 3, uw = ltid >> 2
    ; row_w0 = (uw & 0x18) | (u1 << 2) | (u2 << 1) | u0
    S_MOV_R             R141, R148, CTRL_ALU(1)                     ; sts_B0_f16
    S_LOP3_I            R111, R109, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk_w
    S_SHF_R_U32_I       R112, R109, 2, CTRL_ALU(6)                  ; uw (0..31)
    S_LOP3_I            R113, R112, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R114, R112, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R115, R112, 2, CTRL_ALU(1)
    S_LOP3_I            R116, R112, 0x18, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R114, R114, 1, LOP3_AND, CTRL_ALU(1)        ; u1
    S_LOP3_I            R115, R115, 1, LOP3_AND, CTRL_ALU(6)        ; u2
    S_IMAD_I            R116, R114, 4, R116, CTRL_ALU(6)
    S_IMAD_I            R116, R115, 2, R116, CTRL_ALU(6)
    S_IADD3_R           R116, R116, R113, RZ, CTRL_ALU(6)           ; row_w0 (0..31)
    S_IMAD_I            R117, R108, 64, R116, CTRL_ALU(6)           ; sub_tile*64 + row_w0
    S_IMAD_I            R117, R175, 128, R117, CTRL_ALU(6)          ; m_w0 = bm_local*128 + ...
    S_SHL_I             R118, R97, 6, CTRL_ALU(1)                  ; k_start * 64
    S_SHL_I             R119, R111, 4, CTRL_ALU(6)                  ; k_chunk_w * 16
    S_IADD3_R           R118, R118, R119, RZ, CTRL_ALU(6)           ; w_col_bytes
    S_SHL_I             R121, R99, 6, CTRL_ALU(6)                  ; ldW_bytes = K_tiles * 64 = K * 2 (NEVER ldX_bytes!)
    S_IMAD_WIDE_U32_R   R130, R117, R121, R170, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R118, 1,    R130, CTRL_ALU(6)         ; W0_ptr
    S_SHL_I             R120, R121, 5, CTRL_ALU(6)                  ; 32 * ldW_bytes
    S_IMAD_WIDE_U32_I   R132, R120, 1,    R130, CTRL_ALU(6)         ; W1_ptr = W0_ptr + 32*ldW_bytes
%else
    ; SOA16 Quant W pointer: bm64 = bm_local*2 + sub_tile
    ; W0_ptr = W_seg_va + (bm64 * K_tiles + k_start) * 2048 + ltid * 16
    S_MOV_R             R141, R157, CTRL_ALU(1)                     ; sts_B0_q
    S_IMAD_I            R111, R175, 2, R108, CTRL_ALU(6)            ; bm64
    S_IMAD_R            R112, R111, R99, R97, CTRL_ALU(6)         ; bm64 * K_tiles + k_start
    S_IMAD_WIDE_U32_I   R130, R112, 2048, R170, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R109, 16,   R130, CTRL_ALU(6)
%if %1 == 1
    S_LOP3_I            R113, R109, 1, LOP3_AND, CTRL_ALU(6)        ; half
    S_ISETP_U32_I       CMP_EQ, P1, R113, 0, CTRL_YLD(13)           ; P1 = (half == 0)
%endif
%endif
%endmacro

%macro Q20_DIRECT_EPILOGUE_SINGLE 2
    S_MOV_C0            R101, 0x18c, CTRL_ALU(6)                    ; out_flag
    S_ISETP_U32_I       CMP_EQ, P6, R101, 2, CTRL_ALU(1)            ; P6 = (out_flag == 2)
    S_ISETP_U32_I       CMP_EQ, P5, R101, 1, CTRL_YLD(13)           ; P5 = (out_flag == 1)
    S_SHL_I             R67, R96, 8, CTRL_ALU(1)                  ; n_base = bn * 256
    S_MOV_R             R68, R149, CTRL_ALU(1)                     ; n_limit = B
    S_BRA               .%1_epf16, PRED_P6, CTRL_ALU(5)

    ; FP32 write (out_flag==0) or FP32 residual-add (out_flag==1)
    S_IMAD_WIDE_U32_I   R64, R175, 512, R172, CTRL_ALU(1)          ; Y_seg + bm_local*128*4
    S_SHL_I             R66, R174, 2, CTRL_ALU(6)                  ; ldY_seg * 4
    Q20_EPILOGUE_FP32_256x128 0, 1, %1_ep32
    S_BRA               %2, PRED_PT, CTRL_ALU(5)

.%1_epf16:
    ; FP16 normal write-back STG.E.64 (L2-warm for nvlink_ar!)
    S_IMAD_WIDE_U32_I   R64, R175, 256, R172, CTRL_ALU(1)          ; Y_seg + bm_local*128*2
    S_SHL_I             R66, R174, 1, CTRL_ALU(6)                  ; ldY_seg * 2
    Q20_EPILOGUE_FP16_256x128
    S_BRA               %2, PRED_PT, CTRL_ALU(5)
%endmacro

%macro Q20_SK_REDUCE_SINGLE 1
    ; Save c_first, c_last in R136, R137 BEFORE Q20_RESOLVE_SEG_SINGLE clobbers R128..R155!
    S_MOV_R             R136, R106, CTRL_ALU(1)                     ; c_first
    S_MOV_R             R137, R107, CTRL_ALU(1)                     ; c_last
    S_SHF_R_U32_I       R168, R167, 16, CTRL_ALU(6)                 ; bm
    Q20_RESOLVE_SEG_SINGLE 3                                         ; -> Y_seg(R172:R173), ldY(R174), bm_local(R175)

    S_LOP3_I            R128, R167, 0xffff, LOP3_AND, CTRL_ALU(1)   ; bn
    S_MOV_C0            R129, 0x18c, CTRL_ALU(1)                    ; out_flag
    S_MOV_C0            R130, 0x198, CTRL_ALU(1)                    ; sk_part_va
    S_MOV_C0            R131, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R132, 0x1a0, CTRL_ALU(1)                    ; sk_head_va
    S_MOV_C0            R133, 0x1a4, CTRL_ALU(6)

    ; warp (R134) = tid >> 5 (0..7), lane (R135) = tid & 31 (0..31)
    S_SHF_R_U32_I       R134, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R135, R147, 31, LOP3_AND, CTRL_ALU(6)

    ; n_base (R138) = bn * 256, n_rows (R139) = min(256, B - bn*256)
    S_SHL_I             R138, R128, 8, CTRL_ALU(6)
    S_ISUB_R            R139, R149, R138, CTRL_ALU(6)
    S_MOV_I             R127, 256, CTRL_ALU(6)
    S_IMIN_U32_R        R139, R139, R127, CTRL_ALU(1)

    ; Row bounds (compute BEFORE P4/P5/P6 because S_IMIN_U32_R clobbers P6!)
    S_SHL_I             R123, R134, 5, CTRL_ALU(6)                  ; row_cur = warp * 32
    S_IADD3_I           R122, R123, 32, RZ, CTRL_ALU(6)             ; row_end = warp * 32 + 32
    S_IMIN_U32_R        R122, R122, R139, CTRL_ALU(6)               ; clamp to n_rows!

    ; Check use_direct_head = (sk_head_va == 0) && (out_flag == 0) -> P4!
    S_LOP3_R            R126, R132, R133, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R126, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R129, 0, CTRL_YLD(13)
    S_MOV_I             R125, 1, CTRL_ALU(6)
    S_SEL_R             R126, R125, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R127, R125, RZ, P1, CTRL_ALU(6)
    S_LOP3_R            R126, R126, R127, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R126, 0, CTRL_ALU(1)            ; P4 = use_direct_head
    S_ISETP_U32_I       CMP_EQ, P5, R129, 1, CTRL_ALU(1)            ; P5 = (out_flag == 1)
    S_ISETP_U32_I       CMP_EQ, P6, R129, 2, CTRL_YLD(13)           ; P6 = (out_flag == 2)

    ; Base Y pointer for row 0, col (bm_local*128 + lane*4)
    ; If out_flag==2: byte offset = (bm_local*128 + lane*4)*2 = bm_local*256 + lane*8, stride = ldY*2
    ; Else:           byte offset = (bm_local*128 + lane*4)*4 = bm_local*512 + lane*16, stride = ldY*4
    S_IMAD_I            R124, R175, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R124, R135, 4, R124, CTRL_ALU(6)            ; col_elem
    S_SHL_I             R125, R124, 1, CTRL_ALU(1)                  ; col * 2 (FP16)
    S_SHL_I             R126, R124, 2, CTRL_ALU(6)                  ; col * 4 (FP32)
    S_SEL_R             R125, R125, R126, P6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R140, R125, 1, R172, CTRL_ALU(1)            ; Y_col_base (R140:R141)
    S_SHL_I             R125, R174, 1, CTRL_ALU(1)
    S_SHL_I             R126, R174, 2, CTRL_ALU(6)
    S_SEL_R             R142, R125, R126, P6, CTRL_ALU(6)           ; Y_row_stride_bytes (R142)

    ; Head slot base (R144:R145) = sk_head_va + t_sk*131072 + lane*16 (when !P4)
    S_SHL_I             R127, R135, 4, CTRL_ALU(6)                  ; lane * 16
    S_IMAD_WIDE_U32_I   R144, R163, 131072, R132, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R144, R127, 1, R144, CTRL_ALU(1)

    ; First peer part base (R182:R183) = sk_part_va + (c_first+1)*131072 + lane*16
    S_IADD3_I           R136, R136, 1, RZ, CTRL_ALU(6)              ; c_start = c_first + 1
    S_IMAD_WIDE_U32_I   R182, R136, 131072, R130, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R182, R127, 1, R182, CTRL_ALU(1)

    ; n_peers (R137) = c_last - c_first (>= 1)
    S_ISUB_R            R137, R137, R136, CTRL_ALU(6)
    S_IADD3_I           R137, R137, 1, RZ, CTRL_ALU(6)              ; n_peers = c_last - (c_first+1) + 1

    ; Fast path: 8 rows/iter (8x MLP + overlapped head+peer0 HBM2 roundtrips!)
.%1_row8_lp:
    S_IADD3_I           R108, R123, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R108, R122, CTRL_YLD(13)
    S_BRA               .%1_row_lp, PRED_P0, CTRL_ALU(5)

    ; Compute 8 Y_row_ptrs in R64..R79 and 8 head_ptrs in R80..R95
    S_IADD3_R           R100, R138, R123, RZ, CTRL_ALU(6)           ; n_base + row_cur
    S_IADD3_I           R101, R100, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R102, R100, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R103, R100, 3, RZ, CTRL_ALU(1)
    S_IADD3_I           R104, R100, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R105, R100, 5, RZ, CTRL_ALU(1)
    S_IADD3_I           R106, R100, 6, RZ, CTRL_ALU(1)
    S_IADD3_I           R107, R100, 7, RZ, CTRL_ALU(6)
    %assign _r 0
    %rep 8
        S_IMAD_WIDE_U32_R R%[64+_r*2], R%[100+_r], R142, R140, CTRL_ALU(1)
    %assign _r _r+1
    %endrep
    S_IMAD_WIDE_U32_I   R112, R123, 512, R144, CTRL_ALU(6)          ; head_base + row_cur*512
    S_MOV_I             R117, 1, CTRL_ALU(6)
    %assign _r 0
    %rep 8
        S_IMAD_WIDE_U32_I R%[80+_r*2], R117, _r*512, R112, CTRL_ALU(1)
    %assign _r _r+1
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _r 0
    %rep 8
        S_SEL_R         R%[80+_r*2],   R%[64+_r*2],   R%[80+_r*2],   P4, CTRL_ALU(1)
        S_SEL_R         R%[80+_r*2+1], R%[64+_r*2+1], R%[80+_r*2+1], P4, CTRL_ALU(1)
    %assign _r _r+1
    %endrep
    ; Peer ptr base for row_cur (hides SEL latency before head LDG burst!)
    S_IMAD_WIDE_U32_I   R114, R123, 512, R182, CTRL_ALU(6)
    S_MOV_I             R116, 0, CTRL_ALU(6)

    ; Issue ALL 8 head LDG.E.128.STRONG.GPU -> R0..R31 (bar 0); do NOT wait before peer0!
    %assign _r 0
    %rep 8
        %if _r == 7
            Q20_S_LDG_E_128_STRONG_GPU R%[_r*4], R%[80+_r*2], 0, CTRL_WR(0, 2)
        %else
            Q20_S_LDG_E_128_STRONG_GPU R%[_r*4], R%[80+_r*2], 0, CTRL_WR(0, 1)
        %endif
    %assign _r _r+1
    %endrep

    ; Do-while peer loop (n_peers >= 1 ALWAYS for split tiles -> guarantees bar 0 & bar 1 drained!)
.%1_p8_lp:
    ; Issue ALL 8 peer LDG.E.128.STRONG.GPU -> R32..R63 (bar 1, rd_bar 5 on R114:R115!)
    %assign _r 0
    %rep 8
        %if _r == 7
            Q20_S_LDG_E_128_STRONG_GPU R%[32+_r*4], R114, _r*512, CTRL_WR_RD_WAIT(1, 5, 0, 2)
        %else
            Q20_S_LDG_E_128_STRONG_GPU R%[32+_r*4], R114, _r*512, CTRL_WR_RD_WAIT(1, 5, 0, 1)
        %endif
    %assign _r _r+1
    %endrep
    S_IMAD_WIDE_U32_I   R114, R117, 131072, R114, CTRL_WAIT(32, 1)
    S_IADD3_I           R116, R116, 1, RZ, CTRL_ALU(1)
    ; Wait BOTH bar 0 (head, on p==0) AND bar 1 (peer) ONCE!
    S_FADD_R            R0, R0, R32, CTRL_WAIT(3, 1)
    %assign _j 1
    %rep 31
        %if _j == 31
            S_FADD_R    R%[_j], R%[_j], R%[32+_j], CTRL_ALU(6)
        %else
            S_FADD_R    R%[_j], R%[_j], R%[32+_j], CTRL_ALU(1)
        %endif
    %assign _j _j+1
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R116, R137, CTRL_YLD(13)
    S_BRA               .%1_p8_lp, PRED_P0, CTRL_ALU(5)

.%1_p8_dn:
    S_BRA               .%1_wr8_f16, PRED_P6, CTRL_ALU(5)
    S_BRA               .%1_wr8_f32, PRED_NP5, CTRL_ALU(5)
    ; out_flag == 1: res-add 8 rows
    %assign _r 0
    %rep 8
        %if _r == 7
            S_LDG_E_128 R%[32+_r*4], R%[64+_r*2], 0, CTRL_WR(0, 2)
        %else
            S_LDG_E_128 R%[32+_r*4], R%[64+_r*2], 0, CTRL_WR(0, 1)
        %endif
    %assign _r _r+1
    %endrep
    S_FADD_R            R0, R0, R32, CTRL_WAIT(1, 1)
    %assign _j 1
    %rep 31
        %if _j == 31
            S_FADD_R    R%[_j], R%[_j], R%[32+_j], CTRL_ALU(8)
        %else
            S_FADD_R    R%[_j], R%[_j], R%[32+_j], CTRL_ALU(1)
        %endif
    %assign _j _j+1
    %endrep
.%1_wr8_f32:
    %assign _r 0
    %rep 8
        %if _r == 7
            S_STG_E_128 R%[64+_r*2], 0, R%[_r*4], CTRL_RD(5, 2)
        %else
            S_STG_E_128 R%[64+_r*2], 0, R%[_r*4], CTRL_RD(5, 1)
        %endif
    %assign _r _r+1
    %endrep
    S_BRA               .%1_r8_nxt, PRED_PT, CTRL_ALU(5)

.%1_wr8_f16:
    ; Batched 32x F2F + 16x PRMT -> R40..R55 + 8x STG.E.64
    %assign _r 0
    %rep 8
        Q20_PACK4_F16    R%[_r*4], R%[_r*4+1], R%[_r*4+2], R%[_r*4+3], R32, R33, R34, R35, R%[40+_r*2], R%[40+_r*2+1]
    %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 8
        %if _r == 7
            S_STG_E_64  R%[64+_r*2], 0, R%[40+_r*2], CTRL_RD(5, 2)
        %else
            S_STG_E_64  R%[64+_r*2], 0, R%[40+_r*2], CTRL_RD(5, 1)
        %endif
    %assign _r _r+1
    %endrep

.%1_r8_nxt:
    S_IADD3_I           R123, R123, 8, RZ, CTRL_WAIT(32, 6)
    S_BRA               .%1_row8_lp, PRED_PT, CTRL_ALU(5)

    ; Scalar tail (< 8 remaining rows for arbitrary unaligned B)
.%1_row_lp:
    S_ISETP_U32_R       CMP_GE, P0, R123, R122, CTRL_YLD(13)
    S_BRA               .%1_done, PRED_P0, CTRL_ALU(5)

    ; Y_row_ptr (R108:R109) = Y_col_base + (n_base + row_cur) * Y_row_stride_bytes
    S_IADD3_R           R110, R138, R123, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R108, R110, R142, R140, CTRL_ALU(1)

    ; Head ptr (R112:R113): if P4 -> Y_row_ptr, else head_base + row_cur * 512
    S_IMAD_WIDE_U32_I   R112, R123, 512, R144, CTRL_ALU(6)
    S_SEL_R             R112, R108, R112, P4, CTRL_ALU(1)
    S_SEL_R             R113, R109, R113, P4, CTRL_ALU(6)

    ; Load head partial (L2-coherent STRONG.GPU, zero L1 pollution) -> R0..R3 (bar 0)
    Q20_S_LDG_E_128_STRONG_GPU R0, R112, 0, CTRL_WR(0, 2)

    ; Peer ptr (R114:R115) = peer_base + row_cur * 512; loop p = 0..n_peers-1
    S_IMAD_WIDE_U32_I   R114, R123, 512, R182, CTRL_ALU(1)
    S_MOV_I             R116, 0, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)

.%1_peer_lp:
    S_ISETP_U32_R       CMP_GE, P0, R116, R137, CTRL_YLD(13)
    S_BRA               .%1_peer_dn, PRED_P0, CTRL_ALU(5)
    Q20_S_LDG_E_128_STRONG_GPU R4, R114, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2)
    S_MOV_I             R117, 1, CTRL_WAIT(32, 6)
    S_IMAD_WIDE_U32_I   R114, R117, 131072, R114, CTRL_ALU(1)
    S_IADD3_I           R116, R116, 1, RZ, CTRL_ALU(1)
    S_FADD_R            R0, R0, R4, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R5, CTRL_ALU(1)
    S_FADD_R            R2, R2, R6, CTRL_ALU(1)
    S_FADD_R            R3, R3, R7, CTRL_ALU(6)
    S_BRA               .%1_peer_lp, PRED_PT, CTRL_ALU(5)

.%1_peer_dn:
    ; Write final R0..R3 to Y_row_ptr (R108:R109) according to P5 (res-add) / P6 (FP16)
    S_BRA               .%1_wr_f16, PRED_P6, CTRL_ALU(5)
    S_BRA               .%1_wr_f32, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R4, R108, 0, CTRL_WR(0, 2)
    S_FADD_R            R0, R0, R4, CTRL_WAIT(1, 1)
    S_FADD_R            R1, R1, R5, CTRL_ALU(1)
    S_FADD_R            R2, R2, R6, CTRL_ALU(1)
    S_FADD_R            R3, R3, R7, CTRL_ALU(8)
.%1_wr_f32:
    S_STG_E_128         R108, 0, R0, CTRL_RD(5, 2)
    S_BRA               .%1_row_nxt, PRED_PT, CTRL_ALU(5)
.%1_wr_f16:
    Q20_PACK4_F16        R0, R1, R2, R3, R4, R5, R6, R7, R8, R9
    S_STG_E_64          R108, 0, R8, CTRL_RD(5, 2)
.%1_row_nxt:
    S_IADD3_I           R123, R123, 1, RZ, CTRL_WAIT(32, 6)
    S_BRA               .%1_row_lp, PRED_PT, CTRL_ALU(5)
.%1_done:
%endmacro

%macro Q20_RUN_MIXED_SINGLE_BODY 1
    S_ISETP_U32_I       CMP_EQ, P0, R176, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R176, 1, CTRL_YLD(13)
    S_BRA               .%1_f16, PRED_P0, CTRL_ALU(5)
    S_BRA               .%1_q5k, PRED_P2, CTRL_ALU(5)

    ; Q6K_SOA16 (my_qt == 2)
    Q20_SETUP_XW_SINGLE  2
    Q20_PROLOGUE_STAGE0_256x128 2, 0x100
    Q20_BRANCH_DEAD_HALF_N 1, .%1_hlp_q6_chk
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%1_tail, PRED_NP0, CTRL_ALU(5)
    Q20_KLOOP_256x128_Q6K 0x100, .%1_klp_q6
    S_BRA               .%1_tail, PRED_PT, CTRL_ALU(5)
.%1_hlp_q6_chk:
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%1_hlp_end, PRED_NP0, CTRL_ALU(5)
    Q20_KLOOP_HELPER_256x128 2, .%1_hlp_q6
    S_BRA               .%1_hlp_end, PRED_PT, CTRL_ALU(5)

.%1_q5k:
    Q20_SETUP_XW_SINGLE  1
    Q20_PROLOGUE_STAGE0_256x128 1, 0x100
    Q20_BRANCH_DEAD_HALF_N 1, .%1_hlp_q5_chk
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%1_tail, PRED_NP0, CTRL_ALU(5)
    Q20_KLOOP_256x128_Q5K 0x100, .%1_klp_q5
    S_BRA               .%1_tail, PRED_PT, CTRL_ALU(5)
.%1_hlp_q5_chk:
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%1_hlp_end, PRED_NP0, CTRL_ALU(5)
    Q20_KLOOP_HELPER_256x128 1, .%1_hlp_q5
    S_BRA               .%1_hlp_end, PRED_PT, CTRL_ALU(5)

.%1_f16:
    Q20_SETUP_XW_SINGLE  0
    Q20_PROLOGUE_STAGE0_256x128 0, 0x100
    Q20_BRANCH_DEAD_HALF_N 1, .%1_hlp_f16_chk
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%1_tail, PRED_NP0, CTRL_ALU(5)
    Q20_KLOOP_256x128_F16 0x100, .%1_klp_f16
    S_BRA               .%1_tail, PRED_PT, CTRL_ALU(5)
.%1_hlp_f16_chk:
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%1_hlp_end, PRED_NP0, CTRL_ALU(5)
    Q20_KLOOP_HELPER_256x128 0, .%1_hlp_f16
    S_BRA               .%1_hlp_end, PRED_PT, CTRL_ALU(5)

.%1_tail:
    Q20_TAIL_256x128     0x100
    S_BRA               .%1_after_tail, PRED_PT, CTRL_ALU(5)
.%1_hlp_end:
    S_BAR_SYNC          CTRL_WAIT(4, 6)
.%1_after_tail:
%endmacro

align 256
k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70:
    S_S2R               R147, SR_TID_X,   CTRL_WR(0, 1)             ; tid (0..255)
    S_S2R               R150, SR_CTAID_X, CTRL_WR(1, 1)             ; ctaid (0..79)
    Q20_LOAD_BATCH_B     R149, 0x1e4, R168, R169, R170
    S_ISETP_U32_I       CMP_EQ, P0, R149, 0, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    Q20_PRECOMP_SMEM_256x128 0

    ; Compute HSK partition:
    ;   M_tiles = M_total >> 7, N_tiles (R151) = (B + 255) >> 8, K_tiles (R152) = K >> 5
    ;   T_total = M_tiles * N_tiles, T_dp (R153) = (T_total // 80) * 80, T_sk (R162) = T_total - T_dp
    S_MOV_C0            R168, 0x180, CTRL_ALU(1)                    ; M_total
    S_MOV_C0            R169, 0x184, CTRL_ALU(6)                    ; K
    S_SHF_R_U32_I       R168, R168, 7, CTRL_ALU(1)                  ; M_tiles
    S_SHF_R_U32_I       R152, R169, 5, CTRL_ALU(1)                  ; K_tiles
    S_IADD3_I           R151, R149, 255, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R151, R151, 8, CTRL_ALU(6)                  ; N_tiles

    ; Q18 SP-TP init (R178=sp_flags, R179=M_tiles, R180=my_rank, R181=expected_ag)
    Q20_SP_INIT          0x1e8, 0x1f0, 0x1f4, q20hskm_spi

    ; Q18b Idea X: Always preserve 100% 2x L2 weight lockstep (T_dp=80, 0 extra SK reductions!)

.q20hskm_norm_part:
    S_IMAD_R            R170, R179, R151, RZ, CTRL_ALU(6)           ; T_total
    S_MOV_I             R171, 80, CTRL_ALU(6)
    Q20_RCP_U32          R172, R171                                  ; rcp(80)
    Q20_EXACT_DIV_U32    R173, R170, R171, R172, R174, R175          ; T_total // 80
    S_IMAD_I            R153, R173, 80, RZ, CTRL_ALU(6)             ; T_dp
    S_ISUB_R            R162, R170, R153, CTRL_ALU(1)               ; T_sk

    ; ==================== PHASE 1: DP WAVES (tile_cur = ctaid, += 80 < T_dp) ====================
    S_MOV_R             R154, R150, CTRL_ALU(6)                     ; tile_cur = ctaid
.q20hskm_dp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R153, CTRL_YLD(13)
    S_BRA               .q20hskm_sk_init, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .q20hskm_dp_sp, PRED_P0, CTRL_ALU(5)

    ; Original L2-W-lockstep decode: bm = tile_cur // N_tiles, bn = tile_cur % N_tiles
    Q20_RCP_U32          R170, R151
    Q20_EXACT_DIV_U32    R168, R154, R151, R170, R171, R172          ; bm
    S_IMAD_R            R169, R168, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R169, R154, R169, CTRL_ALU(6)               ; bn
    S_BRA               .q20hskm_dp_dec_ok, PRED_PT, CTRL_ALU(5)

.q20hskm_dp_sp:
    ; Q18 2x L2-weight-lockstep: bm = tile >> 1, bn = (tile & 1) ^ my_rank!
    ;   - Q5K/Q6K SOA16 (1 B/wt): even CTAs start at t=0 warming L2; odd CTAs wake at ~19us & hit L2!
    ;   - QT_F16 W0 (c0[0x1cc]==0, 2 B/wt): phase-lock all 80 CTAs before Wave 0 to prevent L2 thrash (-22 us/L)!
    S_SHF_R_U32_I       R168, R154, 1, CTRL_ALU(1)                  ; bm = tile_cur >> 1
    S_LOP3_I            R169, R154, 1, LOP3_AND, CTRL_ALU(6)        ; bn_raw = tile_cur & 1
    S_ISETP_U32_I       CMP_EQ, P1, R169, 0, CTRL_ALU(1)
    S_LOP3_R            R169, R169, R180, LOP3_XOR, CTRL_ALU(1)     ; bn = bn_raw ^ my_rank
    S_MOV_C0            R170, 0x1cc, CTRL_ALU(6)                    ; qt0 (0=F16, 1=Q5K, 2=Q6K)
    S_ISETP_U32_I       CMP_EQ, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .q20hskm_dp_wait_go, PRED_P0, CTRL_ALU(5)
    S_BRA               .q20hskm_dp_dec_ok, PRED_P1, CTRL_ALU(5)
.q20hskm_dp_wait_go:
    Q20_SP_WAIT_AG       0x1e8, q20hskm_dp_ag

.q20hskm_dp_dec_ok:
    S_IMAD_I            R167, R168, 65536, R169, CTRL_ALU(1)        ; save bn | (bm<<16)

    Q20_RESOLVE_SEG_SINGLE 3
    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)                  ; K * 2 = K_tiles * 64
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(1)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(1)   ; bn
    S_MOV_I             R97, 0, CTRL_ALU(1)                        ; k_start = 0
    S_MOV_R             R98, R152, CTRL_ALU(1)                     ; k_len = K_tiles
    S_MOV_R             R99, R152, CTRL_ALU(6)                     ; K_tiles

    ; Use a single shared GEMM body? Keep DP & SK sharing ONE body via R165 flag!
    ; Even cleaner: Phase 1 sets R165 = 0x80000000 (is_dp sentinel) and jumps to shared GEMM!
    ; Let's verify: sharing ONE Q20_RUN_MIXED_SINGLE_BODY saves ~30 KiB .rodata!
    S_MOV_I             R165, 0x80000000, CTRL_ALU(1)               ; sentinel: Phase 1 DP
    S_BRA               .q20hskm_run_body, PRED_PT, CTRL_ALU(5)

.q20hskm_dp_after_ep:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R154, R154, 80, RZ, CTRL_ALU(6)
    S_BRA               .q20hskm_dp_lp, PRED_PT, CTRL_ALU(5)

    ; ==================== PHASE 2: STREAM-K (T_sk tiles, in-kernel atomicAdd) ====================
.q20hskm_sk_init:
    S_ISETP_U32_I       CMP_EQ, P0, R162, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; W_sk (R166) = T_sk * K_tiles, G_sk (R164) = min(80, W_sk)
    S_IMAD_R            R166, R162, R152, RZ, CTRL_ALU(6)
    S_MOV_I             R168, 80, CTRL_ALU(6)
    S_IMIN_U32_R        R164, R166, R168, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R150, R164, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Exact Bresenham partition: iter_cur = floor(ctaid*W_sk/G_sk), iter_end = floor((ctaid+1)*W_sk/G_sk)
    ; 100% exact bijection with owner(x) = floor(((x+1)*G_sk - 1) / W_sk)!
    Q20_RCP_U32          R170, R164
    S_IMAD_R            R171, R150, R166, RZ, CTRL_ALU(1)           ; ctaid * W_sk
    S_IADD3_I           R172, R150, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            R172, R172, R166, RZ, CTRL_ALU(6)           ; (ctaid + 1) * W_sk
    Q20_EXACT_DIV_U32    R154, R171, R164, R170, R173, R174          ; iter_cur
    Q20_EXACT_DIV_U32    R155, R172, R164, R170, R173, R174          ; iter_end

.q20hskm_sk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R155, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_WAIT(32, 4)

    ; t_sk (R163) = iter_cur // K_tiles; seg_k_start (R97) = iter_cur - t_sk*K_tiles
    Q20_RCP_U32          R170, R152
    Q20_EXACT_DIV_U32    R163, R154, R152, R170, R171, R172          ; t_sk
    S_IMAD_R            R173, R163, R152, RZ, CTRL_ALU(6)           ; t_sk * K_tiles
    S_ISUB_R            R97, R154, R173, CTRL_ALU(1)               ; seg_k_start
    S_IADD3_R           R174, R173, R152, RZ, CTRL_ALU(6)           ; (t_sk + 1) * K_tiles
    S_IMIN_U32_R        R165, R155, R174, CTRL_ALU(6)               ; seg_end (bit 31 = 0!)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(1)               ; seg_k_len

    ; Decode (bm, bn): SP-TP L2-lockstep OR original L2-W-lockstep!
    S_IADD3_R           R175, R153, R163, RZ, CTRL_ALU(1)           ; tile_idx = T_dp + t_sk
    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)        ; sp_active?
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .q20hskm_sk_sp, PRED_P0, CTRL_ALU(5)

    Q20_RCP_U32          R170, R151
    Q20_EXACT_DIV_U32    R168, R175, R151, R170, R171, R172          ; bm
    S_IMAD_R            R169, R168, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R169, R175, R169, CTRL_ALU(6)               ; bn
    S_BRA               .q20hskm_sk_dec_ok, PRED_PT, CTRL_ALU(5)

.q20hskm_sk_sp:
    ; Q18b Idea X: 100% 2x L2-lockstep in SK too!
    S_SHF_R_U32_I       R168, R175, 1, CTRL_ALU(1)                  ; bm = tile_idx >> 1
    S_LOP3_I            R169, R175, 1, LOP3_AND, CTRL_ALU(6)        ; bn_raw = tile_idx & 1
    S_ISETP_U32_I       CMP_EQ, P1, R169, 0, CTRL_ALU(1)
    S_LOP3_R            R169, R169, R180, LOP3_XOR, CTRL_YLD(13)    ; bn = bn_raw ^ my_rank
    S_BRA               .q20hskm_sk_dec_ok, PRED_P1, CTRL_ALU(5)
    Q20_SP_WAIT_AG       0x1e8, q20hskm_sk_ag

.q20hskm_sk_dec_ok:
    S_IMAD_I            R167, R168, 65536, R169, CTRL_ALU(1)        ; save bn | (bm<<16)

    ; Save seg_k_start and seg_k_len across Q20_RESOLVE_SEG_SINGLE in R112, R113!
    S_MOV_R             R112, R97, CTRL_ALU(1)
    S_MOV_R             R113, R98, CTRL_ALU(6)
    Q20_RESOLVE_SEG_SINGLE 3
    S_MOV_R             R97, R112, CTRL_ALU(1)                     ; seg_k_start
    S_MOV_R             R98, R113, CTRL_ALU(1)                     ; seg_k_len
    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(1)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(1)   ; bn
    S_MOV_R             R99, R152, CTRL_ALU(6)                     ; K_tiles

    ; ---- SHARED CTA-UNIFORM {F16, Q5K, Q6K} GEMM BODY ----
.q20hskm_run_body:
    Q20_RUN_MIXED_SINGLE_BODY q20hskm

    ; Dispatch epilogue: Phase 1 DP (R165 == 0x80000000) OR Single-CTA Full-Tile SK fast-path?
    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .q20hskm_ep_direct, PRED_P0, CTRL_ALU(5)

    ; Phase 2 SK: Check fast-path full tile (seg_k_len == K_tiles -> n_ctas == 1, skip partial & atomic!)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(6)               ; seg_k_len
    S_ISETP_U32_R       CMP_EQ, P0, R98, R152, CTRL_YLD(13)
    S_BRA               .q20hskm_ep_direct, PRED_P0, CTRL_ALU(5)

    ; Split tile (n_ctas >= 2):
    ; Check seg_k_start == 0 (iter_cur == t_sk * K_tiles) -> P1 = is_tail (seg_k_start > 0)
    S_IMAD_R            R101, R163, R152, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R154, R101, CTRL_ALU(1)         ; P1 = (seg_k_start > 0)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(1)   ; bn
    S_MOV_C0            R72, 0x198, CTRL_ALU(1)                    ; sk_part_va
    S_MOV_C0            R73, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R74, 0x1a0, CTRL_ALU(1)                    ; sk_head_va
    S_MOV_C0            R75, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R102, 0x18c, CTRL_ALU(6)                    ; out_flag

    ; Check direct-head mode: (!P1) && (sk_head_va == 0) && (out_flag == 0) -> write directly to Y_seg!
    S_LOP3_R            R103, R74, R75, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R103, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R102, 0, CTRL_YLD(13)
    S_MOV_I             R104, 1, CTRL_ALU(6)
    S_SEL_R             R105, R104, RZ, P1, CTRL_ALU(1)             ; is_tail
    S_SEL_R             R106, R104, RZ, P2, CTRL_ALU(1)
    S_SEL_R             R107, R104, RZ, P3, CTRL_ALU(6)
    S_LOP3_R            R106, R106, R107, LOP3_AND, CTRL_ALU(6)
    S_ISUB_R            R105, R104, R105, CTRL_ALU(6)               ; !is_tail
    S_LOP3_R            R106, R106, R105, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R106, 0, CTRL_YLD(13)           ; P4 = direct_head_to_Y
    S_BRA               .q20hskm_sk_dirhead, PRED_P4, CTRL_ALU(5)

    ; Write 256x128 FP32 partial to sk_part_va[ctaid] (P1) or sk_head_va[t_sk] (!P1)
    S_IMAD_WIDE_U32_I   R72, R150, 131072, R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R163, 131072, R74, CTRL_ALU(6)
    S_SEL_R             R64, R72, R74, P1, CTRL_ALU(1)
    S_SEL_R             R65, R73, R75, P1, CTRL_ALU(1)
    S_MOV_I             R66, 512, CTRL_ALU(1)                      ; 128 floats * 4 B
    S_MOV_I             R67, 0, CTRL_ALU(1)
    S_SHL_I             R68, R96, 8, CTRL_ALU(6)
    S_ISUB_R            R68, R149, R68, CTRL_ALU(6)               ; B - bn * 256
    S_BRA               .q20hskm_sk_ep32, PRED_PT, CTRL_ALU(5)

.q20hskm_sk_dirhead:
    ; Direct-head to Y_seg (out_flag == 0, sk_head_va == 0)
    S_SHF_R_U32_I       R168, R167, 16, CTRL_ALU(6)
    Q20_RESOLVE_SEG_SINGLE 3
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R64, R175, 512, R172, CTRL_ALU(1)
    S_SHL_I             R66, R174, 2, CTRL_ALU(1)
    S_SHL_I             R67, R96, 8, CTRL_ALU(1)
    S_MOV_R             R68, R149, CTRL_ALU(6)

.q20hskm_sk_ep32:
    Q20_EPILOGUE_FP32_256x128 0, 0, q20hskm_skp

    ; Compute c_first (R106), c_last (R107), n_ctas (R108) for tile t_sk (R163)!
    S_MOV_R             R104, R163, CTRL_ALU(1)                     ; t_sk
    S_MOV_R             R105, R152, CTRL_ALU(1)                     ; K_tiles
    S_MOV_R             R109, R164, CTRL_ALU(6)                     ; G_sk
    Q20_SK_COMPUTE_CTAS

    ; Signal arrival on sk_ctr_va[t_sk] -> non-last CTA jumps to .q20hskm_sk_next!
    S_MOV_C0            R96, 0x1a8, CTRL_ALU(1)                    ; sk_ctr_va
    S_MOV_C0            R97, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R163, 4, R96, CTRL_ALU(6)
    Q20_SK_ATOMIC_ARRIVE .q20hskm_sk_next

    ; LAST CTA: deterministic FP32 reduction across c_first..c_last -> Y_seg!
    Q20_SK_REDUCE_SINGLE q20hskm_red

.q20hskm_sk_next:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_R             R154, R165, CTRL_ALU(6)                     ; iter_cur = seg_end
    S_BRA               .q20hskm_sk_lp, PRED_PT, CTRL_ALU(5)

.q20hskm_ep_direct:
    S_SHF_R_U32_I       R168, R167, 16, CTRL_ALU(6)
    Q20_RESOLVE_SEG_SINGLE 3
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(6)
    Q20_DIRECT_EPILOGUE_SINGLE q20hskm_dir, .q20hskm_dir_done
.q20hskm_dir_done:
    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .q20hskm_dp_after_ep, PRED_P0, CTRL_ALU(5)
    S_BRA               .q20hskm_sk_next, PRED_PT, CTRL_ALU(5)

    S_END_KERNEL
    S_PAD_256

%macro Q20_SETUP_XW_DUAL 1
    Q20_ZERO_ACC_64

    S_MOV_I             R138, 0x3c003c00, CTRL_ALU(1)               ; Q20-ZeroDC-Lite-HFMA2 [1.0h, 1.0h]
    S_MOV_I             R139, 1, CTRL_ALU(1)
    S_MOV_R             R140, R156, CTRL_ALU(1)                     ; sts_A0
    S_MOV_R             R142, R158, CTRL_ALU(1)                     ; lds_A0
    S_MOV_R             R143, R159, CTRL_ALU(1)                     ; lds_B0
    S_IADD3_I           R146, R98, -1, RZ, CTRL_ALU(1)             ; k_rem = k_len - 1

    ; X bounds predicates P3..P6 -> R137 byte 0
    S_IMAD_I            R101, R96, 256, R160, CTRL_ALU(6)          ; n0
    S_IADD3_I           R102, R101, 64,  RZ, CTRL_ALU(1)
    S_IADD3_I           R103, R101, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R104, R101, 192, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R101, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R102, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R103, R149, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, R104, R149, CTRL_YLD(13)
    Q20_S_P2R            R137, RZ, 0x78, CTRL_ALU(6)

    ; Single walking X ptr R128:R129
    S_MOV_C0            R128, 0x170, CTRL_ALU(1)
    S_MOV_C0            R129, 0x174, CTRL_ALU(1)
    S_SHL_I             R105, R97, 6, CTRL_ALU(1)
    S_SHL_I             R106, R161, 4, CTRL_ALU(6)
    S_IADD3_R           R105, R105, R106, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R128, R101, R100, R128, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R105, 1,    R128, CTRL_ALU(1)
    S_SHL_I             R134, R100, 6, CTRL_ALU(6)
    S_IMAD_I            R106, R134, 3, RZ, CTRL_ALU(6)
    S_MOV_I             R107, 64, CTRL_ALU(6)
    S_ISUB_R            R135, R107, R106, CTRL_ALU(1)

    ; SMSP-isolated sub_tile (R108: 0=gate, 1=up) & ltid (R109: 0..127)
    S_SHF_R_U32_I       R108, R147, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R109, R147, 1, CTRL_ALU(1)
    S_LOP3_I            R110, R147, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R108, R108, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0=gate, 1=up)
    S_LOP3_3I           R109, R109, 0x60, R110, LOP3_AB_OR_C, CTRL_ALU(6)

    ; Select W_half_va (R122:R123): sub_tile==0 -> W_gate_va(0x168), sub_tile==1 -> W_up_va(0x190)
    S_ISETP_U32_I       CMP_EQ, P0, R108, 0, CTRL_ALU(1)
    S_MOV_C0            R122, 0x168, CTRL_ALU(1)
    S_MOV_C0            R123, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R124, 0x190, CTRL_ALU(1)
    S_MOV_C0            R125, 0x194, CTRL_ALU(6)
    S_SEL_R             R122, R122, R124, P0, CTRL_ALU(1)
    S_SEL_R             R123, R123, R125, P0, CTRL_ALU(6)

%if %1 == 0
    ; Pure F16 Dual: row_w0 = (uw & 0x18) | (u1 << 2) | (u2 << 1) | u0
    S_MOV_R             R141, R148, CTRL_ALU(1)
    S_LOP3_I            R111, R109, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk_w
    S_SHF_R_U32_I       R112, R109, 2, CTRL_ALU(6)                  ; uw
    S_LOP3_I            R113, R112, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R114, R112, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R115, R112, 2, CTRL_ALU(1)
    S_LOP3_I            R116, R112, 0x18, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R114, R114, 1, LOP3_AND, CTRL_ALU(1)        ; u1
    S_LOP3_I            R115, R115, 1, LOP3_AND, CTRL_ALU(6)        ; u2
    S_IMAD_I            R116, R114, 4, R116, CTRL_ALU(6)
    S_IMAD_I            R116, R115, 2, R116, CTRL_ALU(6)
    S_IADD3_R           R116, R116, R113, RZ, CTRL_ALU(6)           ; row_w0 (0..31)
    S_IMAD_I            R117, R99, 64, R116, CTRL_ALU(6)           ; bm*64 + row_w0
    S_SHL_I             R118, R97, 6, CTRL_ALU(1)
    S_SHL_I             R119, R111, 4, CTRL_ALU(6)
    S_IADD3_R           R118, R118, R119, RZ, CTRL_ALU(6)
    S_SHL_I             R121, R152, 6, CTRL_ALU(6)                  ; ldW_bytes = K_tiles * 64 = K * 2 (NEVER ldX_bytes!)
    S_IMAD_WIDE_U32_R   R130, R117, R121, R122, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R118, 1,    R130, CTRL_ALU(6)         ; W0_ptr
    S_SHL_I             R120, R121, 5, CTRL_ALU(6)                  ; 32 * ldW_bytes
    S_IMAD_WIDE_U32_I   R132, R120, 1,    R130, CTRL_ALU(6)         ; W1_ptr
%elif %1 == 1 || %1 == 2
    ; Homog Q5K or Q6K SOA16 Dual: W_ptr = W_half_va + (bm * K_tiles + k_start)*2048 + ltid*16
    S_MOV_R             R141, R157, CTRL_ALU(1)
    S_IMAD_R            R112, R99, R152, R97, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R112, 2048, R122, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R109, 16,   R130, CTRL_ALU(6)
%if %1 == 1
    S_LOP3_I            R113, R109, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R113, 0, CTRL_YLD(13)
%endif
%else
    ; Unified Mixed Dual (MXU): my_qt = (sub_tile==0) ? qt_gate(0x1b0) : qt_up(0x1b4)
    ; Pack R137.B1: P3=(my_qt==0 F16), P4=(my_qt==1 Q5K_Q6FMT), P5=(half==0)
    S_MOV_C0            R111, 0x1b0, CTRL_ALU(1)                    ; qt_gate
    S_MOV_C0            R112, 0x1b4, CTRL_ALU(6)                    ; qt_up
    S_SEL_R             R111, R111, R112, P0, CTRL_ALU(6)           ; my_qt
    S_LOP3_I            R113, R109, 1, LOP3_AND, CTRL_ALU(6)        ; half
    S_ISETP_U32_I       CMP_EQ, P3, R111, 0, CTRL_ALU(1)            ; P3 = is_f16
    S_ISETP_U32_I       CMP_EQ, P4, R111, 1, CTRL_ALU(1)            ; P4 = is_q5_q6fmt
    S_ISETP_U32_I       CMP_EQ, P5, R113, 0, CTRL_YLD(13)           ; P5 = half0
    Q20_S_P2R_B1         R137, R137, 0x38, CTRL_ALU(6)

    ; Compute BOTH Quant W_ptr (R130:R131) AND F16 W0/W1 ptrs (R132:R133, R124:R125) then select via P3!
    ; 1) Quant ptr -> R130:R131
    S_IMAD_R            R112, R99, R152, R97, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R112, 2048, R122, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R130, R109, 16,   R130, CTRL_ALU(6)

    ; 2) Coalesced F16 ptrs -> W0(R124:R125), W1(R132:R133)
    S_LOP3_I            R111, R109, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk_w
    S_SHF_R_U32_I       R112, R109, 2, CTRL_ALU(6)                  ; uw
    S_LOP3_I            R113, R112, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R114, R112, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R115, R112, 2, CTRL_ALU(1)
    S_LOP3_I            R116, R112, 0x18, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R114, R114, 1, LOP3_AND, CTRL_ALU(1)        ; u1
    S_LOP3_I            R115, R115, 1, LOP3_AND, CTRL_ALU(6)        ; u2
    S_IMAD_I            R116, R114, 4, R116, CTRL_ALU(6)
    S_IMAD_I            R116, R115, 2, R116, CTRL_ALU(6)
    S_IADD3_R           R116, R116, R113, RZ, CTRL_ALU(6)           ; row_w0
    S_IMAD_I            R117, R99, 64, R116, CTRL_ALU(6)           ; bm*64 + row_w0
    S_SHL_I             R118, R97, 6, CTRL_ALU(1)
    S_SHL_I             R119, R111, 4, CTRL_ALU(6)
    S_IADD3_R           R118, R118, R119, RZ, CTRL_ALU(6)
    S_SHL_I             R121, R152, 6, CTRL_ALU(6)                  ; ldW_bytes = K_tiles * 64 = K * 2 (NEVER ldX_bytes!)
    S_IMAD_WIDE_U32_R   R124, R117, R121, R122, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R124, R118, 1,    R124, CTRL_ALU(6)         ; F16 W0_ptr
    S_SHL_I             R120, R121, 5, CTRL_ALU(6)                  ; 32 * ldW_bytes
    S_IMAD_WIDE_U32_I   R132, R120, 1,    R124, CTRL_ALU(6)         ; F16 W1_ptr

    ; Select active W0_ptr (R130:R131), W0_step (R136), sts_B0 (R141), sts_B2 (R145) via P3 (is_f16)!
    S_SEL_R             R130, R124, R130, P3, CTRL_ALU(1)
    S_SEL_R             R131, R125, R131, P3, CTRL_ALU(1)
    S_MOV_I             R118, 64, CTRL_ALU(1)
    S_MOV_I             R119, 2048, CTRL_ALU(6)
    S_SEL_R             R136, R118, R119, P3, CTRL_ALU(1)           ; W0_step (64 or 2048)
    S_SEL_R             R141, R148, R157, P3, CTRL_ALU(1)           ; sts_B0
    S_IADD3_I           R120, R148, 0x100, RZ, CTRL_ALU(1)
    S_IADD3_I           R121, R157, 0x820, RZ, CTRL_ALU(6)
    S_SEL_R             R145, R120, R121, P3, CTRL_ALU(1)           ; sts_B2
%endif
%endmacro

%macro Q20_SK_REDUCE_DUAL 1
    S_MOV_R             R132, R106, CTRL_ALU(1)                     ; c_first
    S_MOV_R             R133, R107, CTRL_ALU(1)                     ; c_last
    S_LOP3_I            R124, R167, 0xffff, LOP3_AND, CTRL_ALU(1)   ; bn
    S_SHF_R_U32_I       R125, R167, 16, CTRL_ALU(1)                 ; bm (0..M/64-1)
    S_MOV_C0            R126, 0x198, CTRL_ALU(1)                    ; sk_part_va
    S_MOV_C0            R127, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R128, 0x1a0, CTRL_ALU(1)                    ; sk_head_va
    S_MOV_C0            R129, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R136, 0x160, CTRL_ALU(1)                    ; out_f16_va
    S_MOV_C0            R137, 0x164, CTRL_ALU(1)
    S_MOV_C0            R138, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R139, 0x18c, CTRL_ALU(6)                    ; ldY

    S_ISETP_U32_I       CMP_NE, P0, R139, 0, CTRL_YLD(13)
    S_SEL_R             R138, R139, R138, P0, CTRL_ALU(6)           ; ldY = ldY ? ldY : M
    S_SHL_I             R138, R138, 1, CTRL_ALU(1)                  ; ldY_bytes = ldY * 2

    ; warp (R130) = tid>>5, lane (R131) = tid&31, hw (R122) = lane>>4 (0..1), c4 (R123) = lane&15 (0..15)
    S_SHF_R_U32_I       R130, R147, 5, CTRL_ALU(1)
    S_LOP3_I            R131, R147, 31, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R122, R131, 4, CTRL_ALU(1)                  ; hw (0..1)
    S_LOP3_I            R123, R131, 15, LOP3_AND, CTRL_ALU(6)       ; c4 (0..15)

    ; n_base (R134) = bn * 256, n_rows (R135) = min(256, B - bn*256)
    S_SHL_I             R134, R124, 8, CTRL_ALU(6)
    S_ISUB_R            R135, R149, R134, CTRL_ALU(6)
    S_MOV_I             R121, 256, CTRL_ALU(6)
    S_IMIN_U32_R        R135, R135, R121, CTRL_ALU(1)

    ; out_col_base (R136:R137) = out_f16_va + (bm*64 + c4*4)*2 = out_f16_va + bm*128 + c4*8
    S_IMAD_I            R120, R125, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R120, R123, 8, R120, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R136, R120, 1, R136, CTRL_ALU(1)

    ; head_base (R140:R141) = sk_head_va + t_sk*131072 + c4*16
    S_SHL_I             R121, R123, 4, CTRL_ALU(6)                  ; c4 * 16
    S_IMAD_WIDE_U32_I   R140, R163, 131072, R128, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R140, R121, 1, R140, CTRL_ALU(1)

    ; peer_base (R142:R143) = sk_part_va + (c_first+1)*131072 + c4*16
    S_IADD3_I           R132, R132, 1, RZ, CTRL_ALU(6)              ; c_first + 1
    S_IMAD_WIDE_U32_I   R142, R132, 131072, R126, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R142, R121, 1, R142, CTRL_ALU(1)
    S_ISUB_R            R133, R133, R132, CTRL_ALU(6)
    S_IADD3_I           R133, R133, 1, RZ, CTRL_ALU(1)              ; n_peers (>= 1)

    ; 16 iterations: row = warp*32 + iter*2 + hw (each half-warp writes 16x4=64 FP16s = 128B!)
    S_IMAD_I            R119, R130, 32, R122, CTRL_ALU(1)           ; row_cur = warp*32 + hw
    S_MOV_I             R118, 0, CTRL_ALU(6)                        ; iter = 0..15

    ; Fast path: 4 row-pairs/iter (4x MLP + overlapped head+peer0 + 16-wide batched SwiGLU!)
.%1_row4_lp:
    S_IADD3_I           R104, R118, 4, RZ, CTRL_ALU(1)
    S_LOP3_I            R105, R119, 1, LOP3_OR, CTRL_ALU(6)         ; warp-uniform max(row_pair) = row_even + 1!
    S_IADD3_I           R105, R105, 6, RZ, CTRL_ALU(6)              ; warp-uniform row_even + 7 (ZERO half-warp divergence!)
    S_ISETP_U32_I       CMP_GT, P0, R104, 16, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R105, R135, CTRL_YLD(13)
    S_BRA               .%1_row_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .%1_row_lp, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R108, R119, 512, R140, CTRL_ALU(1)          ; head_ptr
    S_IMAD_WIDE_U32_I   R110, R119, 512, R142, CTRL_ALU(1)          ; peer_ptr
    S_MOV_I             R112, 0, CTRL_ALU(1)
    S_MOV_I             R113, 1, CTRL_ALU(6)

    ; Issue ALL 8 head LDG.E.128.STRONG.GPU (4 gate -> R0..R15, 4 up -> R16..R31, bar 0)
    %assign _r 0
    %rep 4
        Q20_S_LDG_E_128_STRONG_GPU R%[_r*4],    R108, _r*1024,       CTRL_WR(0, 1)
        %if _r == 3
            Q20_S_LDG_E_128_STRONG_GPU R%[16+_r*4], R108, _r*1024 + 256, CTRL_WR(0, 2)
        %else
            Q20_S_LDG_E_128_STRONG_GPU R%[16+_r*4], R108, _r*1024 + 256, CTRL_WR(0, 1)
        %endif
    %assign _r _r+1
    %endrep

    ; Do-while peer loop (n_peers >= 1 ALWAYS for split tiles -> guarantees bar 0 & bar 1 drained!)
.%1_p4_lp:
    ; Issue ALL 8 peer LDG.E.128.STRONG.GPU (4 gate -> R32..R47, 4 up -> R48..R63, bar 1, rd_bar 5)
    %assign _r 0
    %rep 4
        Q20_S_LDG_E_128_STRONG_GPU R%[32+_r*4], R110, _r*1024,       CTRL_WR_RD_WAIT(1, 5, 0, 1)
        %if _r == 3
            Q20_S_LDG_E_128_STRONG_GPU R%[48+_r*4], R110, _r*1024 + 256, CTRL_WR_RD_WAIT(1, 5, 0, 2)
        %else
            Q20_S_LDG_E_128_STRONG_GPU R%[48+_r*4], R110, _r*1024 + 256, CTRL_WR_RD_WAIT(1, 5, 0, 1)
        %endif
    %assign _r _r+1
    %endrep
    S_IMAD_WIDE_U32_I   R110, R113, 131072, R110, CTRL_WAIT(32, 1)
    S_IADD3_I           R112, R112, 1, RZ, CTRL_ALU(1)
    S_FADD_R            R0, R0, R32, CTRL_WAIT(3, 1)
    %assign _j 1
    %rep 31
        %if _j == 31
            S_FADD_R    R%[_j], R%[_j], R%[32+_j], CTRL_ALU(6)
        %else
            S_FADD_R    R%[_j], R%[_j], R%[32+_j], CTRL_ALU(1)
        %endif
    %assign _j _j+1
    %endrep
    S_ISETP_U32_R       CMP_LT, P0, R112, R133, CTRL_YLD(13)
    S_BRA               .%1_p4_lp, PRED_P0, CTRL_ALU(5)

.%1_p4_dn:
    ; Pipelined 16-wide SwiGLU (R0..R15 = gate, R16..R31 = up) -> R64..R71 FP16x2 (0 XU bar reuse!)
    %assign _j 0
    %rep 16
        %if _j == 15
            S_FMUL_I    R%[32+_j], R%[_j], Q20_F32_NEG_LOG2E, CTRL_ALU(6)
        %else
            S_FMUL_I    R%[32+_j], R%[_j], Q20_F32_NEG_LOG2E, CTRL_ALU(1)
        %endif
    %assign _j _j+1
    %endrep
    ; Rotating 4-deep MUFU_EX2 -> FADD_I (+1.0) pipeline (bars 0..3 cleared before reuse!)
    S_MUFU              MUFU_EX2, R32, R32, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R33, R33, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R34, R34, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R35, R35, CTRL_WR(3, 4)
    %assign _j 4
    %rep 12
        %assign _b (_j & 3)
        S_FADD_I        R%[32+_j-4], R%[32+_j-4], Q20_F32_ONE, CTRL_WAIT(1 << _b, 1)
        S_MUFU          MUFU_EX2,    R%[32+_j],   R%[32+_j],  CTRL_WR(_b, 2)
    %assign _j _j+1
    %endrep
    S_FADD_I            R44, R44, Q20_F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R45, R45, Q20_F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R46, R46, Q20_F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R47, R47, Q20_F32_ONE, CTRL_WAIT(8, 6)
    ; Overlap 16x (g * u) before/during rotating MUFU_RCP -> FMUL(gu * sig) pipeline!
    %assign _j 0
    %rep 16
        S_FMUL_R        R%[_j], R%[_j], R%[16+_j], CTRL_ALU(1)
    %assign _j _j+1
    %endrep
    S_MUFU              MUFU_RCP, R32, R32, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R33, R33, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R34, R34, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R35, R35, CTRL_WR(3, 4)
    %assign _j 4
    %rep 12
        %assign _b (_j & 3)
        S_FMUL_R        R%[32+_j-4], R%[_j-4], R%[32+_j-4], CTRL_WAIT(1 << _b, 1)
        S_MUFU          MUFU_RCP,    R%[32+_j], R%[32+_j],  CTRL_WR(_b, 2)
    %assign _j _j+1
    %endrep
    S_FMUL_R            R44, R12, R44, CTRL_WAIT(1, 1)
    S_FMUL_R            R45, R13, R45, CTRL_WAIT(2, 1)
    S_FMUL_R            R46, R14, R46, CTRL_WAIT(4, 1)
    S_FMUL_R            R47, R15, R47, CTRL_WAIT(8, 6)
    ; 4x F2F + 2x PRMT groups (bars 0..3 strictly cleared before reuse!)
    %assign _g 0
    %rep 4
        S_F2F_F16_F32   R%[32+_g*4+0], R%[32+_g*4+0], CTRL_WR(0, 4)
        S_F2F_F16_F32   R%[32+_g*4+1], R%[32+_g*4+1], CTRL_WR(1, 4)
        S_F2F_F16_F32   R%[32+_g*4+2], R%[32+_g*4+2], CTRL_WR(2, 4)
        S_F2F_F16_F32   R%[32+_g*4+3], R%[32+_g*4+3], CTRL_WR(3, 4)
        S_PRMT_I        R%[64+_g*2+0], R%[32+_g*4+0], 0x5410, R%[32+_g*4+1], CTRL_WAIT(3, 1)
        S_PRMT_I        R%[64+_g*2+1], R%[32+_g*4+2], 0x5410, R%[32+_g*4+3], CTRL_WAIT(12, 6)
    %assign _g _g+1
    %endrep
    ; Compute 4 out_ptrs (R80..R87) -> also guarantees >= 12c PRMT->STG spacing!
    S_IADD3_R           R90, R134, R119, RZ, CTRL_ALU(6)
    S_IADD3_I           R91, R90, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R92, R90, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R93, R90, 6, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R80, R90, R138, R136, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R82, R91, R138, R136, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R84, R92, R138, R136, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R86, R93, R138, R136, CTRL_ALU(6)
    S_STG_E_64          R80, 0, R64, CTRL_RD(5, 1)
    S_STG_E_64          R82, 0, R66, CTRL_RD(5, 1)
    S_STG_E_64          R84, 0, R68, CTRL_RD(5, 1)
    S_STG_E_64          R86, 0, R70, CTRL_RD(5, 2)

    S_IADD3_I           R119, R119, 8, RZ, CTRL_WAIT(32, 1)
    S_IADD3_I           R118, R118, 4, RZ, CTRL_ALU(6)
    S_BRA               .%1_row4_lp, PRED_PT, CTRL_ALU(5)

    ; Scalar tail for partial B % 256 != 0 tiles
.%1_row_lp:
    S_ISETP_U32_I       CMP_GE, P0, R118, 16, CTRL_YLD(13)
    S_BRA               .%1_done, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_LT, P5, R119, R135, CTRL_YLD(13)        ; P5 = (row_cur < n_rows)

    ; Load head gate (R0..R3) & head up (R4..R7) via L2-coherent STRONG.GPU under PRED_P5
    S_IMAD_WIDE_U32_I   R108, R119, 512, R140, CTRL_ALU(6)
    Q20_S_LDG_E_128_STRONG_GPU R0, R108, 0,   CTRL_WR(0, 1), PRED_P5
    Q20_S_LDG_E_128_STRONG_GPU R4, R108, 256, CTRL_WR(1, 2), PRED_P5

    ; Peer loop (deterministic ascending c = c_first+1 .. c_last)
    S_IMAD_WIDE_U32_I   R110, R119, 512, R142, CTRL_ALU(1)
    S_MOV_I             R112, 0, CTRL_ALU(1)
    S_MOV_I             R113, 1, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 1)

.%1_peer_lp:
    S_ISETP_U32_R       CMP_GE, P0, R112, R133, CTRL_YLD(13)
    S_BRA               .%1_peer_dn, PRED_P0, CTRL_ALU(5)
    Q20_S_LDG_E_128_STRONG_GPU R8,  R110, 0,   CTRL_WR_RD_WAIT(0, 5, 0, 1), PRED_P5
    Q20_S_LDG_E_128_STRONG_GPU R12, R110, 256, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P5
    S_IMAD_WIDE_U32_I   R110, R113, 131072, R110, CTRL_WAIT(32, 1)
    S_IADD3_I           R112, R112, 1, RZ, CTRL_ALU(1)
    S_FADD_R            R0, R0, R8,  CTRL_WAIT(1, 1), PRED_P5
    S_FADD_R            R1, R1, R9,  CTRL_ALU(1), PRED_P5
    S_FADD_R            R2, R2, R10, CTRL_ALU(1), PRED_P5
    S_FADD_R            R3, R3, R11, CTRL_ALU(1), PRED_P5
    S_FADD_R            R4, R4, R12, CTRL_WAIT(2, 1), PRED_P5
    S_FADD_R            R5, R5, R13, CTRL_ALU(1), PRED_P5
    S_FADD_R            R6, R6, R14, CTRL_ALU(1), PRED_P5
    S_FADD_R            R7, R7, R15, CTRL_ALU(6), PRED_P5
    S_BRA               .%1_peer_lp, PRED_PT, CTRL_ALU(5)

.%1_peer_dn:
    ; Compute 4x SiLU(R0..R3) * R4..R7 -> FP16x2 (R16, R17) & STG.E.64 under PRED_P5!
    Q20_SWIGLU_PACK4_F16 R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11, R16, R17
    S_IADD3_R           R106, R134, R119, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R104, R106, R138, R136, CTRL_ALU(6)
    S_STG_E_64          R104, 0, R16, CTRL_RD(5, 2), PRED_P5

    S_IADD3_I           R119, R119, 2, RZ, CTRL_WAIT(32, 1)
    S_IADD3_I           R118, R118, 1, RZ, CTRL_ALU(6)
    S_BRA               .%1_row_lp, PRED_PT, CTRL_ALU(5)
.%1_done:
%endmacro

%macro Q20_DEFINE_DUAL_HSK 4
align 256
%1:
    S_S2R               R147, SR_TID_X,   CTRL_WR(0, 1)             ; tid (0..255)
    S_S2R               R150, SR_CTAID_X, CTRL_WR(1, 1)             ; ctaid (0..79)
    Q20_LOAD_BATCH_B     R149, 0x1bc, R168, R169, R170
    S_ISETP_U32_I       CMP_EQ, P0, R149, 0, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    Q20_PRECOMP_SMEM_256x128 1                                       ; is_dual=1 (wm_stride=0x100!)

    ; M_tiles = M >> 6 (64 output cols per tile!), N_tiles (R151) = (B+255)>>8, K_tiles (R152) = K>>5
    S_MOV_C0            R168, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R169, 0x184, CTRL_ALU(6)                    ; K
    S_SHF_R_U32_I       R168, R168, 6, CTRL_ALU(1)                  ; M_tiles = M / 64
    S_SHF_R_U32_I       R152, R169, 5, CTRL_ALU(1)                  ; K_tiles = K / 32
    S_IADD3_I           R151, R149, 255, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R151, R151, 8, CTRL_ALU(6)                  ; N_tiles

    ; Q18 SP-TP init (cbuf0[0x1c0]=ag_flag_va, [0x1c8]=ag_slot_k, [0x1cc]=my_rank)
    Q20_SP_INIT          0x1c0, 0x1c8, 0x1cc, %4_spi

    S_IMAD_R            R170, R179, R151, RZ, CTRL_ALU(6)           ; T_total
    S_MOV_I             R171, 80, CTRL_ALU(6)
    Q20_RCP_U32          R172, R171
    Q20_EXACT_DIV_U32    R173, R170, R171, R172, R174, R175
    S_IMAD_I            R153, R173, 80, RZ, CTRL_ALU(6)             ; T_dp
    S_ISUB_R            R162, R170, R153, CTRL_ALU(1)               ; T_sk

    ; ==================== PHASE 1: DP WAVES (Direct In-Register SwiGLU -> FP16) ====================
    S_MOV_R             R154, R150, CTRL_ALU(6)                     ; tile_cur = ctaid
.%4_dp_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R153, CTRL_YLD(13)
    S_BRA               .%4_sk_init, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .%4_dp_sp, PRED_P0, CTRL_ALU(5)

    Q20_RCP_U32          R170, R151
    Q20_EXACT_DIV_U32    R99, R154, R151, R170, R171, R172          ; bm
    S_IMAD_R            R96, R99, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R96, R154, R96, CTRL_ALU(6)               ; bn
    S_BRA               .%4_dp_dec_ok, PRED_PT, CTRL_ALU(5)

.%4_dp_sp:
    ; Q18 2x L2-weight-lockstep: bm = tile >> 1, bn = (tile & 1) ^ my_rank!
    ;   - Q5K/Q6K/MXU (1.0-1.5 B/wt): 40 even CTAs warm L2 at t=0; 40 odd CTAs catch up via L2 hits!
    ;   - F16/F16 (%2==0, 2.0 B/wt = 140 MiB/L): phase-lock all 80 CTAs to prevent L2 thrash (-52 us/L)!
    S_SHF_R_U32_I       R99, R154, 1, CTRL_ALU(1)                  ; bm = tile_cur >> 1
    S_LOP3_I            R96, R154, 1, LOP3_AND, CTRL_ALU(6)        ; bn_raw = tile_cur & 1
    S_ISETP_U32_I       CMP_EQ, P1, R96, 0, CTRL_ALU(1)
    S_LOP3_R            R96, R96, R180, LOP3_XOR, CTRL_YLD(13)    ; bn = bn_raw ^ my_rank
%if %2 == 0
    Q20_SP_WAIT_AG       0x1c0, %4_dp_ag
%else
    S_BRA               .%4_dp_dec_ok, PRED_P1, CTRL_ALU(5)
    Q20_SP_WAIT_AG       0x1c0, %4_dp_ag
%endif

.%4_dp_dec_ok:
    S_IMAD_I            R167, R99, 65536, R96, CTRL_ALU(1)        ; save bn | (bm<<16)

    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(1)           ; ldX_bytes
    S_MOV_I             R97, 0, CTRL_ALU(1)                        ; k_start = 0
    S_MOV_R             R98, R152, CTRL_ALU(1)                     ; k_len = K_tiles
    S_MOV_I             R165, 0x80000000, CTRL_ALU(6)               ; Phase 1 sentinel
    S_BRA               .%4_run_body, PRED_PT, CTRL_ALU(5)

.%4_dp_after_ep:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R154, R154, 80, RZ, CTRL_ALU(6)
    S_BRA               .%4_dp_lp, PRED_PT, CTRL_ALU(5)

    ; ==================== PHASE 2: STREAM-K (In-Kernel atomicAdd Reduction) ====================
.%4_sk_init:
    S_ISETP_U32_I       CMP_EQ, P0, R162, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R166, R162, R152, RZ, CTRL_ALU(6)           ; W_sk
    S_MOV_I             R168, 80, CTRL_ALU(6)
    S_IMIN_U32_R        R164, R166, R168, CTRL_ALU(6)               ; G_sk = min(80, W_sk)
    S_ISETP_U32_R       CMP_GE, P0, R150, R164, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    Q20_RCP_U32          R170, R164
    S_IMAD_R            R171, R150, R166, RZ, CTRL_ALU(1)
    S_IADD3_I           R172, R150, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            R172, R172, R166, RZ, CTRL_ALU(6)
    Q20_EXACT_DIV_U32    R154, R171, R164, R170, R173, R174          ; iter_cur
    Q20_EXACT_DIV_U32    R155, R172, R164, R170, R173, R174          ; iter_end

.%4_sk_lp:
    S_ISETP_U32_R       CMP_GE, P0, R154, R155, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_WAIT(32, 4)

    Q20_RCP_U32          R170, R152
    Q20_EXACT_DIV_U32    R163, R154, R152, R170, R171, R172          ; t_sk
    S_IMAD_R            R173, R163, R152, RZ, CTRL_ALU(6)
    S_ISUB_R            R97, R154, R173, CTRL_ALU(1)               ; seg_k_start
    S_IADD3_R           R174, R173, R152, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R165, R155, R174, CTRL_ALU(6)               ; seg_end
    S_ISUB_R            R98, R165, R154, CTRL_ALU(1)               ; seg_k_len

    S_IADD3_R           R175, R153, R163, RZ, CTRL_ALU(1)           ; tile_idx = T_dp + t_sk
    S_LOP3_I            R170, R178, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)
    S_BRA               .%4_sk_sp, PRED_P0, CTRL_ALU(5)

    Q20_RCP_U32          R170, R151
    Q20_EXACT_DIV_U32    R99, R175, R151, R170, R171, R172          ; bm
    S_IMAD_R            R96, R99, R151, RZ, CTRL_ALU(6)
    S_ISUB_R            R96, R175, R96, CTRL_ALU(6)               ; bn
    S_BRA               .%4_sk_dec_ok, PRED_PT, CTRL_ALU(5)

.%4_sk_sp:
    S_SHF_R_U32_I       R99, R175, 1, CTRL_ALU(1)                  ; bm = tile_idx >> 1
    S_LOP3_I            R96, R175, 1, LOP3_AND, CTRL_ALU(6)        ; bn_raw = tile_idx & 1
    S_ISETP_U32_I       CMP_EQ, P1, R96, 0, CTRL_ALU(1)
    S_LOP3_R            R96, R96, R180, LOP3_XOR, CTRL_YLD(13)    ; bn = bn_raw ^ my_rank
    S_BRA               .%4_sk_dec_ok, PRED_P1, CTRL_ALU(5)
    Q20_SP_WAIT_AG       0x1c0, %4_sk_ag

.%4_sk_dec_ok:
    S_IMAD_I            R167, R99, 65536, R96, CTRL_ALU(1)

    S_MOV_C0            R100, 0x188, CTRL_ALU(1)
    S_SHL_I             R101, R152, 6, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R100, 0, CTRL_YLD(13)
    S_SEL_R             R100, R100, R101, P0, CTRL_ALU(6)

    ; ---- SHARED DUAL-GEMM K-LOOP BODY (B1_OFF = 0x200!) ----
.%4_run_body:
    Q20_SETUP_XW_DUAL    %2
    Q20_PROLOGUE_STAGE0_256x128 %2, 0x200
    Q20_BRANCH_DEAD_HALF_N 1, .%4_hlp_chk
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%4_tail, PRED_NP0, CTRL_ALU(5)
    %3                  0x200, .%4_klp
.%4_tail:
    Q20_TAIL_256x128     0x200
    S_BRA               .%4_after_tail, PRED_PT, CTRL_ALU(5)
.%4_hlp_chk:
    S_ISETP_U32_I       CMP_GT, P0, R146, 0, CTRL_YLD(13)
    S_BRA               .%4_hlp_end, PRED_NP0, CTRL_ALU(5)
    Q20_KLOOP_HELPER_256x128 %2, .%4_hlp
.%4_hlp_end:
    S_BAR_SYNC          CTRL_WAIT(4, 6)
.%4_after_tail:

    ; Phase 1 DP OR Single-CTA Full-Tile SK fast-path -> Direct In-Register SwiGLU!
    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .%4_ep_direct, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R98, R165, R154, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P1, R98, R152, CTRL_YLD(13)
    S_BRA               .%4_ep_direct, PRED_P1, CTRL_ALU(5)

    ; Split-tile SK: write [64 gate | 64 up] FP32 partial -> sk_part_va[ctaid] or sk_head_va[t_sk]
    S_IMAD_R            R101, R163, R152, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P1, R154, R101, CTRL_ALU(1)         ; P1 = (seg_k_start > 0)
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(1)   ; bn
    S_MOV_C0            R72, 0x198, CTRL_ALU(1)                    ; sk_part_va
    S_MOV_C0            R73, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R74, 0x1a0, CTRL_ALU(1)                    ; sk_head_va
    S_MOV_C0            R75, 0x1a4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R72, R150, 131072, R72, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R74, R163, 131072, R74, CTRL_ALU(6)
    S_SEL_R             R64, R72, R74, P1, CTRL_ALU(1)
    S_SEL_R             R65, R73, R75, P1, CTRL_ALU(1)
    S_MOV_I             R66, 512, CTRL_ALU(1)
    S_MOV_I             R67, 0, CTRL_ALU(1)
    S_SHL_I             R68, R96, 8, CTRL_ALU(6)
    S_ISUB_R            R68, R149, R68, CTRL_ALU(6)               ; B - bn*256
    Q20_EPILOGUE_FP32_256x128 1, 0, %4_skp                           ; is_dual=1!

    S_MOV_R             R104, R163, CTRL_ALU(1)
    S_MOV_R             R105, R152, CTRL_ALU(1)
    S_MOV_R             R109, R164, CTRL_ALU(6)
    Q20_SK_COMPUTE_CTAS

    S_MOV_C0            R96, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R97, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R163, 4, R96, CTRL_ALU(6)
    Q20_SK_ATOMIC_ARRIVE .%4_sk_next

    Q20_SK_REDUCE_DUAL   %4_red

.%4_sk_next:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_R             R154, R165, CTRL_ALU(6)
    S_BRA               .%4_sk_lp, PRED_PT, CTRL_ALU(5)

.%4_ep_direct:
    S_MOV_C0            R64, 0x160, CTRL_ALU(1)                    ; out_f16_va
    S_MOV_C0            R65, 0x164, CTRL_ALU(1)
    S_MOV_C0            R66, 0x180, CTRL_ALU(1)                    ; M
    S_MOV_C0            R69, 0x18c, CTRL_ALU(6)                    ; ldY
    S_ISETP_U32_I       CMP_NE, P2, R69, 0, CTRL_YLD(13)
    S_SEL_R             R66, R69, R66, P2, CTRL_ALU(1)           ; ldY
    S_SHF_R_U32_I       R99, R167, 16, CTRL_ALU(1)                 ; bm
    S_LOP3_I            R96, R167, 0xffff, LOP3_AND, CTRL_ALU(6)   ; bn
    S_IMAD_WIDE_U32_I   R64, R99, 128, R64, CTRL_ALU(1)          ; out_f16 + bm*64*2
    S_SHL_I             R66, R66, 1, CTRL_ALU(1)                  ; ldY * 2
    S_SHL_I             R67, R96, 8, CTRL_ALU(1)                  ; bn * 256
    S_MOV_R             R68, R149, CTRL_ALU(6)                     ; B
    Q20_EPILOGUE_DUAL_SWIGLU_256x64
    S_ISETP_U32_I       CMP_EQ, P0, R165, 0x80000000, CTRL_YLD(13)
    S_BRA               .%4_dp_after_ep, PRED_P0, CTRL_ALU(5)
    S_BRA               .%4_sk_next, PRED_PT, CTRL_ALU(5)

    S_END_KERNEL
    S_PAD_256
%endmacro


; ============================================================================
; INSTANTIATE ALL 4 DUAL-GEMM h884 KERNELS (MaxR = R181, QMD regs = 192!)
; ============================================================================
Q20_DEFINE_DUAL_HSK k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70,       0, Q20_KLOOP_256x128_F16, q20duf16
Q20_DEFINE_DUAL_HSK k_dual_gemm_q5k_soa16_256x128_8w_hsk_h884_swiglu_sm70, 1, Q20_KLOOP_256x128_Q5K, q20duq5
Q20_DEFINE_DUAL_HSK k_dual_gemm_q6k_soa16_256x128_8w_hsk_h884_swiglu_sm70, 2, Q20_KLOOP_256x128_Q6K, q20duq6
Q20_DEFINE_DUAL_HSK k_dual_gemm_mixed_soa16_256x128_8w_hsk_h884_swiglu_sm70, 3, Q20_KLOOP_256x128_MXU, q20dumx

