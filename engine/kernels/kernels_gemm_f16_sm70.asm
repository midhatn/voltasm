; ============================================================================
; kernels_gemm_f16_sm70.asm - Pure-FP16 -> FP32 Volta SM70 (GV100) HMMA.884
;                             Prefill GEMM (Decoupled from Quantization!)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; Y[B, ldY] f32 = X_f16[B, K] @ W_f16[M, K]^T  (+ Y if add_res != 0)
;
; Q0 Baseline: 64x64x32 4-warp 2-stage double-buffered SMEM (16 KB, 4 CTAs/SM),
;              4-slice K8 overlapped LDS.128 + Gray-code HMMA.884 .reuse!
;              Supports ANY M (predicates W load when m_row >= M, e.g. M=24).
;
; cbuf0 ABI (identical to kernels_q4k_prefill_sm70.asm!):
;   0x160 u64 Y_va           [B, ldY] f32 row-major
;   0x168 u64 W_f16_va       [M, K] f16 row-major
;   0x170 u64 X_f16_va       [B, K] f16 row-major
;   0x178 u64 state_va       ([+16] = u32 batch_B)
;   0x180 u32 M              (rows of W; epilogue writes 64-col tiles, so pad ldY >= ceil64(M) when M%64!=0)
;   0x184 u32 K              (multiple of 64)
;   0x188 u32 W_row_stride   (= K * 2 bytes)
;   0x18c u32 add_res        (0=store, non-zero=Y += acc)
;   0x190 u32 ldY            (0 -> M, else row stride in floats)
;   0x194 u32 swizzle_xy     (0 -> ctaid.x=bm, ctaid.y=bn; 1 -> swapped)
; ============================================================================

global k_gemm_f16_64x64_sm70

%macro EMIT_F16_LOAD_W16 0
    S_LDG_E_128         R40, R106, 0,  CTRL_WR(0, 1), PRED_P2
    S_LDG_E_128         R44, R106, 16, CTRL_WR(0, 2), PRED_P2
%endmacro

%macro EMIT_F16_STORE_W16 2
    ; args: wait_mask (1 for bar 0), stage_off (0 or 0x2000)
    S_NOP               CTRL_WAIT((%1) | 32, 1)
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R43, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R44, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R45, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R46, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R47, 0, CTRL_ALU(6), PRED_NP2
    S_STS_128           R100, %2, R40, CTRL_RD(5, 1)
    S_STS_128           R101, %2, R44, CTRL_RD(5, 2)
%endmacro

align 256
k_gemm_f16_64x64_sm70:
    EMIT_VOLTA_GEMM_64x64_SETUP

    ; Predicate P2 = (m_row < M) so non-multiple-of-64 M (e.g. M=24) never OOB-reads W!
    S_MOV_C0            R19, 0x180, CTRL_ALU(6)             ; M
    S_ISETP_U32_R       CMP_LT, P2, R17, R19, CTRL_YLD(13)

    ; Add half * 32 bytes to W_ptr (R106:R107) so each thread loads 16 contiguous FP16s
    S_SHL_I             R19, R14, 5, CTRL_ALU(6)            ; half * 32
    S_IMAD_WIDE_U32_I   R106, R19, 1, R106, CTRL_ALU(6)

    ; k_iters (R110) = K >> 5 (BK = 32 -> 2 half-stages per loop!)
    S_SHF_R_U32_I       R110, R15, 5, CTRL_ALU(6)           ; K / 32 (multiple of 2)

    ; Prologue: load K-step 0 into Stage 0
    EMIT_F16_LOAD_W16
    EMIT_VOLTA_LOAD_X16
    S_IMAD_WIDE_U32_I   R106, R112, 64, R106, CTRL_WAIT(17, 1) ; wait bar 0+4 -> advance W_ptr & X_ptr
    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_ALU(6)
    EMIT_F16_STORE_W16  0, 0x0000
    EMIT_VOLTA_STORE_X16 0, 0x0000
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_IADD3_I           R110, R110, -2, RZ, CTRL_ALU(6)
    S_MOV_I             R111, 0, CTRL_ALU(6)                ; loop counter

.gf16_lp:
    ; Stage 0 compute overlapped with Stage 1 global load!
    EMIT_F16_LOAD_W16
    EMIT_VOLTA_LOAD_X16
    EMIT_VOLTA_HMMA_64x64_BK32 0x0000

    S_IMAD_WIDE_U32_I   R106, R112, 64, R106, CTRL_WAIT(17, 1)
    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_ALU(6)
    EMIT_F16_STORE_W16  0, 0x2000
    EMIT_VOLTA_STORE_X16 0, 0x2000
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Check if more pairs remain (R111 < R110)
    S_ISETP_U32_R       CMP_LT, P3, R111, R110, CTRL_YLD(13)
    S_BRA               .gf16_tail, PRED_NP3, CTRL_ALU(5)

    ; Stage 1 compute overlapped with next Stage 0 global load!
    EMIT_F16_LOAD_W16
    EMIT_VOLTA_LOAD_X16
    EMIT_VOLTA_HMMA_64x64_BK32 0x2000

    S_IMAD_WIDE_U32_I   R106, R112, 64, R106, CTRL_WAIT(17, 1)
    S_IMAD_WIDE_U32_I   R104, R112, 64, R104, CTRL_ALU(6)
    EMIT_F16_STORE_W16  0, 0x0000
    EMIT_VOLTA_STORE_X16 0, 0x0000
    S_IADD3_I           R111, R111, 2, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .gf16_lp, PRED_PT, CTRL_ALU(5)

.gf16_tail:
    ; Final Stage 1 compute
    EMIT_VOLTA_HMMA_64x64_BK32 0x2000
    EMIT_VOLTA_64x64_EPILOGUE gf16
