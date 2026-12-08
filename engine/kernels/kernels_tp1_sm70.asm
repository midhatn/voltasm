; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_tp1_sm70.asm - Local-Only Single-GPU (TP=1) SM70 SASS Helper Kernels
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100 / Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; Strictly tail-appended after kernels_diamond_v3_decode_sm70.asm so the
; existing 201-kernel .rodata prefix remains 100% byte-identical.
;
; Three local-only residual-add + RMSNorm(5120, eps=1e-6) kernels replacing
; cross-GPU NVLink all-reduce barriers in --single-card (TP=1) mode:
;   - Zero NVLink peer pointers, zero spin/watchdog, zero MEMBAR.SYS,
;     pure L1/L2-cached local LDG.E.128 / LDG.E.64 loads.
;   - Exact FP32 reduction order matching the dual-GPU TP=2 AR kernels
;     (0-ULP bit-exact parity when summing dual head-half partials part0+part1).
;   - Supports single-partial mode (part1_va == 0) and B == 0 early exit.
;
;   1. k_tp1_f16_res_rmsnorm_sm70
;        Prefill (L0..L62 AR#1 & AR#2): grid=(B,1,1), block=640 (20w),
;        regs=48 (max R43), smem=0x400.
;   2. k_tp1_f16_res_rmsnorm_b8_sm70
;        Decode B<=8 (L0..L62 AR#1 & AR#2): grid=(B,1,1), block=512 (16w),
;        regs=48 (max R43), smem=0x400.
;   3. k_tp1_f32_res_rmsnorm_b8_sm70
;        Layer-63 FP32 residual + optional RMSNorm (out_f16_va != 0) +
;        optional last-token-only flag (flags & 1): grid=(B,1,1) or (1,1,1),
;        block=256 (8w), regs=64 (max R51), smem=0x400.
; ============================================================================

%ifndef F32_INV_5120
%define F32_INV_5120            0x394ccccd      ; 1.0f / 5120.0f
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6             0x358637bd      ; 1e-6f
%endif

global k_tp1_f16_res_rmsnorm_sm70
global k_tp1_f16_res_rmsnorm_b8_sm70
global k_tp1_f32_res_rmsnorm_b8_sm70

; ============================================================================
; 1. k_tp1_f16_res_rmsnorm_sm70
;    x[b,d] += f32(part0[b,d]) + f32(part1[b,d])  (part1 skipped if va == 0)
;    out_f16[b,d] = f16(x[b,d] * rsqrt(mean(x[b]^2) + 1e-6) * norm_w[d])
;
;    grid = (B, 1, 1), block = 640 (20 warps, 8 elems/thread = 5120 exact)
;    regs = 48 (max GP = R43), smem = 0x400
;
;    cbuf0 ABI:
;      c0[0x160] u64 out_f16_va   ([B, 5120] f16)
;      c0[0x168] u64 x_va         ([B, 5120] f32, updated in-place)
;      c0[0x170] u64 part0_va     ([B, 5120] f16)
;      c0[0x178] u64 part1_va     ([B, 5120] f16; 0 -> treated as 0.0f)
;      c0[0x180] u64 norm_w_va    ([5120] f32)
;      c0[0x188] u64 state_va     ([+16] = u32 B; 0 -> use B_imm)
;      c0[0x190] u32 B_imm
; ============================================================================
align 256
k_tp1_f16_res_rmsnorm_sm70:
    S_S2R               R38, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..639)
    S_S2R               R39, SR_CTAID_X, CTRL_WR(1, 1)      ; b   (0..B-1)

    S_MOV_C0            R32, 0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R33, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x170, CTRL_ALU(1)             ; part0_va (f16)
    S_MOV_C0            R35, 0x174, CTRL_ALU(1)
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)             ; part1_va (f16, nullable)
    S_MOV_C0            R37, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; state_va (nullable)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(13)
    S_LDG_E             R18, R16, 16, CTRL_WR(2, 2), PRED_P0 ; R18 = B (bar 2)
    S_NOP               CTRL_WAIT(7, 1)                     ; wait S2R + bar 2
    S_ISETP_U32_R       CMP_GE, P0, R39, R18, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; P2 = (part1_va != 0), CTA-uniform
    S_LOP3_R            R20, R36, R37, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R20, 0, CTRL_ALU(1)

    ; elem_off (R42) = b*5120 + tid*8
    S_IMAD_I            R20, R39, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R42, R38, 8, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 4, R32, CTRL_ALU(1)       ; x_ptr (f32)
    S_IMAD_WIDE_U32_I   R34, R42, 2, R34, CTRL_ALU(1)       ; part0_ptr (f16)
    S_IMAD_WIDE_U32_I   R36, R42, 2, R36, CTRL_ALU(6)       ; part1_ptr (f16)

    ; Issue pure local L1/L2-cached HBM2 loads in parallel (no SYS fence/spin)
    S_LDG_E_128         R0,  R32, 0,  CTRL_WR(2, 1)         ; X[0..3] (bar 2)
    S_LDG_E_128         R4,  R32, 16, CTRL_WR(2, 1)         ; X[4..7] (bar 2)
    S_LDG_E_128         R8,  R34, 0,  CTRL_WR(3, 1)         ; part0[0..7] f16 (bar 3)
    S_LDG_E_128         R12, R36, 0,  CTRL_WR(0, 2), PRED_P2 ; part1[0..7] f16 (bar 0)

    ; Wait part1(0) + X(2) + part0(3) = mask 13; zero R12..R15 if part1_va == 0
    S_NOP               CTRL_WAIT(13, 1)
    S_MOV_I             R12, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R13, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R14, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R15, 0, CTRL_ALU(1), PRED_NP2

    S_F16_TO_F32_H0     R16, R8,  CTRL_ALU(1)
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

    ; Exact FP32 sum: x_new = x + (part0 + part1) (0-ULP vs TP=2 AR)
    S_FADD_R            R16, R16, R24, CTRL_ALU(1), PRED_P2
    S_FADD_R            R17, R17, R25, CTRL_ALU(1), PRED_P2
    S_FADD_R            R18, R18, R26, CTRL_ALU(1), PRED_P2
    S_FADD_R            R19, R19, R27, CTRL_ALU(1), PRED_P2
    S_FADD_R            R20, R20, R28, CTRL_ALU(1), PRED_P2
    S_FADD_R            R21, R21, R29, CTRL_ALU(1), PRED_P2
    S_FADD_R            R22, R22, R30, CTRL_ALU(1), PRED_P2
    S_FADD_R            R23, R23, R31, CTRL_ALU(6), PRED_P2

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

    ; 20-Warp CTA Sum Reduction -> SMEM[0..76] (80 bytes)
    WARP_SUM_F32        R40, R16
    S_SHF_R_U32_I       R43, R38, 5, CTRL_ALU(1)            ; warp_id (0..19)
    S_LOP3_I            R17, R38, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHL_I             R43, R43, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R17, 0, CTRL_YLD(13)
    S_STS               R43, 0, R40, CTRL_RD(5, 2), PRED_P1

    S_MOV_C0            R34, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R35, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R38, 32, R34, CTRL_ALU(1)      ; w_ptr = norm_w_va + tid*32
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X STGs + STS bar 5

    S_MOV_C0            R32, 0x160, CTRL_ALU(1)             ; out_f16_va (safe after bar 5)
    S_MOV_C0            R33, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 2, R32, CTRL_ALU(1)       ; out_ptr = out_f16_va + elem_off*2

    S_LDG_E_128         R8,  R34, 0,  CTRL_WR(4, 1)
    S_LDG_E_128         R12, R34, 16, CTRL_WR(4, 1)
    S_LDS_128           R16, RZ, 0,   CTRL_WR(0, 1)         ; warps 0..3
    S_LDS_128           R20, RZ, 16,  CTRL_WR(0, 1)         ; warps 4..7
    S_LDS_128           R24, RZ, 32,  CTRL_WR(0, 1)         ; warps 8..11
    S_LDS_128           R28, RZ, 48,  CTRL_WR(0, 1)         ; warps 12..15
    S_LDS_128           R36, RZ, 64,  CTRL_WR(0, 2)         ; warps 16..19

    ; Exact 20-float binary tree reduction -> R40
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
; 2. k_tp1_f16_res_rmsnorm_b8_sm70
;    x[b,d] += f32(part0[b,d]) + f32(part1[b,d])  (part1 skipped if va == 0)
;    out_f16[b,d] = f16(x[b,d] * rsqrt(mean(x[b]^2) + 1e-6) * norm_w[d])
;
;    grid = (B, 1, 1), block = 512 (16 warps: c0/c1 all 512, c2 tid < 256)
;    regs = 48 (max GP = R43), smem = 0x400
;    Exact 0-ULP parity with k_nvlink_ar_f16_res_rmsnorm_b8_sm70.
;
;    cbuf0 ABI: identical to k_tp1_f16_res_rmsnorm_sm70 (0x160..0x194).
; ============================================================================
align 256
k_tp1_f16_res_rmsnorm_b8_sm70:
    S_S2R               R38, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..511)
    S_S2R               R39, SR_CTAID_X, CTRL_WR(1, 1)      ; b   (0..B-1)

    S_MOV_C0            R32, 0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R33, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x170, CTRL_ALU(1)             ; part0_va (f16)
    S_MOV_C0            R35, 0x174, CTRL_ALU(1)
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)             ; part1_va (f16, nullable)
    S_MOV_C0            R37, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; state_va (nullable)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R20, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R20, 0, CTRL_YLD(13)
    S_LDG_E             R18, R16, 16, CTRL_WR(2, 2), PRED_P0 ; R18 = B (bar 2)
    S_NOP               CTRL_WAIT(7, 1)                     ; wait S2R + bar 2
    S_ISETP_U32_R       CMP_GE, P0, R39, R18, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; P2 = (tid < 256) for chunk 2 (elems 4096..5119); P3 = (part1_va != 0)
    S_ISETP_U32_I       CMP_LT, P2, R38, 256, CTRL_ALU(1)
    S_LOP3_R            R20, R36, R37, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R20, 0, CTRL_ALU(1)

    ; elem_off0 (R42) = b*5120 + tid*4
    S_IMAD_I            R20, R39, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R42, R38, 4, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 4, R32, CTRL_ALU(1)       ; x_ptr (f32: +0, +8192, +16384)
    S_IMAD_WIDE_U32_I   R34, R42, 2, R34, CTRL_ALU(1)       ; part0_ptr (f16: +0, +4096, +8192)
    S_IMAD_WIDE_U32_I   R36, R42, 2, R36, CTRL_ALU(6)       ; part1_ptr (f16: +0, +4096, +8192)

    ; Issue local X & part0 loads
    S_LDG_E_128         R0,  R32, 0,     CTRL_WR(2, 1)      ; X c0 (bar 2)
    S_LDG_E_128         R4,  R32, 8192,  CTRL_WR(2, 1)      ; X c1 (bar 2)
    S_LDG_E_128         R8,  R32, 16384, CTRL_WR(2, 1), PRED_P2 ; X c2 (bar 2)
    S_LDG_E_64          R12, R34, 0,     CTRL_WR(3, 1)      ; part0 c0 (bar 3)
    S_LDG_E_64          R14, R34, 4096,  CTRL_WR(3, 1)      ; part0 c1 (bar 3)
    S_LDG_E_64          R16, R34, 8192,  CTRL_WR(3, 2), PRED_P2 ; part0 c2 (bar 3)

    ; CTA-uniform branch for optional part1 loads (pure local L1/L2 LDG.E.64)
    S_BRA               .tp1b8_no_p1, PRED_NP3, CTRL_ALU(5)
    S_LDG_E_64          R18, R36, 0,     CTRL_WR(0, 1)
    S_LDG_E_64          R20, R36, 4096,  CTRL_WR(0, 1)
    S_LDG_E_64          R22, R36, 8192,  CTRL_WR(0, 2), PRED_P2
    S_BRA               .tp1b8_p1_done, PRED_PT, CTRL_ALU(5)

.tp1b8_no_p1:
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(6)

.tp1b8_p1_done:
    ; Wait part1(0) + X(2) + part0(3) = mask 13
    ; Chunk 0: unpack part0(R12:13) + part1(R18:19) -> add to X0..3 (R0..R3)
    S_F16_TO_F32_H0     R24, R12, CTRL_WAIT(13, 1)
    S_F16_TO_F32_H1     R25, R12, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R13, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R13, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R18, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R18, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R19, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R19, CTRL_ALU(9)
    S_FADD_R            R24, R24, R28, CTRL_ALU(1), PRED_P3
    S_FADD_R            R25, R25, R29, CTRL_ALU(1), PRED_P3
    S_FADD_R            R26, R26, R30, CTRL_ALU(1), PRED_P3
    S_FADD_R            R27, R27, R31, CTRL_ALU(6), PRED_P3
    S_FADD_R            R0,  R0,  R24, CTRL_ALU(1)
    S_FADD_R            R1,  R1,  R25, CTRL_ALU(1)
    S_FADD_R            R2,  R2,  R26, CTRL_ALU(1)
    S_FADD_R            R3,  R3,  R27, CTRL_ALU(6)
    S_STG_E_128         R32, 0, R0, CTRL_RD(5, 1)

    ; Chunk 1: unpack part0(R14:15) + part1(R20:21) -> add to X4..7 (R4..R7)
    S_F16_TO_F32_H0     R24, R14, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R14, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, R15, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, R15, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R20, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R21, CTRL_ALU(9)
    S_FADD_R            R24, R24, R28, CTRL_ALU(1), PRED_P3
    S_FADD_R            R25, R25, R29, CTRL_ALU(1), PRED_P3
    S_FADD_R            R26, R26, R30, CTRL_ALU(1), PRED_P3
    S_FADD_R            R27, R27, R31, CTRL_ALU(6), PRED_P3
    S_FADD_R            R4,  R4,  R24, CTRL_ALU(1)
    S_FADD_R            R5,  R5,  R25, CTRL_ALU(1)
    S_FADD_R            R6,  R6,  R26, CTRL_ALU(1)
    S_FADD_R            R7,  R7,  R27, CTRL_ALU(6)
    S_STG_E_128         R32, 8192, R4, CTRL_RD(5, 1)

    ; Chunk 2 (predicated P2: tid < 256 -> elems 4096..5119; else zero for sum_sq)
    S_F16_TO_F32_H0     R24, R16, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R25, R16, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R26, R17, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R27, R17, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R28, R22, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R29, R22, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R30, R23, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R31, R23, CTRL_ALU(9), PRED_P2
    S_BRA               .tp1b8_c2_no_p1, PRED_NP3, CTRL_ALU(5)
    S_FADD_R            R24, R24, R28, CTRL_ALU(1), PRED_P2
    S_FADD_R            R25, R25, R29, CTRL_ALU(1), PRED_P2
    S_FADD_R            R26, R26, R30, CTRL_ALU(1), PRED_P2
    S_FADD_R            R27, R27, R31, CTRL_ALU(6), PRED_P2
.tp1b8_c2_no_p1:
    S_FADD_R            R8,  R8,  R24, CTRL_ALU(1), PRED_P2
    S_FADD_R            R9,  R9,  R25, CTRL_ALU(1), PRED_P2
    S_FADD_R            R10, R10, R26, CTRL_ALU(1), PRED_P2
    S_FADD_R            R11, R11, R27, CTRL_ALU(6), PRED_P2
    S_MOV_I             R8,  0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R9,  0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R10, 0, CTRL_ALU(1), PRED_NP2
    S_MOV_I             R11, 0, CTRL_ALU(6), PRED_NP2
    S_STG_E_128         R32, 16384, R8, CTRL_RD(5, 1), PRED_P2

    ; 2-accumulator sum_sq across 12 regs (R0..R11) -> 16-warp CTA sum in SMEM[0..60]
    S_FMUL_R            R40, R0,  R0,  CTRL_ALU(1)
    S_FMUL_R            R41, R1,  R1,  CTRL_ALU(6)
    S_FFMA_R            R40, R2,  R2,  R40, CTRL_ALU(1)
    S_FFMA_R            R41, R3,  R3,  R41, CTRL_ALU(6)
    S_FFMA_R            R40, R4,  R4,  R40, CTRL_ALU(1)
    S_FFMA_R            R41, R5,  R5,  R41, CTRL_ALU(6)
    S_FFMA_R            R40, R6,  R6,  R40, CTRL_ALU(1)
    S_FFMA_R            R41, R7,  R7,  R41, CTRL_ALU(6)
    S_FFMA_R            R40, R8,  R8,  R40, CTRL_ALU(1)
    S_FFMA_R            R41, R9,  R9,  R41, CTRL_ALU(6)
    S_FFMA_R            R40, R10, R10, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R11, R11, R41, CTRL_ALU(6)
    S_FADD_R            R40, R40, R41, CTRL_ALU(6)

    TD_WARP_SUM_F32     R40, R16
    S_SHF_R_U32_I       R43, R38, 5, CTRL_ALU(1)            ; warp_id (0..15)
    S_LOP3_I            R17, R38, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHL_I             R43, R43, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R17, 0, CTRL_YLD(13)
    S_STS               R43, 0, R40, CTRL_RD(5, 2), PRED_P1

    S_MOV_C0            R34, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R35, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R38, 16, R34, CTRL_ALU(1)      ; norm_w + tid*16
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X STGs + STS bar 5

    S_MOV_C0            R32, 0x160, CTRL_ALU(1)             ; out_f16_va (safe after bar 5)
    S_MOV_C0            R33, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R42, 2, R32, CTRL_ALU(1)       ; out_f16 + elem_off0*2

    S_LDG_E_128         R12, R34, 0,     CTRL_WR(4, 1)      ; w c0 (R12..R15)
    S_LDG_E_128         R36, R34, 8192,  CTRL_WR(4, 1)      ; w c1 (R36..R39)
    S_LDS_128           R16, RZ,  0,     CTRL_WR(0, 1)      ; warps 0..3
    S_LDS_128           R20, RZ,  16,    CTRL_WR(0, 1)      ; warps 4..7
    S_LDS_128           R24, RZ,  32,    CTRL_WR(0, 1)      ; warps 8..11
    S_LDS_128           R28, RZ,  48,    CTRL_WR(0, 2)      ; warps 12..15

    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_ALU(1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(1)
    S_FADD_R            R24, R24, R25, CTRL_ALU(1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(1)
    S_FADD_R            R28, R28, R29, CTRL_ALU(1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(1)
    S_FADD_R            R24, R24, R26, CTRL_ALU(1)
    S_FADD_R            R28, R28, R30, CTRL_ALU(6)
    S_FADD_R            R16, R16, R20, CTRL_ALU(1)
    S_FADD_R            R24, R24, R28, CTRL_ALU(6)
    S_FADD_R            R40, R16, R24, CTRL_ALU(6)
    S_FMUL_I            R40, R40, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R40, R40, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R40, R40, CTRL_WR(0, 4)   ; rms_scale (bar 0)

    S_FMUL_R            R0,  R0,  R40, CTRL_WAIT(17, 1)     ; wait bar 0 + bar 4
    S_FMUL_R            R1,  R1,  R40, CTRL_ALU(1)
    S_FMUL_R            R2,  R2,  R40, CTRL_ALU(1)
    S_FMUL_R            R3,  R3,  R40, CTRL_ALU(1)
    S_FMUL_R            R4,  R4,  R40, CTRL_ALU(1)
    S_FMUL_R            R5,  R5,  R40, CTRL_ALU(1)
    S_FMUL_R            R6,  R6,  R40, CTRL_ALU(1)
    S_FMUL_R            R7,  R7,  R40, CTRL_ALU(1)
    S_LDG_E_128         R16, R34, 16384, CTRL_WR(4, 6), PRED_P2 ; w c2 (bar 4)

    S_FMUL_R            R0,  R0,  R12, CTRL_ALU(1)
    S_FMUL_R            R1,  R1,  R13, CTRL_ALU(1)
    S_FMUL_R            R2,  R2,  R14, CTRL_ALU(1)
    S_FMUL_R            R3,  R3,  R15, CTRL_ALU(1)
    S_FMUL_R            R4,  R4,  R36, CTRL_ALU(1)
    S_FMUL_R            R5,  R5,  R37, CTRL_ALU(1)
    S_FMUL_R            R6,  R6,  R38, CTRL_ALU(1)
    S_FMUL_R            R7,  R7,  R39, CTRL_ALU(6)
    TD_PACK4_F16        R0, R1, R2, R3, R20, R21
    S_STG_E_64          R32, 0,    R20, CTRL_RD(5, 1)
    TD_PACK4_F16        R4, R5, R6, R7, R22, R23
    S_STG_E_64          R32, 4096, R22, CTRL_RD(5, 1)

    S_FMUL_R            R8,  R8,  R40, CTRL_WAIT(16, 1), PRED_P2
    S_FMUL_R            R9,  R9,  R40, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R10, R10, R40, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R11, R11, R40, CTRL_ALU(6), PRED_P2
    S_FMUL_R            R8,  R8,  R16, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R9,  R9,  R17, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R10, R10, R18, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R11, R11, R19, CTRL_ALU(6), PRED_P2
    TD_PACK4_F16        R8, R9, R10, R11, R24, R25
    S_STG_E_64          R32, 8192, R24, CTRL_RD(5, 2), PRED_P2

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3. k_tp1_f32_res_rmsnorm_b8_sm70
;    Layer-63 FP32 local residual-add + optional RMSNorm(5120, eps=1e-6) -> FP16.
;    Exact 0-ULP parity with k_nvlink_ar_f32_res_rmsnorm_b8_sm70.
;
;    grid = (B, 1, 1) [or (1, 1, 1) when flags & 1], block = 256 (8 warps)
;    regs = 64 (max GP = R51), smem = 0x400
;
;    cbuf0 ABI:
;      c0[0x160] u64 out_f16_va   ([B, 5120] f16; 0 -> residual update only)
;      c0[0x168] u64 x_va         ([B, 5120] f32, updated in-place)
;      c0[0x170] u64 part0_va     ([B, 5120] f32)
;      c0[0x178] u64 part1_va     ([B, 5120] f32; 0 -> single-partial x += part0)
;      c0[0x180] u64 norm_w_va    ([5120] f32; unused if out_f16_va == 0)
;      c0[0x188] u64 state_va     ([+16] = u32 B; 0 -> use B_imm)
;      c0[0x190] u32 flags        (bit 0 = last_only: update token B - 1 only)
;      c0[0x194] u32 B_imm
; ============================================================================
align 256
k_tp1_f32_res_rmsnorm_b8_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid  (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; b    (0..B-1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)       ; lane (0..31)

    S_MOV_C0            R46, 0x188, CTRL_ALU(1)             ; state_va (nullable)
    S_MOV_C0            R47, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R48, 0x194, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R51, R46, R47, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R51, 0, CTRL_YLD(13)
    S_LDG_E             R48, R46, 16, CTRL_WR(3, 2), PRED_P0 ; R48 = B (bar 3)

    S_ISETP_U32_R       CMP_GE, P0, R1, R48, CTRL_WAIT_YLD(15, 13) ; wait S2R + bar 3
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Optional last_only (c0[0x190] & 1): CTA 0 processes token B - 1; others exit
    S_MOV_C0            R50, 0x190, CTRL_ALU(6)
    S_LOP3_I            R50, R50, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R50, 0, CTRL_YLD(13)
    S_BRA               .tp1f32_b_ok, PRED_NP3, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IADD3_I           R1, R48, -1, RZ, CTRL_ALU(6)

.tp1f32_b_ok:
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f16_va (nullable)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; part0_va (f32)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)             ; part1_va (f32, nullable)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)

    ; Save CTA-uniform predicates BEFORE offsetting pointers:
    ;   P5 = (out_f16_va != 0), P2 = (part1_va != 0)
    S_LOP3_R            R50, R4,  R5,  LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R51, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R50, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R51, 0, CTRL_ALU(1)

    ; elem_off0 (R14) = b*5120 + tid*4
    S_IMAD_I            R14, R1, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R0, 4, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 2, R4,  CTRL_ALU(1)       ; out_ptr   (stride 2048B)
    S_IMAD_WIDE_U32_I   R6,  R14, 4, R6,  CTRL_ALU(1)       ; x_ptr     (stride 4096B)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(1)       ; part0_ptr (stride 4096B)
    S_IMAD_WIDE_U32_I   R12, R14, 4, R12, CTRL_ALU(1)       ; part1_ptr (stride 4096B)
    S_IMAD_WIDE_U32_I   R8,  R0,  16, R8, CTRL_ALU(6)       ; w_ptr     (stride 4096B)

    ; Prefetch all 5 local X chunks (bar 2) + part0[0] (bar 3) + part1[0] (bar 1)
    ; + part0[1]/part1[1] (bar 4)
    S_LDG_E_128         R16, R6,  0,     CTRL_WR(2, 1)
    S_LDG_E_128         R20, R6,  4096,  CTRL_WR(2, 1)
    S_LDG_E_128         R24, R6,  8192,  CTRL_WR(2, 1)
    S_LDG_E_128         R28, R6,  12288, CTRL_WR(2, 1)
    S_LDG_E_128         R32, R6,  16384, CTRL_WR(2, 1)
    S_LDG_E_128         R36, R10, 0,     CTRL_WR(3, 1)
    S_LDG_E_128         R40, R12, 0,     CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128         R44, R10, 4096,  CTRL_WR(4, 1)
    S_LDG_E_128         R48, R12, 4096,  CTRL_WR(4, 2), PRED_P2

    ; Chunk 0: wait bar 1(2) + bar 2(4) + bar 3(8) = mask 14
    S_NOP               CTRL_WAIT(14, 1)
    S_FADD_R            R36, R36, R40, CTRL_ALU(1), PRED_P2
    S_FADD_R            R37, R37, R41, CTRL_ALU(1), PRED_P2
    S_FADD_R            R38, R38, R42, CTRL_ALU(1), PRED_P2
    S_FADD_R            R39, R39, R43, CTRL_ALU(6), PRED_P2
    S_FADD_R            R16, R16, R36, CTRL_ALU(1)
    S_FADD_R            R17, R17, R37, CTRL_ALU(1)
    S_FADD_R            R18, R18, R38, CTRL_ALU(1)
    S_FADD_R            R19, R19, R39, CTRL_ALU(6)
    S_STG_E_128         R6,  0,   R16, CTRL_RD(5, 1)

    ; Prefetch chunk 2 (bar 3 is drained)
    S_LDG_E_128         R36, R10, 8192, CTRL_WR(3, 1)
    S_LDG_E_128         R40, R12, 8192, CTRL_WR(3, 2), PRED_P2

    ; Chunk 1: wait bar 4 (mask 16)
    S_NOP               CTRL_WAIT(16, 1)
    S_FADD_R            R44, R44, R48, CTRL_ALU(1), PRED_P2
    S_FADD_R            R45, R45, R49, CTRL_ALU(1), PRED_P2
    S_FADD_R            R46, R46, R50, CTRL_ALU(1), PRED_P2
    S_FADD_R            R47, R47, R51, CTRL_ALU(6), PRED_P2
    S_FADD_R            R20, R20, R44, CTRL_ALU(1)
    S_FADD_R            R21, R21, R45, CTRL_ALU(1)
    S_FADD_R            R22, R22, R46, CTRL_ALU(1)
    S_FADD_R            R23, R23, R47, CTRL_ALU(6)
    S_STG_E_128         R6,  4096, R20, CTRL_RD(5, 1)

    ; Prefetch chunk 3 (bar 4 is drained)
    S_LDG_E_128         R44, R10, 12288, CTRL_WR(4, 1)
    S_LDG_E_128         R48, R12, 12288, CTRL_WR(4, 2), PRED_P2

    ; Chunk 2: wait bar 3 (mask 8)
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R36, R36, R40, CTRL_ALU(1), PRED_P2
    S_FADD_R            R37, R37, R41, CTRL_ALU(1), PRED_P2
    S_FADD_R            R38, R38, R42, CTRL_ALU(1), PRED_P2
    S_FADD_R            R39, R39, R43, CTRL_ALU(6), PRED_P2
    S_FADD_R            R24, R24, R36, CTRL_ALU(1)
    S_FADD_R            R25, R25, R37, CTRL_ALU(1)
    S_FADD_R            R26, R26, R38, CTRL_ALU(1)
    S_FADD_R            R27, R27, R39, CTRL_ALU(6)
    S_STG_E_128         R6,  8192, R24, CTRL_RD(5, 1)

    ; Prefetch chunk 4 (bar 3 is drained)
    S_LDG_E_128         R36, R10, 16384, CTRL_WR(3, 1)
    S_LDG_E_128         R40, R12, 16384, CTRL_WR(3, 2), PRED_P2

    ; Chunk 3: wait bar 4 (mask 16)
    S_NOP               CTRL_WAIT(16, 1)
    S_FADD_R            R44, R44, R48, CTRL_ALU(1), PRED_P2
    S_FADD_R            R45, R45, R49, CTRL_ALU(1), PRED_P2
    S_FADD_R            R46, R46, R50, CTRL_ALU(1), PRED_P2
    S_FADD_R            R47, R47, R51, CTRL_ALU(6), PRED_P2
    S_FADD_R            R28, R28, R44, CTRL_ALU(1)
    S_FADD_R            R29, R29, R45, CTRL_ALU(1)
    S_FADD_R            R30, R30, R46, CTRL_ALU(1)
    S_FADD_R            R31, R31, R47, CTRL_ALU(6)
    S_STG_E_128         R6,  12288, R28, CTRL_RD(5, 1)

    ; Chunk 4: wait bar 3 (mask 8)
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_R            R36, R36, R40, CTRL_ALU(1), PRED_P2
    S_FADD_R            R37, R37, R41, CTRL_ALU(1), PRED_P2
    S_FADD_R            R38, R38, R42, CTRL_ALU(1), PRED_P2
    S_FADD_R            R39, R39, R43, CTRL_ALU(6), PRED_P2
    S_FADD_R            R32, R32, R36, CTRL_ALU(1)
    S_FADD_R            R33, R33, R37, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(1)
    S_FADD_R            R35, R35, R39, CTRL_ALU(6)
    S_STG_E_128         R6,  16384, R32, CTRL_RD(5, 2)

    ; If out_f16_va == 0, drain all 5 X STGs (bar 5) and exit cleanly
    S_BRA               .tp1f32_norm, PRED_P5, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

.tp1f32_norm:
    ; Bit-exact RMSNorm(5120, eps=1e-6) matching k_nvlink_ar_f32_res_rmsnorm_b8_sm70
    S_FMUL_R            R15, R16, R16, CTRL_ALU(6)
    S_FFMA_R            R15, R17, R17, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R18, R18, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R19, R19, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R20, R20, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R21, R21, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R22, R22, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R23, R23, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R24, R24, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R25, R25, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R26, R26, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R27, R27, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R28, R28, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R29, R29, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R30, R30, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R31, R31, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R32, R32, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R33, R33, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R34, R34, R15, CTRL_ALU(6)
    S_FFMA_R            R15, R35, R35, R15, CTRL_ALU(6)

    WARP_SUM_F32        R15, R36
    S_SHF_R_U32_I       R37, R0, 5, CTRL_ALU(6)             ; warp_id (0..7)
    S_SHL_I             R37, R37, 2, CTRL_ALU(6)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R2, 0, CTRL_YLD(13)
    S_STS               R37, 0, R15, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; drains all 5 X STGs + STS (bar 5)

    S_LDS_128           R36, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_128           R40, RZ, 16, CTRL_WR(0, 4)
    S_FADD_R            R36, R36, R37, CTRL_WAIT(1, 1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(1)
    S_FADD_R            R40, R40, R41, CTRL_ALU(1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(6)
    S_FADD_R            R36, R36, R38, CTRL_ALU(1)
    S_FADD_R            R40, R40, R42, CTRL_ALU(6)
    S_FADD_R            R15, R36, R40, CTRL_ALU(6)
    S_FMUL_I            R15, R15, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R15, R15, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R15, R15, CTRL_WR(4, 4)   ; rms_scale (bar 4)

    %assign _tp1_ck 0
    %rep 5
        %assign _tp1_xr (16 + 4*_tp1_ck)
        %assign _tp1_woff (_tp1_ck * 4096)
        S_LDG_E_128     R36, R8, _tp1_woff, CTRL_WR(0, 2)
        %if _tp1_ck == 0
            S_FMUL_R    (_tp1_xr+0), (_tp1_xr+0), R15, CTRL_WAIT(16, 1) ; wait rms bar 4
        %else
            S_FMUL_R    (_tp1_xr+0), (_tp1_xr+0), R15, CTRL_WAIT(32, 1) ; wait prev STG bar 5
        %endif
        S_FMUL_R        (_tp1_xr+1), (_tp1_xr+1), R15, CTRL_ALU(1)
        S_FMUL_R        (_tp1_xr+2), (_tp1_xr+2), R15, CTRL_ALU(1)
        S_FMUL_R        (_tp1_xr+3), (_tp1_xr+3), R15, CTRL_ALU(6)
        S_FMUL_R        (_tp1_xr+0), (_tp1_xr+0), R36, CTRL_WAIT(1, 1)
        S_FMUL_R        (_tp1_xr+1), (_tp1_xr+1), R37, CTRL_ALU(1)
        S_FMUL_R        (_tp1_xr+2), (_tp1_xr+2), R38, CTRL_ALU(1)
        S_FMUL_R        (_tp1_xr+3), (_tp1_xr+3), R39, CTRL_ALU(6)
        DQ_PACK4_F16    (_tp1_xr+0), (_tp1_xr+1), (_tp1_xr+2), (_tp1_xr+3), R40, R41
        S_STG_E_64      R4, (_tp1_ck * 2048), R40, CTRL_RD(5, 2)
        %assign _tp1_ck (_tp1_ck + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
