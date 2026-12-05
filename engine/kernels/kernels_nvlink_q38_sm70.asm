global k_nvlink_barrier_only
global k_nvlink_allreduce_batch_add
align 256
k_nvlink_barrier_only:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)

    S_LDG_E             R8, R6, 0, CTRL_WR(0, 4)
    S_IADD3_I           R8, R8, 1, RZ, CTRL_WAIT(1, 6)
    S_STG_E             R6, 0, R8, CTRL_RD(1, 2)
    S_MEMBAR_ALL_SYS    CTRL_WAIT(2, 6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R2, R8, CTRL_ALU(6)
.bo_spin:
    S_LDG_E_STRONG_SYS  R9, R4, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R9, R8, CTRL_WAIT_YLD(1, 13)
    S_BRA               .bo_spin, PRED_P1, CTRL_ALU(5)
    S_CCTL_IVALL        CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
align 256
k_nvlink_allreduce_batch_add:
    S_CCTL_IVALL        CTRL_ALU(6)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)
    S_MOV_C0            R29, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(6)         ; dim

    S_LDG_E             R28, R28, 16, CTRL_WR(3, 4)     ; batch_B
    S_IMAD_I            R9, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R9, R9, 2, CTRL_ALU(6)          ; i = (cta*256 + tid)*4
    S_IMAD_R            R8, R28, R8, RZ, CTRL_WAIT(8, 6); total = B * dim

.arb_lp:
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_BRA               .arb_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R10, R9, 4, R2, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R9, 4, R6, CTRL_ALU(6)

    S_LDG_E_128         R16, R10, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R12, 0, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_SYS R24, R14, 0, CTRL_WR(2, 4)

    S_FADD_R            R20, R20, R24, CTRL_WAIT(6, 1)
    S_FADD_R            R21, R21, R25, CTRL_ALU(1)
    S_FADD_R            R22, R22, R26, CTRL_ALU(1)
    S_FADD_R            R23, R23, R27, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    S_STG_E_128         R10, 0, R16, CTRL_RD(5, 2)
    S_IADD3_I           R9, R9, 65536, RZ, CTRL_ALU(6)
    S_BRA               .arb_lp, PRED_PT, CTRL_ALU(5)

.arb_done:
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 6. k_nvlink_allreduce_rmsnorm_q8_1 (1-CTA Fused NVLink AllReduce + RMSNorm + Q8_1)
;    grid = (1, 1, 1), block = 1024, regs = 40, shmem = 0x4400 (supports dim <= 4096)
;    c0[0x160] u64 x_va
;    c0[0x168] u64 self_part_va
;    c0[0x170] u64 peer_part_va

; ============================================================================
; Experiment Q7a: k_nvlink_ar_res_rmsnorm_f16_q38
;   1-Pass 512-CTA Fused TP=2 NVLink AllReduce + Residual + RMSNorm -> FP16
;   grid = (B, 1, 1), block = 256, regs = 64 (max R60 <= R61), smem = 0x400
;   Bit-exact FP32 addition order: x_new = x + (self_part + peer_part)
;   c0[0x160] u64 out_f16_va   ([B, 5120] f16)
;   c0[0x168] u64 x_va         ([B, 5120] f32, updated in-place!)
;   c0[0x170] u64 self_part_va ([B, 5120] f32)
;   c0[0x178] u64 peer_part_va ([B, 5120] f32, remote GPU via NVLink 2.0)
;   c0[0x180] u64 norm_w_va    ([5120] f32)
;   c0[0x188] u64 state_va     ([+16] = B)
; ============================================================================
global k_nvlink_ar_res_rmsnorm_f16_q38
align 256
k_nvlink_ar_res_rmsnorm_f16_q38:
    S_S2R               R48, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R49, SR_CTAID_X, CTRL_WR(1, 1)      ; b (0..B-1)
    S_S2R               R50, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R52, 0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R53, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x170, CTRL_ALU(1)             ; self_part_va
    S_MOV_C0            R55, 0x174, CTRL_ALU(1)
    S_MOV_C0            R56, 0x178, CTRL_ALU(1)             ; peer_part_va
    S_MOV_C0            R57, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R59, 0x18c, CTRL_ALU(6)

    S_LDG_E             R60, R58, 16, CTRL_WR(3, 2)         ; B (bar 3, >=2c before wait!)
    S_NOP               CTRL_WAIT(15, 1)                    ; wait tid+b+lane+B!
    S_ISETP_U32_R       CMP_GE, P0, R49, R60, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; elem_off (R58) = b*5120 + tid*4
    S_IMAD_I            R59, R49, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R58, R48, 4, R59, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R58, 4, R52, CTRL_ALU(1)       ; x_ptr
    S_IMAD_WIDE_U32_I   R54, R58, 4, R54, CTRL_ALU(1)       ; self_ptr
    S_IMAD_WIDE_U32_I   R56, R58, 4, R56, CTRL_ALU(6)       ; peer_ptr

    ; Issue ALL 5 peer_part LDG.E.128_STRONG_SYS upfront (maximum NVLink 2.0 MLP!)
    S_LDG_E_128_STRONG_SYS R20, R56, 0,     CTRL_WR(0, 1)
    S_LDG_E_128_STRONG_SYS R24, R56, 4096,  CTRL_WR(0, 1)
    S_LDG_E_128_STRONG_SYS R28, R56, 8192,  CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_SYS R32, R56, 12288, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_SYS R36, R56, 16384, CTRL_WR(1, 1)

    ; Issue ALL 5 X LDG.E.128 (bar 2)
    S_LDG_E_128         R0,  R52, 0,     CTRL_WR(2, 1)
    S_LDG_E_128         R4,  R52, 4096,  CTRL_WR(2, 1)
    S_LDG_E_128         R8,  R52, 8192,  CTRL_WR(2, 1)
    S_LDG_E_128         R12, R52, 12288, CTRL_WR(2, 1)
    S_LDG_E_128         R16, R52, 16384, CTRL_WR(2, 1)

    ; Issue first 2 self_part chunks (ping bar 3, pong bar 4)
    S_LDG_E_128         R40, R54, 0,     CTRL_WR(3, 1)
    S_LDG_E_128         R44, R54, 4096,  CTRL_WR(4, 2)

    ; ---- Chunk 0: wait peer01(bar 0) + X(bar 2) + self0(bar 3) = mask 13 ----
    S_FADD_R            R40, R40, R20, CTRL_WAIT(13, 1)
    S_FADD_R            R41, R41, R21, CTRL_ALU(1)
    S_FADD_R            R42, R42, R22, CTRL_ALU(1)
    S_FADD_R            R43, R43, R23, CTRL_ALU(6)
    S_FADD_R            R0,  R0,  R40, CTRL_ALU(1)
    S_FADD_R            R1,  R1,  R41, CTRL_ALU(1)
    S_FADD_R            R2,  R2,  R42, CTRL_ALU(1)
    S_FADD_R            R3,  R3,  R43, CTRL_ALU(6)
    S_STG_E_128         R52, 0, R0, CTRL_RD(5, 1)
    S_LDG_E_128         R40, R54, 8192, CTRL_WR(3, 1)       ; self2 -> ping (bar 3)
    S_FMUL_R            R51, R0,  R0,  CTRL_ALU(6)
    S_FFMA_R            R51, R1,  R1,  R51, CTRL_ALU(6)
    S_FFMA_R            R51, R2,  R2,  R51, CTRL_ALU(6)
    S_FFMA_R            R51, R3,  R3,  R51, CTRL_ALU(6)

    ; ---- Chunk 1: wait self1(bar 4) = mask 16 ----
    S_FADD_R            R44, R44, R24, CTRL_WAIT(16, 1)
    S_FADD_R            R45, R45, R25, CTRL_ALU(1)
    S_FADD_R            R46, R46, R26, CTRL_ALU(1)
    S_FADD_R            R47, R47, R27, CTRL_ALU(6)
    S_FADD_R            R4,  R4,  R44, CTRL_ALU(1)
    S_FADD_R            R5,  R5,  R45, CTRL_ALU(1)
    S_FADD_R            R6,  R6,  R46, CTRL_ALU(1)
    S_FADD_R            R7,  R7,  R47, CTRL_ALU(6)
    S_STG_E_128         R52, 4096, R4, CTRL_RD(5, 1)
    S_LDG_E_128         R44, R54, 12288, CTRL_WR(4, 1)      ; self3 -> pong (bar 4)
    S_FFMA_R            R51, R4,  R4,  R51, CTRL_ALU(6)
    S_FFMA_R            R51, R5,  R5,  R51, CTRL_ALU(6)
    S_FFMA_R            R51, R6,  R6,  R51, CTRL_ALU(6)
    S_FFMA_R            R51, R7,  R7,  R51, CTRL_ALU(6)

    ; ---- Chunk 2: wait peer234(bar 1) + self2(bar 3) = mask 10 ----
    S_FADD_R            R40, R40, R28, CTRL_WAIT(10, 1)
    S_FADD_R            R41, R41, R29, CTRL_ALU(1)
    S_FADD_R            R42, R42, R30, CTRL_ALU(1)
    S_FADD_R            R43, R43, R31, CTRL_ALU(6)
    S_FADD_R            R8,  R8,  R40, CTRL_ALU(1)
    S_FADD_R            R9,  R9,  R41, CTRL_ALU(1)
    S_FADD_R            R10, R10, R42, CTRL_ALU(1)
    S_FADD_R            R11, R11, R43, CTRL_ALU(6)
    S_STG_E_128         R52, 8192, R8, CTRL_RD(5, 1)
    S_LDG_E_128         R40, R54, 16384, CTRL_WR(3, 1)      ; self4 -> ping (bar 3)
    S_FFMA_R            R51, R8,  R8,  R51, CTRL_ALU(6)
    S_FFMA_R            R51, R9,  R9,  R51, CTRL_ALU(6)
    S_FFMA_R            R51, R10, R10, R51, CTRL_ALU(6)
    S_FFMA_R            R51, R11, R11, R51, CTRL_ALU(6)

    ; ---- Chunk 3: wait self3(bar 4) = mask 16 ----
    S_FADD_R            R44, R44, R32, CTRL_WAIT(16, 1)
    S_FADD_R            R45, R45, R33, CTRL_ALU(1)
    S_FADD_R            R46, R46, R34, CTRL_ALU(1)
    S_FADD_R            R47, R47, R35, CTRL_ALU(6)
    S_FADD_R            R12, R12, R44, CTRL_ALU(1)
    S_FADD_R            R13, R13, R45, CTRL_ALU(1)
    S_FADD_R            R14, R14, R46, CTRL_ALU(1)
    S_FADD_R            R15, R15, R47, CTRL_ALU(6)
    S_STG_E_128         R52, 12288, R12, CTRL_RD(5, 1)
    S_FFMA_R            R51, R12, R12, R51, CTRL_ALU(6)
    S_FFMA_R            R51, R13, R13, R51, CTRL_ALU(6)
    S_FFMA_R            R51, R14, R14, R51, CTRL_ALU(6)
    S_FFMA_R            R51, R15, R15, R51, CTRL_ALU(6)

    ; ---- Chunk 4: wait self4(bar 3) = mask 8 ----
    S_FADD_R            R40, R40, R36, CTRL_WAIT(8, 1)
    S_FADD_R            R41, R41, R37, CTRL_ALU(1)
    S_FADD_R            R42, R42, R38, CTRL_ALU(1)
    S_FADD_R            R43, R43, R39, CTRL_ALU(6)
    S_FADD_R            R16, R16, R40, CTRL_ALU(1)
    S_FADD_R            R17, R17, R41, CTRL_ALU(1)
    S_FADD_R            R18, R18, R42, CTRL_ALU(1)
    S_FADD_R            R19, R19, R43, CTRL_ALU(6)
    S_STG_E_128         R52, 16384, R16, CTRL_RD(5, 1)
    S_FFMA_R            R51, R16, R16, R51, CTRL_ALU(6)
    S_FFMA_R            R51, R17, R17, R51, CTRL_ALU(6)
    S_FFMA_R            R51, R18, R18, R51, CTRL_ALU(6)
    S_FFMA_R            R51, R19, R19, R51, CTRL_ALU(6)

    ; ---- Warp + CTA Sum Reduction ----
    WARP_SUM_F32        R51, R40
    S_SHF_R_U32_I       R41, R48, 5, CTRL_ALU(6)            ; warp_id (0..7)
    S_SHL_I             R41, R41, 2, CTRL_ALU(6)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R50, 0, CTRL_YLD(13)
    S_STS               R41, 0, R51, CTRL_RD(5, 2), PRED_P1
    ; Preload w_ptr (R54:R55) & out_ptr (R56:R57) right before BAR.SYNC!
    S_MOV_C0            R54, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R55, 0x184, CTRL_ALU(1)
    S_MOV_C0            R56, 0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R57, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R48, 16, R54, CTRL_ALU(1)      ; w_ptr = norm_w_va + tid*16
    S_IMAD_WIDE_U32_I   R56, R58, 2,  R56, CTRL_ALU(6)      ; out_ptr = out_f16_va + elem_off*2
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X STGs + STS bar 5!

    ; Load all 5 norm_w chunks (100% L2 hit!) in parallel with SMEM warp sum reduction!
    S_LDG_E_128         R20, R54, 0,     CTRL_WR(1, 1)
    S_LDG_E_128         R24, R54, 4096,  CTRL_WR(1, 1)
    S_LDG_E_128         R28, R54, 8192,  CTRL_WR(1, 1)
    S_LDG_E_128         R32, R54, 12288, CTRL_WR(1, 1)
    S_LDG_E_128         R36, R54, 16384, CTRL_WR(1, 1)

    S_LDS_128           R40, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_128           R44, RZ, 16, CTRL_WR(0, 4)
    S_FADD_R            R40, R40, R41, CTRL_WAIT(1, 1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(1)
    S_FADD_R            R44, R44, R45, CTRL_ALU(1)
    S_FADD_R            R46, R46, R47, CTRL_ALU(6)
    S_FADD_R            R40, R40, R42, CTRL_ALU(1)
    S_FADD_R            R44, R44, R46, CTRL_ALU(6)
    S_FADD_R            R51, R40, R44, CTRL_ALU(6)
    S_FMUL_I            R51, R51, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R51, R51, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R51, R51, CTRL_WR(4, 4)   ; rms_scale (bar 4)

    ; ---- Pass 2: Scale x[0..19] * rms_scale * w[0..19] (NO X re-read!) -> FP16 STG.E.64 ----
    ; Wait BOTH w (bar 1 = 2) AND rms_scale (bar 4 = 16) -> mask 18 before DQ_PACK4_F16!
    S_NOP               CTRL_WAIT(18, 1)
    %assign _j 0
    %rep 20
        S_FMUL_R        _j, _j, R51, CTRL_ALU(1)
        %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep 20
        S_FMUL_R        _j, _j, (_j + 20), CTRL_ALU(1)
        %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)

    ; Pack & store 5 chunks (alternating R40:R41 and R42:R43 so STG bar 5 never stalls!)
    DQ_PACK4_F16        R0,  R1,  R2,  R3,  R40, R41
    S_STG_E_64          R56, 0,    R40, CTRL_RD(5, 2)
    DQ_PACK4_F16        R4,  R5,  R6,  R7,  R42, R43
    S_STG_E_64          R56, 2048, R42, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    DQ_PACK4_F16        R8,  R9,  R10, R11, R40, R41
    S_STG_E_64          R56, 4096, R40, CTRL_RD(5, 2)
    DQ_PACK4_F16        R12, R13, R14, R15, R42, R43
    S_STG_E_64          R56, 6144, R42, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    DQ_PACK4_F16        R16, R17, R18, R19, R40, R41
    S_STG_E_64          R56, 8192, R40, CTRL_RD(5, 2)

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; Experiment Q7b: k_nvlink_ar_f16_res_rmsnorm_f16_q38
;   1-Pass 512-CTA Fused TP=2 NVLink FP16-Partial AllReduce + FP32 Residual + RMSNorm -> FP16
;   Halves NVLink 2.0 wire traffic (1.34 GB -> 0.67 GB, 100% 128-bit LDG.E.128_STRONG_SYS!)
;   grid = (B, 1, 1), block = 128 (4 warps), regs = 128 (max R93, 4 CTAs/SM), smem = 0x400
;   Each thread handles 40 elements = 5 chunks of 8 elements (stride 2048B f16 / 4096B f32).
;   c0[0x160] u64 out_f16_va   ([B, 5120] f16)
;   c0[0x168] u64 x_va         ([B, 5120] f32, updated in-place!)
;   c0[0x170] u64 self_part_va ([B, 5120] f16)
;   c0[0x178] u64 peer_part_va ([B, 5120] f16, remote GPU via NVLink 2.0)
;   c0[0x180] u64 norm_w_va    ([5120] f32)
;   c0[0x188] u64 state_va     ([+16] = B)
; ============================================================================
%macro AR16_CHUNK 7
    ; args: ck(0..4), x_base, peer_base, self_base, wait_mask, next_self_base(or -1), next_self_bar(or -1)
    ; Unpack self (4 u32 -> 8 f32 in R68..R75) + peer (4 u32 -> 8 f32 in R76..R83)
    ; Notice: 16x HADD2.F32 at st=1 (last st=9) guarantees >= 10c gap for EVERY register!
    S_F16_TO_F32_H0     R68, (%4+0), CTRL_WAIT(%5, 1)
    S_F16_TO_F32_H1     R69, (%4+0), CTRL_ALU(1)
    S_F16_TO_F32_H0     R70, (%4+1), CTRL_ALU(1)
    S_F16_TO_F32_H1     R71, (%4+1), CTRL_ALU(1)
    S_F16_TO_F32_H0     R72, (%4+2), CTRL_ALU(1)
    S_F16_TO_F32_H1     R73, (%4+2), CTRL_ALU(1)
    S_F16_TO_F32_H0     R74, (%4+3), CTRL_ALU(1)
    S_F16_TO_F32_H1     R75, (%4+3), CTRL_ALU(1)
    S_F16_TO_F32_H0     R76, (%3+0), CTRL_ALU(1)
    S_F16_TO_F32_H1     R77, (%3+0), CTRL_ALU(1)
    S_F16_TO_F32_H0     R78, (%3+1), CTRL_ALU(1)
    S_F16_TO_F32_H1     R79, (%3+1), CTRL_ALU(1)
    S_F16_TO_F32_H0     R80, (%3+2), CTRL_ALU(1)
    S_F16_TO_F32_H1     R81, (%3+2), CTRL_ALU(1)
    S_F16_TO_F32_H0     R82, (%3+3), CTRL_ALU(1)
    S_F16_TO_F32_H1     R83, (%3+3), CTRL_ALU(9)

%if %6 >= 0
    ; Prefetch self chunk (ck+2) into now-dead self_base!
    S_LDG_E_128         %6, R90, ((%1 + 2) * 2048), CTRL_WR(%7, 1)
%endif

    ; Exact FP32 sum: (self + peer) + x
    S_FADD_R            R68, R68, R76, CTRL_ALU(1)
    S_FADD_R            R69, R69, R77, CTRL_ALU(1)
    S_FADD_R            R70, R70, R78, CTRL_ALU(1)
    S_FADD_R            R71, R71, R79, CTRL_ALU(1)
    S_FADD_R            R72, R72, R80, CTRL_ALU(1)
    S_FADD_R            R73, R73, R81, CTRL_ALU(1)
    S_FADD_R            R74, R74, R82, CTRL_ALU(1)
    S_FADD_R            R75, R75, R83, CTRL_ALU(6)

    S_FADD_R            (%2+0), (%2+0), R68, CTRL_ALU(1)
    S_FADD_R            (%2+1), (%2+1), R69, CTRL_ALU(1)
    S_FADD_R            (%2+2), (%2+2), R70, CTRL_ALU(1)
    S_FADD_R            (%2+3), (%2+3), R71, CTRL_ALU(1)
    S_FADD_R            (%2+4), (%2+4), R72, CTRL_ALU(1)
    S_FADD_R            (%2+5), (%2+5), R73, CTRL_ALU(1)
    S_FADD_R            (%2+6), (%2+6), R74, CTRL_ALU(1)
    S_FADD_R            (%2+7), (%2+7), R75, CTRL_ALU(6)

    S_STG_E_128         R88, (%1 * 4096 + 0),  (%2+0), CTRL_RD(5, 1)
    S_STG_E_128         R88, (%1 * 4096 + 16), (%2+4), CTRL_RD(5, 1)

%if %1 == 0
    S_FMUL_R            R87, (%2+0), (%2+0), CTRL_ALU(6)
%else
    S_FFMA_R            R87, (%2+0), (%2+0), R87, CTRL_ALU(6)
%endif
    S_FFMA_R            R87, (%2+1), (%2+1), R87, CTRL_ALU(6)
    S_FFMA_R            R87, (%2+2), (%2+2), R87, CTRL_ALU(6)
    S_FFMA_R            R87, (%2+3), (%2+3), R87, CTRL_ALU(6)
    S_FFMA_R            R87, (%2+4), (%2+4), R87, CTRL_ALU(6)
    S_FFMA_R            R87, (%2+5), (%2+5), R87, CTRL_ALU(6)
    S_FFMA_R            R87, (%2+6), (%2+6), R87, CTRL_ALU(6)
    S_FFMA_R            R87, (%2+7), (%2+7), R87, CTRL_ALU(6)
%endmacro

global k_nvlink_ar_f16_res_rmsnorm_f16_q38
align 256
k_nvlink_ar_f16_res_rmsnorm_f16_q38:
    S_S2R               R84, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R85, SR_CTAID_X, CTRL_WR(1, 1)      ; b (0..B-1)
    S_S2R               R86, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R88, 0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R89, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R90, 0x170, CTRL_ALU(1)             ; self_part_va (f16)
    S_MOV_C0            R91, 0x174, CTRL_ALU(1)
    S_MOV_C0            R92, 0x178, CTRL_ALU(1)             ; peer_part_va (f16)
    S_MOV_C0            R93, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R94, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R95, 0x18c, CTRL_ALU(6)

    S_LDG_E             R96, R94, 16, CTRL_WR(3, 2)         ; B (bar 3, >=2c before wait!)
    S_NOP               CTRL_WAIT(15, 1)
    S_ISETP_U32_R       CMP_GE, P0, R85, R96, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; elem_off (R94) = b*5120 + tid*8
    S_IMAD_I            R95, R85, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R94, R84, 8, R95, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R88, R94, 4, R88, CTRL_ALU(1)       ; x_ptr (f32)
    S_IMAD_WIDE_U32_I   R90, R94, 2, R90, CTRL_ALU(1)       ; self_ptr (f16)
    S_IMAD_WIDE_U32_I   R92, R94, 2, R92, CTRL_ALU(6)       ; peer_ptr (f16)

    ; Issue ALL 5 peer_part FP16 LDG.E.128_STRONG_SYS upfront (100% 128-bit NVLink!)
    S_LDG_E_128_STRONG_SYS R40, R92, 0,    CTRL_WR(0, 1)
    S_LDG_E_128_STRONG_SYS R44, R92, 2048, CTRL_WR(0, 1)
    S_LDG_E_128_STRONG_SYS R48, R92, 4096, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_SYS R52, R92, 6144, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_SYS R56, R92, 8192, CTRL_WR(1, 1)

    ; Issue ALL 10 X FP32 LDG.E.128 (bar 2)
    S_LDG_E_128         R0,  R88, 0,     CTRL_WR(2, 1)
    S_LDG_E_128         R4,  R88, 16,    CTRL_WR(2, 1)
    S_LDG_E_128         R8,  R88, 4096,  CTRL_WR(2, 1)
    S_LDG_E_128         R12, R88, 4112,  CTRL_WR(2, 1)
    S_LDG_E_128         R16, R88, 8192,  CTRL_WR(2, 1)
    S_LDG_E_128         R20, R88, 8208,  CTRL_WR(2, 1)
    S_LDG_E_128         R24, R88, 12288, CTRL_WR(2, 1)
    S_LDG_E_128         R28, R88, 12304, CTRL_WR(2, 1)
    S_LDG_E_128         R32, R88, 16384, CTRL_WR(2, 1)
    S_LDG_E_128         R36, R88, 16400, CTRL_WR(2, 1)

    ; Issue first 2 self_part FP16 chunks (ping bar 3, pong bar 4)
    S_LDG_E_128         R60, R90, 0,     CTRL_WR(3, 1)
    S_LDG_E_128         R64, R90, 2048,  CTRL_WR(4, 2)

    ; Process all 5 chunks of 8 elements (40 elements/thread)
    AR16_CHUNK 0, 0,  40, 60, 13, 60, 3
    AR16_CHUNK 1, 8,  44, 64, 16, 64, 4
    AR16_CHUNK 2, 16, 48, 60, 10, 60, 3
    AR16_CHUNK 3, 24, 52, 64, 16, -1, -1
    AR16_CHUNK 4, 32, 56, 60, 8,  -1, -1

    ; ---- 4-Warp CTA Sum Reduction ----
    WARP_SUM_F32        R87, R68
    S_SHF_R_U32_I       R69, R84, 5, CTRL_ALU(6)            ; warp_id (0..3)
    S_SHL_I             R69, R69, 2, CTRL_ALU(6)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R86, 0, CTRL_YLD(13)
    S_STS               R69, 0, R87, CTRL_RD(5, 2), PRED_P1

    ; Precompute w_ptr (R90:R91) & out_ptr (R96:R97, separate from live X STG R88:R89!) before BAR.SYNC
    S_MOV_C0            R90, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R91, 0x184, CTRL_ALU(1)
    S_MOV_C0            R96, 0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R97, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R90, R84, 32, R90, CTRL_ALU(1)      ; w_ptr = norm_w_va + tid*32
    S_IMAD_WIDE_U32_I   R96, R94, 2,  R96, CTRL_ALU(6)      ; out_ptr = out_f16_va + elem_off*2
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits all X STGs (R88:R89) + STS bar 5!

    ; Load 4 warp sums from SMEM[0..12] -> R87 = rsqrt(sum/5120 + 1e-6)
    S_LDS_128           R68, RZ, 0, CTRL_WR(0, 4)
    ; Preload chunk 0 norm_w (bar 4) in parallel with rsqrt!
    S_LDG_E_128         R60, R90, 0,  CTRL_WR(4, 1)
    S_LDG_E_128         R64, R90, 16, CTRL_WR(4, 1)
    S_FADD_R            R68, R68, R69, CTRL_WAIT(1, 1)
    S_FADD_R            R70, R70, R71, CTRL_ALU(6)
    S_FADD_R            R87, R68, R70, CTRL_ALU(6)
    S_FMUL_I            R87, R87, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R87, R87, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R87, R87, CTRL_WR(0, 4)   ; rms_scale (bar 0)

    ; ---- Pass 2: Scale x[0..39] * rms_scale * w[0..39] -> 5x STG.E.128 to out_f16! ----
    S_NOP               CTRL_WAIT(1, 1)                     ; wait rms_scale (bar 0) once!
    %assign _ck 0
    %rep 5
        %assign _xb (_ck * 8)
        S_FMUL_R        (_xb+0), (_xb+0), R87, CTRL_ALU(1)
        S_FMUL_R        (_xb+1), (_xb+1), R87, CTRL_ALU(1)
        S_FMUL_R        (_xb+2), (_xb+2), R87, CTRL_ALU(1)
        S_FMUL_R        (_xb+3), (_xb+3), R87, CTRL_ALU(1)
        S_FMUL_R        (_xb+4), (_xb+4), R87, CTRL_ALU(1)
        S_FMUL_R        (_xb+5), (_xb+5), R87, CTRL_ALU(1)
        S_FMUL_R        (_xb+6), (_xb+6), R87, CTRL_ALU(1)
        S_FMUL_R        (_xb+7), (_xb+7), R87, CTRL_ALU(6)

        S_FMUL_R        (_xb+0), (_xb+0), R60, CTRL_WAIT(16, 1) ; wait w (bar 4)!
        S_FMUL_R        (_xb+1), (_xb+1), R61, CTRL_ALU(1)
        S_FMUL_R        (_xb+2), (_xb+2), R62, CTRL_ALU(1)
        S_FMUL_R        (_xb+3), (_xb+3), R63, CTRL_ALU(1)
        S_FMUL_R        (_xb+4), (_xb+4), R64, CTRL_ALU(1)
        S_FMUL_R        (_xb+5), (_xb+5), R65, CTRL_ALU(1)
        S_FMUL_R        (_xb+6), (_xb+6), R66, CTRL_ALU(1)
        S_FMUL_R        (_xb+7), (_xb+7), R67, CTRL_ALU(6)

        %if _ck < 4
            ; Prefetch next chunk's w into R60..R67 (bar 4) while DQ_PACK4_F16 uses bars 0..3!
            S_LDG_E_128 R60, R90, ((_ck + 1) * 4096 + 0),  CTRL_WR(4, 1)
            S_LDG_E_128 R64, R90, ((_ck + 1) * 4096 + 16), CTRL_WR(4, 2)
        %endif

        %if (_ck & 1) == 0
            S_NOP       CTRL_WAIT(32, 1)                    ; ensure prev even STG bar 5 done!
            DQ_PACK4_F16 (_xb+0), (_xb+1), (_xb+2), (_xb+3), R76, R77
            DQ_PACK4_F16 (_xb+4), (_xb+5), (_xb+6), (_xb+7), R78, R79
            S_STG_E_128 R96, (_ck * 2048), R76, CTRL_RD(5, 2)
        %else
            DQ_PACK4_F16 (_xb+0), (_xb+1), (_xb+2), (_xb+3), R80, R81
            DQ_PACK4_F16 (_xb+4), (_xb+5), (_xb+6), (_xb+7), R82, R83
            S_STG_E_128 R96, (_ck * 2048), R80, CTRL_RD(5, 2)
        %endif
        %assign _ck (_ck + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
