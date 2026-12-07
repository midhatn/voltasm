; ============================================================================
; kernels_b1_fused_sm70.asm - Bit-Exact Fused B<=8 Decode SM70 SASS Kernels
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100 / Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; Two 0-ULP bit-exact QMD-reduction kernels for plain B=1..8 decode & verify:
;   1. k_qk_norm_rope_kv_write_q8_0_64_sm70
;      - Fuses Q-only k_qk_norm_rope_kv_256_batch_q38 (ctaid.x = 0..11) +
;        k_kv_write_q8_0_64_sm70 (ctaid.x = 12..13) into 1 QMD (-16 QMDs/step).
;      - grid = (14, B, 1), block = 128 (4w), regs = 48 (max R41), smem = 0x400.
;      - Avoids the unsafe DEP_TYPE_QUEUE race on linear QMDV02_02 chains.
;      - Identical FP32 reduction order & quantization math (0 ULP drift).
;
;   2. k_nvlink_ar_f32_res_rmsnorm_b8_sm70
;      - Fuses Layer-63 FP32 k_nvlink_allreduce_batch_add_v2 +
;        k_rmsnorm_batch_f16_q38 into 1 QMD (-1 QMD/step, -59 idle spin CTAs at B=1).
;      - Keeps Layer-63 ffn_down partials in full FP32 (0 FP16 rounding loss).
;      - grid = (B, 1, 1), block = 256 (8w), regs = 64 (max R51), smem = 0x400.
;      - Exact (self + peer) + X and 8-warp x 20-elem sum_sq order (0 ULP drift).
; ============================================================================

%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_INV_256
%define F32_INV_256             0x3b800000      ; 1.0f / 256.0f
%endif
%ifndef F32_INV_5120
%define F32_INV_5120            0x394ccccd      ; 1.0f / 5120.0f
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6             0x358637bd      ; 1e-6f
%endif

global k_qk_norm_rope_kv_write_q8_0_64_sm70
global k_nvlink_ar_f32_res_rmsnorm_b8_sm70

; ============================================================================
; 1. k_qk_norm_rope_kv_write_q8_0_64_sm70
;    grid = (14, B, 1), block = 128 (4 warps), regs = 48 (max GP = R41), smem = 0x400
;      ctaid.x in 0..11 : warp 0 computes Q-RMSNorm(256, 1e-6) + split-half RoPE64;
;                         warps 1..3 exit immediately (CTA-uniform Q vs KV split).
;      ctaid.x in 12..13: all 4 warps compute optional K-RMSNorm(256, 1e-6) +
;                         split-half RoPE64 + Q8_0_64 K & V quantize/store.
;
;    cbuf0 ABI (fill_kv_q8_ptrs compatible at offset 0x170):
;      c0[0x160] u64 k_in_f32_va    ([B, 2, 256] f32)
;      c0[0x168] u64 v_in_f32_va    ([B, 2, 256] f32)
;      c0[0x170] u64 kv_k_q8_va     ([MAX_SEQ, 2, 256] s8)
;      c0[0x178] u64 kv_k_sc_va     ([MAX_SEQ, 2, 4]   f32)
;      c0[0x180] u64 kv_v_q8_va     ([MAX_SEQ, 2, 256] s8)
;      c0[0x188] u64 kv_v_sc_va     ([MAX_SEQ, 2, 4]   f32)
;      c0[0x190] u64 k_norm_va      ([256] f32; 0 -> skip K-norm + RoPE64)
;      c0[0x198] u64 rope_cos_va    ([MAX_SEQ, 32] f32)
;      c0[0x1a0] u64 rope_sin_va    ([MAX_SEQ, 32] f32)
;      c0[0x1a8] u64 state_va       ([+0]=start_pos, [+16]=B; 0 -> imm below)
;      c0[0x1b0] u32 start_pos_imm
;      c0[0x1b4] u32 B_imm
;      c0[0x1b8] u64 qg_f32_va      ([B, 6144] f32)
;      c0[0x1c0] u64 q_out_f32_va   ([B, 3072] f32)
;      c0[0x1c8] u64 q_norm_va      ([256] f32)
; ============================================================================
align 256
k_qk_norm_rope_kv_write_q8_0_64_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid  (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; 0..11=Q, 12..13=KV
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t    (0..B-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R4, 0x1a8, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)              ; start_pos_imm
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(6)              ; B_imm

    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)
    S_LDG_E             R6, R4, 0,  CTRL_WR(4, 1), PRED_P0  ; start_pos (bar 4)
    S_LDG_E             R7, R4, 16, CTRL_WR(4, 2), PRED_P0  ; B         (bar 4)

    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_WAIT_YLD(31, 13) ; wait S2R + bar 4
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_R           R9, R6, R2, RZ, CTRL_ALU(6)         ; pos = start_pos + t
    S_ISETP_U32_I       CMP_GE, P1, R1, 12, CTRL_YLD(13)    ; CTA-uniform split
    S_BRA               .b1qk_kv, PRED_P1, CTRL_ALU(5)

    ; --- Q-head branch (ctaid.x = h in 0..11; warp 0 only, warps 1..3 exit) ---
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Load rope_cos[pos, lane] (R32) & rope_sin[pos, lane] (R33) via R38:R39 & R40:R41
    S_MOV_C0            R38, 0x198, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R39, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x1a0, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R41, 0x1a4, CTRL_ALU(6)
    S_IMAD_I            R12, R9, 32, R3, CTRL_ALU(6)        ; pos*32 + lane
    S_IMAD_WIDE_U32_I   R38, R12, 4, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R12, 4, R40, CTRL_ALU(6)
    S_LDG_E             R32, R38, 0, CTRL_WR(4, 1)          ; cos (bar 4)
    S_LDG_E             R33, R40, 0, CTRL_WR(4, 2)          ; sin (bar 4)

    S_MOV_C0            R8,  0x1b8, CTRL_ALU(1)             ; qg_f32_va
    S_MOV_C0            R9,  0x1bc, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1c0, CTRL_ALU(1)             ; q_out_f32_va
    S_MOV_C0            R11, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1c8, CTRL_ALU(1)             ; q_norm_va
    S_MOV_C0            R13, 0x1cc, CTRL_ALU(6)

    ; src = qg_va + (t*6144 + h*512 + lane)*4
    S_IMAD_I            R14, R2, 6144, R3, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 512, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8, CTRL_ALU(1)
    ; dst = q_out_va + (t*3072 + h*256 + lane)*4
    S_IMAD_I            R15, R2, 3072, R3, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 256, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R15, 4, R10, CTRL_ALU(1)
    ; norm = q_norm_va + lane*4
    S_IMAD_WIDE_U32_I   R12, R3, 4, R12, CTRL_ALU(6)

    ; Load 8 Q elements (stride 32 floats = 128B) into R16..R23, q_norm into R24..R31
    %assign _k 0
    %rep 8
        S_LDG_E         (16+_k), R8,  (_k*128), CTRL_WR(0, 1)
        S_LDG_E         (24+_k), R12, (_k*128), CTRL_WR(1, 1)
        %assign _k (_k + 1)
    %endrep

    ; Bit-exact RMSNorm(256, eps=1e-6) matching k_qk_norm_rope_kv_256_batch_q38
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

    ; Scale x * rms * q_norm (wait rms bar 0 + norm bar 1 -> mask 3)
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

    ; Split-half RoPE64 on (R16 = x[lane], R17 = x[lane+32]) using cos(R32), sin(R33) (bar 4)
    S_FMUL_R            R36, R16, R32, CTRL_WAIT(16, 1)     ; x0 * cos
    S_FMUL_R            R37, R16, R33, CTRL_ALU(6)          ; x0 * sin
    S_FFMA_NEGA_R       R16, R17, R33, R36, CTRL_ALU(1)     ; x0*cos - x1*sin
    S_FFMA_R            R17, R17, R32, R37, CTRL_ALU(6)     ; x0*sin + x1*cos

    ; Store all 8 FP32 Q elements (R16..R23 >= 6c ready for MIO store-data capture)
    %assign _k 0
    %rep 8
        S_STG_E         R10, (_k*128), (16+_k), CTRL_RD(5, 1)
        %assign _k (_k + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)

    ; --- KV-head branch (ctaid.x in 12..13 -> kh = 0..1; all 4 warps = 128 threads) ---
.b1qk_kv:
    S_IADD3_I           R1,  R1, -12, RZ, CTRL_ALU(6)       ; kh  (0..1)
    S_SHF_R_U32_I       R8,  R0, 5,  CTRL_ALU(6)            ; grp (0..3)
    S_IMAD_I            R10, R8, 64, R3, CTRL_ALU(6)        ; d0 = grp*64 + lane (d1 = d0 + 32)

    ; Load K[t, kh, d0], K[t, kh, d1] and V[t, kh, d0], V[t, kh, d1]
    S_IMAD_I            R11, R2, 512, R10, CTRL_ALU(6)
    S_IMAD_I            R11, R1, 256, R11, CTRL_ALU(6)      ; t*512 + kh*256 + d0
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; k_in_f32_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x168, CTRL_ALU(1)             ; v_in_f32_va
    S_MOV_C0            R15, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R11, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R11, 4, R14, CTRL_ALU(6)
    S_LDG_E             R16, R12, 0,   CTRL_WR(0, 1)        ; k0 (bar 0)
    S_LDG_E             R17, R12, 128, CTRL_WR(0, 1)        ; k1 (bar 0)
    S_LDG_E             R18, R14, 0,   CTRL_WR(1, 1)        ; v0 (bar 1)
    S_LDG_E             R19, R14, 128, CTRL_WR(1, 2)        ; v1 (bar 1)

    ; Optional fused K-RMSNorm(256, eps=1e-6) + split-half RoPE64 if k_norm_va != 0
    S_MOV_C0            R20, 0x190, CTRL_ALU(1)
    S_MOV_C0            R21, 0x194, CTRL_ALU(6)
    S_LOP3_R            R22, R20, R21, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R22, 0, CTRL_YLD(13)
    S_BRA               .b1qk_quant, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R20, R10, 4, R20, CTRL_ALU(6)
    S_LDG_E             R22, R20, 0,   CTRL_WR(2, 1)        ; nw0 (bar 2)
    S_LDG_E             R23, R20, 128, CTRL_WR(2, 2)        ; nw1 (bar 2)

    S_FMUL_R            R24, R16, R16, CTRL_WAIT(1, 6)      ; k0^2 (wait bar 0)
    S_FFMA_R            R24, R17, R17, R24, CTRL_ALU(6)     ; + k1^2
    DIA_WARP_SUM_F32    R24, R25                            ; warp sum_sq (64 elems)
    S_SHF_R_U32_2R      R26, RZ, 30, R8, CTRL_ALU(6)        ; grp * 4
    S_ISETP_U32_I       CMP_EQ, P2, R3, 0, CTRL_YLD(13)
    S_STS               R26, 0, R24, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_LDS               R24, RZ, 0,  CTRL_WR(3, 1)
    S_LDS               R25, RZ, 4,  CTRL_WR(3, 1)
    S_LDS               R26, RZ, 8,  CTRL_WR(3, 1)
    S_LDS               R27, RZ, 12, CTRL_WR(3, 2)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(8, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
    S_FADD_R            R24, R24, R26, CTRL_ALU(6)          ; total sum_sq (256 elems)
    S_FMUL_I            R24, R24, F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R24, R24, CTRL_WR(3, 4)   ; inv_rms (bar 3)

    S_FMUL_R            R16, R16, R24, CTRL_WAIT(12, 1)     ; wait nw(bar 2) + rsq(bar 3)
    S_FMUL_R            R17, R17, R24, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R22, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R23, CTRL_ALU(6)

    ; Partial RoPE64 on warp 0 only (grp == 0: R16=K[lane], R17=K[lane+32])
    S_ISETP_U32_I       CMP_NE, P2, R8, 0, CTRL_YLD(13)
    S_BRA               .b1qk_quant, PRED_P2, CTRL_ALU(5)

    S_MOV_C0            R28, 0x198, CTRL_ALU(1)             ; rope_cos_va
    S_MOV_C0            R29, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R30, 0x1a0, CTRL_ALU(1)             ; rope_sin_va
    S_MOV_C0            R31, 0x1a4, CTRL_ALU(6)
    S_IMAD_I            R25, R9, 32, R3, CTRL_ALU(6)        ; pos*32 + lane
    S_IMAD_WIDE_U32_I   R28, R25, 4, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R25, 4, R30, CTRL_ALU(6)
    S_LDG_E             R32, R28, 0, CTRL_WR(2, 1)          ; cos (bar 2)
    S_LDG_E             R33, R30, 0, CTRL_WR(2, 2)          ; sin (bar 2)
    S_FMUL_R            R34, R16, R32, CTRL_WAIT(4, 1)      ; k0 * cos
    S_FMUL_R            R35, R16, R33, CTRL_ALU(6)          ; k0 * sin
    S_FFMA_NEGA_R       R16, R17, R33, R34, CTRL_ALU(1)     ; k0*cos - k1*sin
    S_FFMA_R            R17, R17, R32, R35, CTRL_ALU(6)     ; k0*sin + k1*cos

.b1qk_quant:
    ; Drain K LDG bar 0 when k_norm_va == 0 and keep >=6c FMA->FALU margin
    S_NOP               CTRL_WAIT(1, 6)

    ; Quantize K (R16, R17) -> int8 (R20, R21), FP32 scale R22
    DIA_QUANT_G64_PAIR  R16, R17, R20, R21, R22, R24, R25

    ; q8_off = pos*512 + kh*256 + d0;  sc_off = (pos*8 + kh*4 + grp)*4
    S_IMAD_I            R26, R9, 512, R10, CTRL_ALU(6)
    S_IMAD_I            R26, R1, 256, R26, CTRL_ALU(1)
    S_IMAD_I            R27, R9, 8,   R8,  CTRL_ALU(6)
    S_IMAD_I            R27, R1, 4,   R27, CTRL_ALU(6)

    S_MOV_C0            R28, 0x170, CTRL_ALU(1)             ; kv_k_q8_va
    S_MOV_C0            R29, 0x174, CTRL_ALU(1)
    S_MOV_C0            R30, 0x178, CTRL_ALU(1)             ; kv_k_sc_va
    S_MOV_C0            R31, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x180, CTRL_ALU(1)             ; kv_v_q8_va
    S_MOV_C0            R33, 0x184, CTRL_ALU(1)
    S_MOV_C0            R34, 0x188, CTRL_ALU(1)             ; kv_v_sc_va
    S_MOV_C0            R35, 0x18c, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R28, R26, 1, R28, CTRL_ALU(1)       ; &kv_k_q8[pos, kh, d0]
    S_IMAD_WIDE_U32_I   R30, R27, 4, R30, CTRL_ALU(1)       ; &kv_k_sc[pos, kh, grp]
    S_IMAD_WIDE_U32_I   R32, R26, 1, R32, CTRL_ALU(1)       ; &kv_v_q8[pos, kh, d0]
    S_IMAD_WIDE_U32_I   R34, R27, 4, R34, CTRL_ALU(6)       ; &kv_v_sc[pos, kh, grp]

    S_ISETP_U32_I       CMP_EQ, P5, R3, 0, CTRL_YLD(13)     ; lane 0 stores scale
    S_STG_E_U8          R28, 0,  R20, CTRL_RD(5, 1)         ; K_q8[d0]
    S_STG_E_U8          R28, 32, R21, CTRL_RD(5, 1)         ; K_q8[d1]
    S_STG_E             R30, 0,  R22, CTRL_RD(5, 2), PRED_P5 ; K_sc[grp]

    ; Wait V (bar 1 = 2) & K STGs (bar 5 = 32) before reusing R20..R25
    S_NOP               CTRL_WAIT(34, 6)
    DIA_QUANT_G64_PAIR  R18, R19, R20, R21, R22, R24, R25

    S_STG_E_U8          R32, 0,  R20, CTRL_RD(5, 1)         ; V_q8[d0]
    S_STG_E_U8          R32, 32, R21, CTRL_RD(5, 1)         ; V_q8[d1]
    S_STG_E             R34, 0,  R22, CTRL_RD(5, 2), PRED_P5 ; V_sc[grp]
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 2. k_nvlink_ar_f32_res_rmsnorm_b8_sm70
;    Layer-63 fused NVLink 2.0 Barrier + FP32 AllReduce + FP32 Residual Update +
;    RMSNorm(5120, eps=1e-6) -> FP16. Bit-exact (0 ULP) with:
;      k_nvlink_allreduce_batch_add_v2 + k_rmsnorm_batch_f16_q38.
;    grid = (B, 1, 1), block = 256 (8 warps), regs = 64 (max GP = R51), smem = 0x400
;      Each thread owns 5 x 4 contiguous floats at (tid*4 + k*1024), k = 0..4.
;
;    c0[0x160] u64 out_f16_va    ([B, 5120] f16)
;    c0[0x168] u64 x_va          ([B, 5120] f32, updated in-place)
;    c0[0x170] u64 self_part_va  ([B, 5120] f32)
;    c0[0x178] u64 peer_part_va  ([B, 5120] f32, remote via NVLink 2.0)
;    c0[0x180] u64 norm_w_va     ([5120] f32)
;    c0[0x188] u64 state_va      ([+16]=B, [+20]=monotonic call_seq)
;    c0[0x190] u64 my_flag_va    (local G_PEER_VA + PEER_SYNC_OFF; 0 -> skip sync)
;    c0[0x198] u64 peer_flag_va  (remote peer flag)
;    c0[0x1a0] u32 ar_slot_id    (128; expected_step = call_seq*128 + ar_slot_id)
; ============================================================================
align 256
k_nvlink_ar_f32_res_rmsnorm_b8_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid  (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; b    (0..B-1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)       ; lane (0..31)

    S_MOV_C0            R46, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R47, 0x18c, CTRL_ALU(6)
    S_LDG_E_64          R48, R46, 16, CTRL_WR(3, 2)         ; R48=B, R49=call_seq (bar 3)

    S_ISETP_U32_R       CMP_GE, P0, R1, R48, CTRL_WAIT_YLD(15, 13) ; wait S2R + state
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; 0. Fused NVLink Barrier Signal (skipped if my_flag_va == 0)
    S_MOV_C0            R44, 0x190, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R45, 0x194, CTRL_ALU(6)
    S_LOP3_R            R51, R44, R45, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R51, 0, CTRL_YLD(13)    ; P4 = sync_enabled
    S_BRA               .ar32_pref, PRED_NP4, CTRL_ALU(5)

    S_IADD3_R           R51, R0, R1, RZ, CTRL_ALU(6)        ; tid + b == 0 iff (b==0 && tid==0)
    S_ISETP_U32_I       CMP_NE, P0, R51, 0, CTRL_YLD(13)
    S_BRA               .ar32_pref, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R50, 0x1a0, CTRL_ALU(1)             ; ar_slot_id (128)
    S_MOV_C0            R46, 0x198, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R47, 0x19c, CTRL_ALU(6)
    S_IMAD_I            R50, R49, 128, R50, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, R50, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.ar32_pref:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; Compute thread base pointers: elem_off0 (R14) = b*5120 + tid*4
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)             ; self_part_va (f32)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)             ; peer_part_va (f32)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)

    S_IMAD_I            R14, R1, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R0, 4, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R14, 2, R4,  CTRL_ALU(1)       ; out_ptr  (stride 2048B)
    S_IMAD_WIDE_U32_I   R6,  R14, 4, R6,  CTRL_ALU(1)       ; x_ptr    (stride 4096B)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(1)       ; self_ptr (stride 4096B)
    S_IMAD_WIDE_U32_I   R12, R14, 4, R12, CTRL_ALU(1)       ; peer_ptr (stride 4096B)
    S_IMAD_WIDE_U32_I   R8,  R0,  16, R8, CTRL_ALU(6)       ; w_ptr    (stride 4096B)

    ; 1. Prefetch all 5 local X chunks (bar 2) + self chunk 0 (bar 3) BEFORE barrier spin
    S_LDG_E_128         R16, R6,  0,     CTRL_WR(2, 1)
    S_LDG_E_128         R20, R6,  4096,  CTRL_WR(2, 1)
    S_LDG_E_128         R24, R6,  8192,  CTRL_WR(2, 1)
    S_LDG_E_128         R28, R6,  12288, CTRL_WR(2, 1)
    S_LDG_E_128         R32, R6,  16384, CTRL_WR(2, 1)
    S_LDG_E_128         R36, R10, 0,     CTRL_WR(3, 2)      ; self[0] (bar 3)

    ; 2. Fused NVLink Barrier Spin (tid == 0 polls local my_flag_va if P4)
    S_BRA               .ar32_bar, PRED_NP4, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ar32_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R50, 0x1a0, CTRL_ALU(6)             ; ar_slot_id
    S_IMAD_I            R50, R49, 128, R50, CTRL_ALU(6)     ; expected_step

.ar32_spin:
    S_LDG_E_STRONG_SYS  R51, R44, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R51, R50, CTRL_WAIT_YLD(1, 13)
    S_BRA               .ar32_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .ar32_spin, PRED_PT, CTRL_ALU(5)

.ar32_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; 3. Double-buffered FP32 AllReduce + in-place residual update:
    ;    Exact FP32 order: s = self + peer; X = X + s; STG [x_ptr] = X (bar 5).
    S_AR_PEER_LDG128    R40, R12, 0,    CTRL_WR(1, 1)       ; peer[0] (bar 1)
    S_LDG_E_128         R44, R10, 4096, CTRL_WR(4, 1)       ; self[1] (bar 4)
    S_AR_PEER_LDG128    R48, R12, 4096, CTRL_WR(4, 2)       ; peer[1] (bar 4)

    ; Chunk 0: wait peer[0](bar 1=2) + X[0..4](bar 2=4) + self[0](bar 3=8) = mask 14
    S_FADD_R            R36, R36, R40, CTRL_WAIT(14, 1)
    S_FADD_R            R37, R37, R41, CTRL_ALU(1)
    S_FADD_R            R38, R38, R42, CTRL_ALU(1)
    S_FADD_R            R39, R39, R43, CTRL_ALU(6)
    S_FADD_R            R16, R16, R36, CTRL_ALU(1)
    S_FADD_R            R17, R17, R37, CTRL_ALU(1)
    S_FADD_R            R18, R18, R38, CTRL_ALU(1)
    S_FADD_R            R19, R19, R39, CTRL_ALU(6)
    S_STG_E_128         R6,  0,   R16, CTRL_RD(5, 1)

    ; Prefetch chunk 2 (bar 3 is drained)
    S_LDG_E_128         R36, R10, 8192, CTRL_WR(3, 1)
    S_AR_PEER_LDG128    R40, R12, 8192, CTRL_WR(3, 2)

    ; Chunk 1: wait bar 4 (mask 16)
    S_FADD_R            R44, R44, R48, CTRL_WAIT(16, 1)
    S_FADD_R            R45, R45, R49, CTRL_ALU(1)
    S_FADD_R            R46, R46, R50, CTRL_ALU(1)
    S_FADD_R            R47, R47, R51, CTRL_ALU(6)
    S_FADD_R            R20, R20, R44, CTRL_ALU(1)
    S_FADD_R            R21, R21, R45, CTRL_ALU(1)
    S_FADD_R            R22, R22, R46, CTRL_ALU(1)
    S_FADD_R            R23, R23, R47, CTRL_ALU(6)
    S_STG_E_128         R6,  4096, R20, CTRL_RD(5, 1)

    ; Prefetch chunk 3 (bar 4 is drained)
    S_LDG_E_128         R44, R10, 12288, CTRL_WR(4, 1)
    S_AR_PEER_LDG128    R48, R12, 12288, CTRL_WR(4, 2)

    ; Chunk 2: wait bar 3 (mask 8)
    S_FADD_R            R36, R36, R40, CTRL_WAIT(8, 1)
    S_FADD_R            R37, R37, R41, CTRL_ALU(1)
    S_FADD_R            R38, R38, R42, CTRL_ALU(1)
    S_FADD_R            R39, R39, R43, CTRL_ALU(6)
    S_FADD_R            R24, R24, R36, CTRL_ALU(1)
    S_FADD_R            R25, R25, R37, CTRL_ALU(1)
    S_FADD_R            R26, R26, R38, CTRL_ALU(1)
    S_FADD_R            R27, R27, R39, CTRL_ALU(6)
    S_STG_E_128         R6,  8192, R24, CTRL_RD(5, 1)

    ; Prefetch chunk 4 (bar 3 is drained)
    S_LDG_E_128         R36, R10, 16384, CTRL_WR(3, 1)
    S_AR_PEER_LDG128    R40, R12, 16384, CTRL_WR(3, 2)

    ; Chunk 3: wait bar 4 (mask 16)
    S_FADD_R            R44, R44, R48, CTRL_WAIT(16, 1)
    S_FADD_R            R45, R45, R49, CTRL_ALU(1)
    S_FADD_R            R46, R46, R50, CTRL_ALU(1)
    S_FADD_R            R47, R47, R51, CTRL_ALU(6)
    S_FADD_R            R28, R28, R44, CTRL_ALU(1)
    S_FADD_R            R29, R29, R45, CTRL_ALU(1)
    S_FADD_R            R30, R30, R46, CTRL_ALU(1)
    S_FADD_R            R31, R31, R47, CTRL_ALU(6)
    S_STG_E_128         R6,  12288, R28, CTRL_RD(5, 1)

    ; Chunk 4: wait bar 3 (mask 8)
    S_FADD_R            R36, R36, R40, CTRL_WAIT(8, 1)
    S_FADD_R            R37, R37, R41, CTRL_ALU(1)
    S_FADD_R            R38, R38, R42, CTRL_ALU(1)
    S_FADD_R            R39, R39, R43, CTRL_ALU(6)
    S_FADD_R            R32, R32, R36, CTRL_ALU(1)
    S_FADD_R            R33, R33, R37, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(1)
    S_FADD_R            R35, R35, R39, CTRL_ALU(6)
    S_STG_E_128         R6,  16384, R32, CTRL_RD(5, 1)

    ; 4. Bit-exact RMSNorm(5120, eps=1e-6) matching k_rmsnorm_batch_f16_q38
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

    ; 8-warp sum -> R15 = rsqrt(sum/5120 + 1e-6)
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

    ; Scale 5 chunks x 4 floats by rms * norm_w -> packed FP16x2 STG.E.64
    %assign _ck 0
    %rep 5
        %assign _xr (16 + 4*_ck)
        %assign _woff (_ck * 4096)
        S_LDG_E_128     R36, R8, _woff, CTRL_WR(0, 2)
        %if _ck == 0
            S_FMUL_R    (_xr+0), (_xr+0), R15, CTRL_WAIT(16, 1) ; wait rms bar 4
        %else
            S_FMUL_R    (_xr+0), (_xr+0), R15, CTRL_WAIT(32, 1) ; wait prev STG bar 5
        %endif
        S_FMUL_R        (_xr+1), (_xr+1), R15, CTRL_ALU(1)
        S_FMUL_R        (_xr+2), (_xr+2), R15, CTRL_ALU(1)
        S_FMUL_R        (_xr+3), (_xr+3), R15, CTRL_ALU(6)
        S_FMUL_R        (_xr+0), (_xr+0), R36, CTRL_WAIT(1, 1)
        S_FMUL_R        (_xr+1), (_xr+1), R37, CTRL_ALU(1)
        S_FMUL_R        (_xr+2), (_xr+2), R38, CTRL_ALU(1)
        S_FMUL_R        (_xr+3), (_xr+3), R39, CTRL_ALU(6)
        DQ_PACK4_F16    (_xr+0), (_xr+1), (_xr+2), (_xr+3), R40, R41
        S_STG_E_64      R4, (_ck * 2048), R40, CTRL_RD(5, 2)
        %assign _ck (_ck + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
