; ============================================================================
; kernels_p3_nongemm_sm70.asm - Research Pillar P3 (Tier 1 Non-GEMM Compression)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> Volta SM70 SASS.
; Uniform 64 KB SMEM / 64 KB L1 carveout compatible across all 10 kernels!
;
; Authored Kernels (10 total across 4 pillars):
;   P3-2 (Permanent FP16 W_ab + 80-CTA SK=10 gdn_ab + B8/DFlash2 FP16 drop-in):
;     1. k_gdn_ab_f16_sk10_sm70              grid=(10, ceil(B/64), 1), blk=256, regs=96,  smem=0x8000
;     2. k_ab_gates_sk10_reduce_sm70         grid=(ceil(B/4), 1, 1),   blk=128, regs=48,  smem=0x400
;     3. k_alpha_beta_b8_f16_sm70            grid=(48, 1, 1),          blk=128, regs=48,  smem=0x400
;   P3-3 + P3-7 (Br=32 2-CTA/SM FA2 v2 + Fused Q-Norm/RoPE64 + Lightweight 2-KV):
;     4. k_kv_norm_rope_256_sm70             grid=(2, ceil(B/4), 1),   blk=128, regs=48,  smem=0x400
;     5. k_attn_gate_256_fa2_v2_32_sm70      grid=(12, ceil(B/32), 1), blk=128, regs=128, smem=0x8000
;   P3-1a + P3-1b (BT=64 Chunkwise WY Gated DeltaNet):
;     6. k_gdn_wy_prep_64_sm70               grid=(24, max(1,B>>6),1), blk=256, regs=128, smem=0x8000
;     7. k_gdn_wy_recur_64_sm70              grid=(48, 1, 1),          blk=256, regs=255, smem=0xE000
;   P3-6 (96-Bit Contiguous 6-Bit Packed Planar Q6_K LM-Head, +0.00 MiB VRAM):
;     8. k_repack_q6k_planar_lmhead_sm70     grid=(n_rows, 1, 1),      blk=320, regs=48,  smem=0x400
;     9. k_rmsnorm_lmhead_argmax_planar_sm70 grid=(240, 1, 1),         blk=128, regs=64,  smem=0x5100
;    10. k_rmsnorm_lmhead_argmax_b8_planar_sm70 grid=(grid_x, 1, 1),   blk=128, regs=64,  smem=0x400
; ============================================================================

; ============================================================================
; Shared guards & P3-prefixed helper macros for kernels_p3_nongemm_sm70.asm
; Zero symbol or macro collisions with existing kernels_all_q38.asm!
; ============================================================================
%ifndef R128
%assign _p3r 128
%rep 127
    %xdefine R%[_p3r] _p3r
    %assign _p3r _p3r+1
%endrep
%endif

%ifndef F32_ZERO
%define F32_ZERO            0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE             0x3f800000
%endif
%ifndef F32_NEG_ONE
%define F32_NEG_ONE         0xbf800000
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
%ifndef F32_EPS_1E6
%define F32_EPS_1E6         0x358637bd
%endif
%ifndef F32_INV_256
%define F32_INV_256         0x3b800000
%endif
%ifndef F32_INV_5120
%define F32_INV_5120        0x394ccccd
%endif
%ifndef F32_INV_SQRT256
%define F32_INV_SQRT256     0x3d800000
%endif
%ifndef F32_NEG_INF
%define F32_NEG_INF         0xff800000
%endif
%ifndef F32_NEG_1E20
%define F32_NEG_1E20        0xe0ad78ec
%endif
%ifndef F32_NEG_150
%define F32_NEG_150         0xc3160000
%endif
%ifndef F32_MAGIC_U32
%define F32_MAGIC_U32       0x4b000000
%endif
%ifndef F32_NEG_MAGIC_U32
%define F32_NEG_MAGIC_U32   0xcb000000
%endif
%ifndef F32_NEG_MAGIC_P32
%define F32_NEG_MAGIC_P32   0xcb000020
%endif
%ifndef F32_NEG_MAGIC_P128
%define F32_NEG_MAGIC_P128  0xcb000080
%endif

%ifndef S_HMMA_884_F32_CR_DEFINED
%define S_HMMA_884_F32_CR_DEFINED
%macro S_HMMA_884_F32_CR 6-7 PRED_PT
    dq (0x0236 | (((%7) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000000005200 | (((%1) & 3) << 15) | ((%5) & 255) | (%6))
%endmacro
%endif

%macro P3_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro P3_HMMA_RR4 5
    S_HMMA_884_F32_RR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro P3_HMMA_CR4 5
    S_HMMA_884_F32_CR 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_CR 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro P3_WARP_SUM_F32 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

%macro P3_WARP_SUM4_F32 2
    %assign _p3sh 16
    %rep 5
        S_SHFL_BFLY     (%2+0), (%1+0), _p3sh, CTRL_WR(0, 1)
        S_SHFL_BFLY     (%2+1), (%1+1), _p3sh, CTRL_WR(1, 1)
        S_SHFL_BFLY     (%2+2), (%1+2), _p3sh, CTRL_WR(2, 1)
        S_SHFL_BFLY     (%2+3), (%1+3), _p3sh, CTRL_WR(3, 2)
        S_FADD_R        (%1+0), (%1+0), (%2+0), CTRL_WAIT(1, 1)
        S_FADD_R        (%1+1), (%1+1), (%2+1), CTRL_WAIT(2, 1)
        S_FADD_R        (%1+2), (%1+2), (%2+2), CTRL_WAIT(4, 1)
        S_FADD_R        (%1+3), (%1+3), (%2+3), CTRL_WAIT(8, 6)
        %assign _p3sh (_p3sh >> 1)
    %endrep
%endmacro

%macro P3_F32x8_TO_F16x8 3
    ; args: src_f32_base(8), dst_f16x2_base(4), tmp_base(4) (uses XU bars 0..3)
    S_F2F_F16_F32       (%3+0), (%1+0), CTRL_WR(0, 1)
    S_F2F_F16_F32       (%3+1), (%1+1), CTRL_WR(1, 1)
    S_F2F_F16_F32       (%3+2), (%1+2), CTRL_WR(2, 1)
    S_F2F_F16_F32       (%3+3), (%1+3), CTRL_WR(3, 4)
    S_PRMT_I            (%2+0), (%3+0), 0x5410, (%3+1), CTRL_WAIT(3, 1)
    S_PRMT_I            (%2+1), (%3+2), 0x5410, (%3+3), CTRL_WAIT(12, 1)
    S_F2F_F16_F32       (%3+0), (%1+4), CTRL_WR(0, 1)
    S_F2F_F16_F32       (%3+1), (%1+5), CTRL_WR(1, 1)
    S_F2F_F16_F32       (%3+2), (%1+6), CTRL_WR(2, 1)
    S_F2F_F16_F32       (%3+3), (%1+7), CTRL_WR(3, 4)
    S_PRMT_I            (%2+2), (%3+0), 0x5410, (%3+1), CTRL_WAIT(3, 1)
    S_PRMT_I            (%2+3), (%3+2), 0x5410, (%3+3), CTRL_WAIT(12, 6)
%endmacro

; Kahan-exact GDN gate computation (100% identical to k_alpha_beta_hmma_sm70):
;   Inputs: raw_a (%1), raw_b (%2), A_coef (%3), dt_bias (%4)
;   Outputs: log2_g (%5), g_val (%6), beta_sig (%7)
;   Temps: t0 (%8), t1 (%9), t2 (%10), t3 (%11) (uses MUFU bars 1,2,3 -> waits all before exit!)
%macro P3_KAHAN_GATES 11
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
    S_NOP               CTRL_WAIT(6, 1)                     ; wait bar 1 (beta_sig) + bar 2 (g)!
%endmacro

; ============================================================================
; PILLAR P3-2: Permanent FP16 W_ab + 80-CTA SK=10 (tile_M=64) gdn_ab
;   1. k_gdn_ab_f16_sk10_sm70:
;      grid = (10, ceil(B/64), 1) [80 CTAs @ B=512], block = 256 (4x2 warps)
;      regs = 96 (max GP <= R91), smem = 0x8000 (32 KB double-buffered, 2 CTAs/SM!)
;      c0[0x160] u64 partials_va ([10, 512, 48] f32 = 960 KiB <= ACT_SK_OFF)
;      c0[0x168] u64 w_ab_f16_va ([48, 5120] permanent FP16: 0..23=alpha, 24..47=beta)
;      c0[0x170] u64 x_f16_va    ([B, 5120] f16)
;      c0[0x178] u64 state_va    ([+16] = B)
;
;   2. k_ab_gates_sk10_reduce_sm70:
;      grid = (ceil(B/4), 1, 1), block = 128 (4 warps = 4 tokens/CTA)
;      regs = 48 (max GP <= R43), smem = 0x400
;      c0[0x160] u64 sa_va       ([B, 64] f32: +0=g, +128B=log2_g)
;      c0[0x168] u64 sb_va       ([B, 64] f32: +0=beta)
;      c0[0x170] u64 partials_va ([10, 512, 48] f32)
;      c0[0x178] u64 acoef_va    ([24] f32)
;      c0[0x180] u64 dt_va       ([24] f32)
;      c0[0x188] u64 state_va    ([+16] = B)
;   3. k_alpha_beta_b8_f16_sm70:
;      100% cbuf0 ABI drop-in replacement for k_alpha_beta_b8_sm70 (B=1..8 decode AND
;      --dflash2 Mechanism-D gb_log_va support!) reading permanent FP16 W_alpha/W_beta!
;      grid = (48, 1, 1), block = 128 (4 warps = 4 tokens/CTA), regs = 48 (max GP <= R40), smem = 0x400
;      c0[0x160] u64 sa_va           ([B, 64] f32: +0=g, +128B=log2_g)
;      c0[0x168] u64 sb_va           ([B, 64] f32: +0=beta)
;      c0[0x170] u64 w_alpha_f16_va  ([24, 5120] permanent FP16, 10240 B/row)
;      c0[0x178] u64 w_beta_f16_va   ([24, 5120] permanent FP16, 10240 B/row)
;      c0[0x180] u64 x_f16_va        ([B, 5120] f16, 10240 B/row)
;      c0[0x188] u64 acoef_va        ([24] f32)
;      c0[0x190] u64 dt_va           ([24] f32)
;      c0[0x198] u64 state_va        ([+16] = B, [+36] = curr_slot)
;      c0[0x1a0] u64 gb_log_va       ([2, 8, 48] f32; 0 = disabled)
; ============================================================================

global k_gdn_ab_f16_sk10_sm70
global k_ab_gates_sk10_reduce_sm70
global k_alpha_beta_b8_f16_sm70

; Self-addressed 0-way LDS.128 of A0 (dst+0), A1 (dst+4), B (dst+8) for chunk k8 (0..7)
; args: k8_imm, dst_base (0 or 12), wr_bar (0 or 1), wait_mask (0, 4, or 8)
%macro P3_ABSK_LDS 4
    %if %4 == 0
        S_LOP3_I        (%2+0), R88, %1, LOP3_XOR, CTRL_ALU(1)
    %else
        S_LOP3_I        (%2+0), R88, %1, LOP3_XOR, CTRL_WAIT(%4, 1)
    %endif
    S_LOP3_I            (%2+8), R89, %1, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             (%2+0), (%2+0), 4, CTRL_ALU(1)
    S_SHL_I             (%2+8), (%2+8), 4, CTRL_ALU(6)
    S_IADD3_R           (%2+0), R86, (%2+0), R90, CTRL_ALU(1)
    S_IADD3_R           (%2+8), R87, (%2+8), R90, CTRL_ALU(6)
    S_LOP3_I            (%2+4), (%2+0), 0x40, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           (%2+0), (%2+0), 0x000, CTRL_WR(%3, 1)
    S_LDS_128           (%2+4), (%2+4), 0x400, CTRL_WR(%3, 1)
    S_LDS_128           (%2+8), (%2+8), 0x000, CTRL_WR(%3, 2)
%endmacro

%macro P3_ABSK_EP_ROW 4
    ; args: lbl, t_add, acc_base, row_byte_off_check
    S_IADD3_I           R12, R22, %2, RZ, CTRL_ALU(6)       ; t = t_base + wm*16 + row_c0 + t_add
    S_ISETP_U32_R       CMP_LT, P0, R12, R58, CTRL_YLD(13)
    S_BRA               .%1_sk, PRED_NP0, CTRL_ALU(5)
    S_IMAD_I            R13, R12, 192, R23, CTRL_ALU(6)     ; t*192 + col*4
    S_IMAD_WIDE_U32_I   R14, R13, 1, R10, CTRL_WAIT(32, 6)  ; wait prev STG bar 5!
    S_STG_E_64          R14, 0,  (%3+0), CTRL_RD(5, 1), PRED_P3
    S_STG_E_64          R14, 16, (%3+4), CTRL_RD(5, 2), PRED_P3
.%1_sk:
%endmacro

align 256
k_gdn_ab_f16_sk10_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R60, SR_CTAID_X, CTRL_WR(1, 1)      ; sk (0..9)
    S_S2R               R59, SR_CTAID_Y, CTRL_WR(2, 1)      ; tb (0..ceil(B/64)-1)
    S_S2R               R62, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    ; Zero 16 FP32 accumulators R64..R79 (2 panels x 8 regs)
    %assign _ai 64
    %rep 16
        S_MOV_I         _ai, F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_C0            R80, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R81, 0x174, CTRL_ALU(1)
    S_MOV_C0            R82, 0x168, CTRL_ALU(1)             ; w_ab_f16_va
    S_MOV_C0            R83, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R4,  0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x17c, CTRL_ALU(6)
    S_LDG_E             R58, R4, 16, CTRL_WR(4, 2)          ; B (bar 4)

    ; Thread coords (wait SR bars 0..3 = mask 15)
    S_SHF_R_U32_I       R61, R0, 5, CTRL_WAIT(15, 1)        ; warp_id (0..7)
    S_SHF_R_U32_I       R6,  R0, 3, CTRL_ALU(1)             ; row_ld (0..31)
    S_LOP3_I            R7,  R0, 7, LOP3_AND, CTRL_ALU(1)   ; c16 (0..7)
    S_ISETP_U32_I       CMP_LT, P2, R0, 128, CTRL_ALU(6)    ; P2 = (row_ld + 32 < 48)

    ; t_row0 = tb*64 + row_ld, t_row1 = t_row0 + 32 -> P0, P1 (wait B bar 4 = mask 16!)
    S_IMAD_I            R8, R59, 64, R6, CTRL_WAIT(16, 6)   ; t_row0
    S_IADD3_I           R9, R8,  32, RZ, CTRL_ALU(6)        ; t_row1
    S_ISETP_U32_R       CMP_LT, P0, R8, R58, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R9, R58, CTRL_ALU(1)

    ; k_start = sk * 512 (elements); c16*8 elements
    S_SHL_I             R10, R60, 9, CTRL_ALU(1)            ; sk * 512
    S_SHL_I             R11, R7,  3, CTRL_ALU(6)            ; c16 * 8
    S_IADD3_R           R10, R10, R11, RZ, CTRL_ALU(6)      ; k_elem = sk*512 + c16*8

    ; x_ptr (R80:81) = x_f16_va + (t_row0*5120 + k_elem)*2
    ; w_ptr (R82:83) = w_ab_f16_va + (row_ld*5120 + k_elem)*2
    S_IMAD_I            R12, R8, 5120, R10, CTRL_ALU(1)
    S_IMAD_I            R13, R6, 5120, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R80, R12, 2, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R82, R13, 2, R82, CTRL_ALU(1)

    ; 0-way store offset: s_x_st0 (R84) = row_ld*128 + ((c16 ^ swiz(row_ld)) << 4)
    ;   swiz(r) = (r & 7) ^ ((r & 8) >> 1)
    S_LOP3_I            R14, R6, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R15, R6, 1, CTRL_ALU(6)
    S_LOP3_I            R15, R15, 4, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R14, R14, R15, LOP3_XOR, CTRL_ALU(6) ; swiz(row_ld)
    S_LOP3_R            R14, R7,  R14, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R14, R14, 4, CTRL_ALU(1)
    S_SHL_I             R15, R6,  7, CTRL_ALU(6)
    S_IADD3_R           R84, R15, R14, RZ, CTRL_ALU(6)      ; s_x_st0 (0x0000..0x0FFF)
    S_IADD3_I           R85, R84, 0x2000, RZ, CTRL_ALU(6)   ; s_w_st0 (0x2000..0x2FFF)

    ; Zero W padding rows 48..63 in BOTH stages (Stage 0: +0x1000, Stage 1: +0x5000) ONCE!
    S_MOV_I             R32, 0, CTRL_ALU(1)
    S_MOV_I             R33, 0, CTRL_ALU(1)
    S_MOV_I             R34, 0, CTRL_ALU(1)
    S_MOV_I             R35, 0, CTRL_ALU(6)
    S_STS_128           R85, 0x1000, R32, CTRL_RD(0, 1), PRED_NP2
    S_STS_128           R85, 0x5000, R32, CTRL_RD(0, 2), PRED_NP2

    ; Warp coords (4x2): wm = warp_id >> 1 (0..3), wn = warp_id & 1 (0..1)
    S_SHF_R_U32_I       R16, R61, 1, CTRL_ALU(1)            ; wm (0..3)
    S_LOP3_I            R17, R61, 1, LOP3_AND, CTRL_ALU(1)  ; wn (0..1)
    S_LOP3_I            R18, R62, 3, LOP3_AND, CTRL_ALU(1)  ; lane & 3
    S_SHF_R_U32_I       R19, R62, 4, CTRL_ALU(1)            ; bit4
    S_LOP3_I            R20, R62, 12, LOP3_AND, CTRL_ALU(6) ; qp * 4
    S_IMAD_I            R18, R19, 4, R18, CTRL_ALU(6)       ; row_A (0..7)
    S_IMAD_I            R21, R20, 2, R18, CTRL_ALU(1)       ; row_B (0..31)
    S_IMAD_I            R22, R16, 16, R18, CTRL_ALU(6)      ; rx0 = wm*16 + row_A (0..55)
    S_IMAD_I            R23, R17, 32, R21, CTRL_ALU(6)      ; rw  = wn*32 + row_B (0..63)

    S_SHL_I             R86, R22, 7, CTRL_ALU(1)            ; s_x_rd0 = rx0 * 128
    S_SHL_I             R87, R23, 7, CTRL_ALU(1)            ; rw * 128
    S_LOP3_I            R88, R22, 7, LOP3_AND, CTRL_ALU(1)  ; swiz(rx0) = rx0 & 7 (since wm*16 has bit3=0!)
    S_LOP3_I            R89, R23, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R23, 1, CTRL_ALU(6)
    S_IADD3_I           R87, R87, 0x2000, RZ, CTRL_ALU(1)   ; s_w_rd0 = 0x2000 + rw*128
    S_LOP3_I            R24, R24, 4, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R89, R89, R24, LOP3_XOR, CTRL_ALU(1) ; swz_w = swiz(rw)

    S_MOV_I             R63, 1, CTRL_ALU(1)                 ; const 1
    S_MOV_I             R90, 0, CTRL_ALU(1)                 ; stage_off = 0
    S_MOV_I             R91, 0, CTRL_WAIT(1, 6)             ; iter = 0 (unpredicated wait zeroing STS bar 0!)

    ; Prologue: load iter=0 -> Stage 0 (bar 0 already waited unconditionally above!)
    S_LDG_E_128         R32, R80, 0,      CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R80, 327680, CTRL_WR(4, 1), PRED_P1
    S_LDG_E_128         R40, R82, 0,      CTRL_WR(5, 1)
    S_LDG_E_128         R44, R82, 327680, CTRL_WR(5, 2), PRED_P2

    S_MOV_I             R32, 0, CTRL_WAIT(16, 1), PRED_NP0
    S_MOV_I             R33, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R34, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R35, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R37, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R38, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R39, 0, CTRL_ALU(6), PRED_NP1

    S_STS_128           R84, 0x0000, R32, CTRL_RD(0, 1)
    S_STS_128           R84, 0x1000, R36, CTRL_RD(0, 1)
    S_STS_128           R85, 0x0000, R40, CTRL_RD_WAIT(1, 32, 1)
    S_STS_128           R85, 0x1000, R44, CTRL_RD(1, 2), PRED_P2

    S_IMAD_WIDE_U32_I   R80, R63, 128, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R82, R63, 128, R82, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(3, 6)

    ; ========================================================================
    ; Double-Buffered K-Loop (8 iters x BK=64 = 512 K_slice)
    ; ========================================================================
.absk_lp:
    S_ISETP_U32_I       CMP_LT, P4, R91, 7, CTRL_YLD(13)
    ; Prefetch iter+1 -> R32..R47 (bars 4 & 5) overlapped with 8x k8 HMMAs!
    S_BRA               .absk_nopf, PRED_NP4, CTRL_ALU(5)
    S_LDG_E_128         R32, R80, 0,      CTRL_WR(4, 1), PRED_P0
    S_LDG_E_128         R36, R80, 327680, CTRL_WR(4, 1), PRED_P1
    S_LDG_E_128         R40, R82, 0,      CTRL_WR(5, 1)
    S_LDG_E_128         R44, R82, 327680, CTRL_WR(5, 2), PRED_P2
.absk_nopf:

    ; Compute 8 k8 chunks from stage_off (R90) using bars 0..3 ONLY!
    P3_ABSK_LDS         0, 0,  0, 0
    P3_ABSK_LDS         1, 12, 1, 0

    %assign _k8 0
    %rep 8
        %if (_k8 & 1) == 0
            %assign _src 0
            %assign _wm  1
            %assign _rb  2
            %assign _pbuf 12
            %assign _pbar 1
            %assign _prwm 8
        %else
            %assign _src 12
            %assign _wm  2
            %assign _rb  3
            %assign _pbuf 0
            %assign _pbar 0
            %assign _prwm 4
        %endif

        %if _k8 == 7
            P3_HMMA_RC4 64, (_src+0), (_src+8),  CTRL_WAIT(_wm, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
            P3_HMMA_RC4 72, (_src+4), (_src+8),  CTRL_ALU(2),        CTRL_ALU(2)
            P3_HMMA_RC4 64, (_src+2), (_src+10), CTRL_ALU(2),        (CTRL_ALU(2) | CTRL_REUSE_B)
            P3_HMMA_RC4 72, (_src+6), (_src+10), CTRL_ALU(2),        CTRL_WR(3, 2)
        %elif _k8 == 6
            P3_HMMA_RC4 64, (_src+0), (_src+8),  CTRL_WAIT(_wm, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
            P3_HMMA_RC4 72, (_src+4), (_src+8),  CTRL_ALU(2),        CTRL_ALU(2)
            P3_HMMA_RC4 64, (_src+2), (_src+10), CTRL_ALU(2),        (CTRL_ALU(2) | CTRL_REUSE_B)
            P3_HMMA_RC4 72, (_src+6), (_src+10), CTRL_ALU(2),        CTRL_ALU(2)
        %else
            P3_HMMA_RC4 64, (_src+0), (_src+8),  CTRL_WAIT(_wm, 2), (CTRL_ALU(2) | CTRL_REUSE_B)
            P3_HMMA_RC4 72, (_src+4), (_src+8),  CTRL_ALU(2),        CTRL_ALU(2)
            P3_HMMA_RC4 64, (_src+2), (_src+10), CTRL_ALU(2),        (CTRL_ALU(2) | CTRL_REUSE_B)
            P3_HMMA_RC4 72, (_src+6), (_src+10), CTRL_ALU(2),        CTRL_RD(_rb, 2)
            ; Prefetch _k8 + 2 into the buffer just released on _rb!
            %if (_k8 & 1) == 0
                P3_ABSK_LDS (_k8+2), 0,  0, 4
            %else
                P3_ABSK_LDS (_k8+2), 12, 1, 8
            %endif
        %endif
        %assign _k8 (_k8 + 1)
    %endrep

    S_NOP               CTRL_WAIT(12, 1)                    ; wait HMMA rd bar 2 + wr bar 3!
    S_BRA               .absk_done, PRED_NP4, CTRL_ALU(5)

    ; Flip stage_off ^= 0x4000, wait prefetched LDG bars 4 & 5, store into new stage!
    S_LOP3_I            R90, R90, 0x4000, LOP3_XOR, CTRL_ALU(6)
    S_IADD3_R           R24, R84, R90, RZ, CTRL_ALU(1)
    S_IADD3_R           R25, R85, R90, RZ, CTRL_ALU(6)

    S_MOV_I             R32, 0, CTRL_WAIT(16, 1), PRED_NP0
    S_MOV_I             R33, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R34, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R35, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R36, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R37, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R38, 0, CTRL_ALU(1), PRED_NP1
    S_MOV_I             R39, 0, CTRL_ALU(6), PRED_NP1

    S_STS_128           R24, 0x0000, R32, CTRL_RD(0, 1)
    S_STS_128           R24, 0x1000, R36, CTRL_RD(0, 1)
    S_STS_128           R25, 0x0000, R40, CTRL_RD_WAIT(1, 32, 1)
    S_STS_128           R25, 0x1000, R44, CTRL_RD(1, 2), PRED_P2

    S_IMAD_WIDE_U32_I   R80, R63, 128, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R82, R63, 128, R82, CTRL_ALU(1)
    S_IADD3_I           R91, R91, 1,   RZ,  CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(3, 6)
    S_BRA               .absk_lp, PRED_PT, CTRL_ALU(5)

.absk_done:
    ; Ensure >=24c static tensor latency before reading R64..R79 in STG!
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    ; Epilogue: store R64..R79 -> partials_va[sk, t, col] ([10, 512, 48] f32, stride_sk=98304B, stride_t=192B)
    S_MOV_C0            R10, 0x160, CTRL_ALU(1)             ; partials_va
    S_MOV_C0            R11, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R60, 98304, R10, CTRL_ALU(1)   ; &partials[sk, 0, 0]

    S_SHF_R_U32_I       R16, R61, 1, CTRL_ALU(1)            ; wm (0..3)
    S_LOP3_I            R17, R61, 1, LOP3_AND, CTRL_ALU(1)  ; wn (0..1)
    S_LOP3_I            R18, R62, 1, LOP3_AND, CTRL_ALU(1)  ; lane & 1
    S_SHF_R_U32_I       R19, R62, 4, CTRL_ALU(1)            ; bit4
    S_LOP3_I            R20, R62, 12, LOP3_AND, CTRL_ALU(1) ; qp * 4
    S_LOP3_I            R21, R62, 2,  LOP3_AND, CTRL_ALU(6) ; lane & 2
    S_IMAD_I            R18, R19, 4, R18, CTRL_ALU(1)       ; row_c0 (0,1,4,5)
    S_IMAD_I            R20, R20, 2, R21, CTRL_ALU(6)       ; col_c0 (0,2,8,10,16,18,24,26)

    S_IMAD_I            R22, R59, 64, R18, CTRL_ALU(1)      ; tb*64 + row_c0
    S_IMAD_I            R23, R17, 32, R20, CTRL_ALU(6)      ; col = wn*32 + col_c0
    S_IMAD_I            R22, R16, 16, R22, CTRL_ALU(1)      ; t0_base = tb*64 + wm*16 + row_c0
    S_ISETP_U32_I       CMP_LT, P3, R23, 48, CTRL_ALU(6)    ; P3 = (col < 48) -> guards BOTH +0 and +16!
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)            ; col * 4

    P3_ABSK_EP_ROW      abep0, 0,  64, 0
    P3_ABSK_EP_ROW      abep1, 2,  66, 0
    P3_ABSK_EP_ROW      abep2, 8,  72, 0
    P3_ABSK_EP_ROW      abep3, 10, 74, 0

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 2. k_ab_gates_sk10_reduce_sm70
;    Reduces 10 FP32 partials [10, 512, 48] + Kahan-exact softplus/exp/sigmoid
;    -> writes sa[t, vh]=g, sa[t, vh+32]=log2_g, sb[t, vh]=beta!
;    grid = (ceil(B/4), 1, 1), block = 128 (4 warps = 4 tokens/CTA), regs = 48, smem = 0x400
; ============================================================================
align 256
k_ab_gates_sk10_reduce_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)       ; vh (0..23 active)

    S_MOV_C0            R4,  0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x18c, CTRL_ALU(6)
    S_LDG_E             R6,  R4, 16, CTRL_WR(3, 2)          ; B (bar 3)

    S_SHF_R_U32_I       R3,  R0, 5, CTRL_WAIT(15, 6)        ; warp_id (0..3)
    S_IMAD_I            R7,  R1, 4, R3, CTRL_ALU(6)         ; t = cta*4 + warp_id
    S_ISETP_U32_R       CMP_GE, P0, R7, R6, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P1, R2, 24, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    ; Load base pointers
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; partials_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; acoef_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; dt_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    ; p_ptr (R8:9) = partials_va + (t*48 + vh)*4  (beta is +96B; next split is +98304B!)
    S_IMAD_I            R14, R7, 48, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R2,  4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R2,  4, R12, CTRL_ALU(6)

    S_LDG_E             R18, R10, 0, CTRL_WR(4, 1)          ; A[vh] (bar 4)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 1)          ; dt[vh] (bar 4)

    ; Sum 10 splits (unrolled in 5 pairs, double-buffered bars 0 & 1!)
    S_LDG_E             R20, R8, (0*98304 + 0),  CTRL_WR(0, 1)
    S_LDG_E             R21, R8, (0*98304 + 96), CTRL_WR(0, 1)
    S_LDG_E             R22, R8, (1*98304 + 0),  CTRL_WR(1, 1)
    S_LDG_E             R23, R8, (1*98304 + 96), CTRL_WR(1, 2)

    S_FADD_R            R34, R20, R22, CTRL_WAIT(3, 1)      ; sum_a = s0 + s1
    S_FADD_R            R35, R21, R23, CTRL_ALU(6)          ; sum_b = s0 + s1

    %assign _sp 2
    %rep 4
        S_LDG_E         R20, R8, ((_sp+0)*98304 + 0),  CTRL_WR(0, 1)
        S_LDG_E         R21, R8, ((_sp+0)*98304 + 96), CTRL_WR(0, 1)
        S_LDG_E         R22, R8, ((_sp+1)*98304 + 0),  CTRL_WR(1, 1)
        S_LDG_E         R23, R8, ((_sp+1)*98304 + 96), CTRL_WR(1, 2)
        S_FADD_R        R34, R34, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R35, R35, R21, CTRL_ALU(6)
        S_FADD_R        R34, R34, R22, CTRL_WAIT(2, 1)
        S_FADD_R        R35, R35, R23, CTRL_ALU(6)
        %assign _sp (_sp + 2)
    %endrep

    ; Wait A[vh] & dt[vh] (bar 4 = mask 16) -> compute Kahan-exact gates!
    S_NOP               CTRL_WAIT(16, 1)
    P3_KAHAN_GATES      R34, R35, R18, R19, R16, R24, R17, R20, R21, R22, R23

    ; Store sa[t, vh]=g (R24), sa[t, vh+32]=log2_g (R16), sb[t, vh]=beta (R17)
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)             ; sa_va
    S_MOV_C0            R27, 0x164, CTRL_ALU(1)
    S_MOV_C0            R28, 0x168, CTRL_ALU(1)             ; sb_va
    S_MOV_C0            R29, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R15, R7, 64, R2, CTRL_ALU(6)        ; t*64 + vh
    S_IMAD_WIDE_U32_I   R26, R15, 4, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R15, 4, R28, CTRL_ALU(6)

    S_STG_E             R28, 0,   R17, CTRL_RD(5, 1)        ; sb[t, vh] = beta
    S_STG_E             R26, 0,   R24, CTRL_RD(5, 1)        ; sa[t, vh] = g
    S_STG_E             R26, 128, R16, CTRL_RD(5, 2)        ; sa[t, vh+32] = log2_g
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3. k_alpha_beta_b8_f16_sm70
;    48-CTA permanent FP16 alpha + beta + Kahan-exact softplus/exp/sigmoid
;    -> writes sa[t, vh]=g, sa[t, vh+32]=log2(g), sb[t, vh]=beta, AND optional
;       gb_log[curr_slot & 1, t, vh / 24+vh] for --dflash2 Mechanism-D!
;    100% coalesced 16B LDG.E.128 (zero scalar Q8_0 decode), max GP <= R40!
;    grid = (48, 1, 1), block = 128 (4 warps = 4 tokens/CTA), regs = 48, smem = 0x400
; ============================================================================
align 256
k_alpha_beta_b8_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; 0..47
    S_S2R               R3, SR_LANEID,  CTRL_WR(2, 1)       ; lane (0..31)
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x19c, CTRL_ALU(6)
    S_LDG_E             R12, R10, 16, CTRL_WR(3, 2)         ; B (bar 3)

    ; vh (R1) = cta >> 1 (0..23), t (R13) = (cta & 1)*4 + (tid >> 5) (0..7)
    S_SHF_R_U32_I       R2,  R0, 5, CTRL_WAIT(7, 1)         ; warp_id (0..3)
    S_LOP3_I            R13, R1, 1, LOP3_AND, CTRL_ALU(1)   ; t_grp (0..1)
    S_SHF_R_U32_I       R1,  R1, 1, CTRL_ALU(6)             ; vh (0..23)
    S_IMAD_I            R13, R13, 4, R2, CTRL_ALU(6)        ; t (0..7)

    S_ISETP_U32_R       CMP_GE, P0, R13, R12, CTRL_WAIT_YLD(8, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Base pointers: each lane owns 8 contiguous FP16 elements (16B) per 256-elem step!
    ;   wa_ptr (R4:5) = w_alpha_f16_va + vh*10240 + lane*16
    ;   wb_ptr (R6:7) = w_beta_f16_va  + vh*10240 + lane*16
    ;   x_ptr  (R8:9) = x_f16_va       + t *10240 + lane*16
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)
    S_MOV_C0            R9, 0x184, CTRL_ALU(1)
    S_SHL_I             R14, R3, 4, CTRL_ALU(6)             ; lane * 16B

    S_IMAD_I            R15, R1,  10240, R14, CTRL_ALU(1)   ; vh*10240 + lane*16
    S_IMAD_I            R14, R13, 10240, R14, CTRL_ALU(6)   ; t *10240 + lane*16
    S_IMAD_WIDE_U32_I   R4,  R15, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R15, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 1, R8, CTRL_ALU(1)

    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)          ; acc_a0
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)          ; acc_a1
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1)          ; acc_b0
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(1)          ; acc_b1
    S_MOV_I             R12, 0, CTRL_ALU(1)                 ; iter = 0..19
    S_MOV_I             R40, 1, CTRL_ALU(6)                 ; const 1 for IMAD.WIDE step

.ab8f_lp:
    S_LDG_E_128         R16, R8, 0, CTRL_WR(0, 1)           ; 8 FP16 X (bar 0, cached!)
    S_LDG_E_128_EF      R20, R4, 0, CTRL_WR(1, 1)           ; 8 FP16 W_alpha (bar 1, streaming)
    S_LDG_E_128_EF      R24, R6, 0, CTRL_WR(2, 2)           ; 8 FP16 W_beta  (bar 2, streaming)

    ; Wait X (bar 0) -> unpack 8 FP16 X -> R28..R35 (9c HADD2.F32 latency hidden!)
    S_F16_TO_F32_H0     R28, R16, CTRL_WAIT(1, 1)           ; X0
    S_F16_TO_F32_H1     R29, R16, CTRL_ALU(1)               ; X1
    S_F16_TO_F32_H0     R30, R17, CTRL_ALU(1)               ; X2
    S_F16_TO_F32_H1     R31, R17, CTRL_ALU(1)               ; X3
    S_F16_TO_F32_H0     R32, R18, CTRL_ALU(1)               ; X4
    S_F16_TO_F32_H1     R33, R18, CTRL_ALU(1)               ; X5
    S_F16_TO_F32_H0     R34, R19, CTRL_ALU(1)               ; X6
    S_F16_TO_F32_H1     R35, R19, CTRL_ALU(1)               ; X7

    ; Wait W_alpha (bar 1) -> unpack Wa0..Wa3 into R16..R19
    S_F16_TO_F32_H0     R16, R20, CTRL_WAIT(2, 1)           ; Wa0
    S_F16_TO_F32_H1     R17, R20, CTRL_ALU(1)               ; Wa1
    S_F16_TO_F32_H0     R18, R21, CTRL_ALU(1)               ; Wa2
    S_F16_TO_F32_H1     R19, R21, CTRL_ALU(1)               ; Wa3

    ; Wait W_beta (bar 2) -> unpack Wb0..Wb3 into R10, R11, R14, R15
    S_F16_TO_F32_H0     R10, R24, CTRL_WAIT(4, 1)           ; Wb0
    S_F16_TO_F32_H1     R11, R24, CTRL_ALU(1)               ; Wb1
    S_F16_TO_F32_H0     R14, R25, CTRL_ALU(1)               ; Wb2
    S_F16_TO_F32_H1     R15, R25, CTRL_ALU(2)               ; Wb3 (2c -> Wa0 ready at +9c!)

    ; Interleaved FFMA + Wa4..Wa7 / Wb4..Wb7 unpack (every HADD2 >= 9c, every FFMA >= 6c!)
    S_FFMA_R            R36, R28, R16, R36, CTRL_ALU(1)     ; acc_a0 += X0 * Wa0
    S_FFMA_R            R37, R29, R17, R37, CTRL_ALU(1)     ; acc_a1 += X1 * Wa1
    S_F16_TO_F32_H0     R20, R22, CTRL_ALU(1)               ; Wa4
    S_F16_TO_F32_H1     R21, R22, CTRL_ALU(1)               ; Wa5
    S_FFMA_R            R38, R28, R10, R38, CTRL_ALU(1)     ; acc_b0 += X0 * Wb0
    S_FFMA_R            R39, R29, R11, R39, CTRL_ALU(1)     ; acc_b1 += X1 * Wb1
    S_FFMA_R            R36, R30, R18, R36, CTRL_ALU(1)     ; acc_a0 += X2 * Wa2
    S_FFMA_R            R37, R31, R19, R37, CTRL_ALU(1)     ; acc_a1 += X3 * Wa3
    S_F16_TO_F32_H0     R24, R23, CTRL_ALU(1)               ; Wa6
    S_F16_TO_F32_H1     R25, R23, CTRL_ALU(1)               ; Wa7
    S_FFMA_R            R38, R30, R14, R38, CTRL_ALU(1)     ; acc_b0 += X2 * Wb2
    S_FFMA_R            R39, R31, R15, R39, CTRL_ALU(1)     ; acc_b1 += X3 * Wb3
    S_FFMA_R            R36, R32, R20, R36, CTRL_ALU(1)     ; acc_a0 += X4 * Wa4
    S_FFMA_R            R37, R33, R21, R37, CTRL_ALU(1)     ; acc_a1 += X5 * Wa5
    S_F16_TO_F32_H0     R10, R26, CTRL_ALU(1)               ; Wb4
    S_F16_TO_F32_H1     R11, R26, CTRL_ALU(1)               ; Wb5
    S_F16_TO_F32_H0     R14, R27, CTRL_ALU(1)               ; Wb6
    S_F16_TO_F32_H1     R15, R27, CTRL_ALU(1)               ; Wb7
    S_FFMA_R            R36, R34, R24, R36, CTRL_ALU(1)     ; acc_a0 += X6 * Wa6
    S_FFMA_R            R37, R35, R25, R37, CTRL_ALU(1)     ; acc_a1 += X7 * Wa7
    ; Advance pointers by 512 B (256 FP16 elems) after all LDG bars 0..2 completed -> zero MIO WAR!
    S_IMAD_WIDE_U32_I   R4,  R40, 512, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R40, 512, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R40, 512, R8, CTRL_ALU(1)
    S_FFMA_R            R38, R32, R10, R38, CTRL_ALU(1)     ; acc_b0 += X4 * Wb4
    S_FFMA_R            R39, R33, R11, R39, CTRL_ALU(1)     ; acc_b1 += X5 * Wb5
    S_IADD3_I           R12, R12, 1, RZ, CTRL_ALU(4)        ; iter++
    S_FFMA_R            R38, R34, R14, R38, CTRL_ALU(1)     ; acc_b0 += X6 * Wb6
    S_FFMA_R            R39, R35, R15, R39, CTRL_ALU(1)     ; acc_b1 += X7 * Wb7
    S_ISETP_U32_I       CMP_LT, P1, R12, 20, CTRL_YLD(13)
    S_BRA               .ab8f_lp, PRED_P1, CTRL_ALU(5)

    ; Merge dual accumulators + interleaved 32-lane warp reduction (5 steps)
    S_FADD_R            R34, R36, R37, CTRL_ALU(1)          ; lane raw_a
    S_FADD_R            R35, R38, R39, CTRL_ALU(6)          ; lane raw_b

    %assign _absh 16
    %rep 5
        S_SHFL_BFLY     R20, R34, _absh, CTRL_WR(0, 1)
        S_SHFL_BFLY     R21, R35, _absh, CTRL_WR(1, 4)
        S_FADD_R        R34, R34, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R35, R35, R21, CTRL_WAIT(2, 6)
        %assign _absh (_absh >> 1)
    %endrep

    ; Only lane 0 computes Kahan gates and stores sa, sb, and optional gb_log
    S_ISETP_U32_I       CMP_NE, P2, R3, 0, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sa_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sb_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x188, CTRL_ALU(1)             ; acoef_va
    S_MOV_C0            R9,  0x18c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)             ; dt_va
    S_MOV_C0            R11, 0x194, CTRL_ALU(1)
    S_MOV_C0            R28, 0x1a0, CTRL_ALU(1)             ; gb_log_va
    S_MOV_C0            R29, 0x1a4, CTRL_ALU(6)

    S_IMAD_I            R12, R13, 64, R1, CTRL_ALU(6)       ; t*64 + vh
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R12, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R1,  4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R1,  4, R10, CTRL_ALU(6)

    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)          ; A[vh] (bar 0)
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)          ; dt[vh] (bar 0)

    S_NOP               CTRL_WAIT(1, 1)
    P3_KAHAN_GATES      R34, R35, R18, R19, R16, R24, R17, R20, R21, R22, R23

    S_STG_E             R6, 0,   R17, CTRL_RD(5, 1)         ; sb[t, vh] = beta
    S_STG_E             R4, 0,   R24, CTRL_RD(5, 1)         ; sa[t, vh] = g
    S_STG_E             R4, 128, R16, CTRL_RD(5, 2)         ; sa[t, vh+32] = log2(g)

    ; Optional --dflash2 Mechanism-D gb_log[curr_slot & 1, t, 0..47] store (g @ vh, beta @ 24+vh)
    S_LOP3_R            R25, R28, R29, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R25, 0, CTRL_YLD(13)
    S_BRA               .ab8f_done, PRED_P3, CTRL_ALU(5)

    S_MOV_C0            R10, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x19c, CTRL_ALU(6)
    S_LDG_E             R30, R10, 36, CTRL_WR(4, 2)         ; curr_slot (bar 4)
    S_LOP3_I            R30, R30, 1, LOP3_AND, CTRL_WAIT(16, 6) ; curr_slot & 1
    S_IMAD_I            R26, R30, 384, RZ, CTRL_ALU(6)      ; slot * 8 * 48
    S_IMAD_I            R26, R13, 48, R26, CTRL_ALU(6)      ; + t * 48
    S_IADD3_R           R26, R26, R1, RZ,  CTRL_ALU(6)      ; + vh
    S_IMAD_WIDE_U32_I   R28, R26, 4, R28,  CTRL_ALU(6)
    S_STG_E             R28, 0,  R24, CTRL_RD(5, 1)         ; gb_log[slot, t, vh] = g
    S_STG_E             R28, 96, R17, CTRL_RD(5, 2)         ; gb_log[slot, t, 24+vh] = beta

.ab8f_done:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; Pillar P3-3 + P3-7: Lightweight 2-KV-Head K-Norm/RoPE64 + Br=32 2-CTA/SM
;                     D=256 Gated FlashAttention-2 v2 w/ Fused Q-Norm/RoPE64
;
; Kernels:
;   1. k_kv_norm_rope_256_sm70:
;        Replaces full 14-head k_qk_norm_rope_kv_256_batch_q38 during prefill.
;        grid = (2, ceil(B/4), 1), block = 128 (4 warps = 4 tokens/CTA),
;        regs = 48, smem = 0x400.
;   2. k_attn_gate_256_fa2_v2_32_sm70:
;        Split-Q Br=32, Bc=32, D=256, 4 warps (1 warp = 8x256),
;        grid = (12, ceil(B/32), 1), block = 128,
;        regs = 128 (max GP <= R123), smem = 0x8000 (32.00 KB -> 2 CTAs/SM!).
;        - 0-way 16B swizzle: c16 ^ ((r & 7) ^ ((r & 8) >> 1))
;        - 0-way 8B RR swizzle for V: u8 ^ ((r & 1) | ((r & 2) << 2))
;        - 0-way 8B swizzle for P: u8 ^ (r & 2) ^ ((r & 4) >> 2)
;        - Paired reverse-causal CTA mapping (exact bijection for all B >= 1)
;        - Fused Phase-1 Q-Norm(256) + RoPE64 + *0.0625f + SHFL_BFLY(1) pack
;        - Fused epilogue * sigmoid(gate) -> FP16 out_f16
; ============================================================================

global k_kv_norm_rope_256_sm70
global k_attn_gate_256_fa2_v2_32_sm70

; ============================================================================
; 1. k_kv_norm_rope_256_sm70
;    c0[0x160] u64 k_f32_va       ([B, 512] f32)
;    c0[0x168] u64 v_f32_va       ([B, 512] f32)
;    c0[0x170] u64 kv_k_f16_va    ([max_seq, 2, 256] f16)
;    c0[0x178] u64 kv_v_f16_va    ([max_seq, 2, 256] f16)
;    c0[0x180] u64 k_norm_va      ([256] f32)
;    c0[0x188] u64 rope_cos_va    ([max_seq, 32] f32)
;    c0[0x190] u64 rope_sin_va    ([max_seq, 32] f32)
;    c0[0x198] u64 state_va       ([+0]=start_pos, [+16]=B)
; ============================================================================
align 256
k_kv_norm_rope_256_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; kh (0..1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t_blk
    S_MOV_C0            R4, 0x198, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x19c, CTRL_ALU(6)

    S_LDG_E             R6, R4, 0,  CTRL_WR(3, 1)           ; start_pos
    S_LDG_E             R7, R4, 16, CTRL_WR(3, 2)           ; B

    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(1, 1)          ; warp_id (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane (0..31)
    S_IMAD_I            R2, R2, 4, R3, CTRL_WAIT(4, 6)      ; t = ctaid.y*4 + warp_id

    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_WAIT_YLD(8, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; pos (R6) = start_pos + t
    S_IADD3_R           R6, R6, R2, RZ, CTRL_ALU(6)

    ; Load cos[pos, lane] (R32) & sin[pos, lane] (R33)
    S_MOV_C0            R38, 0x188, CTRL_ALU(1)
    S_MOV_C0            R39, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x190, CTRL_ALU(1)
    S_MOV_C0            R41, 0x194, CTRL_ALU(6)
    S_IMAD_I            R12, R6, 32, R0, CTRL_ALU(6)        ; pos*32 + lane
    S_IMAD_WIDE_U32_I   R38, R12, 4, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R12, 4, R40, CTRL_ALU(6)
    S_LDG_E             R32, R38, 0, CTRL_WR(4, 1)          ; cos (bar 4)
    S_LDG_E             R33, R40, 0, CTRL_WR(4, 2)          ; sin (bar 4)

    ; Load K[t, kh*256 + lane + k*32] (R16..R23) & k_norm (R24..R31)
    S_MOV_C0            R8,  0x160, CTRL_ALU(1)             ; k_f32_va
    S_MOV_C0            R9,  0x164, CTRL_ALU(1)
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)             ; v_f32_va
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; k_norm_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)

    S_IMAD_I            R14, R2, 512, R0, CTRL_WAIT(2, 6)
    S_IMAD_I            R14, R1, 256, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)       ; k_src
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(1)       ; v_src
    S_IMAD_WIDE_U32_I   R12, R0,  4, R12, CTRL_ALU(6)       ; k_norm

    %assign _k 0
    %rep 8
        S_LDG_E         (16+_k), R8,  (_k*128), CTRL_WR(0, 1)
        S_LDG_E         (24+_k), R12, (_k*128), CTRL_WR(1, 1)
        %assign _k (_k + 1)
    %endrep

    ; RMSNorm(256, eps=1e-6) on K
    S_FMUL_R            R34, R16, R16, CTRL_WAIT(1, 6)
    S_FFMA_R            R34, R17, R17, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R18, R18, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R19, R19, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R20, R20, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R21, R21, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R22, R22, R34, CTRL_ALU(6)
    S_FFMA_R            R34, R23, R23, R34, CTRL_ALU(6)
    P3_WARP_SUM_F32     R34, R35
    S_FMUL_I            R34, R34, F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R34, R34, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R34, R34, CTRL_WR(0, 4)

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

    ; Split-half RoPE64 on K (R16, R17)
    S_FMUL_R            R36, R16, R32, CTRL_WAIT(16, 1)
    S_FMUL_R            R37, R16, R33, CTRL_ALU(6)
    S_FFMA_NEGA_R       R16, R17, R33, R36, CTRL_ALU(1)
    S_FFMA_R            R17, R17, R32, R37, CTRL_ALU(6)

    ; Overlap V load into R24..R31 (bar 4)
    %assign _k 0
    %rep 8
        S_LDG_E         (24+_k), R10, (_k*128), CTRL_WR(4, 1)
        %assign _k (_k + 1)
    %endrep

    ; Compute kv_k_f16 & kv_v_f16 destination pointers
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; kv_k_f16_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)             ; kv_v_f16_va
    S_MOV_C0            R13, 0x17c, CTRL_ALU(6)
    S_IMAD_I            R15, R6, 512, R0, CTRL_ALU(6)
    S_IMAD_I            R15, R1, 256, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R15, 2, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R15, 2, R12, CTRL_ALU(6)

    ; Convert K[0..7] -> FP16 & STG.E.U16
    S_F2F_F16_F32       R16, R16, CTRL_WR(0, 1)
    S_F2F_F16_F32       R17, R17, CTRL_WR(1, 1)
    S_F2F_F16_F32       R18, R18, CTRL_WR(2, 1)
    S_F2F_F16_F32       R19, R19, CTRL_WR(3, 4)
    S_STG_E_U16         R8, 0,   R16, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R8, 64,  R17, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R8, 128, R18, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R8, 192, R19, CTRL_RD_WAIT(5, 8, 2)

    S_F2F_F16_F32       R20, R20, CTRL_WR(0, 1)
    S_F2F_F16_F32       R21, R21, CTRL_WR(1, 1)
    S_F2F_F16_F32       R22, R22, CTRL_WR(2, 1)
    S_F2F_F16_F32       R23, R23, CTRL_WR(3, 4)
    S_STG_E_U16         R8, 256, R20, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R8, 320, R21, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R8, 384, R22, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R8, 448, R23, CTRL_RD_WAIT(5, 8, 2)

    ; Wait V load (bar 4) -> convert V[0..7] -> FP16 & STG.E.U16
    S_F2F_F16_F32       R24, R24, CTRL_WR_WAIT(0, 16, 1)
    S_F2F_F16_F32       R25, R25, CTRL_WR(1, 1)
    S_F2F_F16_F32       R26, R26, CTRL_WR(2, 1)
    S_F2F_F16_F32       R27, R27, CTRL_WR(3, 4)
    S_STG_E_U16         R12, 0,   R24, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R12, 64,  R25, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R12, 128, R26, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R12, 192, R27, CTRL_RD_WAIT(5, 8, 2)

    S_F2F_F16_F32       R28, R28, CTRL_WR(0, 1)
    S_F2F_F16_F32       R29, R29, CTRL_WR(1, 1)
    S_F2F_F16_F32       R30, R30, CTRL_WR(2, 1)
    S_F2F_F16_F32       R31, R31, CTRL_WR(3, 4)
    S_STG_E_U16         R12, 256, R28, CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_U16         R12, 320, R29, CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_U16         R12, 384, R30, CTRL_RD_WAIT(5, 4, 1)
    S_STG_E_U16         R12, 448, R31, CTRL_RD_WAIT(5, 8, 2)

    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; Helper macros for k_attn_gate_256_fa2_v2_32_sm70
; ============================================================================
%macro P3_FA2_MASK4 5
    ; args: q_pos_reg, s0, s1, s4, s5 (uses R6..R9 = k_col_0,1,4,5 and R10 = -1e20f)
    S_ISETP_U32_R       CMP_GT, P0, R6, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P1, R7, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R8, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R9, %1, CTRL_YLD(13)
    S_FSEL_R            %2, R10, %2, P0, CTRL_ALU(1)
    S_FSEL_R            %3, R10, %3, P1, CTRL_ALU(1)
    S_FSEL_R            %4, R10, %4, P2, CTRL_ALU(1)
    S_FSEL_R            %5, R10, %5, P3, CTRL_ALU(6)
%endmacro

%macro P3_FA2_SOFTMAX_ROW 7
    ; args: s0, s1, s4, s5, m_reg, l_reg, o_row_off (0 for r0, 2 for r2)
    ; Reduces across 8 lanes sharing same row via SHFL.BFLY(2, 4, 8)
    ; Rescales all 32 O regs (db=0..7) for that row by alpha = exp2((m_old-m_new)*LOG2E)
    S_FMAX_R            R0, %1, %2, CTRL_ALU(1)
    S_FMAX_R            R1, %3, %4, CTRL_ALU(6)
    S_FMAX_R            R0, R0, R1, CTRL_ALU(6)
    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 4, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R1, R0, 8, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_FMAX_R            R0, R0, %5, CTRL_ALU(6)             ; m_new

    S_FSUB_R            R2, %5, R0, CTRL_ALU(1)             ; m_old - m_new
    S_FSUB_R            %1, %1, R0, CTRL_ALU(1)
    S_FSUB_R            %2, %2, R0, CTRL_ALU(1)
    S_FSUB_R            %3, %3, R0, CTRL_ALU(1)
    S_FSUB_R            %4, %4, R0, CTRL_ALU(3)

    S_MOV_I             R3, F32_NEG_150, CTRL_ALU(1)
    S_FMUL_I            R2, R2, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %1, %1, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %2, %2, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, F32_LOG2E, CTRL_ALU(3)

    S_FMAX_R            R2, R2, R3, CTRL_ALU(1)
    S_FMAX_R            %1, %1, R3, CTRL_ALU(1)
    S_FMAX_R            %2, %2, R3, CTRL_ALU(1)
    S_FMAX_R            %3, %3, R3, CTRL_ALU(1)
    S_FMAX_R            %4, %4, R3, CTRL_ALU(6)

    S_MUFU              MUFU_EX2, R2, R2, CTRL_WR(0, 1)     ; alpha (bar 0)
    S_MUFU              MUFU_EX2, %1, %1, CTRL_WR(1, 1)     ; p0 (bar 1)
    S_MUFU              MUFU_EX2, %2, %2, CTRL_WR(2, 1)     ; p1 (bar 2)
    S_MUFU              MUFU_EX2, %3, %3, CTRL_WR(3, 1)     ; p4 (bar 3)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(4, 2)     ; p5 (bar 4)

    S_MOV_R             %5, R0, CTRL_WAIT(1, 1)             ; m = m_new (wait alpha bar 0)
    S_FMUL_R            %6, %6, R2, CTRL_ALU(1)             ; l *= alpha
    %assign _db 0
    %rep 8
        %assign _ob (56 + _db*8 + (%7))
        S_FMUL_R        (_ob+0), (_ob+0), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+1), (_ob+1), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+4), (_ob+4), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+5), (_ob+5), R2, CTRL_ALU(1)
        %assign _db (_db + 1)
    %endrep

    S_FADD_R            R4, %1, %2, CTRL_WAIT(6, 1)
    S_FADD_R            R5, %3, %4, CTRL_WAIT(24, 6)
    S_FADD_R            R4, R4, R5, CTRL_ALU(6)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R5, R4, 4, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R5, R4, 8, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_FADD_R            %6, %6, R4, CTRL_ALU(6)
%endmacro

%macro P3_FA2_PV_HALF 1
    ; args: k4_p_base (0 for half 0, 4 for half 1)
    ; Computes O[8, 256] += P[8, 16] @ V_half[16, 256] (4 K-steps of 4!)
    ; Uses R0..R1 (P), R2..R9 (V db=0..3), R10..R17 (V db=4..7), R18 (p_addr)
    ; Persistent: R33=v_lds_even, R34=v_lds_odd, R35=p_lds_base, R36=p_swz_mask
    %assign _k4v 0
    %rep 4
        %assign _k4p ((%1) + _k4v)
        %assign _vo  (_k4v * 2048)

        ; Compute swizzled smem_P address: p_lds_base + ((_k4p ^ p_swz_mask) << 3)
        S_LOP3_I        R18, R36, _k4p, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R18, R18, 3, CTRL_ALU(6)
        S_IADD3_R       R18, R35, R18, RZ, CTRL_ALU(6)

        ; Load P (R0:R1) and V db=0..3 (R2..R9) into bar 0 (wait bar 2 = mask 4 if _k4v > 0)
        %if _k4v == 0
            S_LDS_64    R0, R18, 0, CTRL_WR(0, 1)
        %else
            S_LDS_64    R0, R18, 0, CTRL_WR_WAIT(0, 4, 1)
        %endif
        S_LDS_64        R2, R33, (_vo + 0),   CTRL_WR(0, 1)
        S_LDS_64        R4, R34, (_vo + 0),   CTRL_WR(0, 1)
        S_LDS_64        R6, R33, (_vo + 128), CTRL_WR(0, 1)
        S_LDS_64        R8, R34, (_vo + 128), CTRL_WR(0, 2)

        ; Overlap V db=4..7 (R10..R17) into bar 1 (wait bar 2 already done above!)
        S_LDS_64        R10, R33, (_vo + 256), CTRL_WR(1, 1)
        S_LDS_64        R12, R34, (_vo + 256), CTRL_WR(1, 1)
        S_LDS_64        R14, R33, (_vo + 384), CTRL_WR(1, 1)
        S_LDS_64        R16, R34, (_vo + 384), CTRL_WR(1, 2)

        ; HMMA db=0..3 (wait bar 0 = mask 1)
        P3_HMMA_RR4     56,  0, 2, CTRL_WAIT(1, 2), CTRL_ALU(2)
        P3_HMMA_RR4     64,  0, 4, CTRL_ALU(2),     CTRL_ALU(2)
        P3_HMMA_RR4     72,  0, 6, CTRL_ALU(2),     CTRL_ALU(2)
        P3_HMMA_RR4     80,  0, 8, CTRL_ALU(2),     CTRL_ALU(2)

        ; HMMA db=4..7 (wait bar 1 = mask 2)
        ; Put CTRL_RD(2, 2) on last HMMA of _k4v < 3 so next iter waits R0..R17 safely!
        ; On _k4v == 3, put CTRL_WR(3, 2) to track O completion without rd_bar WAR!
        P3_HMMA_RR4     88,  0, 10, CTRL_WAIT(2, 2), CTRL_ALU(2)
        P3_HMMA_RR4     96,  0, 12, CTRL_ALU(2),     CTRL_ALU(2)
        P3_HMMA_RR4     104, 0, 14, CTRL_ALU(2),     CTRL_ALU(2)
        %if _k4v < 3
            P3_HMMA_RR4 112, 0, 16, CTRL_ALU(2),     CTRL_RD(2, 2)
        %else
            P3_HMMA_RR4 112, 0, 16, CTRL_ALU(2),     CTRL_WR(3, 2)
        %endif
        %assign _k4v (_k4v + 1)
    %endrep
%endmacro

%macro P3_FA2_EP_ROW 4
    ; args: lbl, row_delta (0 or 2), o_row_off (0 or 2), inv_l_reg
    ; Uses: R22=h, R54=B, R55=q_row_0, R19=d_base, R14:R15=out_va, R16:R17=qg_va
    S_IADD3_I           R8, R55, %2, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R8, R54, CTRL_YLD(13)
    S_BRA               .%1_skip, PRED_NP0, CTRL_ALU(5)

    ; out_ptr (R10:R11) = out_va + ((t*3072 + h*256 + d_base) * 2)
    ; gate_ptr (R12:R13) = qg_va + ((t*6144 + h*512 + 256 + d_base) * 4)
    S_IMAD_I            R9,  R8,  3072, R19, CTRL_ALU(1)
    S_IMAD_I            R18, R8,  6144, R19, CTRL_ALU(6)
    S_IMAD_I            R9,  R22, 256,  R9,  CTRL_ALU(1)
    S_IMAD_I            R18, R22, 512,  R18, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 256,  RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9,  2, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R18, 4, R16, CTRL_ALU(6)

    %assign _db 0
    %rep 8
        %assign _ob (56 + _db*8 + (%3))
        ; Load 4 gate floats: d_base+{0,1} and d_base+{4,5}
        S_LDG_E_64      R4, R12, (_db*128 + 0),  CTRL_WR(5, 1)
        S_LDG_E_64      R6, R12, (_db*128 + 16), CTRL_WR(5, 2)

        ; Normalize O / l
        %if _db == 0
            S_FMUL_R    R0, (_ob+0), %4, CTRL_ALU(1)
        %else
            S_FMUL_R    R0, (_ob+0), %4, CTRL_WAIT(16, 1)
        %endif
        S_FMUL_R        R1, (_ob+1), %4, CTRL_ALU(1)
        S_FMUL_R        R2, (_ob+4), %4, CTRL_ALU(1)
        S_FMUL_R        R3, (_ob+5), %4, CTRL_ALU(6)

        ; sigmoid(gate) = 1 / (1 + exp2(-gate * LOG2E))
        S_FMUL_I        R4, R4, F32_NEG_LOG2E, CTRL_WAIT(32, 1)
        S_FMUL_I        R5, R5, F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R6, R6, F32_NEG_LOG2E, CTRL_ALU(1)
        S_FMUL_I        R7, R7, F32_NEG_LOG2E, CTRL_ALU(6)
        S_MUFU          MUFU_EX2, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_EX2, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_EX2, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_EX2, R7, R7, CTRL_WR(3, 4)
        S_FADD_I        R4, R4, F32_ONE, CTRL_WAIT(1, 1)
        S_FADD_I        R5, R5, F32_ONE, CTRL_WAIT(2, 1)
        S_FADD_I        R6, R6, F32_ONE, CTRL_WAIT(4, 1)
        S_FADD_I        R7, R7, F32_ONE, CTRL_WAIT(8, 6)
        S_MUFU          MUFU_RCP, R4, R4, CTRL_WR(0, 1)
        S_MUFU          MUFU_RCP, R5, R5, CTRL_WR(1, 1)
        S_MUFU          MUFU_RCP, R6, R6, CTRL_WR(2, 1)
        S_MUFU          MUFU_RCP, R7, R7, CTRL_WR(3, 4)

        S_FMUL_R        R0, R0, R4, CTRL_WAIT(1, 1)
        S_FMUL_R        R1, R1, R5, CTRL_WAIT(2, 1)
        S_FMUL_R        R2, R2, R6, CTRL_WAIT(4, 1)
        S_FMUL_R        R3, R3, R7, CTRL_WAIT(8, 6)

        S_F2F_F16_F32   R0, R0, CTRL_WR(0, 1)
        S_F2F_F16_F32   R1, R1, CTRL_WR(1, 1)
        S_F2F_F16_F32   R2, R2, CTRL_WR(2, 1)
        S_F2F_F16_F32   R3, R3, CTRL_WR(3, 4)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R2, R2, 0x5410, R3, CTRL_WAIT(12, 6)

        S_STG_E         R10, (_db*64 + 0), R0, CTRL_RD(4, 1)
        S_STG_E         R10, (_db*64 + 8), R2, CTRL_RD(4, 2)
        %assign _db (_db + 1)
    %endrep
    S_NOP               CTRL_WAIT(16, 1)
.%1_skip:
%endmacro

; ============================================================================
; 2. k_attn_gate_256_fa2_v2_32_sm70
;    c0[0x160] u64 out_f16_va     ([B, 12, 256] f16)
;    c0[0x168] u64 qg_f32_va      ([B, 6144] f32: h*512+0..255 Q, +256..511 gate)
;    c0[0x170] u64 q_norm_va      ([256] f32)
;    c0[0x178] u64 kv_k_f16_va    ([max_seq, 2, 256] f16)
;    c0[0x180] u64 kv_v_f16_va    ([max_seq, 2, 256] f16)
;    c0[0x188] u64 state_va       ([+0]=start_pos, [+16]=B)
;    c0[0x190] u64 rope_cos_va    ([max_seq, 32] f32)
;    c0[0x198] u64 rope_sin_va    ([max_seq, 32] f32)
; ============================================================================
align 256
k_attn_gate_256_fa2_v2_32_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)      ; raw ctaid.x (0..11)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(2, 1)      ; raw ctaid.y
    S_S2R               R20, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_LDG_E             R50, R14, 0,  CTRL_WR(4, 1)         ; start_pos (temp in R50)
    S_LDG_E             R54, R14, 16, CTRL_WR(4, 2)         ; B (persistent R54)

    S_SHF_R_U32_I       R21, R0, 5, CTRL_WAIT(1, 1)         ; warp_id (0..3)
    S_SHF_R_U32_I       R37, R0, 3, CTRL_ALU(6)             ; tid >> 3 (0..15)

    ; Guard B == 0
    S_ISETP_U32_I       CMP_EQ, P0, R54, 0, CTRL_WAIT_YLD(16, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; --- Paired reverse-causal CTA mapping (exact bijection for all B >= 1) ---
    ;   N_q = ((B - 1) >> 5) + 1; G = N_q * 12; g = ctaid.y * 12 + ctaid.x
    ;   rev = G - 1 - g
    ;   rem_tail = (G > 160) ? (G - 160) : 0
    ;   paired = rem_tail + (g - 80)
    ;   lin = (g >= 80 && g < 160) ? paired : rev
    ;   q_blk = (lin * 0xAAAAAAAB) >> 35;  h = lin - q_blk * 12
    S_IADD3_I           R3, R54, -1, RZ, CTRL_ALU(6)        ; B - 1
    S_SHF_R_U32_I       R4, R3,  5,  CTRL_ALU(6)            ; (B - 1) >> 5
    S_IADD3_I           R4, R4,  1,  RZ, CTRL_ALU(6)        ; N_q
    S_IMAD_I            R5, R4,  12, RZ, CTRL_ALU(1)        ; G = N_q * 12
    S_IMAD_I            R6, R2,  12, R1, CTRL_WAIT(6, 6)    ; g = ctaid.y*12 + ctaid.x

    S_ISETP_U32_R       CMP_GE, P0, R6, R5, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_I           R7, R5, -1, RZ, CTRL_ALU(6)         ; G - 1
    S_ISUB_R            R7, R7, R6, CTRL_ALU(1)             ; rev = G - 1 - g
    S_IADD3_I           R8, R5, -160, RZ, CTRL_ALU(1)       ; G - 160
    S_ISETP_U32_I       CMP_GT, P0, R5, 160, CTRL_YLD(13)
    S_SEL_R             R8, R8, RZ, P0, CTRL_ALU(6)         ; rem_tail = max(0, G-160)
    S_IADD3_I           R9, R6, -80, RZ, CTRL_ALU(6)        ; g - 80
    S_IADD3_R           R8, R8, R9, RZ, CTRL_ALU(1)         ; paired
    S_ISETP_U32_I       CMP_GE, P1, R6, 80,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R6, 160, CTRL_YLD(13)
    S_SEL_R             R9, R8, R7, P1, CTRL_ALU(6)
    S_SEL_R             R9, R9, R7, P2, CTRL_ALU(6)         ; lin

    S_MOV_I             R10, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R9, 0xAAAAAAAB, R10, CTRL_ALU(6)
    S_SHF_R_U32_I       R23, R11, 3, CTRL_ALU(6)            ; q_blk (R23)
    S_IMAD_I            R12, R23, 12, RZ, CTRL_ALU(6)
    S_ISUB_R            R22, R9, R12, CTRL_ALU(6)           ; h (R22)

    ; max_kv_cta (R25) = start_pos + min(q_blk*32 + 31, B - 1)
    S_SHL_I             R13, R23, 5, CTRL_ALU(6)            ; q_row_base = q_blk * 32
    S_IADD3_I           R14, R13, 31, RZ, CTRL_ALU(6)       ; q_row_base + 31
    S_ISETP_U32_R       CMP_LT, P0, R14, R3, CTRL_YLD(13)
    S_SEL_R             R14, R14, R3, P0, CTRL_ALU(6)       ; min(q_row_base+31, B-1)
    S_IADD3_R           R25, R50, R14, RZ, CTRL_ALU(6)      ; max_kv_cta

    ; ========================================================================
    ; Phase 1 (P3-7): Fused Q-Norm(256) + RoPE64 + *0.0625f -> smem_Q (0x0000..0x3FFF)
    ;   Each warp w owns 8 rows r = w*8 + qr (qr = 0..7).
    ;   Lane l owns dims d = l + k*32 (k = 0..7) -> zero-SHFL RoPE64,
    ;   then S_SHFL_BFLY(1) packs FP16x2 on even lanes -> 0-way STS.32!
    ; ========================================================================
    ; Load q_norm[lane + k*32] ONCE into R42..R49 (bar 0)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R20, 4, R6, CTRL_WAIT(8, 6)
    %assign _k 0
    %rep 8
        S_LDG_E         (42+_k), R6, (_k*128), CTRL_WR(0, 1)
        %assign _k (_k + 1)
    %endrep

    ; Precompute lane bit-parts for smem_Q STS.32 address & even-lane predicate P3
    ;   l_c16 (R74) = lane >> 3 (0..3)
    ;   l_sub (R75) = (lane & 6) << 1 (0, 4, 8, 12 bytes inside 16B chunk)
    ;   P3 = ((lane & 1) == 0)
    S_SHF_R_U32_I       R74, R20, 3, CTRL_ALU(1)
    S_LOP3_I            R75, R20, 6, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8,  R20, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R75, R75, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R8, 0, CTRL_YLD(13)

    ; Wait q_norm load (bar 0) once before entering qr loop so bar 0 is free for F2F!
    S_NOP               CTRL_WAIT(1, 1)

    ; Base global pointers: qg_va (R66:R67), cos_va (R68:R69), sin_va (R70:R71)
    S_MOV_C0            R66, 0x168, CTRL_ALU(1)
    S_MOV_C0            R67, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R68, 0x190, CTRL_ALU(1)
    S_MOV_C0            R69, 0x194, CTRL_ALU(1)
    S_MOV_C0            R70, 0x198, CTRL_ALU(1)
    S_MOV_C0            R71, 0x19c, CTRL_ALU(6)

    ; Advance base pointers by head/lane constants
    S_IMAD_I            R9,  R22, 512, R20, CTRL_ALU(6)     ; h*512 + lane
    S_IMAD_WIDE_U32_I   R66, R9,  4, R66, CTRL_ALU(1)       ; qg_va + (h*512 + lane)*4
    S_IMAD_WIDE_U32_I   R68, R20, 4, R68, CTRL_ALU(1)       ; cos_va + lane*4
    S_IMAD_WIDE_U32_I   R70, R20, 4, R70, CTRL_ALU(6)       ; sin_va + lane*4

    ; r_smem (R72) = w*8 .. w*8+7; t (R73) = q_row_base + w*8 .. +7
    S_SHL_I             R72, R21, 3, CTRL_ALU(6)            ; w*8
    S_IADD3_R           R73, R13, R72, RZ, CTRL_ALU(1)      ; t0 = q_row_base + w*8
    S_MOV_I             R76, 8, CTRL_ALU(6)                 ; qr loop counter

.fa2_p1_lp:
    S_ISETP_U32_R       CMP_LT, P0, R73, R54, CTRL_YLD(13)
    S_BRA               .fa2_p1_zero, PRED_NP0, CTRL_ALU(5)

    ; Row global addresses: qg_row = R66 + t*24576, cos/sin_row = base + (start_pos+t)*128
    S_IADD3_R           R2, R50, R73, RZ, CTRL_ALU(1)       ; pos = start_pos + t
    S_MOV_I             R3, 24576, CTRL_ALU(6)              ; 6144 * 4 bytes
    S_IMAD_WIDE_U32_R   R4, R73, R3, R66, CTRL_ALU(1)       ; qg_row_ptr (R4:R5)
    S_IMAD_WIDE_U32_I   R6, R2,  128, R68, CTRL_ALU(1)      ; cos_row_ptr (R6:R7)
    S_IMAD_WIDE_U32_I   R8, R2,  128, R70, CTRL_ALU(6)      ; sin_row_ptr (R8:R9)

    S_LDG_E             R64, R6, 0, CTRL_WR(4, 1)           ; cos (bar 4)
    S_LDG_E             R65, R8, 0, CTRL_WR(4, 1)           ; sin (bar 4)
    %assign _k 0
    %rep 8
        S_LDG_E         (56+_k), R4, (_k*128), CTRL_WR(0, 1)
        %assign _k (_k + 1)
    %endrep

    ; RMSNorm(256, eps=1e-6) + fuse * F32_INV_SQRT256 (0.0625f)
    S_FMUL_R            R0, R56, R56, CTRL_WAIT(1, 6)
    S_FFMA_R            R0, R57, R57, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R58, R58, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R59, R59, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R60, R60, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R61, R61, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R62, R62, R0, CTRL_ALU(6)
    S_FFMA_R            R0, R63, R63, R0, CTRL_ALU(6)
    P3_WARP_SUM_F32     R0, R1
    S_FMUL_I            R0, R0, F32_INV_256, CTRL_ALU(6)
    S_FADD_I            R0, R0, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R0, R0, CTRL_WR(0, 4)
    S_FMUL_I            R0, R0, F32_INV_SQRT256, CTRL_WAIT(1, 6)

    ; Scale x * (rms * 0.0625f) * q_norm
    %assign _k 0
    %rep 8
        S_FMUL_R        (56+_k), (56+_k), R0, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _k 0
    %rep 8
        S_FMUL_R        (56+_k), (56+_k), (42+_k), CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)

    ; RoPE64 on (R56, R57) using cos(R64), sin(R65) (bar 4 = mask 16)
    S_FMUL_R            R10, R56, R64, CTRL_WAIT(16, 1)     ; x0 * cos
    S_FMUL_R            R11, R56, R65, CTRL_ALU(6)          ; x0 * sin
    S_FFMA_NEGA_R       R56, R57, R65, R10, CTRL_ALU(1)     ; x0' = x0*cos - x1*sin
    S_FFMA_R            R57, R57, R64, R11, CTRL_ALU(6)     ; x1' = x0*sin + x1*cos

    ; Convert R56..R63 -> FP16 (4 at a time on XU bars 0..3)
    S_F2F_F16_F32       R56, R56, CTRL_WR(0, 1)
    S_F2F_F16_F32       R57, R57, CTRL_WR(1, 1)
    S_F2F_F16_F32       R58, R58, CTRL_WR(2, 1)
    S_F2F_F16_F32       R59, R59, CTRL_WR(3, 4)
    S_SHFL_BFLY         R0, R56, 1, CTRL_WR_WAIT(4, 1, 1)
    S_SHFL_BFLY         R1, R57, 1, CTRL_WR_WAIT(4, 2, 1)
    S_SHFL_BFLY         R2, R58, 1, CTRL_WR_WAIT(4, 4, 1)
    S_SHFL_BFLY         R3, R59, 1, CTRL_WR_WAIT(4, 8, 2)

    S_F2F_F16_F32       R60, R60, CTRL_WR(0, 1)
    S_F2F_F16_F32       R61, R61, CTRL_WR(1, 1)
    S_F2F_F16_F32       R62, R62, CTRL_WR(2, 1)
    S_F2F_F16_F32       R63, R63, CTRL_WR(3, 4)

    S_PRMT_I            R56, R56, 0x5410, R0, CTRL_WAIT(16, 1)
    S_PRMT_I            R57, R57, 0x5410, R1, CTRL_ALU(1)
    S_PRMT_I            R58, R58, 0x5410, R2, CTRL_ALU(1)
    S_PRMT_I            R59, R59, 0x5410, R3, CTRL_ALU(1)

    S_SHFL_BFLY         R0, R60, 1, CTRL_WR_WAIT(4, 1, 1)
    S_SHFL_BFLY         R1, R61, 1, CTRL_WR_WAIT(4, 2, 1)
    S_SHFL_BFLY         R2, R62, 1, CTRL_WR_WAIT(4, 4, 1)
    S_SHFL_BFLY         R3, R63, 1, CTRL_WR_WAIT(4, 8, 2)

    S_PRMT_I            R60, R60, 0x5410, R0, CTRL_WAIT(16, 1)
    S_PRMT_I            R61, R61, 0x5410, R1, CTRL_ALU(1)
    S_PRMT_I            R62, R62, 0x5410, R2, CTRL_ALU(1)
    S_PRMT_I            R63, R63, 0x5410, R3, CTRL_ALU(2)
    S_BRA               .fa2_p1_store, PRED_PT, CTRL_ALU(5)

.fa2_p1_zero:
    %assign _k 0
    %rep 8
        S_MOV_I         (56+_k), 0, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep

.fa2_p1_store:
    ; Compute 0-way swizzled smem_Q address for row R72:
    ;   s = (r & 7) ^ ((r & 8) >> 1)
    ;   addr_even = (r << 9) + ((l_c16 ^ s) << 4) + l_sub
    ;   addr_odd  = addr_even ^ 64
    S_LOP3_I            R4, R72, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R72, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R5, R5,  1, CTRL_ALU(6)
    S_LOP3_R            R4, R4, R5, LOP3_XOR, CTRL_ALU(6)   ; s
    S_LOP3_R            R4, R74, R4, LOP3_XOR, CTRL_ALU(6)  ; l_c16 ^ s
    S_SHL_I             R4, R4,  4, CTRL_ALU(1)
    S_SHL_I             R5, R72, 9, CTRL_ALU(6)
    S_IADD3_R           R4, R5, R4, R75, CTRL_ALU(6)        ; addr_even
    S_LOP3_I            R5, R4, 64, LOP3_XOR, CTRL_ALU(6)   ; addr_odd

    S_STS               R4, 0,   R56, CTRL_RD(5, 1), PRED_P3
    S_STS               R4, 128, R58, CTRL_RD(5, 1), PRED_P3
    S_STS               R4, 256, R60, CTRL_RD(5, 1), PRED_P3
    S_STS               R4, 384, R62, CTRL_RD(5, 1), PRED_P3
    S_STS               R5, 0,   R57, CTRL_RD(5, 1), PRED_P3
    S_STS               R5, 128, R59, CTRL_RD(5, 1), PRED_P3
    S_STS               R5, 256, R61, CTRL_RD(5, 1), PRED_P3
    S_STS               R5, 384, R63, CTRL_RD(5, 2), PRED_P3

    S_IADD3_I           R72, R72, 1,  RZ, CTRL_WAIT(32, 1)
    S_IADD3_I           R73, R73, 1,  RZ, CTRL_ALU(1)
    S_IADD3_I           R76, R76, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P1, R76, 0, CTRL_YLD(13)
    S_BRA               .fa2_p1_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Phase 2: Zero O[0..63] (R56..R119), init m/l, precompute SMEM & KV ptrs
    ; ========================================================================
    %assign _oi 56
    %rep 64
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    ; Save start_pos from R50 into R19 BEFORE initializing m0/m2/l0/l2!
    S_MOV_R             R19, R50, CTRL_ALU(1)
    S_MOV_I             R50, F32_NEG_1E20, CTRL_ALU(1)      ; m0
    S_MOV_I             R51, F32_NEG_1E20, CTRL_ALU(1)      ; m2
    S_MOV_I             R52, F32_ZERO,     CTRL_ALU(1)      ; l0
    S_MOV_I             R53, F32_ZERO,     CTRL_ALU(1)      ; l2
    S_MOV_I             R24, 0,            CTRL_ALU(6)      ; bc_start = 0

    ; Lane coordinates:
    ;   l01 = lane & 1 (R0), l03 = lane & 3 (R1), bit4 = lane >> 4 (R2), qp = (lane >> 2) & 3 (R3)
    S_LOP3_I            R0, R20, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1, R20, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R20, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R20, 2, CTRL_ALU(6)
    S_LOP3_I            R3, R3,  3, LOP3_AND, CTRL_ALU(6)

    ; q_row_0 (R55) = q_blk*32 + w*8 + bit4*4 + l01
    S_SHL_I             R4,  R23, 5, CTRL_ALU(1)
    S_IMAD_I            R5,  R21, 8, R0, CTRL_ALU(6)
    S_IMAD_I            R5,  R2,  4, R5, CTRL_ALU(6)        ; r0_local
    S_IADD3_R           R55, R4,  R5, RZ, CTRL_ALU(6)       ; q_row_0 (persistent R55)
    S_IADD3_R           R26, R19, R55, RZ, CTRL_ALU(6)      ; q_pos_0 (persistent R26)
    S_IADD3_I           R27, R26, 2,  RZ, CTRL_ALU(1)       ; q_pos_2 (persistent R27)

    ; row_Q (R6) = w*8 + bit4*4 + l03;  row_K (R7) = qp*8 + bit4*4 + l03
    S_IMAD_I            R8, R2,  4, R1, CTRL_ALU(6)         ; li = bit4*4 + l03 (0..7)
    S_IMAD_I            R6, R21, 8, R8, CTRL_ALU(1)         ; row_Q
    S_IMAD_I            R7, R3,  8, R8, CTRL_ALU(6)         ; row_K

    ; q_lds_base_0 (R28) = (row_Q << 9) + (s(row_Q) << 4)
    S_LOP3_I            R9,  R6, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R6, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R10, 1, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 4, CTRL_ALU(1)
    S_SHL_I             R10, R6, 9, CTRL_ALU(6)
    S_IADD3_R           R28, R10, R9, RZ, CTRL_ALU(1)       ; q_lds_base_0

    ; k_lds_base_0 (R29) = 0x4000 + (row_K << 9) + (s(row_K) << 4)
    S_LOP3_I            R9,  R7, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R7, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R10, 1, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 4, CTRL_ALU(1)
    S_SHL_I             R10, R7, 9, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R29, R10, R9, RZ, CTRL_ALU(1)       ; k_lds_base_0

    ; p_lds_base (R35) = 0x4000 + (row_Q << 6), p_swz_mask (R36) = (row_Q & 2) ^ ((row_Q & 4) >> 2)
    S_SHL_I             R9,  R6, 6, CTRL_ALU(1)
    S_LOP3_I            R10, R6, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R6, 4, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R35, R9, 0x4000, RZ, CTRL_ALU(1)    ; p_lds_base
    S_SHF_R_U32_I       R11, R11, 2, CTRL_ALU(6)
    S_LOP3_R            R36, R10, R11, LOP3_XOR, CTRL_ALU(1); p_swz_mask

    ; k_sts_addr (R30): r_k0 = R37 (tid>>3, 0..15), c16_lane = lane & 7
    S_LOP3_I            R12, R20, 7, LOP3_AND, CTRL_ALU(1)  ; tid & 7
    S_LOP3_I            R9,  R37, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R37, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R10, 1, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_XOR, CTRL_ALU(6) ; s(r_k0)
    S_LOP3_R            R9,  R12, R9, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 4, CTRL_ALU(1)
    S_SHL_I             R10, R37, 9, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R30, R10, R9, RZ, CTRL_ALU(1)       ; k_sts_addr

    ; v_sts_lo (R31), v_sts_hi (R32) = 0x6000 + (r_k0 << 9) + (((c16_lane*2) ^ rr(r_k0)) << 3)
    S_LOP3_I            R9,  R37, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R37, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R10, R10, 2, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_OR, CTRL_ALU(1)  ; rr(r_k0)
    S_SHL_I             R11, R12, 1, CTRL_ALU(6)            ; u8_lo = (tid & 7) * 2
    S_LOP3_R            R9,  R11, R9, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 3, CTRL_ALU(1)
    S_SHL_I             R10, R37, 9, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 0x6000, RZ, CTRL_ALU(6)
    S_IADD3_R           R31, R10, R9, RZ, CTRL_ALU(6)       ; v_sts_lo
    S_LOP3_I            R32, R31, 8, LOP3_XOR, CTRL_ALU(1)  ; v_sts_hi

    ; v_lds_even (R33), v_lds_odd (R34) = 0x6000 + (l03 << 9) + (((qp*2 | bit4) ^ rr(l03)) << 3)
    S_LOP3_I            R9,  R1, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R1, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R10, R10, 2, CTRL_ALU(6)
    S_LOP3_R            R9,  R9, R10, LOP3_OR, CTRL_ALU(1)  ; rr(l03)
    S_SHL_I             R11, R3, 1, CTRL_ALU(6)             ; qp * 2
    S_LOP3_R            R11, R11, R2, LOP3_OR, CTRL_ALU(6)  ; qp*2 | bit4
    S_LOP3_R            R9,  R11, R9, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 3, CTRL_ALU(1)
    S_SHL_I             R10, R1, 9, CTRL_ALU(6)
    S_IADD3_I           R10, R10, 0x6000, RZ, CTRL_ALU(6)
    S_IADD3_R           R33, R10, R9, RZ, CTRL_ALU(6)       ; v_lds_even
    S_LOP3_I            R34, R33, 64, LOP3_XOR, CTRL_ALU(1) ; v_lds_odd

    ; kv_k_ptr (R38:R39) & kv_v_ptr (R40:R41):
    ;   kh = (h >= 6) ? 1 : 0; byte_off = r_k0*1024 + kh*512 + (tid & 7)*16
    S_ISETP_U32_I       CMP_GE, P0, R22, 6, CTRL_YLD(13)
    S_MOV_I             R13, 512, CTRL_ALU(6)
    S_SEL_R             R13, R13, RZ, P0, CTRL_ALU(6)       ; kh * 512
    S_IMAD_I            R14, R37, 1024, R13, CTRL_ALU(6)
    S_IMAD_I            R14, R12, 16,   R14, CTRL_ALU(6)    ; byte_off

    S_MOV_C0            R38, 0x178, CTRL_ALU(1)
    S_MOV_C0            R39, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R40, 0x180, CTRL_ALU(1)
    S_MOV_C0            R41, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R14, 1, R38, CTRL_ALU(1)       ; kv_k_ptr
    S_IMAD_WIDE_U32_I   R40, R14, 1, R40, CTRL_ALU(6)       ; kv_v_ptr

    ; ========================================================================
    ; Phase 3: Main Causal KV Loop (bc_start = 0, 32, ... <= max_kv_cta)
    ; ========================================================================
.fa2_kv_lp:
    ; --- 3a. Load K[32, 256] FP16 -> smem_K (0x4000..0x7FFF, 0-way 16B swizzle) ---
    S_IADD3_R           R16, R24, R37, RZ, CTRL_ALU(6)      ; k_pos0
    S_IADD3_I           R17, R16, 16,  RZ, CTRL_ALU(6)      ; k_pos1
    S_ISETP_U32_R       CMP_LE, P5, R16, R25, CTRL_ALU(1)   ; P5 = P_K0 (kept for V half 0!)
    S_ISETP_U32_R       CMP_LE, P6, R17, R25, CTRL_YLD(13)  ; P6 = P_K1 (kept for V half 1!)

    ; K half 0 (rows 0..15)
    S_LDG_E_128         R0,  R38, 0,   CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         R4,  R38, 128, CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         R8,  R38, 256, CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         R12, R38, 384, CTRL_WR(0, 2), PRED_P5
    S_NOP               CTRL_WAIT(1, 1)
    %assign _z 0
    %rep 16
        %if _z < 15
            S_MOV_I     _z, 0, CTRL_ALU(1), PRED_NP5
        %else
            S_MOV_I     _z, 0, CTRL_ALU(6), PRED_NP5
        %endif
        %assign _z (_z + 1)
    %endrep
    S_STS_128           R30, 0,   R0,  CTRL_RD(5, 1)
    S_STS_128           R30, 128, R4,  CTRL_RD(5, 1)
    S_STS_128           R30, 256, R8,  CTRL_RD(5, 1)
    S_STS_128           R30, 384, R12, CTRL_RD(5, 2)

    ; K half 1 (rows 16..31) -- wait bar 5 (mask 32) unpredicated before overwriting R0..R15!
    S_NOP               CTRL_WAIT(32, 1)
    S_LDG_E_128         R0,  R38, (16384+0),   CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         R4,  R38, (16384+128), CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         R8,  R38, (16384+256), CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         R12, R38, (16384+384), CTRL_WR(0, 2), PRED_P6
    S_NOP               CTRL_WAIT(1, 1)
    %assign _z 0
    %rep 16
        %if _z < 15
            S_MOV_I     _z, 0, CTRL_ALU(1), PRED_NP6
        %else
            S_MOV_I     _z, 0, CTRL_ALU(6), PRED_NP6
        %endif
        %assign _z (_z + 1)
    %endrep
    S_STS_128           R30, (8192+0),   R0,  CTRL_RD(5, 1)
    S_STS_128           R30, (8192+128), R4,  CTRL_RD(5, 1)
    S_STS_128           R30, (8192+256), R8,  CTRL_RD(5, 1)
    S_STS_128           R30, (8192+384), R12, CTRL_RD(5, 2)

    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- 3b. S[8, 32] = Q[8, 256] @ K[32, 256]^T (4 groups x 8 k8-steps = 256 dims) ---
    %assign _si 42
    %rep 8
        S_MOV_I         _si, F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep
    S_MOV_R             R16, R28, CTRL_ALU(1)               ; q_cur
    S_MOV_R             R17, R29, CTRL_ALU(1)               ; k_cur
    S_MOV_I             R18, 4,   CTRL_ALU(6)               ; grp_cnt = 4

.fa2_qkt_grp:
    ; Prefetch c16_lo = 0 into R0..R7 (bar 0) using dedicated R120, R121
    S_LDS_128           R0, R16, 0, CTRL_WR(0, 1)
    S_LDS_128           R4, R17, 0, CTRL_WR(0, 2)

    ; Zero-clobber 8-step double-buffered Q@K^T inner loop:
    ;   R120/R121 = addr regs for bar 0 loads (R0..R7)
    ;   R122/R123 = addr regs for bar 1 loads (R8..R15)
    %assign _c 0
    %rep 8
        %if (_c & 1) == 0
            ; Even step: compute on R0..R7 (wait bar 0 = mask 1), prefetch _c+1 into R8..R15 (bar 1)
            ; Note: R122/R123 are free because previous odd step already waited bar 1 before odd HMMA!
            %if _c < 7
                S_LOP3_I    R122, R16, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R123, R17, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                %if _c == 0
                    S_LDS_128   R8,  R122, 0, CTRL_WR(1, 1)
                %else
                    S_LDS_128   R8,  R122, 0, CTRL_WR_WAIT(1, 8, 1)
                %endif
                S_LDS_128   R12, R123, 0, CTRL_WR(1, 2)
            %endif
            P3_HMMA_RC4     42, 0, 4, CTRL_WAIT(1, 2), CTRL_ALU(2)
            %if _c < 6
                P3_HMMA_RC4 42, 2, 6, CTRL_ALU(2),     CTRL_RD(2, 2)
            %else
                ; _c == 6: no reload of R0..R7 inside this grp! Avoid rd_bar WAR on _c==7!
                P3_HMMA_RC4 42, 2, 6, CTRL_ALU(2),     CTRL_ALU(2)
            %endif
        %else
            ; Odd step: compute on R8..R15 (wait bar 1 = mask 2), prefetch _c+1 into R0..R7 (bar 0)
            ; Note: R120/R121 are free because even HMMA above already waited bar 0!
            %if _c < 7
                S_LOP3_I    R120, R16, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R121, R17, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                S_LDS_128   R0,  R120, 0, CTRL_WR_WAIT(0, 4, 1)
                S_LDS_128   R4,  R121, 0, CTRL_WR(0, 2)
            %endif
            P3_HMMA_RC4     42, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
            %if _c < 7
                P3_HMMA_RC4 42, 10, 14, CTRL_ALU(2),     CTRL_RD(3, 2)
            %else
                P3_HMMA_RC4 42, 10, 14, CTRL_ALU(2),     CTRL_WR(3, 2)
            %endif
        %endif
        %assign _c (_c + 1)
    %endrep

    S_IADD3_I           R16, R16, 128, RZ, CTRL_WAIT(8, 1)
    S_IADD3_I           R17, R17, 128, RZ, CTRL_ALU(1)
    S_IADD3_I           R18, R18, -1,  RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .fa2_qkt_grp, PRED_P0, CTRL_ALU(5)

    ; Wait 24c static stall after final HMMA before softmax reads R42..R49
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    ; --- 3c. Causal Masking + Online Softmax (rows r0 and r2) ---
    S_SHF_R_U32_I       R0, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R1, R20, 2, LOP3_AND, CTRL_ALU(6)   ; lane & 2
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)   ; qp
    S_IMAD_I            R6, R0,  8, R1, CTRL_ALU(6)         ; qp*8 + (lane & 2)
    S_IADD3_R           R6, R24, R6, RZ, CTRL_ALU(6)        ; k_col_0
    S_IADD3_I           R7, R6,  1,  RZ, CTRL_ALU(1)        ; k_col_1
    S_IADD3_I           R8, R6,  4,  RZ, CTRL_ALU(1)        ; k_col_4
    S_IADD3_I           R9, R6,  5,  RZ, CTRL_ALU(1)        ; k_col_5
    S_MOV_I             R10, F32_NEG_1E20, CTRL_ALU(6)

    P3_FA2_MASK4        R26, R42, R43, R46, R47
    P3_FA2_MASK4        R27, R44, R45, R48, R49

    P3_FA2_SOFTMAX_ROW  R42, R43, R46, R47, R50, R52, 0
    P3_FA2_SOFTMAX_ROW  R44, R45, R48, R49, R51, R53, 2

    ; --- 3d. Store P[32, 32] FP16 -> smem_P (0x4000..0x47FF, 0-way STS.32) ---
    ; Wait until all warps finish reading smem_K before overwriting 0x4000..0x7FFF!
    S_BAR_SYNC          CTRL_ALU(6)

    ; Convert R42..R49 -> 4 packed FP16x2 regs (R0..R3)
    S_F2F_F16_F32       R0, R42, CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, R43, CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, R46, CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, R47, CTRL_WR(3, 4)

    ; Compute 0-way STS.32 base address for r0_local:
    ;   r0_local = w*8 + bit4*4 + l01; u8_swz0 = (qp*2) ^ bit4; sub4 = (lane & 2)*2
    ;   addr_r0_c0 = 0x4000 + r0_local*64 + u8_swz0*8 + sub4
    S_SHF_R_U32_I       R8,  R20, 4, CTRL_ALU(1)            ; bit4
    S_LOP3_I            R9,  R20, 1, LOP3_AND, CTRL_ALU(1)  ; l01
    S_SHF_R_U32_I       R10, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R11, R20, 2, LOP3_AND, CTRL_ALU(6)  ; lane & 2
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(1)  ; qp
    S_IMAD_I            R12, R21, 8, R9, CTRL_ALU(6)
    S_IMAD_I            R12, R8,  4, R12, CTRL_ALU(1)       ; r0_local
    S_SHL_I             R10, R10, 1, CTRL_ALU(6)            ; qp * 2
    S_LOP3_R            R10, R10, R8, LOP3_XOR, CTRL_ALU(1) ; u8_swz0
    S_SHL_I             R12, R12, 6, CTRL_ALU(1)            ; r0_local * 64
    S_SHL_I             R11, R11, 1, CTRL_ALU(6)            ; sub4
    S_SHL_I             R10, R10, 3, CTRL_ALU(6)            ; u8_swz0 * 8
    S_IADD3_I           R12, R12, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R12, R12, R10, R11, CTRL_ALU(6)     ; addr_r0_c0
    S_LOP3_I            R13, R12, 8, LOP3_XOR, CTRL_ALU(1)  ; addr_r0_c4
    S_IADD3_I           R14, R12, 128, RZ, CTRL_ALU(6)
    S_LOP3_I            R14, R14, 16, LOP3_XOR, CTRL_ALU(6) ; addr_r2_c0
    S_LOP3_I            R15, R14, 8,  LOP3_XOR, CTRL_ALU(1) ; addr_r2_c4

    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R1, R2, 0x5410, R3, CTRL_WAIT(12, 1)

    S_F2F_F16_F32       R4, R44, CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, R45, CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, R48, CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, R49, CTRL_WR(3, 4)

    S_STS               R12, 0, R0, CTRL_RD(5, 1)
    S_STS               R13, 0, R1, CTRL_RD(5, 1)

    S_PRMT_I            R2, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R3, R6, 0x5410, R7, CTRL_WAIT(12, 6)

    S_STS               R14, 0, R2, CTRL_RD(5, 1)
    S_STS               R15, 0, R3, CTRL_RD(5, 2)

    ; --- 3e. P @ V Half 0 (V rows bc_start + 0..15 -> smem_V 0x6000..0x7FFF) ---
    S_NOP               CTRL_WAIT(32, 1)
    S_LDG_E_128         R0,  R40, 0,   CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         R4,  R40, 128, CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         R8,  R40, 256, CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         R12, R40, 384, CTRL_WR(0, 2), PRED_P5
    S_NOP               CTRL_WAIT(1, 1)
    %assign _z 0
    %rep 16
        %if _z < 15
            S_MOV_I     _z, 0, CTRL_ALU(1), PRED_NP5
        %else
            S_MOV_I     _z, 0, CTRL_ALU(6), PRED_NP5
        %endif
        %assign _z (_z + 1)
    %endrep
    S_STS_64            R31, 0,   R0,  CTRL_RD(5, 1)
    S_STS_64            R32, 0,   R2,  CTRL_RD(5, 1)
    S_STS_64            R31, 128, R4,  CTRL_RD(5, 1)
    S_STS_64            R32, 128, R6,  CTRL_RD(5, 1)
    S_STS_64            R31, 256, R8,  CTRL_RD(5, 1)
    S_STS_64            R32, 256, R10, CTRL_RD(5, 1)
    S_STS_64            R31, 384, R12, CTRL_RD(5, 1)
    S_STS_64            R32, 384, R14, CTRL_RD(5, 2)

    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    P3_FA2_PV_HALF      0

    ; --- 3f. P @ V Half 1 (V rows bc_start + 16..31) -- CTA-uniform skip if bc_start+16 > max_kv_cta! ---
    S_IADD3_I           R18, R24, 16, RZ, CTRL_WAIT(8, 6)
    S_ISETP_U32_R       CMP_LE, P2, R18, R25, CTRL_YLD(13)
    S_BRA               .fa2_skip_h1, PRED_NP2, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    S_LDG_E_128         R0,  R40, (16384+0),   CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         R4,  R40, (16384+128), CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         R8,  R40, (16384+256), CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         R12, R40, (16384+384), CTRL_WR(0, 2), PRED_P6
    S_NOP               CTRL_WAIT(1, 1)
    %assign _z 0
    %rep 16
        %if _z < 15
            S_MOV_I     _z, 0, CTRL_ALU(1), PRED_NP6
        %else
            S_MOV_I     _z, 0, CTRL_ALU(6), PRED_NP6
        %endif
        %assign _z (_z + 1)
    %endrep
    S_STS_64            R31, 0,   R0,  CTRL_RD(5, 1)
    S_STS_64            R32, 0,   R2,  CTRL_RD(5, 1)
    S_STS_64            R31, 128, R4,  CTRL_RD(5, 1)
    S_STS_64            R32, 128, R6,  CTRL_RD(5, 1)
    S_STS_64            R31, 256, R8,  CTRL_RD(5, 1)
    S_STS_64            R32, 256, R10, CTRL_RD(5, 1)
    S_STS_64            R31, 384, R12, CTRL_RD(5, 1)
    S_STS_64            R32, 384, R14, CTRL_RD(5, 2)

    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    P3_FA2_PV_HALF      4
    S_NOP               CTRL_WAIT(8, 1)

.fa2_skip_h1:
    ; --- 3g. Advance bc_start += 32, kv_k/v_ptr += 32768 ---
    S_MOV_I             R18, 1, CTRL_ALU(1)
    S_IADD3_I           R24, R24, 32, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R18, 32768, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R18, 32768, R40, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, R24, R25, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .fa2_kv_lp, PRED_P4, CTRL_ALU(5)

    ; ========================================================================
    ; Phase 4: Epilogue (O / l * sigmoid(gate) -> FP16 out_f16)
    ; ========================================================================
    ; Ensure 24c static stall after final HMMA before reading R56..R119!
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    S_MUFU              MUFU_RCP, R52, R52, CTRL_WR(0, 1)   ; inv_l0
    S_MUFU              MUFU_RCP, R53, R53, CTRL_WR(1, 1)   ; inv_l2

    S_MOV_C0            R14, 0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x168, CTRL_ALU(1)             ; qg_f32_va
    S_MOV_C0            R17, 0x16c, CTRL_ALU(1)

    S_SHF_R_U32_I       R0, R20, 2, CTRL_ALU(1)
    S_LOP3_I            R1, R20, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R19, R0, 8, R1, CTRL_WAIT(3, 6)     ; d_base = qp*8 + (lane & 2)

    P3_FA2_EP_ROW       ep0, 0, 0, R52
    P3_FA2_EP_ROW       ep2, 2, 2, R53

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256


; ============================================================================
; Pillar P3-1a: BT=64 Chunkwise WY Gated DeltaNet Prep (k_gdn_wy_prep_64_sm70)
;
;   BT = 64, grid = (24, max(1, B>>6), 1) [192 CTAs @ B=512], block = 256 (8 warps)
;   regs = 128 (max GP <= R123), smem = 0x8000 (32.00 KB -> 2 CTAs/SM @ 64KB carveout!)
;
;   Dual-mode gate input:
;     - ab_sk_va != 0: inline SK=10 partial reduction + Kahan-exact softplus/sigmoid
;       (eliminates 48 k_ab_gates_sk10_reduce_sm70 QMDs when B % 64 == 0!)
;     - ab_sk_va == 0: reads precomputed sa_va (+128 = log2_g) & sb_va (+0 = beta)
;
;   Mandatory correctness guarantees:
;     1. ell2/beta/k_bg_scale stored at 0x7D00..0x7FFF (never clobbered by Q/smem_T_f16),
;        Q_g + M_qk run BEFORE writing A[1..63] to 0x4000..0x7EFF, and every thread
;        preloads its 4 beta (R112..R115) & 4 k_bg_scale (R116..R119) before A write!
;     2. solve_tril (64x64 unit-lower inversion via 8->16->32->64 Schur complement in
;        0x4000..0x7EFF with implicit unit row 0) exploits unit-lower triangularity
;        X[r,c] = A[r,c] + sum_{k=c+1..K-1} A[r,k]*T[k,c] -> k=0 NEVER accessed (0 OOB)!
;     3. In-place 16B -> 8B RR reswizzle of smem_K: load all 64B/thread into dead regs,
;        BAR.SYNC, scale in FP32 (HADD2.F32 -> FMUL -> F2F.F16.F32), STS.64 in 0-way 8B RR!
;     4. 0-way 16B swizzle c16 ^ ((r & 7) ^ ((r & 8) >> 1)) everywhere!
;
;   Scratch layout in wy_va (ACT_BUFA_OFF, 13.50 MiB <= 17.8 MiB free during GDN):
;     +0x000000: U     [24, 512, 128] f16 (stride_vh=0x20000, stride_ch=0x4000)
;     +0x300000: W     [24, 512, 128] f16
;     +0x600000: Q_g   [24, 512, 128] f16
;     +0x900000: K_d   [24, 512, 128] f16
;     +0xC00000: M_qk  [24, 8, 64, 64] f16 (stride_vh=0x10000, stride_ch=0x2000)
;     +0xD80000: g_end [24, 16] f32        (stride_vh=0x40,    stride_ch=4)
;
;   cbuf0 ABI:
;     c0[0x160] u64 qkv_va     ([B, 5120] f32: Q +0, K +4096, V +8192)
;     c0[0x168] u64 sa_va      ([B, 64] f32; +128 = log2_g)
;     c0[0x170] u64 sb_va      ([B, 64] f32; +0   = beta)
;     c0[0x178] u64 wy_va      (ACT_BUFA_OFF scratch)
;     c0[0x180] u64 state_va   ([+16] = B)
;     c0[0x188] u64 ab_sk_va   (0 = use sa/sb; !=0 = [10, 512, 48] f32 SK=10 partials)
;     c0[0x190] u64 acoef_va   ([24] f32 ssm_a = -exp(A_log))
;     c0[0x198] u64 dt_bias_va ([24] f32 dt_bias)
; ============================================================================

%ifndef WY64_U_OFF
%define WY64_U_OFF      0x000000
%define WY64_W_OFF      0x300000
%define WY64_QG_OFF     0x600000
%define WY64_KD_OFF     0x900000
%define WY64_MQK_OFF    0xC00000
%define WY64_GEND_OFF   0xD80000
%endif

global k_gdn_wy_prep_64_sm70

; ----------------------------------------------------------------------------
; Helper: RC matmul C[8, 32] (acc_base..+7) = smem_A[baseA] @ smem_B[baseB]^T
;   Both matrices are [*, 128] f16, 0-way 16B swizzled (c16 ^ s(r), 16 chunks/row).
;   Uses dedicated MIO-addr regs R120/R121 (bar 0) & R122/R123 (bar 1) -> 0 MIO WAR!
;   args: acc_base, baseA_reg, baseB_reg
;   Clobbers R0..R15, R120..R123. Uses bars 0..3.
; ----------------------------------------------------------------------------
%macro P3_WY64_RC_128 3
    %assign _z 0
    %rep 8
        S_MOV_I         ((%1)+_z), F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
    %endrep

    ; Prologue c16 = 0 -> R0..R7 (bar 0)
    S_LDS_128           R0, %2, 0, CTRL_WR(0, 1)
    S_LDS_128           R4, %3, 0, CTRL_WR(0, 2)

    %assign _c 0
    %rep 16
        %if (_c & 1) == 0
            %if _c < 15
                S_LOP3_I    R122, %2, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R123, %3, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                %if _c == 0
                    S_LDS_128   R8,  R122, 0, CTRL_WR(1, 1)
                %else
                    S_LDS_128   R8,  R122, 0, CTRL_WR_WAIT(1, 8, 1)
                %endif
                S_LDS_128   R12, R123, 0, CTRL_WR(1, 2)
            %endif
            P3_HMMA_RC4     %1, 0, 4, CTRL_WAIT(1, 2), CTRL_ALU(2)
            %if _c < 14
                P3_HMMA_RC4 %1, 2, 6, CTRL_ALU(2),     CTRL_RD(2, 2)
            %else
                P3_HMMA_RC4 %1, 2, 6, CTRL_ALU(2),     CTRL_ALU(2)
            %endif
        %else
            %if _c < 15
                S_LOP3_I    R120, %2, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R121, %3, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                S_LDS_128   R0,  R120, 0, CTRL_WR_WAIT(0, 4, 1)
                S_LDS_128   R4,  R121, 0, CTRL_WR(0, 2)
            %endif
            P3_HMMA_RC4     %1, 8,  12, CTRL_WAIT(2, 2), CTRL_ALU(2)
            %if _c < 15
                P3_HMMA_RC4 %1, 10, 14, CTRL_ALU(2),     CTRL_RD(3, 2)
            %else
                P3_HMMA_RC4 %1, 10, 14, CTRL_ALU(2),     CTRL_WR(3, 2)
            %endif
        %endif
        %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_WAIT_YLD(8, 12)
    S_NOP               CTRL_YLD(12)
%endmacro

; ----------------------------------------------------------------------------
; Helper: Lower-triangular RR matmul C[64, 128] (R40..R71, 4 panels/warp)
;         = smem_T_f16 (0x4000, 128B/row, u8 ^ (r&7)) @ smem_X (0x0000, 256B/row, 8B RR)
;   Exploits lower-triangularity of T: warp w (rows w*8..w*8+7) only loops k4 = 0..2*w+1!
;   Uses: R103=sT_lds_base, R104=sT_swz_mask, R105=rr_b_even, R106=rr_b_odd, R84=warp_id
;   Clobbers R0..R21. Uses bars 0..3.
; ----------------------------------------------------------------------------
%macro P3_WY64_T_MUL_X 1
    %assign _z 40
    %rep 32
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
    %endrep

    S_MOV_I             R16, 0, CTRL_ALU(1)                 ; k4 = 0
    S_SHL_I             R17, R84, 1, CTRL_ALU(6)            ; 2*w
    S_IADD3_I           R17, R17, 2, RZ, CTRL_ALU(1)        ; k4_lim = 2*w + 2 (<= 16)
    S_MOV_R             R18, R105, CTRL_ALU(1)              ; b_even_cur
    S_MOV_R             R19, R106, CTRL_ALU(6)              ; b_odd_cur

.%1_lp:
    S_LOP3_R            R20, R16, R104, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 3, CTRL_ALU(6)
    S_IADD3_R           R20, R103, R20, RZ, CTRL_ALU(6)     ; sT_addr

    ; Load A (T: R0:R1) and B panels 0..1 (R2..R5) into bar 0, panels 2..3 (R6..R9) into bar 1
    S_LDS_64            R0, R20, 0,   CTRL_WR(0, 1)
    S_LDS_64            R2, R18, 0,   CTRL_WR(0, 1)
    S_LDS_64            R4, R19, 0,   CTRL_WR(0, 2)
    S_LDS_64            R6, R18, 128, CTRL_WR(1, 1)
    S_LDS_64            R8, R19, 128, CTRL_WR(1, 2)

    P3_HMMA_RR4         40, 0, 2, CTRL_WAIT(1, 2), CTRL_ALU(2)
    P3_HMMA_RR4         48, 0, 4, CTRL_ALU(2),     CTRL_ALU(2)
    P3_HMMA_RR4         56, 0, 6, CTRL_WAIT(2, 2), CTRL_ALU(2)
    P3_HMMA_RR4         64, 0, 8, CTRL_ALU(2),     CTRL_WR(3, 2)

    S_IADD3_I           R16, R16, 1,    RZ, CTRL_WAIT(8, 1)
    S_IADD3_I           R18, R18, 1024, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R16, R17, CTRL_YLD(13)
    S_BRA               .%1_lp, PRED_P0, CTRL_ALU(5)

    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)
%endmacro

; ----------------------------------------------------------------------------
; Helper: Store 4-panel FP32 accumulators (R40..R71) as FP16 to [R28:R29]
;   Dest stride = 256B/row -> row+0 at +0/+8, row+2 at +512/+520, panel stride = 64B.
; ----------------------------------------------------------------------------
%macro P3_WY64_STORE_4P_F16 0
    %assign _p 0
    %rep 4
        %assign _ab (40 + _p*8)
        S_F2F_F16_F32   R0, (_ab+0), CTRL_WR(0, 1)
        S_F2F_F16_F32   R1, (_ab+1), CTRL_WR(1, 1)
        S_F2F_F16_F32   R2, (_ab+4), CTRL_WR(2, 1)
        S_F2F_F16_F32   R3, (_ab+5), CTRL_WR(3, 4)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
        S_F2F_F16_F32   R4, (_ab+2), CTRL_WR(0, 1)
        S_F2F_F16_F32   R5, (_ab+3), CTRL_WR(1, 1)
        S_F2F_F16_F32   R6, (_ab+6), CTRL_WR(2, 1)
        S_F2F_F16_F32   R7, (_ab+7), CTRL_WR(3, 4)
        S_STG_E         R28, (_p*64 + 0),   R0, CTRL_RD(4, 1)
        S_STG_E         R28, (_p*64 + 8),   R2, CTRL_RD(4, 1)
        S_PRMT_I        R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
        S_PRMT_I        R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
        S_STG_E         R28, (_p*64 + 512), R4, CTRL_RD(4, 1)
        S_STG_E         R28, (_p*64 + 520), R6, CTRL_RD(4, 2)
        S_NOP           CTRL_WAIT(16, 1)
        %assign _p (_p + 1)
    %endrep
%endmacro

; ----------------------------------------------------------------------------
; Helper: Causal / strict-lower decay application on 1 HMMA row (4 cols in R22..R25)
;   args: cmp_op (CMP_GE or CMP_GT), use_beta (0 or 1), row_reg, ell2_r, beta_r, s0, s1, s4, s5
;   Expects: R30..R33 = ell2[c0,c1,c4,c5], R34 = -150.0f
; ----------------------------------------------------------------------------
%macro P3_WY64_DECAY_ROW 9
    S_FSUB_R            R4, %4, R30, CTRL_ALU(1)
    S_FSUB_R            R5, %4, R31, CTRL_ALU(1)
    S_FSUB_R            R6, %4, R32, CTRL_ALU(1)
    S_FSUB_R            R7, %4, R33, CTRL_ALU(6)
    S_FMAX_R            R4, R4, R34, CTRL_ALU(1)
    S_FMAX_R            R5, R5, R34, CTRL_ALU(1)
    S_FMAX_R            R6, R6, R34, CTRL_ALU(1)
    S_FMAX_R            R7, R7, R34, CTRL_ALU(6)
    S_FMIN_R            R4, R4, RZ,  CTRL_ALU(1)
    S_FMIN_R            R5, R5, RZ,  CTRL_ALU(1)
    S_FMIN_R            R6, R6, RZ,  CTRL_ALU(1)
    S_FMIN_R            R7, R7, RZ,  CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R4, R4, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R5, R5, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R6, R6, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R7, R7, CTRL_WR(3, 4)
    S_ISETP_U32_R       %1, P0, %3, R22, CTRL_ALU(1)
    S_ISETP_U32_R       %1, P1, %3, R23, CTRL_ALU(1)
    S_ISETP_U32_R       %1, P2, %3, R24, CTRL_ALU(1)
    S_ISETP_U32_R       %1, P3, %3, R25, CTRL_YLD(13)
    %if %2 == 1
        S_FMUL_R        R4, R4, %5, CTRL_WAIT(1, 1)
        S_FMUL_R        R5, R5, %5, CTRL_WAIT(2, 1)
        S_FMUL_R        R6, R6, %5, CTRL_WAIT(4, 1)
        S_FMUL_R        R7, R7, %5, CTRL_WAIT(8, 6)
        S_FMUL_R        %6, %6, R4, CTRL_ALU(1)
        S_FMUL_R        %7, %7, R5, CTRL_ALU(1)
        S_FMUL_R        %8, %8, R6, CTRL_ALU(1)
        S_FMUL_R        %9, %9, R7, CTRL_ALU(6)
    %else
        S_FMUL_R        %6, %6, R4, CTRL_WAIT(1, 1)
        S_FMUL_R        %7, %7, R5, CTRL_WAIT(2, 1)
        S_FMUL_R        %8, %8, R6, CTRL_WAIT(4, 1)
        S_FMUL_R        %9, %9, R7, CTRL_WAIT(8, 6)
    %endif
    S_FSEL_R            %6, %6, RZ, P0, CTRL_ALU(1)
    S_FSEL_R            %7, %7, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            %8, %8, RZ, P2, CTRL_ALU(1)
    S_FSEL_R            %9, %9, RZ, P3, CTRL_ALU(6)
%endmacro

align 256
k_gdn_wy_prep_64_sm70:
    S_S2R               R80, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R81, SR_CTAID_X, CTRL_WR(1, 1)      ; vh  (0..23)
    S_S2R               R82, SR_CTAID_Y, CTRL_WR(2, 1)      ; ch  (0..7)
    S_S2R               R83, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R0, 0x180, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R1, 0x184, CTRL_ALU(6)
    S_LDG_E             R2, R0, 16, CTRL_WR(4, 4)           ; B (bar 4)

    S_SHF_R_U32_I       R3, R2, 6, CTRL_WAIT(16, 6)         ; n_chunks = B >> 6
    S_ISETP_U32_R       CMP_GE, P0, R82, R3, CTRL_WAIT_YLD(4, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Wait remaining SR bars (0,1,3 -> mask 11) and compute persistent coords
    S_SHF_R_U32_I       R84, R80, 5, CTRL_WAIT(11, 1)       ; warp_id (0..7)
    S_LOP3_I            R85, R81, 7, LOP3_AND, CTRL_ALU(1)  ; kh = vh & 7
    S_LOP3_I            R3,  R83, 3, LOP3_AND, CTRL_ALU(1)  ; l03 = lane & 3
    S_SHF_R_U32_I       R4,  R83, 4, CTRL_ALU(1)            ; bit4
    S_LOP3_I            R5,  R83, 12, LOP3_AND, CTRL_ALU(1) ; qp * 4
    S_LOP3_I            R6,  R83, 1, LOP3_AND, CTRL_ALU(1)  ; lane & 1
    S_LOP3_I            R7,  R83, 2, LOP3_AND, CTRL_ALU(6)  ; lane & 2

    S_SHF_R_U32_I       R86, R84, 1, CTRL_ALU(1)            ; wm (0..3)
    S_LOP3_I            R87, R84, 1, LOP3_AND, CTRL_ALU(1)  ; wn (0..1)
    S_IMAD_I            R107, R4, 4, R3, CTRL_ALU(1)        ; row_A (0..7)
    S_IMAD_I            R88, R4, 4, R6, CTRL_ALU(1)         ; row_c0 (0,1,4,5)
    S_IMAD_I            R89, R5, 2, R7, CTRL_ALU(6)         ; col_c0 (0,2,8,10,16,18,24,26)

    ; t_row0 (R98) = (tid >> 3) & 15; t_c16 (R99) = ((tid >> 7) << 3) | (tid & 7)
    S_SHF_R_U32_I       R8,  R80, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R9,  R80, 7, CTRL_ALU(1)
    S_LOP3_I            R10, R80, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R98, R8,  15, LOP3_AND, CTRL_ALU(1) ; t_row0 (0..15)
    S_SHL_I             R9,  R9,  3, CTRL_ALU(6)
    S_LOP3_R            R99, R9,  R10, LOP3_OR, CTRL_ALU(1) ; t_c16 (0..15)

    ; sA_rc_base0 (R96) = ((wm*8 + row_A) << 8) + (s(wm*8 + row_A) << 4)
    S_IMAD_I            R11, R86, 8, R107, CTRL_ALU(6)      ; r_a = wm*8 + row_A (0..31)
    S_LOP3_I            R12, R11, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R11, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R13, R13, 1, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_XOR, CTRL_ALU(6); s(r_a)
    S_SHL_I             R12, R12, 4, CTRL_ALU(1)
    S_SHL_I             R13, R11, 8, CTRL_ALU(6)
    S_IADD3_R           R96, R13, R12, RZ, CTRL_ALU(1)      ; sA_rc_base0

    ; sB_rc_base (R97) = ((wn*32 + qp*8 + row_A) << 8) + (s(qp*8 + row_A) << 4)
    S_IMAD_I            R14, R5,  2, R107, CTRL_ALU(6)      ; qp*8 + row_A (0..31)
    S_IMAD_I            R15, R87, 32, R14, CTRL_ALU(1)      ; r_b = wn*32 + qp*8 + row_A (0..63)
    S_LOP3_I            R12, R14, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R14, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R13, R13, 1, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_XOR, CTRL_ALU(6); s(r_b)
    S_SHL_I             R12, R12, 4, CTRL_ALU(1)
    S_SHL_I             R13, R15, 8, CTRL_ALU(6)
    S_IADD3_R           R97, R13, R12, RZ, CTRL_ALU(1)      ; sB_rc_base

    ; k_sts16_0 (R100), k_sts8_lo0 (R101), k_sts8_hi0 (R102)
    S_LOP3_I            R12, R98, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R98, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R13, R13, 1, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_XOR, CTRL_ALU(6); s(t_row0)
    S_LOP3_R            R12, R99, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(1)
    S_SHL_I             R13, R98, 8, CTRL_ALU(6)
    S_IADD3_R           R100, R13, R12, RZ, CTRL_ALU(1)     ; k_sts16_0

    S_LOP3_I            R12, R98, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R98, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R14, R14, 2, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R14, LOP3_OR, CTRL_ALU(1) ; rr(t_row0)
    S_SHL_I             R15, R99, 1, CTRL_ALU(6)            ; t_c16 * 2
    S_LOP3_R            R12, R15, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R12, R12, 3, CTRL_ALU(6)
    S_IADD3_R           R101, R13, R12, RZ, CTRL_ALU(6)     ; k_sts8_lo0
    S_LOP3_I            R102, R101, 8, LOP3_XOR, CTRL_ALU(1); k_sts8_hi0

    ; sT_lds_base (R103) = 0x4000 + ((warp_id*8 + row_A) << 7); sT_swz_mask (R104) = row_A
    S_IMAD_I            R12, R84, 8, R107, CTRL_ALU(6)
    S_SHL_I             R12, R12, 7, CTRL_ALU(6)
    S_IADD3_I           R103, R12, 0x4000, RZ, CTRL_ALU(1)
    S_MOV_R             R104, R107, CTRL_ALU(1)

    ; rr_b_even (R105), rr_b_odd (R106) for T @ K_bg & T @ V_b (stride 256B/row)
    S_LOP3_I            R12, R3, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R3, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_OR, CTRL_ALU(1) ; rr(l03)
    S_SHF_R_U32_I       R14, R5, 1, CTRL_ALU(6)             ; qp * 2
    S_LOP3_R            R14, R14, R4, LOP3_OR, CTRL_ALU(6)  ; qp*2 | bit4
    S_LOP3_R            R12, R14, R12, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R12, R12, 3, CTRL_ALU(1)
    S_SHL_I             R13, R3,  8, CTRL_ALU(6)
    S_IADD3_R           R105, R13, R12, RZ, CTRL_ALU(6)     ; rr_b_even
    S_LOP3_I            R106, R105, 64, LOP3_XOR, CTRL_ALU(1); rr_b_odd

    ; Global base pointers: qkv_ch_va (R90:R91), wy_va (R92:R93), off_16k (R94), off_8k (R95)
    S_MOV_C0            R90, 0x160, CTRL_ALU(1)
    S_MOV_C0            R91, 0x164, CTRL_ALU(1)
    S_MOV_C0            R92, 0x178, CTRL_ALU(1)
    S_MOV_C0            R93, 0x17c, CTRL_ALU(6)
    S_SHL_I             R10, R82, 6, CTRL_ALU(6)            ; t0 = ch * 64
    S_IMAD_WIDE_U32_I   R90, R10, 20480, R90, CTRL_ALU(1)   ; qkv_ch_va
    S_SHL_I             R11, R81, 17, CTRL_ALU(1)           ; vh << 17
    S_SHL_I             R12, R82, 14, CTRL_ALU(6)           ; ch << 14
    S_IADD3_R           R94, R11, R12, RZ, CTRL_ALU(1)      ; off_16k
    S_SHL_I             R13, R81, 16, CTRL_ALU(1)           ; vh << 16
    S_SHL_I             R14, R82, 13, CTRL_ALU(6)           ; ch << 13
    S_IADD3_R           R95, R13, R14, RZ, CTRL_ALU(1)      ; off_8k

    ; ========================================================================
    ; Step 1: Warps 0 & 1 (tid = 0..63) load/reduce log2_g & beta ->
    ;         64-element inclusive prefix sum ell2 -> 0x7D00..0x7FFF!
    ;         All 8 warps hit every BAR.SYNC (0 deadlock!).
    ; ========================================================================
    S_ISETP_U32_I       CMP_GE, P0, R84, 2, CTRL_YLD(13)
    S_BRA               .p1_bar1, PRED_P0, CTRL_ALU(5)

    ; Check ab_sk_va (c0[0x188:0x18c]): 0 -> read sa/sb; !=0 -> inline SK=10 reduction!
    S_MOV_C0            R0, 0x188, CTRL_ALU(1)
    S_MOV_C0            R1, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R2, R0, R1, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R2, 0, CTRL_YLD(13)
    S_BRA               .p1_read_sasb, PRED_P1, CTRL_ALU(5)

    ; --- Inline SK=10 reduction (kills 48 k_ab_gates_sk10_reduce_sm70 QMDs!) ---
    ; p_ptr (R0:R1) = ab_sk_va + ((t0 + tid)*48 + vh)*4
    S_IADD3_R           R4, R10, R80, RZ, CTRL_ALU(6)       ; t = t0 + tid
    S_IMAD_I            R5, R4,  48, R81, CTRL_ALU(6)       ; t*48 + vh
    S_IMAD_WIDE_U32_I   R0, R5,  4,  R0,  CTRL_ALU(1)

    S_MOV_C0            R2, 0x190, CTRL_ALU(1)              ; acoef_va
    S_MOV_C0            R3, 0x194, CTRL_ALU(1)
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)             ; dt_bias_va
    S_MOV_C0            R13, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R2,  R81, 4, R2,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R81, 4, R12, CTRL_ALU(6)
    S_LDG_E             R18, R2,  0, CTRL_WR(4, 1)          ; A[vh] (bar 4)
    S_LDG_E             R19, R12, 0, CTRL_WR(4, 1)          ; dt[vh] (bar 4)

    S_LDG_E             R20, R0, (0*98304 + 0),  CTRL_WR(0, 1)
    S_LDG_E             R21, R0, (0*98304 + 96), CTRL_WR(0, 1)
    S_LDG_E             R22, R0, (1*98304 + 0),  CTRL_WR(1, 1)
    S_LDG_E             R23, R0, (1*98304 + 96), CTRL_WR(1, 2)
    S_FADD_R            R34, R20, R22, CTRL_WAIT(3, 1)
    S_FADD_R            R35, R21, R23, CTRL_ALU(6)

    %assign _sp 2
    %rep 4
        S_LDG_E         R20, R0, ((_sp+0)*98304 + 0),  CTRL_WR(0, 1)
        S_LDG_E         R21, R0, ((_sp+0)*98304 + 96), CTRL_WR(0, 1)
        S_LDG_E         R22, R0, ((_sp+1)*98304 + 0),  CTRL_WR(1, 1)
        S_LDG_E         R23, R0, ((_sp+1)*98304 + 96), CTRL_WR(1, 2)
        S_FADD_R        R34, R34, R20, CTRL_WAIT(1, 1)
        S_FADD_R        R35, R35, R21, CTRL_ALU(6)
        S_FADD_R        R34, R34, R22, CTRL_WAIT(2, 1)
        S_FADD_R        R35, R35, R23, CTRL_ALU(6)
        %assign _sp (_sp + 2)
    %endrep

    S_NOP               CTRL_WAIT(16, 1)
    P3_KAHAN_GATES      R34, R35, R18, R19, R6, R24, R7, R20, R21, R22, R23
    S_BRA               .p1_have_gb, PRED_PT, CTRL_ALU(5)

.p1_read_sasb:
    S_MOV_C0            R0, 0x168, CTRL_ALU(1)              ; sa_va
    S_MOV_C0            R1, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R2, 0x170, CTRL_ALU(1)              ; sb_va
    S_MOV_C0            R3, 0x174, CTRL_ALU(6)
    S_IADD3_R           R4, R10, R80, RZ, CTRL_ALU(6)       ; t = t0 + tid
    S_IMAD_I            R5, R4,  64, R81, CTRL_ALU(6)       ; t*64 + vh
    S_IMAD_WIDE_U32_I   R0, R5,  4,  R0,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R5,  4,  R2,  CTRL_ALU(6)
    S_LDG_E             R6, R0, 128, CTRL_WR(0, 1)          ; log2_g (bar 0)
    S_LDG_E             R7, R2, 0,   CTRL_WR(1, 2)          ; beta   (bar 1)
    S_NOP               CTRL_WAIT(3, 1)

.p1_have_gb:
    ; Store beta[tid] to 0x7E00 + tid*4
    S_SHL_I             R8, R80, 2, CTRL_ALU(6)
    S_STS               R8, 0x7E00, R7, CTRL_RD(5, 1)

    ; 32-element Sklansky-Butterfly inclusive prefix sum within each warp (0 and 1)!
    S_MOV_R             R1, R6, CTRL_ALU(6)                 ; tot = log2_g
    %assign _sd 1
    %rep 5
        S_SHFL_BFLY     R11, R1, _sd, CTRL_WR(0, 1)
        S_LOP3_I        R12, R83, _sd, LOP3_AND, CTRL_ALU(6)
        S_ISETP_U32_I   CMP_NE, P2, R12, 0, CTRL_YLD(13)
        S_FADD_R        R6, R6, R11, CTRL_WAIT(1, 1), PRED_P2
        S_FADD_R        R1, R1, R11, CTRL_ALU(6)
        %assign _sd (_sd * 2)
    %endrep

    ; Warp 0 stores ell2[0..31] to 0x7D00 + tid*4 and tot0 (R1) to scratch 0x0000
    S_ISETP_U32_I       CMP_EQ, P2, R84, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R80, 0, CTRL_YLD(13)
    S_STS               R8, 0x7D00, R6, CTRL_RD(5, 1), PRED_P2
    S_STS               RZ, 0x0000, R1, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)

.p1_bar1:
    S_BAR_SYNC          CTRL_ALU(6)

    ; Warp 1 adds tot0 from 0x0000 -> stores ell2[32..63] to 0x7D00+tid*4 & tot_all to 0x0004
    S_ISETP_U32_I       CMP_EQ, P2, R84, 1, CTRL_YLD(13)
    S_BRA               .p1_bar2, PRED_NP2, CTRL_ALU(5)

    S_LDS               R2, RZ, 0x0000, CTRL_WR(0, 4)       ; tot0
    S_FADD_R            R6, R6, R2, CTRL_WAIT(1, 1)         ; ell2[32..63]
    S_FADD_R            R1, R1, R2, CTRL_ALU(6)             ; tot_all = ell2[63]
    S_ISETP_U32_I       CMP_EQ, P3, R83, 31, CTRL_YLD(13)
    S_STS               R8, 0x7D00, R6, CTRL_RD(5, 1)
    S_STS               RZ, 0x0004, R1, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)

.p1_bar2:
    S_BAR_SYNC          CTRL_ALU(6)

    ; Warps 0 & 1 compute q_g_scale (0x6000), k_d_scale (0x6100), k_bg_scale (0x7F00), g_end!
    S_ISETP_U32_I       CMP_GE, P0, R84, 2, CTRL_YLD(13)
    S_BRA               .p1_bar3, PRED_P0, CTRL_ALU(5)

    S_LDS               R1, RZ, 0x0004, CTRL_WR(0, 4)       ; tot_all = ell2[63]
    S_MOV_I             R3, F32_NEG_150, CTRL_WAIT(1, 1)
    S_FSUB_R            R4, R1, R6, CTRL_ALU(6)             ; ell2[63] - ell2[tid]
    S_FMAX_R            R5, R6, R3, CTRL_ALU(1)
    S_FMAX_R            R4, R4, R3, CTRL_ALU(6)
    S_FMIN_R            R5, R5, RZ, CTRL_ALU(1)
    S_FMIN_R            R4, R4, RZ, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R5, R5, CTRL_WR(0, 1)     ; q_g_scale
    S_MUFU              MUFU_EX2, R4, R4, CTRL_WR(1, 4)     ; k_d_scale

    S_FMUL_R            R9, R7, R5, CTRL_WAIT(1, 6)         ; k_bg_scale = beta * q_g_scale
    S_STS               R8, 0x6000, R5, CTRL_RD(5, 1)       ; q_g_scale (temp for Step 3)
    S_STS               R8, 0x6100, R4, CTRL_RD_WAIT(5, 2, 1) ; k_d_scale (temp for Step 2)
    S_STS               R8, 0x7F00, R9, CTRL_RD(5, 1)       ; k_bg_scale

    ; Thread tid==63 stores g_end = q_g_scale[63] -> wy_va + WY64_GEND_OFF + vh*64 + ch*4
    S_ISETP_U32_I       CMP_EQ, P3, R80, 63, CTRL_ALU(1)
    S_SHL_I             R11, R81, 6, CTRL_ALU(6)            ; vh * 64
    S_IMAD_I            R11, R82, 4, R11, CTRL_ALU(6)       ; + ch * 4
    S_IADD3_I           R11, R11, WY64_GEND_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R11, 1, R92, CTRL_ALU(6)
    S_STG_E             R10, 0, R5, CTRL_RD(4, 2), PRED_P3
    S_NOP               CTRL_WAIT(48, 1)

.p1_bar3:
    S_BAR_SYNC          CTRL_ALU(6)

    ; MANDATORY FIX #1: Every thread preloads its 4 beta (R112..R115) & 4 k_bg_scale (R116..R119)
    ; from 0x7E00..0x7FFF into persistent regs BEFORE A[1..63] ever touches 0x4000..0x7EFF!
    S_SHL_I             R0, R98, 2, CTRL_ALU(6)             ; t_row0 * 4
    S_LDS               R112, R0, (0x7E00 + 0),   CTRL_WR(0, 1)
    S_LDS               R113, R0, (0x7E00 + 64),  CTRL_WR(0, 1)
    S_LDS               R114, R0, (0x7E00 + 128), CTRL_WR(0, 1)
    S_LDS               R115, R0, (0x7E00 + 192), CTRL_WR(0, 1)
    S_LDS               R116, R0, (0x7F00 + 0),   CTRL_WR(0, 1)
    S_LDS               R117, R0, (0x7F00 + 64),  CTRL_WR(0, 1)
    S_LDS               R118, R0, (0x7F00 + 128), CTRL_WR(0, 1)
    S_LDS               R119, R0, (0x7F00 + 192), CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)

    ; ========================================================================
    ; Step 2: Load K[64, 128] -> smem_K (0x0000..0x3FFF, 0-way 16B swiz) + global K_d
    ;   4 passes: r = t_row0 + pass*16 (pass = 0..3)
    ; ========================================================================
    S_SHL_I             R0, R85, 9, CTRL_ALU(6)             ; kh * 512
    S_IADD3_I           R0, R0, 4096, RZ, CTRL_ALU(6)       ; + K offset
    S_IMAD_I            R0, R98, 20480, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R99, 32,    R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R0, 1, R90, CTRL_ALU(1)        ; k_src_ptr

    S_IADD3_I           R1, R94, WY64_KD_OFF, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R98, 256, R1, CTRL_ALU(6)
    S_IMAD_I            R1, R99, 16,  R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R1, 1, R92, CTRL_ALU(1)        ; kd_dst_ptr

    S_MOV_R             R30, R100, CTRL_ALU(1)              ; sts16_cur
    S_SHL_I             R31, R98,  2, CTRL_ALU(1)           ; kd_s_off = t_row0 * 4
    S_MOV_I             R32, 4, CTRL_ALU(1)                 ; pass counter
    S_MOV_I             R33, 1, CTRL_ALU(6)                 ; const 1

.p2_k_lp:
    S_LDG_E_128         R0,  R26, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R4,  R26, 16, CTRL_WR(1, 1)
    S_LDS               R16, R31, 0x6100, CTRL_WR(2, 2)     ; k_d_scale[r]
    S_NOP               CTRL_WAIT(7, 1)

    ; Raw K -> smem_K (0-way 16B swizzle!)
    P3_F32x8_TO_F16x8   0, 8, 20
    S_STS_128           R30, 0, R8, CTRL_RD(5, 1)

    ; K_d = K * k_d_scale -> global K_d
    %assign _k 0
    %rep 8
        S_FMUL_R        _k, _k, R16, CTRL_ALU(1)
        %assign _k (_k + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    P3_F32x8_TO_F16x8   0, 0, 20
    S_STG_E_128         R28, 0, R0, CTRL_RD(4, 2)

    S_IMAD_WIDE_U32_I   R26, R33, 327680, R26, CTRL_WAIT(48, 1) ; +16*20480B
    S_IMAD_WIDE_U32_I   R28, R33, 4096,   R28, CTRL_ALU(1)      ; +16*256B
    S_IADD3_I           R30, R30, 4096,   RZ,  CTRL_ALU(1)
    S_IADD3_I           R31, R31, 64,     RZ,  CTRL_ALU(1)
    S_IADD3_I           R32, R32, -1,     RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R32, 0, CTRL_YLD(13)
    S_BRA               .p2_k_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 3: Process Q[64, 128] in TWO 32x128 halves in 0x4000..0x5FFF ->
    ;         global Q_g + causal M_qk[64, 64] -> global M_qk!
    ;         (0x6000..0x60FF q_g_scale & 0x7D00..0x7FFF ell2 untouched!)
    ; ========================================================================
    S_SHL_I             R0, R85, 9, CTRL_ALU(6)             ; kh * 512 (Q offset = 0)
    S_IMAD_I            R0, R98, 20480, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R99, 32,    R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R0, 1, R90, CTRL_ALU(1)        ; q_src_half

    S_IADD3_I           R1, R94, WY64_QG_OFF, RZ, CTRL_ALU(6)
    S_IMAD_I            R1, R98, 256, R1, CTRL_ALU(6)
    S_IMAD_I            R1, R99, 16,  R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R1, 1, R92, CTRL_ALU(1)        ; qg_dst_half

    S_MOV_I             R60, 0, CTRL_ALU(1)                 ; qh_row_off = 0, then 32
    S_MOV_I             R61, 1, CTRL_ALU(6)                 ; const 1

.p3_qhalf_lp:
    ; Load 32x128 Q half (2 passes of 16 rows) -> 0x4000..0x5FFF + global Q_g
    S_SHL_I             R31, R98, 2, CTRL_ALU(1)            ; t_row0 * 4
    S_SHL_I             R32, R60, 2, CTRL_ALU(6)            ; qh_row_off * 4
    S_IADD3_R           R31, R31, R32, RZ, CTRL_ALU(6)      ; (qh_row_off + t_row0) * 4

    %assign _qp 0
    %rep 2
        S_LDG_E_128     R0,  R36, (_qp*327680 + 0),  CTRL_WR(0, 1)
        S_LDG_E_128     R4,  R36, (_qp*327680 + 16), CTRL_WR(1, 1)
        S_LDS           R16, R31, (0x6000 + _qp*64), CTRL_WR(2, 2)
        S_NOP           CTRL_WAIT(7, 1)

        P3_F32x8_TO_F16x8 0, 8, 20
        S_STS_128       R100, (0x4000 + _qp*4096), R8, CTRL_RD(5, 1)

        %assign _k 0
        %rep 8
            S_FMUL_R    _k, _k, R16, CTRL_ALU(1)
            %assign _k (_k + 1)
        %endrep
        S_NOP           CTRL_ALU(5)
        P3_F32x8_TO_F16x8 0, 0, 20
        S_STG_E_128     R38, (_qp*4096), R0, CTRL_RD(4, 2)
        S_NOP           CTRL_WAIT(48, 1)
        %assign _qp (_qp + 1)
    %endrep

    S_BAR_SYNC          CTRL_ALU(6)

    ; Compute QK_half[32, 64] = smem_Q_half (0x4000) @ smem_K (0x0000)^T -> R40..R47!
    ; Warp-uniform skip when qh_row_off == 0 && wn == 1 (strictly upper triangle = 0)!
    S_ISETP_U32_I       CMP_EQ, P0, R60, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R87, 1, CTRL_YLD(13)
    S_BRA               .p3_do_qk, PRED_NP0, CTRL_ALU(5)
    S_BRA               .p3_do_qk, PRED_NP1, CTRL_ALU(5)

    %assign _z 40
    %rep 8
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
    %endrep
    S_BRA               .p3_store_mqk, PRED_PT, CTRL_ALU(5)

.p3_do_qk:
    S_IADD3_I           R26, R96, 0x4000, RZ, CTRL_ALU(6)   ; smem_Q_half base
    P3_WY64_RC_128      40, R26, R97

    ; Apply causal mask (r >= c) * 2^(ell2[r] - ell2[c]) reading ell2 from 0x7D00!
    S_IMAD_I            R20, R86, 8,  R88, CTRL_ALU(6)      ; wm*8 + row_c0
    S_IADD3_R           R20, R20, R60, RZ, CTRL_ALU(6)      ; r0 = qh_row_off + wm*8 + row_c0
    S_IADD3_I           R21, R20, 2,  RZ, CTRL_ALU(1)       ; r2
    S_IMAD_I            R22, R87, 32, R89, CTRL_ALU(6)      ; c0 = wn*32 + col_c0
    S_IADD3_I           R23, R22, 1,  RZ, CTRL_ALU(1)       ; c1
    S_IADD3_I           R24, R22, 4,  RZ, CTRL_ALU(1)       ; c4
    S_IADD3_I           R25, R22, 5,  RZ, CTRL_ALU(6)       ; c5

    S_SHL_I             R0, R20, 2, CTRL_ALU(1)
    S_SHL_I             R1, R21, 2, CTRL_ALU(1)
    S_SHL_I             R2, R22, 2, CTRL_ALU(1)
    S_SHL_I             R3, R24, 2, CTRL_ALU(6)
    S_LDS               R26, R0, 0x7D00, CTRL_WR(0, 1)      ; ell2[r0]
    S_LDS               R27, R1, 0x7D00, CTRL_WR(0, 1)      ; ell2[r2]
    S_LDS_64            R30, R2, 0x7D00, CTRL_WR(1, 1)      ; ell2[c0, c1]
    S_LDS_64            R32, R3, 0x7D00, CTRL_WR(1, 2)      ; ell2[c4, c5]
    S_MOV_I             R34, F32_NEG_150, CTRL_WAIT(3, 6)

    P3_WY64_DECAY_ROW   CMP_GE, 0, R20, R26, RZ, R40, R41, R44, R45
    P3_WY64_DECAY_ROW   CMP_GE, 0, R21, R27, RZ, R42, R43, R46, R47

.p3_store_mqk:
    ; Store M_qk[64, 64] FP16 (stride 128B/row) -> wy_va + WY64_MQK_OFF + off_8k + r0*128 + c0*2
    S_IMAD_I            R20, R86, 8,  R88, CTRL_ALU(6)
    S_IADD3_R           R20, R20, R60, RZ, CTRL_ALU(6)      ; r0
    S_IMAD_I            R22, R87, 32, R89, CTRL_ALU(6)      ; c0
    S_SHL_I             R0,  R20, 7, CTRL_ALU(6)            ; r0 * 128
    S_IMAD_I            R0,  R22, 2, R0, CTRL_ALU(6)
    S_IADD3_R           R0,  R0, R95, RZ, CTRL_ALU(6)
    S_IADD3_I           R0,  R0, WY64_MQK_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R0, 1, R92, CTRL_ALU(6)

    S_F2F_F16_F32       R0, R40, CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, R41, CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, R44, CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, R45, CTRL_WR(3, 4)
    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R2, R2, 0x5410, R3, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R4, R42, CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, R43, CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, R46, CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, R47, CTRL_WR(3, 4)
    S_STG_E             R28, 0,   R0, CTRL_RD(4, 1)
    S_STG_E             R28, 8,   R2, CTRL_RD(4, 1)
    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STG_E             R28, 256, R4, CTRL_RD(4, 1)
    S_STG_E             R28, 264, R6, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)

    S_BAR_SYNC          CTRL_ALU(6)

    ; Advance to second 32-row half (qh_row_off = 32)
    S_IMAD_WIDE_U32_I   R36, R61, 655360, R36, CTRL_ALU(1)  ; +32*20480B
    S_IMAD_WIDE_U32_I   R38, R61, 8192,   R38, CTRL_ALU(1)  ; +32*256B
    S_IADD3_I           R60, R60, 32,     RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R60, 64, CTRL_YLD(13)
    S_BRA               .p3_qhalf_lp, PRED_P0, CTRL_ALU(5)

    ; ========================================================================
    ; Step 4: KK[64, 64] = smem_K @ smem_K^T (2 panels/warp: top R40..R47, bot R48..R55)
    ;         Apply strictly-lower A[i,j] in REGISTERS -> BAR.SYNC ->
    ;         write A[1..63, 0..63] FP32 into 0x4000..0x7EFF (0x3F00 + r*256 + c*4)!
    ; ========================================================================
    ; Top panel (rows 0..31): skip HMMA when wn == 1 (strictly upper -> 0)!
    S_ISETP_U32_I       CMP_EQ, P0, R87, 1, CTRL_YLD(13)
    S_BRA               .p4_top_zero, PRED_P0, CTRL_ALU(5)
    P3_WY64_RC_128      40, R96, R97
    S_BRA               .p4_bot, PRED_PT, CTRL_ALU(5)

.p4_top_zero:
    %assign _z 40
    %rep 8
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
    %endrep

.p4_bot:
    ; Bottom panel (rows 32..63): sA_rc_base0 + 0x2000
    S_IADD3_I           R26, R96, 0x2000, RZ, CTRL_ALU(6)
    P3_WY64_RC_128      48, R26, R97

    ; Load ell2[c0,c1,c4,c5] ONCE + ell2/beta for top (r0, r2) and bot (r0+32, r2+32)
    ; BEFORE BAR.SYNC so 0x7D00..0x7EFF is 100% read-only before any STS to 0x4000..0x7EFF!
    S_IMAD_I            R20, R86, 8,  R88, CTRL_ALU(6)      ; r0_top (0..31)
    S_IADD3_I           R21, R20, 2,  RZ,  CTRL_ALU(1)      ; r2_top
    S_IMAD_I            R22, R87, 32, R89, CTRL_ALU(6)      ; c0 (0..63)
    S_IADD3_I           R23, R22, 1,  RZ,  CTRL_ALU(1)      ; c1
    S_IADD3_I           R24, R22, 4,  RZ,  CTRL_ALU(1)      ; c4
    S_IADD3_I           R25, R22, 5,  RZ,  CTRL_ALU(6)      ; c5

    S_SHL_I             R0, R20, 2, CTRL_ALU(1)
    S_SHL_I             R1, R21, 2, CTRL_ALU(1)
    S_SHL_I             R2, R22, 2, CTRL_ALU(1)
    S_SHL_I             R3, R24, 2, CTRL_ALU(6)

    S_LDS_64            R30, R2, 0x7D00, CTRL_WR(1, 1)      ; ell2[c0, c1]
    S_LDS_64            R32, R3, 0x7D00, CTRL_WR(1, 1)      ; ell2[c4, c5]
    S_LDS               R26, R0, 0x7D00, CTRL_WR(0, 1)      ; ell2[r0_top]
    S_LDS               R27, R1, 0x7D00, CTRL_WR(0, 1)      ; ell2[r2_top]
    S_LDS               R28, R0, 0x7E00, CTRL_WR(0, 1)      ; beta[r0_top]
    S_LDS               R29, R1, 0x7E00, CTRL_WR(0, 1)      ; beta[r2_top]
    S_LDS               R36, R0, (0x7D00+128), CTRL_WR(2, 1); ell2[r0_bot]
    S_LDS               R37, R1, (0x7D00+128), CTRL_WR(2, 1); ell2[r2_bot]
    S_LDS               R38, R0, (0x7E00+128), CTRL_WR(2, 1); beta[r0_bot]
    S_LDS               R39, R1, (0x7E00+128), CTRL_WR(2, 2); beta[r2_bot]
    S_MOV_I             R34, F32_NEG_150, CTRL_WAIT(7, 6)

    ; Top panel strictly-lower A[r_top, c] -> R40..R47
    P3_WY64_DECAY_ROW   CMP_GT, 1, R20, R26, R28, R40, R41, R44, R45
    P3_WY64_DECAY_ROW   CMP_GT, 1, R21, R27, R29, R42, R43, R46, R47

    ; Bot panel strictly-lower A[r_bot, c] -> R48..R55
    S_IADD3_I           R26, R20, 32, RZ, CTRL_ALU(1)       ; r0_bot (32..63)
    S_IADD3_I           R27, R21, 32, RZ, CTRL_ALU(6)       ; r2_bot
    P3_WY64_DECAY_ROW   CMP_GT, 1, R26, R36, R38, R48, R49, R52, R53
    P3_WY64_DECAY_ROW   CMP_GT, 1, R27, R37, R39, R50, R51, R54, R55

    ; MANDATORY BARRIER: all 8 warps finished reading 0x7D00..0x7EFF -> safe to write A[1..63]!
    S_BAR_SYNC          CTRL_ALU(6)

    ; Store A[1..63, 0..63] FP32 into 0x4000..0x7EFF (offset = 0x3F00 + r*256 + c*4)!
    ; Guard r0_top >= 1 (skip row 0! r2_top >= 2 and r_bot >= 32 ALWAYS >= 1!)
    S_ISETP_U32_I       CMP_NE, P4, R20, 0, CTRL_ALU(1)
    S_SHL_I             R0, R20, 8, CTRL_ALU(1)             ; r0_top * 256
    S_SHL_I             R1, R22, 2, CTRL_ALU(6)             ; c0 * 4
    S_IADD3_R           R0, R0, R1, RZ, CTRL_YLD(13)        ; base_top

    S_STS_64            R0, (0x3F00 + 0),          R40, CTRL_RD(5, 1), PRED_P4
    S_STS_64            R0, (0x3F00 + 16),         R44, CTRL_RD(5, 1), PRED_P4
    S_STS_64            R0, (0x3F00 + 512),        R42, CTRL_RD(5, 1)
    S_STS_64            R0, (0x3F00 + 512 + 16),   R46, CTRL_RD(5, 1)
    S_STS_64            R0, (0x3F00 + 8192),       R48, CTRL_RD(5, 1)
    S_STS_64            R0, (0x3F00 + 8192 + 16),  R52, CTRL_RD(5, 1)
    S_STS_64            R0, (0x3F00 + 8704),       R50, CTRL_RD(5, 1)
    S_STS_64            R0, (0x3F00 + 8704 + 16),  R54, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 5: Exact FP32 64x64 Lower-Triangular Inversion T = (I + A)^(-1)
    ;         In-place in 0x4000..0x7EFF (0x3F00 + r*256 + c*4, implicit unit row 0!)
    ;         MANDATORY FIX #2: Unit-lower triangularity -> k=0 NEVER accessed!
    ; ========================================================================

    ; --- Level 1: 8 warps invert 8x (8x8) diagonal blocks b = warp_id (0..7) ---
    S_LOP3_I            R10, R83, 7, LOP3_AND, CTRL_ALU(1)  ; j = lane & 7
    S_ISETP_U32_I       CMP_LT, P6, R83, 8, CTRL_ALU(1)     ; P6 = (lane < 8)
    S_ISETP_U32_I       CMP_NE, P5, R84, 0, CTRL_ALU(1)     ; b != 0
    S_IMAD_I            R12, R84, 2080, RZ, CTRL_ALU(6)     ; b * (8*256 + 8*4)
    S_IMAD_I            R12, R10, 4, R12, CTRL_ALU(6)       ; base = b*2080 + j*4
    S_MOV_I             R11, F32_ONE, CTRL_ALU(1)

    ; Row i = 0: T_bb[0, j] = (j == 0) ? 1.0f : 0.0f; store ONLY if b != 0 && lane < 8!
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_YLD(13)
    S_FSEL_R            R0, R11, RZ, P0, CTRL_ALU(1)
    ; Combine P4 = P6 && P5 via SEL on integer mask
    S_MOV_I             R13, 1, CTRL_ALU(6)
    S_SEL_R             R14, R13, RZ, P6, CTRL_ALU(6)
    S_SEL_R             R14, R14, RZ, P5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R14, 0, CTRL_YLD(13)
    S_STS               R12, 0x3F00, R0, CTRL_RD(5, 2), PRED_P4

    ; Rows i = 1..7 (r_abs = b*8 + i >= 1 ALWAYS!)
    %assign _ti 1
    %rep 7
        S_LDS           R8, R12, (0x3F00 + _ti*256), CTRL_WR(0, 4)
        S_FSUB_R        R8, RZ, R8, CTRL_WAIT(1, 6)         ; -A[i, j]
        S_SHFL_IDX      R9, R8, 0, CTRL_WR(0, 4)
        S_FMUL_R        _ti, R9, R0, CTRL_WAIT(1, 6)
        %assign _tm 1
        %rep (_ti - 1)
            S_SHFL_IDX  R9, R8, _tm, CTRL_WR(0, 4)
            S_FFMA_R    _ti, R9, _tm, _ti, CTRL_WAIT(1, 6)
            %assign _tm (_tm + 1)
        %endrep
        S_ISETP_U32_I   CMP_EQ, P0, R10, _ti, CTRL_YLD(13)
        S_FSEL_R        _ti, R11, _ti, P0, CTRL_ALU(6)
        S_STS           R12, (0x3F00 + _ti*256), _ti, CTRL_RD(5, 2), PRED_P6
        %assign _ti (_ti + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Level 2: 4x parallel 8x8 off-diag merges (1 elem/thread, 256 threads) ---
    ;   g = tid >> 6 (0..3), r = (tid >> 3) & 7 (0..7), c = tid & 7 (0..7)
    ;   r_abs = g*16 + 8 + r (>= 8), c_abs = g*16 + c
    ;   2a: X[r,c] = A[r_abs, c_abs] + sum_{k=1..7, k>c} A[r_abs, g*16+k] * T[g*16+k, c_abs]
    ;   2b: T[r,c] = -(X[r,c] + sum_{k=0..6, k<r} T[r_abs, g*16+8+k] * X[g*16+8+k, c_abs])
    S_SHF_R_U32_I       R10, R80, 6, CTRL_ALU(1)            ; g (0..3)
    S_SHF_R_U32_I       R11, R80, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R80, 7, LOP3_AND, CTRL_ALU(6)  ; c (0..7)
    S_LOP3_I            R11, R11, 7, LOP3_AND, CTRL_ALU(6)  ; r (0..7)
    S_SHL_I             R13, R10, 4, CTRL_ALU(6)            ; g16 = g * 16
    S_IADD3_R           R14, R13, R11, RZ, CTRL_ALU(1)
    S_IADD3_R           R15, R13, R12, RZ, CTRL_ALU(6)      ; c_abs = g16 + c
    S_IADD3_I           R14, R14, 8,   RZ, CTRL_ALU(6)      ; r_abs = g16 + 8 + r

    ; Precompute bases: row_base (R16) = r_abs*256 + g16*4, col_base (R17) = g16*256 + c_abs*4
    ;                   dst_addr (R18) = r_abs*256 + c_abs*4
    S_SHL_I             R16, R14, 8, CTRL_ALU(1)
    S_SHL_I             R17, R13, 8, CTRL_ALU(1)
    S_SHL_I             R19, R15, 2, CTRL_ALU(6)            ; c_abs * 4
    S_IADD3_R           R18, R16, R19, RZ, CTRL_ALU(1)      ; dst_addr
    S_IADD3_R           R17, R17, R19, RZ, CTRL_ALU(1)      ; col_base (k=0 -> NEVER used!)
    S_IMAD_I            R16, R13, 4, R16, CTRL_ALU(6)       ; row_base (r_abs, g16+0)

    S_LDS               R0, R18, 0x3F00, CTRL_WR(0, 4)      ; X = A[r_abs, c_abs]
    S_NOP               CTRL_WAIT(1, 1)

    ; Step 2a: k = 1..7 (k=0 NEVER accessed! Uniform across warp -> 0 divergence!)
    %assign _k2 1
    %rep 7
        S_LDS           R2, R16, (0x3F00 + _k2*4),   CTRL_WR(0, 1)
        S_LDS           R3, R17, (0x3F00 + _k2*256), CTRL_WR(1, 1)
        S_ISETP_U32_I   CMP_LT, P0, R12, _k2, CTRL_YLD(13)  ; c < k  <=>  k > c
        S_FFMA_R        R0, R2, R3, R0, CTRL_WAIT(3, 6), PRED_P0
        %assign _k2 (_k2 + 1)
    %endrep

    S_BAR_SYNC          CTRL_ALU(6)
    S_STS               R18, 0x3F00, R0, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Step 2b: k = 0..6 (bot block rows g16+8+k >= 8 ALWAYS!)
    %assign _k2 0
    %rep 7
        S_LDS           R2, R16, (0x3F00 + (8+_k2)*4),   CTRL_WR(0, 1)
        S_LDS           R3, R17, (0x3F00 + (8+_k2)*256), CTRL_WR(1, 1)
        S_ISETP_U32_I   CMP_GT, P0, R11, _k2, CTRL_YLD(13)  ; r > k  <=>  k < r
        S_FFMA_R        R0, R2, R3, R0, CTRL_WAIT(3, 6), PRED_P0
        %assign _k2 (_k2 + 1)
    %endrep
    S_FSUB_R            R0, RZ, R0, CTRL_ALU(6)             ; negate!

    S_BAR_SYNC          CTRL_ALU(6)
    S_STS               R18, 0x3F00, R0, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Level 3: 2x parallel 16x16 off-diag merges (2 elems/thread, 256 threads) ---
    ;   g = tid >> 7 (0..1), r_base = (tid >> 4) & 7 (0..7), c = tid & 15 (0..15)
    ;   rows p=0 (r_base) & p=1 (r_base+8); r_abs0 = g*32 + 16 + r_base, c_abs = g*32 + c
    S_SHF_R_U32_I       R10, R80, 7, CTRL_ALU(1)            ; g (0..1)
    S_SHF_R_U32_I       R11, R80, 4, CTRL_ALU(1)
    S_LOP3_I            R12, R80, 15, LOP3_AND, CTRL_ALU(6) ; c (0..15)
    S_LOP3_I            R11, R11, 7,  LOP3_AND, CTRL_ALU(6) ; r0 (0..7)
    S_SHL_I             R13, R10, 5, CTRL_ALU(6)            ; g32 = g * 32
    S_IADD3_R           R14, R13, R11, RZ, CTRL_ALU(1)
    S_IADD3_R           R15, R13, R12, RZ, CTRL_ALU(6)      ; c_abs = g32 + c
    S_IADD3_I           R14, R14, 16,  RZ, CTRL_ALU(6)      ; r_abs0 = g32 + 16 + r0

    S_SHL_I             R16, R14, 8, CTRL_ALU(1)            ; r_abs0 * 256
    S_SHL_I             R17, R13, 8, CTRL_ALU(1)            ; g32 * 256
    S_SHL_I             R19, R15, 2, CTRL_ALU(6)            ; c_abs * 4
    S_IADD3_R           R18, R16, R19, RZ, CTRL_ALU(1)      ; dst0
    S_IADD3_R           R17, R17, R19, RZ, CTRL_ALU(1)      ; col_base
    S_IMAD_I            R16, R13, 4, R16, CTRL_ALU(6)       ; row_base0

    S_LDS               R0, R18, (0x3F00 + 0),    CTRL_WR(0, 1) ; A[r_abs0, c_abs]
    S_LDS               R1, R18, (0x3F00 + 2048), CTRL_WR(0, 2) ; A[r_abs1, c_abs]
    S_NOP               CTRL_WAIT(1, 1)

    ; Step 3a: runtime loop k = 1..15 (k=0 NEVER accessed!)
    S_MOV_I             R20, 1, CTRL_ALU(1)                 ; k = 1
    S_IADD3_I           R21, R16, 4,   RZ, CTRL_ALU(1)      ; row_cur0 = row_base0 + 1*4
    S_IADD3_I           R22, R17, 256, RZ, CTRL_ALU(6)      ; col_cur  = col_base + 1*256
.p5_l3a_lp:
    S_LDS               R2, R21, (0x3F00 + 0),    CTRL_WR(0, 1)
    S_LDS               R3, R21, (0x3F00 + 2048), CTRL_WR(0, 1)
    S_LDS               R4, R22, 0x3F00,          CTRL_WR(1, 1)
    S_ISETP_U32_R       CMP_GT, P0, R20, R12, CTRL_YLD(13)  ; k > c
    S_FFMA_R            R0, R2, R4, R0, CTRL_WAIT(3, 1), PRED_P0
    S_FFMA_R            R1, R3, R4, R1, CTRL_ALU(1),     PRED_P0
    S_IADD3_I           R20, R20, 1,   RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 4,   RZ, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R20, 16, CTRL_YLD(13)
    S_BRA               .p5_l3a_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)
    S_STS               R18, (0x3F00 + 0),    R0, CTRL_RD(5, 1)
    S_STS               R18, (0x3F00 + 2048), R1, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Step 3b: runtime loop k = 0..14 (bot rows g32+16+k >= 16 ALWAYS!)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_IADD3_I           R21, R16, 64,   RZ, CTRL_ALU(1)     ; +16*4
    S_IADD3_I           R22, R17, 4096, RZ, CTRL_ALU(1)     ; +16*256
    S_IADD3_I           R23, R11, 8,    RZ, CTRL_ALU(6)     ; r1 = r0 + 8
.p5_l3b_lp:
    S_LDS               R2, R21, (0x3F00 + 0),    CTRL_WR(0, 1)
    S_LDS               R3, R21, (0x3F00 + 2048), CTRL_WR(0, 1)
    S_LDS               R4, R22, 0x3F00,          CTRL_WR(1, 1)
    S_ISETP_U32_R       CMP_LT, P0, R20, R11, CTRL_ALU(1)   ; k < r0
    S_ISETP_U32_R       CMP_LT, P1, R20, R23, CTRL_YLD(13)  ; k < r1
    S_FFMA_R            R0, R2, R4, R0, CTRL_WAIT(3, 1), PRED_P0
    S_FFMA_R            R1, R3, R4, R1, CTRL_ALU(1),     PRED_P1
    S_IADD3_I           R20, R20, 1,   RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 4,   RZ, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P2, R20, 15, CTRL_YLD(13)
    S_BRA               .p5_l3b_lp, PRED_P2, CTRL_ALU(5)

    S_FSUB_R            R0, RZ, R0, CTRL_ALU(1)
    S_FSUB_R            R1, RZ, R1, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_STS               R18, (0x3F00 + 0),    R0, CTRL_RD(5, 1)
    S_STS               R18, (0x3F00 + 2048), R1, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Level 4: 1x 32x32 off-diag merge (4 elems/thread, 256 threads, 0-WAY BANK CONFLICT!) ---
    ;   r_base = warp_id (0..7, WARP-UNIFORM!), c = lane (0..31 -> 32 distinct banks!)
    ;   rows p=0..3: r_p = warp_id + p*8; r_abs_p = 32 + r_p (32..63)
    S_IADD3_I           R14, R84, 32, RZ, CTRL_ALU(6)       ; r_abs0 = 32 + warp_id
    S_SHL_I             R16, R14, 8,  CTRL_ALU(1)           ; row_base0 = r_abs0 * 256
    S_SHL_I             R17, R83, 2,  CTRL_ALU(6)           ; col_base  = c * 4
    S_IADD3_R           R18, R16, R17, RZ, CTRL_ALU(6)      ; dst0 = r_abs0*256 + c*4

    S_LDS               R0, R18, (0x3F00 + 0),    CTRL_WR(0, 1)
    S_LDS               R1, R18, (0x3F00 + 2048), CTRL_WR(0, 1)
    S_LDS               R2, R18, (0x3F00 + 4096), CTRL_WR(0, 1)
    S_LDS               R3, R18, (0x3F00 + 6144), CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)

    ; Step 4a: runtime loop k = 1..31 (k=0 NEVER accessed! 0-way broadcast A + 0-way T[k,c]!)
    S_MOV_I             R20, 1, CTRL_ALU(1)                 ; k = 1
    S_IADD3_I           R21, R16, 4,   RZ, CTRL_ALU(1)      ; row_cur0 = r_abs0*256 + 1*4
    S_IADD3_I           R22, R17, 256, RZ, CTRL_ALU(6)      ; col_cur  = 1*256 + c*4
.p5_l4a_lp:
    S_LDS               R4, R21, (0x3F00 + 0),    CTRL_WR(0, 1)
    S_LDS               R5, R21, (0x3F00 + 2048), CTRL_WR(0, 1)
    S_LDS               R6, R21, (0x3F00 + 4096), CTRL_WR(0, 1)
    S_LDS               R7, R21, (0x3F00 + 6144), CTRL_WR(0, 1)
    S_LDS               R8, R22, 0x3F00,          CTRL_WR(1, 1)
    S_ISETP_U32_R       CMP_GT, P0, R20, R83, CTRL_YLD(13)  ; k > c
    S_FFMA_R            R0, R4, R8, R0, CTRL_WAIT(3, 1), PRED_P0
    S_FFMA_R            R1, R5, R8, R1, CTRL_ALU(1),     PRED_P0
    S_FFMA_R            R2, R6, R8, R2, CTRL_ALU(1),     PRED_P0
    S_FFMA_R            R3, R7, R8, R3, CTRL_ALU(1),     PRED_P0
    S_IADD3_I           R20, R20, 1,   RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 4,   RZ, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R20, 32, CTRL_YLD(13)
    S_BRA               .p5_l4a_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)
    S_STS               R18, (0x3F00 + 0),    R0, CTRL_RD(5, 1)
    S_STS               R18, (0x3F00 + 2048), R1, CTRL_RD(5, 1)
    S_STS               R18, (0x3F00 + 4096), R2, CTRL_RD(5, 1)
    S_STS               R18, (0x3F00 + 6144), R3, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Step 4b: runtime loop k = 0..30 (bot rows 32+k >= 32 ALWAYS! 0-way!)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_IADD3_I           R21, R16, 128,  RZ, CTRL_ALU(1)     ; +32*4
    S_IADD3_I           R22, R17, 8192, RZ, CTRL_ALU(1)     ; +32*256
    S_IADD3_I           R23, R84, 8,    RZ, CTRL_ALU(1)     ; r1 = w + 8
    S_IADD3_I           R24, R84, 16,   RZ, CTRL_ALU(1)     ; r2 = w + 16
    S_IADD3_I           R25, R84, 24,   RZ, CTRL_ALU(6)     ; r3 = w + 24
.p5_l4b_lp:
    S_LDS               R4, R21, (0x3F00 + 0),    CTRL_WR(0, 1)
    S_LDS               R5, R21, (0x3F00 + 2048), CTRL_WR(0, 1)
    S_LDS               R6, R21, (0x3F00 + 4096), CTRL_WR(0, 1)
    S_LDS               R7, R21, (0x3F00 + 6144), CTRL_WR(0, 1)
    S_LDS               R8, R22, 0x3F00,          CTRL_WR(1, 1)
    S_ISETP_U32_R       CMP_LT, P0, R20, R84, CTRL_ALU(1)   ; k < r0
    S_ISETP_U32_R       CMP_LT, P1, R20, R23, CTRL_ALU(1)   ; k < r1
    S_ISETP_U32_R       CMP_LT, P2, R20, R24, CTRL_ALU(1)   ; k < r2
    S_ISETP_U32_R       CMP_LT, P3, R20, R25, CTRL_YLD(13)  ; k < r3
    S_FFMA_R            R0, R4, R8, R0, CTRL_WAIT(3, 1), PRED_P0
    S_FFMA_R            R1, R5, R8, R1, CTRL_ALU(1),     PRED_P1
    S_FFMA_R            R2, R6, R8, R2, CTRL_ALU(1),     PRED_P2
    S_FFMA_R            R3, R7, R8, R3, CTRL_ALU(1),     PRED_P3
    S_IADD3_I           R20, R20, 1,   RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 4,   RZ, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P4, R20, 31, CTRL_YLD(13)
    S_BRA               .p5_l4b_lp, PRED_P4, CTRL_ALU(5)

    S_FSUB_R            R0, RZ, R0, CTRL_ALU(1)
    S_FSUB_R            R1, RZ, R1, CTRL_ALU(1)
    S_FSUB_R            R2, RZ, R2, CTRL_ALU(1)
    S_FSUB_R            R3, RZ, R3, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_STS               R18, (0x3F00 + 0),    R0, CTRL_RD(5, 1)
    S_STS               R18, (0x3F00 + 2048), R1, CTRL_RD(5, 1)
    S_STS               R18, (0x3F00 + 4096), R2, CTRL_RD(5, 1)
    S_STS               R18, (0x3F00 + 6144), R3, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Step 5c: Pack FP32 T[64,64] (0x4000..0x7EFF, implicit row 0) -> FP16 smem_T_f16 (0x4000..0x5FFF)! ---
    ;   Map tid -> t_r = tid >> 4 (0..15), t_u8 = tid & 15 (0..15 -> 4 floats = LDS.128, 0-way!)
    ;   4 passes p = 0..3 -> pack into R24..R31 (8 FP16x2 regs) BEFORE BAR.SYNC -> 0-way STS.64!
    S_SHF_R_U32_I       R10, R80, 4, CTRL_ALU(1)            ; t_r (0..15)
    S_LOP3_I            R11, R80, 15, LOP3_AND, CTRL_ALU(6) ; t_u8 (0..15)
    S_SHL_I             R12, R10, 8, CTRL_ALU(1)            ; t_r * 256
    S_SHL_I             R13, R11, 4, CTRL_ALU(6)            ; t_u8 * 16
    S_IADD3_R           R12, R12, R13, RZ, CTRL_ALU(6)      ; fp32_base

    ; Pass 0 (r = t_r; synthesize row 0 if t_r == 0!)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_ALU(1)     ; t_r != 0
    S_ISETP_U32_I       CMP_EQ, P1, R11, 0, CTRL_YLD(13)    ; t_u8 == 0
    S_LDS_128           R0, R12, 0x3F00, CTRL_WR(0, 4), PRED_P0
    S_NOP               CTRL_WAIT(1, 1)
    S_MOV_I             R4, F32_ONE, CTRL_ALU(6)
    S_SEL_R             R5, R4, RZ, P1, CTRL_ALU(6)         ; 1.0f if (t_u8==0) else 0
    S_MOV_R             R0, R5, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R1, 0,  CTRL_ALU(1), PRED_NP0
    S_MOV_I             R2, 0,  CTRL_ALU(1), PRED_NP0
    S_MOV_I             R3, 0,  CTRL_ALU(6), PRED_NP0
    S_F2F_F16_F32       R4, R0, CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, R1, CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, R2, CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, R3, CTRL_WR(3, 4)
    S_PRMT_I            R24, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R25, R6, 0x5410, R7, CTRL_WAIT(12, 1)

    ; Passes 1..3 (r = t_r + p*16 >= 16 ALWAYS!)
    %assign _tp 1
    %rep 3
        S_LDS_128       R0, R12, (0x3F00 + _tp*4096), CTRL_WR(0, 4)
        S_NOP           CTRL_WAIT(1, 1)
        S_F2F_F16_F32   R4, R0, CTRL_WR(0, 1)
        S_F2F_F16_F32   R5, R1, CTRL_WR(1, 1)
        S_F2F_F16_F32   R6, R2, CTRL_WR(2, 1)
        S_F2F_F16_F32   R7, R3, CTRL_WR(3, 4)
        S_PRMT_I        (24 + _tp*2 + 0), R4, 0x5410, R5, CTRL_WAIT(3, 1)
        S_PRMT_I        (24 + _tp*2 + 1), R6, 0x5410, R7, CTRL_WAIT(12, 1)
        %assign _tp (_tp + 1)
    %endrep

    S_BAR_SYNC          CTRL_ALU(6)

    ; Write smem_T_f16 (0x4000..0x5FFF, 128B/row, 0-way u8 ^ (r & 7))
    S_LOP3_I            R14, R10, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R14, R11, R14, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R14, R14, 3, CTRL_ALU(1)
    S_SHL_I             R15, R10, 7, CTRL_ALU(6)
    S_IADD3_R           R14, R15, R14, RZ, CTRL_ALU(6)      ; dst_f16_0
    S_STS_64            R14, (0x4000 + 0),    R24, CTRL_RD(5, 1)
    S_STS_64            R14, (0x4000 + 2048), R26, CTRL_RD(5, 1)
    S_STS_64            R14, (0x4000 + 4096), R28, CTRL_RD(5, 1)
    S_STS_64            R14, (0x4000 + 6144), R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 6 (MANDATORY FIX #3): In-place 16B -> 8B RR reswizzle of smem_K
    ;         (0x0000..0x3FFF) + FP32 scale by preloaded k_bg_scale (R116..R119)!
    ; ========================================================================
    ; Load all 64B/thread (4x LDS.128, 0-way!) into R0..R15 BEFORE BAR.SYNC!
    S_LDS_128           R0,  R100, 0,     CTRL_WR(0, 1)
    S_LDS_128           R4,  R100, 4096,  CTRL_WR(0, 1)
    S_LDS_128           R8,  R100, 8192,  CTRL_WR(0, 1)
    S_LDS_128           R12, R100, 12288, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; For each pass p = 0..3: unpack FP16x8 -> FP32 (HADD2.F32, >=9c!), multiply by
    ; preloaded k_bg_scale (R116+p), pack FP16x8, and 0-way STS.64 in 8B RR swizzle!
    %assign _kp 0
    %rep 4
        %assign _src (_kp * 4)
        %assign _sc  (116 + _kp)
        ; Unpack 8 FP16 -> R16..R23 (8 back-to-back HADD2.F32 -> >=9c before reading R16!)
        S_F16_TO_F32_H0 R16, (_src+0), CTRL_ALU(1)
        S_F16_TO_F32_H1 R17, (_src+0), CTRL_ALU(1)
        S_F16_TO_F32_H0 R18, (_src+1), CTRL_ALU(1)
        S_F16_TO_F32_H1 R19, (_src+1), CTRL_ALU(1)
        S_F16_TO_F32_H0 R20, (_src+2), CTRL_ALU(1)
        S_F16_TO_F32_H1 R21, (_src+2), CTRL_ALU(1)
        S_F16_TO_F32_H0 R22, (_src+3), CTRL_ALU(1)
        S_F16_TO_F32_H1 R23, (_src+3), CTRL_ALU(9)
        ; Scale in FP32 by preloaded k_bg_scale
        S_FMUL_R        R16, R16, _sc, CTRL_ALU(1)
        S_FMUL_R        R17, R17, _sc, CTRL_ALU(1)
        S_FMUL_R        R18, R18, _sc, CTRL_ALU(1)
        S_FMUL_R        R19, R19, _sc, CTRL_ALU(1)
        S_FMUL_R        R20, R20, _sc, CTRL_ALU(1)
        S_FMUL_R        R21, R21, _sc, CTRL_ALU(1)
        S_FMUL_R        R22, R22, _sc, CTRL_ALU(1)
        S_FMUL_R        R23, R23, _sc, CTRL_ALU(6)
        ; Pack FP16x8 into R24..R27 (using R28..R31 as F2F temps) & 0-way STS.64
        P3_F32x8_TO_F16x8 16, 24, 28
        S_STS_64        R101, (_kp*4096), R24, CTRL_RD(5, 1)
        S_STS_64        R102, (_kp*4096), R26, CTRL_RD(5, 2)
        S_NOP           CTRL_WAIT(32, 1)
        %assign _kp (_kp + 1)
    %endrep
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 7: W[64, 128] = smem_T_f16 @ smem_K_bg (HMMA.RR) -> global WY64_W_OFF
    ; ========================================================================
    P3_WY64_T_MUL_X     p7_w

    S_IMAD_I            R0, R84, 8, R88, CTRL_ALU(6)        ; r0 = warp_id*8 + row_c0
    S_SHL_I             R0, R0,  8, CTRL_ALU(6)             ; r0 * 256
    S_IMAD_I            R0, R89, 2, R0, CTRL_ALU(6)         ; + col_c0 * 2
    S_IADD3_R           R0, R0, R94, RZ, CTRL_ALU(6)
    S_IADD3_I           R1, R0, WY64_W_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R1, 1, R92, CTRL_ALU(6)
    P3_WY64_STORE_4P_F16

    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Step 8: Load V[64, 128] * preloaded beta (R112..R115) -> smem_V_b (0x0000, 8B RR)
    ;         Compute U[64, 128] = smem_T_f16 @ smem_V_b -> global WY64_U_OFF!
    ; ========================================================================
    S_SHL_I             R0, R81, 9, CTRL_ALU(6)             ; vh * 512
    S_IADD3_I           R0, R0, 8192, RZ, CTRL_ALU(6)       ; + V offset
    S_IMAD_I            R0, R98, 20480, R0, CTRL_ALU(6)
    S_IMAD_I            R0, R99, 32,    R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R0, 1, R90, CTRL_ALU(6)        ; v_src_ptr

    %assign _vp 0
    %rep 4
        %assign _breg (112 + _vp)
        S_LDG_E_128     R0, R26, (_vp*327680 + 0),  CTRL_WR(0, 1)
        S_LDG_E_128     R4, R26, (_vp*327680 + 16), CTRL_WR(1, 2)
        S_FMUL_R        R0, R0, _breg, CTRL_WAIT(1, 1)
        S_FMUL_R        R1, R1, _breg, CTRL_ALU(1)
        S_FMUL_R        R2, R2, _breg, CTRL_ALU(1)
        S_FMUL_R        R3, R3, _breg, CTRL_ALU(1)
        S_FMUL_R        R4, R4, _breg, CTRL_WAIT(2, 1)
        S_FMUL_R        R5, R5, _breg, CTRL_ALU(1)
        S_FMUL_R        R6, R6, _breg, CTRL_ALU(1)
        S_FMUL_R        R7, R7, _breg, CTRL_ALU(6)
        P3_F32x8_TO_F16x8 0, 8, 20
        S_STS_64        R101, (_vp*4096), R8,  CTRL_RD(5, 1)
        S_STS_64        R102, (_vp*4096), R10, CTRL_RD(5, 2)
        S_NOP           CTRL_WAIT(32, 1)
        %assign _vp (_vp + 1)
    %endrep

    S_BAR_SYNC          CTRL_ALU(6)

    P3_WY64_T_MUL_X     p8_u

    S_IMAD_I            R0, R84, 8, R88, CTRL_ALU(6)
    S_SHL_I             R0, R0,  8, CTRL_ALU(6)
    S_IMAD_I            R0, R89, 2, R0, CTRL_ALU(6)
    S_IADD3_R           R0, R0, R94, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R0, 1, R92, CTRL_ALU(6)        ; WY64_U_OFF == 0
    P3_WY64_STORE_4P_F16

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256


; ============================================================================
; Pillar P3-1b: BT=64 Chunkwise WY Gated DeltaNet Recurrence (k_gdn_wy_recur_64_sm70)
;
;   BT = 64, grid = (48, 1, 1) [24 heads x 2 D-halves: vh = ctaid.x>>1, vt = ctaid.x&1]
;   block = 256 (8 warps = 4x2 warp grid), regs = 255 (max GP <= R205, FREE @ 48 CTAs!),
;   smem = 0xE000 (56.00 KB <= 64 KB uniform carveout!)
;
;   SMEM Layout (56.00 KB exact -- zero clobber, zero overflow, 0-way bank conflicts!):
;     0x0000..0x3FFF (16 KB): smem_A     (W_c -> Q_g_c [16B swiz], then K_d_c [8B RR])
;     0x4000..0x7FFF (16 KB): smem_S/Y   (S_tile FP16 [16B swiz] -> dead -> FP32 Y_c [64,64]!)
;     0x8000..0x9FFF ( 8 KB): smem_Uc    (U_c [64,64] FP16 [8B RR-u])
;     0xA000..0xBFFF ( 8 KB): smem_Ueff  (U_eff [64,64] FP16 [8B RR-u] -- separate from smem_Uc!)
;     0xC000..0xDFFF ( 8 KB): smem_M     (M_qk [64,64] FP16 [8B u8^(r&7)])
;
;   Mandatory correctness guarantees:
;     1. FP32 Y_c [64, 64] (16 KB) staged through DEAD 16 KB smem_S (0x4000..0x7FFF)
;        after Q_g @ S^T finishes -> 100% coalesced STG.E.128, NEVER overflows 8 KB smem_M!
;     2. Separate 8 KB smem_Uc (0x8000) & 8 KB smem_Ueff (0xA000) -> ZERO Panel-0/1 clobber!
;     3. Native HMMA.884.COL.ROW (0x5200) for S += U_eff^T @ K_d!
;     4. 2-panel RC with CTRL_REUSE_B for W@S^T & Q_g@S^T (2x less smem_S bandwidth!).
;     5. 0-way bank conflicts on EVERY STS/LDS across the entire kernel!
;
;   cbuf0 ABI (100% identical to k_gdn_wy_recur_32_v2_sm70):
;     c0[0x160] u64 wy_va        (ACT_BUFA_OFF scratch)
;     c0[0x168] u64 ssm_state_va ([24, 128, 128] f32)
;     c0[0x170] u64 y_out_va     ([B, 3072] f32)
;     c0[0x178] u64 state_va     ([+16] = B; n_chunks = B >> 6)
; ============================================================================

global k_gdn_wy_recur_64_sm70

; ----------------------------------------------------------------------------
; Helper: 2-Panel RC Matmul (acc_top, acc_bot) = smem_A[0..63, 128] @ smem_S[64, 128]^T
;   Shares B (smem_S) across Panel 0 (rows 0..31) & Panel 1 (rows 32..63) w/ CTRL_REUSE_B!
;   Uses dedicated MIO-addr regs R36..R38 (bar 0) & R40..R42 (bar 1) -> 0 MIO-addr WAR!
;   args: acc_top_base, acc_bot_base
;   Persistent: R123 = sA_rc_base0 (Panel 1 = +0x2000), R122 = sS_rc_base
;   Clobbers R0..R23, R36..R42. Uses bars 0..3.
; ----------------------------------------------------------------------------
%macro P3_REC64_2P_RC 2
    %assign _z 0
    %rep 8
        S_MOV_I         ((%1)+_z), F32_ZERO, CTRL_ALU(1)
        S_MOV_I         ((%2)+_z), F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
    %endrep

    ; Prologue c16 = 0 -> A_top(R0..R3), A_bot(R4..R7), B(R8..R11) on bar 0
    S_LDS_128           R0, R123, 0,      CTRL_WR(0, 1)
    S_LDS_128           R4, R123, 0x2000, CTRL_WR(0, 1)
    S_LDS_128           R8, R122, 0,      CTRL_WR(0, 2)

    %assign _c 0
    %rep 16
        %if (_c & 1) == 0
            ; Even step: compute on R0..R11 (bar 0), prefetch _c+1 into R12..R23 (bar 1)
            %if _c < 15
                S_LOP3_I    R40, R123, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R41, R122, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                %if _c == 0
                    S_LDS_128   R12, R40, 0,      CTRL_WR(1, 1)
                %else
                    S_LDS_128   R12, R40, 0,      CTRL_WR_WAIT(1, 8, 1)
                %endif
                S_LDS_128       R16, R40, 0x2000, CTRL_WR(1, 1)
                S_LDS_128       R20, R41, 0,      CTRL_WR(1, 2)
            %endif
            ; First K=4 half: A_top(0,1) & A_bot(4,5) x B(8,9)
            P3_HMMA_RC4     %1, 0, 8, (CTRL_WAIT(1, 2) | CTRL_REUSE_B), (CTRL_ALU(2) | CTRL_REUSE_B)
            P3_HMMA_RC4     %2, 4, 8, CTRL_ALU(2),                      CTRL_ALU(2)
            ; Second K=4 half: A_top(2,3) & A_bot(6,7) x B(10,11)
            P3_HMMA_RC4     %1, 2, 10, (CTRL_ALU(2) | CTRL_REUSE_B),    (CTRL_ALU(2) | CTRL_REUSE_B)
            %if _c < 14
                P3_HMMA_RC4 %2, 6, 10, CTRL_ALU(2),                     CTRL_RD(2, 2)
            %else
                P3_HMMA_RC4 %2, 6, 10, CTRL_ALU(2),                     CTRL_ALU(2)
            %endif
        %else
            ; Odd step: compute on R12..R23 (bar 1), prefetch _c+1 into R0..R11 (bar 0)
            %if _c < 15
                S_LOP3_I    R36, R123, ((_c+1)*16), LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I    R37, R122, ((_c+1)*16), LOP3_XOR, CTRL_ALU(6)
                S_LDS_128   R0,  R36, 0,      CTRL_WR_WAIT(0, 4, 1)
                S_LDS_128   R4,  R36, 0x2000, CTRL_WR(0, 1)
                S_LDS_128   R8,  R37, 0,      CTRL_WR(0, 2)
            %endif
            P3_HMMA_RC4     %1, 12, 20, (CTRL_WAIT(2, 2) | CTRL_REUSE_B), (CTRL_ALU(2) | CTRL_REUSE_B)
            P3_HMMA_RC4     %2, 16, 20, CTRL_ALU(2),                      CTRL_ALU(2)
            P3_HMMA_RC4     %1, 14, 22, (CTRL_ALU(2) | CTRL_REUSE_B),     (CTRL_ALU(2) | CTRL_REUSE_B)
            %if _c < 15
                P3_HMMA_RC4 %2, 18, 22, CTRL_ALU(2),                      CTRL_RD(3, 2)
            %else
                P3_HMMA_RC4 %2, 18, 22, CTRL_ALU(2),                      CTRL_WR(3, 2)
            %endif
        %endif
        %assign _c (_c + 1)
    %endrep
    S_NOP               CTRL_WAIT_YLD(8, 12)
    S_NOP               CTRL_YLD(12)
%endmacro

; ----------------------------------------------------------------------------
; Helper: Compute U_eff panel = U_c (from smem_Uc) - WS_acc -> smem_Ueff (+0x2000)
;   args: ws_base (176 or 184), panel_off (0 for Panel 0, 0x1000 for Panel 1)
;   Uses: R132..R135 = 0-way smem_Uc addresses (+0x2000 = smem_Ueff!)
; ----------------------------------------------------------------------------
%macro P3_REC64_UEFF_PANEL 2
    ; Load 4 FP16x2 words from smem_Uc (0-way LDS.32!)
    S_LDS               R0, R132, (%2), CTRL_WR(0, 1)       ; (r0, c0..1)
    S_LDS               R1, R133, (%2), CTRL_WR(0, 1)       ; (r0, c4..5)
    S_LDS               R2, R134, (%2), CTRL_WR(0, 1)       ; (r2, c0..1)
    S_LDS               R3, R135, (%2), CTRL_WR(0, 2)       ; (r2, c4..5)

    ; Unpack 8 FP16 -> FP32 (HADD2.F32, >=9c latency!)
    S_F16_TO_F32_H0     R4,  R0, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R5,  R0, CTRL_ALU(1)
    S_F16_TO_F32_H0     R6,  R1, CTRL_ALU(1)
    S_F16_TO_F32_H1     R7,  R1, CTRL_ALU(1)
    S_F16_TO_F32_H0     R8,  R2, CTRL_ALU(1)
    S_F16_TO_F32_H1     R9,  R2, CTRL_ALU(1)
    S_F16_TO_F32_H0     R10, R3, CTRL_ALU(1)
    S_F16_TO_F32_H1     R11, R3, CTRL_ALU(9)

    ; U_eff = U_c - WS
    S_FSUB_R            R4,  R4,  ((%1)+0), CTRL_ALU(1)
    S_FSUB_R            R5,  R5,  ((%1)+1), CTRL_ALU(1)
    S_FSUB_R            R6,  R6,  ((%1)+4), CTRL_ALU(1)
    S_FSUB_R            R7,  R7,  ((%1)+5), CTRL_ALU(1)
    S_FSUB_R            R8,  R8,  ((%1)+2), CTRL_ALU(1)
    S_FSUB_R            R9,  R9,  ((%1)+3), CTRL_ALU(1)
    S_FSUB_R            R10, R10, ((%1)+6), CTRL_ALU(1)
    S_FSUB_R            R11, R11, ((%1)+7), CTRL_ALU(6)

    ; Pack -> FP16x2 & store to smem_Ueff (+0x2000 from smem_Uc, 0-way STS.32!)
    S_F2F_F16_F32       R12, R4,  CTRL_WR(0, 1)
    S_F2F_F16_F32       R13, R5,  CTRL_WR(1, 1)
    S_F2F_F16_F32       R14, R6,  CTRL_WR(2, 1)
    S_F2F_F16_F32       R15, R7,  CTRL_WR(3, 4)
    S_PRMT_I            R0, R12, 0x5410, R13, CTRL_WAIT(3, 1)
    S_PRMT_I            R1, R14, 0x5410, R15, CTRL_WAIT(12, 1)

    S_F2F_F16_F32       R12, R8,  CTRL_WR(0, 1)
    S_F2F_F16_F32       R13, R9,  CTRL_WR(1, 1)
    S_F2F_F16_F32       R14, R10, CTRL_WR(2, 1)
    S_F2F_F16_F32       R15, R11, CTRL_WR(3, 4)
    S_STS               R132, ((%2) + 0x2000), R0, CTRL_RD(5, 1)
    S_STS               R133, ((%2) + 0x2000), R1, CTRL_RD(5, 1)
    S_PRMT_I            R2, R12, 0x5410, R13, CTRL_WAIT(3, 1)
    S_PRMT_I            R3, R14, 0x5410, R15, CTRL_WAIT(12, 6)
    S_STS               R134, ((%2) + 0x2000), R2, CTRL_RD(5, 1)
    S_STS               R135, ((%2) + 0x2000), R3, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

align 256
k_gdn_wy_recur_64_sm70:
    S_S2R               R110, SR_TID_X,   CTRL_WR(0, 1)     ; tid (0..255)
    S_S2R               R0,   SR_CTAID_X, CTRL_WR(1, 1)     ; ctaid.x (0..47 -> vh*2 + vt)
    S_S2R               R111, SR_LANEID,  CTRL_WR(2, 1)     ; lane (0..31)

    S_MOV_C0            R2, 0x178, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R3, 0x17c, CTRL_ALU(6)
    S_LDG_E             R4, R2, 16, CTRL_WR(4, 4)           ; B (bar 4)

    S_SHF_R_U32_I       R108, R4, 6, CTRL_WAIT(16, 6)       ; n_chunks = B >> 6
    S_ISETP_U32_I       CMP_EQ, P0, R108, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Wait SR bars 0..2 (mask 7); decode vh = ctaid.x >> 1, vt = ctaid.x & 1
    S_SHF_R_U32_I       R1,   R0,   1, CTRL_WAIT(7, 1)      ; vh (0..23)
    S_LOP3_I            R2,   R0,   1, LOP3_AND, CTRL_ALU(1); vt (0..1)
    S_SHF_R_U32_I       R112, R110, 5, CTRL_ALU(1)          ; warp_id (0..7)
    S_MOV_I             R115, 1, CTRL_ALU(6)                ; const 1

    S_SHF_R_U32_I       R113, R112, 1, CTRL_ALU(1)          ; wm (0..3)
    S_LOP3_I            R114, R112, 1, LOP3_AND, CTRL_ALU(1); wn (0..1)

    ; Lane bitfields:
    ;   R5=l03, R6=bit4, R7=qp*4, R8=l01, R9=l02, R10=qp
    S_LOP3_I            R5,  R111, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R6,  R111, 4,  CTRL_ALU(1)
    S_LOP3_I            R7,  R111, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8,  R111, 1,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R111, 2,  LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R7,   2,  CTRL_ALU(1)          ; qp (0..3)
    S_IMAD_I            R11, R6, 4, R5, CTRL_ALU(1)         ; row_A = bit4*4 + l03 (0..7)
    S_IMAD_I            R12, R6, 4, R8, CTRL_ALU(1)         ; row_c0 (0,1,4,5)
    S_IMAD_I            R13, R7, 2, R9, CTRL_ALU(6)         ; col_c0 (0,2,8,10,16,18,24,26)
    S_IMAD_I            R14, R7, 2, R11, CTRL_ALU(6)        ; row_B = qp*8 + row_A (0..31)

    ; --- Precompute ALL 0-way SMEM addresses ONCE ---
    ; 1. t_row0 = (tid>>3)&15 (R15), t_c16 = ((tid>>7)<<3)|(tid&7) (R16)
    S_SHF_R_U32_I       R17, R110, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R110, 7, CTRL_ALU(1)
    S_LOP3_I            R19, R110, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R15, R17, 15, LOP3_AND, CTRL_ALU(1) ; t_row0 (0..15)
    S_SHL_I             R18, R18, 3,  CTRL_ALU(6)
    S_LOP3_R            R16, R18, R19, LOP3_OR, CTRL_ALU(6) ; t_c16 (0..15)

    ; sA_st16_0 (R116): smem_A 16B swiz c16 ^ s(t_row0)
    S_LOP3_I            R20, R15, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R15, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R21, R21, 1, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R20, R16, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(1)
    S_SHL_I             R21, R15, 8, CTRL_ALU(6)
    S_IADD3_R           R116, R21, R20, RZ, CTRL_ALU(1)     ; sA_st16_0

    ; sA_st8_lo0 (R117), sA_st8_hi0 (R118): smem_A 8B RR swiz u8 ^ rr(t_row0)
    S_LOP3_I            R20, R15, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R15, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R22, R22, 2, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R22, LOP3_OR, CTRL_ALU(1) ; rr(t_row0)
    S_SHL_I             R23, R16, 1, CTRL_ALU(6)            ; u8_lo = t_c16 * 2
    S_LOP3_R            R20, R23, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 3, CTRL_ALU(6)
    S_IADD3_R           R117, R21, R20, RZ, CTRL_ALU(6)     ; sA_st8_lo0
    S_LOP3_I            R118, R117, 8, LOP3_XOR, CTRL_ALU(1); sA_st8_hi0

    ; 2. sUc_st8_lo0 (R119), sUc_st8_hi0 (R120): smem_Uc (0x8000, 128B/row, rr_u(r))
    ;    u_r0 = tid >> 3 (0..31, in R17!), u_c16 = tid & 7 (0..7, in R19!)
    ;    rr_u(r) = (r & 1) | (((r & 2) << 2) ^ ((r & 4) << 1))
    S_LOP3_I            R20, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R17, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R22, R17, 4, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R21, R21, 2, CTRL_ALU(1)
    S_SHL_I             R22, R22, 1, CTRL_ALU(6)
    S_LOP3_R            R21, R21, R22, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(1) ; rr_u(u_r0)
    S_SHL_I             R23, R19, 1, CTRL_ALU(6)            ; u8_lo = (tid & 7)*2
    S_LOP3_R            R20, R23, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 3, CTRL_ALU(1)
    S_SHL_I             R21, R17, 7, CTRL_ALU(6)            ; u_r0 * 128
    S_IADD3_I           R21, R21, 0x8000, RZ, CTRL_ALU(6)
    S_IADD3_R           R119, R21, R20, RZ, CTRL_ALU(6)     ; sUc_st8_lo0
    S_LOP3_I            R120, R119, 8, LOP3_XOR, CTRL_ALU(1); sUc_st8_hi0

    ; 3. sM_st8_0 (R121): smem_M (0xC000, 128B/row, u8 ^ (r & 7))
    ;    m_r0 = tid >> 4 (0..15), m_u8 = tid & 15 (0..15)
    S_SHF_R_U32_I       R24, R110, 4, CTRL_ALU(1)           ; m_r0
    S_LOP3_I            R25, R110, 15, LOP3_AND, CTRL_ALU(6); m_u8
    S_LOP3_I            R20, R24, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R25, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 3, CTRL_ALU(1)
    S_SHL_I             R21, R24, 7, CTRL_ALU(6)
    S_IADD3_I           R21, R21, 0xC000, RZ, CTRL_ALU(6)
    S_IADD3_R           R121, R21, R20, RZ, CTRL_ALU(1)     ; sM_st8_0

    ; 4. sA_rc_base0 (R123) & sS_rc_base (R122) for 2-panel RC (W@S^T & Q_g@S^T)
    S_IMAD_I            R26, R113, 8, R11, CTRL_ALU(6)      ; r_a = wm*8 + row_A (0..31)
    S_LOP3_I            R20, R26, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R26, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R21, R21, 1, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(1)
    S_SHL_I             R21, R26, 8, CTRL_ALU(6)
    S_IADD3_R           R123, R21, R20, RZ, CTRL_ALU(1)     ; sA_rc_base0 (Panel 1 = +0x2000)

    S_LOP3_I            R20, R14, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R14, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R21, R21, 1, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(1)
    S_SHL_I             R21, R14, 8, CTRL_ALU(6)
    S_IMAD_I            R21, R114, 0x2000, R21, CTRL_ALU(6) ; + wn*0x2000
    S_IADD3_I           R21, R21, 0x4000, RZ, CTRL_ALU(6)   ; + smem_S base
    S_IADD3_R           R122, R21, R20, RZ, CTRL_ALU(1)     ; sS_rc_base

    ; 5. sM_lds_base0 (R124) & sM_swz_mask (R125) for M_qk @ U_eff
    S_SHL_I             R20, R26, 7, CTRL_ALU(6)
    S_IADD3_I           R124, R20, 0xC000, RZ, CTRL_ALU(1)  ; Panel 1 = +0x1000
    S_LOP3_I            R125, R26, 7, LOP3_AND, CTRL_ALU(1)

    ; 6. sUeff_b_even/odd (R126/R127), sUeff_a_even/odd (R128/R129), sKd_b_even/odd (R130/R131)
    ;    Note: for l03 in 0..3, bit2==0 -> rr_u(l03) == rr(l03) = (l03&1) | ((l03&2)<<2)!
    S_LOP3_I            R20, R5, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R5, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R21, R21, 2, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(1) ; rr(l03)

    S_SHL_I             R22, R10, 1, CTRL_ALU(1)            ; qp * 2
    S_SHL_I             R23, R114, 3, CTRL_ALU(6)           ; wn * 8
    S_LOP3_R            R22, R22, R6, LOP3_OR, CTRL_ALU(6)  ; qp*2 | bit4 (0..7)
    S_IADD3_R           R23, R23, R22, RZ, CTRL_ALU(6)      ; wn*8 + qp*2 + bit4
    S_LOP3_R            R23, R23, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(1)
    S_SHL_I             R27, R5,  7, CTRL_ALU(6)            ; l03 * 128
    S_IADD3_I           R27, R27, 0xA000, RZ, CTRL_ALU(6)
    S_IADD3_R           R126, R27, R23, RZ, CTRL_ALU(6)     ; sUeff_b_even
    S_LOP3_I            R127, R126, 64, LOP3_XOR, CTRL_ALU(1); sUeff_b_odd

    S_SHL_I             R23, R112, 1, CTRL_ALU(6)           ; warp_id * 2
    S_LOP3_R            R23, R23, R6, LOP3_OR, CTRL_ALU(6)  ; warp_id*2 | bit4
    S_LOP3_R            R23, R23, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_IADD3_R           R128, R27, R23, RZ, CTRL_ALU(6)     ; sUeff_a_even (A.COL!)
    S_LOP3_I            R129, R128, 64, LOP3_XOR, CTRL_ALU(1); sUeff_a_odd

    S_LOP3_R            R23, R22, R20, LOP3_XOR, CTRL_ALU(6); (qp*2|bit4) ^ rr(l03)
    S_SHL_I             R23, R23, 3, CTRL_ALU(1)
    S_SHL_I             R28, R5,  8, CTRL_ALU(6)            ; l03 * 256
    S_IADD3_R           R130, R28, R23, RZ, CTRL_ALU(6)     ; sKd_b_even (p=0,2)
    S_LOP3_I            R131, R130, 64, LOP3_XOR, CTRL_ALU(1); sKd_b_odd (p=1,3)

    ; 7. u_hmma_r0/r2_c0/c4 (R132..R135): 0-way smem_Uc (0x8000) & smem_Ueff (+0x2000) in HMMA out layout
    ;    r0 = wm*8 + row_c0 (0..31); u8_c0 = wn*8 + qp*2; sub4 = (lane & 2)*2
    ;    rr_u(r0) = (r0 & 1) | ((r0 & 4) << 1)   (since r0 & 2 == 0 ALWAYS!)
    S_IMAD_I            R29, R113, 8, R12, CTRL_ALU(6)      ; r0 (0..31)
    S_LOP3_I            R20, R29, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R29, 4, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R21, R21, 1, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(1) ; rr_u(r0)
    S_SHL_I             R22, R10, 1, CTRL_ALU(1)            ; qp * 2
    S_SHL_I             R23, R114, 3, CTRL_ALU(6)           ; wn * 8
    S_IADD3_R           R22, R23, R22, RZ, CTRL_ALU(6)      ; u8_c0 = wn*8 + qp*2
    S_LOP3_R            R22, R22, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R22, R22, 3, CTRL_ALU(1)
    S_SHL_I             R23, R9,  1, CTRL_ALU(1)            ; sub4 = (lane & 2)*2
    S_SHL_I             R30, R29, 7, CTRL_ALU(6)            ; r0 * 128
    S_IADD3_I           R30, R30, 0x8000, RZ, CTRL_ALU(6)
    S_IADD3_R           R132, R30, R22, R23, CTRL_ALU(6)    ; u_hmma_r0_c0
    S_LOP3_I            R133, R132, 8,  LOP3_XOR, CTRL_ALU(1); u_hmma_r0_c4
    S_IADD3_I           R134, R132, 256, RZ, CTRL_ALU(6)
    S_LOP3_I            R134, R134, 64, LOP3_XOR, CTRL_ALU(6); u_hmma_r2_c0
    S_LOP3_I            R135, R134, 8,  LOP3_XOR, CTRL_ALU(1); u_hmma_r2_c4

    ; 8. y_st_r0/r2_c0/c4 (R136..R139) & y_lds_0 (R140): smem_Y (0x4000..0x7FFF, 256B/row, c16^(r&1))
    ;    u8_c0 = wn*16 + qp*4 + (lane&2)>>1; u8_swz = u8_c0 ^ ((r0 & 1) << 1)
    S_SHL_I             R20, R114, 4, CTRL_ALU(1)           ; wn * 16
    S_SHL_I             R21, R10,  2, CTRL_ALU(1)           ; qp * 4
    S_SHF_R_U32_I       R22, R9,   1, CTRL_ALU(1)           ; (lane & 2) >> 1
    S_LOP3_I            R23, R29,  1, LOP3_AND, CTRL_ALU(6) ; r0 & 1
    S_IADD3_R           R20, R20, R21, R22, CTRL_ALU(1)     ; u8_c0
    S_SHL_I             R23, R23, 1, CTRL_ALU(6)            ; (r0 & 1) << 1
    S_LOP3_R            R20, R20, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 3, CTRL_ALU(1)
    S_SHL_I             R21, R29, 8, CTRL_ALU(6)            ; r0 * 256
    S_IADD3_I           R21, R21, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R136, R21, R20, RZ, CTRL_ALU(6)     ; y_st_r0_c0
    S_LOP3_I            R137, R136, 16, LOP3_XOR, CTRL_ALU(6); y_st_r0_c4
    S_IADD3_I           R138, R136, 512, RZ, CTRL_ALU(1)    ; y_st_r2_c0
    S_IADD3_I           R139, R137, 512, RZ, CTRL_ALU(1)    ; y_st_r2_c4

    S_LOP3_I            R20, R24, 1, LOP3_AND, CTRL_ALU(6)  ; m_r0 & 1
    S_LOP3_R            R20, R25, R20, LOP3_XOR, CTRL_ALU(6); m_u8 ^ (m_r0 & 1)
    S_SHL_I             R20, R20, 4, CTRL_ALU(1)
    S_SHL_I             R21, R24, 8, CTRL_ALU(6)
    S_IADD3_I           R21, R21, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R140, R21, R20, RZ, CTRL_ALU(1)     ; y_lds_0

    ; 9. sS_pack_even/odd (R141/R142): 0-way S_tile -> smem_S (0x4000) via SHFL_BFLY(2) + STS.128!
    ;    r_eff = warp_id*8 + bit4*4 + (lane & 1) + (lane & 2) = warp_id*8 + row_A!
    S_IMAD_I            R30, R112, 8, R11, CTRL_ALU(6)      ; r_eff = warp_id*8 + bit4*4 + l03!
    S_LOP3_I            R20, R30, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R30, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R21, R21, 1, CTRL_ALU(6)
    S_LOP3_R            R20, R20, R21, LOP3_XOR, CTRL_ALU(6); s(r_eff)
    S_LOP3_R            R20, R10, R20, LOP3_XOR, CTRL_ALU(6); qp ^ s(r_eff)
    S_SHL_I             R20, R20, 4, CTRL_ALU(1)
    S_SHL_I             R21, R30, 8, CTRL_ALU(6)
    S_IADD3_I           R21, R21, 0x4000, RZ, CTRL_ALU(6)
    S_IADD3_R           R141, R21, R20, RZ, CTRL_ALU(6)     ; sS_pack_even (p=0,2)
    S_LOP3_I            R142, R141, 64, LOP3_XOR, CTRL_ALU(1); sS_pack_odd (p=1,3)

    ; --- Precompute Global Pointers ---
    S_MOV_C0            R96,  0x160, CTRL_ALU(1)            ; wy_va
    S_MOV_C0            R97,  0x164, CTRL_ALU(1)
    S_MOV_C0            R106, 0x168, CTRL_ALU(1)            ; ssm_state_va
    S_MOV_C0            R107, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R104, 0x170, CTRL_ALU(1)            ; y_out_va
    S_MOV_C0            R105, 0x174, CTRL_ALU(6)

    ; u_src_va (R98:R99) = wy_va + (vh<<17) + u_r0*256 + vt*128 + (tid&7)*16
    S_SHL_I             R31, R1,  17, CTRL_ALU(1)           ; vh << 17
    S_SHL_I             R32, R17, 8,  CTRL_ALU(1)           ; u_r0 * 256
    S_SHL_I             R33, R2,  7,  CTRL_ALU(1)           ; vt * 128
    S_SHL_I             R34, R19, 4,  CTRL_ALU(6)           ; (tid & 7) * 16
    S_IADD3_R           R32, R31, R32, R33, CTRL_ALU(6)
    S_IADD3_R           R32, R32, R34, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R32, 1, R96, CTRL_ALU(1)       ; u_src_va

    ; mqk_ptr (R100:R101) = wy_va + WY64_MQK_OFF + (vh<<16) + m_r0*128 + m_u8*8
    S_SHL_I             R32, R1,  16, CTRL_ALU(1)           ; vh << 16
    S_SHL_I             R33, R24, 7,  CTRL_ALU(1)           ; m_r0 * 128
    S_SHL_I             R34, R25, 3,  CTRL_ALU(6)           ; m_u8 * 8
    S_IADD3_R           R32, R32, R33, R34, CTRL_ALU(6)
    S_IADD3_I           R32, R32, WY64_MQK_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R100, R32, 1, R96, CTRL_ALU(1)      ; mqk_ptr

    ; gend_ptr (R102:R103) = wy_va + WY64_GEND_OFF + (vh << 6)
    S_SHL_I             R32, R1, 6, CTRL_ALU(6)
    S_IADD3_I           R32, R32, WY64_GEND_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R102, R32, 1, R96, CTRL_ALU(1)      ; gend_ptr

    ; wy_vh_t16_va (R96:R97) = wy_va + (vh<<17) + t_row0*256 + t_c16*16
    S_SHL_I             R32, R15, 8, CTRL_ALU(1)
    S_SHL_I             R33, R16, 4, CTRL_ALU(6)
    S_IADD3_R           R32, R31, R32, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R32, 1, R96, CTRL_ALU(1)       ; wy_vh_t16_va

    ; y_out_ptr (R104:R105) = y_out_va + (m_r0*3072 + vh*128 + vt*64 + m_u8*4)*4
    S_IMAD_I            R32, R1,  128, RZ, CTRL_ALU(6)
    S_IMAD_I            R32, R2,  64,  R32, CTRL_ALU(6)
    S_IMAD_I            R32, R25, 4,   R32, CTRL_ALU(6)
    S_IMAD_I            R32, R24, 3072, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R104, R32, 4, R104, CTRL_ALU(1)     ; y_out_ptr

    ; ssm_ptr (R106:R107) = ssm_state_va + ((vh*128 + vt*64 + warp_id*8 + row_c0)*128 + col_c0)*4
    S_IMAD_I            R32, R112, 8, R12, CTRL_ALU(6)
    S_IMAD_I            R33, R1,  128, R32, CTRL_ALU(6)
    S_IMAD_I            R33, R2,  64,  R33, CTRL_ALU(6)
    S_IMAD_I            R33, R33, 128, R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R106, R33, 4, R106, CTRL_ALU(6)     ; ssm_ptr

    ; Precompute permanent predicates for S_tile pack:
    ;   P5 = ((lane & 2) == 0), P6 = ((lane & 1) == 0)
    S_ISETP_U32_I       CMP_EQ, P5, R9, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R8, 0, CTRL_ALU(1)

    ; Load initial S_tile[64, 128] FP32 into R64..R95 (4 panels x 4 LDG.E.64)
    %assign _p 0
    %rep 4
        %assign _sb (64 + _p*8)
        S_LDG_E_64      (_sb+0), R106, (_p*128 + 0),    CTRL_WR(0, 1)
        S_LDG_E_64      (_sb+4), R106, (_p*128 + 16),   CTRL_WR(0, 1)
        S_LDG_E_64      (_sb+2), R106, (_p*128 + 1024), CTRL_WR(1, 1)
        S_LDG_E_64      (_sb+6), R106, (_p*128 + 1040), CTRL_WR(1, 2)
        %assign _p (_p + 1)
    %endrep
    S_MOV_I             R109, 0, CTRL_WAIT(3, 6)            ; ch = 0

    ; ========================================================================
    ; Chunk Recurrence Loop: ch = 0 .. n_chunks - 1
    ; ========================================================================
.rec64_lp:
    S_ISETP_U32_R       CMP_GE, P0, R109, R108, CTRL_YLD(13)
    S_BRA               .rec64_done, PRED_P0, CTRL_ALU(5)

    ; --- Step 1: Prefetch W_c (4x LDG.128 -> R144..R159), U_c (2x LDG.128 -> R24..R31),
    ;             M_qk (4x LDG.64 -> R44..R51), g_end (R192) on bar 4 while packing S_tile! ---
    S_IMAD_WIDE_U32_I   R34, R115, WY64_W_OFF, R96, CTRL_ALU(6)
    S_LDG_E_128         R144, R34, 0,     CTRL_WR(4, 1)
    S_LDG_E_128         R148, R34, 4096,  CTRL_WR(4, 1)
    S_LDG_E_128         R152, R34, 8192,  CTRL_WR(4, 1)
    S_LDG_E_128         R156, R34, 12288, CTRL_WR(4, 1)
    S_LDG_E_128         R24,  R98, 0,     CTRL_WR(4, 1)     ; U_c rows 0..31
    S_LDG_E_128         R28,  R98, 8192,  CTRL_WR(4, 1)     ; U_c rows 32..63
    S_LDG_E_64          R44,  R100, 0,    CTRL_WR(4, 1)     ; M_qk pass 0..3
    S_LDG_E_64          R46,  R100, 2048, CTRL_WR(4, 1)
    S_LDG_E_64          R48,  R100, 4096, CTRL_WR(4, 1)
    S_LDG_E_64          R50,  R100, 6144, CTRL_WR(4, 1)
    S_LDG_E             R192, R102, 0,    CTRL_WR(4, 2)     ; g_end

    ; Pack S_tile[64, 128] (R64..R95) -> smem_S (0x4000..0x7FFF, 0-way SHFL_BFLY(2) + STS.128!)
    %assign _p 0
    %rep 4
        %assign _sb (64 + _p*8)
        S_F2F_F16_F32   R0, (_sb+0), CTRL_WR(0, 1)
        S_F2F_F16_F32   R1, (_sb+1), CTRL_WR(1, 1)
        S_F2F_F16_F32   R2, (_sb+4), CTRL_WR(2, 1)
        S_F2F_F16_F32   R3, (_sb+5), CTRL_WR(3, 4)
        S_PRMT_I        R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
        S_PRMT_I        R1, R2, 0x5410, R3, CTRL_WAIT(12, 1)

        S_F2F_F16_F32   R4, (_sb+2), CTRL_WR(0, 1)
        S_F2F_F16_F32   R5, (_sb+3), CTRL_WR(1, 1)
        S_F2F_F16_F32   R6, (_sb+6), CTRL_WR(2, 1)
        S_F2F_F16_F32   R7, (_sb+7), CTRL_WR(3, 4)
        S_PRMT_I        R2, R4, 0x5410, R5, CTRL_WAIT(3, 1)
        S_PRMT_I        R3, R6, 0x5410, R7, CTRL_WAIT(12, 6)

        S_SHFL_BFLY     R4, R0, 2, CTRL_WR(0, 1)
        S_SHFL_BFLY     R5, R1, 2, CTRL_WR(0, 1)
        S_SHFL_BFLY     R6, R2, 2, CTRL_WR(0, 1)
        S_SHFL_BFLY     R7, R3, 2, CTRL_WR(0, 2)

        S_SEL_R         R8,  R0, R6, P5, CTRL_WAIT(1, 1)
        S_SEL_R         R9,  R4, R2, P5, CTRL_ALU(1)
        S_SEL_R         R10, R1, R7, P5, CTRL_ALU(1)
        S_SEL_R         R11, R5, R3, P5, CTRL_ALU(6)

        %if (_p & 1) == 0
            S_STS_128   R141, ((_p>>1)*128), R8, CTRL_RD(5, 1), PRED_P6
            S_STS_128   R141, ((_p>>1)*128), R8, CTRL_RD(5, 2), PRED_NP6
        %else
            S_STS_128   R142, ((_p>>1)*128), R8, CTRL_RD(5, 1), PRED_P6
            S_STS_128   R142, ((_p>>1)*128), R8, CTRL_RD(5, 2), PRED_NP6
        %endif
        S_NOP           CTRL_WAIT(32, 1)
        %assign _p (_p + 1)
    %endrep

    ; Wait bar 4 (W_c, U_c, M_qk, g_end) -> store W_c, U_c, M_qk into SMEM (all 0-way!)
    S_NOP               CTRL_WAIT(16, 1)
    S_STS_128           R116, 0,     R144, CTRL_RD(5, 1)
    S_STS_128           R116, 4096,  R148, CTRL_RD(5, 1)
    S_STS_128           R116, 8192,  R152, CTRL_RD(5, 1)
    S_STS_128           R116, 12288, R156, CTRL_RD(5, 1)

    S_STS_64            R119, 0,    R24, CTRL_RD(5, 1)
    S_STS_64            R120, 0,    R26, CTRL_RD(5, 1)
    S_STS_64            R119, 4096, R28, CTRL_RD(5, 1)
    S_STS_64            R120, 4096, R30, CTRL_RD(5, 1)

    S_STS_64            R121, 0,    R44, CTRL_RD(5, 1)
    S_STS_64            R121, 2048, R46, CTRL_RD(5, 1)
    S_STS_64            R121, 4096, R48, CTRL_RD(5, 1)
    S_STS_64            R121, 6144, R50, CTRL_RD(5, 2)

    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Step 2: WS[64, 64] = W_c[64, 128] @ S_tile[64, 128]^T (2-panel RC w/ CTRL_REUSE_B!) ---
    P3_REC64_2P_RC      176, 184

    ; Prefetch Q_g_c (4x LDG.128 -> R144..R159, bar 4) while computing U_eff!
    S_IMAD_WIDE_U32_I   R34, R115, WY64_QG_OFF, R96, CTRL_ALU(6)
    S_LDG_E_128         R144, R34, 0,     CTRL_WR(4, 1)
    S_LDG_E_128         R148, R34, 4096,  CTRL_WR(4, 1)
    S_LDG_E_128         R152, R34, 8192,  CTRL_WR(4, 1)
    S_LDG_E_128         R156, R34, 12288, CTRL_WR(4, 2)

    ; --- Step 3: U_eff = U_c (0x8000) - WS -> smem_Ueff (0xA000, ZERO Panel-0/1 clobber!) ---
    P3_REC64_UEFF_PANEL 176, 0
    P3_REC64_UEFF_PANEL 184, 0x1000

    ; Wait all warps done reading smem_A (W_c) BEFORE storing Q_g_c into smem_A!
    S_BAR_SYNC          CTRL_ALU(6)
    S_NOP               CTRL_WAIT(16, 1)
    S_STS_128           R116, 0,     R144, CTRL_RD(5, 1)
    S_STS_128           R116, 4096,  R148, CTRL_RD(5, 1)
    S_STS_128           R116, 8192,  R152, CTRL_RD(5, 1)
    S_STS_128           R116, 12288, R156, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Step 4: Y_c[64, 64] = Q_g_c[64, 128] @ S_tile[64, 128]^T (2-panel RC w/ CTRL_REUSE_B!) ---
    P3_REC64_2P_RC      160, 168

    ; Prefetch K_d_c (4x LDG.128 -> R144..R159, bar 4) during M_qk @ U_eff!
    S_IMAD_WIDE_U32_I   R34, R115, WY64_KD_OFF, R96, CTRL_ALU(6)
    S_LDG_E_128         R144, R34, 0,     CTRL_WR(4, 1)
    S_LDG_E_128         R148, R34, 4096,  CTRL_WR(4, 1)
    S_LDG_E_128         R152, R34, 8192,  CTRL_WR(4, 1)
    S_LDG_E_128         R156, R34, 12288, CTRL_WR(4, 2)

    ; --- Step 5: Y_c += M_qk[64, 64] @ U_eff[64, 64] (lower-triangular skip, 2-panel RR!) ---
    ;   k4 = 0 .. 2*wm + 9: if k4 < 2*wm + 2 run BOTH top & bot (CTRL_REUSE_B), else bot only!
    S_MOV_I             R16, 0, CTRL_ALU(1)                 ; k4 = 0
    S_SHL_I             R17, R113, 1, CTRL_ALU(6)           ; 2 * wm
    S_IADD3_I           R18, R17, 2,  RZ, CTRL_ALU(1)       ; top_lim = 2*wm + 2
    S_IADD3_I           R19, R17, 10, RZ, CTRL_ALU(1)       ; bot_lim = 2*wm + 10
    S_MOV_I             R20, 0, CTRL_ALU(6)                 ; k4 * 512

.rec64_mu_lp:
    S_LOP3_R            R21, R16, R125, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R21, R21, 3, CTRL_ALU(6)
    S_IADD3_R           R21, R124, R21, RZ, CTRL_ALU(1)     ; sM_top addr (bot = +0x1000)

    S_LOP3_I            R22, R16, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_ALU(1)     ; k4 even?
    S_ISETP_U32_R       CMP_LT, P1, R16, R18, CTRL_YLD(13)  ; k4 < top_lim?
    S_SEL_R             R23, R126, R127, P0, CTRL_ALU(6)    ; sUeff_b_even/odd
    S_IADD3_R           R23, R23, R20, RZ, CTRL_ALU(6)      ; + k4 * 512

    S_LDS_64            R0, R21, 0,      CTRL_WR(0, 1), PRED_P1
    S_LDS_64            R2, R21, 0x1000, CTRL_WR(0, 1)
    S_LDS_64            R4, R23, 0,      CTRL_WR(0, 2)

    S_BRA               .rec64_mu_bot, PRED_NP1, CTRL_ALU(5)
    P3_HMMA_RR4         160, 0, 4, (CTRL_WAIT(1, 2) | CTRL_REUSE_B), (CTRL_ALU(2) | CTRL_REUSE_B)
    P3_HMMA_RR4         168, 2, 4, CTRL_ALU(2),                      CTRL_WR(3, 2)
    S_BRA               .rec64_mu_nxt, PRED_PT, CTRL_ALU(5)

.rec64_mu_bot:
    P3_HMMA_RR4         168, 2, 4, CTRL_WAIT(1, 2), CTRL_WR(3, 2)

.rec64_mu_nxt:
    S_IADD3_I           R16, R16, 1,   RZ, CTRL_WAIT(8, 1)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P2, R16, R19, CTRL_YLD(13)
    S_BRA               .rec64_mu_lp, PRED_P2, CTRL_ALU(5)

    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    ; --- Step 6 (MANDATORY FIX #1): Stage FP32 Y_c[64, 64] (16 KB) through DEAD smem_S
    ;             (0x4000..0x7FFF) -> 100% Coalesced STG.E.128 to y_out_va!
    ;             Also store K_d_c -> smem_A (0x0000..0x3FFF, 8B RR swiz) right here! ---
    ; BAR.SYNC guarantees ALL warps finished reading smem_S (0x4000) & smem_A (0x0000)!
    S_BAR_SYNC          CTRL_ALU(6)

    ; Stage Y_top (R160..R167) and Y_bot (R168..R175) -> smem_Y (0x4000..0x7FFF, 0-way STS.64!)
    S_STS_64            R136, 0,      R160, CTRL_RD(5, 1)
    S_STS_64            R137, 0,      R164, CTRL_RD(5, 1)
    S_STS_64            R138, 0,      R162, CTRL_RD(5, 1)
    S_STS_64            R139, 0,      R166, CTRL_RD(5, 1)
    S_STS_64            R136, 0x2000, R168, CTRL_RD(5, 1)
    S_STS_64            R137, 0x2000, R172, CTRL_RD(5, 1)
    S_STS_64            R138, 0x2000, R170, CTRL_RD(5, 1)
    S_STS_64            R139, 0x2000, R174, CTRL_RD(5, 1)

    ; Store K_d_c (bar 4 -> R144..R159) -> smem_A (0x0000..0x3FFF, 0-way 8B RR STS.64!)
    S_NOP               CTRL_WAIT(16, 1)
    S_STS_64            R117, 0,     R144, CTRL_RD(5, 1)
    S_STS_64            R118, 0,     R146, CTRL_RD(5, 1)
    S_STS_64            R117, 4096,  R148, CTRL_RD(5, 1)
    S_STS_64            R118, 4096,  R150, CTRL_RD(5, 1)
    S_STS_64            R117, 8192,  R152, CTRL_RD(5, 1)
    S_STS_64            R118, 8192,  R154, CTRL_RD(5, 1)
    S_STS_64            R117, 12288, R156, CTRL_RD(5, 1)
    S_STS_64            R118, 12288, R158, CTRL_RD(5, 2)

    S_NOP               CTRL_WAIT(32, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Coalesced read from smem_Y (0x4000, 0-way LDS.128!) -> STG.E.128 to y_out_va!
    S_LDS_128           R0,  R140, 0,     CTRL_WR(0, 1)
    S_LDS_128           R4,  R140, 4096,  CTRL_WR(0, 1)
    S_LDS_128           R8,  R140, 8192,  CTRL_WR(1, 1)
    S_LDS_128           R12, R140, 12288, CTRL_WR(1, 2)

    S_STG_E_128         R104, 0,      R0,  CTRL_RD_WAIT(5, 1, 1)
    S_STG_E_128         R104, 196608, R4,  CTRL_RD(5, 1)
    S_STG_E_128         R104, 393216, R8,  CTRL_RD_WAIT(5, 2, 1)
    S_STG_E_128         R104, 589824, R12, CTRL_RD(5, 2)

    ; --- Step 7: S_tile[64, 128] = g_end * S_tile + U_eff^T @ K_d (Native HMMA.884.COL.ROW 0x5200!) ---
    %assign _si 64
    %rep 32
        S_FMUL_R        _si, _si, R192, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 5)                    ; wait Y STG bar 5 + FMUL RAW!

    ; Unrolled 16 K-steps of 4 (= 64), double-buffered R0..R9 (bar 0) / R10..R19 (bar 1) w/ CTRL_REUSE_A!
    ; A = smem_Ueff (A.COL, 0xA000), B = smem_A (K_d B.ROW, 0x0000)
    S_LDS_64            R0, R128, 0,   CTRL_WR(0, 1)
    S_LDS_64            R2, R130, 0,   CTRL_WR(0, 1)
    S_LDS_64            R4, R131, 0,   CTRL_WR(0, 1)
    S_LDS_64            R6, R130, 128, CTRL_WR(0, 1)
    S_LDS_64            R8, R131, 128, CTRL_WR(0, 2)

    %assign _k4 0
    %rep 16
        %if (_k4 & 1) == 0
            ; Even _k4: prefetch _k4+1 (odd -> R129) into R10..R19 (bar 1), compute on R0..R9 (bar 0)!
            %assign _uo1 ((_k4 + 1) * 512)
            %assign _ko1 ((_k4 + 1) * 1024)
            %if _k4 == 0
                S_LDS_64    R10, R129, _uo1,         CTRL_WR(1, 1)
            %else
                S_LDS_64    R10, R129, _uo1,         CTRL_WR_WAIT(1, 8, 1)
            %endif
            S_LDS_64        R12, R130, (_ko1 + 0),   CTRL_WR(1, 1)
            S_LDS_64        R14, R131, (_ko1 + 0),   CTRL_WR(1, 1)
            S_LDS_64        R16, R130, (_ko1 + 128), CTRL_WR(1, 1)
            S_LDS_64        R18, R131, (_ko1 + 128), CTRL_WR(1, 2)

            P3_HMMA_CR4     64, 0, 2, CTRL_WAIT(1, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
            P3_HMMA_CR4     72, 0, 4, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            P3_HMMA_CR4     80, 0, 6, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            %if _k4 < 14
                P3_HMMA_CR4 88, 0, 8, CTRL_ALU(2),     CTRL_RD(2, 2)
            %else
                P3_HMMA_CR4 88, 0, 8, CTRL_ALU(2),     CTRL_ALU(2)
            %endif
        %else
            ; Odd _k4: prefetch _k4+1 (even -> R128) into R0..R9 (bar 0), compute on R10..R19 (bar 1)!
            %if _k4 < 15
                %assign _uo1 ((_k4 + 1) * 512)
                %assign _ko1 ((_k4 + 1) * 1024)
                S_LDS_64    R0,  R128, _uo1,         CTRL_WR_WAIT(0, 4, 1)
                S_LDS_64    R2,  R130, (_ko1 + 0),   CTRL_WR(0, 1)
                S_LDS_64    R4,  R131, (_ko1 + 0),   CTRL_WR(0, 1)
                S_LDS_64    R6,  R130, (_ko1 + 128), CTRL_WR(0, 1)
                S_LDS_64    R8,  R131, (_ko1 + 128), CTRL_WR(0, 2)
            %endif
            P3_HMMA_CR4     64, 10, 12, CTRL_WAIT(2, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
            P3_HMMA_CR4     72, 10, 14, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            P3_HMMA_CR4     80, 10, 16, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
            %if _k4 < 15
                P3_HMMA_CR4 88, 10, 18, CTRL_ALU(2),     CTRL_RD(3, 2)
            %else
                P3_HMMA_CR4 88, 10, 18, CTRL_ALU(2),     CTRL_WR(3, 2)
            %endif
        %endif
        %assign _k4 (_k4 + 1)
    %endrep

    S_NOP               CTRL_WAIT_YLD(8, 12)
    S_NOP               CTRL_YLD(12)

    ; --- Advance chunk pointers & loop ---
    S_IMAD_WIDE_U32_I   R96,  R115, 0x4000, R96,  CTRL_ALU(1) ; wy_vh += 16 KB
    S_IMAD_WIDE_U32_I   R98,  R115, 0x4000, R98,  CTRL_ALU(1) ; u_src += 16 KB
    S_IMAD_WIDE_U32_I   R100, R115, 0x2000, R100, CTRL_ALU(1) ; mqk   += 8 KB
    S_IMAD_WIDE_U32_I   R102, R115, 4,      R102, CTRL_ALU(1) ; gend  += 4 B
    S_IMAD_WIDE_U32_I   R104, R115, 786432, R104, CTRL_ALU(1) ; y_out += 64*3072*4 B
    S_IADD3_I           R109, R109, 1, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .rec64_lp, PRED_PT, CTRL_ALU(5)

.rec64_done:
    ; Store final S_tile[64, 128] FP32 (R64..R95) -> ssm_state_va!
    %assign _p 0
    %rep 4
        %assign _sb (64 + _p*8)
        S_STG_E_64      R106, (_p*128 + 0),    (_sb+0), CTRL_RD(4, 1)
        S_STG_E_64      R106, (_p*128 + 16),   (_sb+4), CTRL_RD(4, 1)
        S_STG_E_64      R106, (_p*128 + 1024), (_sb+2), CTRL_RD(4, 1)
        S_STG_E_64      R106, (_p*128 + 1040), (_sb+6), CTRL_RD(4, 2)
        %assign _p (_p + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_WAIT(16, 5)
    S_END_KERNEL
    S_PAD_256


; ============================================================================
; Pillar P3-6: 96-Bit Contiguous 6-Bit Packed Planar Q6_K LM-Head (Track-D Synced!)
;
;   Exact +0.00 MiB VRAM layout (4 256B-aligned planes, 521,472,000 B @ M=124,160):
;     Plane 0 (q_lo): [M, 320 * 8B = 2560B]  offset = 0           (w0, w1 per 16-wt SB)
;     Plane 1 (q_hi): [M, 320 * 4B = 1280B]  offset = M * 2560    (w2 per 16-wt SB)
;     Plane 2 (sc):   [M, 320 * 1B =  320B]  offset = M * 3840    (signed int8 scale)
;     Plane 3 (d):    [M,  20 * 2B =   40B]  offset = M * 4160    (FP16 super-block d)
;   96-bit contiguous 6-bit packing of q0..q15 (each in 0..63) per 16-wt sub-block:
;     w0 = q0 | (q1<<6) | (q2<<12) | (q3<<18) | (q4<<24) | ((q5 & 3)<<30)
;     w1 = (q5>>2) | (q6<<4) | (q7<<10) | (q8<<16) | (q9<<22) | ((q10 & 15)<<28)
;     w2 = (q10>>4) | (q11<<2) | (q12<<8) | (q13<<14) | (q14<<20) | (q15<<26)
;
;   Kernels:
;     1. k_repack_q6k_planar_lmhead_sm70:
;          Chunked (<= 16,384 rows = 65.625 MiB <= 77 MiB G_ACT_VA!) load-time scatter.
;          grid = (n_rows, 1, 1), block = 320 (10 warps = 320 SBs/row, 0 loop!),
;          regs = 48, smem = 0x400.
;     2. k_rmsnorm_lmhead_argmax_planar_sm70:
;          Fused RMSNorm(5120) + Planar Q6_K LM-head + Stage-1 Argmax.
;          grid = (240, 1, 1) (3.0 waves), block = 128, regs = 64, smem = 0x5100 (20.25 KB,
;          0-way XOR-swizzled x_norm -> 3 CTAs/SM!).
;          Uses S_SHF_R_U32_2R + S_LOP3_3I + S_FADD_I + S_FFMA_R (~40.5 insts/SB!).
;          CTA 0 lanes 0..(256-grid_x-1) write F32_NEG_INF to slots [grid_x..255]
;          so k_argmax_p2_q38 NEVER reads stale data!
;     3. k_rmsnorm_lmhead_argmax_b8_planar_sm70:
;          100% cbuf0 ABI drop-in replacement for k_rmsnorm_lmhead_argmax_b8_sm70
;          (B=0 guard, norm_w_va==0 fast path, out_pair_va==0 logits-only DFlash2 mode,
;          logits_out_va!=0, state_va==0 -> B_imm, any grid_x).
;          grid = (grid_x, 1, 1), block = 128, regs = 64, smem = 0x400.
; ============================================================================

%ifndef LOP3_AB_OR_C
%define LOP3_AB_OR_C    0xea
%endif

global k_repack_q6k_planar_lmhead_sm70
global k_rmsnorm_lmhead_argmax_planar_sm70
global k_rmsnorm_lmhead_argmax_b8_planar_sm70

; ============================================================================
; Helper: Warp-level FP32 Argmax reduction (val in %1, idx in %2; temps %3, %4)
; ============================================================================
%macro P3_WARP_ARGMAX 4
    %assign _p3ash 16
    %rep 5
        S_SHFL_BFLY     %3, %1, _p3ash, CTRL_WR(0, 1)
        S_SHFL_BFLY     %4, %2, _p3ash, CTRL_WR(1, 2)
        S_FSETP_R       CMP_GT, P0, %3, %1, CTRL_WAIT_YLD(3, 13)
        S_SEL_R         %1, %3, %1, P0, CTRL_ALU(1)
        S_SEL_R         %2, %4, %2, P0, CTRL_ALU(6)
        %assign _p3ash (_p3ash >> 1)
    %endrep
%endmacro

; ============================================================================
; 1. k_repack_q6k_planar_lmhead_sm70
;    c0[0x160] u64 src_raw_va  ([n_rows, 4200B] raw GGUF Q6_K chunk)
;    c0[0x168] u64 dst_base_va ([M_total, 4200B] 4-plane planar Q6_K)
;    c0[0x170] u32 row_offset  (starting global row index)
;    c0[0x174] u32 n_rows      (rows in this chunk, <= 16384)
;    c0[0x178] u32 M_total     (total vocab rows on this GPU, e.g. 124160)
; ============================================================================
%macro P3_REPACK_EXTRACT_PAIR 4
    ; Extract 2 contiguous 6-bit weights from (ql_u16=%1, qh_u16=%2) -> (dst_even=%3, dst_odd=%4)
    ; Uses predicates P1=(q&1!=0), P2=(q&2!=0); clobbers R36..R39!
    S_SHF_R_U32_I       R36, %1, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, %2, 2, CTRL_ALU(6)
    S_SEL_R             R36, R36, %1, P2, CTRL_ALU(1)       ; ql >> (P2?4:0)
    S_SEL_R             R37, R37, %2, P1, CTRL_ALU(6)       ; qh >> (P1?2:0)
    S_SHF_R_U32_I       R38, R37, 4, CTRL_ALU(6)
    S_SEL_R             R37, R38, R37, P2, CTRL_ALU(6)      ; qh >> (q*2)

    S_LOP3_I            R38, R36, 15, LOP3_AND, CTRL_ALU(1) ; ql_even
    S_LOP3_I            R39, R37, 3,  LOP3_AND, CTRL_ALU(1) ; qh_even
    S_SHF_R_U32_I       R36, R36, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R37, 8,  CTRL_ALU(6)
    S_SHL_I             R39, R39, 4,  CTRL_ALU(1)
    S_LOP3_I            R36, R36, 15, LOP3_AND, CTRL_ALU(1) ; ql_odd
    S_LOP3_I            R37, R37, 3,  LOP3_AND, CTRL_ALU(6) ; qh_odd
    S_LOP3_R            %3,  R38, R39, LOP3_OR, CTRL_ALU(1) ; v_even (0..63)
    S_SHL_I             R37, R37, 4,  CTRL_ALU(6)
    S_LOP3_R            %4,  R36, R37, LOP3_OR, CTRL_ALU(6) ; v_odd  (0..63)
%endmacro

align 256
k_repack_q6k_planar_lmhead_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; s_global (0..319)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; row_local (0..n_rows-1)

    S_MOV_C0            R2, 0x174, CTRL_ALU(1)              ; n_rows
    S_MOV_C0            R3, 0x170, CTRL_ALU(1)              ; row_offset
    S_MOV_C0            R4, 0x178, CTRL_ALU(6)              ; M_total

    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_WAIT_YLD(3, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GE, P0, R0, 320, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Decode sb = tid >> 4 (0..19), s = tid & 15 (0..15)
    ; h = s >> 3 (0..1), q = (s >> 1) & 3 (0..3), is = s & 1 (0..1)
    S_SHF_R_U32_I       R5,  R0, 4,  CTRL_ALU(1)            ; sb (0..19)
    S_LOP3_I            R6,  R0, 15, LOP3_AND, CTRL_ALU(6)  ; s (0..15)
    S_SHF_R_U32_I       R7,  R6, 3,  CTRL_ALU(1)            ; h (0..1)
    S_SHF_R_U32_I       R8,  R6, 1,  CTRL_ALU(1)
    S_LOP3_I            R9,  R6, 1,  LOP3_AND, CTRL_ALU(6)  ; is (0..1)
    S_LOP3_I            R8,  R8, 3,  LOP3_AND, CTRL_ALU(6)  ; q (0..3)

    S_LOP3_I            R10, R8, 1, LOP3_AND, CTRL_ALU(1)   ; q & 1
    S_LOP3_I            R11, R8, 2, LOP3_AND, CTRL_ALU(6)   ; q & 2
    S_ISETP_U32_I       CMP_NE, P1, R10, 0, CTRL_ALU(1)     ; P1 = (q & 1) != 0
    S_ISETP_U32_I       CMP_NE, P2, R11, 0, CTRL_ALU(1)     ; P2 = (q & 2) != 0
    S_ISETP_U32_I       CMP_EQ, P3, R6,  0, CTRL_ALU(1)     ; P3 = (s == 0) -> write d!

    ; raw_sb_ptr (R12:R13) = src_raw_va + row_local*4200 + sb*210
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)
    S_MOV_C0            R13, 0x164, CTRL_ALU(6)
    S_IMAD_I            R14, R1, 4200, RZ, CTRL_ALU(6)
    S_IMAD_I            R14, R5, 210, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R14, 1, R12, CTRL_ALU(6)       ; raw_sb_ptr

    ; Load sc (R34) & d (R35, only when s==0) using dedicated R40:R41 (0 MIO-addr WAR!)
    S_IADD3_I           R15, R6, 192, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R15, 1, R12, CTRL_ALU(6)
    S_LDG_E_U8          R34, R40, 0,   CTRL_WR(2, 1)        ; sc (bar 2)
    S_LDG_E_U16         R35, R12, 208, CTRL_WR(2, 1), PRED_P3 ; d (bar 2)

    ; ql_ptr (R22:R23) = raw_sb_ptr + h*64 + (q&1)*32 + is*16
    ; qh_ptr (R24:R25) = raw_sb_ptr + 128 + h*32 + is*16
    S_SHL_I             R15, R7,  6, CTRL_ALU(1)            ; h * 64
    S_SHL_I             R16, R10, 5, CTRL_ALU(1)            ; (q&1) * 32
    S_SHL_I             R17, R9,  4, CTRL_ALU(1)            ; is * 16
    S_SHL_I             R18, R7,  5, CTRL_ALU(6)            ; h * 32
    S_IADD3_R           R15, R15, R16, R17, CTRL_ALU(1)
    S_IADD3_R           R18, R18, R17, RZ,  CTRL_ALU(6)
    S_IADD3_I           R18, R18, 128, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R15, 1, R12, CTRL_ALU(1)       ; ql_ptr
    S_IMAD_WIDE_U32_I   R24, R18, 1, R12, CTRL_ALU(6)       ; qh_ptr

    ; Load 8 ql_u16 + 8 qh_u16 (all guaranteed 2B-aligned!) in 2 batches of 4 pairs -> pack w0, w1, w2!
    ; --- Batch A: pairs 0..3 -> v0..v7 -> fills w0 (R16) & low 20 bits of w1 (R17) ---
    S_LDG_E_U16         R26, R22, 0,  CTRL_WR(0, 1)
    S_LDG_E_U16         R27, R24, 0,  CTRL_WR(0, 1)
    S_LDG_E_U16         R28, R22, 2,  CTRL_WR(0, 1)
    S_LDG_E_U16         R29, R24, 2,  CTRL_WR(0, 1)
    S_LDG_E_U16         R30, R22, 4,  CTRL_WR(1, 1)
    S_LDG_E_U16         R31, R24, 4,  CTRL_WR(1, 1)
    S_LDG_E_U16         R32, R22, 6,  CTRL_WR(1, 1)
    S_LDG_E_U16         R33, R24, 6,  CTRL_WR(1, 2)

    S_NOP               CTRL_WAIT(1, 1)
    P3_REPACK_EXTRACT_PAIR R26, R27, R16, R19               ; R16=v0, R19=v1
    S_SHL_I             R19, R19, 6, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R19, LOP3_OR, CTRL_ALU(1) ; w0 |= v1<<6
    P3_REPACK_EXTRACT_PAIR R28, R29, R19, R20               ; v2, v3
    S_SHL_I             R19, R19, 12, CTRL_ALU(1)
    S_SHL_I             R20, R20, 18, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R20, LOP3_OR, CTRL_ALU(1)

    S_NOP               CTRL_WAIT(2, 1)
    P3_REPACK_EXTRACT_PAIR R30, R31, R19, R20               ; v4, v5
    S_SHL_I             R19, R19, 24, CTRL_ALU(1)
    S_SHL_I             R21, R20, 30, CTRL_ALU(1)           ; (v5 & 3) << 30
    S_SHF_R_U32_I       R17, R20, 2,  CTRL_ALU(6)           ; w1 = v5 >> 2
    S_LOP3_R            R16, R16, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R21, LOP3_OR, CTRL_ALU(1) ; w0 COMPLETE!
    P3_REPACK_EXTRACT_PAIR R32, R33, R19, R20               ; v6, v7
    S_SHL_I             R19, R19, 4,  CTRL_ALU(1)
    S_SHL_I             R20, R20, 10, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R20, LOP3_OR, CTRL_ALU(1)

    ; --- Batch B: pairs 4..7 -> v8..v15 -> completes w1 (R17) & w2 (R18) ---
    S_LDG_E_U16         R26, R22, 8,  CTRL_WR(0, 1)
    S_LDG_E_U16         R27, R24, 8,  CTRL_WR(0, 1)
    S_LDG_E_U16         R28, R22, 10, CTRL_WR(0, 1)
    S_LDG_E_U16         R29, R24, 10, CTRL_WR(0, 1)
    S_LDG_E_U16         R30, R22, 12, CTRL_WR(1, 1)
    S_LDG_E_U16         R31, R24, 12, CTRL_WR(1, 1)
    S_LDG_E_U16         R32, R22, 14, CTRL_WR(1, 1)
    S_LDG_E_U16         R33, R24, 14, CTRL_WR(1, 2)

    S_NOP               CTRL_WAIT(1, 1)
    P3_REPACK_EXTRACT_PAIR R26, R27, R19, R20               ; v8, v9
    S_SHL_I             R19, R19, 16, CTRL_ALU(1)
    S_SHL_I             R20, R20, 22, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R17, R17, R20, LOP3_OR, CTRL_ALU(1)
    P3_REPACK_EXTRACT_PAIR R28, R29, R19, R20               ; v10, v11
    S_SHL_I             R21, R19, 28, CTRL_ALU(1)           ; (v10 & 15) << 28
    S_SHF_R_U32_I       R18, R19, 4,  CTRL_ALU(1)           ; w2 = v10 >> 4
    S_SHL_I             R20, R20, 2,  CTRL_ALU(6)           ; v11 << 2
    S_LOP3_R            R17, R17, R21, LOP3_OR, CTRL_ALU(1) ; w1 COMPLETE!
    S_LOP3_R            R18, R18, R20, LOP3_OR, CTRL_ALU(1)

    S_NOP               CTRL_WAIT(2, 1)
    P3_REPACK_EXTRACT_PAIR R30, R31, R19, R20               ; v12, v13
    S_SHL_I             R19, R19, 8,  CTRL_ALU(1)
    S_SHL_I             R20, R20, 14, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R20, LOP3_OR, CTRL_ALU(1)
    P3_REPACK_EXTRACT_PAIR R32, R33, R19, R20               ; v14, v15
    S_SHL_I             R19, R19, 20, CTRL_ALU(1)
    S_SHL_I             R20, R20, 26, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R18, R18, R20, LOP3_OR, CTRL_ALU(6) ; w2 COMPLETE!

    ; --- Compute 4-plane destination addresses & scatter! ---
    ; dst_row (R1) = row_offset (R3) + row_local (R1)
    S_IADD3_R           R1, R3, R1, RZ, CTRL_ALU(1)
    S_MOV_C0            R26, 0x168, CTRL_ALU(1)             ; dst_base_va
    S_MOV_C0            R27, 0x16c, CTRL_ALU(6)

    ; Plane 0 (q_lo): dst_base + dst_row*2560 + s_global*8
    S_IMAD_WIDE_U32_I   R28, R1, 2560, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R0, 8,    R28, CTRL_ALU(6)
    S_STG_E_64          R28, 0, R16, CTRL_RD(5, 1)          ; w0:w1 (R16:R17)

    ; Plane 1 (q_hi): dst_base + M_total*2560 + dst_row*1280 + s_global*4
    S_IMAD_WIDE_U32_I   R30, R4, 2560, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R1, 1280, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R0, 4,    R30, CTRL_ALU(6)
    S_STG_E             R30, 0, R18, CTRL_RD(5, 1)          ; w2 (R18)

    ; Plane 2 (sc): dst_base + M_total*3840 + dst_row*320 + s_global
    S_IMAD_WIDE_U32_I   R32, R4, 3840, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R1, 320,  R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R0, 1,    R32, CTRL_WAIT(4, 6) ; wait sc & d bar 2!
    S_STG_E_U8          R32, 0, R34, CTRL_RD(5, 1)          ; sc (R34)

    ; Plane 3 (d): dst_base + M_total*4160 + dst_row*40 + sb*2 (only s == 0!)
    S_IMAD_WIDE_U32_I   R28, R4, 4160, R26, CTRL_WAIT(32, 6)
    S_IMAD_WIDE_U32_I   R28, R1, 40,   R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R5, 2,    R28, CTRL_ALU(6)
    S_STG_E_U16         R28, 0, R35, CTRL_RD(5, 2), PRED_P3 ; d (R35)

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; Helper: Decode 4 contiguous 6-bit fields & FMA with x[0..3] (16 insts = 4 insts/wt!)
;   Uses S_SHF_R_U32_2R / S_SHF_R_U32_I + S_LOP3_3I(63, R31, LOP3_AB_OR_C) + S_FADD_I + S_FFMA_R!
;   Dual accumulators R26/R27 hide 4c FFMA latency!
; ============================================================================
%macro P3_PL_DOT4_A 4
    ; First 4 weights (q0..q3 from w0=%1) x (%2..%2+3) -> R26, R27
    ; args: w0_reg, x_base, unused, wait_mask (0 since bars 0,2,3 waited before DOT4_A!)
    S_LOP3_3I           R22, %1, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)  ; q0 | magic (0 shift!)
    S_SHF_R_U32_I       R23, %1, 6,  CTRL_ALU(1)
    S_SHF_R_U32_I       R24, %1, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %1, 18, CTRL_ALU(3)
    S_FADD_I            R22, R22, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_LOP3_3I           R23, R23, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R24, R24, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 63, R31, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R23, R23, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P32, CTRL_ALU(3)
    S_FMUL_R            R26, R22, (%2+0), CTRL_WAIT(%4, 1)
    S_FMUL_R            R27, R23, (%2+1), CTRL_ALU(3)
    S_FFMA_R            R26, R24, (%2+2), R26, CTRL_ALU(1)
    S_FFMA_R            R27, R25, (%2+3), R27, CTRL_ALU(2)
%endmacro

%macro P3_PL_DOT4_B 4
    ; Weights q4..q7 from (w0=%1, w1=%2) x (%3..%3+3) -> R26, R27 (wait_mask=%4)
    ; q4 = w0>>24, q5 = SHF_R_2R(w0, 30, w1), q6 = w1>>4, q7 = w1>>10
    S_SHF_R_U32_I       R22, %1, 24, CTRL_ALU(1)
    S_SHF_R_U32_2R      R23, %1, 30, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, %2, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %2, 10, CTRL_ALU(3)
    S_LOP3_3I           R22, R22, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R23, R23, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R24, R24, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 63, R31, LOP3_AB_OR_C, CTRL_ALU(3)
    S_FADD_I            R22, R22, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R23, R23, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P32, CTRL_ALU(3)
    S_FFMA_R            R26, R22, (%3+0), R26, CTRL_WAIT(%4, 1)
    S_FFMA_R            R27, R23, (%3+1), R27, CTRL_ALU(3)
    S_FFMA_R            R26, R24, (%3+2), R26, CTRL_ALU(1)
    S_FFMA_R            R27, R25, (%3+3), R27, CTRL_ALU(2)
%endmacro

%macro P3_PL_DOT4_C 4
    ; Weights q8..q11 from (w1=%1, w2=%2) x (%3..%3+3) -> R26, R27 (wait_mask=%4)
    ; q8 = w1>>16, q9 = w1>>22, q10 = SHF_R_2R(w1, 28, w2), q11 = w2>>2
    S_SHF_R_U32_I       R22, %1, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, %1, 22, CTRL_ALU(1)
    S_SHF_R_U32_2R      R24, %1, 28, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %2, 2,  CTRL_ALU(3)
    S_LOP3_3I           R22, R22, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R23, R23, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R24, R24, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 63, R31, LOP3_AB_OR_C, CTRL_ALU(3)
    S_FADD_I            R22, R22, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R23, R23, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P32, CTRL_ALU(3)
    S_FFMA_R            R26, R22, (%3+0), R26, CTRL_WAIT(%4, 1)
    S_FFMA_R            R27, R23, (%3+1), R27, CTRL_ALU(3)
    S_FFMA_R            R26, R24, (%3+2), R26, CTRL_ALU(1)
    S_FFMA_R            R27, R25, (%3+3), R27, CTRL_ALU(2)
%endmacro

%macro P3_PL_DOT4_D 3
    ; Weights q12..q15 from w2=%1 x (%2..%2+3) -> R26, R27 (wait_mask=%3)
    ; q12 = w2>>8, q13 = w2>>14, q14 = w2>>20, q15 = w2>>26
    S_SHF_R_U32_I       R22, %1, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R23, %1, 14, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, %1, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %1, 26, CTRL_ALU(3)
    S_LOP3_3I           R22, R22, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R23, R23, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R24, R24, 63, R31, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 63, R31, LOP3_AB_OR_C, CTRL_ALU(3)
    S_FADD_I            R22, R22, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R23, R23, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P32, CTRL_ALU(3)
    S_FFMA_R            R26, R22, (%2+0), R26, CTRL_WAIT(%3, 1)
    S_FFMA_R            R27, R23, (%2+1), R27, CTRL_ALU(3)
    S_FFMA_R            R26, R24, (%2+2), R26, CTRL_ALU(1)
    S_FFMA_R            R27, R25, (%2+3), R27, CTRL_ALU(5)
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
%endmacro

; ============================================================================
; 2. k_rmsnorm_lmhead_argmax_planar_sm70
;    grid = (240, 1, 1) [3.0 waves], block = 128, regs = 64 (max GP <= R61),
;    smem = 0x5100 (20.25 KB -> 3 CTAs/SM @ 64KB carveout!)
;    c0[0x160] u64 part_val_va   ([256] f32 -> ACT_AM_VAL_OFF)
;    c0[0x168] u64 part_idx_va   ([256] u32 -> ACT_AM_IDX_OFF)
;    c0[0x170] u64 w_planar_va   ([M, 4200B] 4-plane planar Q6_K)
;    c0[0x178] u64 x_f32_va      ([B, 5120] f32; reads row B-1 if state_va!=0 else row 0)
;    c0[0x180] u64 norm_w_va     ([5120] f32; 0 = x already normalized!)
;    c0[0x188] u64 state_va      ([+16] = B; 0 = single token at row 0)
;    c0[0x190] u32 M             (124160)
;    c0[0x194] u32 grid_x        (240; CTA 0 writes F32_NEG_INF to [grid_x..255]!)
; ============================================================================
align 256
k_rmsnorm_lmhead_argmax_planar_sm70:
    S_S2R               R56, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R57, SR_CTAID_X, CTRL_WR(1, 1)      ; cta (0..grid_x-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    ; Determine last-token row index (B-1 if state_va!=0, else 0); guard B==0!
    S_MOV_C0            R4, 0x188, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x18c, CTRL_ALU(1)
    S_MOV_I             R6, 1, CTRL_ALU(6)                  ; default B = 1
    S_LOP3_R            R7, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_YLD(13)
    S_LDG_E             R6, R4, 16, CTRL_WR(3, 2), PRED_P0  ; B (bar 3)

    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_I           R6, R6, -1, RZ, CTRL_ALU(1)         ; t_last = B - 1
    S_SHF_R_U32_I       R59, R56, 5, CTRL_ALU(1)            ; warp_id (0..3)
    S_MOV_I             R60, 1, CTRL_ALU(1)                 ; const 1
    S_MOV_I             R31, F32_MAGIC_U32, CTRL_ALU(6)     ; 0x4b000000

    ; --- Phase 1: Fused RMSNorm(5120, eps=1e-6) -> XOR-swizzled x_norm[0..5119] in SMEM 0x0000..0x4FFF! ---
    ;   128 threads x 10 passes (c16 = p*128 + tid): swz(c16) = c16 ^ ((c16 >> 3) & 3) -> 0-WAY STS.128!
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; x_f32_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R8,  R6,  20480, R8, CTRL_ALU(6)    ; &x[B-1, 0]
    S_IMAD_WIDE_U32_I   R8,  R56, 16,    R8, CTRL_ALU(1)    ; &x[B-1, tid*4]
    S_IMAD_WIDE_U32_I   R10, R56, 16,    R10, CTRL_ALU(6)   ; &norm_w[tid*4]

    ; Check norm_w_va != 0 -> P5
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R12, 0, CTRL_ALU(1)     ; P5 = has_norm_w

    ; Compute swizzled base SMEM addr for tid: swz0 = (tid ^ ((tid >> 3) & 3)) << 4 (pass p adds p*2048!)
    S_SHF_R_U32_I       R14, R56, 3, CTRL_ALU(6)
    S_LOP3_I            R14, R14, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R14, R56, R14, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R14, R14, 4, CTRL_ALU(6)            ; swz_sts0 (0..2032)

    S_BRA               .pl1_copy_only, PRED_NP5, CTRL_ALU(5)

    ; Pass 1a: Load x[B-1] & compute sum of squares + stage raw x into SMEM (avoids 2nd HBM read!)
    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)          ; ss = 0.0f
    S_MOV_I             R21, 0, CTRL_ALU(1)                 ; pass = 0..9
    S_MOV_R             R22, R14, CTRL_ALU(6)               ; swz_cur
.pl1_ss_lp:
    S_LDG_E_128         R0, R8, 0, CTRL_WR(0, 4)
    S_FFMA_R            R20, R0, R0, R20, CTRL_WAIT(1, 6)
    S_FFMA_R            R20, R1, R1, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R2, R2, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R3, R3, R20, CTRL_ALU(6)
    S_STS_128           R22, 0, R0, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R8,  R60, 2048, R8, CTRL_WAIT(32, 1)
    S_IADD3_I           R22, R22, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1,    RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R21, 10, CTRL_YLD(13)
    S_BRA               .pl1_ss_lp, PRED_P0, CTRL_ALU(5)

    ; Reduce sum-of-squares across 4 warps via SMEM 0x5000..0x500F -> inv_rms in R20
    P3_WARP_SUM_F32     R20, R24
    S_SHL_I             R23, R59, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_STS               R23, 0x5000, R20, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R24, RZ, 0x5000, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
    S_FADD_R            R20, R24, R26, CTRL_ALU(6)
    S_FMUL_I            R20, R20, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R20, R20, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R20, R20, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)

    ; Pass 1b: Scale staged x in SMEM by inv_rms * norm_w -> x_norm in SMEM (0-way!)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_R             R22, R14, CTRL_ALU(6)
.pl1_sc_lp:
    S_LDS_128           R0, R22, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R4, R10, 0, CTRL_WR(1, 2)
    S_FMUL_R            R0, R0, R20, CTRL_WAIT(1, 1)
    S_FMUL_R            R1, R1, R20, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R20, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R20, CTRL_ALU(6)
    S_FMUL_R            R0, R0, R4,  CTRL_WAIT(2, 1)
    S_FMUL_R            R1, R1, R5,  CTRL_ALU(1)
    S_FMUL_R            R2, R2, R6,  CTRL_ALU(1)
    S_FMUL_R            R3, R3, R7,  CTRL_ALU(6)
    S_STS_128           R22, 0, R0, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R10, R60, 2048, R10, CTRL_WAIT(32, 1)
    S_IADD3_I           R22, R22, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1,    RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R21, 10, CTRL_YLD(13)
    S_BRA               .pl1_sc_lp, PRED_P0, CTRL_ALU(5)
    S_BRA               .pl1_x_ready, PRED_PT, CTRL_ALU(5)

.pl1_copy_only:
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_R             R22, R14, CTRL_ALU(6)
.pl1_cp_lp:
    S_LDG_E_128         R0, R8, 0, CTRL_WR(0, 4)
    S_STS_128           R22, 0, R0, CTRL_RD_WAIT(5, 1, 2)
    S_IMAD_WIDE_U32_I   R8,  R60, 2048, R8, CTRL_WAIT(32, 1)
    S_IADD3_I           R22, R22, 2048, RZ, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1,    RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R21, 10, CTRL_YLD(13)
    S_BRA               .pl1_cp_lp, PRED_P0, CTRL_ALU(5)

.pl1_x_ready:
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 2: Precompute Planar Q6_K plane bases & 0-way x_norm SMEM pointers ---
    ;   x_smem_ptr0..3 (R32..R35) = lane*64 + ((q ^ ((lane>>1)&3)) << 4), q = 0..3
    S_SHF_R_U32_I       R0, R58, 1, CTRL_ALU(6)
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)   ; m = (lane >> 1) & 3
    S_SHL_I             R1, R58, 6, CTRL_ALU(1)             ; lane * 64
    S_SHL_I             R0, R0,  4, CTRL_ALU(6)             ; m * 16
    S_IADD3_R           R32, R1, R0, RZ, CTRL_ALU(6)        ; x_smem_ptr0
    S_LOP3_I            R33, R32, 16, LOP3_XOR, CTRL_ALU(1) ; x_smem_ptr1
    S_LOP3_I            R34, R32, 32, LOP3_XOR, CTRL_ALU(1) ; x_smem_ptr2
    S_LOP3_I            R35, R32, 48, LOP3_XOR, CTRL_ALU(1) ; x_smem_ptr3

    S_MOV_C0            R54, 0x190, CTRL_ALU(1)             ; M
    S_MOV_C0            R53, 0x194, CTRL_ALU(6)             ; grid_x
    S_IMAD_I            R52, R57, 4, R59, CTRL_ALU(1)       ; row_cur = cta*4 + warp_id
    S_SHL_I             R53, R53, 2, CTRL_ALU(6)            ; row_stride = grid_x * 4

    ; Plane base pointers (+ lane offset!):
    ;   R44:R45 = q_lo_base + lane*8
    ;   R46:R47 = q_hi_base + lane*4
    ;   R48:R49 = sc_base   + lane
    ;   R50:R51 = d_base    + (lane >> 4)*2
    S_MOV_C0            R44, 0x170, CTRL_ALU(1)             ; w_planar_va
    S_MOV_C0            R45, 0x174, CTRL_ALU(1)
    S_SHF_R_U32_I       R2,  R58, 4, CTRL_ALU(6)            ; lane >> 4 (0 or 1)

    S_IMAD_WIDE_U32_I   R46, R54, 2560, R44, CTRL_ALU(1)    ; q_hi_plane
    S_IMAD_WIDE_U32_I   R48, R54, 3840, R44, CTRL_ALU(1)    ; sc_plane
    S_IMAD_WIDE_U32_I   R50, R54, 4160, R44, CTRL_ALU(6)    ; d_plane

    S_IMAD_WIDE_U32_I   R44, R58, 8, R44, CTRL_ALU(1)       ; + lane*8
    S_IMAD_WIDE_U32_I   R46, R58, 4, R46, CTRL_ALU(1)       ; + lane*4
    S_IMAD_WIDE_U32_I   R48, R58, 1, R48, CTRL_ALU(1)       ; + lane*1
    S_IMAD_WIDE_U32_I   R50, R2,  2, R50, CTRL_ALU(6)       ; + (lane>>4)*2

    S_MOV_I             R29, F32_NEG_INF, CTRL_ALU(1)       ; best_val = -inf
    S_MOV_I             R30, 0, CTRL_ALU(6)                 ; best_idx = 0

    ; --- Phase 3: Vocab Row Loop (1 warp/row, stride = grid_x * 4) ---
.pl1_row_lp:
    S_ISETP_U32_R       CMP_GE, P0, R52, R54, CTRL_YLD(13)
    S_BRA               .pl1_cta_red, PRED_P0, CTRL_ALU(5)

    ; Row pointers (R36..R43) = plane_base + row_cur * row_bytes
    S_IMAD_WIDE_U32_I   R36, R52, 2560, R44, CTRL_ALU(1)    ; q_lo_cur
    S_IMAD_WIDE_U32_I   R38, R52, 1280, R46, CTRL_ALU(1)    ; q_hi_cur
    S_IMAD_WIDE_U32_I   R40, R52, 320,  R48, CTRL_ALU(1)    ; sc_cur
    S_IMAD_WIDE_U32_I   R42, R52, 40,   R50, CTRL_ALU(1)    ; d_cur
    S_MOV_I             R28, F32_ZERO, CTRL_ALU(1)          ; row_acc = 0.0f
    S_MOV_I             R55, 0, CTRL_ALU(6)                 ; it_off_x = 0 (steps +2048 up to 20480)

    ; Inner Loop: 10 iterations x 2 SBs (512 dims) = 5120 dims! (~40.5 insts/SB!)
.pl1_sb_lp:
    ; 100%-coalesced planar weight loads (EF = evict-first streaming!)
    S_LDG_E_64_EF       R16, R36, 0, CTRL_WR(0, 1)          ; w0:w1 (R16:R17, bar 0)
    S_LDG_E_EF          R18, R38, 0, CTRL_WR(0, 1)          ; w2    (R18,     bar 0)
    S_LDG_E_S8_EF       R19, R40, 0, CTRL_WR(1, 1)          ; sc    (R19,     bar 1)
    S_LDG_E_U16_EF      R20, R42, 0, CTRL_WR(1, 1)          ; d_f16 (R20,     bar 1)

    ; 0-way XOR-swizzled x_norm SMEM loads (4x LDS.128 -> R0..R15!)
    S_IADD3_R           R22, R32, R55, RZ, CTRL_ALU(1)
    S_IADD3_R           R23, R33, R55, RZ, CTRL_ALU(1)
    S_IADD3_R           R24, R34, R55, RZ, CTRL_ALU(1)
    S_IADD3_R           R25, R35, R55, RZ, CTRL_ALU(6)
    S_LDS_128           R0,  R22, 0, CTRL_WR(2, 1)          ; x[0..3]  (bar 2)
    S_LDS_128           R4,  R23, 0, CTRL_WR(2, 1)          ; x[4..7]  (bar 2)
    S_LDS_128           R8,  R24, 0, CTRL_WR(3, 1)          ; x[8..11] (bar 3)
    S_LDS_128           R12, R25, 0, CTRL_WR(3, 2)          ; x[12..15](bar 3)

    ; Unpack d (HADD2.F32) & sc (S_I2F_S32) while w0..w2 arrive!
    S_F16_TO_F32_H0     R20, R20, CTRL_WAIT(2, 1)           ; wait sc+d bar 1!
    S_I2F_S32           R19, R19, CTRL_ALU(6)
    S_FMUL_R            R21, R20, R19, CTRL_ALU(1)          ; d_sc (R21)

    ; Wait w0..w2 (bar 0) + x[0..15] (bars 2,3) -> mask 13 (avoids MIO-addr WAR on R22..R25!)
    S_NOP               CTRL_WAIT(13, 1)
    P3_PL_DOT4_A        R16, 0,  1, 0                       ; q0..q3  * x[0..3]
    P3_PL_DOT4_B        R16, R17, 4, 0                      ; q4..q7  * x[4..7]
    P3_PL_DOT4_C        R17, R18, 8, 0                      ; q8..q11 * x[8..11]
    P3_PL_DOT4_D        R18, 12, 0                          ; q12..q15* x[12..15]

    S_FFMA_R            R28, R26, R21, R28, CTRL_ALU(1)     ; row_acc += sb_dot * d_sc

    ; Advance pointers for next 2 SBs (512 dims)
    S_IMAD_WIDE_U32_I   R36, R60, 256, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R60, 128, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R60, 32,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R60, 4,   R42, CTRL_ALU(1)
    S_IADD3_I           R55, R55, 2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R55, 20480, CTRL_YLD(13)
    S_BRA               .pl1_sb_lp, PRED_P1, CTRL_ALU(5)

    ; Warp-reduce row_acc (R28) -> update warp best (R29, R30)
    P3_WARP_SUM_F32     R28, R24
    S_FSETP_R           CMP_GT, P1, R28, R29, CTRL_YLD(13)
    S_SEL_R             R29, R28, R29, P1, CTRL_ALU(1)
    S_SEL_R             R30, R52, R30, P1, CTRL_ALU(1)

    S_IADD3_R           R52, R52, R53, RZ, CTRL_ALU(6)
    S_BRA               .pl1_row_lp, PRED_PT, CTRL_ALU(5)

    ; --- Phase 4: CTA Argmax Reduction across 4 warps + Pad [grid_x..255] with -inf! ---
.pl1_cta_red:
    S_SHL_I             R0, R59, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_STS               R0, 0x5000, R29, CTRL_RD(5, 1), PRED_P1
    S_STS               R0, 0x5010, R30, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Only warp 0 finishes CTA reduction & writes part_val/part_idx!
    S_ISETP_U32_I       CMP_NE, P0, R59, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; part_val_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; part_idx_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x194, CTRL_ALU(6)              ; grid_x

    ; Lanes 0..3 load the 4 warp winners -> warp argmax across 4 lanes
    S_ISETP_U32_I       CMP_LT, P1, R58, 4, CTRL_ALU(1)
    S_SHL_I             R1, R58, 2, CTRL_YLD(13)
    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(6)
    S_LDS               R12, R1, 0x5000, CTRL_WR(0, 1), PRED_P1
    S_LDS               R13, R1, 0x5010, CTRL_WR(1, 2), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)
    P3_WARP_ARGMAX      R12, R13, R16, R17

    ; Lane 0 writes CTA winner to part_val_va[cta] & part_idx_va[cta]
    S_ISETP_U32_I       CMP_EQ, P2, R58, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R57, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R57, 4, R6, CTRL_YLD(13)
    S_STG_E             R14, 0, R12, CTRL_RD(5, 1), PRED_P2
    S_STG_E             R16, 0, R13, CTRL_RD(5, 2), PRED_P2

    ; MANDATORY FIX: CTA 0 warp 0 clears ALL remaining slots [grid_x..255] with F32_NEG_INF / 0
    ; (looping +32 so EVERY grid_x in 1..256 is 100% safe for k_argmax_p2_q38!)
    S_ISETP_U32_I       CMP_NE, P3, R57, 0, CTRL_YLD(13)
    S_BRA               .pl1_exit, PRED_P3, CTRL_ALU(5)

    S_IADD3_R           R9, R8, R58, RZ, CTRL_ALU(1)        ; slot = grid_x + lane
    S_MOV_I             R10, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_ALU(6)
.pl1_tail_lp:
    S_ISETP_U32_I       CMP_LT, P4, R9, 256, CTRL_YLD(13)
    S_BRA               .pl1_exit, PRED_NP4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R18, R9, 4, R4, CTRL_WAIT(32, 1)    ; wait prev STG bar 5 before reusing R18..R21!
    S_IMAD_WIDE_U32_I   R20, R9, 4, R6, CTRL_ALU(6)
    S_STG_E             R18, 0, R10, CTRL_RD(5, 1)
    S_STG_E             R20, 0, R11, CTRL_RD(5, 2)
    S_IADD3_I           R9, R9, 32, RZ, CTRL_ALU(6)
    S_BRA               .pl1_tail_lp, PRED_PT, CTRL_ALU(5)

.pl1_exit:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; Helper for B=1..8 Planar LM-Head: Decode 8 contiguous 6-bit weights -> R44..R51
;   and multiply by d_sc (R36)!
; ============================================================================
%macro P3_PLB8_DEC8_LO 3
    ; Decode q0..q7 from (w0=%1, w1=%2) * scale=%3 -> R44..R51 (uses R37=F32_MAGIC_U32)
    S_LOP3_3I           R44, %1, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, %1, 6,  CTRL_ALU(1)
    S_SHF_R_U32_I       R46, %1, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, %1, 18, CTRL_ALU(1)
    S_SHF_R_U32_I       R48, %1, 24, CTRL_ALU(1)
    S_SHF_R_U32_2R      R49, %1, 30, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R50, %2, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R51, %2, 10, CTRL_ALU(1)

    S_FADD_I            R44, R44, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_LOP3_3I           R45, R45, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R46, R46, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R47, R47, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R48, R48, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R49, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R50, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R51, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)

    S_FMUL_R            R44, R44, %3, CTRL_ALU(1)
    S_FADD_I            R45, R45, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R46, R46, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R47, R47, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_P32, CTRL_ALU(1)

    S_FMUL_R            R45, R45, %3, CTRL_ALU(1)
    S_FMUL_R            R46, R46, %3, CTRL_ALU(1)
    S_FMUL_R            R47, R47, %3, CTRL_ALU(1)
    S_FMUL_R            R48, R48, %3, CTRL_ALU(1)
    S_FMUL_R            R49, R49, %3, CTRL_ALU(1)
    S_FMUL_R            R50, R50, %3, CTRL_ALU(1)
    S_FMUL_R            R51, R51, %3, CTRL_ALU(6)
%endmacro

%macro P3_PLB8_DEC8_HI 3
    ; Decode q8..q15 from (w1=%1, w2=%2) * scale=%3 -> R44..R51 (uses R37=F32_MAGIC_U32)
    S_SHF_R_U32_I       R44, %1, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, %1, 22, CTRL_ALU(1)
    S_SHF_R_U32_2R      R46, %1, 28, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, %2, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R48, %2, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R49, %2, 14, CTRL_ALU(1)
    S_SHF_R_U32_I       R50, %2, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R51, %2, 26, CTRL_ALU(1)

    S_LOP3_3I           R44, R44, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R45, R45, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R46, R46, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R47, R47, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R48, R48, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R49, R49, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R50, R50, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R51, R51, 63, R37, LOP3_AB_OR_C, CTRL_ALU(1)

    S_FADD_I            R44, R44, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R45, R45, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R46, R46, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R47, R47, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R48, R48, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R49, R49, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R50, R50, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R51, R51, F32_NEG_MAGIC_P32, CTRL_ALU(1)

    S_FMUL_R            R44, R44, %3, CTRL_ALU(1)
    S_FMUL_R            R45, R45, %3, CTRL_ALU(1)
    S_FMUL_R            R46, R46, %3, CTRL_ALU(1)
    S_FMUL_R            R47, R47, %3, CTRL_ALU(1)
    S_FMUL_R            R48, R48, %3, CTRL_ALU(1)
    S_FMUL_R            R49, R49, %3, CTRL_ALU(1)
    S_FMUL_R            R50, R50, %3, CTRL_ALU(1)
    S_FMUL_R            R51, R51, %3, CTRL_ALU(6)
%endmacro

%macro P3_PLB8_DOT8_HALF 2
    ; Dot R44..R51 (8 decoded wts, already * d_sc) with x[0..B-1] at x_cur (R12:R13) + x_off (%1)
    ; and optional norm_w at norm_cur (R10:R11) + %1 (when P5 = has_norm_w)!
    ; args: byte_off (0 or 32), label_prefix
    S_LDG_E_128         R28, R10, ((%1)+0),  CTRL_WR(3, 1), PRED_P5
    S_LDG_E_128         R32, R10, ((%1)+16), CTRL_WR(4, 1), PRED_P5

    ; Prefetch x[0] into R16..R23 (bars 0,1) + P3 = (B > 1)
    S_LDG_E_128         R16, R12, ((%1)+0),  CTRL_WR(0, 1)
    S_LDG_E_128         R20, R12, ((%1)+16), CTRL_WR(1, 1)
    S_ISETP_U32_I       CMP_GT, P3, R60, 1, CTRL_ALU(1)

    S_BRA               .%2_dotb, PRED_NP5, CTRL_ALU(5)
    S_FMUL_R            R44, R44, R28, CTRL_WAIT(8, 1)
    S_FMUL_R            R45, R45, R29, CTRL_ALU(1)
    S_FMUL_R            R46, R46, R30, CTRL_ALU(1)
    S_FMUL_R            R47, R47, R31, CTRL_ALU(1)
    S_FMUL_R            R48, R48, R32, CTRL_WAIT(16, 1)
    S_FMUL_R            R49, R49, R33, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R34, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R35, CTRL_ALU(6)

.%2_dotb:
    S_IMAD_WIDE_U32_I   R14, R61, 20480, R12, CTRL_WAIT(24, 1) ; odd_ptr  = &x[1]
    S_IMAD_WIDE_U32_I   R24, R61, 40960, R12, CTRL_ALU(6)      ; even_ptr = &x[2]
    %assign _tb 0
    %rep 8
        %if (_tb & 1) == 0
            S_LDG_E_128       R28, R14, ((%1)+0),  CTRL_WR(3, 1), PRED_P3
            S_LDG_E_128       R32, R14, ((%1)+16), CTRL_WR(4, 1), PRED_P3
            %if _tb < 6
                S_ISETP_U32_I CMP_GT, P4, R60, (_tb + 2), CTRL_ALU(1)
            %endif
            S_FMUL_R          R26, R44, R16,      CTRL_WAIT(1, 1)
            S_FFMA_R          _tb, R45, R17, _tb, CTRL_ALU(3)
            S_FFMA_R          R26, R46, R18, R26, CTRL_ALU(1)
            S_FFMA_R          _tb, R47, R19, _tb, CTRL_ALU(3)
            S_FFMA_R          R26, R48, R20, R26, CTRL_WAIT(2, 1)
            S_FFMA_R          _tb, R49, R21, _tb, CTRL_ALU(3)
            S_FFMA_R          R26, R50, R22, R26, CTRL_ALU(1)
            S_FFMA_R          _tb, R51, R23, _tb, CTRL_ALU(4)
            S_FADD_R          _tb, _tb, R26,      CTRL_ALU(4)
            %if _tb >= 2 && _tb <= 4
                S_IMAD_WIDE_U32_I R24, R61, 40960, R24, CTRL_ALU(6)
            %endif
            S_BRA             .%2_done, PRED_NP3, CTRL_ALU(5)
        %else
            %if _tb < 7
                S_LDG_E_128   R16, R24, ((%1)+0),  CTRL_WR(0, 1), PRED_P4
                S_LDG_E_128   R20, R24, ((%1)+16), CTRL_WR(1, 1), PRED_P4
                S_ISETP_U32_I CMP_GT, P3, R60, (_tb + 2), CTRL_ALU(1)
            %endif
            S_FMUL_R          R26, R44, R28,      CTRL_WAIT(8, 1)
            S_FFMA_R          _tb, R45, R29, _tb, CTRL_ALU(3)
            S_FFMA_R          R26, R46, R30, R26, CTRL_ALU(1)
            S_FFMA_R          _tb, R47, R31, _tb, CTRL_ALU(3)
            S_FFMA_R          R26, R48, R32, R26, CTRL_WAIT(16, 1)
            S_FFMA_R          _tb, R49, R33, _tb, CTRL_ALU(3)
            S_FFMA_R          R26, R50, R34, R26, CTRL_ALU(1)
            S_FFMA_R          _tb, R51, R35, _tb, CTRL_ALU(4)
            S_FADD_R          _tb, _tb, R26,      CTRL_ALU(4)
            %if _tb <= 5
                S_IMAD_WIDE_U32_I R14, R61, 40960, R14, CTRL_ALU(6)
            %endif
            %if _tb < 7
                S_BRA         .%2_done, PRED_NP4, CTRL_ALU(5)
            %endif
        %endif
        %assign _tb (_tb + 1)
    %endrep
.%2_done:
    S_NOP               CTRL_WAIT(27, 1)
%endmacro

; ============================================================================
; 3. k_rmsnorm_lmhead_argmax_b8_planar_sm70
;    100% cbuf0 ABI drop-in replacement for k_rmsnorm_lmhead_argmax_b8_sm70!
;    grid = (grid_x, 1, 1), block = 128, regs = 64 (max GP <= R61), smem = 0x400
;    c0[0x160] u64 out_pair_va   ([B, grid_x] x {f32 val, u32 global_tok_id}; 0=logits-only!)
;    c0[0x168] u64 w_planar_va   ([M, 4200B] 4-plane planar Q6_K)
;    c0[0x170] u64 x_f32_va      ([B, 5120] f32)
;    c0[0x178] u64 norm_w_va     ([5120] f32; 0 = x_f32 already normalized!)
;    c0[0x180] u64 state_va      ([+16]=B; if 0 -> c0[0x1a0]=B_imm)
;    c0[0x188] u64 logits_out_va (optional [B, M] f32; 0 = disabled)
;    c0[0x190] u32 M             (124160)
;    c0[0x194] u32 vocab_off     (0 on GPU 0, 124160 on GPU 1)
;    c0[0x198] u32 grid_x        (number of CTAs launched)
;    c0[0x1a0] u32 B_imm         (fallback B in 1..8 when state_va == 0)
; ============================================================================
align 256
k_rmsnorm_lmhead_argmax_b8_planar_sm70:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..127)
    S_S2R               R58, SR_CTAID_X, CTRL_WR(1, 1)      ; cta
    S_S2R               R59, SR_LANEID,  CTRL_WR(2, 1)      ; lane (0..31)

    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)
    S_MOV_C0            R60, 0x1a0, CTRL_ALU(6)             ; B_imm
    S_LOP3_R            R6,  R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(13)
    S_LDG_E             R60, R4, 16, CTRL_WR(3, 2), PRED_P0 ; B (bar 3)

    S_ISETP_U32_I       CMP_EQ, P0, R60, 0, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R8, 0x178, CTRL_ALU(1)              ; norm_w_va
    S_MOV_C0            R9, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R10, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R10, 0, CTRL_ALU(1)     ; P5 = has_norm_w

    ; Step 1: Compute inv_rms[0..B-1] -> SMEM[0x00..0x1F]
    S_MOV_I             R11, 0, CTRL_ALU(1)                 ; b = 0
    S_SHF_R_U32_I       R12, R57, 5, CTRL_ALU(6)            ; warp_id (0..3)
    S_SHL_I             R13, R12, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R59, 0, CTRL_ALU(1)     ; lane == 0
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_ALU(6)     ; tid == 0

.pl8_rmslp:
    S_ISETP_U32_R       CMP_GE, P0, R11, R60, CTRL_YLD(13)
    S_BRA               .pl8_initbest, PRED_P0, CTRL_ALU(5)

    S_BRA               .pl8_rms_one, PRED_NP5, CTRL_ALU(5)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)             ; x_f32_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_IMAD_I            R16, R11, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R57, 4, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R16, 4, R14, CTRL_ALU(6)
    S_MOV_I             R20, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 1, CTRL_ALU(6)
.pl8_sslp:
    S_ISETP_U32_I       CMP_GE, P3, R21, 10, CTRL_YLD(13)
    S_BRA               .pl8_ssred, PRED_P3, CTRL_ALU(5)
    S_LDG_E_128         R24, R14, 0, CTRL_WR(0, 4)
    S_FFMA_R            R20, R24, R24, R20, CTRL_WAIT(1, 6)
    S_FFMA_R            R20, R25, R25, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R26, R26, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R27, R27, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R22, 2048, R14, CTRL_ALU(1)
    S_IADD3_I           R21, R21, 1, RZ, CTRL_ALU(6)
    S_BRA               .pl8_sslp, PRED_PT, CTRL_ALU(5)

.pl8_ssred:
    P3_WARP_SUM_F32     R20, R24
    S_STS               R13, 0x20, R20, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R24, RZ, 0x20, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
    S_FADD_R            R20, R24, R26, CTRL_ALU(6)
    S_FMUL_I            R20, R20, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R20, R20, F32_EPS_1E6, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R20, R20, CTRL_WR(1, 4)
    S_SHL_I             R21, R11, 2, CTRL_WAIT(2, 6)
    S_STS               R21, 0, R20, CTRL_RD(5, 2), PRED_P2
    S_BRA               .pl8_rmsnxt, PRED_PT, CTRL_ALU(5)

.pl8_rms_one:
    S_MOV_I             R20, F32_ONE, CTRL_ALU(1)
    S_SHL_I             R21, R11, 2, CTRL_ALU(6)
    S_STS               R21, 0, R20, CTRL_RD(5, 2), PRED_P2

.pl8_rmsnxt:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_IADD3_I           R11, R11, 1, RZ, CTRL_ALU(6)
    S_BRA               .pl8_rmslp, PRED_PT, CTRL_ALU(5)

.pl8_initbest:
    ; Init best_val[4,8] = -inf (0x100..0x17F) & best_idx[4,8] = 0 (0x180..0x1FF)
    S_ISETP_U32_I       CMP_LT, P0, R57, 32, CTRL_YLD(13)
    S_SHL_I             R11, R57, 2, CTRL_ALU(1)
    S_MOV_I             R14, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(6)
    S_STS               R11, 0x100, R14, CTRL_RD(5, 1), PRED_P0
    S_STS               R11, 0x180, R15, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Step 2: Persistent Planar Q6_K setup (regs = 64, max GP <= R61!)
    ;   R54=row_cur, R55=row_stride, R56=M, R57=tid, R58=cta, R59=lane, R60=B, R61=const 1
    ;   R37=F32_MAGIC_U32, R42=it (0..9), R43=lane>>4
    ;   Plane offsets stored in SMEM[0x40..0x5F] (4 x 64-bit base ptrs + lane off!) -> keeps GP <= R61!
    S_MOV_C0            R56, 0x190, CTRL_ALU(1)             ; M
    S_MOV_C0            R55, 0x198, CTRL_ALU(1)             ; grid_x
    S_MOV_I             R61, 1, CTRL_ALU(1)                 ; const 1
    S_MOV_I             R37, F32_MAGIC_U32, CTRL_ALU(6)
    S_IMAD_I            R54, R58, 4, R12, CTRL_ALU(1)       ; row_cur = cta*4 + warp_id
    S_SHL_I             R55, R55, 2, CTRL_ALU(1)            ; row_stride = grid_x * 4
    S_SHF_R_U32_I       R43, R59, 4, CTRL_ALU(6)            ; lane >> 4

    ; Compute 4 base plane pointers once (lane-independent) in warp 0 lane 0 -> SMEM[0x40..0x5F]
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)             ; w_planar_va
    S_MOV_C0            R21, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R56, 2560, R20, CTRL_ALU(1)    ; q_hi_plane
    S_IMAD_WIDE_U32_I   R24, R56, 3840, R20, CTRL_ALU(1)    ; sc_plane
    S_IMAD_WIDE_U32_I   R26, R56, 4160, R20, CTRL_ALU(6)    ; d_plane
    S_STS_64            RZ, 0x40, R20, CTRL_RD(5, 1), PRED_P2
    S_STS_64            RZ, 0x48, R22, CTRL_RD(5, 1), PRED_P2
    S_STS_64            RZ, 0x50, R24, CTRL_RD(5, 1), PRED_P2
    S_STS_64            RZ, 0x58, R26, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; --- Row loop ---
.pl8_rowlp:
    S_ISETP_U32_R       CMP_GE, P0, R54, R56, CTRL_YLD(13)
    S_BRA               .pl8_ctared, PRED_P0, CTRL_ALU(5)

    %assign _z 0
    %rep 8
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z (_z + 1)
    %endrep

    ; Init x_cur (R12:R13) = x_f32_va + lane*64, norm_cur (R10:R11) = norm_w_va + lane*64
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R59, 64, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R59, 64, R12, CTRL_ALU(1)

    ; Row base pointers in R38:R39 (q_lo), R40:R41 (q_hi), R52:R53 (sc), R8:R9 (d)
    S_LDS_64            R38, RZ, 0x40, CTRL_WR(0, 1)
    S_LDS_64            R40, RZ, 0x48, CTRL_WR(0, 1)
    S_LDS_64            R52, RZ, 0x50, CTRL_WR(1, 1)
    S_LDS_64            R8,  RZ, 0x58, CTRL_WR(1, 2)

    S_IMAD_WIDE_U32_I   R38, R54, 2560, R38, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R40, R54, 1280, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R54, 320,  R52, CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I   R8,  R54, 40,   R8,  CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R38, R59, 8, R38, CTRL_ALU(1)       ; q_lo_cur
    S_IMAD_WIDE_U32_I   R40, R59, 4, R40, CTRL_ALU(1)       ; q_hi_cur
    S_IMAD_WIDE_U32_I   R52, R59, 1, R52, CTRL_ALU(1)       ; sc_cur
    S_IMAD_WIDE_U32_I   R8,  R43, 2, R8,  CTRL_ALU(1)       ; d_cur
    S_MOV_I             R42, 0, CTRL_ALU(6)                 ; it = 0..9

    ; --- Inner Loop: 10 iterations x 2 SBs (512 dims) = 5120 dims! ---
.pl8_sblp:
    S_ISETP_U32_I       CMP_GE, P1, R42, 10, CTRL_YLD(13)
    S_BRA               .pl8_rowred, PRED_P1, CTRL_ALU(5)

    ; 100%-coalesced planar weight loads: w0:w1 (R16:R17, L1-kept for half 1), sc (R19), d (R20)
    S_LDG_E_64          R16, R38, 0, CTRL_WR(0, 1)          ; w0:w1 (kept in L1 for Half 1!)
    S_LDG_E_S8_EF       R19, R52, 0, CTRL_WR(1, 1)          ; sc
    S_LDG_E_U16_EF      R20, R8,  0, CTRL_WR(1, 2)          ; d_f16

    ; Compute d_sc (R36)
    S_F16_TO_F32_H0     R20, R20, CTRL_WAIT(2, 1)
    S_I2F_S32           R19, R19, CTRL_ALU(6)
    S_FMUL_R            R36, R20, R19, CTRL_ALU(6)          ; d_sc (R36)

    ; Half 0: q0..q7 -> R44..R51 -> dot across B=1..8 tokens!
    S_NOP               CTRL_WAIT(1, 1)                     ; wait w0:w1 (bar 0)!
    P3_PLB8_DEC8_LO     R16, R17, R36
    P3_PLB8_DOT8_HALF   0, pl8_h0

    ; Half 1: w1 (R38+4, L1 hit!) + w2 (R40+0, single load EF!) -> decode q8..q15 -> dot!
    S_LDG_E_EF          R17, R38, 4, CTRL_WR(0, 1)          ; w1 (L1 hit, evict after use)
    S_LDG_E_EF          R18, R40, 0, CTRL_WR(0, 2)          ; w2 (single coalesced load EF!)
    S_NOP               CTRL_WAIT(1, 1)
    P3_PLB8_DEC8_HI     R17, R18, R36
    P3_PLB8_DOT8_HALF   32, pl8_h1

    ; Advance pointers for next 2 SBs (512 dims = 2048B in x & norm_w!)
    S_IMAD_WIDE_U32_I   R38, R61, 256,  R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R61, 128,  R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R52, R61, 32,   R52, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R61, 4,    R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R61, 2048, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R61, 2048, R12, CTRL_ALU(1)
    S_IADD3_I           R42, R42, 1,    RZ,  CTRL_ALU(6)
    S_BRA               .pl8_sblp, PRED_PT, CTRL_ALU(5)

.pl8_rowred:
    P3_WARP_SUM4_F32    R0, R16
    P3_WARP_SUM4_F32    R4, R16

    S_ISETP_U32_I       CMP_NE, P3, R59, 0, CTRL_YLD(13)
    S_BRA               .pl8_rownxt, PRED_P3, CTRL_ALU(5)

    S_LDS_128           R16, RZ, 0,  CTRL_WR(0, 1)          ; inv_rms[0..3]
    S_LDS_128           R20, RZ, 16, CTRL_WR(1, 2)          ; inv_rms[4..7]
    S_FMUL_R            R0, R0, R16, CTRL_WAIT(1, 1)
    S_FMUL_R            R1, R1, R17, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R18, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R19, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R20, CTRL_WAIT(2, 1)
    S_FMUL_R            R5, R5, R21, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R22, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R23, CTRL_ALU(6)

    S_MOV_C0            R24, 0x188, CTRL_ALU(1)             ; logits_out_va
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x194, CTRL_ALU(6)             ; vocab_off
    S_IADD3_R           R27, R54, R26, RZ, CTRL_ALU(1)      ; global_tok_id = row + vocab_off
    S_LOP3_R            R28, R24, R25, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_ALU(1)     ; P4 = write_logits
    S_IMAD_WIDE_U32_I   R24, R54, 4, R24, CTRL_ALU(1)       ; &logits[0, row]
    S_SHF_R_U32_I       R28, R57, 5, CTRL_ALU(6)            ; warp_id (0..3)
    S_SHL_I             R28, R28, 5, CTRL_ALU(6)            ; warp_id * 32B

    %assign _ub 0
    %rep 8
        S_ISETP_U32_I   CMP_LE, P2, R60, _ub, CTRL_YLD(13)
        S_BRA           .pl8_rownxt, PRED_P2, CTRL_ALU(5)
        S_STG_E         R24, 0, _ub, CTRL_RD(5, 1), PRED_P4
        S_LDS           R29, R28, (0x100 + _ub*4), CTRL_WR(2, 4)
        S_FSETP_R       CMP_GT, P1, _ub, R29, CTRL_WAIT_YLD(4, 13)
        S_STS           R28, (0x100 + _ub*4), _ub, CTRL_RD(5, 1), PRED_P1
        S_STS           R28, (0x180 + _ub*4), R27, CTRL_RD(5, 2), PRED_P1
        S_NOP           CTRL_WAIT(32, 1)
        %if _ub < 7
            S_IMAD_WIDE_U32_I R24, R56, 4, R24, CTRL_ALU(6)
        %endif
        %assign _ub (_ub + 1)
    %endrep

.pl8_rownxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_R           R54, R54, R55, RZ, CTRL_ALU(6)
    S_BRA               .pl8_rowlp, PRED_PT, CTRL_ALU(5)

.pl8_ctared:
    ; Skip CTA argmax reduction & store cleanly if out_pair_va == 0 (logits-only DFlash2 mode!)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(6)
    S_LOP3_R            R6, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R57, R60, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R10, R57, 2, CTRL_ALU(6)            ; b * 4
    S_LDS               R16, R10, 0x100, CTRL_WR(0, 1)
    S_LDS               R17, R10, 0x180, CTRL_WR(0, 1)
    S_LDS               R18, R10, 0x120, CTRL_WR(1, 1)
    S_LDS               R19, R10, 0x1a0, CTRL_WR(1, 1)
    S_LDS               R20, R10, 0x140, CTRL_WR(2, 1)
    S_LDS               R21, R10, 0x1c0, CTRL_WR(2, 1)
    S_LDS               R22, R10, 0x160, CTRL_WR(3, 1)
    S_LDS               R23, R10, 0x1e0, CTRL_WR(3, 2)

    S_FSETP_R           CMP_GT, P1, R18, R16, CTRL_WAIT_YLD(3, 13)
    S_SEL_R             R16, R18, R16, P1, CTRL_ALU(1)
    S_SEL_R             R17, R19, R17, P1, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R22, R20, CTRL_WAIT_YLD(12, 13)
    S_SEL_R             R20, R22, R20, P2, CTRL_ALU(1)
    S_SEL_R             R21, R23, R21, P2, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P1, R20, R16, CTRL_YLD(13)
    S_SEL_R             R16, R20, R16, P1, CTRL_ALU(1)
    S_SEL_R             R17, R21, R17, P1, CTRL_ALU(6)

    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x198, CTRL_ALU(6)              ; grid_x
    S_IMAD_R            R7, R57, R6, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R7, 8, R4, CTRL_ALU(6)
    S_STG_E_64          R4, 0, R16, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

