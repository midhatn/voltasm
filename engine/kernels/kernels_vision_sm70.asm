; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; kernels_vision_sm70.asm - Pure Volta SM70 SASS 4-Pillar Vision Engine
;   for Qwen3.8-27B (Qwen3_5VisionModel + Interleaved 3D mRoPE [11,11,10]).
;
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;   Zero new GEMM kernels (reuses existing 256x128 HMMA.884.F32.F32 GEMMs
;   via bit-exact GELU(0)=0 padding: qkv 3456->3584, mlp_fc1/2 4304->4352).
;
; Exported Kernels (9):
;   1. k_vit_resize_patchify_sm70   - GPU 2-pass separable Pillow-exact bicubic
;                                     smart-resize (intermediate [0,255] clamp +
;                                     uint8 quantize) + [0.5,0.5,0.5] norm +
;                                     spatial-merge 16x16x3 -> [N_p, 768] FP16
;   2. k_vit_pos_interp_add_sm70    - Exact 48x48 fast_pos_embed_interpolate +
;                                     Conv3d bias + patch_embed add (D_v=1152)
;   3. k_vit_layernorm_f16_sm70     - nn.LayerNorm(1152, eps=1e-6) FP32 mean/var
;                                     (WARPSYNC before every SHFL.BFLY) -> FP16
;                                     + optional fused add_bias_residual mode
;   4. k_vit_rope2d_qkv_sm70        - qkv_bias + 2D Vision RoPE (d=72, rot=36,
;                                     split-half) on Q/K + transpose & zero-pad
;                                     72->80 into [H, N_p, 80] FP16
;   5. k_vit_fa2_d72_varlen_sm70    - Bidirectional varlen (cu_seqlens) Volta
;                                     HMMA.884.F32.F32 FlashAttention-2
;                                     (Br=64, Bc=64, D_pad=80, MaxR<=93,
;                                      smem=28 KiB -> 2 CTAs/SM in 0x11,
;                                      0-way SMEM, loop < 12 KiB L0I$) -> [N_p, H*72]
;   6. k_vit_bias_gelu_tanh_sm70    - fc1_bias + exact gelu_pytorch_tanh FP32
;                                     -> FP16, zeroing padded cols C_real..C_pad-1
;   7. k_vit_bias_res_add_sm70      - FP32-accum y = x + proj + bias -> FP16/FP32
;   8. k_vit_merger_gelu_erf_sm70   - PatchMerger multi-mode kernel:
;                                       mode=0: LN(1152) -> 2x2 merge [N_m,4608] FP16
;                                       mode=1: fc1_bias + exact nn.GELU(erf) FP16
;                                       mode=2: fc2_bias -> [N_m, 5120] FP16/FP32
;   9. k_mrope_3d_interleaved_sm70  - Zero-branch lane%3 3D mRoPE ([11,11,10])
;                                     from FP64-exact G_ROPE_1D_VA -> G_ROPE_VA
; ============================================================================

; Guarded shared constants (100% standalone AND co-include safe)
%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6             0x358637bd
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

; Vision-local IEEE-754 FP32 constants (all VIS_-prefixed -> zero collisions)

; True truncate-toward-zero F2I.TRUNC.NTZ (hi=0x20f100, NOT 0x203100 which is RN!)
%macro VIS_F2I_S32_TRUNC 3-4 PRED_PT
    dq (0x0305 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x000000000020f100 | (%3))
%endmacro

%define VIS_F32_ZERO            0x00000000      ;  0.0f
%define VIS_F32_HALF            0x3f000000      ;  0.5f
%define VIS_F32_NEG_HALF        0xbf000000      ; -0.5f
%define VIS_F32_ONE             0x3f800000      ;  1.0f
%define VIS_F32_NEG_ONE         0xbf800000      ; -1.0f
%define VIS_F32_1P5             0x3fc00000      ;  1.5f
%define VIS_F32_NEG_1P5         0xbfc00000      ; -1.5f
%define VIS_F32_TWO             0x40000000      ;  2.0f
%define VIS_F32_2P5             0x40200000      ;  2.5f
%define VIS_F32_NEG_2P5         0xc0200000      ; -2.5f
%define VIS_F32_NEG_FOUR        0xc0800000      ; -4.0f
%define VIS_F32_EPS_1E12        0x2b8cbccc      ;  1.0e-12f
%define VIS_F32_255             0x437f0000      ;  255.0f
%define VIS_F32_2_DIV_255       0x3c008081      ;  2.0f / 255.0f
%define VIS_F32_FP16_MAX        0x477fe000      ;  65504.0f
%define VIS_F32_FP16_MIN        0xc77fe000      ; -65504.0f
%define VIS_F32_NEG_1E20        0xe0ad78ec      ; -1.0e20f
%define VIS_F32_NEG_150         0xc3160000      ; -150.0f
%define VIS_F32_NEG_80          0xc2a00000      ; -80.0f
%define VIS_F32_LOG2E           0x3fb8aa3b      ;  log2(e)
%define VIS_F32_NEG_LOG2E       0xbfb8aa3b      ; -log2(e)
%define VIS_F32_NEG_2_LOG2E     0xc038aa3b      ; -2 * log2(e)
%define VIS_F32_INV_SQRT72      0x3df15bef      ;  1.0f / sqrt(72.0f)
%define VIS_F32_SQRT_2_PI       0x3f4c422a      ;  sqrt(2.0 / pi)
%define VIS_F32_GELU_K          0x3d372713      ;  0.044715f
%define VIS_F32_TANH_TH         0x3d800000      ;  0.0625f
%define VIS_F32_NEG_1_3         0xbeaaaaab      ; -1.0f / 3.0f
%define VIS_F32_TWO_15          0x3e088889      ;  2.0f / 15.0f
%define VIS_F32_INV_SQRT2       0x3f3504f3      ;  1.0f / sqrt(2.0f)
%define VIS_F32_ERF_P           0x3ea7ba05      ;  0.3275911f
%define VIS_F32_ERF_A1          0x3e827906      ;  0.254829592f
%define VIS_F32_ERF_A2          0xbe91a98e      ; -0.284496736f
%define VIS_F32_ERF_A3          0x3fb5f0e3      ;  1.421413741f
%define VIS_F32_ERF_A4          0xbfba00e3      ; -1.453152027f
%define VIS_F32_ERF_A5          0x3f87dc22      ;  1.061405429f
%define VIS_F32_EPS_1E6         0x358637bd      ;  1.0e-6f

; 256-byte kernel alignment using legal SM70 NOPs (standalone & co-include safe)
%macro VIS_PAD_256 0
    %rep 16
        %if (($ - $$) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

global k_vit_resize_patchify_sm70
global k_vit_pos_interp_add_sm70
global k_vit_layernorm_f16_sm70
global k_vit_rope2d_qkv_sm70
global k_vit_fa2_d72_varlen_sm70
global k_vit_bias_gelu_tanh_sm70
global k_vit_bias_res_add_sm70
global k_vit_merger_gelu_erf_sm70
global k_mrope_3d_interleaved_sm70

; ============================================================================
; SHARED VIS HELPER MACROS (Volta SM70 ITS & 0-bank-note compliant)
; ============================================================================

; Warp-wide FP32 butterfly sum with S_WARPSYNC_ALL before EVERY SHFL.BFLY.
%macro VIS_WARP_SUM_F32 2
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 2)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

; Full 24-bit FP32 rsqrt via MUFU.RSQ + 1 Newton-Raphson step.
%macro VIS_RSQRT_NR 4
    S_MUFU              MUFU_RSQ, %1, %2, CTRL_WR(0, 4)
    S_FMUL_I            %3, %2, VIS_F32_NEG_HALF, CTRL_ALU(6)
    S_FMUL_R            %4, %1, %1, CTRL_WAIT(1, 6)
    S_FMUL_R            %4, %3, %4, CTRL_ALU(6)
    S_FADD_I            %4, %4, VIS_F32_1P5, CTRL_ALU(6)
    S_FMUL_R            %1, %1, %4, CTRL_ALU(6)
%endmacro

; Full 24-bit FP32 reciprocal via MUFU.RCP + 1 Newton-Raphson step.
%macro VIS_RCP_NR 3
    S_MUFU              MUFU_RCP, %1, %2, CTRL_WR(0, 4)
    S_FMUL_R            %3, %2, %1, CTRL_WAIT(1, 6)
    S_FMUL_I            %3, %3, VIS_F32_NEG_ONE, CTRL_ALU(6)
    S_FADD_I            %3, %3, VIS_F32_TWO, CTRL_ALU(6)
    S_FMUL_R            %1, %1, %3, CTRL_ALU(6)
%endmacro

; Clamp FP32 pair (%2, %3) to [r_min(%6), r_max(%7)] and pack -> FP16x2 in %1.
%macro VIS_CLAMP_PACK_F16 7
    S_FMAX_R            %4, %2, %6, CTRL_ALU(1)
    S_FMAX_R            %5, %3, %6, CTRL_ALU(6)
    S_FMIN_R            %4, %4, %7, CTRL_ALU(1)
    S_FMIN_R            %5, %5, %7, CTRL_ALU(6)
    S_F2F_F16_F32       %4, %4, CTRL_WR(0, 1)
    S_F2F_F16_F32       %5, %5, CTRL_WR(1, 4)
    S_PRMT_I            %1, %4, 0x5410, %5, CTRL_WAIT(3, 6)
%endmacro

; Pillow-exact Keys Catmull-Rom (a=-0.5) cubic kernel w(u) for u >= 0.0f:
;   u < 1.0: (1.5*u^2 - 2.5*u)*u + 1.0
;   u < 2.0: ((-0.5*u + 2.5)*u - 4.0)*u + 2.0
;   u >= 2.0: 0.0
; Input: %1 = u (>=0). Output: %2 = w(u). Scratch: %3, %4, P0, P1.
%macro VIS_CUBIC_W_F32 4
    S_FMUL_I            %3, %1, VIS_F32_1P5, CTRL_ALU(1)
    S_FMUL_I            %4, %1, VIS_F32_NEG_HALF, CTRL_ALU(6)
    S_FADD_I            %3, %3, VIS_F32_NEG_2P5, CTRL_ALU(1)
    S_FADD_I            %4, %4, VIS_F32_2P5, CTRL_ALU(6)
    S_FMUL_R            %3, %3, %1, CTRL_ALU(1)
    S_FMUL_R            %4, %4, %1, CTRL_ALU(6)
    S_FMUL_R            %3, %3, %1, CTRL_ALU(1)
    S_FADD_I            %4, %4, VIS_F32_NEG_FOUR, CTRL_ALU(6)
    S_FADD_I            %3, %3, VIS_F32_ONE, CTRL_ALU(1)
    S_FMUL_R            %4, %4, %1, CTRL_ALU(6)
    S_MOV_I             %2, VIS_F32_ONE, CTRL_ALU(1)
    S_FADD_I            %4, %4, VIS_F32_TWO, CTRL_ALU(6)
    S_FSETP_R           CMP_LT, P0, %1, %2, CTRL_ALU(1)
    S_MOV_I             %2, VIS_F32_TWO, CTRL_ALU(6)
    S_FSETP_R           CMP_LT, P1, %1, %2, CTRL_ALU(1)
    S_MOV_I             %2, VIS_F32_ZERO, CTRL_YLD(12)
    S_FSEL_R            %2, %4, %2, P1, CTRL_ALU(6)
    S_FSEL_R            %2, %3, %2, P0, CTRL_ALU(6)
%endmacro

; Compute exact gelu_pytorch_tanh(x) in FP32 (modifies %1 in-place).
%macro VIS_GELU_TANH_F32 5
    S_FMUL_R            %2, %1, %1, CTRL_ALU(6)
    S_FMUL_R            %2, %2, %1, CTRL_ALU(6)
    S_FFMA_I            %2, %2, VIS_F32_GELU_K, %1, CTRL_ALU(6)
    S_FMUL_I            %2, %2, VIS_F32_SQRT_2_PI, CTRL_ALU(6)
    S_LOP3_I            %3, %2, 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_MOV_I             %5, VIS_F32_TANH_TH, CTRL_ALU(6)
    S_FSETP_R           CMP_LT, P4, %3, %5, CTRL_ALU(6)
    S_FMUL_R            %5, %3, %3, CTRL_ALU(6)
    S_FMUL_I            %2, %5, VIS_F32_TWO_15, CTRL_ALU(6)
    S_FADD_I            %2, %2, VIS_F32_NEG_1_3, CTRL_ALU(6)
    S_FMUL_R            %2, %2, %5, CTRL_ALU(6)
    S_FADD_I            %2, %2, VIS_F32_ONE, CTRL_ALU(6)
    S_FMUL_R            %2, %3, %2, CTRL_ALU(6)
    S_FMUL_I            %5, %3, VIS_F32_NEG_2_LOG2E, CTRL_ALU(1)
    S_MOV_I             %3, VIS_F32_NEG_80, CTRL_ALU(6)
    S_FMAX_R            %5, %5, %3, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, %5, %5, CTRL_WR(0, 4)
    S_FADD_I            %3, %5, VIS_F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, %3, %3, CTRL_WR(0, 4)
    S_FMUL_I            %5, %5, VIS_F32_NEG_ONE, CTRL_ALU(6)
    S_FADD_I            %5, %5, VIS_F32_ONE, CTRL_ALU(6)
    S_FMUL_R            %3, %5, %3, CTRL_WAIT(1, 6)
    S_FSEL_R            %2, %2, %3, P4, CTRL_ALU(6)
    S_LOP3_R            %2, %2, %4, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            %2, %2, VIS_F32_ONE, CTRL_ALU(6)
    S_FMUL_I            %2, %2, VIS_F32_HALF, CTRL_ALU(6)
    S_FMUL_R            %1, %1, %2, CTRL_ALU(6)
%endmacro

; Compute exact nn.GELU(x) = 0.5*x*(1 + erf(x/sqrt(2))) in FP32 (< 2.2e-7 err).
%macro VIS_GELU_ERF_F32 5
    S_LOP3_I            %2, %1, 0x7fffffff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %3, %1, 0x80000000, LOP3_AND, CTRL_ALU(6)
    S_FMUL_I            %2, %2, VIS_F32_INV_SQRT2, CTRL_ALU(6)
    S_FMUL_I            %5, %2, VIS_F32_ERF_P, CTRL_ALU(6)
    S_FADD_I            %5, %5, VIS_F32_ONE, CTRL_ALU(6)
    VIS_RCP_NR          %4, %5, %5
    S_MOV_I             %5, VIS_F32_ERF_A5, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_FADD_I            %5, %5, VIS_F32_ERF_A4, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_FADD_I            %5, %5, VIS_F32_ERF_A3, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_FADD_I            %5, %5, VIS_F32_ERF_A2, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_FADD_I            %5, %5, VIS_F32_ERF_A1, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_FMUL_R            %2, %2, %2, CTRL_ALU(6)
    S_FMUL_I            %2, %2, VIS_F32_NEG_LOG2E, CTRL_ALU(1)
    S_MOV_I             %4, VIS_F32_NEG_80, CTRL_ALU(6)
    S_FMAX_R            %2, %2, %4, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, %4, %2, CTRL_WR(0, 4)
    S_FMUL_R            %4, %5, %4, CTRL_WAIT(1, 6)
    S_FMUL_I            %4, %4, VIS_F32_NEG_ONE, CTRL_ALU(6)
    S_FADD_I            %4, %4, VIS_F32_ONE, CTRL_ALU(6)
    S_LOP3_R            %4, %4, %3, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            %4, %4, VIS_F32_ONE, CTRL_ALU(6)
    S_FMUL_I            %4, %4, VIS_F32_HALF, CTRL_ALU(6)
    S_FMUL_R            %1, %1, %4, CTRL_ALU(6)
%endmacro

%macro VIS_HMMA_RC4 5
    S_HMMA_884_F32_RC   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro VIS_HMMA_RR4 5
    S_HMMA_884_F32_RR   0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RR   3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; ============================================================================
; KERNEL 1: k_vit_resize_patchify_sm70
;   True Pillow-exact variable-support (support = 2*max(1, scale)) 2-pass
;   separable H-then-V antialiased bicubic resize (border-renormalized,
;   intermediate [0,255] uint8 clamp+round) + [0.5,0.5,0.5] norm + patchify.
;
;   Grid: (W_m, H_m, 4)   Block: (256, 1, 1)   SMEM: 0 B
;   cbuf0 ABI:
;     0x160 u64 out_va        [N_p, 3, 16, 16] FP16
;     0x168 u64 img_va        [H_in, W_in, 3] u8 RGB24
;     0x170 u32 H_in
;     0x174 u32 W_in
;     0x178 u32 stride_bytes  (W_in * 3)
;     0x17c u32 H_m           (H_out / 32)
;     0x180 u32 W_m           (W_out / 32)
;     0x184 f32 scale_y       ((float)H_in / (float)H_out)
;     0x188 f32 scale_x       ((float)W_in / (float)W_out)
;     0x18c u32 flags         (bit0: skip u8 intermediate quant; bit1: raster order)
; ============================================================================
VIS_PAD_256
k_vit_resize_patchify_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 2)

    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P0, R4, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R5, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P2, R1, R8, CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P3, R2, R7, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P4, R3, 4,  CTRL_WAIT_YLD(8, 12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P4, CTRL_ALU(4)

    S_SHF_R_U32_I       R9,  R3, 1, CTRL_ALU(1)
    S_LOP3_I            R10, R3, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R2, 2, R9,  CTRL_ALU(1)
    S_IMAD_I            R12, R1, 2, R10, CTRL_ALU(6)

    S_IMAD_R            R13, R2, R8, R1, CTRL_ALU(6)
    S_IMAD_I            R13, R13, 4, R3, CTRL_ALU(1)
    S_SHL_I             R14, R8, 1, CTRL_ALU(6)
    S_IMAD_R            R14, R11, R14, R12, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_LOP3_I            R16, R15, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R16, 0, CTRL_YLD(12)
    S_SEL_R             R13, R14, R13, P0, CTRL_ALU(6)

    ; dst_y = R11, dst_x = R12
    S_SHF_R_U32_I       R14, R0, 4, CTRL_WAIT(1, 1)
    S_LOP3_I            R16, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R11, 16, R14, CTRL_ALU(1)
    S_IMAD_I            R12, R12, 16, R16, CTRL_ALU(6)

    ; center_y = (dst_y + 0.5) * scale_y -> R17, center_x = (dst_x + 0.5) * scale_x -> R18
    S_I2F_S32           R17, R11, CTRL_ALU(6)
    S_I2F_S32           R18, R12, CTRL_ALU(6)
    S_FADD_I            R17, R17, VIS_F32_HALF, CTRL_ALU(1)
    S_FADD_I            R18, R18, VIS_F32_HALF, CTRL_ALU(6)
    S_MOV_C0            R19, 0x184, CTRL_ALU(1)
    S_MOV_C0            R20, 0x188, CTRL_ALU(6)
    S_FMUL_R            R17, R17, R19, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R20, CTRL_ALU(6)

    ; filter_scale_y = max(1.0, scale_y) -> R24; support_y = 2*R24 -> R25; inv_fs_y -> R26
    ; filter_scale_x = max(1.0, scale_x) -> R27; support_x = 2*R27 -> R28; inv_fs_x -> R29
    S_MOV_I             R21, VIS_F32_ONE, CTRL_ALU(6)
    S_FMAX_R            R24, R19, R21, CTRL_ALU(1)
    S_FMAX_R            R27, R20, R21, CTRL_ALU(6)
    S_FMUL_I            R25, R24, VIS_F32_TWO, CTRL_ALU(1)
    S_FMUL_I            R28, R27, VIS_F32_TWO, CTRL_ALU(6)
    VIS_RCP_NR          R26, R24, R21
    VIS_RCP_NR          R29, R27, R21

    ; Pillow exact tap bounds:
    ;   ymin = clamp(trunc(center_y - support_y + 0.5), 0, H_in - 1) -> R30
    ;   ymax = clamp(trunc(center_y + support_y + 0.5), ymin + 1, H_in) -> R31
    ;   xmin = clamp(trunc(center_x - support_x + 0.5), 0, W_in - 1) -> R32
    ;   xmax = clamp(trunc(center_x + support_x + 0.5), xmin + 1, W_in) -> R33
    S_FSUB_R            R19, R17, R25, CTRL_ALU(1)
    S_FADD_R            R20, R17, R25, CTRL_ALU(1)
    S_FSUB_R            R21, R18, R28, CTRL_ALU(1)
    S_FADD_R            R22, R18, R28, CTRL_ALU(6)
    S_FADD_I            R19, R19, VIS_F32_HALF, CTRL_ALU(1)
    S_FADD_I            R20, R20, VIS_F32_HALF, CTRL_ALU(1)
    S_FADD_I            R21, R21, VIS_F32_HALF, CTRL_ALU(1)
    S_FADD_I            R22, R22, VIS_F32_HALF, CTRL_ALU(6)
    VIS_F2I_S32_TRUNC        R30, R19, CTRL_WR(0, 1)
    VIS_F2I_S32_TRUNC        R31, R20, CTRL_WR(1, 1)
    VIS_F2I_S32_TRUNC        R32, R21, CTRL_WR(2, 1)
    VIS_F2I_S32_TRUNC        R33, R22, CTRL_WR(3, 4)

    S_IADD3_I           R24, R4, -1, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R5, -1, RZ, CTRL_WAIT(15, 6)
    S_IMAX_S32_I        R30, R30, 0, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_LT, P0, R30, R24, CTRL_YLD(12)
    S_SEL_R             R30, R30, R24, P0, CTRL_ALU(6)
    S_IADD3_I           R24, R30, 1, RZ, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_GT, P0, R31, R24, CTRL_YLD(12)
    S_SEL_R             R31, R31, R24, P0, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_LT, P0, R31, R4,  CTRL_YLD(12)
    S_SEL_R             R31, R31, R4,  P0, CTRL_ALU(6)

    S_IMAX_S32_I        R32, R32, 0, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_LT, P0, R32, R25, CTRL_YLD(12)
    S_SEL_R             R32, R32, R25, P0, CTRL_ALU(6)
    S_IADD3_I           R25, R32, 1, RZ, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_GT, P0, R33, R25, CTRL_YLD(12)
    S_SEL_R             R33, R33, R25, P0, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_LT, P0, R33, R5,  CTRL_YLD(12)
    S_SEL_R             R33, R33, R5,  P0, CTRL_ALU(6)

    ; Precompute inv_wsum_x -> R34 ONCE across [xmin, xmax)
    S_MOV_I             R35, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_R             R49, R32, CTRL_ALU(6)
.vis_rp_wxsum_lp:
    S_I2F_S32           R19, R49, CTRL_ALU(6)
    S_FADD_I            R19, R19, VIS_F32_HALF, CTRL_ALU(6)
    S_FSUB_R            R19, R19, R18, CTRL_ALU(6)
    S_FMUL_R            R19, R19, R29, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    VIS_CUBIC_W_F32     R19, R20, R21, R22
    S_FADD_R            R35, R35, R20, CTRL_ALU(1)
    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_LT, P0, R49, R33, CTRL_YLD(12)
    S_BRA               .vis_rp_wxsum_lp, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R21, VIS_F32_EPS_1E12, CTRL_ALU(6)
    S_FMAX_R            R35, R35, R21, CTRL_ALU(6)
    VIS_RCP_NR          R34, R35, R21

    S_MOV_C0            R36, 0x168, CTRL_ALU(1)
    S_MOV_C0            R37, 0x16c, CTRL_ALU(1)
    S_LOP3_I            R16, R15, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R16, 0, CTRL_ALU(1)
    S_MOV_I             R38, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R39, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R40, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R41, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_R             R51, R30, CTRL_ALU(6)

.vis_rp_dy_lp:
    S_I2F_S32           R19, R51, CTRL_ALU(6)
    S_FADD_I            R19, R19, VIS_F32_HALF, CTRL_ALU(6)
    S_FSUB_R            R19, R19, R17, CTRL_ALU(6)
    S_FMUL_R            R19, R19, R26, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    VIS_CUBIC_W_F32     R19, R43, R21, R22

    S_IMAD_WIDE_U32_R   R44, R51, R6, R36, CTRL_ALU(1)
    S_MOV_I             R46, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R47, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R48, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_R             R49, R32, CTRL_ALU(6)

.vis_rp_dx_lp:
    S_I2F_S32           R19, R49, CTRL_ALU(6)
    S_FADD_I            R19, R19, VIS_F32_HALF, CTRL_ALU(6)
    S_FSUB_R            R19, R19, R18, CTRL_ALU(6)
    S_FMUL_R            R19, R19, R29, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    VIS_CUBIC_W_F32     R19, R23, R21, R22

    S_IMAD_I            R19, R49, 3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R19, 1, R44, CTRL_ALU(6)
    S_LDG_E_U8          R20, R52, 0, CTRL_WR(0, 1)
    S_LDG_E_U8          R21, R52, 1, CTRL_WR(1, 1)
    S_LDG_E_U8          R22, R52, 2, CTRL_WR(2, 2)

    S_NOP               CTRL_WAIT(1, 1)
    S_I2F_S32           R20, R20, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(2, 1)
    S_I2F_S32           R21, R21, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(4, 1)
    S_I2F_S32           R22, R22, CTRL_ALU(6)

    S_MOV_R             R28, R23, CTRL_ALU(6)
    S_FFMA_R            R46, R23, R20, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R28, R21, R47, CTRL_ALU(1)
    S_FFMA_R            R48, R23, R22, R48, CTRL_ALU(6)

    S_IADD3_I           R49, R49, 1, RZ, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_LT, P0, R49, R33, CTRL_YLD(12)
    S_BRA               .vis_rp_dx_lp, PRED_P0, CTRL_ALU(5)

    S_FMUL_R            R46, R46, R34, CTRL_ALU(1)
    S_FMUL_R            R47, R47, R34, CTRL_ALU(1)
    S_FMUL_R            R48, R48, R34, CTRL_ALU(6)

    S_BRA               .vis_rp_h_noclamp, PRED_NP3, CTRL_ALU(5)
    S_MOV_I             R19, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R20, VIS_F32_255,  CTRL_ALU(6)
    S_FMAX_R            R46, R46, R19, CTRL_ALU(1)
    S_FMAX_R            R47, R47, R19, CTRL_ALU(1)
    S_FMAX_R            R48, R48, R19, CTRL_ALU(6)
    S_FMIN_R            R46, R46, R20, CTRL_ALU(1)
    S_FMIN_R            R47, R47, R20, CTRL_ALU(1)
    S_FMIN_R            R48, R48, R20, CTRL_ALU(6)
    S_FADD_I            R46, R46, VIS_F32_HALF, CTRL_ALU(1)
    S_FADD_I            R47, R47, VIS_F32_HALF, CTRL_ALU(1)
    S_FADD_I            R48, R48, VIS_F32_HALF, CTRL_ALU(6)
    VIS_F2I_S32_TRUNC        R46, R46, CTRL_WR(0, 1)
    VIS_F2I_S32_TRUNC        R47, R47, CTRL_WR(1, 1)
    VIS_F2I_S32_TRUNC        R48, R48, CTRL_WR(2, 4)
    S_NOP               CTRL_WAIT(1, 1)
    S_I2F_S32           R46, R46, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(2, 1)
    S_I2F_S32           R47, R47, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(4, 1)
    S_I2F_S32           R48, R48, CTRL_ALU(6)
.vis_rp_h_noclamp:
    S_MOV_R             R20, R43, CTRL_ALU(6)
    S_FFMA_R            R38, R43, R46, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R20, R47, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R43, R48, R40, CTRL_ALU(1)
    S_FADD_R            R41, R41, R20, CTRL_ALU(6)

    S_IADD3_I           R51, R51, 1, RZ, CTRL_ALU(6)
    S_ISETP_S32_R       CMP_LT, P0, R51, R31, CTRL_YLD(12)
    S_BRA               .vis_rp_dy_lp, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R21, VIS_F32_EPS_1E12, CTRL_ALU(6)
    S_FMAX_R            R41, R41, R21, CTRL_ALU(6)
    VIS_RCP_NR          R43, R41, R21
    S_FMUL_R            R38, R38, R43, CTRL_ALU(1)
    S_FMUL_R            R39, R39, R43, CTRL_ALU(1)
    S_FMUL_R            R40, R40, R43, CTRL_ALU(6)

    S_BRA               .vis_rp_v_noclamp, PRED_NP3, CTRL_ALU(5)
    S_MOV_I             R19, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R20, VIS_F32_255,  CTRL_ALU(6)
    S_FMAX_R            R38, R38, R19, CTRL_ALU(1)
    S_FMAX_R            R39, R39, R19, CTRL_ALU(1)
    S_FMAX_R            R40, R40, R19, CTRL_ALU(6)
    S_FMIN_R            R38, R38, R20, CTRL_ALU(1)
    S_FMIN_R            R39, R39, R20, CTRL_ALU(1)
    S_FMIN_R            R40, R40, R20, CTRL_ALU(6)
    S_FADD_I            R38, R38, VIS_F32_HALF, CTRL_ALU(1)
    S_FADD_I            R39, R39, VIS_F32_HALF, CTRL_ALU(1)
    S_FADD_I            R40, R40, VIS_F32_HALF, CTRL_ALU(6)
    VIS_F2I_S32_TRUNC        R38, R38, CTRL_WR(0, 1)
    VIS_F2I_S32_TRUNC        R39, R39, CTRL_WR(1, 1)
    VIS_F2I_S32_TRUNC        R40, R40, CTRL_WR(2, 4)
    S_NOP               CTRL_WAIT(1, 1)
    S_I2F_S32           R38, R38, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(2, 1)
    S_I2F_S32           R39, R39, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(4, 1)
    S_I2F_S32           R40, R40, CTRL_ALU(6)
.vis_rp_v_noclamp:

    S_MOV_I             R19, VIS_F32_NEG_ONE, CTRL_ALU(1)
    S_MOV_I             R20, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R21, VIS_F32_FP16_MAX, CTRL_ALU(6)
    S_FFMA_I            R38, R38, VIS_F32_2_DIV_255, R19, CTRL_ALU(1)
    S_FFMA_I            R39, R39, VIS_F32_2_DIV_255, R19, CTRL_ALU(1)
    S_FFMA_I            R40, R40, VIS_F32_2_DIV_255, R19, CTRL_ALU(6)
    S_FMAX_R            R38, R38, R20, CTRL_ALU(1)
    S_FMAX_R            R39, R39, R20, CTRL_ALU(1)
    S_FMAX_R            R40, R40, R20, CTRL_ALU(6)
    S_FMIN_R            R38, R38, R21, CTRL_ALU(1)
    S_FMIN_R            R39, R39, R21, CTRL_ALU(1)
    S_FMIN_R            R40, R40, R21, CTRL_ALU(6)

    S_F2F_F16_F32       R38, R38, CTRL_WR(0, 1)
    S_F2F_F16_F32       R39, R39, CTRL_WR(1, 1)
    S_F2F_F16_F32       R40, R40, CTRL_WR(2, 4)

    S_MOV_C0            R42, 0x160, CTRL_ALU(1)
    S_MOV_C0            R43, 0x164, CTRL_ALU(6)
    S_IMAD_I            R19, R13, 1536, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R0,  2,   R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R19, 1,   R42, CTRL_ALU(6)

    S_STG_E_U16         R42, 0,    R38, CTRL_RD_WAIT(4, 1, 1)
    S_STG_E_U16         R42, 512,  R39, CTRL_RD_WAIT(4, 2, 1)
    S_STG_E_U16         R42, 1024, R40, CTRL_RD_WAIT(4, 4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256

; ============================================================================
; KERNEL 2: k_vit_pos_interp_add_sm70
;   Grid: (W_m, H_m, 4)   Block: (256, 1, 1)   SMEM: 0 B
;   cbuf0: 0x160 out_f16_va(opt), 0x168 out_f32_va(opt), 0x170 patch_in_va,
;          0x178 pos_table_f32_va, 0x180 patch_bias_f32_va(opt),
;          0x188 H_m, 0x18c W_m, 0x190 D_v, 0x194 grid_side(48),
;          0x198 scale_h=47/max(H_p-1,1), 0x19c scale_w=47/max(W_p-1,1),
;          0x1a0 flags (bit0: in_f16, bit1: raster order)
; ============================================================================
k_vit_pos_interp_add_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 2)

    S_MOV_C0            R4, 0x188, CTRL_ALU(1)
    S_MOV_C0            R5, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R1, R5, CTRL_WAIT(7, 1)
    S_ISETP_U32_R       CMP_GE, P2, R2, R4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R7, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P4, R3, 4,  CTRL_WAIT_YLD(8, 12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P4, CTRL_ALU(4)

    S_SHF_R_U32_I       R8,  R3, 1, CTRL_ALU(1)
    S_LOP3_I            R9,  R3, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R10, R2, 2, R8, CTRL_ALU(1)
    S_IMAD_I            R11, R1, 2, R9, CTRL_ALU(6)

    S_IMAD_R            R12, R2, R5, R1, CTRL_ALU(6)
    S_IMAD_I            R12, R12, 4, R3, CTRL_ALU(1)
    S_SHL_I             R13, R5, 1, CTRL_ALU(6)
    S_IMAD_R            R13, R10, R13, R11, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(6)
    S_LOP3_I            R15, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R15, 0, CTRL_YLD(12)
    S_SEL_R             R12, R13, R12, P0, CTRL_ALU(6)

    S_I2F_S32           R16, R10, CTRL_ALU(6)
    S_I2F_S32           R17, R11, CTRL_ALU(6)
    S_MOV_C0            R18, 0x198, CTRL_ALU(1)
    S_MOV_C0            R19, 0x19c, CTRL_ALU(6)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R19, CTRL_ALU(6)

    S_IADD3_I           R8, R7, -1, RZ, CTRL_ALU(6)
    S_I2F_S32           R18, R8, CTRL_ALU(6)
    S_MOV_I             R19, VIS_F32_ZERO, CTRL_ALU(6)
    S_FMAX_R            R16, R16, R19, CTRL_ALU(1)
    S_FMAX_R            R17, R17, R19, CTRL_ALU(6)
    S_FMIN_R            R16, R16, R18, CTRL_ALU(1)
    S_FMIN_R            R17, R17, R18, CTRL_ALU(6)

    VIS_F2I_S32_TRUNC        R10, R16, CTRL_WR(0, 1)
    VIS_F2I_S32_TRUNC        R11, R17, CTRL_WR(1, 4)
    S_NOP               CTRL_WAIT(3, 1)
    S_I2F_S32           R18, R10, CTRL_ALU(6)
    S_I2F_S32           R19, R11, CTRL_ALU(6)
    S_FSUB_R            R16, R16, R18, CTRL_ALU(1)
    S_FSUB_R            R17, R17, R19, CTRL_ALU(6)
    S_MOV_I             R18, VIS_F32_ONE, CTRL_ALU(6)
    S_FSUB_R            R19, R18, R16, CTRL_ALU(1)
    S_FSUB_R            R20, R18, R17, CTRL_ALU(6)

    S_FMUL_R            R24, R19, R20, CTRL_ALU(1)
    S_FMUL_R            R25, R19, R17, CTRL_ALU(1)
    S_FMUL_R            R26, R16, R20, CTRL_ALU(1)
    S_FMUL_R            R27, R16, R17, CTRL_ALU(6)

    S_IADD3_I           R16, R10, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R17, R11, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R16, R16, R8, CTRL_ALU(6)
    S_IMIN_U32_R        R17, R17, R8, CTRL_ALU(6)

    S_IMAD_R            R18, R10, R7, R11, CTRL_ALU(1)
    S_IMAD_R            R19, R10, R7, R17, CTRL_ALU(1)
    S_IMAD_R            R20, R16, R7, R11, CTRL_ALU(1)
    S_IMAD_R            R21, R16, R7, R17, CTRL_ALU(6)
    S_IMAD_R            R18, R18, R6, RZ, CTRL_ALU(1)
    S_IMAD_R            R19, R19, R6, RZ, CTRL_ALU(1)
    S_IMAD_R            R20, R20, R6, RZ, CTRL_ALU(1)
    S_IMAD_R            R21, R21, R6, RZ, CTRL_ALU(6)

    S_MOV_C0            R28, 0x178, CTRL_ALU(1)
    S_MOV_C0            R29, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R19, 4, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R20, 4, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R21, 4, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R18, 4, R28, CTRL_ALU(6)

    S_LOP3_I            R15, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R15, 0, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)
    S_MOV_C0            R17, 0x184, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R16, 0, CTRL_ALU(1)
    S_MOV_C0            R16, 0x168, CTRL_ALU(1)
    S_MOV_C0            R17, 0x16c, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R16, 0, CTRL_ALU(1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)
    S_MOV_C0            R17, 0x164, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R16, 0, CTRL_ALU(1)

    S_IMAD_R            R12, R12, R6, RZ, CTRL_ALU(1)
    S_SHL_I             R13, R0, 1, CTRL_WAIT(1, 6)

.vis_pi_lp:
    S_ISETP_U32_R       CMP_GE, P0, R13, R6, CTRL_YLD(12)
    S_BRA               .vis_pi_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R44, R13, 4, R28, CTRL_ALU(6)
    S_LDG_E_64          R36, R44, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R44, R13, 4, R30, CTRL_ALU(6)
    S_LDG_E_64          R38, R44, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R44, R13, 4, R32, CTRL_ALU(6)
    S_LDG_E_64          R40, R44, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R44, R13, 4, R34, CTRL_ALU(6)
    S_LDG_E_64          R42, R44, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)

    S_FMUL_R            R16, R24, R36, CTRL_ALU(1)
    S_FMUL_R            R17, R24, R37, CTRL_ALU(1)
    S_FMUL_R            R18, R25, R38, CTRL_ALU(1)
    S_FMUL_R            R19, R25, R39, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R17, R17, R19, CTRL_ALU(6)
    S_FMUL_R            R18, R26, R40, CTRL_ALU(1)
    S_FMUL_R            R19, R26, R41, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R17, R17, R19, CTRL_ALU(6)
    S_FMUL_R            R18, R27, R42, CTRL_ALU(1)
    S_FMUL_R            R19, R27, R43, CTRL_ALU(6)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R17, R17, R19, CTRL_ALU(6)

    S_MOV_I             R36, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R37, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_C0            R44, 0x180, CTRL_ALU(1)
    S_MOV_C0            R45, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R13, 4, R44, CTRL_ALU(6)
    S_LDG_E_64          R36, R44, 0, CTRL_WR(0, 2), PRED_P2
    S_FADD_R            R16, R16, R36, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R37, CTRL_ALU(6)

    S_IADD3_R           R20, R12, R13, RZ, CTRL_ALU(1)
    S_MOV_C0            R44, 0x170, CTRL_ALU(1)
    S_MOV_C0            R45, 0x174, CTRL_ALU(6)
    S_BRA               .vis_pi_in16, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R44, R20, 4, R44, CTRL_ALU(6)
    S_LDG_E_64          R36, R44, 0, CTRL_WR(0, 2)
    S_FADD_R            R16, R16, R36, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R37, CTRL_ALU(6)
    S_BRA               .vis_pi_store, PRED_PT, CTRL_ALU(5)

.vis_pi_in16:
    S_IMAD_WIDE_U32_I   R44, R20, 2, R44, CTRL_ALU(6)
    S_LDG_E             R38, R44, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R36, R38, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R37, R38, CTRL_ALU(9)
    S_FADD_R            R16, R16, R36, CTRL_ALU(1)
    S_FADD_R            R17, R17, R37, CTRL_ALU(6)

.vis_pi_store:
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)
    S_MOV_C0            R45, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R20, 4, R44, CTRL_ALU(6)
    S_STG_E_64          R44, 0, R16, CTRL_RD(4, 2), PRED_P3
    S_NOP               CTRL_WAIT(16, 1)

    S_MOV_I             R38, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R39, VIS_F32_FP16_MAX, CTRL_ALU(6)
    VIS_CLAMP_PACK_F16  R36, R16, R17, R40, R41, R38, R39
    S_MOV_C0            R44, 0x160, CTRL_ALU(1)
    S_MOV_C0            R45, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R20, 2, R44, CTRL_ALU(6)
    S_STG_E             R44, 0, R36, CTRL_RD(4, 2), PRED_P4
    S_NOP               CTRL_WAIT(16, 1)

    S_IADD3_I           R13, R13, 512, RZ, CTRL_ALU(6)
    S_BRA               .vis_pi_lp, PRED_PT, CTRL_ALU(5)

.vis_pi_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256

; ============================================================================
; KERNEL 3: k_vit_layernorm_f16_sm70
;   Grid: (N_p, 1, 1)   Block: (256, 1, 1)   SMEM: 64 B
;   cbuf0: 0x160 out_f16_va, 0x168 x_va, 0x170 ln_w_f32_va, 0x178 ln_b_f32_va,
;          0x180 proj_va(fused), 0x188 proj_bias_f32_va(opt), 0x190 res_out_f32_va(opt),
;          0x198 N_p, 0x19c D_v(<=1536), 0x1a0 eps_f32(0->1e-6),
;          0x1a4 flags (bit0: fused add_bias_res, bit1: x_f16, bit2: proj_f16)
; ============================================================================
k_vit_layernorm_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 2)

    S_MOV_C0            R3, 0x198, CTRL_ALU(1)
    S_MOV_C0            R4, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1a4, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R3, CTRL_WAIT(7, 1)
    S_ISETP_U32_I       CMP_EQ, P1, R4, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P2, R4, 1536, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_SHF_R_U32_I       R6, R0, 5, CTRL_WAIT(1, 1)
    S_IMAD_R            R7, R1, R4, RZ, CTRL_ALU(6)

    S_LOP3_I            R8, R5, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9, R5, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R5, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R8,  0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R9,  0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R10, 0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R8, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R8, 0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x190, CTRL_ALU(1)
    S_MOV_C0            R9, 0x194, CTRL_ALU(6)
    S_LOP3_R            R8, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R8, 0, CTRL_ALU(1)

    %assign _ci 20
    %rep 6
        S_MOV_I         _ci, VIS_F32_ZERO, CTRL_ALU(1)
        %assign _ci (_ci + 1)
    %endrep
    S_MOV_I             R26, VIS_F32_ZERO, CTRL_ALU(6)

    %assign _kp 0
    %rep 3
        %assign _ra (20 + _kp*2)
        %assign _rb (21 + _kp*2)
        S_SHL_I         R11, R0, 1, CTRL_ALU(6)
        %if _kp > 0
            S_IADD3_I   R11, R11, (_kp * 512), RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R   CMP_GE, P0, R11, R4, CTRL_YLD(12)
        S_BRA           .vis_ln_p1_skip_%[_kp], PRED_P0, CTRL_ALU(5)

        S_IADD3_R       R12, R7, R11, RZ, CTRL_ALU(1)
        S_MOV_C0        R30, 0x168, CTRL_ALU(1)
        S_MOV_C0        R31, 0x16c, CTRL_ALU(6)
        S_BRA           .vis_ln_x16_%[_kp], PRED_P2, CTRL_ALU(5)
        S_IMAD_WIDE_U32_I R30, R12, 4, R30, CTRL_ALU(6)
        S_LDG_E_64      _ra, R30, 0, CTRL_WR(0, 2)
        S_NOP           CTRL_WAIT(1, 1)
        S_BRA           .vis_ln_chk_fus_%[_kp], PRED_PT, CTRL_ALU(5)
.vis_ln_x16_%[_kp]:
        S_IMAD_WIDE_U32_I R30, R12, 2, R30, CTRL_ALU(6)
        S_LDG_E         R28, R30, 0, CTRL_WR(0, 2)
        S_F16_TO_F32_H0 _ra, R28, CTRL_WAIT(1, 1)
        S_F16_TO_F32_H1 _rb, R28, CTRL_ALU(9)
.vis_ln_chk_fus_%[_kp]:
        S_BRA           .vis_ln_acc_%[_kp], PRED_NP1, CTRL_ALU(5)
        S_MOV_C0        R30, 0x180, CTRL_ALU(1)
        S_MOV_C0        R31, 0x184, CTRL_ALU(6)
        S_BRA           .vis_ln_p16_%[_kp], PRED_P3, CTRL_ALU(5)
        S_IMAD_WIDE_U32_I R30, R12, 4, R30, CTRL_ALU(6)
        S_LDG_E_64      R32, R30, 0, CTRL_WR(0, 2)
        S_FADD_R        _ra, _ra, R32, CTRL_WAIT(1, 1)
        S_FADD_R        _rb, _rb, R33, CTRL_ALU(6)
        S_BRA           .vis_ln_pb_%[_kp], PRED_PT, CTRL_ALU(5)
.vis_ln_p16_%[_kp]:
        S_IMAD_WIDE_U32_I R30, R12, 2, R30, CTRL_ALU(6)
        S_LDG_E         R28, R30, 0, CTRL_WR(0, 2)
        S_F16_TO_F32_H0 R32, R28, CTRL_WAIT(1, 1)
        S_F16_TO_F32_H1 R33, R28, CTRL_ALU(9)
        S_FADD_R        _ra, _ra, R32, CTRL_ALU(1)
        S_FADD_R        _rb, _rb, R33, CTRL_ALU(6)
.vis_ln_pb_%[_kp]:
        S_MOV_I         R32, VIS_F32_ZERO, CTRL_ALU(1)
        S_MOV_I         R33, VIS_F32_ZERO, CTRL_ALU(1)
        S_MOV_C0        R30, 0x188, CTRL_ALU(1)
        S_MOV_C0        R31, 0x18c, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R30, R11, 4, R30, CTRL_ALU(6)
        S_LDG_E_64      R32, R30, 0, CTRL_WR(0, 2), PRED_P4
        S_FADD_R        _ra, _ra, R32, CTRL_WAIT(1, 1)
        S_FADD_R        _rb, _rb, R33, CTRL_ALU(6)
        S_MOV_C0        R30, 0x190, CTRL_ALU(1)
        S_MOV_C0        R31, 0x194, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R30, R12, 4, R30, CTRL_ALU(6)
        S_STG_E_64      R30, 0, _ra, CTRL_RD(4, 2), PRED_P5
        S_NOP           CTRL_WAIT(16, 1)
.vis_ln_acc_%[_kp]:
        S_FADD_R        R26, R26, _ra, CTRL_ALU(6)
        S_FADD_R        R26, R26, _rb, CTRL_ALU(6)
.vis_ln_p1_skip_%[_kp]:
        %assign _kp (_kp + 1)
    %endrep

    VIS_WARP_SUM_F32    R26, R27
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_WAIT(4, 1)
    S_SHL_I             R28, R6, 2, CTRL_YLD(12)
    S_STS               R28, 0x00, R26, CTRL_RD(4, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    S_ISETP_U32_I       CMP_LT, P0, R2, 8, CTRL_ALU(1)
    S_SHL_I             R28, R2, 2, CTRL_ALU(1)
    S_MOV_I             R26, VIS_F32_ZERO, CTRL_YLD(12)
    S_LDS               R26, R28, 0x00, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    VIS_WARP_SUM_F32    R26, R27

    S_I2F_S32           R28, R4, CTRL_ALU(6)
    VIS_RCP_NR          R29, R28, R30
    S_FMUL_R            R26, R26, R29, CTRL_ALU(6)

    S_MOV_I             R27, VIS_F32_ZERO, CTRL_ALU(6)
    %assign _kp 0
    %rep 3
        %assign _ra (20 + _kp*2)
        %assign _rb (21 + _kp*2)
        S_SHL_I         R11, R0, 1, CTRL_ALU(6)
        %if _kp > 0
            S_IADD3_I   R11, R11, (_kp * 512), RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R   CMP_GE, P0, R11, R4, CTRL_YLD(12)
        S_BRA           .vis_ln_p2_skip_%[_kp], PRED_P0, CTRL_ALU(5)
        S_FSUB_R        _ra, _ra, R26, CTRL_ALU(1)
        S_FSUB_R        _rb, _rb, R26, CTRL_ALU(6)
        S_FFMA_R        R27, _ra, _ra, R27, CTRL_ALU(6)
        S_FMUL_R        R28, _rb, _rb, CTRL_ALU(6)
        S_FADD_R        R27, R27, R28, CTRL_ALU(6)
.vis_ln_p2_skip_%[_kp]:
        %assign _kp (_kp + 1)
    %endrep

    VIS_WARP_SUM_F32    R27, R28
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_ALU(1)
    S_SHL_I             R28, R6, 2, CTRL_YLD(12)
    S_STS               R28, 0x20, R27, CTRL_RD(4, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    S_ISETP_U32_I       CMP_LT, P0, R2, 8, CTRL_ALU(1)
    S_SHL_I             R28, R2, 2, CTRL_ALU(1)
    S_MOV_I             R27, VIS_F32_ZERO, CTRL_YLD(12)
    S_LDS               R27, R28, 0x20, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    VIS_WARP_SUM_F32    R27, R28

    S_FMUL_R            R27, R27, R29, CTRL_ALU(1)
    S_MOV_C0            R28, 0x1a0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R28, 0, CTRL_ALU(1)
    S_MOV_I             R30, VIS_F32_EPS_1E6, CTRL_YLD(12)
    S_FSEL_R            R28, R30, R28, P0, CTRL_ALU(6)
    S_FADD_R            R27, R27, R28, CTRL_ALU(6)
    VIS_RSQRT_NR        R26, R27, R28, R30

    S_MOV_I             R38, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R39, VIS_F32_FP16_MAX, CTRL_ALU(6)
    %assign _kp 0
    %rep 3
        %assign _ra (20 + _kp*2)
        %assign _rb (21 + _kp*2)
        S_SHL_I         R11, R0, 1, CTRL_ALU(6)
        %if _kp > 0
            S_IADD3_I   R11, R11, (_kp * 512), RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R   CMP_GE, P0, R11, R4, CTRL_YLD(12)
        S_BRA           .vis_ln_p3_skip_%[_kp], PRED_P0, CTRL_ALU(5)

        S_MOV_C0        R30, 0x170, CTRL_ALU(1)
        S_MOV_C0        R31, 0x174, CTRL_ALU(1)
        S_MOV_C0        R32, 0x178, CTRL_ALU(1)
        S_MOV_C0        R33, 0x17c, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R30, R11, 4, R30, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R32, R11, 4, R32, CTRL_ALU(6)
        S_LDG_E_64      R34, R30, 0, CTRL_WR(0, 1)
        S_LDG_E_64      R36, R32, 0, CTRL_WR(1, 2)

        S_FMUL_R        _ra, _ra, R26, CTRL_ALU(1)
        S_FMUL_R        _rb, _rb, R26, CTRL_ALU(6)
        S_FMUL_R        _ra, _ra, R34, CTRL_WAIT(1, 1)
        S_FMUL_R        _rb, _rb, R35, CTRL_ALU(6)
        S_FADD_R        _ra, _ra, R36, CTRL_WAIT(2, 1)
        S_FADD_R        _rb, _rb, R37, CTRL_ALU(6)

        VIS_CLAMP_PACK_F16 R28, _ra, _rb, R40, R41, R38, R39
        S_IADD3_R       R12, R7, R11, RZ, CTRL_ALU(1)
        S_MOV_C0        R30, 0x160, CTRL_ALU(1)
        S_MOV_C0        R31, 0x164, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R30, R12, 2, R30, CTRL_ALU(6)
        S_STG_E         R30, 0, R28, CTRL_RD(4, 2)
        S_NOP           CTRL_WAIT(16, 1)
.vis_ln_p3_skip_%[_kp]:
        %assign _kp (_kp + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256

; ============================================================================
; KERNEL 4: k_vit_rope2d_qkv_sm70
;   Grid: (N_p, H, 1)   Block: (64, 1, 1)   SMEM: 0 B
;   cbuf0: 0x160 q_out_va, 0x168 k_out_va, 0x170 v_out_va ([H,N_p,80] FP16),
;          0x178 qkv_in_va, 0x180 qkv_bias_f32_va(opt), 0x188 cos1d_f32_va,
;          0x190 sin1d_f32_va, 0x198 pos_hw_u32_va ([N_p,2]),
;          0x1a0 N_p, 0x1a4 H(16), 0x1a8 qkv_stride_elems(3584), 0x1ac flags(bit0: in_f16)
; ============================================================================
k_vit_rope2d_qkv_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 2)

    S_MOV_C0            R3, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R4, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1a8, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R1, R3, CTRL_WAIT(6, 1)
    S_ISETP_U32_R       CMP_GE, P1, R2, R4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P2, R0, 40, CTRL_WAIT_YLD(1, 12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_R            R6, R2, R3, R1, CTRL_ALU(6)
    S_IMAD_I            R6, R6, 80, RZ, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GE, P0, R0, 36, CTRL_YLD(12)
    S_BRA               .vis_r2d_pad, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R7, R4, 72, RZ, CTRL_ALU(1)
    S_IMAD_I            R8, R2, 72, R0, CTRL_ALU(6)
    S_IADD3_R           R9,  R8, R7, RZ, CTRL_ALU(4)
    S_IADD3_R           R10, R9, R7, RZ, CTRL_ALU(6)
    S_IMAD_R            R11, R1, R5, RZ, CTRL_ALU(6)

    S_MOV_C0            R12, 0x1ac, CTRL_ALU(6)
    S_LOP3_I            R12, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R12, 0, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R12, 0, CTRL_ALU(1)

    S_MOV_C0            R30, 0x198, CTRL_ALU(1)
    S_MOV_C0            R31, 0x19c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R1, 8, R30, CTRL_ALU(6)
    S_LDG_E_64          R14, R30, 0, CTRL_WR(3, 1)

    S_MOV_C0            R32, 0x178, CTRL_ALU(1)
    S_MOV_C0            R33, 0x17c, CTRL_ALU(6)
    S_IADD3_R           R22, R11, R8,  RZ, CTRL_ALU(1)
    S_IADD3_R           R23, R11, R9,  RZ, CTRL_ALU(1)
    S_IADD3_R           R24, R11, R10, RZ, CTRL_ALU(6)
    S_BRA               .vis_r2d_in16, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R34, R22, 4, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R23, 4, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R24, 4, R32, CTRL_ALU(6)
    S_LDG_E             R16, R34, 0,   CTRL_WR(0, 1)
    S_LDG_E             R17, R34, 144, CTRL_WR(0, 1)
    S_LDG_E             R18, R36, 0,   CTRL_WR(1, 1)
    S_LDG_E             R19, R36, 144, CTRL_WR(1, 1)
    S_LDG_E             R20, R38, 0,   CTRL_WR(2, 1)
    S_LDG_E             R21, R38, 144, CTRL_WR(2, 2)
    S_NOP               CTRL_WAIT(7, 1)
    S_BRA               .vis_r2d_bias, PRED_PT, CTRL_ALU(5)

.vis_r2d_in16:
    S_IMAD_WIDE_U32_I   R34, R22, 2, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R23, 2, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R24, 2, R32, CTRL_ALU(6)
    S_LDG_E_U16         R16, R34, 0,  CTRL_WR(0, 1)
    S_LDG_E_U16         R17, R34, 72, CTRL_WR(0, 1)
    S_LDG_E_U16         R18, R36, 0,  CTRL_WR(1, 1)
    S_LDG_E_U16         R19, R36, 72, CTRL_WR(1, 1)
    S_LDG_E_U16         R20, R38, 0,  CTRL_WR(2, 1)
    S_LDG_E_U16         R21, R38, 72, CTRL_WR(2, 2)
    S_F16_TO_F32_H0     R16, R16, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R17, R17, CTRL_ALU(1)
    S_F16_TO_F32_H0     R18, R18, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H0     R19, R19, CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R20, CTRL_WAIT(4, 1)
    S_F16_TO_F32_H0     R21, R21, CTRL_ALU(9)

.vis_r2d_bias:
    S_BRA               .vis_r2d_rope, PRED_NP2, CTRL_ALU(5)
    S_MOV_C0            R32, 0x180, CTRL_ALU(1)
    S_MOV_C0            R33, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R8,  4, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R9,  4, R32, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R10, 4, R32, CTRL_ALU(6)
    S_LDG_E             R22, R34, 0,   CTRL_WR(0, 1)
    S_LDG_E             R23, R34, 144, CTRL_WR(0, 1)
    S_LDG_E             R24, R36, 0,   CTRL_WR(1, 1)
    S_LDG_E             R25, R36, 144, CTRL_WR(1, 1)
    S_LDG_E             R26, R38, 0,   CTRL_WR(2, 1)
    S_LDG_E             R27, R38, 144, CTRL_WR(2, 2)
    S_FADD_R            R16, R16, R22, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R23, CTRL_ALU(1)
    S_FADD_R            R18, R18, R24, CTRL_WAIT(2, 1)
    S_FADD_R            R19, R19, R25, CTRL_ALU(1)
    S_FADD_R            R20, R20, R26, CTRL_WAIT(4, 1)
    S_FADD_R            R21, R21, R27, CTRL_ALU(6)

.vis_r2d_rope:
    S_ISETP_U32_I       CMP_LT, P0, R0, 18, CTRL_WAIT(8, 1)
    S_IADD3_I           R22, R0, -18, RZ, CTRL_YLD(12)
    S_SEL_R             R23, R14, R15, P0, CTRL_ALU(1)
    S_SEL_R             R22, R0,  R22, P0, CTRL_ALU(6)
    S_IMAD_I            R23, R23, 18, R22, CTRL_ALU(6)

    S_MOV_C0            R34, 0x188, CTRL_ALU(1)
    S_MOV_C0            R35, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R36, 0x190, CTRL_ALU(1)
    S_MOV_C0            R37, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R23, 4, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R23, 4, R36, CTRL_ALU(6)
    S_LDG_E             R24, R34, 0, CTRL_WR(0, 1)
    S_LDG_E             R25, R36, 0, CTRL_WR(1, 2)

    S_FMUL_R            R26, R16, R24, CTRL_WAIT(1, 1)
    S_FMUL_R            R27, R16, R25, CTRL_WAIT(2, 1)
    S_FMUL_R            R28, R18, R24, CTRL_ALU(1)
    S_FMUL_R            R29, R18, R25, CTRL_ALU(6)
    S_FFMA_NEGA_R       R16, R17, R25, R26, CTRL_ALU(1)
    S_FFMA_R            R17, R17, R24, R27, CTRL_ALU(1)
    S_FFMA_NEGA_R       R18, R19, R25, R28, CTRL_ALU(1)
    S_FFMA_R            R19, R19, R24, R29, CTRL_ALU(6)

    S_MOV_I             R26, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R27, VIS_F32_FP16_MAX, CTRL_ALU(6)
    %assign _fi 16
    %rep 6
        S_FMAX_R        _fi, _fi, R26, CTRL_ALU(1)
        %assign _fi (_fi + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _fi 16
    %rep 6
        S_FMIN_R        _fi, _fi, R27, CTRL_ALU(1)
        %assign _fi (_fi + 1)
    %endrep
    S_NOP               CTRL_ALU(5)

    S_F2F_F16_F32       R16, R16, CTRL_WR(0, 1)
    S_F2F_F16_F32       R17, R17, CTRL_WR(1, 1)
    S_F2F_F16_F32       R18, R18, CTRL_WR(2, 1)
    S_F2F_F16_F32       R19, R19, CTRL_WR(3, 4)

    S_IADD3_R           R8, R6, R0, RZ, CTRL_ALU(1)
    S_MOV_C0            R34, 0x160, CTRL_ALU(1)
    S_MOV_C0            R35, 0x164, CTRL_ALU(1)
    S_MOV_C0            R36, 0x168, CTRL_ALU(1)
    S_MOV_C0            R37, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x170, CTRL_ALU(1)
    S_MOV_C0            R39, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R8, 2, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R8, 2, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R8, 2, R38, CTRL_ALU(6)

    S_STG_E_U16         R34, 0,  R16, CTRL_RD_WAIT(4, 1, 1)
    S_STG_E_U16         R34, 72, R17, CTRL_RD_WAIT(4, 2, 1)
    S_STG_E_U16         R36, 0,  R18, CTRL_RD_WAIT(4, 4, 1)
    S_STG_E_U16         R36, 72, R19, CTRL_RD_WAIT(4, 8, 2)

    S_F2F_F16_F32       R20, R20, CTRL_WR(0, 1)
    S_F2F_F16_F32       R21, R21, CTRL_WR(1, 4)
    S_STG_E_U16         R38, 0,  R20, CTRL_RD_WAIT(4, 1, 1)
    S_STG_E_U16         R38, 72, R21, CTRL_RD_WAIT(4, 2, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.vis_r2d_pad:
    S_IADD3_I           R8, R0, -36, RZ, CTRL_ALU(6)
    S_SHL_I             R8, R8, 1, CTRL_ALU(6)
    S_IADD3_I           R8, R8, 72, RZ, CTRL_ALU(6)
    S_IADD3_R           R8, R6, R8, RZ, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_C0            R34, 0x160, CTRL_ALU(1)
    S_MOV_C0            R35, 0x164, CTRL_ALU(1)
    S_MOV_C0            R36, 0x168, CTRL_ALU(1)
    S_MOV_C0            R37, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x170, CTRL_ALU(1)
    S_MOV_C0            R39, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R8, 2, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R8, 2, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R8, 2, R38, CTRL_ALU(6)
    S_STG_E             R34, 0, R16, CTRL_RD(4, 1)
    S_STG_E             R36, 0, R16, CTRL_RD(4, 1)
    S_STG_E             R38, 0, R16, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256

; ============================================================================
; KERNEL 5: k_vit_fa2_d72_varlen_sm70
;   Grid: (total_q_ctas, H, 1)   Block: (256, 1, 1)   SMEM: 28 KiB (0x7000, 2 CTAs/SM in 0x11)
;   cbuf0: 0x160 out_f16_va ([N_p,H*72]), 0x168 q_va, 0x170 k_va, 0x178 v_va ([H,N_p,80] FP16),
;          0x180 cu_seqlens_va(opt), 0x188 cta_map_va(opt), 0x190 N_p, 0x194 H,
;          0x198 total_q_ctas, 0x19c scale_f32(0->1/sqrt(72))
; ============================================================================
%macro VIS_FA2_SOFTMAX_ROW64 11
    S_FMAX_R            R0, %1, %2, CTRL_ALU(1)
    S_FMAX_R            R1, %3, %4, CTRL_ALU(1)
    S_FMAX_R            R2, %5, %6, CTRL_ALU(1)
    S_FMAX_R            R3, %7, %8, CTRL_ALU(6)
    S_FMAX_R            R0, R0, R1, CTRL_ALU(1)
    S_FMAX_R            R2, R2, R3, CTRL_ALU(6)
    S_FMAX_R            R0, R0, R2, CTRL_ALU(6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         R1, R0, 4, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         R1, R0, 8, CTRL_WR(0, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(1, 6)
    S_FMAX_R            R0, R0, %9, CTRL_ALU(6)

    S_FSUB_R            R2, %9, R0, CTRL_ALU(1)
    S_FSUB_R            %1, %1, R0, CTRL_ALU(1)
    S_FSUB_R            %2, %2, R0, CTRL_ALU(1)
    S_FSUB_R            %3, %3, R0, CTRL_ALU(1)
    S_FSUB_R            %4, %4, R0, CTRL_ALU(1)
    S_FSUB_R            %5, %5, R0, CTRL_ALU(1)
    S_FSUB_R            %6, %6, R0, CTRL_ALU(1)
    S_FSUB_R            %7, %7, R0, CTRL_ALU(1)
    S_FSUB_R            %8, %8, R0, CTRL_ALU(4)

    S_MOV_I             R3, VIS_F32_NEG_150, CTRL_ALU(1)
    S_FMUL_I            R2, R2, VIS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %1, %1, VIS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %2, %2, VIS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %3, %3, VIS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %4, %4, VIS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %5, %5, VIS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %6, %6, VIS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %7, %7, VIS_F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            %8, %8, VIS_F32_LOG2E, CTRL_ALU(4)

    S_FMAX_R            R2, R2, R3, CTRL_ALU(1)
    S_FMAX_R            %1, %1, R3, CTRL_ALU(1)
    S_FMAX_R            %2, %2, R3, CTRL_ALU(1)
    S_FMAX_R            %3, %3, R3, CTRL_ALU(1)
    S_FMAX_R            %4, %4, R3, CTRL_ALU(1)
    S_FMAX_R            %5, %5, R3, CTRL_ALU(1)
    S_FMAX_R            %6, %6, R3, CTRL_ALU(1)
    S_FMAX_R            %7, %7, R3, CTRL_ALU(1)
    S_FMAX_R            %8, %8, R3, CTRL_ALU(6)

    S_MUFU              MUFU_EX2, R2, R2, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, %1, %1, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, %2, %2, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, %3, %3, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, %4, %4, CTRL_WR(4, 2)

    S_MOV_R             %9, R0, CTRL_WAIT(1, 1)
    S_FMUL_R            %10, %10, R2, CTRL_ALU(1)
    %assign _db 0
    %rep 3
        %assign _ob (56 + _db*8 + (%11))
        S_FMUL_R        (_ob+0), (_ob+0), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+1), (_ob+1), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+4), (_ob+4), R2, CTRL_ALU(1)
        S_FMUL_R        (_ob+5), (_ob+5), R2, CTRL_ALU(1)
        %assign _db (_db + 1)
    %endrep

    S_FADD_R            R4, %1, %2, CTRL_WAIT(6, 1)
    S_FADD_R            R5, %3, %4, CTRL_WAIT(24, 6)
    S_FADD_R            R4, R4, R5, CTRL_ALU(1)

    S_MUFU              MUFU_EX2, %5, %5, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, %6, %6, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, %7, %7, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, %8, %8, CTRL_WR(4, 2)
    S_FADD_R            R5, %5, %6, CTRL_WAIT(6, 1)
    S_FADD_R            R6, %7, %8, CTRL_WAIT(24, 6)
    S_FADD_R            R5, R5, R6, CTRL_ALU(6)
    S_FADD_R            R4, R4, R5, CTRL_ALU(6)

    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         R5, R4, 4, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_WARPSYNC_ALL      CTRL_ALU(1)
    S_SHFL_BFLY         R5, R4, 8, CTRL_WR(0, 2)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(1, 6)
    S_FADD_R            %10, %10, R4, CTRL_ALU(6)
%endmacro

k_vit_fa2_d72_varlen_sm70:
    S_S2R               R31, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,  SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R32, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R29, SR_LANEID,  CTRL_WR(3, 2)

    S_MOV_C0            R33, 0x190, CTRL_ALU(1)
    S_MOV_C0            R2,  0x194, CTRL_ALU(1)
    S_MOV_C0            R3,  0x198, CTRL_ALU(1)
    S_MOV_C0            R93, 0x19c, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R1,  R3, CTRL_WAIT(6, 1)
    S_ISETP_U32_R       CMP_GE, P1, R32, R2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R33, 0,  CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P0, R93, 0, CTRL_ALU(1)
    S_MOV_I             R4, VIS_F32_INV_SQRT72, CTRL_YLD(12)
    S_FSEL_R            R93, R4, R93, P0, CTRL_ALU(1)

    S_SHF_R_U32_I       R30, R31, 5, CTRL_WAIT(9, 1)

    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(6)
    S_LOP3_R            R8, R6, R7, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(12)
    S_MOV_I             R4, 0,  CTRL_ALU(1)
    S_MOV_R             R5, R1, CTRL_ALU(6)
    S_BRA               .vis_fa_nomap, PRED_NP0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)
    S_LDG_E             R8, R6, 0, CTRL_WR(0, 2)
    S_LOP3_I            R4, R8, 0xffff, LOP3_AND, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R5, R8, 16, CTRL_ALU(6)
.vis_fa_nomap:

    S_MOV_C0            R6, 0x180, CTRL_ALU(1)
    S_MOV_C0            R7, 0x184, CTRL_ALU(6)
    S_LOP3_R            R8, R6, R7, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(12)
    S_MOV_I             R24, 0,   CTRL_ALU(1)
    S_MOV_R             R27, R33, CTRL_ALU(6)
    S_BRA               .vis_fa_nocu, PRED_NP0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R4, 4, R6, CTRL_ALU(6)
    S_LDG_E             R24, R6, 0, CTRL_WR(0, 1)
    S_LDG_E             R27, R6, 4, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
.vis_fa_nocu:
    S_ISETP_U32_R       CMP_LE, P0, R27, R24, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISUB_R            R25, R27, R24, CTRL_ALU(6)

    S_SHL_I             R8, R5, 6, CTRL_ALU(6)
    S_IADD3_R           R26, R24, R8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R26, R27, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LOP3_I            R0, R29, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1, R29, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R29, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R29, 2, CTRL_ALU(6)
    S_LOP3_I            R3, R3,  3, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R4, R2,  4, R1, CTRL_ALU(6)
    S_IMAD_I            R5, R30, 8, R4, CTRL_ALU(1)
    S_IMAD_I            R6, R3,  8, R4, CTRL_ALU(6)

    S_LOP3_I            R7, R5, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8, R5, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R8, R8, 1, CTRL_ALU(6)
    S_LOP3_R            R7, R7, R8, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R7, R7, 4, CTRL_ALU(1)
    S_SHL_I             R8, R5, 7, CTRL_ALU(6)
    S_IADD3_R           R34, R8, R7, RZ, CTRL_ALU(1)
    S_SHL_I             R8, R5, 5, CTRL_ALU(6)
    S_IADD3_I           R35, R8, 0x2000, RZ, CTRL_ALU(1)

    S_LOP3_I            R7, R6, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8, R6, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R8, R8, 1, CTRL_ALU(6)
    S_LOP3_R            R7, R7, R8, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R7, R7, 4, CTRL_ALU(1)
    S_SHL_I             R8, R6, 7, CTRL_ALU(6)
    S_IADD3_I           R8, R8, 0x2800, RZ, CTRL_ALU(6)
    S_IADD3_R           R36, R8, R7, RZ, CTRL_ALU(1)

    S_SHF_R_U32_I       R7, R6, 3, CTRL_ALU(6)
    S_LOP3_I            R7, R7, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R7, R7, 4, CTRL_ALU(1)
    S_SHL_I             R8, R6, 5, CTRL_ALU(6)
    S_IADD3_I           R8, R8, 0x4800, RZ, CTRL_ALU(6)
    S_IADD3_R           R37, R8, R7, RZ, CTRL_ALU(1)

    S_SHL_I             R7, R5, 7, CTRL_ALU(1)
    S_LOP3_I            R8, R5, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9, R5, 4, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R38, R7, 0x2800, RZ, CTRL_ALU(1)
    S_SHL_I             R9, R9, 1, CTRL_ALU(6)
    S_LOP3_R            R39, R8, R9, LOP3_XOR, CTRL_ALU(1)

    S_IMAD_I            R7, R30, 8, R0, CTRL_ALU(6)
    S_IMAD_I            R7, R2,  4, R7, CTRL_ALU(6)
    S_SHL_I             R8, R2,  3, CTRL_ALU(1)
    S_LOP3_I            R9, R29, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R9, R9,  1, CTRL_ALU(1)
    S_LOP3_R            R8, R0,  R8, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R10, R3, 1, CTRL_ALU(6)
    S_LOP3_R            R11, R10, R8, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R11, R11, 3, CTRL_ALU(1)
    S_SHL_I             R12, R7,  7, CTRL_ALU(6)
    S_IADD3_I           R12, R12, 0x2800, RZ, CTRL_ALU(6)
    S_IADD3_R           R87, R12, R11, R9, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 16, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R12, R12, 256, RZ, CTRL_ALU(6)
    S_IADD3_R           R88, R12, R11, R9, CTRL_ALU(1)

    S_LOP3_I            R7, R1, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8, R1, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R8, R8, 2, CTRL_ALU(6)
    S_LOP3_R            R7, R7, R8, LOP3_OR, CTRL_ALU(1)
    S_SHL_I             R8, R3, 1, CTRL_ALU(6)
    S_LOP3_R            R8, R8, R2, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R7, R8, R7, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R7, R7, 3, CTRL_ALU(1)
    S_SHL_I             R8, R1, 7, CTRL_ALU(6)
    S_IADD3_I           R8, R8, 0x4800, RZ, CTRL_ALU(6)
    S_IADD3_R           R84, R8, R7, RZ, CTRL_ALU(6)
    S_LOP3_I            R85, R84, 64, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R7, R1, 5, CTRL_ALU(1)
    S_SHL_I             R8, R2, 3, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 0x6800, RZ, CTRL_ALU(6)
    S_IADD3_R           R86, R7, R8, RZ, CTRL_ALU(1)

    S_SHF_R_U32_I       R7, R31, 3, CTRL_ALU(1)
    S_LOP3_I            R8, R31, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R9,  R7, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R7, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R10, 1, CTRL_ALU(6)
    S_LOP3_R            R9, R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R9, R8, R9,  LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9, R9, 4, CTRL_ALU(1)
    S_SHL_I             R10, R7, 7, CTRL_ALU(6)
    S_IADD3_R           R11, R10, R9, RZ, CTRL_ALU(6)
    S_IADD3_I           R89, R11, 0x2800, RZ, CTRL_ALU(1)

    S_SHF_R_U32_I       R12, R31, 1, CTRL_ALU(1)
    S_LOP3_I            R13, R31, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R14, R12, 3, CTRL_ALU(6)
    S_LOP3_I            R14, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R14, R13, R14, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R14, R14, 4, CTRL_ALU(1)
    S_SHL_I             R15, R12, 5, CTRL_ALU(6)
    S_IADD3_I           R15, R15, 0x4800, RZ, CTRL_ALU(6)
    S_IADD3_R           R90, R15, R14, RZ, CTRL_ALU(1)

    S_SHF_R_U32_I       R14, R31, 4, CTRL_ALU(1)
    S_LOP3_I            R15, R31, 15, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R17, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R17, R17, 2, CTRL_ALU(6)
    S_LOP3_R            R16, R16, R17, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R16, R15, R16, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R16, R16, 3, CTRL_ALU(1)
    S_SHL_I             R17, R14, 7, CTRL_ALU(6)
    S_IADD3_I           R17, R17, 0x4800, RZ, CTRL_ALU(6)
    S_IADD3_R           R91, R17, R16, RZ, CTRL_ALU(1)

    S_SHL_I             R16, R31, 3, CTRL_ALU(6)
    S_IADD3_I           R92, R16, 0x6800, RZ, CTRL_ALU(1)

    S_IMAD_R            R16, R32, R33, RZ, CTRL_ALU(6)
    S_MOV_C0            R18, 0x168, CTRL_ALU(1)
    S_MOV_C0            R19, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R16, 160, R18, CTRL_ALU(6)

    %assign _qp 0
    %rep 2
        S_IADD3_R       R20, R26, R7, RZ, CTRL_ALU(6)
        %if _qp == 1
            S_IADD3_I   R20, R20, 32, RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R   CMP_LT, P0, R20, R27, CTRL_ALU(1)
        S_IMAD_I        R21, R20, 160, RZ, CTRL_ALU(6)
        S_IMAD_I        R21, R8,  16,  R21, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R22, R21, 1, R18, CTRL_YLD(12)
        S_MOV_I         R0, 0, CTRL_ALU(1)
        S_MOV_I         R1, 0, CTRL_ALU(1)
        S_MOV_I         R2, 0, CTRL_ALU(1)
        S_MOV_I         R3, 0, CTRL_ALU(4)
        S_LDG_E_128     R0, R22, 0, CTRL_WR(0, 2), PRED_P0
        S_STS_128       R11, (_qp * 0x1000), R0, CTRL_RD_WAIT(4, 1, 2)
        S_NOP           CTRL_WAIT(16, 1)
        %assign _qp (_qp + 1)
    %endrep

    S_ISETP_U32_I       CMP_LT, P1, R31, 128, CTRL_ALU(1)
    S_IADD3_R           R20, R26, R12, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R20, R27, CTRL_ALU(1)
    S_SHL_I             R21, R31, 4, CTRL_ALU(6)
    S_IADD3_I           R21, R21, 0x2000, RZ, CTRL_YLD(12)
    S_BRA               .vis_fa_q16_done, PRED_NP1, CTRL_ALU(5)
    S_IMAD_I            R22, R20, 160, RZ, CTRL_ALU(6)
    S_IADD3_I           R22, R22, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R22, R13, 16,  R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R22, 1,   R18, CTRL_ALU(6)
    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(4)
    S_LDG_E_128         R0, R22, 0, CTRL_WR(0, 2), PRED_P0
    S_STS_128           R21, 0, R0, CTRL_RD_WAIT(4, 1, 2)
    S_NOP               CTRL_WAIT(16, 1)
.vis_fa_q16_done:
    S_BAR_SYNC          CTRL_ALU(6)

    %assign _oi 56
    %rep 24
        S_MOV_I         _oi, VIS_F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep
    S_MOV_I             R80, VIS_F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R81, VIS_F32_NEG_1E20, CTRL_ALU(1)
    S_MOV_I             R82, VIS_F32_ZERO,     CTRL_ALU(1)
    S_MOV_I             R83, VIS_F32_ZERO,     CTRL_ALU(1)
    S_MOV_I             R28, 0,                CTRL_ALU(6)

.vis_fa_kv_lp:
    S_IMAD_R            R16, R32, R33, RZ, CTRL_ALU(1)
    S_MOV_C0            R18, 0x170, CTRL_ALU(1)
    S_MOV_C0            R19, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R16, 160, R18, CTRL_ALU(1)
    S_IADD3_R           R17, R24, R28, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R7,  R31, 3, CTRL_ALU(1)
    S_LOP3_I            R8,  R31, 7, LOP3_AND, CTRL_ALU(6)

    %assign _kp 0
    %rep 2
        S_IADD3_R       R20, R17, R7, RZ, CTRL_ALU(6)
        %if _kp == 1
            S_IADD3_I   R20, R20, 32, RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R   CMP_LT, P0, R20, R27, CTRL_ALU(1)
        S_IMAD_I        R21, R20, 160, RZ, CTRL_ALU(6)
        S_IMAD_I        R21, R8,  16,  R21, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R22, R21, 1, R18, CTRL_YLD(12)
        S_MOV_I         R0, 0, CTRL_ALU(1)
        S_MOV_I         R1, 0, CTRL_ALU(1)
        S_MOV_I         R2, 0, CTRL_ALU(1)
        S_MOV_I         R3, 0, CTRL_ALU(4)
        S_LDG_E_128     R0, R22, 0, CTRL_WR(0, 2), PRED_P0
        S_STS_128       R89, (_kp * 0x1000), R0, CTRL_RD_WAIT(4, 1, 2)
        S_NOP           CTRL_WAIT(16, 1)
        %assign _kp (_kp + 1)
    %endrep

    S_ISETP_U32_I       CMP_LT, P1, R31, 128, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R31, 1, CTRL_ALU(1)
    S_LOP3_I            R13, R31, 1, LOP3_AND, CTRL_YLD(12)
    S_BRA               .vis_fa_k16_done, PRED_NP1, CTRL_ALU(5)
    S_IADD3_R           R20, R17, R12, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R20, R27, CTRL_ALU(1)
    S_IMAD_I            R22, R20, 160, RZ, CTRL_ALU(6)
    S_IADD3_I           R22, R22, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R22, R13, 16,  R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R22, 1,   R18, CTRL_YLD(12)
    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(4)
    S_LDG_E_128         R0, R22, 0, CTRL_WR(0, 2), PRED_P0
    S_STS_128           R90, 0, R0, CTRL_RD_WAIT(4, 1, 2)
    S_NOP               CTRL_WAIT(16, 1)
.vis_fa_k16_done:
    S_BAR_SYNC          CTRL_ALU(6)

    %assign _si 40
    %rep 16
        S_MOV_I         _si, VIS_F32_ZERO, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep

    S_MOV_I             R16, 0, CTRL_ALU(6)
.vis_fa_qkt64_lp:
    S_LOP3_R            R18, R34, R16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R19, R36, R16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R0,  R18, 0,      CTRL_WR(0, 1)
    S_LDS_128           R4,  R19, 0,      CTRL_WR(1, 1)
    S_LDS_128           R8,  R19, 0x1000, CTRL_WR(2, 2)

    VIS_HMMA_RC4        40, 0, 4,  CTRL_WAIT(3, 2), CTRL_ALU(2)
    VIS_HMMA_RC4        40, 2, 6,  CTRL_ALU(2),     CTRL_ALU(2)
    VIS_HMMA_RC4        48, 0, 8,  CTRL_WAIT(4, 2), CTRL_ALU(2)
    VIS_HMMA_RC4        48, 2, 10, CTRL_ALU(2),     CTRL_RD(3, 2)

    S_IADD3_I           R16, R16, 16, RZ, CTRL_WAIT(8, 6)
    S_ISETP_U32_I       CMP_LT, P0, R16, 128, CTRL_YLD(12)
    S_BRA               .vis_fa_qkt64_lp, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R16, 0, CTRL_ALU(6)
.vis_fa_qkt16_lp:
    S_LOP3_R            R18, R35, R16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R19, R37, R16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R0,  R18, 0,     CTRL_WR(0, 1)
    S_LDS_128           R4,  R19, 0,     CTRL_WR(1, 1)
    S_LDS_128           R8,  R19, 0x400, CTRL_WR(2, 2)

    VIS_HMMA_RC4        40, 0, 4,  CTRL_WAIT(3, 2), CTRL_ALU(2)
    VIS_HMMA_RC4        40, 2, 6,  CTRL_ALU(2),     CTRL_ALU(2)
    VIS_HMMA_RC4        48, 0, 8,  CTRL_WAIT(4, 2), CTRL_ALU(2)
    VIS_HMMA_RC4        48, 2, 10, CTRL_ALU(2),     CTRL_RD(3, 2)

    S_IADD3_I           R16, R16, 16, RZ, CTRL_WAIT(8, 6)
    S_ISETP_U32_I       CMP_LT, P0, R16, 32, CTRL_YLD(12)
    S_BRA               .vis_fa_qkt16_lp, PRED_P0, CTRL_ALU(5)

    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)

    %assign _si 40
    %rep 16
        S_FMUL_R        _si, _si, R93, CTRL_ALU(1)
        %assign _si (_si + 1)
    %endrep
    S_NOP               CTRL_ALU(5)

    S_SHF_R_U32_I       R0, R29, 2, CTRL_ALU(1)
    S_LOP3_I            R1, R29, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R0, R0,  3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R6, R0,  8, R1, CTRL_ALU(6)
    S_IADD3_R           R6, R28, R6, RZ, CTRL_ALU(6)
    S_MOV_I             R10, VIS_F32_NEG_1E20, CTRL_ALU(1)

    %assign _hlf 0
    %rep 2
        %assign _sb (40 + _hlf*8)
        %assign _bo (_hlf * 32)
        S_IADD3_I       R12, R6, (_bo + 0), RZ, CTRL_ALU(1)
        S_IADD3_I       R13, R6, (_bo + 1), RZ, CTRL_ALU(1)
        S_IADD3_I       R14, R6, (_bo + 4), RZ, CTRL_ALU(1)
        S_IADD3_I       R15, R6, (_bo + 5), RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_GE, P0, R12, R25, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GE, P1, R13, R25, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GE, P2, R14, R25, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_GE, P3, R15, R25, CTRL_YLD(12)
        S_FSEL_R        (_sb+0), R10, (_sb+0), P0, CTRL_ALU(1)
        S_FSEL_R        (_sb+1), R10, (_sb+1), P1, CTRL_ALU(1)
        S_FSEL_R        (_sb+4), R10, (_sb+4), P2, CTRL_ALU(1)
        S_FSEL_R        (_sb+5), R10, (_sb+5), P3, CTRL_ALU(1)
        S_FSEL_R        (_sb+2), R10, (_sb+2), P0, CTRL_ALU(1)
        S_FSEL_R        (_sb+3), R10, (_sb+3), P1, CTRL_ALU(1)
        S_FSEL_R        (_sb+6), R10, (_sb+6), P2, CTRL_ALU(1)
        S_FSEL_R        (_sb+7), R10, (_sb+7), P3, CTRL_ALU(6)
        %assign _hlf (_hlf + 1)
    %endrep

    VIS_FA2_SOFTMAX_ROW64 R40, R41, R44, R45, R48, R49, R52, R53, R80, R82, 0
    VIS_FA2_SOFTMAX_ROW64 R42, R43, R46, R47, R50, R51, R54, R55, R81, R83, 2

    S_BAR_SYNC          CTRL_ALU(6)

    S_LOP3_I            R12, R87, 8,  LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R13, R87, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R14, R87, 72, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R15, R88, 8,  LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R16, R88, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R17, R88, 72, LOP3_XOR, CTRL_ALU(6)

    S_F2F_F16_F32       R0, R40, CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, R41, CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, R44, CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, R45, CTRL_WR(3, 4)
    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R2, R2, 0x5410, R3, CTRL_WAIT(12, 6)
    S_STS               R87, 0, R0, CTRL_RD(4, 1)
    S_STS               R12, 0, R2, CTRL_RD(4, 1)
    S_F2F_F16_F32       R4, R48, CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, R49, CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, R52, CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, R53, CTRL_WR(3, 4)
    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STS               R13, 0, R4, CTRL_RD(4, 1)
    S_STS               R14, 0, R6, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)

    S_F2F_F16_F32       R0, R42, CTRL_WR(0, 1)
    S_F2F_F16_F32       R1, R43, CTRL_WR(1, 1)
    S_F2F_F16_F32       R2, R46, CTRL_WR(2, 1)
    S_F2F_F16_F32       R3, R47, CTRL_WR(3, 4)
    S_PRMT_I            R0, R0, 0x5410, R1, CTRL_WAIT(3, 1)
    S_PRMT_I            R2, R2, 0x5410, R3, CTRL_WAIT(12, 6)
    S_STS               R88, 0, R0, CTRL_RD(4, 1)
    S_STS               R15, 0, R2, CTRL_RD(4, 1)
    S_F2F_F16_F32       R4, R50, CTRL_WR(0, 1)
    S_F2F_F16_F32       R5, R51, CTRL_WR(1, 1)
    S_F2F_F16_F32       R6, R54, CTRL_WR(2, 1)
    S_F2F_F16_F32       R7, R55, CTRL_WR(3, 4)
    S_PRMT_I            R4, R4, 0x5410, R5, CTRL_WAIT(3, 1)
    S_PRMT_I            R6, R6, 0x5410, R7, CTRL_WAIT(12, 6)
    S_STS               R16, 0, R4, CTRL_RD(4, 1)
    S_STS               R17, 0, R6, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)

    S_IMAD_R            R16, R32, R33, RZ, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)
    S_MOV_C0            R19, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R16, 160, R18, CTRL_ALU(1)
    S_IADD3_R           R17, R24, R28, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R14, R31, 4, CTRL_ALU(1)
    S_LOP3_I            R15, R31, 15, LOP3_AND, CTRL_ALU(6)

    S_MOV_I             R12, 0, CTRL_ALU(6)
.vis_fa_v64_lp:
    S_IADD3_R           R20, R17, R14, R12, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R20, R27, CTRL_ALU(1)
    S_IMAD_I            R21, R20, 160, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R15, 8,   R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R21, 1,   R18, CTRL_YLD(12)
    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(4)
    S_LDG_E_64          R0, R22, 0, CTRL_WR(0, 2), PRED_P0
    S_SHL_I             R20, R12, 7, CTRL_ALU(6)
    S_IADD3_R           R20, R91, R20, RZ, CTRL_ALU(6)
    S_STS_64            R20, 0, R0, CTRL_RD_WAIT(4, 1, 2)
    S_IADD3_I           R12, R12, 16, RZ, CTRL_WAIT(16, 6)
    S_ISETP_U32_I       CMP_LT, P0, R12, 64, CTRL_YLD(12)
    S_BRA               .vis_fa_v64_lp, PRED_P0, CTRL_ALU(5)

    S_SHF_R_U32_I       R14, R31, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R31, 3, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           R20, R17, R14, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R20, R27, CTRL_ALU(1)
    S_IMAD_I            R21, R20, 160, RZ, CTRL_ALU(6)
    S_IADD3_I           R21, R21, 128, RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R15, 8,   R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R21, 1,   R18, CTRL_YLD(12)
    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(4)
    S_LDG_E_64          R0, R22, 0, CTRL_WR(0, 2), PRED_P0
    S_STS_64            R92, 0, R0, CTRL_RD_WAIT(4, 1, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    S_MOV_I             R16, 0, CTRL_ALU(6)
.vis_fa_pv_lp:
    S_LOP3_R            R18, R39, R16, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R18, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R18, R38, R18, RZ, CTRL_ALU(1)
    S_SHL_I             R19, R16, 9, CTRL_ALU(1)
    S_SHL_I             R20, R16, 7, CTRL_ALU(6)
    S_IADD3_R           R21, R84, R19, RZ, CTRL_ALU(1)
    S_IADD3_R           R22, R85, R19, RZ, CTRL_ALU(1)
    S_IADD3_R           R23, R86, R20, RZ, CTRL_ALU(6)

    S_LDS_64            R0, R18, 0, CTRL_WR(0, 1)
    S_LDS_64            R2, R21, 0, CTRL_WR(1, 1)
    S_LDS_64            R4, R22, 0, CTRL_WR(2, 1)
    S_LDS_64            R6, R23, 0, CTRL_WR(3, 2)

    VIS_HMMA_RR4        56, 0, 2, CTRL_WAIT(3, 2), CTRL_ALU(2)
    VIS_HMMA_RR4        64, 0, 4, CTRL_WAIT(4, 2), CTRL_ALU(2)
    VIS_HMMA_RR4        72, 0, 6, CTRL_WAIT(8, 2), CTRL_RD(4, 2)

    S_IADD3_I           R16, R16, 1, RZ, CTRL_WAIT(16, 6)
    S_ISETP_U32_I       CMP_LT, P0, R16, 16, CTRL_YLD(12)
    S_BRA               .vis_fa_pv_lp, PRED_P0, CTRL_ALU(5)

    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)
    S_BAR_SYNC          CTRL_ALU(6)

    S_IADD3_I           R28, R28, 64, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R28, R25, CTRL_YLD(12)
    S_BRA               .vis_fa_kv_lp, PRED_P0, CTRL_ALU(5)

    VIS_RCP_NR          R13, R82, R12
    S_MOV_R             R82, R13, CTRL_ALU(6)
    VIS_RCP_NR          R13, R83, R12
    S_MOV_R             R83, R13, CTRL_ALU(6)

    S_LOP3_I            R0, R29, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R29, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R29, 2, CTRL_ALU(1)
    S_LOP3_I            R4, R29, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R3, R3,  3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R3, 0, CTRL_ALU(1)
    S_IMAD_I            R5, R3,  8, R4, CTRL_ALU(1)
    S_IMAD_I            R6, R30, 8, R0, CTRL_ALU(6)
    S_IMAD_I            R6, R2,  4, R6, CTRL_ALU(6)
    S_IADD3_R           R6, R26, R6, RZ, CTRL_ALU(1)

    S_MOV_C0            R14, 0x160, CTRL_ALU(1)
    S_MOV_C0            R15, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x194, CTRL_ALU(6)
    S_IMAD_I            R16, R16, 72, RZ, CTRL_ALU(1)
    S_IMAD_I            R17, R32, 72, R5, CTRL_ALU(6)
    S_MOV_I             R20, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R21, VIS_F32_FP16_MAX, CTRL_ALU(6)

    %assign _er 0
    %rep 2
        %assign _rd (_er * 2)
        %assign _il (82 + _er)
        S_IADD3_I       R8, R6, _rd, RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LT, P0, R8, R27, CTRL_YLD(12)
        S_BRA           .vis_fa_ep_skip_%[_er], PRED_NP0, CTRL_ALU(5)

        S_IMAD_R        R9, R8, R16, R17, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R10, R9, 2, R14, CTRL_ALU(6)

        %assign _db 0
        %rep 3
            %assign _ob (56 + _db*8 + _rd)
            S_FMUL_R    R0, (_ob+0), _il, CTRL_ALU(1)
            S_FMUL_R    R1, (_ob+1), _il, CTRL_ALU(1)
            S_FMUL_R    R2, (_ob+4), _il, CTRL_ALU(1)
            S_FMUL_R    R3, (_ob+5), _il, CTRL_ALU(6)
            VIS_CLAMP_PACK_F16 R4, R0, R1, R12, R13, R20, R21
            VIS_CLAMP_PACK_F16 R5, R2, R3, R12, R13, R20, R21
            %if _db < 2
                S_STG_E R10, (_db*64 + 0), R4, CTRL_RD(4, 1)
                S_STG_E R10, (_db*64 + 8), R5, CTRL_RD(4, 2)
            %else
                S_STG_E R10, (128 + 0), R4, CTRL_RD(4, 1), PRED_P4
                S_STG_E R10, (128 + 8), R5, CTRL_RD(4, 2), PRED_P4
            %endif
            S_NOP       CTRL_WAIT(16, 1)
            %assign _db (_db + 1)
        %endrep
.vis_fa_ep_skip_%[_er]:
        %assign _er (_er + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256

; ============================================================================
; KERNEL 6: k_vit_bias_gelu_tanh_sm70
;   Grid: (ceil(C_pad/512), N_p, 1)   Block: (256, 1, 1)   SMEM: 0 B
;   cbuf0: 0x160 out_f16_va, 0x168 in_va (in-place safe when flags&1),
;          0x170 bias_f32_va(opt), 0x178 N_p, 0x17c C_real(4304), 0x180 C_pad(4352),
;          0x184 flags(bit0: in_f16)
; ============================================================================
k_vit_bias_gelu_tanh_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 2)

    S_MOV_C0            R3, 0x178, CTRL_ALU(1)
    S_MOV_C0            R4, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R5, 0x180, CTRL_ALU(6)

    S_IMAD_I            R6, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R6, R6, 1, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R2, R3, CTRL_WAIT(4, 1)
    S_ISETP_U32_R       CMP_GE, P1, R6, R5, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    S_IMAD_R            R7, R2, R5, R6, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P0, R6, R4, CTRL_YLD(12)
    S_BRA               .vis_gt_zero, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R8, 0x184, CTRL_ALU(6)
    S_LOP3_I            R8, R8, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R8, 0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_LOP3_R            R8, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R8, 0, CTRL_ALU(1)

    S_MOV_C0            R28, 0x168, CTRL_ALU(1)
    S_MOV_C0            R29, 0x16c, CTRL_ALU(6)
    S_BRA               .vis_gt_in16, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R28, R7, 4, R28, CTRL_ALU(6)
    S_LDG_E_64          R16, R28, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .vis_gt_bias, PRED_PT, CTRL_ALU(5)
.vis_gt_in16:
    S_IMAD_WIDE_U32_I   R28, R7, 2, R28, CTRL_ALU(6)
    S_LDG_E             R18, R28, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R16, R18, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R17, R18, CTRL_ALU(9)

.vis_gt_bias:
    S_MOV_I             R18, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R19, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_C0            R28, 0x170, CTRL_ALU(1)
    S_MOV_C0            R29, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R6, 4, R28, CTRL_ALU(6)
    S_LDG_E_64          R18, R28, 0, CTRL_WR(0, 2), PRED_P2
    S_FADD_R            R16, R16, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R19, CTRL_ALU(6)

    VIS_GELU_TANH_F32   R16, R20, R21, R22, R23
    VIS_GELU_TANH_F32   R17, R20, R21, R22, R23

    S_MOV_I             R24, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R25, VIS_F32_FP16_MAX, CTRL_ALU(6)
    VIS_CLAMP_PACK_F16  R18, R16, R17, R20, R21, R24, R25
    S_BRA               .vis_gt_store, PRED_PT, CTRL_ALU(5)

.vis_gt_zero:
    S_MOV_I             R18, 0, CTRL_ALU(6)

.vis_gt_store:
    S_MOV_C0            R28, 0x160, CTRL_ALU(1)
    S_MOV_C0            R29, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R7, 2, R28, CTRL_ALU(6)
    S_STG_E             R28, 0, R18, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256

; ============================================================================
; KERNEL 7: k_vit_bias_res_add_sm70
;   Grid: (ceil(D_v/512), N_p, 1)   Block: (256, 1, 1)   SMEM: 0 B
;   cbuf0: 0x160 out_f16_va(opt), 0x168 out_f32_va(opt), 0x170 x_va, 0x178 proj_va,
;          0x180 bias_f32_va(opt), 0x188 N_p, 0x18c D_v(1152),
;          0x190 flags(bit0: x_f16, bit1: proj_f16)
; ============================================================================
k_vit_bias_res_add_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 2)

    S_MOV_C0            R3, 0x188, CTRL_ALU(1)
    S_MOV_C0            R5, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R4, 0x190, CTRL_ALU(6)

    S_IMAD_I            R6, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R6, R6, 1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R2, R3, CTRL_WAIT(4, 1)
    S_ISETP_U32_R       CMP_GE, P1, R6, R5, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    S_IMAD_R            R7, R2, R5, R6, CTRL_ALU(6)

    S_LOP3_I            R8, R4, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9, R4, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R8, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R9, 0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x180, CTRL_ALU(1)
    S_MOV_C0            R9, 0x184, CTRL_ALU(6)
    S_LOP3_R            R8, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R8, 0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(6)
    S_LOP3_R            R8, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R8, 0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(6)
    S_LOP3_R            R8, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R8, 0, CTRL_ALU(1)

    S_MOV_C0            R24, 0x170, CTRL_ALU(1)
    S_MOV_C0            R25, 0x174, CTRL_ALU(6)
    S_BRA               .vis_bra_x16, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R24, R7, 4, R24, CTRL_ALU(6)
    S_LDG_E_64          R16, R24, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .vis_bra_proj, PRED_PT, CTRL_ALU(5)
.vis_bra_x16:
    S_IMAD_WIDE_U32_I   R24, R7, 2, R24, CTRL_ALU(6)
    S_LDG_E             R18, R24, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R16, R18, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R17, R18, CTRL_ALU(9)

.vis_bra_proj:
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)
    S_MOV_C0            R25, 0x17c, CTRL_ALU(6)
    S_BRA               .vis_bra_p16, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R24, R7, 4, R24, CTRL_ALU(6)
    S_LDG_E_64          R18, R24, 0, CTRL_WR(0, 2)
    S_FADD_R            R16, R16, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R19, CTRL_ALU(6)
    S_BRA               .vis_bra_bias, PRED_PT, CTRL_ALU(5)
.vis_bra_p16:
    S_IMAD_WIDE_U32_I   R24, R7, 2, R24, CTRL_ALU(6)
    S_LDG_E             R20, R24, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R18, R20, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R19, R20, CTRL_ALU(9)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R17, R17, R19, CTRL_ALU(6)

.vis_bra_bias:
    S_MOV_I             R18, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R19, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)
    S_MOV_C0            R25, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R6, 4, R24, CTRL_ALU(6)
    S_LDG_E_64          R18, R24, 0, CTRL_WR(0, 2), PRED_P3
    S_FADD_R            R16, R16, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R19, CTRL_ALU(6)

    S_MOV_C0            R24, 0x168, CTRL_ALU(1)
    S_MOV_C0            R25, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R7, 4, R24, CTRL_ALU(6)
    S_STG_E_64          R24, 0, R16, CTRL_RD(4, 2), PRED_P4
    S_NOP               CTRL_WAIT(16, 1)

    S_MOV_I             R20, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R21, VIS_F32_FP16_MAX, CTRL_ALU(6)
    VIS_CLAMP_PACK_F16  R18, R16, R17, R22, R23, R20, R21
    S_MOV_C0            R24, 0x160, CTRL_ALU(1)
    S_MOV_C0            R25, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R7, 2, R24, CTRL_ALU(6)
    S_STG_E             R24, 0, R18, CTRL_RD(4, 2), PRED_P5
    S_NOP               CTRL_WAIT(16, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256

; ============================================================================
; KERNEL 8: k_vit_merger_gelu_erf_sm70
;   mode=0 (LN+2x2 merge): Grid=(W_m,H_m,4), Block=256, SMEM=64B; 0x160 out_f16, 0x168 in,
;          0x170 ln_w_f32, 0x178 ln_b_f32, 0x180 W_m, 0x184 H_m, 0x188 mode=0, 0x18c D_v(1152),
;          0x190 eps(0->1e-6), 0x194 flags(bit0: in_f16, bit1: raster_in)
;   mode=1 (fc1_bias+GELU_erf) / mode=2 (fc2_bias): Grid=(ceil(C/512),N_m,1), Block=256, SMEM=0;
;          0x160 out_f16, 0x168 in, 0x170 bias_f32(opt), 0x178 out_f32(opt, mode=2),
;          0x180 N_m, 0x184 C(4608 or 5120), 0x188 mode(1|2), 0x194 flags(bit0: in_f16)
; ============================================================================
k_vit_merger_gelu_erf_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_S2R               R4, SR_LANEID,  CTRL_WR(4, 2)

    S_MOV_C0            R5, 0x188, CTRL_ALU(1)
    S_MOV_C0            R6, 0x194, CTRL_ALU(6)
    S_LOP3_I            R7, R6, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R7, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R5, 0, CTRL_WAIT_YLD(31, 12)
    S_BRA               .vis_mg_mode0, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R8, 0x180, CTRL_ALU(1)
    S_MOV_C0            R9, 0x184, CTRL_ALU(6)
    S_IMAD_I            R10, R1, 256, R0, CTRL_ALU(6)
    S_SHL_I             R10, R10, 1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R2,  R8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P2, R10, R9, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_R            R11, R2, R9, R10, CTRL_ALU(1)
    S_MOV_C0            R12, 0x170, CTRL_ALU(1)
    S_MOV_C0            R13, 0x174, CTRL_ALU(6)
    S_LOP3_R            R12, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R12, 0, CTRL_ALU(1)

    S_MOV_C0            R30, 0x168, CTRL_ALU(1)
    S_MOV_C0            R31, 0x16c, CTRL_ALU(6)
    S_BRA               .vis_mg_m12_in16, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R30, R11, 4, R30, CTRL_ALU(6)
    S_LDG_E_64          R16, R30, 0, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .vis_mg_m12_bias, PRED_PT, CTRL_ALU(5)
.vis_mg_m12_in16:
    S_IMAD_WIDE_U32_I   R30, R11, 2, R30, CTRL_ALU(6)
    S_LDG_E             R18, R30, 0, CTRL_WR(0, 2)
    S_F16_TO_F32_H0     R16, R18, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R17, R18, CTRL_ALU(9)

.vis_mg_m12_bias:
    S_MOV_I             R18, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R19, VIS_F32_ZERO, CTRL_ALU(1)
    S_MOV_C0            R30, 0x170, CTRL_ALU(1)
    S_MOV_C0            R31, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R10, 4, R30, CTRL_ALU(6)
    S_LDG_E_64          R18, R30, 0, CTRL_WR(0, 2), PRED_P2
    S_FADD_R            R16, R16, R18, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R19, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P0, R5, 1, CTRL_YLD(12)
    S_BRA               .vis_mg_mode2_out, PRED_NP0, CTRL_ALU(5)

    VIS_GELU_ERF_F32    R16, R20, R21, R22, R23
    VIS_GELU_ERF_F32    R17, R20, R21, R22, R23
    S_BRA               .vis_mg_m12_st16, PRED_PT, CTRL_ALU(5)

.vis_mg_mode2_out:
    S_MOV_C0            R30, 0x178, CTRL_ALU(1)
    S_MOV_C0            R31, 0x17c, CTRL_ALU(6)
    S_LOP3_R            R12, R30, R31, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R12, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R11, 4, R30, CTRL_YLD(12)
    S_STG_E_64          R30, 0, R16, CTRL_RD(4, 2), PRED_P3
    S_NOP               CTRL_WAIT(16, 1)

.vis_mg_m12_st16:
    S_MOV_I             R24, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R25, VIS_F32_FP16_MAX, CTRL_ALU(6)
    VIS_CLAMP_PACK_F16  R18, R16, R17, R20, R21, R24, R25
    S_MOV_C0            R30, 0x160, CTRL_ALU(1)
    S_MOV_C0            R31, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R11, 2, R30, CTRL_ALU(6)
    S_STG_E             R30, 0, R18, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.vis_mg_mode0:
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x18c, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1,  R8, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P2, R2,  R9, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R10, 0,  CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P4, R10, 1536, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P5, R3,  4,    CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_EXIT              PRED_P3, CTRL_ALU(4)
    S_EXIT              PRED_P4, CTRL_ALU(4)
    S_EXIT              PRED_P5, CTRL_ALU(4)

    S_SHF_R_U32_I       R11, R0, 5, CTRL_ALU(1)
    S_IMAD_R            R12, R2, R8, R1, CTRL_ALU(6)
    S_IMAD_I            R13, R12, 4, R3, CTRL_ALU(6)
    S_SHF_R_U32_I       R14, R3, 1, CTRL_ALU(1)
    S_LOP3_I            R15, R3, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R14, R2, 2, R14, CTRL_ALU(1)
    S_IMAD_I            R15, R1, 2, R15, CTRL_ALU(1)
    S_SHL_I             R7,  R8, 1, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R7, R15, CTRL_ALU(1)
    S_LOP3_I            R7, R6, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R7, 0, CTRL_YLD(12)
    S_SEL_R             R14, R14, R13, P0, CTRL_ALU(6)
    S_IMAD_R            R14, R14, R10, RZ, CTRL_ALU(1)
    S_IMAD_R            R13, R13, R10, RZ, CTRL_ALU(6)

    %assign _ci 20
    %rep 6
        S_MOV_I         _ci, VIS_F32_ZERO, CTRL_ALU(1)
        %assign _ci (_ci + 1)
    %endrep
    S_MOV_I             R26, VIS_F32_ZERO, CTRL_ALU(6)

    %assign _kp 0
    %rep 3
        %assign _ra (20 + _kp*2)
        %assign _rb (21 + _kp*2)
        S_SHL_I         R15, R0, 1, CTRL_ALU(6)
        %if _kp > 0
            S_IADD3_I   R15, R15, (_kp * 512), RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R   CMP_GE, P0, R15, R10, CTRL_YLD(12)
        S_BRA           .vis_mg_p1_skip_%[_kp], PRED_P0, CTRL_ALU(5)
        S_IADD3_R       R7, R14, R15, RZ, CTRL_ALU(1)
        S_MOV_C0        R30, 0x168, CTRL_ALU(1)
        S_MOV_C0        R31, 0x16c, CTRL_ALU(6)
        S_BRA           .vis_mg_x16_%[_kp], PRED_P1, CTRL_ALU(5)
        S_IMAD_WIDE_U32_I R30, R7, 4, R30, CTRL_ALU(6)
        S_LDG_E_64      _ra, R30, 0, CTRL_WR(0, 2)
        S_NOP           CTRL_WAIT(1, 1)
        S_BRA           .vis_mg_acc_%[_kp], PRED_PT, CTRL_ALU(5)
.vis_mg_x16_%[_kp]:
        S_IMAD_WIDE_U32_I R30, R7, 2, R30, CTRL_ALU(6)
        S_LDG_E         R28, R30, 0, CTRL_WR(0, 2)
        S_F16_TO_F32_H0 _ra, R28, CTRL_WAIT(1, 1)
        S_F16_TO_F32_H1 _rb, R28, CTRL_ALU(9)
.vis_mg_acc_%[_kp]:
        S_FADD_R        R26, R26, _ra, CTRL_ALU(6)
        S_FADD_R        R26, R26, _rb, CTRL_ALU(6)
.vis_mg_p1_skip_%[_kp]:
        %assign _kp (_kp + 1)
    %endrep

    VIS_WARP_SUM_F32    R26, R27
    S_ISETP_U32_I       CMP_EQ, P0, R4, 0, CTRL_ALU(1)
    S_SHL_I             R28, R11, 2, CTRL_YLD(12)
    S_STS               R28, 0x00, R26, CTRL_RD(4, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    S_ISETP_U32_I       CMP_LT, P0, R4, 8, CTRL_ALU(1)
    S_SHL_I             R28, R4, 2, CTRL_ALU(1)
    S_MOV_I             R26, VIS_F32_ZERO, CTRL_YLD(12)
    S_LDS               R26, R28, 0x00, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    VIS_WARP_SUM_F32    R26, R27

    S_I2F_S32           R28, R10, CTRL_ALU(6)
    VIS_RCP_NR          R29, R28, R30
    S_FMUL_R            R26, R26, R29, CTRL_ALU(6)

    S_MOV_I             R27, VIS_F32_ZERO, CTRL_ALU(6)
    %assign _kp 0
    %rep 3
        %assign _ra (20 + _kp*2)
        %assign _rb (21 + _kp*2)
        S_SHL_I         R15, R0, 1, CTRL_ALU(6)
        %if _kp > 0
            S_IADD3_I   R15, R15, (_kp * 512), RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R   CMP_GE, P0, R15, R10, CTRL_YLD(12)
        S_BRA           .vis_mg_p2_skip_%[_kp], PRED_P0, CTRL_ALU(5)
        S_FSUB_R        _ra, _ra, R26, CTRL_ALU(1)
        S_FSUB_R        _rb, _rb, R26, CTRL_ALU(6)
        S_FFMA_R        R27, _ra, _ra, R27, CTRL_ALU(6)
        S_FMUL_R        R28, _rb, _rb, CTRL_ALU(6)
        S_FADD_R        R27, R27, R28, CTRL_ALU(6)
.vis_mg_p2_skip_%[_kp]:
        %assign _kp (_kp + 1)
    %endrep

    VIS_WARP_SUM_F32    R27, R28
    S_ISETP_U32_I       CMP_EQ, P0, R4, 0, CTRL_ALU(1)
    S_SHL_I             R28, R11, 2, CTRL_YLD(12)
    S_STS               R28, 0x20, R27, CTRL_RD(4, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    S_ISETP_U32_I       CMP_LT, P0, R4, 8, CTRL_ALU(1)
    S_SHL_I             R28, R4, 2, CTRL_ALU(1)
    S_MOV_I             R27, VIS_F32_ZERO, CTRL_YLD(12)
    S_LDS               R27, R28, 0x20, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    VIS_WARP_SUM_F32    R27, R28

    S_FMUL_R            R27, R27, R29, CTRL_ALU(1)
    S_MOV_C0            R28, 0x190, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R28, 0, CTRL_ALU(1)
    S_MOV_I             R30, VIS_F32_EPS_1E6, CTRL_YLD(12)
    S_FSEL_R            R28, R30, R28, P0, CTRL_ALU(6)
    S_FADD_R            R27, R27, R28, CTRL_ALU(6)
    VIS_RSQRT_NR        R26, R27, R28, R30

    S_MOV_I             R38, VIS_F32_FP16_MIN, CTRL_ALU(1)
    S_MOV_I             R39, VIS_F32_FP16_MAX, CTRL_ALU(6)
    %assign _kp 0
    %rep 3
        %assign _ra (20 + _kp*2)
        %assign _rb (21 + _kp*2)
        S_SHL_I         R15, R0, 1, CTRL_ALU(6)
        %if _kp > 0
            S_IADD3_I   R15, R15, (_kp * 512), RZ, CTRL_ALU(6)
        %endif
        S_ISETP_U32_R   CMP_GE, P0, R15, R10, CTRL_YLD(12)
        S_BRA           .vis_mg_p3_skip_%[_kp], PRED_P0, CTRL_ALU(5)

        S_MOV_C0        R30, 0x170, CTRL_ALU(1)
        S_MOV_C0        R31, 0x174, CTRL_ALU(1)
        S_MOV_C0        R32, 0x178, CTRL_ALU(1)
        S_MOV_C0        R33, 0x17c, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R30, R15, 4, R30, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R32, R15, 4, R32, CTRL_ALU(6)
        S_LDG_E_64      R34, R30, 0, CTRL_WR(0, 1)
        S_LDG_E_64      R36, R32, 0, CTRL_WR(1, 2)

        S_FMUL_R        _ra, _ra, R26, CTRL_ALU(1)
        S_FMUL_R        _rb, _rb, R26, CTRL_ALU(6)
        S_FMUL_R        _ra, _ra, R34, CTRL_WAIT(1, 1)
        S_FMUL_R        _rb, _rb, R35, CTRL_ALU(6)
        S_FADD_R        _ra, _ra, R36, CTRL_WAIT(2, 1)
        S_FADD_R        _rb, _rb, R37, CTRL_ALU(6)

        VIS_CLAMP_PACK_F16 R28, _ra, _rb, R40, R41, R38, R39
        S_IADD3_R       R7, R13, R15, RZ, CTRL_ALU(1)
        S_MOV_C0        R30, 0x160, CTRL_ALU(1)
        S_MOV_C0        R31, 0x164, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R30, R7, 2, R30, CTRL_ALU(6)
        S_STG_E         R30, 0, R28, CTRL_RD(4, 2)
        S_NOP           CTRL_WAIT(16, 1)
.vis_mg_p3_skip_%[_kp]:
        %assign _kp (_kp + 1)
    %endrep

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256

; ============================================================================
; KERNEL 9: k_mrope_3d_interleaved_sm70
;   Grid: (ceil(n_tokens/8), 1, 1)   Block: (256, 1, 1)   SMEM: 0 B
;   cbuf0: 0x160 dst_cos_va (G_ROPE_VA+0), 0x168 dst_sin_va (G_ROPE_VA+0x80000),
;          0x170 src_cos1d_va, 0x178 src_sin1d_va, 0x180 pos_thw_u32_va ([n_tokens,3]),
;          0x188 start_slot, 0x18c n_tokens, 0x190 max_1d_pos(0=unclamped)
; ============================================================================
k_mrope_3d_interleaved_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 2)

    S_MOV_C0            R3, 0x188, CTRL_ALU(1)
    S_MOV_C0            R4, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R5, 0x190, CTRL_ALU(6)

    S_SHF_R_U32_I       R6, R0, 5, CTRL_WAIT(1, 6)
    S_IMAD_I            R7, R1, 8, R6, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GE, P0, R7, R4, CTRL_YLD(12)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_I             R8, 0, CTRL_ALU(1)
    S_MOV_I             R9, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R2, 0xAAAAAAAB, R8, CTRL_WAIT(4, 6)
    S_SHF_R_U32_I       R9, R9, 1, CTRL_ALU(6)
    S_IMAD_I            R10, R9, 3, RZ, CTRL_ALU(6)
    S_ISUB_R            R10, R2, R10, CTRL_ALU(6)

    S_IMAD_I            R11, R7, 3, R10, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R11, 4, R12, CTRL_ALU(6)
    S_LDG_E             R14, R12, 0, CTRL_WR(0, 2)

    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_ALU(1)
    S_IADD3_I           R15, R5, -1, RZ, CTRL_WAIT(1, 6)
    S_IMIN_U32_R        R16, R14, R15, CTRL_YLD(12)
    S_SEL_R             R14, R16, R14, P0, CTRL_ALU(6)

    S_IMAD_I            R16, R14, 32, R2, CTRL_ALU(1)
    S_IADD3_R           R17, R3,  R7, RZ, CTRL_ALU(6)
    S_IMAD_I            R17, R17, 32, R2, CTRL_ALU(1)

    S_MOV_C0            R18, 0x170, CTRL_ALU(1)
    S_MOV_C0            R19, 0x174, CTRL_ALU(1)
    S_MOV_C0            R20, 0x178, CTRL_ALU(1)
    S_MOV_C0            R21, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R16, 4, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R16, 4, R20, CTRL_ALU(6)
    S_LDG_E             R22, R18, 0, CTRL_WR(0, 1)
    S_LDG_E             R23, R20, 0, CTRL_WR(1, 2)

    S_MOV_C0            R18, 0x160, CTRL_WAIT(3, 1)
    S_MOV_C0            R19, 0x164, CTRL_ALU(1)
    S_MOV_C0            R20, 0x168, CTRL_ALU(1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R17, 4, R18, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R17, 4, R20, CTRL_ALU(6)
    S_STG_E             R18, 0, R22, CTRL_RD(4, 1)
    S_STG_E             R20, 0, R23, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    VIS_PAD_256
