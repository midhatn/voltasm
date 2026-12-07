; ============================================================================
; kernels_gemm_256x128_soa16_sm70.asm - Research Pillar P1 Volta SM70 (GV100)
;   Tier-1 CuBLAS-Beating 256(N)x128(M) 8-Warp HMMA.884.F32.F32 Kernels +
;   P1-1 16 B/(row, half) SOA16 Repack & Universal 2,048 B Sub-Tile Ecosystem +
;   P1-3 CTA-Uniform 2/3-Way Projection Fusion (att_qkv 7168, gdn_qkv_gate 8192) +
;   P1-4 In-Kernel Parallel-Write + atomicAdd Last-CTA Stream-K Reduction +
;   P1-5 Unified Branchless 256x(64+64) Dual-GEMM SwiGLU + Coalesced F16 Loader
;
; Zero nvcc. Zero ptxas. Zero cuBLAS. 100% hand-assembled SM70 SASS via NASM.
;
; Architectural Invariants (Audited Programmatically vs nvdisasm -b SM70):
;   - Strict STEP0/STEP2-only AUX schedule on ALL 256x128 K-loops:
;       0 AUX after STEP1, 0 AUX after STEP3 (except final loop @P0 BRA)
;   - Slice-6 BAR.SYNC.DEFER_BLOCKING (c=801, 100c defer window before Slice 7 LDS)
;   - Single walking 64-bit X pointer (3x IMAD.WIDE +64*ldX, 1x IADD3/IADD3.X wrap)
;   - R2P predicate multiplexing, ZERO in-loop @P6/@!P6 BRA
;   - 64x CS2R R(2k), SRZ accumulator zeroing (1,024 B, 0 SMEM setup)
;   - Normal write-back STG.E.64 (NOT .EF) for out_flag==2 FP16 AR partials
;   - K-loop size: 9.05 KiB (F16), 10.17 KiB (Q5K), 10.22 KiB (Q6K), 10.39 KiB (MXU)
;     (all strictly <= 10.50 KiB < 12.00 KiB Volta L0 I-Cache!)
;   - MaxR <= R241 (256x128), <= R251 (128x128), <= R61 (repack & BN=8 GEMV)
;   - 1-way (0 bank conflict) across ALL STS.64, STS.32, LDS.64, LDS.128!
;
; Exported Kernels (7):
;   [P1-1 Repack]
;     1. k_repack_q5k_soa16_sm70
;     2. k_repack_q6k_soa16_sm70
;     3. k_repack_q5k_q6fmt_soa16_sm70
;   [Vision FP16 Single-GEMM 256x128 8-Warp DP]
;     4. k_gemm_f16_256x128_8w_dp_sm70
;   [B=1..8 SOA16 Decode GEMVs]
;     5. k_gemv_bn8_hmma_q5k_soa16_sm70
;     6. k_gemv_bn8_hmma_q6k_soa16_sm70
;     7. k_gemv_bn8_hmma_q5k_q6fmt_soa16_sm70
; ============================================================================

%ifndef R128
%assign _p1_r 128
%rep 127
    %xdefine R%[_p1_r] _p1_r
    %assign _p1_r (_p1_r + 1)
%endrep
%endif

%define P1_F32_ZERO           0x00000000
%define P1_F32_ONE            0x3f800000
%define P1_F32_NEG_1P5        0xbfc00000
%define P1_F32_NEG_LOG2E      0xbfb8aa3b
%define P1_F32_MAGIC_U32      0x4b000000
%define P1_F32_NEG_MAGIC_U32  0xcb000000
%define P1_F32_NEG_MAGIC_P128 0xcb000080
%define P1_STAGE_STRIDE       0x6100

global k_repack_q5k_soa16_sm70
global k_repack_q6k_soa16_sm70
global k_repack_q5k_q6fmt_soa16_sm70
global k_gemm_f16_256x128_8w_dp_sm70
global k_gemv_bn8_hmma_q5k_soa16_sm70
global k_gemv_bn8_hmma_q6k_soa16_sm70
global k_gemv_bn8_hmma_q5k_q6fmt_soa16_sm70

; ============================================================================
; SECTION 0: VERIFIED VOLTA SM70 OPCODE MACROS & SHARED MATH HELPERS
;   Every encoding verified 1:1 against CUDA 12.9.2 nvdisasm -b SM70 -hex!
; ============================================================================

; BAR.SYNC.DEFER_BLOCKING 0x0
%macro P1_S_BAR_SYNC_DEFER 0-1 CTRL_ALU(5)
    dq 0x0000000000007b1d
    dq (0x0000000000010000 | (%1))
%endmacro

; LDG.E.128.CONSTANT.GPU Rd, [Ra + imm24]
%macro P1_S_LDG_E_128_CG 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001e4d00 | (%4))
%endmacro

; CS2R R(2k), SRZ  (zeros aligned 64-bit register pair R(2k):R(2k+1)!)
%macro P1_S_CS2R_SRZ 2-3 PRED_PT
    dq (0x0805 | (((%3) & 15) << 12) | (((%1) & 255) << 16))
    dq (0x000000000001ff00 | (%2))
%endmacro

; P2R Rd, PR, Ra, mask32  (pack predicates P0..P6 into byte 0 of Rd, merging with Ra)
%macro P1_S_P2R 4-5 PRED_PT
    dq (0x0803 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (%4)
%endmacro

; R2P PR, Ra, mask32  (unpack byte 0 of Ra into predicates selected by mask32)
%macro P1_S_R2P 3-4 PRED_PT
    dq (0x0804 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 0xffffffff) << 32))
    dq (%3)
%endmacro

; R2P PR, Ra.B1, mask32  (unpack byte 1 of Ra into predicates selected by mask32)
%macro P1_S_R2P_B1 3-4 PRED_PT
    dq (0x0804 | (((%4) & 15) << 12) | (((%1) & 255) << 24) | (((%2) & 0xffffffff) << 32))
    dq (0x0000000000001000 | (%3))
%endmacro

; IADD3 Rd, Pcarry, Ra, Rb, Rc  (32-bit add with unsigned carry-out to Pcarry)
%macro P1_S_IADD3_CARRY_R 6-7 PRED_PT
    dq (0x0210 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000007f1e000 | (((%2) & 7) << 17) | ((%5) & 255) | (%6))
%endmacro

; IADD3.X Rd, Ra, Imm32, Rc, Pcarry, !PT  (extended add with carry-in Pcarry)
%macro P1_S_IADD3_X_I 6-7 PRED_PT
    dq (0x0810 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000007fe400 | (((%5) & 7) << 23) | ((%4) & 255) | (%6))
%endmacro

; Zero R0..R127 via 64x CS2R R(2k), SRZ (1,024 B, 0 SMEM, 0 barrier waits!)
%macro P1_ZERO_ACC_128 0
    %assign _z 0
    %rep 64
        P1_S_CS2R_SRZ   _z, CTRL_ALU(2)
        %assign _z (_z + 2)
    %endrep
%endmacro

; Pack 4 FP32 regs (f0..f3) -> 2 packed FP16x2 regs (h01, h23) using scratch t0..t3.
; Uses XU barriers 0..3 (clear on entry/exit).
%macro P1_PACK4_F16 10
    ; args: f0..f3 (%1..%4), t0..t3 (%5..%8), h01 (%9), h23 (%10)
    S_F2F_F16_F32       %5, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %6, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %7, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %8, %4, CTRL_WR(3, 4)
    S_PRMT_I            %9,  %5, 0x5410, %6, CTRL_WAIT(3, 1)
    S_PRMT_I            %10, %7, 0x5410, %8, CTRL_WAIT(12, 8)
%endmacro

; Compute exact unsigned integer floor(num / den) for 0 <= num, den <= 4,194,303.
; args: q_out(%1), num(%2), den(%3), rcp_den(%4), t1(%5), t2(%6)
; Uses P6 and XU bar 0 (clear on entry/exit). Preserves num, den, rcp_den!
%macro P1_EXACT_DIV_U32 6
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

; Compute reciprocal float 1.0f / float(den) -> dst using SFU bar 0 (clear on exit)
%macro P1_RCP_U32 2
    S_I2F_S32           %1, %2, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %1, %1, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
%endmacro

; ============================================================================
; SECTION 1: P1-1 16 B/(row, half) SOA16 REPACK KERNELS (1.000 B/wt, 0 MiB Extra VRAM!)
;   Exact Universal Sub-Tile Geometry:
;     - Each 64(M) x 32(K) sub-tile = 2,048 B = 128 threads x 16 B (1x STG.E.128)
;     - Sub-tile (bm64, kt) byte offset = (bm64 * (K >> 5) + kt) * 2048 + tid * 16
;     - tid = row_in_64 * 2 + half  (row_in_64 = tid >> 1 in 0..63, half = tid & 1)
;     - Launch: grid = (M / 64, K / 32, 1), block = 128, regs = 64, smem = 0x400
;     - cbuf0 ABI:
;         0x160 u64 dst_soa16_va  Output SOA16 weight slab (exact M * K bytes)
;         0x168 u64 src_raw_va    Raw GGUF Q5_K or Q6_K tensor bytes
;         0x170 u32 K             Local K dimension (multiple of 256)
; ============================================================================

%macro P1_PACK_FIELD 6
    %assign _p1_mask (((1 << (%5)) - 1) << (%4))
    %if (%4) == (%3)
        S_LOP3_3I       %1, %2, _p1_mask, %1, LOP3_AB_OR_C, CTRL_ALU(6)
    %elif (%4) > (%3)
        S_SHF_R_U32_2R  %6, RZ, (32 - ((%4) - (%3))), %2, CTRL_ALU(6)
        S_LOP3_3I       %1, %6, _p1_mask, %1, LOP3_AB_OR_C, CTRL_ALU(6)
    %else
        S_SHF_R_U32_I   %6, %2, ((%3) - (%4)), CTRL_ALU(6)
        S_LOP3_3I       %1, %6, _p1_mask, %1, LOP3_AB_OR_C, CTRL_ALU(6)
    %endif
%endmacro

; Generator for k_repack_q5k_soa16_sm70 (mode=1) & k_repack_q5k_q6fmt_soa16_sm70 (mode=2)
;   mode=1 (Q5K_SOA16):       6+6+4 5-bit in R48..R50, R51 = half==0 ? sc_32 : bias_32
;   mode=2 (Q5K_Q6FMT_SOA16): 5+5+5+1 6-bit in R48..R50, R51 = half==0 ? sc_64 : bias_64
%macro P1_DEFINE_REPACK_Q5K_SOA16 2
align 256
%1:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm64 (0..M/64-1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; kt (0..K/32-1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_soa16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_raw_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)              ; K

    S_SHF_R_U32_I       R9,  R8, 5, CTRL_WAIT(7, 1)         ; K_tiles = K >> 5
    S_SHF_R_U32_I       R10, R8, 8, CTRL_ALU(1)             ; K_sb    = K >> 8
    S_SHF_R_U32_I       R12, R0, 1, CTRL_ALU(1)             ; row_in_64 (0..63)
    S_LOP3_I            R13, R0, 1, LOP3_AND, CTRL_ALU(1)   ; half (0..1)
    S_SHF_R_U32_I       R16, R2, 3, CTRL_ALU(1)             ; sb_in_row = kt >> 3
    S_LOP3_I            R17, R2, 7, LOP3_AND, CTRL_ALU(6)   ; sub32 = kt & 7

    S_IMAD_R            R11, R1, R9, R2, CTRL_ALU(1)        ; subtile_idx = bm64*K_tiles + kt
    S_IMAD_I            R14, R1, 64, R12, CTRL_ALU(6)       ; m_glob = bm64*64 + row_in_64
    S_IMAD_WIDE_U32_I   R4,  R11, 2048, R4, CTRL_ALU(1)
    S_IMAD_R            R18, R14, R10, R16, CTRL_ALU(6)     ; sb_idx = m_glob*K_sb + sb_in_row
    S_IMAD_WIDE_U32_I   R4,  R0,  16,   R4, CTRL_ALU(1)     ; dst_ptr = dst + subtile*2048 + tid*16

    S_SHF_R_U32_I       R22, R17, 1, CTRL_ALU(1)            ; chunk64 = sub32 >> 1
    S_LOP3_I            R23, R17, 1, LOP3_AND, CTRL_ALU(1)  ; b0
    S_LOP3_I            R24, R17, 2, LOP3_AND, CTRL_ALU(1)  ; b1
    S_LOP3_I            R25, R17, 4, LOP3_AND, CTRL_ALU(6)  ; b2

    S_ISETP_U32_I       CMP_EQ, P1, R13, 0, CTRL_ALU(1)     ; P1 = (half == 0)
    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)     ; P4 = (sub32 & 1) != 0
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)     ; P5 = (sub32 & 2) != 0
    S_ISETP_U32_I       CMP_NE, P6, R25, 0, CTRL_YLD(13)    ; P6 = (sub32 & 4) != 0

    ; blk_ptr (R20:R21) = src_raw_va + sb_idx * 176
    S_IMAD_WIDE_U32_I   R20, R18, 176, R6, CTRL_ALU(6)
    S_SHL_I             R24, R13, 4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R24, 1, R20, CTRL_ALU(6)       ; qh_ptr (+16)
    S_SHL_I             R26, R22, 5, CTRL_ALU(1)
    S_SHL_I             R27, R13, 4, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R27, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R26, R26, 1, R20, CTRL_ALU(6)       ; qs_ptr (+48)

    S_LDG_E_128_EF      R28, R20, 0,  CTRL_WR(0, 1)
    S_LDG_E_128_EF      R32, R24, 16, CTRL_WR(1, 1)
    S_LDG_E_128_EF      R36, R26, 48, CTRL_WR(2, 2)

    S_F16_TO_F32_H0     R40, R28, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R41, R28, CTRL_ALU(9)

    S_SHF_R_U32_I       R42, R29, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R30, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R31, 16, CTRL_ALU(6)
    S_SEL_R             R29, R42, R29, P5, CTRL_ALU(1)
    S_SEL_R             R30, R43, R30, P5, CTRL_ALU(1)
    S_SEL_R             R31, R44, R31, P5, CTRL_ALU(6)

    S_LOP3_I            R42, R29, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R43, R30, 63, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R29, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R30, 8,  CTRL_ALU(6)
    S_LOP3_I            R44, R44, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R45, R45, 63, LOP3_AND, CTRL_ALU(1)

    S_LOP3_I            R46, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R58, R29, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R31, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R30, 2,  CTRL_ALU(6)
    S_LOP3_I            R58, R58, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R47, R47, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R46, R46, R58, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R47, R47, R59, LOP3_OR, CTRL_ALU(1)

    S_SHF_R_U32_I       R56, R31, 8,  CTRL_ALU(1)
    S_SHF_R_U32_I       R58, R29, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R57, R31, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R59, R30, 10, CTRL_ALU(6)
    S_LOP3_I            R56, R56, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R58, R58, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R57, R57, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R59, R59, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R56, R56, R58, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R57, R57, R59, LOP3_OR, CTRL_ALU(6)

    S_SEL_R             R42, R46, R42, P6, CTRL_ALU(1)
    S_SEL_R             R43, R47, R43, P6, CTRL_ALU(1)
    S_SEL_R             R44, R56, R44, P6, CTRL_ALU(1)
    S_SEL_R             R45, R57, R45, P6, CTRL_ALU(6)
    S_SEL_R             R42, R44, R42, P4, CTRL_ALU(1)
    S_SEL_R             R43, R45, R43, P4, CTRL_ALU(6)

    S_LOP3_I            R42, R42, P1_F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R43, R43, P1_F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R42, R42, P1_F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R43, R43, P1_F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FMUL_R            R42, R42, R40, CTRL_ALU(1)
    S_FMUL_R            R43, R43, R41, CTRL_ALU(6)
    S_FSUB_R            R43, RZ,  R43, CTRL_ALU(6)

%if %2 == 2
    ; Q5K_Q6FMT_SOA16: sc_64 = 64*scale, bias_64 = fmaf(-64, scale, -min)
    S_FMUL_I            R44, R42, 0x42800000, CTRL_ALU(1)
    S_FFMA_I            R45, R42, 0xc2800000, R43, CTRL_ALU(6)
%else
    ; Q5K_SOA16: sc_32 = 32*scale, bias_32 = fmaf(-32, scale, -min)
    S_FMUL_I            R44, R42, 0x42000000, CTRL_ALU(1)
    S_FFMA_I            R45, R42, 0xc2000000, R43, CTRL_ALU(6)
%endif
    ; W3 (R51) = (half == 0) ? sc : bias  -> 1x SHFL.BFLY(1) recovers both!
    S_SEL_R             R51, R44, R45, P1, CTRL_ALU(1)

    ; Wait bar 1|2 (R32..R35 = qh, R36..R39 = qs)
    S_SHF_R_U32_I       R44, R36, 4, CTRL_WAIT(6, 1)
    S_SHF_R_U32_I       R45, R37, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R38, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R39, 4, CTRL_ALU(6)
    S_SEL_R             R36, R44, R36, P4, CTRL_ALU(1)
    S_SEL_R             R37, R45, R37, P4, CTRL_ALU(1)
    S_SEL_R             R38, R46, R38, P4, CTRL_ALU(1)
    S_SEL_R             R39, R47, R39, P4, CTRL_ALU(1)

    S_SHF_R_U32_I       R44, R32, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 1, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P4, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P4, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P4, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P4, CTRL_ALU(6)
    S_SHF_R_U32_I       R44, R32, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 2, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P5, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P5, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P5, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P5, CTRL_ALU(6)
    S_SHF_R_U32_I       R44, R32, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 4, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P6, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P6, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P6, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P6, CTRL_ALU(6)

    S_LOP3_I            R36, R36, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R32, RZ, 28, R32, CTRL_ALU(1)
    S_SHF_R_U32_2R      R33, RZ, 28, R33, CTRL_ALU(1)
    S_SHF_R_U32_2R      R34, RZ, 28, R34, CTRL_ALU(1)
    S_SHF_R_U32_2R      R35, RZ, 28, R35, CTRL_ALU(6)
    S_LOP3_3I           R36, R32, 0x10101010, R36, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R37, R33, 0x10101010, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R38, R34, 0x10101010, R38, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R39, R35, 0x10101010, R39, LOP3_AB_OR_C, CTRL_ALU(6)

    S_MOV_I             R48, 0, CTRL_ALU(1)
    S_MOV_I             R49, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(6)
%if %2 == 2
    ; 5+5+5+1 6-bit layout (bit 5 = 0; q15 split 2+2+2 into [31:30] of R48..R50)
    P1_PACK_FIELD       R48, R36,  0,  0, 6, R44
    P1_PACK_FIELD       R48, R36,  8,  6, 6, R44
    P1_PACK_FIELD       R48, R36, 16, 12, 6, R44
    P1_PACK_FIELD       R48, R36, 24, 18, 6, R44
    P1_PACK_FIELD       R48, R37,  0, 24, 6, R44
    P1_PACK_FIELD       R48, R39, 24, 30, 2, R44
    P1_PACK_FIELD       R49, R37,  8,  0, 6, R44
    P1_PACK_FIELD       R49, R37, 16,  6, 6, R44
    P1_PACK_FIELD       R49, R37, 24, 12, 6, R44
    P1_PACK_FIELD       R49, R38,  0, 18, 6, R44
    P1_PACK_FIELD       R49, R38,  8, 24, 6, R44
    P1_PACK_FIELD       R49, R39, 26, 30, 2, R44
    P1_PACK_FIELD       R50, R38, 16,  0, 6, R44
    P1_PACK_FIELD       R50, R38, 24,  6, 6, R44
    P1_PACK_FIELD       R50, R39,  0, 12, 6, R44
    P1_PACK_FIELD       R50, R39,  8, 18, 6, R44
    P1_PACK_FIELD       R50, R39, 16, 24, 6, R44
    P1_PACK_FIELD       R50, R39, 28, 30, 2, R44
%else
    ; 6+6+4 5-bit layout (R48: q0..q5 @ 0..25, R49: q6..q11 @ 0..25, R50: q12..q15 @ 3,8,13,18!)
    P1_PACK_FIELD       R48, R36,  0,  0, 5, R44
    P1_PACK_FIELD       R48, R36,  8,  5, 5, R44
    P1_PACK_FIELD       R48, R36, 16, 10, 5, R44
    P1_PACK_FIELD       R48, R36, 24, 15, 5, R44
    P1_PACK_FIELD       R48, R37,  0, 20, 5, R44
    P1_PACK_FIELD       R48, R37,  8, 25, 5, R44
    P1_PACK_FIELD       R49, R37, 16,  0, 5, R44
    P1_PACK_FIELD       R49, R37, 24,  5, 5, R44
    P1_PACK_FIELD       R49, R38,  0, 10, 5, R44
    P1_PACK_FIELD       R49, R38,  8, 15, 5, R44
    P1_PACK_FIELD       R49, R38, 16, 20, 5, R44
    P1_PACK_FIELD       R49, R38, 24, 25, 5, R44
    P1_PACK_FIELD       R50, R39,  0,  3, 5, R44
    P1_PACK_FIELD       R50, R39,  8,  8, 5, R44
    P1_PACK_FIELD       R50, R39, 16, 13, 5, R44
    P1_PACK_FIELD       R50, R39, 24, 18, 5, R44
%endif

    S_STG_E_128         R4, 0, R48, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
%endmacro

P1_DEFINE_REPACK_Q5K_SOA16 k_repack_q5k_soa16_sm70, 1
P1_DEFINE_REPACK_Q5K_SOA16 k_repack_q5k_q6fmt_soa16_sm70, 2

align 256
k_repack_q6k_soa16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)

    S_SHF_R_U32_I       R9,  R8, 5, CTRL_WAIT(7, 1)
    S_SHF_R_U32_I       R10, R8, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R0, 1, CTRL_ALU(1)
    S_LOP3_I            R13, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R16, R2, 3, CTRL_ALU(1)
    S_LOP3_I            R17, R2, 7, LOP3_AND, CTRL_ALU(6)

    S_IMAD_R            R11, R1, R9, R2, CTRL_ALU(1)
    S_IMAD_I            R14, R1, 64, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R11, 2048, R4, CTRL_ALU(1)
    S_IMAD_R            R18, R14, R10, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R0,  16,   R4, CTRL_ALU(1)

    S_SHF_R_U32_I       R22, R17, 2, CTRL_ALU(1)
    S_LOP3_I            R23, R17, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R24, R23, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R23, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R25, 0, CTRL_YLD(13)

    S_SHL_I             R27, R13, 4, CTRL_ALU(1)
    S_SHL_I             R24, R24, 5, CTRL_ALU(6)
    S_IMAD_I            R24, R22, 64, R24, CTRL_ALU(6)
    S_IADD3_R           R24, R24, R27, RZ, CTRL_ALU(1)
    S_IMAD_I            R25, R22, 32, R27, CTRL_ALU(6)
    S_IADD3_I           R25, R25, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R26, R17, 2, R13, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 192, RZ, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R20, R18, 210, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R26, 1, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R24, 1, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R25, 1, R20, CTRL_ALU(6)

    S_LDG_E_U16_EF      R28, R20, 208, CTRL_WR(0, 1)
    S_LDG_E_S8_EF       R29, R30, 0,   CTRL_WR(0, 1)

    S_LDG_E_U16_EF      R36, R40,  0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R44, R40,  2, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R37, R40,  4, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R45, R40,  6, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R38, R40,  8, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R46, R40, 10, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R39, R40, 12, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R47, R40, 14, CTRL_WR(1, 2)

    S_PRMT_I            R36, R36, 0x5410, R44, CTRL_WAIT(2, 1)
    S_PRMT_I            R37, R37, 0x5410, R45, CTRL_ALU(1)
    S_PRMT_I            R38, R38, 0x5410, R46, CTRL_ALU(1)
    S_PRMT_I            R39, R39, 0x5410, R47, CTRL_ALU(1)

    S_LDG_E_U16_EF      R32, R42,  0, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R44, R42,  2, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R33, R42,  4, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R45, R42,  6, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R34, R42,  8, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R46, R42, 10, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R35, R42, 12, CTRL_WR(2, 1)
    S_LDG_E_U16_EF      R47, R42, 14, CTRL_WR(2, 2)

    S_F16_TO_F32_H0     R28, R28, CTRL_WAIT(1, 9)
    S_LOP3_I            R29, R29, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R29, R29, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R29, R29, P1_F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R29, R29, P1_F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R29, R29, R28, CTRL_ALU(6)
    S_FMUL_I            R51, R29, 0x42800000, CTRL_ALU(1)   ; W3 = 64.0f * d * sc_i8

    S_PRMT_I            R32, R32, 0x5410, R44, CTRL_WAIT(4, 1)
    S_PRMT_I            R33, R33, 0x5410, R45, CTRL_ALU(1)
    S_PRMT_I            R34, R34, 0x5410, R46, CTRL_ALU(1)
    S_PRMT_I            R35, R35, 0x5410, R47, CTRL_ALU(6)

    S_SHF_R_U32_I       R44, R36, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R37, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R38, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R39, 4, CTRL_ALU(6)
    S_SEL_R             R36, R44, R36, P1, CTRL_ALU(1)
    S_SEL_R             R37, R45, R37, P1, CTRL_ALU(1)
    S_SEL_R             R38, R46, R38, P1, CTRL_ALU(1)
    S_SEL_R             R39, R47, R39, P1, CTRL_ALU(1)

    S_SHF_R_U32_I       R44, R32, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 2, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P2, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P2, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P2, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P2, CTRL_ALU(6)
    S_SHF_R_U32_I       R44, R32, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R45, R33, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R46, R34, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R47, R35, 4, CTRL_ALU(6)
    S_SEL_R             R32, R44, R32, P1, CTRL_ALU(1)
    S_SEL_R             R33, R45, R33, P1, CTRL_ALU(1)
    S_SEL_R             R34, R46, R34, P1, CTRL_ALU(1)
    S_SEL_R             R35, R47, R35, P1, CTRL_ALU(6)

    S_LOP3_I            R36, R36, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R39, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_2R      R32, RZ, 28, R32, CTRL_ALU(1)
    S_SHF_R_U32_2R      R33, RZ, 28, R33, CTRL_ALU(1)
    S_SHF_R_U32_2R      R34, RZ, 28, R34, CTRL_ALU(1)
    S_SHF_R_U32_2R      R35, RZ, 28, R35, CTRL_ALU(6)
    S_LOP3_3I           R36, R32, 0x30303030, R36, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R37, R33, 0x30303030, R37, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R38, R34, 0x30303030, R38, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R39, R35, 0x30303030, R39, LOP3_AB_OR_C, CTRL_ALU(6)

    S_MOV_I             R48, 0, CTRL_ALU(1)
    S_MOV_I             R49, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(6)
    P1_PACK_FIELD       R48, R36,  0,  0, 6, R44
    P1_PACK_FIELD       R48, R36,  8,  6, 6, R44
    P1_PACK_FIELD       R48, R36, 16, 12, 6, R44
    P1_PACK_FIELD       R48, R36, 24, 18, 6, R44
    P1_PACK_FIELD       R48, R37,  0, 24, 6, R44
    P1_PACK_FIELD       R48, R39, 24, 30, 2, R44
    P1_PACK_FIELD       R49, R37,  8,  0, 6, R44
    P1_PACK_FIELD       R49, R37, 16,  6, 6, R44
    P1_PACK_FIELD       R49, R37, 24, 12, 6, R44
    P1_PACK_FIELD       R49, R38,  0, 18, 6, R44
    P1_PACK_FIELD       R49, R38,  8, 24, 6, R44
    P1_PACK_FIELD       R49, R39, 26, 30, 2, R44
    P1_PACK_FIELD       R50, R38, 16,  0, 6, R44
    P1_PACK_FIELD       R50, R38, 24,  6, 6, R44
    P1_PACK_FIELD       R50, R39,  0, 12, 6, R44
    P1_PACK_FIELD       R50, R39,  8, 18, 6, R44
    P1_PACK_FIELD       R50, R39, 16, 24, 6, R44
    P1_PACK_FIELD       R50, R39, 28, 30, 2, R44

    S_STG_E_128         R4, 0, R48, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; SECTION 2: 256(N) x 128(M) 8-WARP SMEM PRECOMPUTE, STAGE-0 PROLOGUES & K-LOOPS
;   SMEM Stage layout (stride 0x6100, 2 stages = 0xC200 <= 0xC400, 0x11 64KB):
;     SMEM_A (X[256, 32] FP16): [0x0000..0x407F], 8 K=4 slices, stride 0x810
;     SMEM_B (W[128, 32] FP16): [0x4080..0x60FF], 8 K=4 slices, stride 0x410
;   Warp partitioning (256 threads = 8 warps):
;     warp = tid >> 5 (0..7), lane = tid & 31
;     warp_n = warp >> 1 (0..3 -> 64 rows X each), warp_m = warp & 1 (0..1)
;     sub_tile = (tid >> 5) & 1 (warps 0,2,4,6 on SMSPs 0,2; 1,3,5,7 on SMSPs 1,3)
;     ltid     = ((tid >> 1) & 0x60) | (tid & 0x1f) (0..127, 100% coalesced!)
; ============================================================================

; Compute SMEM base offsets from R211 (tid) -> R220..R225:
;   R220 = sts_A0, R221 = sts_B0_q (quant), R222 = lds_A0, R223 = lds_B0,
;   R224 = row_g (0..63), R225 = k_chunk (0..3)
; Also outputs R212 = sts_B0_f16 (coalesced F16 B store offset) for F16 / Mixed!
; args: is_dual (0=single 256x128 wm_stride 0x200; 1=dual 256x(64+64) wm_stride 0x100)
; Clobbers R232..R241 only!
%macro P1_PRECOMP_SMEM_256x128 1
    ; --- 1. SMEM_A sts_A0 (R220), row_g (R224), k_chunk (R225) ---
    S_LOP3_I            R225, R211, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk = tid & 3
    S_SHF_R_U32_I       R232, R211, 2, CTRL_ALU(6)                  ; u = tid >> 2 (0..63)

    S_LOP3_I            R233, R232, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R234, R232, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, R232, 2, CTRL_ALU(6)
    S_LOP3_I            R234, R234, 1, LOP3_AND, CTRL_ALU(1)        ; u1
    S_LOP3_I            R235, R235, 1, LOP3_AND, CTRL_ALU(1)        ; u2
    S_LOP3_I            R236, R232, 0x39, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R237, R232, 0x3c, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R224, R234, 4, R236, CTRL_ALU(1)
    S_IMAD_I            R238, R233, 2, R237, CTRL_ALU(6)
    S_IMAD_I            R224, R235, 2, R224, CTRL_ALU(1)            ; row_g (0..63)
    S_IADD3_R           R238, R238, R234, RZ, CTRL_ALU(6)           ; sts_slot_A (0..63)
    S_SHL_I             R238, R238, 3, CTRL_ALU(6)                  ; sts_slot_A * 8
    S_IMAD_I            R220, R225, 0x1020, R238, CTRL_ALU(1)       ; sts_A0

    ; --- 2. SMSP-isolated sub_tile & ltid ---
    S_SHF_R_U32_I       R232, R211, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R233, R211, 1, CTRL_ALU(1)
    S_LOP3_I            R234, R211, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R232, R232, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0..1)
    S_LOP3_3I           R233, R233, 0x60, R234, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid (0..127)

    ; --- 2a. Quant SOA16 sts_B0_q (R221) = 0x4080 + sub_tile*0x200 + half*0x1040 + sts_slot_q*8 ---
    S_SHF_R_U32_I       R234, R233, 1, CTRL_ALU(1)                  ; row_ld (0..63)
    S_LOP3_I            R235, R233, 1, LOP3_AND, CTRL_ALU(6)        ; half (0..1)
    S_LOP3_I            R236, R234, 1, LOP3_AND, CTRL_ALU(1)        ; r0
    S_SHF_R_U32_I       R237, R234, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R238, R234, 2, CTRL_ALU(1)
    S_LOP3_I            R239, R234, 0x38, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R237, R237, 1, LOP3_AND, CTRL_ALU(1)        ; r1
    S_LOP3_I            R238, R238, 1, LOP3_AND, CTRL_ALU(6)        ; r2
    S_IMAD_I            R239, R237, 4, R239, CTRL_ALU(6)
    S_IMAD_I            R239, R236, 2, R239, CTRL_ALU(6)
    S_IADD3_R           R239, R239, R238, RZ, CTRL_ALU(6)           ; sts_slot_q
    S_SHL_I             R239, R239, 3, CTRL_ALU(6)
    S_IMAD_I            R221, R232, 0x200, R239, CTRL_ALU(6)
    S_IMAD_I            R221, R235, 0x1040, R221, CTRL_ALU(6)
    S_IADD3_I           R221, R221, 0x4080, RZ, CTRL_ALU(1)         ; sts_B0_q

    ; --- 2b. Coalesced F16 sts_B0_f16 (R212) = 0x4080 + sub_tile*0x200 + k_chunk_w*0x820 + sts_slot_w0*8 ---
    S_LOP3_I            R234, R233, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk_w = ltid & 3
    S_SHF_R_U32_I       R235, R233, 2, CTRL_ALU(6)                  ; uw = ltid >> 2 (0..31)
    S_LOP3_I            R236, R235, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R237, R235, 1, CTRL_ALU(1)
    S_LOP3_I            R238, R235, 0x1c, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R237, R237, 1, LOP3_AND, CTRL_ALU(6)        ; u1
    S_IMAD_I            R238, R236, 2, R238, CTRL_ALU(6)
    S_IADD3_R           R238, R238, R237, RZ, CTRL_ALU(6)           ; sts_slot_w0 (0..31)
    S_SHL_I             R238, R238, 3, CTRL_ALU(6)
    S_IMAD_I            R212, R232, 0x200, R238, CTRL_ALU(6)
    S_IMAD_I            R212, R234, 0x820, R212, CTRL_ALU(6)
    S_IADD3_I           R212, R212, 0x4080, RZ, CTRL_ALU(1)         ; sts_B0_f16

    ; --- 3. SMEM LDS offsets: lds_A0 (R222), lds_B0 (R223) ---
    S_SHF_R_U32_I       R234, R211, 6, CTRL_ALU(1)                  ; warp_n = tid >> 6 (0..3)
    S_SHF_R_U32_I       R235, R211, 5, CTRL_ALU(1)
    S_LOP3_I            R236, R211, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_LOP3_I            R235, R235, 1, LOP3_AND, CTRL_ALU(1)        ; warp_m = (tid >> 5) & 1
    S_SHF_R_U32_I       R237, R236, 1, CTRL_ALU(1)                  ; lane >> 1
    S_LOP3_I            R238, R236, 7, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R239, R236, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R240, R237, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R241, R237, 12, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R238, R238, R240, LOP3_OR, CTRL_ALU(1)      ; idx_A (0..15)
    S_LOP3_R            R239, R239, R241, LOP3_OR, CTRL_ALU(6)      ; idx_B (0..15)
    S_SHL_I             R238, R238, 4, CTRL_ALU(1)
    S_SHL_I             R239, R239, 4, CTRL_ALU(6)
    S_IMAD_I            R222, R234, 0x200, R238, CTRL_ALU(1)        ; lds_A0
%if %1 == 0
    S_IMAD_I            R223, R235, 0x200, R239, CTRL_ALU(6)        ; single 256x128: wm*0x200
%else
    S_IMAD_I            R223, R235, 0x100, R239, CTRL_ALU(6)        ; dual 256x(64+64): wm*0x100
%endif
    S_IADD3_I           R223, R223, 0x4080, RZ, CTRL_ALU(6)         ; lds_B0
%endmacro

; Non-interleaved Stage-0 Prologue 4-weight FFMA + F2F + PRMT helper
; args: s0..s3, sc, bias, out0, out1 (clobbers s0..s3; uses XU bars 0..3)
%macro P1_P0_FFMA4_PACK 8
    S_FFMA_R            %1, %1, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %2, %2, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %3, %3, %5, %6, CTRL_ALU(1)
    S_FFMA_R            %4, %4, %5, %6, CTRL_ALU(6)
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %7, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %8, %3, 0x5410, %4, CTRL_WAIT(12, 6)
%endmacro

; Stage-0 Prologue unpack 16 weights from Q5K_SOA16 (R144..R146 + sc=R156, bias=R157) -> R148..R155
%macro P1_P0_UNPACK_Q5K 0
    ; q0..q3 -> R148, R149
    S_SHF_R_U32_2R      R232, RZ, 14, R144, CTRL_ALU(1)
    S_SHF_R_U32_2R      R233, RZ, 19, R144, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 24, R144, CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 29, R144, CTRL_ALU(6)
    S_LOP3_3I           R232, R232, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R233, R233, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R232, R233, R234, R235, R156, R157, R148, R149
    ; q4..q7 -> R150, R151
    S_SHF_R_U32_I       R232, R144, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R233, R144, 7, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 14, R145, CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 19, R145, CTRL_ALU(6)
    S_LOP3_3I           R232, R232, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R233, R233, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R232, R233, R234, R235, R156, R157, R150, R151
    ; q8..q11 -> R152, R153
    S_SHF_R_U32_2R      R232, RZ, 24, R145, CTRL_ALU(1)
    S_SHF_R_U32_2R      R233, RZ, 29, R145, CTRL_ALU(1)
    S_SHF_R_U32_I       R234, R145, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, R145, 7, CTRL_ALU(6)
    S_LOP3_3I           R232, R232, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R233, R233, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R232, R233, R234, R235, R156, R157, R152, R153
    ; q12..q15 -> R154, R155
    S_SHF_R_U32_2R      R232, RZ, 17, R146, CTRL_ALU(1)
    S_SHF_R_U32_2R      R233, RZ, 22, R146, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 27, R146, CTRL_ALU(1)
    S_MOV_R             R235, R146, CTRL_ALU(6)
    S_LOP3_3I           R232, R232, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R233, R233, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007c0000, R202, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R232, R233, R234, R235, R156, R157, R154, R155
%endmacro

; Stage-0 Prologue unpack 16 weights from Q6K_SOA16 / Q5K_Q6FMT_SOA16 (R144..R146 + sc=R156, bias=R157) -> R148..R155
%macro P1_P0_UNPACK_Q6K 0
    ; q0..q3 -> R148, R149
    S_SHF_R_U32_2R      R232, RZ, 15, R144, CTRL_ALU(1)
    S_SHF_R_U32_2R      R233, RZ, 21, R144, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 27, R144, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, R144, 1, CTRL_ALU(6)
    S_LOP3_3I           R232, R232, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R233, R233, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R232, R233, R234, R235, R156, R157, R148, R149
    ; q4..q7 -> R150, R151
    S_SHF_R_U32_I       R232, R144, 7, CTRL_ALU(1)
    S_SHF_R_U32_2R      R233, RZ, 15, R145, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 21, R145, CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 27, R145, CTRL_ALU(6)
    S_LOP3_3I           R232, R232, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R233, R233, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R232, R233, R234, R235, R156, R157, R150, R151
    ; q8..q11 -> R152, R153
    S_SHF_R_U32_I       R232, R145, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R233, R145, 7, CTRL_ALU(1)
    S_SHF_R_U32_2R      R234, RZ, 15, R146, CTRL_ALU(1)
    S_SHF_R_U32_2R      R235, RZ, 21, R146, CTRL_ALU(6)
    S_LOP3_3I           R232, R232, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R233, R233, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R232, R233, R234, R235, R156, R157, R152, R153
    ; q12..q15 -> R154, R155
    S_SHF_R_U32_2R      R232, RZ, 27, R146, CTRL_ALU(1)
    S_SHF_R_U32_I       R233, R146, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R234, R146, 7, CTRL_ALU(1)
    S_SHF_R_U32_I       R235, R144, 13, CTRL_ALU(1)
    S_SHF_R_U32_I       R236, R145, 11, CTRL_ALU(1)
    S_SHF_R_U32_I       R237, R146, 9,  CTRL_ALU(6)
    S_LOP3_3I           R232, R232, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R233, R233, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R234, R234, 0x007e0000, R202, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R235, R235, 0x00060000, R202, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R235, R236, 0x00180000, R235, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R235, R237, 0x00600000, R235, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R232, R233, R234, R235, R156, R157, R154, R155
%endmacro

; Stage-0 Prologue X Load (with one-time @!P3..@!P6 OOB zeroing!) + W Load + STS Stage 0 + BAR + Slice 0 LDS!
; Inputs:
;   R192:193 = X_ptr (row n0, k_start), R194:195 = W0_ptr, R196:197 = W1_ptr (F16/MXU)
;   R198 = 64*ldX, R199 = (-192*ldX + 64) u32, R200 = W0_step (MXU), R201 = R_pmask
;   R202 = 1.0f, R203 = 1
;   R204 = sts_A0, R205 = sts_B0, R206 = lds_A0, R207 = lds_B0, R209 = sts_B2 (MXU)
;   P1 = half0 (Q5K)
;   R210 = k_steps - 1 (remaining iters after Stage 0!)
; args: %1 = mode (0=F16, 1=Q5K, 2=Q6K, 3=MXU), %2 = B1_OFF (0x100 or 0x200)
%macro P1_PROLOGUE_STAGE0_256x128 2
    ; Unpack X bounds predicates P3..P6 from R201 byte 0!
    P1_S_R2P            R201, 0x78, CTRL_YLD(12)

    ; Zero OOB X staging registers ONCE (predicated LDG inside K-loop leaves them 0 forever!)
    S_MOV_I             R128, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R129, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R130, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R131, 0, CTRL_ALU(1), PRED_NP3
    S_MOV_I             R132, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R133, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R134, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R135, 0, CTRL_ALU(1), PRED_NP4
    S_MOV_I             R136, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R137, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R138, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R139, 0, CTRL_ALU(1), PRED_NP5
    S_MOV_I             R140, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R141, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R142, 0, CTRL_ALU(1), PRED_NP6
    S_MOV_I             R143, 0, CTRL_ALU(6), PRED_NP6

    ; Walk single X pointer R192:193 across X0, X1, X2, X3 -> bar 0 (rd=5 before each step!)
    P1_S_LDG_E_128_CG   R128, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 6)
    P1_S_LDG_E_128_CG   R132, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 6)
    P1_S_LDG_E_128_CG   R136, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 6)
    P1_S_LDG_E_128_CG   R140, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    P1_S_IADD3_CARRY_R  R192, P2, R192, R199, RZ, CTRL_WAIT(32, 6)
    P1_S_IADD3_X_I      R193, R193, -1, RZ, P2, CTRL_ALU(6)

%if %1 == 0
    ; F16: 2x coalesced LDG.E.128 -> R148..R155 (bar 1)
    P1_S_LDG_E_128_CG   R148, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    P1_S_LDG_E_128_CG   R152, R196, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R194, R203, 64, R194, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R196, R203, 64, R196, CTRL_ALU(6)
    ; Store X -> Stage 0 (wait bar 0) & W -> Stage 0 (wait bar 1)
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 1)
    S_STS_64            R205, 0x000, R148, CTRL_RD_WAIT(5, 2, 1)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1)
    S_STS_64            R205, 0x100, R152, CTRL_RD(5, 1)
    S_STS_64            R205, 0x510, R154, CTRL_RD(5, 2)
%elif %1 == 1
    ; Q5K_SOA16: 1x coalesced LDG.E.128.EF -> R144..R147 (bar 1)
    S_LDG_E_128_EF      R144, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R194, R203, 2048, R194, CTRL_WAIT(32, 1)
    ; Store X -> Stage 0 first (wait bar 0 -> frees bar 0 for P1_P0_UNPACK_Q5K!)
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 2)
    ; Wait W (bar 1), 1x SHFL.BFLY(1) -> sc=R156, bias=R157
    S_SHFL_BFLY         R158, R147, 1, CTRL_WR_WAIT(1, 2, 4)
    S_SEL_R             R156, R147, R158, P1, CTRL_WAIT(2, 1)
    S_SEL_R             R157, R158, R147, P1, CTRL_ALU(6)
    P1_P0_UNPACK_Q5K
    S_STS_64            R205, 0x000, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1)
    S_STS_64            R205, 0x820, R152, CTRL_RD(5, 1)
    S_STS_64            R205, 0xc30, R154, CTRL_RD(5, 2)
%elif %1 == 2
    ; Q6K_SOA16: 1x coalesced LDG.E.128.EF -> R144..R147 (bar 1, 0 SHFL!)
    S_LDG_E_128_EF      R144, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R194, R203, 2048, R194, CTRL_WAIT(32, 1)
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 2)
    S_MOV_R             R156, R147, CTRL_WAIT(2, 1)
    S_FMUL_I            R157, R147, P1_F32_NEG_1P5, CTRL_ALU(6)
    P1_P0_UNPACK_Q6K
    S_STS_64            R205, 0x000, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1)
    S_STS_64            R205, 0x820, R152, CTRL_RD(5, 1)
    S_STS_64            R205, 0xc30, R154, CTRL_RD(5, 2)
%else
    ; MXU (Unified Mixed): unpack W preds P3=is_f16, P4=is_q5, P5=half0 from R201.B1!
    P1_S_R2P_B1         R201, 0x38, CTRL_YLD(12)
    S_LDG_E_128_EF      R144, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_NP3
    P1_S_LDG_E_128_CG   R148, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P3
    P1_S_LDG_E_128_CG   R152, R196, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R194, R203, R200, R194, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R196, R203, 64,   R196, CTRL_ALU(1)
    ; Store X -> Stage 0 first (wait bar 0 -> clears bar 0!)
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 1, 1)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 2)
    ; Wait W (bar 1); F16 warps (P3) skip quant unpack completely!
    S_BRA               %%mxu_p0_wsts, PRED_P3, CTRL_WAIT(2, 5)
    S_SHFL_BFLY         R158, R147, 1, CTRL_WR(1, 1)
    S_FMUL_I            R159, R147, P1_F32_NEG_1P5, CTRL_ALU(4)
    S_SEL_R             R156, R147, R158, P5, CTRL_WAIT(2, 1)
    S_SEL_R             R157, R158, R147, P5, CTRL_ALU(6)
    S_SEL_R             R156, R156, R147, P4, CTRL_ALU(1)
    S_SEL_R             R157, R157, R159, P4, CTRL_ALU(6)
    P1_P0_UNPACK_Q6K
%%mxu_p0_wsts:
    S_STS_64            R205, 0x000, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1)
    S_STS_64            R209, 0x000, R152, CTRL_RD(5, 1)
    S_STS_64            R209, 0x410, R154, CTRL_RD(5, 2)
%endif

    ; Wait all STS.64 (bar 5), sync CTA, flip STS -> Stage 1, set R208 = +0x6100, load Slice 0 LDS!
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_MOV_I             R208, P1_STAGE_STRIDE, CTRL_ALU(6)
    S_IADD3_R           R204, R204, R208, RZ, CTRL_ALU(1)
    S_IADD3_R           R205, R205, R208, RZ, CTRL_ALU(1)
%if %1 == 3
    S_IADD3_R           R209, R209, R208, RZ, CTRL_ALU(1)
%endif
    S_LDS_128           R160, R206, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R168, R207, 0x000, CTRL_WR(2, 1)
    S_LDS_128           R164, R206, 0x100, CTRL_WR(2, 1)
    S_LDS_128           R172, R207, (%2),  CTRL_WR(2, 2)
%endmacro

; Auto-scheduled strict STEP0/STEP2-only 256x128 K-loop (F16): 579 insts (9.05 KiB)
%macro P1_KLOOP_256x128_F16 2
    ; args: %1 = B1_OFF (0x100 single, 0x200 dual), %2 = loop_label
%2:
    ; ---- Slice 0 ----
    S_HMMA_884_F32_RC 0,   0, 160, 168,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    P1_S_R2P            R201, 0x78, CTRL_ALU(1) ; R2P_X c=1
    S_HMMA_884_F32_RC 1,   2, 160, 168,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 160, 168,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISUB_R            R208, RZ, R208, CTRL_ALU(1) ; NEG_DELTA c=5
    S_HMMA_884_F32_RC 3,   6, 160, 168,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 162, 168,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R176, R206, 0x810, CTRL_WR_WAIT(3, 16, 1) ; LDS_S1_A0 c=9
    S_HMMA_884_F32_RC 1,  10, 162, 168,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 162, 168,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R184, R207, 0x410, CTRL_WR(3, 1) ; LDS_S1_B0 c=13
    S_HMMA_884_F32_RC 3,  14, 162, 168,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 164, 168,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R180, R206, 0x910, CTRL_WR(3, 1) ; LDS_S1_A1 c=17
    S_HMMA_884_F32_RC 1,  18, 164, 168,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 164, 168,  20, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R188, R207, (0x410 + %1), CTRL_WR(3, 1) ; LDS_S1_B1 c=21
    S_HMMA_884_F32_RC 3,  22, 164, 168,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 166, 168,  24, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_LDG_E_128_CG   R128, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 1), PRED_P3 ; LDG_X0 c=25
    S_HMMA_884_F32_RC 1,  26, 166, 168,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 166, 168,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 166, 168,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 166, 170,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 166, 170,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 166, 170,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 166, 170,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 164, 170,  48, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 1) ; X_STEP1 c=41
    S_HMMA_884_F32_RC 1,  50, 164, 170,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 164, 170,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 164, 170,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 162, 170,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 162, 170,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 162, 170,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_LDG_E_128_CG   R132, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 1), PRED_P4 ; LDG_X1 c=53
    S_HMMA_884_F32_RC 3,  46, 162, 170,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 160, 170,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 160, 170,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 160, 170,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 160, 170,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 160, 172,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 160, 172,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 160, 172,  68, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 1) ; X_STEP2 c=69
    S_HMMA_884_F32_RC 3,  70, 160, 172,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 162, 172,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 162, 172,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 162, 172,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 162, 172,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 164, 172,  80, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_LDG_E_128_CG   R136, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 1), PRED_P5 ; LDG_X2 c=81
    S_HMMA_884_F32_RC 1,  82, 164, 172,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 164, 172,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 164, 172,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 166, 172,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 166, 172,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 166, 172,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 166, 172,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 166, 174, 120, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 1) ; X_STEP3 c=97
    S_HMMA_884_F32_RC 1, 122, 166, 174, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 166, 174, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 166, 174, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 164, 174, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 164, 174, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 164, 174, 116, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_LDG_E_128_CG   R140, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 1), PRED_P6 ; LDG_X3 c=109
    S_HMMA_884_F32_RC 3, 118, 164, 174, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 162, 174, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 162, 174, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 162, 174, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 162, 174, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 160, 174,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 160, 174,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 160, 174, 100, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_IADD3_CARRY_R  R192, P2, R192, R199, RZ, CTRL_WAIT(32, 1) ; X_BACK_LO c=125
    S_HMMA_884_F32_RC 3, 102, 160, 174, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    ; ---- Slice 1 ----
    S_HMMA_884_F32_RC 0,   0, 176, 184,   0, (CTRL_WAIT(8, 1) | CTRL_REUSE_AB)
    S_LDS_128           R160, R206, 0x1020, CTRL_WR_WAIT(2, 16, 1) ; LDS_S2_A0 c=129
    S_HMMA_884_F32_RC 1,   2, 176, 184,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 176, 184,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_IADD3_X_I      R193, R193, -1, RZ, P2, CTRL_ALU(1) ; X_BACK_HI c=133
    S_HMMA_884_F32_RC 3,   6, 176, 184,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 178, 184,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R168, R207, 0x820, CTRL_WR(2, 1) ; LDS_S2_B0 c=137
    S_HMMA_884_F32_RC 1,  10, 178, 184,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 178, 184,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R164, R206, 0x1120, CTRL_WR(2, 1) ; LDS_S2_A1 c=141
    S_HMMA_884_F32_RC 3,  14, 178, 184,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 180, 184,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 180, 184,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 180, 184,  20, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R172, R207, (0x820 + %1), CTRL_WR(2, 1) ; LDS_S2_B1 c=149
    S_HMMA_884_F32_RC 3,  22, 180, 184,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 182, 184,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 182, 184,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 182, 184,  28, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_LDG_E_128_CG   R148, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1) ; LDG_W0 c=157
    S_HMMA_884_F32_RC 3,  30, 182, 184,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 182, 186,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 182, 186,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 182, 186,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 182, 186,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 180, 186,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 180, 186,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 180, 186,  52, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_I   R194, R203, 64, R194, CTRL_WAIT(32, 1) ; W0_STEP c=173
    S_HMMA_884_F32_RC 3,  54, 180, 186,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 178, 186,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 178, 186,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 178, 186,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 178, 186,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 176, 186,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 176, 186,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 176, 186,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_LDG_E_128_CG   R152, R196, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1) ; LDG_W1 c=189
    S_HMMA_884_F32_RC 3,  38, 176, 186,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 176, 188,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 176, 188,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 176, 188,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 176, 188,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 178, 188,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 178, 188,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 178, 188,  76, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IMAD_WIDE_U32_I   R196, R203, 64, R196, CTRL_WAIT(32, 1) ; W1_STEP c=205
    S_HMMA_884_F32_RC 3,  78, 178, 188,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 180, 188,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 180, 188,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 180, 188,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 180, 188,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 182, 188,  88, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_I           R210, R210, -1, RZ, CTRL_ALU(1) ; K_DEC c=217
    S_HMMA_884_F32_RC 1,  90, 182, 188,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 182, 188,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 182, 188,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 182, 190, 120, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISETP_U32_I       CMP_GT, P0, R210, 0, CTRL_ALU(1) ; K_CMP c=225
    S_HMMA_884_F32_RC 1, 122, 182, 190, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 182, 190, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 182, 190, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 180, 190, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 180, 190, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 180, 190, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 180, 190, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 178, 190, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 178, 190, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 178, 190, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 178, 190, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 176, 190,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 176, 190,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 176, 190, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 176, 190, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    ; ---- Slice 2 ----
    S_HMMA_884_F32_RC 0,   0, 160, 168,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    S_LDS_128           R176, R206, 0x1830, CTRL_WR_WAIT(3, 16, 1) ; LDS_S3_A0 c=257
    S_HMMA_884_F32_RC 1,   2, 160, 168,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 160, 168,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R184, R207, 0xc30, CTRL_WR(3, 1) ; LDS_S3_B0 c=261
    S_HMMA_884_F32_RC 3,   6, 160, 168,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 162, 168,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R180, R206, 0x1930, CTRL_WR(3, 1) ; LDS_S3_A1 c=265
    S_HMMA_884_F32_RC 1,  10, 162, 168,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 162, 168,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R188, R207, (0xc30 + %1), CTRL_WR(3, 1) ; LDS_S3_B1 c=269
    S_HMMA_884_F32_RC 3,  14, 162, 168,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 164, 168,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 164, 168,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 164, 168,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 164, 168,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 166, 168,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 166, 168,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 166, 168,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 166, 168,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 166, 170,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 166, 170,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 166, 170,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 166, 170,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 164, 170,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 164, 170,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 164, 170,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 164, 170,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 162, 170,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 162, 170,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 162, 170,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 162, 170,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 160, 170,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 160, 170,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 160, 170,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 160, 170,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 160, 172,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 160, 172,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 160, 172,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 160, 172,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 162, 172,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 162, 172,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 162, 172,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 162, 172,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 164, 172,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 164, 172,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 164, 172,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 164, 172,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 166, 172,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 166, 172,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 166, 172,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 166, 172,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 166, 174, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 166, 174, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 166, 174, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 166, 174, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 164, 174, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 164, 174, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 164, 174, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 164, 174, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 162, 174, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 162, 174, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 162, 174, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 162, 174, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 160, 174,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 160, 174,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 160, 174, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 160, 174, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    ; ---- Slice 3 ----
    S_HMMA_884_F32_RC 0,   0, 176, 184,   0, (CTRL_WAIT(8, 1) | CTRL_REUSE_AB)
    S_LDS_128           R160, R206, 0x2040, CTRL_WR_WAIT(2, 16, 1) ; LDS_S4_A0 c=385
    S_HMMA_884_F32_RC 1,   2, 176, 184,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 176, 184,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R168, R207, 0x1040, CTRL_WR(2, 1) ; LDS_S4_B0 c=389
    S_HMMA_884_F32_RC 3,   6, 176, 184,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 178, 184,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R164, R206, 0x2140, CTRL_WR(2, 1) ; LDS_S4_A1 c=393
    S_HMMA_884_F32_RC 1,  10, 178, 184,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 178, 184,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R172, R207, (0x1040 + %1), CTRL_WR(2, 1) ; LDS_S4_B1 c=397
    S_HMMA_884_F32_RC 3,  14, 178, 184,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 180, 184,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 180, 184,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 180, 184,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 180, 184,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 182, 184,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 182, 184,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 182, 184,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 182, 184,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 182, 186,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 182, 186,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 182, 186,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 182, 186,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 180, 186,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 180, 186,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 180, 186,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 180, 186,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 178, 186,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 178, 186,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 178, 186,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 178, 186,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 176, 186,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 176, 186,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 176, 186,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 176, 186,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 176, 188,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 176, 188,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 176, 188,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 176, 188,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 178, 188,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 178, 188,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 178, 188,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 178, 188,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 180, 188,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 180, 188,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 180, 188,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 180, 188,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 182, 188,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 182, 188,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 182, 188,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 182, 188,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 182, 190, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 182, 190, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 182, 190, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 182, 190, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 180, 190, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 180, 190, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 180, 190, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 180, 190, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 178, 190, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 178, 190, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 178, 190, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 178, 190, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 176, 190,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 176, 190,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 176, 190, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 176, 190, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    ; ---- Slice 4 ----
    S_HMMA_884_F32_RC 0,   0, 160, 168,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    S_LDS_128           R176, R206, 0x2850, CTRL_WR_WAIT(3, 16, 1) ; LDS_S5_A0 c=513
    S_HMMA_884_F32_RC 1,   2, 160, 168,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 160, 168,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R184, R207, 0x1450, CTRL_WR(3, 1) ; LDS_S5_B0 c=517
    S_HMMA_884_F32_RC 3,   6, 160, 168,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 162, 168,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R180, R206, 0x2950, CTRL_WR(3, 1) ; LDS_S5_A1 c=521
    S_HMMA_884_F32_RC 1,  10, 162, 168,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 162, 168,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R188, R207, (0x1450 + %1), CTRL_WR(3, 1) ; LDS_S5_B1 c=525
    S_HMMA_884_F32_RC 3,  14, 162, 168,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 164, 168,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 164, 168,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 164, 168,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 164, 168,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 166, 168,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 166, 168,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 166, 168,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 166, 168,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 166, 170,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 166, 170,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 166, 170,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 166, 170,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 164, 170,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 164, 170,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 164, 170,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 164, 170,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 162, 170,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 162, 170,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 162, 170,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 162, 170,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 160, 170,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 160, 170,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 160, 170,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 160, 170,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 160, 172,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 160, 172,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 160, 172,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 160, 172,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 162, 172,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 162, 172,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 162, 172,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 162, 172,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 164, 172,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 164, 172,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 164, 172,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 164, 172,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 166, 172,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 166, 172,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 166, 172,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 166, 172,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 166, 174, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 166, 174, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 166, 174, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 166, 174, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 164, 174, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 164, 174, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 164, 174, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 164, 174, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 162, 174, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 162, 174, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 162, 174, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 162, 174, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 160, 174,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 160, 174,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 160, 174, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 160, 174, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    ; ---- Slice 5 ----
    S_HMMA_884_F32_RC 0,   0, 176, 184,   0, (CTRL_WAIT(8, 1) | CTRL_REUSE_AB)
    S_LDS_128           R160, R206, 0x3060, CTRL_WR_WAIT(2, 16, 1) ; LDS_S6_A0 c=641
    S_HMMA_884_F32_RC 1,   2, 176, 184,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 176, 184,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R168, R207, 0x1860, CTRL_WR(2, 1) ; LDS_S6_B0 c=645
    S_HMMA_884_F32_RC 3,   6, 176, 184,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 178, 184,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R164, R206, 0x3160, CTRL_WR(2, 1) ; LDS_S6_A1 c=649
    S_HMMA_884_F32_RC 1,  10, 178, 184,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 178, 184,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R172, R207, (0x1860 + %1), CTRL_WR(2, 1) ; LDS_S6_B1 c=653
    S_HMMA_884_F32_RC 3,  14, 178, 184,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 180, 184,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 1, 1) ; STS_X0L c=657
    S_HMMA_884_F32_RC 1,  18, 180, 184,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 180, 184,  20, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1) ; STS_X0H c=661
    S_HMMA_884_F32_RC 3,  22, 180, 184,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 182, 184,  24, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1) ; STS_X1L c=665
    S_HMMA_884_F32_RC 1,  26, 182, 184,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 182, 184,  28, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1) ; STS_X1H c=669
    S_HMMA_884_F32_RC 3,  30, 182, 184,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 182, 186,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1) ; STS_X2L c=673
    S_HMMA_884_F32_RC 1,  58, 182, 186,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 182, 186,  60, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1) ; STS_X2H c=677
    S_HMMA_884_F32_RC 3,  62, 182, 186,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 180, 186,  48, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1) ; STS_X3L c=681
    S_HMMA_884_F32_RC 1,  50, 180, 186,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 180, 186,  52, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 1) ; STS_X3H c=685
    S_HMMA_884_F32_RC 3,  54, 180, 186,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 178, 186,  40, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R205, 0x000, R148, CTRL_RD_WAIT(5, 2, 1) ; STS_W0 c=689
    S_HMMA_884_F32_RC 1,  42, 178, 186,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 178, 186,  44, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1) ; STS_W1 c=693
    S_HMMA_884_F32_RC 3,  46, 178, 186,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 176, 186,  32, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R205, 0x100, R152, CTRL_RD(5, 1) ; STS_W2 c=697
    S_HMMA_884_F32_RC 1,  34, 176, 186,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 176, 186,  36, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_STS_64            R205, 0x510, R154, CTRL_RD(5, 1) ; STS_W3 c=701
    S_HMMA_884_F32_RC 3,  38, 176, 186,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 176, 188,  64, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R204, R204, R208, RZ, CTRL_WAIT(32, 1) ; FLIP_STSA c=705
    S_HMMA_884_F32_RC 1,  66, 176, 188,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 176, 188,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 176, 188,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 178, 188,  72, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_IADD3_R           R205, R205, R208, RZ, CTRL_ALU(1) ; FLIP_STSB c=713
    S_HMMA_884_F32_RC 1,  74, 178, 188,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 178, 188,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 178, 188,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 180, 188,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 180, 188,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 180, 188,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 180, 188,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 182, 188,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 182, 188,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 182, 188,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 182, 188,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 182, 190, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 182, 190, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 182, 190, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 182, 190, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 180, 190, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 180, 190, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 180, 190, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 180, 190, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 178, 190, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 178, 190, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 178, 190, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 178, 190, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 176, 190,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 176, 190,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 176, 190, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 176, 190, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    ; ---- Slice 6 ----
    S_HMMA_884_F32_RC 0,   0, 160, 168,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    S_LDS_128           R176, R206, 0x3870, CTRL_WR_RD_WAIT(3, 5, 16, 1) ; LDS_S7_A0 c=769
    S_HMMA_884_F32_RC 1,   2, 160, 168,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 160, 168,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R184, R207, 0x1c70, CTRL_WR_RD_WAIT(3, 5, 0, 1) ; LDS_S7_B0 c=773
    S_HMMA_884_F32_RC 3,   6, 160, 168,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 162, 168,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R180, R206, 0x3970, CTRL_WR_RD_WAIT(3, 5, 0, 1) ; LDS_S7_A1 c=777
    S_HMMA_884_F32_RC 1,  10, 162, 168,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 162, 168,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R188, R207, (0x1c70 + %1), CTRL_WR_RD_WAIT(3, 5, 0, 1) ; LDS_S7_B1 c=781
    S_HMMA_884_F32_RC 3,  14, 162, 168,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 164, 168,  16, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISUB_R            R206, R206, R208, CTRL_WAIT(32, 1) ; FLIP_LDSA c=785
    S_HMMA_884_F32_RC 1,  18, 164, 168,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 164, 168,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 164, 168,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 166, 168,  24, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_ISUB_R            R207, R207, R208, CTRL_ALU(1) ; FLIP_LDSB c=793
    S_HMMA_884_F32_RC 1,  26, 166, 168,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 166, 168,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 166, 168,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 166, 170,  56, (CTRL_ALU(1) | CTRL_REUSE_AB)
    P1_S_BAR_SYNC_DEFER CTRL_ALU(5) ; BAR_DEFER c=801
    S_HMMA_884_F32_RC 1,  58, 166, 170,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 166, 170,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 166, 170,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 164, 170,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 164, 170,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 164, 170,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 164, 170,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 162, 170,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 162, 170,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 162, 170,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 162, 170,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 160, 170,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 160, 170,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 160, 170,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 160, 170,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 160, 172,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 160, 172,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 160, 172,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 160, 172,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 162, 172,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 162, 172,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 162, 172,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 162, 172,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 164, 172,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 164, 172,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 164, 172,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 164, 172,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 166, 172,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 166, 172,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 166, 172,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 166, 172,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 166, 174, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 166, 174, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 166, 174, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 166, 174, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 164, 174, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 164, 174, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 164, 174, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 164, 174, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 162, 174, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 162, 174, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 162, 174, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 162, 174, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 160, 174,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 160, 174,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 160, 174, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 160, 174, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    ; ---- Slice 7 ----
    S_HMMA_884_F32_RC 0,   0, 176, 184,   0, (CTRL_WAIT(8, 1) | CTRL_REUSE_AB)
    S_LDS_128           R160, R206, 0x0, CTRL_WR_WAIT(2, 16, 1) ; LDS_S0_A0 c=901
    S_HMMA_884_F32_RC 1,   2, 176, 184,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 176, 184,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R168, R207, 0x0, CTRL_WR(2, 1) ; LDS_S0_B0 c=905
    S_HMMA_884_F32_RC 3,   6, 176, 184,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 178, 184,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R164, R206, 0x100, CTRL_WR(2, 1) ; LDS_S0_A1 c=909
    S_HMMA_884_F32_RC 1,  10, 178, 184,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 178, 184,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R172, R207, (0x0 + %1), CTRL_WR(2, 1) ; LDS_S0_B1 c=913
    S_HMMA_884_F32_RC 3,  14, 178, 184,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 180, 184,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 180, 184,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 180, 184,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 180, 184,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 182, 184,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 182, 184,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 182, 184,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 182, 184,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 182, 186,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 182, 186,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 182, 186,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 182, 186,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 180, 186,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 180, 186,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 180, 186,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 180, 186,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 178, 186,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 178, 186,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 178, 186,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 178, 186,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 176, 186,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 176, 186,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 176, 186,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 176, 186,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 176, 188,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 176, 188,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 176, 188,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 176, 188,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 178, 188,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 178, 188,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 178, 188,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 178, 188,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 180, 188,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 180, 188,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 180, 188,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 180, 188,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 182, 188,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 182, 188,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 182, 188,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 182, 188,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 182, 190, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 182, 190, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 182, 190, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 182, 190, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 180, 190, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 180, 190, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 180, 190, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 180, 190, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 178, 190, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 178, 190, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 178, 190, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 178, 190, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 176, 190,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 176, 190,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 176, 190, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 176, 190, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro


; ============================================================================
; WARP-GATED HALF-N (n_rows <= 128) COOPERATIVE HELPER K-LOOPS (Warps 4..7 ONLY)
;   When (tid >= 128) && (bn*256 + 128 >= B), warps 4..7 produce 0 valid rows
;   but STILL load half of X and half of W into SMEM. Running this helper loop
;   eliminates 100% of wasted HMMA/LDS on warps 4..7, giving warps 0..3 100%
;   of every SMSP's Tensor Core pipe (0 overhead when n_rows > 128, e.g. B=512!).
;   SAFETY: STS_X0L waits on BOTH bar 0 (LDG_X) AND bar 1 (unconditional LDG_W,
;   >=190c L2/HBM2) + bar 2 (Prologue LDS), guaranteeing warps 0..3's Slice-6
;   LDS_S7 completed >150c earlier even with BAR.SYNC.DEFER_BLOCKING!
;   Preserves P1 (Q5K half0) and R211..R231!
; ============================================================================
; args: %1 = mode (0=F16, 1=Q5K, 2=Q6K, 3=MXU), %2 = loop_label
%macro P1_KLOOP_HELPER_256x128 2
%2:
    P1_S_R2P            R201, 0x78, CTRL_YLD(12)
    S_ISUB_R            R208, RZ, R208, CTRL_ALU(1)
    ; Walk single X pointer R192:193 across X0..X3 -> bar 0
    P1_S_LDG_E_128_CG   R128, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 6)
    P1_S_LDG_E_128_CG   R132, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P4
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 6)
    P1_S_LDG_E_128_CG   R136, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P5
    S_IMAD_WIDE_U32_R   R192, R203, R198, R192, CTRL_WAIT(32, 6)
    P1_S_LDG_E_128_CG   R140, R192, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P6
    P1_S_IADD3_CARRY_R  R192, P2, R192, R199, RZ, CTRL_WAIT(32, 6)
    P1_S_IADD3_X_I      R193, R193, -1, RZ, P2, CTRL_ALU(6)

%if %1 == 0
    P1_S_LDG_E_128_CG   R148, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    P1_S_LDG_E_128_CG   R152, R196, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R194, R203, 64, R194, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R196, R203, 64, R196, CTRL_ALU(6)
    ; Wait bar 0 (LDG_X) | bar 1 (LDG_W >=190c!) | bar 2 (Prologue LDS) BEFORE first STS!
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 1)
    S_STS_64            R205, 0x000, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1)
    S_STS_64            R205, 0x100, R152, CTRL_RD(5, 1)
    S_STS_64            R205, 0x510, R154, CTRL_RD(5, 2)
%elif %1 == 1
    S_LDG_E_128_EF      R144, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R194, R203, 2048, R194, CTRL_WAIT(32, 1)
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 2)
    S_SHFL_BFLY         R158, R147, 1, CTRL_WR(1, 4)
    S_SEL_R             R156, R147, R158, P1, CTRL_WAIT(2, 1)
    S_SEL_R             R157, R158, R147, P1, CTRL_ALU(6)
    P1_P0_UNPACK_Q5K
    S_STS_64            R205, 0x000, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1)
    S_STS_64            R205, 0x820, R152, CTRL_RD(5, 1)
    S_STS_64            R205, 0xc30, R154, CTRL_RD(5, 2)
%elif %1 == 2
    S_LDG_E_128_EF      R144, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2)
    S_IMAD_WIDE_U32_I   R194, R203, 2048, R194, CTRL_WAIT(32, 1)
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 2)
    S_MOV_R             R156, R147, CTRL_ALU(1)
    S_FMUL_I            R157, R147, P1_F32_NEG_1P5, CTRL_ALU(6)
    P1_P0_UNPACK_Q6K
    S_STS_64            R205, 0x000, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1)
    S_STS_64            R205, 0x820, R152, CTRL_RD(5, 1)
    S_STS_64            R205, 0xc30, R154, CTRL_RD(5, 2)
%else
    P1_S_R2P_B1         R201, 0x38, CTRL_YLD(12)
    S_LDG_E_128_EF      R144, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_NP3
    P1_S_LDG_E_128_CG   R148, R194, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1), PRED_P3
    P1_S_LDG_E_128_CG   R152, R196, 0, CTRL_WR_RD_WAIT(1, 5, 0, 2), PRED_P3
    S_IMAD_WIDE_U32_R   R194, R203, R200, R194, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R196, R203, 64,   R196, CTRL_ALU(1)
    S_STS_64            R204, 0x000, R128, CTRL_RD_WAIT(5, 7, 1)
    S_STS_64            R204, 0x810, R130, CTRL_RD(5, 1)
    S_STS_64            R204, 0x200, R132, CTRL_RD(5, 1)
    S_STS_64            R204, 0xa10, R134, CTRL_RD(5, 1)
    S_STS_64            R204, 0x400, R136, CTRL_RD(5, 1)
    S_STS_64            R204, 0xc10, R138, CTRL_RD(5, 1)
    S_STS_64            R204, 0x600, R140, CTRL_RD(5, 1)
    S_STS_64            R204, 0xe10, R142, CTRL_RD(5, 2)
    S_BRA               %%mxu_hlp_wsts, PRED_P3, CTRL_ALU(5)
    S_SHFL_BFLY         R158, R147, 1, CTRL_WR(1, 1)
    S_FMUL_I            R159, R147, P1_F32_NEG_1P5, CTRL_ALU(4)
    S_SEL_R             R156, R147, R158, P5, CTRL_WAIT(2, 1)
    S_SEL_R             R157, R158, R147, P5, CTRL_ALU(6)
    S_SEL_R             R156, R156, R147, P4, CTRL_ALU(1)
    S_SEL_R             R157, R157, R159, P4, CTRL_ALU(6)
    P1_P0_UNPACK_Q6K
%%mxu_hlp_wsts:
    S_STS_64            R205, 0x000, R148, CTRL_RD(5, 1)
    S_STS_64            R205, 0x410, R150, CTRL_RD(5, 1)
    S_STS_64            R209, 0x000, R152, CTRL_RD(5, 1)
    S_STS_64            R209, 0x410, R154, CTRL_RD(5, 2)
%endif

    S_IADD3_R           R204, R204, R208, RZ, CTRL_WAIT(32, 1)
    S_IADD3_R           R205, R205, R208, RZ, CTRL_ALU(1)
%if %1 == 3
    S_IADD3_R           R209, R209, R208, RZ, CTRL_ALU(1)
%endif
    S_IADD3_I           R210, R210, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_GT, P0, R210, 0, CTRL_YLD(13)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%endmacro

; Helper: Branch dead half-N warps (tid >= 128 && bn*256 + 128 >= B) to %2!
;   args: %1 = bn_src (0: R216 [DP], 1: R231&0xffff [HSK]), %2 = hlp_lbl
;   Preserves P1 (Q5K half0)! Uses R232, P0, P2.
%macro P1_BRANCH_DEAD_HALF_N 2
    S_ISETP_U32_I       CMP_GE, P2, R211, 128, CTRL_YLD(13)
    S_BRA               %%not_dead_half, PRED_NP2, CTRL_ALU(5)
%if %1 == 0
    S_SHL_I             R232, R216, 8, CTRL_ALU(6)
%else
    S_LOP3_I            R232, R231, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R232, R232, 8, CTRL_ALU(6)
%endif
    S_IADD3_I           R232, R232, 128, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R232, R213, CTRL_YLD(13)
    S_BRA               %2, PRED_P0, CTRL_ALU(5)
%%not_dead_half:
%endmacro

%macro P1_TAIL_256x128 1
    ; args: %1 = B1_OFF (0x100 single, 0x200 dual)
    S_HMMA_884_F32_RC 0,   0, 160, 168,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    S_LDS_128           R176, R206, 0x810, CTRL_WR_WAIT(3, 16, 1)
    S_HMMA_884_F32_RC 1,   2, 160, 168,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 160, 168,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R184, R207, 0x410, CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 3,   6, 160, 168,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 162, 168,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R180, R206, 0x910, CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 1,  10, 162, 168,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 162, 168,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R188, R207, (0x410 + %1), CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 3,  14, 162, 168,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 164, 168,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 164, 168,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 164, 168,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 164, 168,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 166, 168,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 166, 168,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 166, 168,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 166, 168,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 166, 170,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 166, 170,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 166, 170,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 166, 170,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 164, 170,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 164, 170,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 164, 170,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 164, 170,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 162, 170,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 162, 170,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 162, 170,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 162, 170,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 160, 170,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 160, 170,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 160, 170,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 160, 170,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 160, 172,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 160, 172,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 160, 172,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 160, 172,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 162, 172,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 162, 172,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 162, 172,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 162, 172,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 164, 172,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 164, 172,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 164, 172,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 164, 172,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 166, 172,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 166, 172,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 166, 172,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 166, 172,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 166, 174, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 166, 174, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 166, 174, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 166, 174, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 164, 174, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 164, 174, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 164, 174, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 164, 174, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 162, 174, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 162, 174, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 162, 174, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 162, 174, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 160, 174,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 160, 174,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 160, 174, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 160, 174, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    S_HMMA_884_F32_RC 0,   0, 176, 184,   0, (CTRL_WAIT(8, 1) | CTRL_REUSE_AB)
    S_LDS_128           R160, R206, 0x1020, CTRL_WR_WAIT(2, 16, 1)
    S_HMMA_884_F32_RC 1,   2, 176, 184,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 176, 184,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R168, R207, 0x820, CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 3,   6, 176, 184,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 178, 184,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R164, R206, 0x1120, CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 1,  10, 178, 184,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 178, 184,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R172, R207, (0x820 + %1), CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 3,  14, 178, 184,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 180, 184,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 180, 184,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 180, 184,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 180, 184,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 182, 184,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 182, 184,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 182, 184,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 182, 184,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 182, 186,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 182, 186,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 182, 186,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 182, 186,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 180, 186,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 180, 186,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 180, 186,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 180, 186,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 178, 186,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 178, 186,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 178, 186,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 178, 186,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 176, 186,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 176, 186,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 176, 186,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 176, 186,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 176, 188,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 176, 188,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 176, 188,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 176, 188,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 178, 188,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 178, 188,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 178, 188,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 178, 188,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 180, 188,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 180, 188,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 180, 188,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 180, 188,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 182, 188,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 182, 188,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 182, 188,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 182, 188,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 182, 190, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 182, 190, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 182, 190, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 182, 190, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 180, 190, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 180, 190, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 180, 190, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 180, 190, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 178, 190, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 178, 190, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 178, 190, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 178, 190, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 176, 190,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 176, 190,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 176, 190, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 176, 190, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    S_HMMA_884_F32_RC 0,   0, 160, 168,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    S_LDS_128           R176, R206, 0x1830, CTRL_WR_WAIT(3, 16, 1)
    S_HMMA_884_F32_RC 1,   2, 160, 168,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 160, 168,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R184, R207, 0xc30, CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 3,   6, 160, 168,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 162, 168,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R180, R206, 0x1930, CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 1,  10, 162, 168,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 162, 168,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R188, R207, (0xc30 + %1), CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 3,  14, 162, 168,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 164, 168,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 164, 168,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 164, 168,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 164, 168,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 166, 168,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 166, 168,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 166, 168,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 166, 168,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 166, 170,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 166, 170,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 166, 170,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 166, 170,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 164, 170,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 164, 170,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 164, 170,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 164, 170,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 162, 170,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 162, 170,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 162, 170,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 162, 170,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 160, 170,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 160, 170,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 160, 170,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 160, 170,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 160, 172,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 160, 172,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 160, 172,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 160, 172,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 162, 172,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 162, 172,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 162, 172,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 162, 172,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 164, 172,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 164, 172,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 164, 172,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 164, 172,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 166, 172,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 166, 172,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 166, 172,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 166, 172,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 166, 174, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 166, 174, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 166, 174, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 166, 174, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 164, 174, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 164, 174, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 164, 174, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 164, 174, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 162, 174, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 162, 174, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 162, 174, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 162, 174, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 160, 174,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 160, 174,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 160, 174, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 160, 174, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    S_HMMA_884_F32_RC 0,   0, 176, 184,   0, (CTRL_WAIT(8, 1) | CTRL_REUSE_AB)
    S_LDS_128           R160, R206, 0x2040, CTRL_WR_WAIT(2, 16, 1)
    S_HMMA_884_F32_RC 1,   2, 176, 184,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 176, 184,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R168, R207, 0x1040, CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 3,   6, 176, 184,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 178, 184,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R164, R206, 0x2140, CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 1,  10, 178, 184,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 178, 184,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R172, R207, (0x1040 + %1), CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 3,  14, 178, 184,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 180, 184,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 180, 184,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 180, 184,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 180, 184,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 182, 184,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 182, 184,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 182, 184,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 182, 184,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 182, 186,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 182, 186,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 182, 186,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 182, 186,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 180, 186,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 180, 186,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 180, 186,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 180, 186,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 178, 186,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 178, 186,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 178, 186,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 178, 186,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 176, 186,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 176, 186,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 176, 186,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 176, 186,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 176, 188,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 176, 188,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 176, 188,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 176, 188,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 178, 188,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 178, 188,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 178, 188,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 178, 188,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 180, 188,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 180, 188,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 180, 188,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 180, 188,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 182, 188,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 182, 188,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 182, 188,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 182, 188,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 182, 190, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 182, 190, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 182, 190, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 182, 190, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 180, 190, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 180, 190, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 180, 190, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 180, 190, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 178, 190, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 178, 190, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 178, 190, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 178, 190, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 176, 190,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 176, 190,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 176, 190, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 176, 190, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    S_HMMA_884_F32_RC 0,   0, 160, 168,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    S_LDS_128           R176, R206, 0x2850, CTRL_WR_WAIT(3, 16, 1)
    S_HMMA_884_F32_RC 1,   2, 160, 168,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 160, 168,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R184, R207, 0x1450, CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 3,   6, 160, 168,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 162, 168,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R180, R206, 0x2950, CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 1,  10, 162, 168,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 162, 168,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R188, R207, (0x1450 + %1), CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 3,  14, 162, 168,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 164, 168,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 164, 168,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 164, 168,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 164, 168,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 166, 168,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 166, 168,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 166, 168,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 166, 168,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 166, 170,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 166, 170,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 166, 170,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 166, 170,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 164, 170,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 164, 170,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 164, 170,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 164, 170,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 162, 170,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 162, 170,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 162, 170,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 162, 170,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 160, 170,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 160, 170,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 160, 170,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 160, 170,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 160, 172,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 160, 172,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 160, 172,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 160, 172,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 162, 172,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 162, 172,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 162, 172,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 162, 172,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 164, 172,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 164, 172,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 164, 172,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 164, 172,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 166, 172,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 166, 172,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 166, 172,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 166, 172,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 166, 174, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 166, 174, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 166, 174, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 166, 174, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 164, 174, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 164, 174, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 164, 174, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 164, 174, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 162, 174, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 162, 174, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 162, 174, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 162, 174, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 160, 174,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 160, 174,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 160, 174, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 160, 174, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    S_HMMA_884_F32_RC 0,   0, 176, 184,   0, (CTRL_WAIT(8, 1) | CTRL_REUSE_AB)
    S_LDS_128           R160, R206, 0x3060, CTRL_WR_WAIT(2, 16, 1)
    S_HMMA_884_F32_RC 1,   2, 176, 184,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 176, 184,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R168, R207, 0x1860, CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 3,   6, 176, 184,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 178, 184,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R164, R206, 0x3160, CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 1,  10, 178, 184,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 178, 184,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R172, R207, (0x1860 + %1), CTRL_WR(2, 1)
    S_HMMA_884_F32_RC 3,  14, 178, 184,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 180, 184,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 180, 184,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 180, 184,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 180, 184,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 182, 184,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 182, 184,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 182, 184,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 182, 184,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 182, 186,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 182, 186,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 182, 186,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 182, 186,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 180, 186,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 180, 186,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 180, 186,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 180, 186,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 178, 186,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 178, 186,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 178, 186,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 178, 186,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 176, 186,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 176, 186,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 176, 186,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 176, 186,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 176, 188,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 176, 188,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 176, 188,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 176, 188,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 178, 188,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 178, 188,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 178, 188,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 178, 188,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 180, 188,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 180, 188,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 180, 188,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 180, 188,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 182, 188,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 182, 188,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 182, 188,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 182, 188,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 182, 190, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 182, 190, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 182, 190, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 182, 190, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 180, 190, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 180, 190, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 180, 190, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 180, 190, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 178, 190, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 178, 190, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 178, 190, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 178, 190, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 176, 190,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 176, 190,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 176, 190, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 176, 190, 102, (SASS_CTRL(2, 0, 7, 4, 0))
    S_HMMA_884_F32_RC 0,   0, 160, 168,   0, (CTRL_WAIT(4, 1) | CTRL_REUSE_AB)
    S_LDS_128           R176, R206, 0x3870, CTRL_WR_WAIT(3, 16, 1)
    S_HMMA_884_F32_RC 1,   2, 160, 168,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 160, 168,   4, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R184, R207, 0x1c70, CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 3,   6, 160, 168,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 162, 168,   8, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R180, R206, 0x3970, CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 1,  10, 162, 168,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 162, 168,  12, (CTRL_ALU(1) | CTRL_REUSE_AB)
    S_LDS_128           R188, R207, (0x1c70 + %1), CTRL_WR(3, 1)
    S_HMMA_884_F32_RC 3,  14, 162, 168,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 164, 168,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 164, 168,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 164, 168,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 164, 168,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 166, 168,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 166, 168,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 166, 168,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 166, 168,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 166, 170,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 166, 170,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 166, 170,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 166, 170,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 164, 170,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 164, 170,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 164, 170,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 164, 170,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 162, 170,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 162, 170,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 162, 170,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 162, 170,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 160, 170,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 160, 170,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 160, 170,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 160, 170,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 160, 172,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 160, 172,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 160, 172,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 160, 172,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 162, 172,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 162, 172,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 162, 172,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 162, 172,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 164, 172,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 164, 172,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 164, 172,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 164, 172,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 166, 172,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 166, 172,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 166, 172,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 166, 172,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 166, 174, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 166, 174, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 166, 174, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 166, 174, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 164, 174, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 164, 174, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 164, 174, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 164, 174, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 162, 174, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 162, 174, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 162, 174, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 162, 174, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 160, 174,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 160, 174,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 160, 174, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 160, 174, 102, (CTRL_ALU(2))
    S_HMMA_884_F32_RC 0,   0, 176, 184,   0, (CTRL_WAIT(8, 2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,   2, 176, 184,   2, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,   4, 176, 184,   4, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,   6, 176, 184,   6, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,   8, 178, 184,   8, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  10, 178, 184,  10, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  12, 178, 184,  12, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  14, 178, 184,  14, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  16, 180, 184,  16, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  18, 180, 184,  18, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  20, 180, 184,  20, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  22, 180, 184,  22, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  24, 182, 184,  24, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  26, 182, 184,  26, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  28, 182, 184,  28, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  30, 182, 184,  30, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  56, 182, 186,  56, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  58, 182, 186,  58, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  60, 182, 186,  60, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  62, 182, 186,  62, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  48, 180, 186,  48, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  50, 180, 186,  50, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  52, 180, 186,  52, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  54, 180, 186,  54, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  40, 178, 186,  40, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  42, 178, 186,  42, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  44, 178, 186,  44, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  46, 178, 186,  46, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  32, 176, 186,  32, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  34, 176, 186,  34, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  36, 176, 186,  36, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  38, 176, 186,  38, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0,  64, 176, 188,  64, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  66, 176, 188,  66, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  68, 176, 188,  68, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  70, 176, 188,  70, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  72, 178, 188,  72, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  74, 178, 188,  74, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  76, 178, 188,  76, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  78, 178, 188,  78, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  80, 180, 188,  80, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  82, 180, 188,  82, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  84, 180, 188,  84, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  86, 180, 188,  86, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  88, 182, 188,  88, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  90, 182, 188,  90, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2,  92, 182, 188,  92, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3,  94, 182, 188,  94, (CTRL_ALU(2) | CTRL_REUSE_A)
    S_HMMA_884_F32_RC 0, 120, 182, 190, 120, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 122, 182, 190, 122, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 124, 182, 190, 124, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 126, 182, 190, 126, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 112, 180, 190, 112, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 114, 180, 190, 114, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 116, 180, 190, 116, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 118, 180, 190, 118, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0, 104, 178, 190, 104, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, 106, 178, 190, 106, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 108, 178, 190, 108, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 110, 178, 190, 110, (CTRL_ALU(2) | CTRL_REUSE_B)
    S_HMMA_884_F32_RC 0,  96, 176, 190,  96, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1,  98, 176, 190,  98, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, 100, 176, 190, 100, (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, 102, 176, 190, 102, (CTRL_ALU(6))
    ; Drain tensor pipeline (>= 24c) + CTA barrier before epilogue reuses SMEM!
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_WAIT(28, 10)
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; ============================================================================
; SECTION 3: VERIFIED 1-WAY (0 BANK CONFLICT) 256x128 EPILOGUES & P1-4 SK REDUCTION
;   All epilogues preserve R211..R231 (persistent HSK loop state)!
; ============================================================================

; Epilogue A: 1-Way FP32 SMEM-Staged 256x128 (4 passes x 64x128, pad16 stride 0x210 + xor64)
;   Supports Single-GEMM FP32 (is_dual=0) AND Dual-GEMM Partial FP32 [64 gate|64 up] (is_dual=1)!
;   Inputs (R211 = tid preserved; uses R128..R209 & R232..R241):
;     R128:R129 = dst_base_va (row 0, col 0 of this 256x128 tile)
;     R130      = row_stride_bytes (ldY * 4, or 512 for partial slot)
;     R131      = n_base (bn * 256, or 0 for partial slot)
;     R132      = n_limit (B, or B - bn * 256 for partial slot)
;     P5        = (out_flag == 1 residual add)  [ignored if support_res == 0]
;   args: %1 = is_dual (0 or 1), %2 = support_res (0 or 1), %3 = unique_lbl
%macro P1_EPILOGUE_FP32_256x128 3
    S_SHF_R_U32_I       R135, R211, 5, CTRL_ALU(1)                  ; warp (0..7)
    S_LOP3_I            R134, R211, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_SHF_R_U32_I       R136, R135, 1, CTRL_ALU(1)                  ; warp_n (0..3)
    S_LOP3_I            R137, R135, 1, LOP3_AND, CTRL_ALU(1)        ; warp_m (0..1)

    ; row_p_base (R141) = l0 + l2*8 + l4*16
    ; m_base     (R142) = warp_m*(64 or 32) + l1*2 + l3*8
    ; xor64      (R143) = l2 << 6
    S_LOP3_I            R141, R134, 1, LOP3_AND, CTRL_ALU(1)        ; l0
    S_LOP3_I            R142, R134, 2, LOP3_AND, CTRL_ALU(1)        ; l1*2
    S_SHF_R_U32_I       R232, R134, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R233, R134, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R234, R134, 4, CTRL_ALU(6)
    S_LOP3_I            R232, R232, 1, LOP3_AND, CTRL_ALU(1)        ; l2
    S_LOP3_I            R233, R233, 1, LOP3_AND, CTRL_ALU(1)        ; l3
    S_LOP3_I            R234, R234, 1, LOP3_AND, CTRL_ALU(6)        ; l4
    S_IMAD_I            R141, R232, 8, R141, CTRL_ALU(1)
    S_IMAD_I            R142, R233, 8, R142, CTRL_ALU(1)
    S_SHL_I             R143, R232, 6, CTRL_ALU(6)                  ; xor64
    S_IMAD_I            R141, R234, 16, R141, CTRL_ALU(1)
%if %1 == 0
    S_IMAD_I            R142, R137, 64, R142, CTRL_ALU(6)
%else
    S_IMAD_I            R142, R137, 32, R142, CTRL_ALU(6)
%endif

    ; ep_a0 (R138) = row_p_base*0x210 + ((m_base*4) ^ xor64)
    ; ep_a1 (R139) = row_p_base*0x210 + (((m_base+16)*4) ^ xor64)
    S_IMAD_I            R232, R141, 0x210, RZ, CTRL_ALU(1)
    S_SHL_I             R233, R142, 2, CTRL_ALU(6)
    S_IADD3_I           R234, R233, 64, RZ, CTRL_ALU(1)
    S_LOP3_R            R233, R233, R143, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R234, R234, R143, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_R           R138, R232, R233, RZ, CTRL_ALU(6)
    S_IADD3_R           R139, R232, R234, RZ, CTRL_ALU(1)

    ; lds_ep (R140) = (warp*8)*0x210 + ((lane*16) ^ ((warp&1) << 6))
    ; (since warp*8 rows all share bit3 = warp&1 -> identical xor64 across all 8 rows of this warp!)
    S_SHL_I             R232, R134, 4, CTRL_ALU(1)                  ; lane * 16
    S_SHL_I             R233, R137, 6, CTRL_ALU(6)                  ; (warp & 1) << 6
    S_LOP3_R            R233, R232, R233, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_I            R140, R135, 0x1080, R233, CTRL_ALU(1)       ; 8*0x210 = 0x1080

    ; Add lane*16 byte offset into dst_base_va (R128:129) once!
    S_IMAD_WIDE_U32_I   R128, R232, 1, R128, CTRL_ALU(1)
    S_IMAD_I            R143, R135, 8, R131, CTRL_ALU(6)            ; n_base + warp*8

    ; 4 passes (p = 0..3): warp_n == p active (64 rows x 128 floats per pass!)
    %assign _p 0
    %rep 4
        %if _p == 0
            S_ISETP_U32_I   CMP_EQ, P0, R136, _p, CTRL_YLD(13)
        %else
            S_ISETP_U32_I   CMP_EQ, P0, R136, _p, CTRL_WAIT_YLD(32, 13)
        %endif

        ; 64x 1-way STS.64 (under PRED_P0)
        %assign _r6 0
        %rep 2
            %assign _r5 0
            %rep 2
                %assign _r4 0
                %rep 2
                    %assign _r3 0
                    %rep 2
                        %assign _r2 0
                        %rep 2
                            %assign _r1 0
                            %rep 2
                                %assign _reg ((_r6 << 6) | (_r5 << 5) | (_r4 << 4) | (_r3 << 3) | (_r2 << 2) | (_r1 << 1))
                                %if %1 == 0
                                    %assign _imm ((_r4 * 32 + _r3 * 4 + _r1 * 2) * 0x210 + (_r6 * 32 + _r5 * 4) * 4)
                                %else
                                    %assign _imm ((_r4 * 32 + _r3 * 4 + _r1 * 2) * 0x210 + _r6 * 256 + _r5 * 16)
                                %endif
                                %if _r2 == 0
                                    %assign _sb R138
                                %else
                                    %assign _sb R139
                                %endif
                                %if _r6 == 1 && _r5 == 1 && _r4 == 1 && _r3 == 1 && _r2 == 1 && _r1 == 1
                                    S_STS_64 _sb, _imm, _reg, CTRL_RD(5, 2), PRED_P0
                                %else
                                    S_STS_64 _sb, _imm, _reg, CTRL_RD(5, 1), PRED_P0
                                %endif
                                %assign _r1 (_r1 + 1)
                            %endrep
                            %assign _r2 (_r2 + 1)
                        %endrep
                        %assign _r3 (_r3 + 1)
                    %endrep
                    %assign _r4 (_r4 + 1)
                %endrep
                %assign _r5 (_r5 + 1)
            %endrep
            %assign _r6 (_r6 + 1)
        %endrep

        S_BAR_SYNC      CTRL_WAIT(32, 6)

        ; 2 sub-batches of 4 rows (8 rows total per warp, 100% coalesced STG.E.128!)
        %assign _sb 0
        %rep 2
            %if _sb == 1
                S_LDS_128   R144, R140, ((_sb*4 + 0) * 0x210), CTRL_WR_WAIT(0, 32, 1)
            %else
                S_LDS_128   R144, R140, ((_sb*4 + 0) * 0x210), CTRL_WR(0, 1)
            %endif
            S_LDS_128   R148, R140, ((_sb*4 + 1) * 0x210), CTRL_WR(0, 1)
            S_LDS_128   R152, R140, ((_sb*4 + 2) * 0x210), CTRL_WR(1, 1)
            S_LDS_128   R156, R140, ((_sb*4 + 3) * 0x210), CTRL_WR(1, 2)

            S_IADD3_I   R232, R143, (_p*64 + _sb*4 + 0), RZ, CTRL_ALU(1)
            S_IADD3_I   R233, R143, (_p*64 + _sb*4 + 1), RZ, CTRL_ALU(1)
            S_IADD3_I   R234, R143, (_p*64 + _sb*4 + 2), RZ, CTRL_ALU(1)
            S_IADD3_I   R235, R143, (_p*64 + _sb*4 + 3), RZ, CTRL_ALU(6)

            S_ISETP_U32_R CMP_LT, P0, R232, R132, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P1, R233, R132, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P2, R234, R132, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P3, R235, R132, CTRL_ALU(1)

            S_IMAD_WIDE_U32_R R176, R232, R130, R128, CTRL_WAIT(32, 1)
            S_IMAD_WIDE_U32_R R178, R233, R130, R128, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R180, R234, R130, R128, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R182, R235, R130, R128, CTRL_ALU(6)

            %if _sb == 1 && _p < 3
                S_BAR_SYNC  CTRL_WAIT(3, 6)
            %else
                S_NOP       CTRL_WAIT(3, 1)
            %endif

            %if %2 == 1
                S_BRA       .%3_p%[_p]_%[_sb]_st, PRED_NP5, CTRL_ALU(5)
                S_LDG_E_128 R184, R176, 0, CTRL_WR(2, 1), PRED_P0
                S_LDG_E_128 R188, R178, 0, CTRL_WR(2, 1), PRED_P1
                S_LDG_E_128 R192, R180, 0, CTRL_WR(3, 1), PRED_P2
                S_LDG_E_128 R196, R182, 0, CTRL_WR(3, 2), PRED_P3
                S_FADD_R    R144, R144, R184, CTRL_WAIT(4, 1), PRED_P0
                S_FADD_R    R145, R145, R185, CTRL_ALU(1), PRED_P0
                S_FADD_R    R146, R146, R186, CTRL_ALU(1), PRED_P0
                S_FADD_R    R147, R147, R187, CTRL_ALU(1), PRED_P0
                S_FADD_R    R148, R148, R188, CTRL_ALU(1), PRED_P1
                S_FADD_R    R149, R149, R189, CTRL_ALU(1), PRED_P1
                S_FADD_R    R150, R150, R190, CTRL_ALU(1), PRED_P1
                S_FADD_R    R151, R151, R191, CTRL_ALU(1), PRED_P1
                S_FADD_R    R152, R152, R192, CTRL_WAIT(8, 1), PRED_P2
                S_FADD_R    R153, R153, R193, CTRL_ALU(1), PRED_P2
                S_FADD_R    R154, R154, R194, CTRL_ALU(1), PRED_P2
                S_FADD_R    R155, R155, R195, CTRL_ALU(1), PRED_P2
                S_FADD_R    R156, R156, R196, CTRL_ALU(1), PRED_P3
                S_FADD_R    R157, R157, R197, CTRL_ALU(1), PRED_P3
                S_FADD_R    R158, R158, R198, CTRL_ALU(1), PRED_P3
                S_FADD_R    R159, R159, R199, CTRL_ALU(6), PRED_P3
            .%3_p%[_p]_%[_sb]_st:
            %endif

            S_STG_E_128 R176, 0, R144, CTRL_RD(5, 1), PRED_P0
            S_STG_E_128 R178, 0, R148, CTRL_RD(5, 1), PRED_P1
            S_STG_E_128 R180, 0, R152, CTRL_RD(5, 1), PRED_P2
            S_STG_E_128 R182, 0, R156, CTRL_RD(5, 2), PRED_P3
            %assign _sb (_sb + 1)
        %endrep
        %assign _p (_p + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

; Epilogue B: 1-Way FP16 SMEM-Staged 256x128 (2 passes x 128x128 = 32 KiB, 8B-XOR swizzle)
;   Pillar P2 RULE: Uses NORMAL WRITE-BACK STG.E.64 (NOT .EF) so self_part stays L2-warm for nvlink_ar!
;   Inputs (R211 = tid preserved; clobbers R0..R63, R128..R209, R232..R241):
;     R128:R129 = dst_f16_base_va (row 0, col 0 of this 256x128 tile)
;     R130      = row_stride_bytes (ldY * 2)
;     R131      = n_base (bn * 256)
;     R132      = n_limit (B)
%macro P1_EPILOGUE_FP16_256x128 0
    ; 1. Convert ALL 128 FP32 accumulators R0..R127 -> 64 FP16x2 regs R0..R63 in-place!
    %assign _k 0
    %rep 32
        P1_PACK4_F16 (_k*4+0), (_k*4+1), (_k*4+2), (_k*4+3), R144, R145, R146, R147, (_k*2+0), (_k*2+1)
        %assign _k (_k + 1)
    %endrep

    ; 2. Compute STS.32 & LDS.64 1-way 8B-XOR addresses
    S_SHF_R_U32_I       R135, R211, 5, CTRL_ALU(1)                  ; warp (0..7)
    S_LOP3_I            R134, R211, 31, LOP3_AND, CTRL_ALU(6)       ; lane (0..31)
    S_SHF_R_U32_I       R136, R135, 2, CTRL_ALU(1)                  ; warp_n_hi = warp_n >> 1 (0..1)
    S_SHF_R_U32_I       R137, R135, 1, CTRL_ALU(1)
    S_LOP3_I            R138, R135, 1, LOP3_AND, CTRL_ALU(6)        ; warp_m (0..1)
    S_LOP3_I            R137, R137, 1, LOP3_AND, CTRL_ALU(1)        ; warp_n_lo = warp_n & 1 (0..1)

    S_LOP3_I            R140, R134, 1, LOP3_AND, CTRL_ALU(1)        ; l0
    S_SHF_R_U32_I       R141, R134, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R142, R134, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R143, R134, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R144, R134, 4, CTRL_ALU(6)
    S_LOP3_I            R141, R141, 1, LOP3_AND, CTRL_ALU(1)        ; l1
    S_LOP3_I            R142, R142, 1, LOP3_AND, CTRL_ALU(1)        ; l2
    S_LOP3_I            R143, R143, 1, LOP3_AND, CTRL_ALU(1)        ; l3
    S_LOP3_I            R144, R144, 1, LOP3_AND, CTRL_ALU(6)        ; l4

    ; row_loc (R145) = warp_n_lo*64 + l0 + l2*8 + l4*16
    ; sw_c8   (R146) = l0 | (l2 << 2) | (l4 << 3)
    ; c8_0    (R147) = warp_m*16 + l3*2
    S_IMAD_I            R145, R137, 64, R140, CTRL_ALU(1)
    S_IMAD_I            R146, R142, 4, R140, CTRL_ALU(1)
    S_IMAD_I            R147, R138, 16, RZ, CTRL_ALU(6)
    S_IMAD_I            R145, R142, 8, R145, CTRL_ALU(1)
    S_IMAD_I            R146, R144, 8, R146, CTRL_ALU(1)
    S_IMAD_I            R147, R143, 2, R147, CTRL_ALU(6)
    S_IMAD_I            R145, R144, 16, R145, CTRL_ALU(6)
    S_SHL_I             R145, R145, 8, CTRL_ALU(1)                  ; row_loc * 256
    S_SHL_I             R141, R141, 2, CTRL_ALU(6)                  ; l1 * 4
    S_IADD3_R           R145, R145, R141, RZ, CTRL_ALU(6)           ; row_loc*256 + l1*4

    ; 8 STS.32 bases R148..R155 for (r6<<2)|(r2<<1)|r5 -> c8_delta = r6*8 + r2*4 + r5
    %assign _idx 0
    %rep 8
        %assign _d (((_idx >> 2) & 1)*8 + ((_idx >> 1) & 1)*4 + (_idx & 1))
        S_IADD3_I       R232, R147, _d, RZ, CTRL_ALU(6)
        S_LOP3_R        R232, R232, R146, LOP3_XOR, CTRL_ALU(6)
        S_IMAD_I        (R148 + _idx), R232, 8, R145, CTRL_ALU(1)
        %assign _idx (_idx + 1)
    %endrep

    ; 4 LDS.64 bases R156..R159 for (hi8 in 0..1, par in 0..1):
    ; row_start(hi8, par) = warp*16 + hi8*8 + par -> sw = par | (((warp*2 + hi8) & 3) << 2)
    S_SHL_I             R232, R135, 1, CTRL_ALU(6)
    S_LOP3_I            R233, R232, 3, LOP3_AND, CTRL_ALU(1)
    S_IADD3_I           R234, R232, 1, RZ, CTRL_ALU(6)
    S_SHL_I             R233, R233, 2, CTRL_ALU(1)                  ; sw(0,0)
    S_LOP3_I            R234, R234, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R234, R234, 2, CTRL_ALU(6)                  ; sw(1,0)
    S_LOP3_R            R235, R134, R233, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R236, R233, 1, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R237, R134, R234, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R238, R234, 1, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R236, R134, R236, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R238, R134, R238, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R239, R135, 12, CTRL_ALU(6)                 ; (warp*16)*256
    S_IMAD_I            R156, R235, 8, R239, CTRL_ALU(1)            ; lds(0,0)
    S_IADD3_I           R240, R239, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R157, R236, 8, R240, CTRL_ALU(1)            ; lds(0,1)
    S_IADD3_I           R240, R239, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R158, R237, 8, R240, CTRL_ALU(1)            ; lds(1,0)
    S_IADD3_I           R240, R239, 2304, RZ, CTRL_ALU(6)
    S_IMAD_I            R159, R238, 8, R240, CTRL_ALU(1)            ; lds(1,1)

    ; Add lane*8 byte offset to dst_f16_base_va (R128:129) once!
    S_SHL_I             R232, R134, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R128, R232, 1, R128, CTRL_ALU(1)
    S_IMAD_I            R143, R135, 16, R131, CTRL_ALU(6)           ; n_base + warp*16

    ; 2 passes (p = 0..1): warp_n_hi == p active (128 rows x 128 FP16 = 32 KiB)
    %assign _p 0
    %rep 2
        %if _p == 0
            S_ISETP_U32_I CMP_EQ, P0, R136, _p, CTRL_YLD(13)
        %else
            S_ISETP_U32_I CMP_EQ, P0, R136, _p, CTRL_WAIT_YLD(32, 13)
        %endif

        ; 64x 1-way STS.32 of R0..R63 (under PRED_P0)
        %assign _idx 0
        %rep 8
            %assign _r6 ((_idx >> 2) & 1)
            %assign _r2 ((_idx >> 1) & 1)
            %assign _r5 (_idx & 1)
            %assign _r4 0
            %rep 2
                %assign _r3 0
                %rep 2
                    %assign _r1 0
                    %rep 2
                        %assign _reg (((_r6 << 6) | (_r5 << 5) | (_r4 << 4) | (_r3 << 3) | (_r2 << 2) | (_r1 << 1)) / 2)
                        %assign _imm ((_r4 * 32 + _r3 * 4 + _r1 * 2) * 256)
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

        ; 4 sub-batches x 4 rows = 16 rows/warp (normal write-back STG.E.64 -> L2-warm!)
        %assign _g 0
        %rep 4
            %assign _hi8 (_g >> 1)
            %assign _rbase ((_g & 1) * 4)
            %if _hi8 == 0
                %assign _lb0 R156
                %assign _lb1 R157
            %else
                %assign _lb0 R158
                %assign _lb1 R159
            %endif
            %if _g > 0
                S_LDS_64    R160, _lb0, ((_rbase + 0) * 256), CTRL_WR_WAIT(0, 32, 1)
            %else
                S_LDS_64    R160, _lb0, ((_rbase + 0) * 256), CTRL_WR(0, 1)
            %endif
            S_LDS_64    R162, _lb1, ((_rbase + 0) * 256), CTRL_WR(0, 1)
            S_LDS_64    R164, _lb0, ((_rbase + 2) * 256), CTRL_WR(1, 1)
            S_LDS_64    R166, _lb1, ((_rbase + 2) * 256), CTRL_WR(1, 2)

            S_IADD3_I   R232, R143, (_p*128 + _hi8*8 + _rbase + 0), RZ, CTRL_ALU(1)
            S_IADD3_I   R233, R143, (_p*128 + _hi8*8 + _rbase + 1), RZ, CTRL_ALU(1)
            S_IADD3_I   R234, R143, (_p*128 + _hi8*8 + _rbase + 2), RZ, CTRL_ALU(1)
            S_IADD3_I   R235, R143, (_p*128 + _hi8*8 + _rbase + 3), RZ, CTRL_ALU(6)

            S_ISETP_U32_R CMP_LT, P0, R232, R132, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P1, R233, R132, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P2, R234, R132, CTRL_ALU(1)
            S_ISETP_U32_R CMP_LT, P3, R235, R132, CTRL_ALU(1)

            S_IMAD_WIDE_U32_R R176, R232, R130, R128, CTRL_WAIT(32, 1)
            S_IMAD_WIDE_U32_R R178, R233, R130, R128, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R180, R234, R130, R128, CTRL_ALU(1)
            S_IMAD_WIDE_U32_R R182, R235, R130, R128, CTRL_ALU(6)

            %if _g == 3 && _p == 0
                S_BAR_SYNC  CTRL_WAIT(3, 6)
            %else
                S_NOP       CTRL_WAIT(3, 1)
            %endif

            ; Normal write-back STG.E.64 (NOT .EF -> L2-warm for nvlink_ar!)
            S_STG_E_64  R176, 0, R160, CTRL_RD(5, 1), PRED_P0
            S_STG_E_64  R178, 0, R162, CTRL_RD(5, 1), PRED_P1
            S_STG_E_64  R180, 0, R164, CTRL_RD(5, 1), PRED_P2
            S_STG_E_64  R182, 0, R166, CTRL_RD(5, 2), PRED_P3
            %assign _g (_g + 1)
        %endrep
        %assign _p (_p + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

; SECTION 4: P1-1..P1-4 SINGLE-GEMM 256(N) x 128(M) 8-WARP KERNELS
;
; Common Single-GEMM 256x128 cbuf0 ABI:
;   0x160 u64 Y0_va         Segment 0 output ([B, ldY0] FP32 or FP16)
;   0x168 u64 W0_va         Segment 0 weights (F16 [M0, K] or SOA16 [M0/64, K/32, 2048])
;   0x170 u64 X_va          Activations ([B, K] row-major FP16)
;   0x178 u64 state_va      [+16] = u32 B (if state_va == 0, reads c0[0x1e4] = B_imm)
;   0x180 u32 M_total       Total output rows across fused segments (multiple of 128)
;   0x184 u32 K             Input dim (multiple of 32)
;   0x188 u32 ldX_bytes     X row stride in bytes (0 -> K * 2)
;   0x18c u32 out_flag      0=FP32 write, 1=FP32 res-add, 2=FP16 normal write-back STG.E.64
;   0x190 u32 ldY0          Segment 0 output stride in elements (0 -> M_total)
;   0x194 u32 swizzle_xy    DP only: 0 -> (bm=ctaid.x, bn=ctaid.y); 1 -> swapped
;   0x198 u64 sk_part_va    HSK only: [80, 256, 128] FP32 tail partial scratch (10 MiB)
;   0x1a0 u64 sk_head_va    HSK only: [80, 256, 128] FP32 head partial scratch (0 allowed if out_flag==0!)
;   0x1a8 u64 sk_ctr_va     HSK only: [80] u32 self-resetting arrival counters (320 B, init 0 once)
;   [P1-3 CTA-Uniform 2/3-Way Projection Fusion Extension]
;   0x1b0 u32 bm_split1     0=disabled; e.g. 40 (gdn_qkv_gate), 48 (att_qkv)
;   0x1b4 u32 bm_split2     0=2-way only; e.g. 52 (att_qkv)
;   0x1b8 u64 W1_va         Segment 1 weights (bm >= bm_split1)
;   0x1c0 u64 Y1_va         Segment 1 output  (bm >= bm_split1)
;   0x1c8 u32 ldY1          Segment 1 output stride (0 -> M_total)
;   0x1cc u32 qt_packed     qt0 | (qt1 << 8) | (qt2 << 16); 0=F16, 1=Q5K_SOA16, 2=Q6K_SOA16
;   0x1d0 u64 W2_va         Segment 2 weights (bm >= bm_split2)
;   0x1d8 u64 Y2_va         Segment 2 output  (bm >= bm_split2)
;   0x1e0 u32 ldY2          Segment 2 output stride (0 -> M_total)
;   0x1e4 u32 B_imm         Fallback B when state_va == 0
; ============================================================================

; Helper: Load batch B into %1 from state_va (0x178) [+16] or fallback c0[%2] if state_va==0.
; Uses scratch %3, %4, %5 and P0; bar 4 clear on exit!
%macro P1_LOAD_BATCH_B 5
    S_MOV_C0            %3, 0x178, CTRL_ALU(1)
    S_MOV_C0            %4, 0x17c, CTRL_ALU(1)
    S_MOV_C0            %1, %2,    CTRL_ALU(6)
    S_LOP3_R            %5, %3, %4, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, %5, 0, CTRL_YLD(13)
    S_LDG_E             %1, %3, 16, CTRL_WR(4, 2), PRED_P0
    S_NOP               CTRL_WAIT(16, 1)
%endmacro

; Helper: P1-3 CTA-Uniform 3-Way Segment Resolver
;   Input : R232 = bm (0..M_total/128 - 1)
;   Output: R234:R235 = W_seg_va, R236:R237 = Y_seg_va, R238 = ldY_seg,
;           R239 = bm_local, R240 = my_qt (0=F16, 1=Q5K, 2=Q6K)
;   args  : %1 = default_qt (0=force F16, 1=Q5K default if qt_packed==0,
;                            2=Q6K default if qt_packed==0, 3=always unpack qt_packed)
;   Preserves R211..R231! Clobbers R128..R155, R232..R241, P0..P5.
%macro P1_RESOLVE_SEG_SINGLE 1
    S_MOV_C0            R236, 0x160, CTRL_ALU(1)                    ; Y0_va
    S_MOV_C0            R237, 0x164, CTRL_ALU(1)
    S_MOV_C0            R234, 0x168, CTRL_ALU(1)                    ; W0_va
    S_MOV_C0            R235, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R140, 0x180, CTRL_ALU(1)                    ; M_total
    S_MOV_C0            R238, 0x190, CTRL_ALU(1)                    ; ldY0
    S_MOV_C0            R141, 0x1b0, CTRL_ALU(1)                    ; bm_split1
    S_MOV_C0            R142, 0x1b4, CTRL_ALU(1)                    ; bm_split2
    S_MOV_C0            R143, 0x1cc, CTRL_ALU(6)                    ; qt_packed

    S_ISETP_U32_I       CMP_NE, P0, R238, 0, CTRL_YLD(13)
    S_SEL_R             R238, R238, R140, P0, CTRL_ALU(1)           ; ldY0 ? ldY0 : M_total
    S_MOV_R             R239, R232, CTRL_ALU(1)                     ; bm_local = bm

%if %1 == 0
    S_MOV_I             R240, 0, CTRL_ALU(1)
%elif %1 == 3
    S_LOP3_I            R240, R143, 0xff, LOP3_AND, CTRL_ALU(1)
%else
    S_ISETP_U32_I       CMP_NE, P5, R143, 0, CTRL_YLD(13)           ; P5 = (qt_packed != 0)
    S_LOP3_I            R144, R143, 0xff, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R145, %1, CTRL_ALU(6)
    S_SEL_R             R240, R144, R145, P5, CTRL_ALU(1)
%endif

    ; Check seg1: (bm_split1 != 0) && (bm >= bm_split1)
    S_ISETP_U32_I       CMP_NE, P0, R141, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R232, R141, CTRL_ALU(1)
    S_MOV_I             R146, 1, CTRL_YLD(13)
    S_SEL_R             R144, R146, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R145, R146, RZ, P1, CTRL_ALU(6)
    S_LOP3_R            R144, R144, R145, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R144, 0, CTRL_YLD(13)           ; P2 = is_seg1

    S_MOV_C0            R147, 0x1b8, CTRL_ALU(1)                    ; W1_va
    S_MOV_C0            R148, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R149, 0x1c0, CTRL_ALU(1)                    ; Y1_va
    S_MOV_C0            R150, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R151, 0x1c8, CTRL_ALU(6)                    ; ldY1
    S_ISETP_U32_I       CMP_NE, P0, R151, 0, CTRL_YLD(13)
    S_SEL_R             R151, R151, R140, P0, CTRL_ALU(1)
    S_ISUB_R            R152, R232, R141, CTRL_ALU(6)               ; bm - bm_split1
    S_SEL_R             R234, R147, R234, P2, CTRL_ALU(1)
    S_SEL_R             R235, R148, R235, P2, CTRL_ALU(1)
    S_SEL_R             R236, R149, R236, P2, CTRL_ALU(1)
    S_SEL_R             R237, R150, R237, P2, CTRL_ALU(1)
    S_SEL_R             R238, R151, R238, P2, CTRL_ALU(1)
    S_SEL_R             R239, R152, R239, P2, CTRL_ALU(1)
%if %1 == 3
    S_SHF_R_U32_I       R153, R143, 8, CTRL_ALU(6)
    S_LOP3_I            R153, R153, 0xff, LOP3_AND, CTRL_ALU(6)
    S_SEL_R             R240, R153, R240, P2, CTRL_ALU(1)
%elif %1 != 0
    S_SHF_R_U32_I       R153, R143, 8, CTRL_ALU(6)
    S_LOP3_I            R153, R153, 0xff, LOP3_AND, CTRL_ALU(6)
    S_MOV_I             R154, %1, CTRL_ALU(6)
    S_SEL_R             R153, R153, R154, P5, CTRL_ALU(6)
    S_SEL_R             R240, R153, R240, P2, CTRL_ALU(1)
%endif

    ; Check seg2: (bm_split2 != 0) && (bm >= bm_split2)
    S_ISETP_U32_I       CMP_NE, P0, R142, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R232, R142, CTRL_YLD(13)
    S_SEL_R             R144, R146, RZ, P0, CTRL_ALU(1)
    S_SEL_R             R145, R146, RZ, P1, CTRL_ALU(6)
    S_LOP3_R            R144, R144, R145, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R144, 0, CTRL_YLD(13)           ; P3 = is_seg2

    S_MOV_C0            R147, 0x1d0, CTRL_ALU(1)                    ; W2_va
    S_MOV_C0            R148, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R149, 0x1d8, CTRL_ALU(1)                    ; Y2_va
    S_MOV_C0            R150, 0x1dc, CTRL_ALU(1)
    S_MOV_C0            R151, 0x1e0, CTRL_ALU(6)                    ; ldY2
    S_ISETP_U32_I       CMP_NE, P0, R151, 0, CTRL_YLD(13)
    S_SEL_R             R151, R151, R140, P0, CTRL_ALU(1)
    S_ISUB_R            R152, R232, R142, CTRL_ALU(6)               ; bm - bm_split2
    S_SEL_R             R234, R147, R234, P3, CTRL_ALU(1)
    S_SEL_R             R235, R148, R235, P3, CTRL_ALU(1)
    S_SEL_R             R236, R149, R236, P3, CTRL_ALU(1)
    S_SEL_R             R237, R150, R237, P3, CTRL_ALU(1)
    S_SEL_R             R238, R151, R238, P3, CTRL_ALU(1)
    S_SEL_R             R239, R152, R239, P3, CTRL_ALU(1)
%if %1 == 3
    S_SHF_R_U32_I       R153, R143, 16, CTRL_ALU(6)
    S_LOP3_I            R153, R153, 0xff, LOP3_AND, CTRL_ALU(6)
    S_SEL_R             R240, R153, R240, P3, CTRL_ALU(1)
%elif %1 != 0
    S_SHF_R_U32_I       R153, R143, 16, CTRL_ALU(6)
    S_LOP3_I            R153, R153, 0xff, LOP3_AND, CTRL_ALU(6)
    S_MOV_I             R154, %1, CTRL_ALU(6)
    S_SEL_R             R153, R153, R154, P5, CTRL_ALU(6)
    S_SEL_R             R240, R153, R240, P3, CTRL_ALU(1)
%endif
%endmacro

; Helper: Setup X walking pointer (R192:193, R198, R199, R201.B0) + W pointers (R194:197) +
;   SMEM active regs (R204..R207) + zero accs R0..R127 for Single-GEMM 256x128!
;   Inputs: R211=tid, R212=sts_B0_f16, R213=B, R220..R225=SMEM bases/row_g/k_chunk,
;           R234:R235=W_seg_va, R239=bm_local,
;           R160=bn, R161=k_start, R162=k_len, R163=K_tiles, R164=ldX_bytes
;   args  : %1 = mode (0=F16, 1=Q5K, 2=Q6K)
;   Preserves R211..R231 and R236..R239 (Y_seg_va, ldY_seg, bm_local)!
%macro P1_SETUP_XW_SINGLE 1
    P1_ZERO_ACC_128

    S_MOV_I             R202, P1_F32_ONE, CTRL_ALU(1)
    S_MOV_I             R203, 1, CTRL_ALU(1)
    S_MOV_R             R204, R220, CTRL_ALU(1)                     ; sts_A0
    S_MOV_R             R206, R222, CTRL_ALU(1)                     ; lds_A0
    S_MOV_R             R207, R223, CTRL_ALU(1)                     ; lds_B0
    S_IADD3_I           R210, R162, -1, RZ, CTRL_ALU(1)             ; k_rem = k_len - 1

    ; X bounds predicates P3..P6 -> pack into R201 byte 0!
    S_IMAD_I            R165, R160, 256, R224, CTRL_ALU(6)          ; n0 = bn*256 + row_g
    S_IADD3_I           R166, R165, 64,  RZ, CTRL_ALU(1)            ; n1
    S_IADD3_I           R167, R165, 128, RZ, CTRL_ALU(1)            ; n2
    S_IADD3_I           R168, R165, 192, RZ, CTRL_ALU(6)            ; n3
    S_ISETP_U32_R       CMP_LT, P3, R165, R213, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R166, R213, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R167, R213, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, R168, R213, CTRL_YLD(13)
    P1_S_P2R            R201, RZ, 0x78, CTRL_ALU(6)

    ; Single walking X ptr R192:193 = X_va + n0*ldX_bytes + k_start*64 + k_chunk*16
    S_MOV_C0            R192, 0x170, CTRL_ALU(1)
    S_MOV_C0            R193, 0x174, CTRL_ALU(1)
    S_SHL_I             R169, R161, 6, CTRL_ALU(1)                  ; k_start * 64
    S_SHL_I             R170, R225, 4, CTRL_ALU(6)                  ; k_chunk * 16
    S_IADD3_R           R169, R169, R170, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R192, R165, R164, R192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R192, R169, 1,    R192, CTRL_ALU(1)

    ; R198 = 64 * ldX_bytes, R199 = (64 - 192 * ldX_bytes) u32
    S_SHL_I             R198, R164, 6, CTRL_ALU(6)
    S_IMAD_I            R170, R198, 3, RZ, CTRL_ALU(6)
    S_MOV_I             R171, 64, CTRL_ALU(6)
    S_ISUB_R            R199, R171, R170, CTRL_ALU(1)

    ; SMSP-isolated sub_tile (R172) & ltid (R173)
    S_SHF_R_U32_I       R172, R211, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R173, R211, 1, CTRL_ALU(1)
    S_LOP3_I            R174, R211, 0x1f, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R172, R172, 1, LOP3_AND, CTRL_ALU(1)        ; sub_tile (0..1)
    S_LOP3_3I           R173, R173, 0x60, R174, LOP3_AB_OR_C, CTRL_ALU(6) ; ltid (0..127)

%if %1 == 0
    ; Coalesced F16 W pointers: k_chunk_w = ltid & 3, uw = ltid >> 2
    ; row_w0 = (uw & 0x18) | (u1 << 2) | (u2 << 1) | u0
    S_MOV_R             R205, R212, CTRL_ALU(1)                     ; sts_B0_f16
    S_LOP3_I            R175, R173, 3, LOP3_AND, CTRL_ALU(1)        ; k_chunk_w
    S_SHF_R_U32_I       R176, R173, 2, CTRL_ALU(6)                  ; uw (0..31)
    S_LOP3_I            R177, R176, 1, LOP3_AND, CTRL_ALU(1)        ; u0
    S_SHF_R_U32_I       R178, R176, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R179, R176, 2, CTRL_ALU(1)
    S_LOP3_I            R180, R176, 0x18, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R178, R178, 1, LOP3_AND, CTRL_ALU(1)        ; u1
    S_LOP3_I            R179, R179, 1, LOP3_AND, CTRL_ALU(6)        ; u2
    S_IMAD_I            R180, R178, 4, R180, CTRL_ALU(6)
    S_IMAD_I            R180, R179, 2, R180, CTRL_ALU(6)
    S_IADD3_R           R180, R180, R177, RZ, CTRL_ALU(6)           ; row_w0 (0..31)
    S_IMAD_I            R181, R172, 64, R180, CTRL_ALU(6)           ; sub_tile*64 + row_w0
    S_IMAD_I            R181, R239, 128, R181, CTRL_ALU(6)          ; m_w0 = bm_local*128 + ...
    S_SHL_I             R182, R161, 6, CTRL_ALU(1)                  ; k_start * 64
    S_SHL_I             R183, R175, 4, CTRL_ALU(6)                  ; k_chunk_w * 16
    S_IADD3_R           R182, R182, R183, RZ, CTRL_ALU(6)           ; w_col_bytes
    S_SHL_I             R185, R163, 6, CTRL_ALU(6)                  ; ldW_bytes = K_tiles * 64 = K * 2 (NEVER ldX_bytes!)
    S_IMAD_WIDE_U32_R   R194, R181, R185, R234, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R194, R182, 1,    R194, CTRL_ALU(6)         ; W0_ptr
    S_SHL_I             R184, R185, 5, CTRL_ALU(6)                  ; 32 * ldW_bytes
    S_IMAD_WIDE_U32_I   R196, R184, 1,    R194, CTRL_ALU(6)         ; W1_ptr = W0_ptr + 32*ldW_bytes
%else
    ; SOA16 Quant W pointer: bm64 = bm_local*2 + sub_tile
    ; W0_ptr = W_seg_va + (bm64 * K_tiles + k_start) * 2048 + ltid * 16
    S_MOV_R             R205, R221, CTRL_ALU(1)                     ; sts_B0_q
    S_IMAD_I            R175, R239, 2, R172, CTRL_ALU(6)            ; bm64
    S_IMAD_R            R176, R175, R163, R161, CTRL_ALU(6)         ; bm64 * K_tiles + k_start
    S_IMAD_WIDE_U32_I   R194, R176, 2048, R234, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R194, R173, 16,   R194, CTRL_ALU(6)
%if %1 == 1
    S_LOP3_I            R177, R173, 1, LOP3_AND, CTRL_ALU(6)        ; half
    S_ISETP_U32_I       CMP_EQ, P1, R177, 0, CTRL_YLD(13)           ; P1 = (half == 0)
%endif
%endif
%endmacro

; Helper: Direct Epilogue for Single-GEMM 256x128 (out_flag=0 FP32, 1 FP32+res, 2 FP16)
;   Inputs: R236:R237=Y_seg_va, R238=ldY_seg, R239=bm_local, R160=bn, R213=B, R211=tid
;   args  : %1 = unique_lbl, %2 = done_lbl
%macro P1_DIRECT_EPILOGUE_SINGLE 2
    S_MOV_C0            R165, 0x18c, CTRL_ALU(6)                    ; out_flag
    S_ISETP_U32_I       CMP_EQ, P6, R165, 2, CTRL_ALU(1)            ; P6 = (out_flag == 2)
    S_ISETP_U32_I       CMP_EQ, P5, R165, 1, CTRL_YLD(13)           ; P5 = (out_flag == 1)
    S_SHL_I             R131, R160, 8, CTRL_ALU(1)                  ; n_base = bn * 256
    S_MOV_R             R132, R213, CTRL_ALU(1)                     ; n_limit = B
    S_BRA               .%1_epf16, PRED_P6, CTRL_ALU(5)

    ; FP32 write (out_flag==0) or FP32 residual-add (out_flag==1)
    S_IMAD_WIDE_U32_I   R128, R239, 512, R236, CTRL_ALU(1)          ; Y_seg + bm_local*128*4
    S_SHL_I             R130, R238, 2, CTRL_ALU(6)                  ; ldY_seg * 4
    P1_EPILOGUE_FP32_256x128 0, 1, %1_ep32
    S_BRA               %2, PRED_PT, CTRL_ALU(5)

.%1_epf16:
    ; FP16 normal write-back STG.E.64 (L2-warm for nvlink_ar!)
    S_IMAD_WIDE_U32_I   R128, R239, 256, R236, CTRL_ALU(1)          ; Y_seg + bm_local*128*2
    S_SHL_I             R130, R238, 1, CTRL_ALU(6)                  ; ldY_seg * 2
    P1_EPILOGUE_FP16_256x128
    S_BRA               %2, PRED_PT, CTRL_ALU(5)
%endmacro

; ============================================================================
; KERNEL 4: k_gemm_f16_256x128_8w_dp_sm70
;   Pure FP16 256(N)x128(M) 8-warp DP + P1-3 CTA-uniform 2/3-way fusion!
;   grid = (M_total/128, ceil(B/256), 1) [swizzle_xy=0] or swapped [swizzle_xy=1]
;   block = 256, regs = 255 (MaxR=R241), smem = 0xC400 (0x11 64KB carveout)
; ============================================================================
align 256
k_gemm_f16_256x128_8w_dp_sm70:
    S_S2R               R211, SR_TID_X,   CTRL_WR(0, 1)             ; tid (0..255)
    S_S2R               R214, SR_CTAID_X, CTRL_WR(1, 1)             ; cx
    S_S2R               R215, SR_CTAID_Y, CTRL_WR(2, 1)             ; cy
    P1_LOAD_BATCH_B     R213, 0x1e4, R232, R233, R234
    S_ISETP_U32_I       CMP_EQ, P0, R213, 0, CTRL_WAIT_YLD(7, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R232, 0x194, CTRL_ALU(6)                    ; swizzle_xy
    S_ISETP_U32_I       CMP_NE, P0, R232, 0, CTRL_YLD(13)
    S_SEL_R             R232, R215, R214, P0, CTRL_ALU(1)           ; bm
    S_SEL_R             R216, R214, R215, P0, CTRL_ALU(6)           ; bn (saved in R216!)
    S_MOV_R             R217, R232, CTRL_ALU(1)                     ; bm (saved in R217!)

    P1_PRECOMP_SMEM_256x128 0
    S_MOV_R             R232, R217, CTRL_ALU(6)
    P1_RESOLVE_SEG_SINGLE 0                                         ; -> W_seg, Y_seg, ldY_seg, bm_local

    S_MOV_C0            R163, 0x184, CTRL_ALU(1)                    ; K
    S_MOV_C0            R164, 0x188, CTRL_ALU(6)                    ; ldX_bytes
    S_SHL_I             R165, R163, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P0, R164, 0, CTRL_YLD(13)
    S_SEL_R             R164, R164, R165, P0, CTRL_ALU(1)
    S_SHF_R_U32_I       R163, R163, 5, CTRL_ALU(6)                  ; K_tiles
    S_MOV_R             R160, R216, CTRL_ALU(1)                     ; bn
    S_MOV_I             R161, 0, CTRL_ALU(1)                        ; k_start = 0
    S_MOV_R             R162, R163, CTRL_ALU(6)                     ; k_len = K_tiles

    ; Save Y_seg, ldY_seg, bm_local in R226..R229 across K-loop!
    S_MOV_R             R226, R236, CTRL_ALU(1)
    S_MOV_R             R227, R237, CTRL_ALU(1)
    S_MOV_R             R228, R238, CTRL_ALU(1)
    S_MOV_R             R229, R239, CTRL_ALU(6)

    P1_SETUP_XW_SINGLE  0
    P1_PROLOGUE_STAGE0_256x128 0, 0x100
    P1_BRANCH_DEAD_HALF_N 0, .dpf16_hlp_chk
    S_ISETP_U32_I       CMP_GT, P0, R210, 0, CTRL_YLD(13)
    S_BRA               .dpf16_tail, PRED_NP0, CTRL_ALU(5)
    P1_KLOOP_256x128_F16 0x100, .dpf16_klp
.dpf16_tail:
    P1_TAIL_256x128     0x100
    S_BRA               .dpf16_after_tail, PRED_PT, CTRL_ALU(5)
.dpf16_hlp_chk:
    S_ISETP_U32_I       CMP_GT, P0, R210, 0, CTRL_YLD(13)
    S_BRA               .dpf16_hlp_end, PRED_NP0, CTRL_ALU(5)
    P1_KLOOP_HELPER_256x128 0, .dpf16_hlp
.dpf16_hlp_end:
    S_BAR_SYNC          CTRL_WAIT(4, 6)
.dpf16_after_tail:

    S_MOV_R             R236, R226, CTRL_ALU(1)
    S_MOV_R             R237, R227, CTRL_ALU(1)
    S_MOV_R             R238, R228, CTRL_ALU(1)
    S_MOV_R             R239, R229, CTRL_ALU(1)
    S_MOV_R             R160, R216, CTRL_ALU(6)
    P1_DIRECT_EPILOGUE_SINGLE dpf16, .dpf16_exit
.dpf16_exit:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; SECTION 7: TRACK D B=1..8 SOA16 DECODE GEMVs (100%-COALESCED LDG.E.128.EF!)
;   Upgrades Track D's 50%-coalesced tid*32 4K loads -> 100%-coalesced 16-sector
;   SOA16 loads (W_ptr0 R40:41 + W_ptr1 R60:61), MaxR = R61 <= R63 (regs = 64)!
;   100% drop-in ABI compatible with k_gemv_bn8_hmma_q{5,6}k_4k_f32_sm70!
;   grid = (M / 128, split_k, 1), block = 128, regs = 64, smem = 0x2200
; ============================================================================

%macro P1_BN8_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro P1_BN8_UNPACK_Q5K 6
    ; args: wa, wb, wc, sc_r, bias_r, one_r -> R16..R23 (clobbers R24..R27, XU bars 0..3)
    S_SHF_R_U32_2R      R24, RZ, 14, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 19, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 24, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 29, %1, CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R24, R25, R26, R27, %4, %5, R16, R17

    S_SHF_R_U32_I       R24, %1, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %1, 7,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 14, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 19, %2, CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R24, R25, R26, R27, %4, %5, R18, R19

    S_SHF_R_U32_2R      R24, RZ, 24, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 29, %2, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, %2, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R27, %2, 7,  CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R24, R25, R26, R27, %4, %5, R20, R21

    S_SHF_R_U32_2R      R24, RZ, 17, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 22, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 27, %3, CTRL_ALU(1)
    S_MOV_R             R27, %3,     CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007c0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R24, R25, R26, R27, %4, %5, R22, R23
%endmacro

%macro P1_BN8_UNPACK_Q6K 7
    ; args: wa, wb, wc, sc_r, bias_r, one_r, has_bias (0=compute -1.5*sc, 1=bias preloaded)
%if %7 == 0
    S_FMUL_I            %5, %4, P1_F32_NEG_1P5, CTRL_ALU(6)
%endif
    S_SHF_R_U32_2R      R24, RZ, 15, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 21, %1, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 27, %1, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, %1, 1,  CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R24, R25, R26, R27, %4, %5, R16, R17

    S_SHF_R_U32_I       R24, %1, 7,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 15, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 21, %2, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 27, %2, CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R24, R25, R26, R27, %4, %5, R18, R19

    S_SHF_R_U32_I       R24, %2, 1,  CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %2, 7,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R26, RZ, 15, %3, CTRL_ALU(1)
    S_SHF_R_U32_2R      R27, RZ, 21, %3, CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R24, R25, R26, R27, %4, %5, R20, R21

    S_SHF_R_U32_2R      R24, RZ, 27, %3, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, %3, 1,  CTRL_ALU(1)
    S_SHF_R_U32_I       R26, %3, 7,  CTRL_ALU(1)
    S_SHF_R_U32_I       R27, %1, 13, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, %2, 11, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, %3, 9,  CTRL_ALU(6)
    S_LOP3_3I           R24, R24, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R25, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R26, 0x007e0000, %6, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R27, 0x00060000, %6, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R27, R28, 0x00180000, R27, LOP3_AB_OR_C, CTRL_ALU(6)
    S_LOP3_3I           R27, R29, 0x00600000, R27, LOP3_AB_OR_C, CTRL_ALU(6)
    P1_P0_FFMA4_PACK    R24, R25, R26, R27, %4, %5, R22, R23
%endmacro

; Generator for k_gemv_bn8_hmma_{q5k,q6k,q5k_q6fmt}_soa16_sm70 (mode: 0=Q5K, 1=Q6K, 2=Q5K_Q6FMT)
%macro P1_DEFINE_BN8_SOA16 3
align 256
%1:
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)              ; tid (0..127)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)              ; bm
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)              ; sk_id
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)              ; lane (0..31)

    ; Zero R0..R7 via 4x CS2R SRZ
    P1_S_CS2R_SRZ       R0, CTRL_ALU(2)
    P1_S_CS2R_SRZ       R2, CTRL_ALU(2)
    P1_S_CS2R_SRZ       R4, CTRL_ALU(2)
    P1_S_CS2R_SRZ       R6, CTRL_ALU(2)

    S_MOV_C0            R10, 0x178, CTRL_ALU(1)                     ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)                     ; K
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)                     ; split_k
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)                     ; B_imm
    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2

    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(31, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_SHF_R_U32_I       R15, R12, 5, CTRL_ALU(1)                    ; K_tiles = K >> 5
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .%3_nosk, PRED_P2, CTRL_ALU(5)

    S_IADD3_R           R16, R15, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, -1, RZ, CTRL_ALU(6)
    P1_RCP_U32          R18, R13
    P1_EXACT_DIV_U32    R19, R16, R13, R18, R20, R21
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R15, CTRL_ALU(6)
    S_BRA               .%3_skok, PRED_PT, CTRL_ALU(5)

.%3_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R15, CTRL_ALU(6)

.%3_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; 100%-coalesced SOA16 W_ptr0 (R40:41, bm64=bm*2) & W_ptr1 (R60:61, bm64=bm*2+1)!
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(1)
    S_SHL_I             R16, R8, 1, CTRL_ALU(6)                     ; bm * 2
    S_IMAD_R            R16, R16, R15, R53, CTRL_ALU(6)             ; (bm*2)*K_tiles + kt_start
    S_IMAD_WIDE_U32_I   R40, R16, 2048, R40, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R57, 16,   R40, CTRL_ALU(6)            ; W_ptr0
    S_IMAD_WIDE_U32_I   R60, R15, 2048, R40, CTRL_ALU(1)            ; W_ptr1 = W_ptr0 + K_tiles*2048

    ; X loader setup (tid < 32 loads smem_X[8, 32])
    S_SHF_R_U32_I       R17, R57, 2, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R57, 32, CTRL_YLD(13)
    S_SEL_R             R19, R17, R14, P1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R19, R14, CTRL_ALU(6)

    S_MOV_C0            R42, 0x170, CTRL_ALU(1)
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R20, R53, 5, CTRL_ALU(1)
    S_SHL_I             R21, R18, 3, CTRL_ALU(6)
    S_IADD3_R           R20, R20, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R20, R17, R12, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R20, 2, R42, CTRL_ALU(6)

    S_LOP3_I            R21, R17, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R21, R18, R21, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_IMAD_I            R48, R17, 64, R21, CTRL_ALU(6)

    ; W SMEM store offsets: row_ld = tid>>1, half = tid&1
    S_SHF_R_U32_I       R17, R57, 1, CTRL_ALU(1)
    S_LOP3_I            R18, R57, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P5, R18, 0, CTRL_ALU(1)
    S_SHL_I             R19, R18, 1, CTRL_ALU(1)
    S_LOP3_I            R20, R17, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R44, R17, 64, R20, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 0x0200, RZ, CTRL_ALU(6)
    S_LOP3_I            R45, R44, 16, LOP3_XOR, CTRL_ALU(4)
    S_IADD3_I           R46, R44, 0x1000, RZ, CTRL_ALU(1)
    S_IADD3_I           R47, R45, 0x1000, RZ, CTRL_ALU(6)

    ; HMMA read bases for 4-quadpair BN=8 x BM_warp=32
    S_SHF_R_U32_I       R17, R57, 5, CTRL_ALU(1)
    S_LOP3_I            R18, R58, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4, CTRL_ALU(1)
    S_LOP3_I            R20, R58, 12, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R21, R19, 4, R18, CTRL_ALU(6)
    S_IMAD_I            R22, R20, 2, R21, CTRL_ALU(6)
    S_SHL_I             R49, R21, 6, CTRL_ALU(1)
    S_LOP3_I            R51, R21, 3, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R50, R22, 6, CTRL_ALU(1)
    S_LOP3_I            R52, R22, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R50, R17, 0x0800, R50, CTRL_ALU(6)
    S_IADD3_I           R50, R50, 0x0200, RZ, CTRL_ALU(6)

    S_MOV_I             R55, P1_F32_ONE, CTRL_ALU(1)
    S_MOV_I             R56, 1, CTRL_ALU(6)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .%3_ep, PRED_P2, CTRL_ALU(5)

    ; Prefetch tile 0: 2x 100%-coalesced LDG.E.128.EF (bar 4) + X LDG (bar 5)
    S_LDG_E_128_EF      R32, R40, 0, CTRL_WR(4, 1)
    S_LDG_E_128_EF      R36, R60, 0, CTRL_WR(4, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(5, 2), PRED_P0

.%3_klp:
    S_NOP               CTRL_WAIT(32, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2), PRED_P1

    S_IMAD_WIDE_U32_I   R40, R56, 2048, R40, CTRL_WAIT(48, 1)
    S_IMAD_WIDE_U32_I   R60, R56, 2048, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R56, 64,   R42, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)

%if %2 == 0
    ; Q5K_SOA16: R35 = m0 sc/bias, R39 = m1 sc/bias
    S_SHFL_BFLY         R28, R35, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R29, R39, 1, CTRL_WR(1, 4)
    S_SEL_R             R30, R35, R28, P5, CTRL_WAIT(3, 1)          ; sc_m0
    S_SEL_R             R31, R28, R35, P5, CTRL_ALU(1)              ; bias_m0
    S_SEL_R             R35, R39, R29, P5, CTRL_ALU(1)              ; sc_m1
    S_SEL_R             R39, R29, R39, P5, CTRL_ALU(6)              ; bias_m1
    P1_BN8_UNPACK_Q5K   R32, R33, R34, R30, R31, R55
    S_STS_128           R44, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R45, 0, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    P1_BN8_UNPACK_Q5K   R36, R37, R38, R35, R39, R55
    S_STS_128           R46, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R47, 0, R20, CTRL_RD(5, 2)
%elif %2 == 2
    ; Q5K_Q6FMT_SOA16: R35 = m0 sc_64/bias_64, R39 = m1 sc_64/bias_64
    S_SHFL_BFLY         R28, R35, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R29, R39, 1, CTRL_WR(1, 4)
    S_SEL_R             R30, R35, R28, P5, CTRL_WAIT(3, 1)
    S_SEL_R             R31, R28, R35, P5, CTRL_ALU(1)
    S_SEL_R             R35, R39, R29, P5, CTRL_ALU(1)
    S_SEL_R             R39, R29, R39, P5, CTRL_ALU(6)
    P1_BN8_UNPACK_Q6K   R32, R33, R34, R30, R31, R55, 1
    S_STS_128           R44, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R45, 0, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    P1_BN8_UNPACK_Q6K   R36, R37, R38, R35, R39, R55, 1
    S_STS_128           R46, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R47, 0, R20, CTRL_RD(5, 2)
%else
    ; Q6K_SOA16: 0 SHFL! R35 = sc_m0, R39 = sc_m1
    P1_BN8_UNPACK_Q6K   R32, R33, R34, R35, R30, R55, 0
    S_STS_128           R44, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R45, 0, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    P1_BN8_UNPACK_Q6K   R36, R37, R38, R39, R30, R55, 0
    S_STS_128           R46, 0, R16, CTRL_RD(5, 1)
    S_STS_128           R47, 0, R20, CTRL_RD(5, 2)
%endif

    ; Prefetch NEXT tile's W in parallel with BAR.SYNC + HMMA!
    S_LDG_E_128_EF      R32, R40, 0, CTRL_WR(4, 1), PRED_P6
    S_LDG_E_128_EF      R36, R60, 0, CTRL_WR(4, 1), PRED_P6
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    %assign _ck 0
    %rep 4
        S_LOP3_I        R24, R51, _ck, LOP3_XOR, CTRL_ALU(1)
        S_LOP3_I        R25, R52, _ck, LOP3_XOR, CTRL_ALU(6)
        S_SHL_I         R24, R24, 4, CTRL_ALU(1)
        S_SHL_I         R25, R25, 4, CTRL_ALU(6)
        S_IADD3_R       R24, R49, R24, RZ, CTRL_ALU(1)
        S_IADD3_R       R25, R50, R25, RZ, CTRL_ALU(6)
        %if _ck == 0
            S_LDS_128   R16, R24, 0, CTRL_WR(0, 1)
        %else
            S_LDS_128   R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
        %endif
        S_LDS_128       R20, R25, 0, CTRL_WR(0, 2)
        P1_BN8_HMMA_RC4 0, 16, 20, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
        P1_BN8_HMMA_RC4 0, 18, 22, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %assign _ck (_ck + 1)
    %endrep

    S_BAR_SYNC          CTRL_WAIT(2, 6)
    S_BRA               .%3_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(5, 2), PRED_P0
    S_BRA               .%3_klp, PRED_PT, CTRL_ALU(5)

.%3_ep:
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_SHF_R_U32_I       R10, R57, 5,  CTRL_ALU(1)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_SHL_I             R15, R10, 10, CTRL_ALU(1)
    S_SHL_I             R11, R11, 7,  CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 256, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 272, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)

    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2

    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(6)

    S_IMAD_I            R26, R8, 128, R57, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R57, 5, CTRL_ALU(1)
    S_LOP3_I            R28, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R27, R27, 10, CTRL_ALU(1)
    S_SHL_I             R28, R28, 2,  CTRL_ALU(6)
    S_IADD3_R           R27, R27, R28, RZ, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GT, P4, R23, 1, CTRL_YLD(13)
    S_BRA               .%3_ep_direct, PRED_NP4, CTRL_ALU(5)

    S_IMAD_R            R28, R24, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R28, R9, R28, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R28, 4, R16, CTRL_ALU(6)
    S_MOV_I             R29, 0, CTRL_ALU(6)
.%3_sk_stlp:
    S_ISETP_U32_R       CMP_GE, P2, R29, R24, CTRL_YLD(13)
    S_BRA               .%3_done, PRED_P2, CTRL_ALU(5)
    S_LDS               R30, R27, 0, CTRL_WR(0, 4)
    S_STG_E             R16, 0, R30, CTRL_RD_WAIT(5, 1, 2)
    S_IADD3_I           R27, R27, 128, RZ, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R16, R21, 4, R16, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .%3_sk_stlp, PRED_PT, CTRL_ALU(5)

.%3_ep_direct:
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .%3_ep_f16, PRED_P4, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R26, 4, R16, CTRL_ALU(6)
    S_MOV_I             R29, 0, CTRL_ALU(6)
.%3_f32_lp:
    S_ISETP_U32_R       CMP_GE, P2, R29, R24, CTRL_YLD(13)
    S_BRA               .%3_done, PRED_P2, CTRL_ALU(5)
    S_LDS               R30, R27, 0, CTRL_WR(0, 2)
    S_LDG_E             R31, R16, 0, CTRL_WR(1, 2), PRED_P5
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(8), PRED_P5
    S_STG_E             R16, 0, R30, CTRL_RD(5, 2)
    S_IADD3_I           R27, R27, 128, RZ, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R16, R21, 4, R16, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .%3_f32_lp, PRED_PT, CTRL_ALU(5)

.%3_ep_f16:
    S_IMAD_WIDE_U32_I   R16, R26, 2, R16, CTRL_ALU(6)
    S_MOV_I             R29, 0, CTRL_ALU(6)
.%3_f16_lp:
    S_ISETP_U32_R       CMP_GE, P2, R29, R24, CTRL_YLD(13)
    S_BRA               .%3_done, PRED_P2, CTRL_ALU(5)
    S_LDS               R30, R27, 0, CTRL_WR(0, 4)
    S_F2F_F16_F32       R30, R30, CTRL_WR_WAIT(1, 1, 4)
    S_STG_E_U16         R16, 0, R30, CTRL_RD_WAIT(5, 2, 2)
    S_IADD3_I           R27, R27, 128, RZ, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R16, R21, 2, R16, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 1, RZ, CTRL_ALU(6)
    S_BRA               .%3_f16_lp, PRED_PT, CTRL_ALU(5)

.%3_done:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%endmacro

P1_DEFINE_BN8_SOA16 k_gemv_bn8_hmma_q5k_soa16_sm70,       0, bn8q5
P1_DEFINE_BN8_SOA16 k_gemv_bn8_hmma_q6k_soa16_sm70,       1, bn8q6
P1_DEFINE_BN8_SOA16 k_gemv_bn8_hmma_q5k_q6fmt_soa16_sm70, 2, bn8q56
