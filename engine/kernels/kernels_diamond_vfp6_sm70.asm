; ============================================================================
; kernels_diamond_vfp6_sm70.asm - DIAMOND Volta SM70 Kernel Suite
;   Pure NASM -> Native NVIDIA Volta SM70 (GV100: Tesla V100) SASS.
;   Zero nvcc. Zero ptxas. Zero libc. Zero libcuda.so.
;
; Four High-Impact Volta SM70 Kernel Families (8 kernels, 100% self-contained):
;   Family A - V100-FP6 (E2M3, g=64 FP16) Distance-8 {s, m0} Zero-Gap RD32:
;     1. k_gemv_bn8_hmma_vfp6_sm70          grid=(M_eff/32, sk, 1), blk=256 (8w), regs=64, smem=0x2400
;        - Exact 18.5-inst Distance-8 unpack (14.5 INT32 + 4 non-FTZ HMUL2,
;          S_eff = FP16(S * 16384.0), 0 F2F, 0 I2F, 0 HADD2, 0 LUT)
;        - Tile QT_VFP6_RD32 = 120: 6,400 B per [32 rows x 256 K] = 6.250 bpw (256B-aligned)
;     2. k_dq_vfp6_f16_sm70                 grid=(M/32, n_sb, 1),   blk=256 (8w), regs=64, smem=0x4000
;        - Prefill Stage-1 V100-FP6 -> row-major FP16 feeding Q20 h884 GEMMs
;
;   Family B - INT8 (g=64 FP16) Sensitive Layers & FR-Spec 64K Dual-Mode lm_head:
;     3. k_gemv_bn8_hmma_i8g64_sm70         grid=(M_eff/32, sk, 1), blk=256 (8w), regs=64, smem=0x2400
;        - Exact 12-inst/8-wt PRMT(0x6400)+HADD2(-1152h)+HMUL2(S) unpack (0.0 err!)
;        - Tile QT_I8G64_RD32 = 121: 8,448 B per [32 rows x 256 K] = 1.03125 B/wt (256B-aligned)
;        - Supports c0[0x194] M_active (0 -> full M=124,160 Verify; 32,768 -> FR-Spec 64K Draft!)
;     4. k_dq_i8g64_f16_sm70                grid=(M/32, n_sb, 1),   blk=256 (8w), regs=64, smem=0x4000
;        - Prefill Stage-1 INT8 g=64 -> row-major FP16 feeding Q20 h884 GEMMs
;     5. k_frspec_remap_top16_sm70          grid=((N+127)/128,1,1), blk=128 (4w), regs=32, smem=0x0
;        - Remaps FR-Spec permuted IDs via perm_to_vocab[vocab_size] LUT (stride=4 or 8)
;
;   Family C - Q8_0_64 (FP32-Scale, g=64 RoPE/NoPE Isolated) KV Cache + IDP4A FlashDecoding:
;     6. k_kv_write_q8_0_64_sm70            grid=(2, B, 1),         blk=128 (4w), regs=48, smem=0x400
;        - Quantizes K & V (D=256 -> 4 exact g=64 blocks isolating RoPE[0..63] from NoPE[64..255])
;        - 17.00 KiB/tok/GPU (256K context = 4.25 GiB/GPU), FP32 scales (0 FP16 overflow!)
;        - Optional fused K-RMSNorm(256, 1e-6) + split-half RoPE64 when k_norm_va != 0
;     7. k_flash_decode_q8_0_64_idp4a_sm70  grid=(2, split_k, 1),   blk=384(12w), regs=64, smem=0xE400
;        - Cooperative TILE_P=16 LDG.E.128.EF wave -> 48x KV reuse (6 GQA heads x B<=8)
;        - Native Volta IDP.4A.S8.S8 Q*K^T + Magic-Float INT->FP32 + online softmax + P*V
;        - Zero O-SMEM fast path for B<=2; tiled O-SMEM (57 KiB <= 64 KiB carveout) for B=3..8
;     8. k_flash_decode_q8_0_64_red_sm70    grid=(12, B, 1),        blk=32  (1w), regs=48, smem=0x0
;        - Online log-sum-exp Split-K combine + optional * sigmoid(gate) -> FP16 [B, 12, 256]
; ============================================================================

; Guarded shared FP32 / helper definitions (100% standalone AND co-include safe)
%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_NEG_INF
%define F32_NEG_INF             0xff800000
%endif
%ifndef F32_NEG_BIG
%define F32_NEG_BIG             0xf1800000      ; ~-1.267e30f (safe softmax sentinel)
%endif
%ifndef F32_LOG2E
%define F32_LOG2E               0x3fb8aa3b      ; +1.44269504f
%endif
%ifndef F32_NEG_LOG2E
%define F32_NEG_LOG2E           0xbfb8aa3b      ; -1.44269504f
%endif
%ifndef F32_INV_256
%define F32_INV_256             0x3b800000      ; 1.0f / 256.0f
%endif
%ifndef F32_EPS_1E6
%define F32_EPS_1E6             0x358637bd      ; 1e-6f
%endif
%ifndef F32_INV_SQRT256
%define F32_INV_SQRT256         0x3d800000      ; 1.0f / 16.0f = 0.0625f
%endif
%ifndef F32_MAGIC_U32
%define F32_MAGIC_U32           0x4b000000      ; 2^23 (8388608.0f)
%endif
%ifndef F32_NEG_MAGIC_P128
%define F32_NEG_MAGIC_P128      0xcb000080      ; -(2^23 + 128)
%endif
%ifndef LOP3_AB_OR_C
%define LOP3_AB_OR_C            0xea
%endif
%macro DIA_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; DIAMOND-local constants (100% DIA_-prefixed -> zero macro/constant collisions)
%define DIA_F32_127             0x42fe0000      ; 127.0f
%define DIA_F32_INV_127         0x3c010204      ; 1.0f / 127.0f (0.007874016f)
%define DIA_F16X2_1024          0x64006400      ; {+1024.0h, +1024.0h}
%define DIA_F16X2_NEG_1152      0xe480e480      ; {-1152.0h, -1152.0h}
%define DIA_REUSE_C             (1 << 60)

global k_gemv_bn8_hmma_vfp6_sm70
global k_dq_vfp6_f16_sm70
global k_gemv_bn8_hmma_i8g64_sm70
global k_dq_i8g64_f16_sm70
global k_frspec_remap_top16_sm70
global k_kv_write_q8_0_64_sm70
global k_flash_decode_q8_0_64_idp4a_sm70
global k_flash_decode_q8_0_64_red_sm70
global k_embed_i8g64_batch_q38
global k_embed_f16_batch_q38
global k_argmax_p1_b8_sm70

; ============================================================================
; SHARED DIAMOND HELPER MACROS (100% DIA_-prefixed, 0 bank conflicts!)
; ============================================================================

; 4-step Volta HMMA.884.F32.F32.ROW.COL macro (100% .reuse on A & B!)
%macro DIA_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Zero-hole RD32 row mapping: w_row_slot(s) = (s&19) + (s&4)*2 + ((s&8)>>1)
; Bijection 0..15 -> 0..15, 16..31 -> 16..31; w_row_slot(slot(l)) == HMMA w_row(l)!
%macro DIA_CALC_WROW 5
    S_LOP3_I            %3, %2, 19, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 4,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 8,  LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(1)
    S_IMAD_I            %1, %4, 2,  %3, CTRL_ALU(6)
    S_IADD3_R           %1, %1, %5, RZ, CTRL_ALU(6)
%endmacro

; Self-inverse RD32 lane->slot involution: slot(l) = ((l&8)<<1) | ((l&16)>>1) | (l&7)
%macro DIA_CALC_SLOT 5
    S_LOP3_I            %3, %2, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %4, %2, 8,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            %5, %2, 16, LOP3_AND, CTRL_ALU(4)
    S_SHF_R_U32_2R      %4, RZ, 31, %4, CTRL_ALU(1)
    S_SHF_R_U32_I       %5, %5, 1,  CTRL_ALU(4)
    S_LOP3_R            %1, %3, %4, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            %1, %1, %5, LOP3_OR, CTRL_ALU(6)
%endmacro

; Warp-wide FP32 butterfly sum across all 32 lanes (result in %1, scratch %2)
%macro DIA_WARP_SUM_F32 2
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

; Warp-wide FP32 butterfly max across all 32 lanes (result in %1, scratch %2)
%macro DIA_WARP_MAX_F32 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

; 8-lane sub-group FP32 butterfly max (lanes 0..7, 8..15, 16..23, 24..31 -> exact g=64!)
%macro DIA_SUB8_MAX_F32 2
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(0, 4)
    S_FMAX_R            %1, %1, %2, CTRL_WAIT(1, 6)
%endmacro

; Exact integer ceil(num / den) for 0 < den <= 4096, 0 <= num < 2^22
; Uses Magic-Float (ZERO XU I2F!) + F2I.NTZ + exact +-1 integer verification!
; Args: %1=dst, %2=num_reg, %3=den_reg, %4=tmp1, %5=tmp2, %6=tmp3, %7=tmp4
%macro DIA_CEIL_DIV_U32 7
    S_IADD3_R           %4, %2, %3, RZ, CTRL_ALU(6)         ; num + den
    S_IADD3_I           %4, %4, -1, RZ, CTRL_ALU(6)         ; n_adj = num + den - 1
    S_IADD3_I           %5, %4, 0x4b400000, RZ, CTRL_ALU(6) ; INT->FP32 >= 6c!
    S_FADD_I            %5, %5, 0xcb400000, CTRL_ALU(6)
    S_IADD3_I           %6, %3, 0x4b400000, RZ, CTRL_ALU(6) ; INT->FP32 >= 6c!
    S_FADD_I            %6, %6, 0xcb400000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, %6, %6, CTRL_WR(0, 4)
    S_FMUL_R            %5, %5, %6, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        %1, %5, CTRL_WR(1, 4)
    S_IMAD_R            %7, %1, %3, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GT, P3, %7, %4, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P3
    S_IADD3_I           %5, %1, 1,  RZ, CTRL_ALU(6)
    S_IMAD_R            %7, %5, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P3, %7, %4, CTRL_YLD(13)
    S_SEL_R             %1, %5, %1, P3, CTRL_ALU(6)
%endmacro

; ============================================================================
; 8-WARP RD32 BN=8 SETUP WITH M_ACTIVE SUPPORT (FR-Spec 64K / Full Verify!)
;   Args: %1=label_prefix, %2=tile_bytes (6400 for VFP6, 8448 for I8G64)
;   cbuf0 ABI (100% drop-in compatible with Q21/Q22 emit_bn8_gemm!):
;     0x160 u64 out_va        0x168 u64 w_va          0x170 u64 x_f16_va
;     0x178 u64 state_va      0x180 u32 M             0x184 u32 K
;     0x188 u32 out_stride    0x18c u32 out_flag      0x190 u32 split_k
;     0x194 u32 M_active (0 -> M; 32768 -> FR-Spec 64K!)
;     0x198 u32 B_imm
;   Outputs:
;     R0..R7=0, R40:41=tile_base (at bm*n_sb + sb_start), R42:43=x_ptr,
;     R48=s_x_st (buf 0), R49=s_x_ld (buf 0, c=0), R53=sb_start, R54=sb_end,
;     R55=1 (odd!), R57=tid, R58=lane, R17=warp_id (0..7), P0=(tok < B).
; ============================================================================
%macro DIA_BN8_RD32_SETUP_8W 2
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; bm (0..M_eff/32-1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)      ; sk (0..split_k-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)

    %assign _dz 0
    %rep 8
        S_MOV_I         _dz, F32_ZERO, CTRL_ALU(1)
        %assign _dz (_dz + 1)
    %endrep

    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x194, CTRL_ALU(6)             ; M_active (0 -> full M)

    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P4, R17, R16, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(12)    ; P3/P4 >= 12c!
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2 ; B = state[+16] (bar 4)
    ; M_eff (R16) = (M_active != 0 && M_active < M) ? M_active : M
    S_SEL_R             R17, R17, R16, P3, CTRL_ALU(6)
    S_SEL_R             R16, R17, R16, P4, CTRL_WAIT(15, 6) ; wait S2R bars 0..3!
    S_SHF_R_U32_2R      R18, RZ, 27, R8, CTRL_ALU(6)        ; bm * 32
    S_ISETP_U32_R       CMP_GE, P3, R18, R16, CTRL_YLD(13)  ; M_active early CTA exit!
    S_EXIT              PRED_P3, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(16, 13) ; wait B bar 4!
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)        ; clamp B <= 8

    S_SHF_R_U32_I       R55, R12, 8, CTRL_ALU(1)            ; n_sb = K / 256
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .%1_nosk, PRED_P2, CTRL_ALU(5)

    DIA_CEIL_DIV_U32    R19, R55, R13, R16, R17, R18, R20
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)       ; sb_start = sk * per_split
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)
.%1_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)
.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; X loader: tok = tid>>5 == warp_id (0..7), c32 = tid&31 (0..31)
    S_SHF_R_U32_I       R17, R57, 5,  CTRL_ALU(1)
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)   ; P0 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3,  CTRL_ALU(1)           ; chunk64_x
    S_LOP3_I            R20, R18, 7,  LOP3_AND, CTRL_ALU(6) ; c8_x
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)            ; sb_start * 256
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)            ; c32 * 8
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)     ; tok*K + sb_start*256 + c32*8
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)       ; x_ptr

    ; s_x_st (R48) = chunk64_x*1024 + tok*128 + ((c8_x ^ tok) << 4)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)

    ; Tile base ptr R40:41 = w_va + (bm*n_sb + sb_start) * tile_bytes
    ; Use even R16 with odd R55 & odd R53 -> 0 bank conflicts!
    S_IMAD_R            R16, R8, R55, R53, CTRL_ALU(6)      ; bm*n_sb + sb_start
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R16, %2, R40, CTRL_ALU(6)      ; tile_base_ptr

    ; Pre-swizzled 0-way X LDS base R49 (c=0, buf=0)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R17, 1,  CTRL_ALU(1)           ; chunk64 (0..3)
    S_LOP3_I            R24, R17, 1,  LOP3_AND, CTRL_ALU(6) ; half32 (0..1)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(1)      ; x_row (0..7)
    S_SHL_I             R24, R24, 2,  CTRL_ALU(6)           ; h4 (0 or 4)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)           ; chunk64 * 1024
    S_LOP3_I            R26, R21, 7,  LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R26, R26, R24, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R26, RZ, 28, R26, CTRL_ALU(1)       ; swz_x << 4
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(6)
    S_LOP3_R            R49, R49, R26, LOP3_OR, CTRL_ALU(1)
    S_MOV_I             R55, 1, CTRL_ALU(1)                 ; const 1 in ODD R55!
%endmacro

; ============================================================================
; 8-WARP K-REDUCTION & OUTPUT EPILOGUE WITH M_ACTIVE BOUNDS GUARD
;   Reuses SMEM[0..0x23FF] (9 KiB = 8 warps * 8 toks * 144 B -> 0-way STS/LDS!)
; ============================================================================
%macro DIA_BN8_8W_KRED_EPILOGUE 1
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_SHF_R_U32_I       R10, R57, 5,  CTRL_ALU(1)           ; warp_id (0..7)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    S_IMAD_I            R15, R10, 1152, RZ, CTRL_ALU(1)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)
    S_IADD3_R           R15, R15, R11, RZ, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R13, RZ, CTRL_ALU(6)
    S_STS_64            R15, 0,   R0, CTRL_RD(5, 1)
    S_STS_64            R15, 16,  R4, CTRL_RD(5, 1)
    S_STS_64            R15, 288, R2, CTRL_RD(5, 1)
    S_STS_64            R15, 304, R6, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_S2R               R8,  SR_CTAID_X, CTRL_WR(0, 1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_C0            R16, 0x160, CTRL_ALU(1)             ; out_va lo
    S_MOV_C0            R17, 0x164, CTRL_ALU(1)             ; out_va hi
    S_MOV_C0            R18, 0x178, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R21, 0x188, CTRL_ALU(1)             ; out_stride
    S_MOV_C0            R22, 0x18c, CTRL_ALU(1)             ; out_flag
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R24, 0x198, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R28, 0x194, CTRL_ALU(6)             ; M_active

    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R28, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P5, R28, R20, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(12)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2
    ; M_eff (R20) = (M_active != 0 && M_active < M) ? M_active : M
    S_SEL_R             R28, R28, R20, P4, CTRL_ALU(6)
    S_SEL_R             R20, R28, R20, P5, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(6)      ; out_stride = (out_stride!=0) ? out_stride : M_eff
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)

    ; tok = R10 (0..7), m_l = R58 (0..31); exit if tok >= B or m >= M_eff
    S_ISETP_U32_R       CMP_GE, P2, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P2, R26, R20, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_SHL_I             R27, R58, 2, CTRL_ALU(6)
    S_IMAD_I            R27, R10, 144, R27, CTRL_ALU(6)
    S_LDS               R30, R27, 0x0000, CTRL_WR(0, 1)
    S_LDS               R31, R27, 0x0480, CTRL_WR(0, 1)
    S_LDS               R32, R27, 0x0900, CTRL_WR(0, 1)
    S_LDS               R33, R27, 0x0d80, CTRL_WR(0, 1)
    S_LDS               R34, R27, 0x1200, CTRL_WR(1, 1)
    S_LDS               R35, R27, 0x1680, CTRL_WR(1, 1)
    S_LDS               R38, R27, 0x1b00, CTRL_WR(1, 1)
    S_LDS               R39, R27, 0x1f80, CTRL_WR(1, 2)
    S_FADD_R            R30, R30, R31, CTRL_WAIT(1, 1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_WAIT(2, 1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R30, R30, R32, CTRL_ALU(1)
    S_FADD_R            R34, R34, R38, CTRL_ALU(6)
    S_FADD_R            R30, R30, R34, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GT, P4, R23, 1, CTRL_YLD(13)
    S_BRA               .%1_p_dir, PRED_NP4, CTRL_ALU(5)
    S_IMAD_R            R31, R24, R21, RZ, CTRL_ALU(6)
    S_IMAD_R            R31, R9,  R31, R26, CTRL_ALU(6)
    S_IMAD_R            R31, R10, R21, R31, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.%1_p_dir:
    S_IMAD_R            R31, R10, R21, R26, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R22, 2, CTRL_YLD(13)
    S_BRA               .%1_p_f16, PRED_P4, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R31, 4, R16, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R22, 0, CTRL_YLD(13)
    S_LDG_E             R32, R36, 0, CTRL_WR(2, 2), PRED_P5
    S_NOP               CTRL_WAIT(4, 1)
    S_FADD_R            R30, R30, R32, CTRL_ALU(6), PRED_P5
    S_STG_E             R36, 0, R30, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.%1_p_f16:
    S_IMAD_WIDE_U32_I   R36, R31, 2, R16, CTRL_ALU(6)
    S_F2F_F16_F32       R30, R30, CTRL_WR(3, 4)
    S_STG_E_U16         R36, 0, R30, CTRL_RD_WAIT(5, 8, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DIA_PAD_256
%endmacro

; Shared RD32 Prefill DQ Phase-2 coalesced 4x STG.E.128 out to [M, K] FP16
%macro DIA_DQ_RD32_PHASE2_STG 0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_SHF_R_U32_2R      R45, RZ, 28, R2, CTRL_ALU(6)        ; lane * 16
    S_IMAD_I            R45, R42, 512, R45, CTRL_ALU(1)     ; s_ld_base (row w)
    S_IMAD_I            R16, R1, 32, R42, CTRL_ALU(6)       ; bm*32 + w
    S_IMAD_R            R16, R16, R8, R3, CTRL_ALU(1)       ; (bm*32+w)*n_sb + sb
    S_SHF_R_U32_2R      R43, RZ, 20, R8,  CTRL_ALU(1)       ; 8 * n_sb * 512 = n_sb * 4096!
    S_MOV_I             R48, 1, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R4,  R16, 512, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R2,  16,  R4, CTRL_ALU(6)
    %assign _ddq_r 0
    %rep 4
        S_LDS_128       R32, R45, (_ddq_r * 4096), CTRL_WR_WAIT(0, 32, 2)
        S_STG_E_128     R4, 0, R32, CTRL_RD_WAIT(5, 1, 2)
        %if _ddq_r < 3
            S_IMAD_WIDE_U32_R R4, R48, R43, R4, CTRL_WAIT(32, 6)
        %endif
        %assign _ddq_r (_ddq_r + 1)
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DIA_PAD_256
%endmacro

; ============================================================================
; FAMILY A CORE: V100-FP6 (E2M3) DISTANCE-8 {s, m0} ZERO-GAP 18.5-INST UNPACK
;   Args: %1=R_lo4 (8 wts of e1e0m2m1), %2=R_hi2 (16 wts of {s,m0}),
;         %3=half (0 for pairs 0..3 -> 18 insts; 1 for pairs 4..7 -> 19 insts),
;         %4=R_S_eff (FP16x2(scale * 16384.0)), %5=wait_r32_mask (0, 2, or 32)
;   Outputs: R32..R35 = {w0..w7} FP16x2 (ALL >= 9c ready for HMMA/STS.128!)
;   Clobbers: R15 (when half==1), R25..R35. Preserves %1, %2, %4, R16..R24!
;   0 F2F, 0 I2F, 0 HADD2, 0 LUT, 0 constant regs, 0 bank conflicts!
;   Uses non-FTZ HMUL2 (hi=0) -> 0.000000e+00 error across all 64 codes incl. e=0!
; ============================================================================
%macro DIA_VFP6_E2M3_UNPACK_TO_R32 5
    S_SHF_R_U32_2R      R25, RZ, 28, %1, CTRL_ALU(1)        ; lo4 << 4 (pair 1)
    S_SHF_R_U32_2R      R26, RZ, 24, %1, CTRL_ALU(1)        ; lo4 << 8 (pair 2)
    S_SHF_R_U32_I       R27, %1, 4,      CTRL_ALU(1)        ; lo4 >> 4 (pair 3)
    %if %3 == 0
        S_SHF_R_U32_2R  R28, RZ, 31, %2, CTRL_ALU(1)        ; hi2 << 1 (k=1)
        S_SHF_R_U32_2R  R29, RZ, 30, %2, CTRL_ALU(1)        ; hi2 << 2 (k=2)
        S_SHF_R_U32_2R  R30, RZ, 29, %2, CTRL_ALU(1)        ; hi2 << 3 (k=3)
    %else
        S_SHF_R_U32_2R  R15, RZ, 28, %2, CTRL_ALU(1)        ; hi2 << 4 (k=4)
        S_SHF_R_U32_2R  R28, RZ, 27, %2, CTRL_ALU(1)        ; hi2 << 5 (k=5)
        S_SHF_R_U32_2R  R29, RZ, 26, %2, CTRL_ALU(1)        ; hi2 << 6 (k=6)
        S_SHF_R_U32_2R  R30, RZ, 25, %2, CTRL_ALU(1)        ; hi2 << 7 (k=7)
    %endif
    S_LOP3_I            R31, %1,  0x0f000f00, LOP3_AND, CTRL_ALU(1) ; T0
    S_LOP3_I            R25, R25, 0x0f000f00, LOP3_AND, CTRL_ALU(1) ; T1
    S_LOP3_I            R26, R26, 0x0f000f00, LOP3_AND, CTRL_ALU(1) ; T2
    S_LOP3_I            R27, R27, 0x0f000f00, LOP3_AND, CTRL_ALU(1) ; T3
    %if %3 == 0
        S_LOP3_3I       R32, %2,  0x80808080, R31, LOP3_AB_OR_C, CTRL_WAIT(%5, 1) ; H0
    %else
        S_LOP3_3I       R32, R15, 0x80808080, R31, LOP3_AB_OR_C, CTRL_WAIT(%5, 1) ; H0
    %endif
    S_LOP3_3I           R33, R28, 0x80808080, R25, LOP3_AB_OR_C, CTRL_ALU(1)      ; H1
    S_LOP3_3I           R34, R29, 0x80808080, R26, LOP3_AB_OR_C, CTRL_ALU(1)      ; H2
    S_LOP3_3I           R35, R30, 0x80808080, R27, LOP3_AB_OR_C, CTRL_ALU(3)      ; H3 (INT->H16 = 6c!)
    S_HMUL2_R           R32, R32, %4, (CTRL_ALU(1) | CTRL_REUSE_B) ; non-FTZ HMUL2!
    S_HMUL2_R           R33, R33, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %4, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %4, CTRL_ALU(9)                  ; all R32..R35 >= 9c!
%endmacro

; ============================================================================
; 1. k_gemv_bn8_hmma_vfp6_sm70 (V100-FP6 E2M3 Distance-8 Zero-Gap RD32 GEMV)
;    grid = (M_eff/32, split_k, 1), block = 256 (8w), regs = 64 (max <= R61), smem = 0x2400
;    Tile QT_VFP6_RD32 = 120: 6,400 B / [32 rows x 256 K]:
;      +0..6143:    8 sub-blocks x 768 B (lo4[32][4 u32] = 512 B, hi2[32][2 u32] = 256 B)
;      +6144..6399: scales[4 g64][32 slots] (u16 S_eff = FP16(S * 16384.0), grp = sub >> 1)
; ============================================================================
align 256
k_gemv_bn8_hmma_vfp6_sm70:
    DIA_BN8_RD32_SETUP_8W vfp6, 6400

    ; Compute per-warp, per-slot rolling pointers from tile_base (R40:41):
    ;   lo4_ptr (R40:41) = tile + warp_id*768 + slot*16
    ;   hi2_ptr (R44:45) = tile + warp_id*768 + 512 + slot*8
    ;   sc_ptr  (R46:47) = tile + 6144 + (warp_id>>1)*64 + slot*2
    DIA_CALC_SLOT       R28, R58, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)            ; grp = warp_id >> 1 (0..3)
    S_SHF_R_U32_2R      R25, RZ, 28, R28, CTRL_ALU(1)       ; slot * 16
    S_SHF_R_U32_2R      R26, RZ, 29, R28, CTRL_ALU(1)       ; slot * 8
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(4)       ; slot * 2
    S_IMAD_I            R25, R17, 768, R25, CTRL_ALU(1)     ; warp_id*768 + slot*16
    S_IMAD_I            R26, R17, 768, R26, CTRL_ALU(1)     ; warp_id*768 + slot*8
    S_IMAD_I            R27, R29, 64,  R27, CTRL_ALU(6)     ; grp*64 + slot*2
    S_IADD3_I           R26, R26, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R26, 1, R40, CTRL_ALU(1)       ; hi2_ptr
    S_IMAD_WIDE_U32_I   R46, R27, 1, R40, CTRL_ALU(1)       ; sc_ptr
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)       ; lo4_ptr

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .vfp6_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (lo4->R8..11, hi2->R12..13, sc->R50, bar 3) + X (R16..19, bar 4)
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1)
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.vfp6_klp:
    ; 1. Store X -> double-buffered SMEM[R48] & ONE BAR.SYNC per SB!
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)

    ; 2. Wait W (bar 3 = mask 8), snapshot into R36..39, R59, R61, R14, prefetch NEXT SB W!
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)          ; X chunk 0 (bar 0)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R59, R12, CTRL_ALU(1)               ; hi2_0 (chunks 0, 1)
    S_MOV_R             R61, R13, CTRL_ALU(1)               ; hi2_1 (chunks 2, 3)
    S_PRMT_I            R14, R50, 0x1010, RZ, CTRL_ALU(1)   ; S_eff FP16x2 (all 4 chunks!)
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 6400, R40, CTRL_ALU(1)    ; +6400 B / SB!
    S_IMAD_WIDE_U32_I   R44, R55, 6400, R44, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R55, 6400, R46, CTRL_YLD(11)   ; P6 >= 12c!
    S_LDG_E_128_EF      R8,  R40, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_64_EF       R12, R44, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R50, R46, 0, CTRL_WR(3, 1), PRED_P6

    ; --- Chunk 0 (X in R16..19 bar 0; prefetch X chunk 1 -> R20..23 bar 2) ---
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    DIA_VFP6_E2M3_UNPACK_TO_R32 R36, R59, 0, R14, 0
    DIA_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DIA_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 1 (X in R20..23 bar 2; prefetch X chunk 2 -> R16..19 bar 0) ---
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    DIA_VFP6_E2M3_UNPACK_TO_R32 R37, R59, 1, R14, 0
    DIA_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DIA_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 2 (X in R16..19 bar 0; prefetch X chunk 3 -> R20..23 bar 2) ---
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    DIA_VFP6_E2M3_UNPACK_TO_R32 R38, R61, 0, R14, 0
    DIA_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DIA_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 3 (X in R20..23 bar 2; flip X load buf R49 ^= 0x1000!) ---
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    DIA_VFP6_E2M3_UNPACK_TO_R32 R39, R61, 1, R14, 2
    DIA_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DIA_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .vfp6_ep, PRED_NP6, CTRL_WAIT(2, 5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .vfp6_klp, PRED_PT, CTRL_ALU(5)

.vfp6_ep:
    S_BAR_SYNC          CTRL_WAIT(10, 6)
    DIA_BN8_8W_KRED_EPILOGUE vfp6

; ============================================================================
; 2. k_dq_vfp6_f16_sm70 (Prefill Stage-1 Dequant: QT_VFP6_RD32 -> [M, K] FP16)
;    grid = (M/32, n_sb, 1), block = 256 (8w), regs = 64, smem = 0x4000
;    c0[0x160] u64 out_f16_va, c0[0x168] u64 src_vfp6_va,
;    c0[0x170] u32 n_sb, c0[0x174] u32 M_tiles (M/32)
; ============================================================================
align 256
k_dq_vfp6_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)       ; sb
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)       ; slot = lane (0..31)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_vfp6_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; n_sb
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)              ; M / 32
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(1)             ; sub = warp_id (0..7)
    S_IMAD_R            R10, R1, R8, R3, CTRL_ALU(6)        ; bm*n_sb + sb
    S_IMAD_WIDE_U32_I   R6,  R10, 6400, R6, CTRL_ALU(6)     ; tile_base
    S_SHF_R_U32_I       R11, R42, 1, CTRL_ALU(1)            ; grp = sub >> 1
    S_SHF_R_U32_2R      R12, RZ, 28, R2, CTRL_ALU(1)        ; lane * 16
    S_SHF_R_U32_2R      R13, RZ, 29, R2, CTRL_ALU(1)        ; lane * 8
    S_SHF_R_U32_2R      R14, RZ, 31, R2, CTRL_ALU(4)        ; lane * 2
    S_IMAD_I            R12, R42, 768, R12, CTRL_ALU(1)
    S_IMAD_I            R13, R42, 768, R13, CTRL_ALU(1)
    S_IMAD_I            R14, R11, 64,  R14, CTRL_ALU(6)
    S_IADD3_I           R13, R13, 512,  RZ, CTRL_ALU(1)
    S_IADD3_I           R14, R14, 6144, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 1, R6, CTRL_ALU(1)        ; lo4_ptr
    S_IMAD_WIDE_U32_I   R16, R13, 1, R6, CTRL_ALU(1)        ; hi2_ptr
    S_IMAD_WIDE_U32_I   R18, R14, 1, R6, CTRL_ALU(6)        ; sc_ptr
    S_LDG_E_128_EF      R36, R10, 0, CTRL_WR(0, 1)
    S_LDG_E_64_EF       R58, R16, 0, CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R14, R18, 0, CTRL_WR(0, 1)

    ; SMEM store base: w_row_slot(lane)*512 + sub*64
    DIA_CALC_WROW       R20, R2, R21, R22, R23
    S_SHF_R_U32_2R      R21, RZ, 26, R42, CTRL_ALU(6)       ; sub * 64
    S_IMAD_I            R44, R20, 512, R21, CTRL_ALU(1)
    S_PRMT_I            R14, R14, 0x1010, RZ, CTRL_WAIT(1, 6) ; S_eff FP16x2

    DIA_VFP6_E2M3_UNPACK_TO_R32 R36, R58, 0, R14, 0
    S_STS_128           R44, 0,  R32, CTRL_RD(5, 2)
    DIA_VFP6_E2M3_UNPACK_TO_R32 R37, R58, 1, R14, 32
    S_STS_128           R44, 16, R32, CTRL_RD(5, 2)
    DIA_VFP6_E2M3_UNPACK_TO_R32 R38, R59, 0, R14, 32
    S_STS_128           R44, 32, R32, CTRL_RD(5, 2)
    DIA_VFP6_E2M3_UNPACK_TO_R32 R39, R59, 1, R14, 32
    S_STS_128           R44, 48, R32, CTRL_RD(5, 2)

    DIA_DQ_RD32_PHASE2_STG

; ============================================================================
; FAMILY B CORE: INT8 (g=64, FP16) 12-INST/8-WT EXACT UNPACK (0.000000e+00 err!)
;   Stored byte u = q_s8 + 128 in [0..255].
;   R56 = 0x64006400 (+1024.0h), R60 = 0xe480e480 (-1152.0h).
;   PRMT(0x5150 / 0x5352, R56) -> {1024.0 + u_even, 1024.0 + u_odd} (4 INT32!)
;   HADD2(-1152.0h) -> exact FP16x2(q_s8) for ALL [-128..+127] (4 FP16x2!)
;   HMUL2(S_h2) -> exact FP16x2(q_s8 * S) (4 FP16x2!)
;   Args: %1=q_lo, %2=q_hi, %3=S_h2, %4=wait_r32_mask (0, 2, or 32)
;   ZERO temp registers! 0 F2F, 0 I2F, 0 bank conflicts!
; ============================================================================
%macro DIA_I8G64_UNPACK_TO_R32 4
    S_PRMT_I            R32, %1, 0x5150, R56, (CTRL_WAIT(%4, 1) | DIA_REUSE_C)
    S_PRMT_I            R33, %1, 0x5352, R56, (CTRL_ALU(1)      | DIA_REUSE_C)
    S_PRMT_I            R34, %2, 0x5150, R56, (CTRL_ALU(1)      | DIA_REUSE_C)
    S_PRMT_I            R35, %2, 0x5352, R56, CTRL_ALU(3)   ; INT->H16 = 6c!
    S_HADD2_R           R32, R32, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R33, R33, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R34, R34, R60, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HADD2_R           R35, R35, R60, CTRL_ALU(6)          ; HADD2->HMUL2 = 9c!
    S_HMUL2_R           R32, R32, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R33, R33, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R34, R34, %3,  (CTRL_ALU(1) | CTRL_REUSE_B)
    S_HMUL2_R           R35, R35, %3,  CTRL_ALU(9)          ; HMUL2->use >= 9c!
%endmacro

; ============================================================================
; 3. k_gemv_bn8_hmma_i8g64_sm70 (INT8 g=64 Sensitive Layers + FR-Spec 64K lm_head)
;    grid = (M_eff/32, split_k, 1), block = 256 (8w), regs = 64 (max <= R60), smem = 0x2400
;    Tile QT_I8G64_RD32 = 121: 8,448 B / [32 rows x 256 K] = 1.03125 B/wt:
;      +0..8191:    8 sub-blocks x 1,024 B (q8[32 slots][8 u32], u = q_s8 + 128)
;      +8192..8447: scales[4 g64][32 slots] (u16 FP16 scale S, grp = sub >> 1)
;    Supports c0[0x194] M_active (0 -> full M=124,160 Verify; 32,768 -> FR-Spec 64K Draft!)
; ============================================================================
align 256
k_gemv_bn8_hmma_i8g64_sm70:
    DIA_BN8_RD32_SETUP_8W i8g64, 8448
    S_MOV_I             R56, DIA_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R60, DIA_F16X2_NEG_1152, CTRL_ALU(1)

    ; Rolling pointers from tile_base (R40:41):
    ;   q8_ptr (R40:41) = tile + warp_id*1024 + slot*32
    ;   sc_ptr (R44:45) = tile + 8192 + (warp_id>>1)*64 + slot*2
    DIA_CALC_SLOT       R28, R58, R25, R26, R27
    S_SHF_R_U32_I       R29, R17, 1, CTRL_ALU(1)            ; grp = warp_id >> 1
    S_SHF_R_U32_2R      R25, RZ, 27, R28, CTRL_ALU(1)       ; slot * 32
    S_SHF_R_U32_2R      R27, RZ, 31, R28, CTRL_ALU(5)       ; slot * 2 (R25/R27 -> IMAD >= 6c!)
    S_IMAD_I            R25, R17, 1024, R25, CTRL_ALU(1)    ; warp_id*1024 + slot*32
    S_IMAD_I            R27, R29, 64,   R27, CTRL_ALU(6)    ; grp*64 + slot*2
    S_IADD3_I           R27, R27, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R27, 1, R40, CTRL_ALU(1)       ; sc_ptr
    S_IMAD_WIDE_U32_I   R40, R25, 1, R40, CTRL_ALU(6)       ; q8_ptr

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .i8g64_ep, PRED_P2, CTRL_ALU(5)

    ; Prologue: prefetch SB 0 W (2x LDG.E.128.EF -> R8..15, sc -> R30, bar 3) + X (R16..19, bar 4)
    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1)
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R30, R44, 0,  CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0,  CTRL_WR(4, 2), PRED_P0

.i8g64_klp:
    ; 1. Store X -> double-buffered SMEM[R48] & ONE BAR.SYNC per SB!
    S_NOP               CTRL_WAIT_YLD(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 1)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_ALU(1)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LOP3_I            R48, R48, 0x1000, LOP3_XOR, CTRL_ALU(1)

    ; 2. Wait W (bar 3 = mask 8), snapshot into R36..39, R25..28, R29(S_h2), prefetch NEXT SB W!
    S_LDS_128           R16, R49, 0, CTRL_WR(0, 1)          ; X chunk 0 (bar 0)
    S_MOV_R             R36, R8,  CTRL_WAIT_YLD(8, 1)
    S_MOV_R             R37, R9,  CTRL_ALU(1)
    S_MOV_R             R38, R10, CTRL_ALU(1)
    S_MOV_R             R39, R11, CTRL_ALU(1)
    S_MOV_R             R25, R12, CTRL_ALU(1)
    S_MOV_R             R26, R13, CTRL_ALU(1)
    S_MOV_R             R27, R14, CTRL_ALU(1)
    S_MOV_R             R28, R15, CTRL_ALU(1)
    S_PRMT_I            R29, R30, 0x1010, RZ, CTRL_ALU(1)   ; S_h2
    S_IADD3_I           R53, R53, 1, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R40, R55, 8448, R40, CTRL_ALU(1)    ; +8448 B / SB!
    S_IMAD_WIDE_U32_I   R44, R55, 8448, R44, CTRL_YLD(11)   ; P6 >= 12c!
    S_LDG_E_128_EF      R8,  R40, 0,  CTRL_WR(3, 1), PRED_P6
    S_LDG_E_128_EF      R12, R40, 16, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R30, R44, 0,  CTRL_WR(3, 1), PRED_P6

    ; --- Chunk 0 (q8[0..1] in R36..37) ---
    S_LOP3_I            R51, R49, 16, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR(2, 1)
    DIA_I8G64_UNPACK_TO_R32 R36, R37, R29, 0
    DIA_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DIA_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 1 (q8[2..3] in R38..39) ---
    S_LOP3_I            R52, R49, 32, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R16, R52, 0, CTRL_WR_WAIT(0, 2, 1)
    DIA_I8G64_UNPACK_TO_R32 R38, R39, R29, 0
    DIA_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DIA_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 2 (q8[4..5] in R25..26) ---
    S_LOP3_I            R51, R49, 48, LOP3_XOR, CTRL_ALU(6)
    S_LDS_128           R20, R51, 0, CTRL_WR_WAIT(2, 2, 1)
    DIA_I8G64_UNPACK_TO_R32 R25, R26, R29, 0
    DIA_HMMA_RC4        0, 16, 32, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
    DIA_HMMA_RC4        0, 18, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    ; --- Chunk 3 (q8[6..7] in R27..28; flip X load buf!) ---
    S_LOP3_I            R49, R49, 0x1000, LOP3_XOR, CTRL_ALU(1)
    DIA_I8G64_UNPACK_TO_R32 R27, R28, R29, 2
    DIA_HMMA_RC4        0, 20, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
    DIA_HMMA_RC4        0, 22, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)

    S_BRA               .i8g64_ep, PRED_NP6, CTRL_WAIT(2, 5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .i8g64_klp, PRED_PT, CTRL_ALU(5)

.i8g64_ep:
    S_BAR_SYNC          CTRL_WAIT(10, 6)
    DIA_BN8_8W_KRED_EPILOGUE i8g64

; ============================================================================
; 4. k_dq_i8g64_f16_sm70 (Prefill Stage-1 Dequant: QT_I8G64_RD32 -> [M, K] FP16)
;    grid = (M/32, n_sb, 1), block = 256 (8w), regs = 64, smem = 0x4000
;    c0[0x160] u64 out_f16_va, c0[0x168] u64 src_i8g64_va,
;    c0[0x170] u32 n_sb, c0[0x174] u32 M_tiles (M/32)
; ============================================================================
align 256
k_dq_i8g64_f16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bm
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)       ; sb
    S_S2R               R2, SR_LANEID,  CTRL_WR(3, 1)       ; slot = lane (0..31)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_WAIT_YLD(15, 13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(1)             ; sub = warp_id (0..7)
    S_MOV_I             R56, DIA_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R60, DIA_F16X2_NEG_1152, CTRL_ALU(1)
    S_IMAD_R            R10, R1, R8, R3, CTRL_ALU(6)        ; bm*n_sb + sb
    S_IMAD_WIDE_U32_I   R6,  R10, 8448, R6, CTRL_ALU(6)     ; tile_base
    S_SHF_R_U32_I       R11, R42, 1, CTRL_ALU(1)            ; grp = sub >> 1
    S_SHF_R_U32_2R      R12, RZ, 27, R2, CTRL_ALU(1)        ; lane * 32
    S_SHF_R_U32_2R      R14, RZ, 31, R2, CTRL_ALU(5)        ; lane * 2 (R12/R14 -> IMAD >= 6c!)
    S_IMAD_I            R12, R42, 1024, R12, CTRL_ALU(1)
    S_IMAD_I            R14, R11, 64,   R14, CTRL_ALU(6)
    S_IADD3_I           R14, R14, 8192, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 1, R6, CTRL_ALU(1)        ; q8_ptr
    S_IMAD_WIDE_U32_I   R18, R14, 1, R6, CTRL_ALU(6)        ; sc_ptr
    S_LDG_E_128_EF      R36, R10, 0,  CTRL_WR(0, 1)
    S_LDG_E_128_EF      R24, R10, 16, CTRL_WR(0, 1)
    S_LDG_E_U16_EF      R14, R18, 0,  CTRL_WR(0, 1)

    DIA_CALC_WROW       R20, R2, R21, R22, R23
    S_SHF_R_U32_2R      R21, RZ, 26, R42, CTRL_ALU(6)
    S_IMAD_I            R44, R20, 512, R21, CTRL_ALU(1)
    S_PRMT_I            R14, R14, 0x1010, RZ, CTRL_WAIT(1, 6)

    DIA_I8G64_UNPACK_TO_R32 R36, R37, R14, 0
    S_STS_128           R44, 0,  R32, CTRL_RD(5, 2)
    DIA_I8G64_UNPACK_TO_R32 R38, R39, R14, 32
    S_STS_128           R44, 16, R32, CTRL_RD(5, 2)
    DIA_I8G64_UNPACK_TO_R32 R24, R25, R14, 32
    S_STS_128           R44, 32, R32, CTRL_RD(5, 2)
    DIA_I8G64_UNPACK_TO_R32 R26, R27, R14, 32
    S_STS_128           R44, 48, R32, CTRL_RD(5, 2)

    DIA_DQ_RD32_PHASE2_STG

; ============================================================================
; 5. k_frspec_remap_top16_sm70 (FR-Spec 64K perm_to_vocab LUT ID Remapper)
;    grid = ((n_ids + 127) / 128, 1, 1), block = 128, regs = 32, smem = 0x0
;    Remaps DFlash2 [7, 16] u32 cand_ids (stride=4, off=0) OR Verify [B] {f32,u32}
;    pairs (stride=8, off=4) via perm_to_vocab[vocab_size] LUT (in-place safe!).
;    c0[0x160] u64 dst_ids_va     c0[0x168] u64 src_ids_va
;    c0[0x170] u64 perm_lut_va    (0 -> identity copy!)
;    c0[0x178] u32 n_ids          c0[0x17c] u32 stride_bytes (0 -> 4)
;    c0[0x180] u32 id_byte_off    c0[0x184] u32 vocab_size
; ============================================================================
align 256
k_frspec_remap_top16_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; dst_ids_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; src_ids_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; perm_lut_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; n_ids
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)             ; stride_bytes
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; id_byte_off
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)             ; vocab_size

    S_IMAD_I            R2, R1, 128, R0, CTRL_WAIT(3, 6)    ; idx = ctaid.x*128 + tid
    S_ISETP_U32_R       CMP_GE, P0, R2, R10, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_NE, P1, R11, 0, CTRL_YLD(13)
    S_SEL_I             R11, R11, 4, P1, CTRL_ALU(6)        ; stride = stride ? stride : 4
    S_IMAD_R            R14, R2, R11, R12, CTRL_ALU(6)      ; elem_byte_off = idx*stride + id_off
    S_IMAD_WIDE_U32_I   R6,  R14, 1, R6, CTRL_ALU(1)        ; src_ptr
    S_IMAD_WIDE_U32_I   R4,  R14, 1, R4, CTRL_ALU(6)        ; dst_ptr
    S_LDG_E             R16, R6, 0, CTRL_WR(0, 2)           ; pid = *src_ptr (bar 0)

    S_LOP3_R            R15, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R15, 0, CTRL_WAIT_YLD(1, 13) ; wait pid bar 0!
    S_BRA               .fr_store, PRED_P1, CTRL_ALU(5)

    S_ISETP_U32_R       CMP_GE, P2, R16, R13, CTRL_YLD(13)  ; OOB guard: pid >= vocab_size!
    S_BRA               .fr_store, PRED_P2, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R8, R16, 4, R8, CTRL_ALU(6)         ; &perm_lut[pid]
    S_LDG_E             R16, R8, 0, CTRL_WR(1, 2)           ; canonical_id (bar 1)
    S_NOP               CTRL_WAIT(2, 1)

.fr_store:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_STG_E             R4, 0, R16, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DIA_PAD_256

; ============================================================================
; FAMILY C: Q8_0_64 (FP32-Scale, g=64 RoPE/NoPE Isolated) KV CACHE + IDP4A FD
; ============================================================================

; Helper: Quantize 2 FP32 values (x0=%1, x1=%2) in warp g (64 elems = 32 lanes x 2)
; into signed int8 q0 (%3), q1 (%4) in [-127..+127] and FP32 scale (%5)!
; Zero-block safe (amax == 0 -> scale = 0, inv_s = 0, q = 0 -> ZERO NaN!).
; Clobbers %3, %4, %5, %6, %7, P4, P6. Preserves %1, %2!
%macro DIA_QUANT_G64_PAIR 7
    S_FMAX_ABS_R        %6, RZ, %1, CTRL_ALU(6)             ; |x0| (100% isa.py S_FMAX_ABS_R!)
    S_FMAX_ABS_R        %6, %6, %2, CTRL_ALU(6)             ; max(|x0|, |x1|)
    DIA_WARP_MAX_F32    %6, %7                              ; amax_g across 64 elems!
    S_FMUL_I            %5, %6, DIA_F32_INV_127, CTRL_ALU(1) ; scale_g = amax_g / 127.0f
    S_MOV_I             %7, F32_ZERO, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, %3, %6, CTRL_WR(0, 5)     ; 1 / amax_g (bar 0; %7->FSETP = 6c!)
    S_FSETP_R           CMP_GT, P4, %6, %7, CTRL_YLD(12)    ; P4 = (amax_g > 0.0f)
    S_FMUL_I            %3, %3, DIA_F32_127, CTRL_WAIT(1, 6) ; inv_s = 127.0f / amax_g
    S_FSEL_R            %3, %3, %7, P4, CTRL_ALU(6)         ; inv_s = (amax > 0) ? inv_s : 0.0f
    S_FMUL_R            %4, %2, %3, CTRL_ALU(1)             ; x1 * inv_s
    S_FMUL_R            %3, %1, %3, CTRL_ALU(6)             ; x0 * inv_s
    S_F2I_S32_RN        %3, %3, CTRL_WR(0, 1)               ; round-to-nearest-even (bar 0)
    S_F2I_S32_RN        %4, %4, CTRL_WR(1, 4)               ; (bar 1)
    S_IMIN_S32_I        %3, %3, 127,  CTRL_WAIT(1, 6)
    S_IMAX_S32_I        %3, %3, -127, CTRL_ALU(6)
    S_IMIN_S32_I        %4, %4, 127,  CTRL_WAIT(2, 6)
    S_IMAX_S32_I        %4, %4, -127, CTRL_ALU(6)
%endmacro

; ============================================================================
; 6. k_kv_write_q8_0_64_sm70 (Q8_0_64 FP32-Scale KV Cache Writer)
;    grid = (2, B, 1) [ctaid.x=kh in 0..1, ctaid.y=t in 0..B-1], block = 128 (4w),
;    regs = 48 (max <= R43), smem = 0x400.
;    Warp g = tid>>5 (0..3) owns EXACT g=64 block [g*64 .. g*64+63]:
;      g=0: [0..63] partial RoPE64 dims (lane l owns l and l+32 -> 0 shuffles!)
;      g=1,2,3: [64..127], [128..191], [192..255] isolated NoPE blocks!
;    c0[0x160] u64 k_in_f32_va   ([B, 2, 256] f32)
;    c0[0x168] u64 v_in_f32_va   ([B, 2, 256] f32)
;    c0[0x170] u64 kv_k_q8_va    ([MAX_SEQ, 2, 256] s8)
;    c0[0x178] u64 kv_k_sc_va    ([MAX_SEQ, 2, 4]   f32)
;    c0[0x180] u64 kv_v_q8_va    ([MAX_SEQ, 2, 256] s8)
;    c0[0x188] u64 kv_v_sc_va    ([MAX_SEQ, 2, 4]   f32)
;    c0[0x190] u64 k_norm_va     (optional [256] f32; !=0 -> fused RMSNorm+RoPE64!)
;    c0[0x198] u64 rope_cos_va   ([MAX_SEQ, 32] f32)
;    c0[0x1a0] u64 rope_sin_va   ([MAX_SEQ, 32] f32)
;    c0[0x1a8] u64 state_va      ([+0]=start_pos, [+16]=B; 0 -> imm below)
;    c0[0x1b0] u32 start_pos_imm
;    c0[0x1b4] u32 B_imm
; ============================================================================
align 256
k_kv_write_q8_0_64_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; kh (0..1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t  (0..B-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R4, 0x1a8, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)              ; start_pos_imm
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(6)              ; B_imm

    S_LOP3_R            R8, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R8, 0, CTRL_YLD(13)
    S_LDG_E             R6, R4, 0,  CTRL_WR(4, 1), PRED_P0  ; start_pos (bar 4)
    S_LDG_E             R7, R4, 16, CTRL_WR(4, 2), PRED_P0  ; B         (bar 4)

    S_ISETP_U32_R       CMP_GE, P0, R2, R7, CTRL_WAIT_YLD(31, 13) ; wait S2R + bar 4!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R8,  R0, 5,  CTRL_ALU(1)            ; grp (0..3)
    S_IADD3_R           R9,  R6, R2, RZ, CTRL_ALU(6)        ; pos = start_pos + t
    S_IMAD_I            R10, R8, 64, R3, CTRL_ALU(6)        ; d0 = grp*64 + lane (d1 = d0 + 32)

    ; Load K[t, kh, d0], K[t, kh, d1] and V[t, kh, d0], V[t, kh, d1]
    S_IMAD_I            R11, R2, 512, R10, CTRL_ALU(6)
    S_IMAD_I            R11, R1, 256, R11, CTRL_ALU(6)      ; (t*512 + kh*256 + d0)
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
    S_BRA               .kvw_quant, PRED_P1, CTRL_ALU(5)

    ; Fused K-RMSNorm(256): load k_norm[d0], k_norm[d1] + sum squares across 4 warps!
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

    ; Partial RoPE64 on warp 0 ONLY (grp == 0: R16=K[l], R17=K[l+32]!)
    S_ISETP_U32_I       CMP_NE, P2, R8, 0, CTRL_YLD(13)
    S_BRA               .kvw_quant, PRED_P2, CTRL_ALU(5)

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

.kvw_quant:
    ; Ensure K (bar 0) is ready when k_norm_va == 0
    S_NOP               CTRL_WAIT(1, 1)

    ; Quantize K (R16, R17) -> int8 (R20, R21), FP32 scale R22
    DIA_QUANT_G64_PAIR  R16, R17, R20, R21, R22, R24, R25

    ; Compute KV cache output pointers at pos (R9), kh (R1), d0 (R10), grp (R8):
    ;   q8_off = pos*512 + kh*256 + d0;  sc_off = (pos*8 + kh*4 + grp)*4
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

    S_ISETP_U32_I       CMP_EQ, P5, R3, 0, CTRL_YLD(13)     ; lane 0 stores scale!
    S_STG_E_U8          R28, 0,  R20, CTRL_RD(5, 1)         ; K_q8[d0] (32B coalesced!)
    S_STG_E_U8          R28, 32, R21, CTRL_RD(5, 1)         ; K_q8[d1] (32B coalesced!)
    S_STG_E             R30, 0,  R22, CTRL_RD(5, 2), PRED_P5 ; K_sc[grp]

    ; Wait V (bar 1 = mask 2) & K STGs (bar 5 = mask 32) before reusing R20..R25!
    S_NOP               CTRL_WAIT(34, 1)
    DIA_QUANT_G64_PAIR  R18, R19, R20, R21, R22, R24, R25

    S_STG_E_U8          R32, 0,  R20, CTRL_RD(5, 1)         ; V_q8[d0]
    S_STG_E_U8          R32, 32, R21, CTRL_RD(5, 1)         ; V_q8[d1]
    S_STG_E             R34, 0,  R22, CTRL_RD(5, 2), PRED_P5 ; V_sc[grp]
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DIA_PAD_256

; ============================================================================
; 7. k_flash_decode_q8_0_64_idp4a_sm70 (Split-K Volta IDP.4A.S8.S8 FlashDecoding)
;    grid = (2, split_k, 1) [ctaid.x=kh in 0..1, ctaid.y=split_id in 0..split_k-1]
;    block = 384 (12 warps = 6 GQA Q-heads x 2 token-halves), regs = 64, smem = 0xE400
;    SMEM Layout (57.0 KiB <= 64 KiB default carveout):
;      0x0000..0x0FFF: K_q8[16][256] s8      (cooperative LDG.E.128.EF -> 48x reuse!)
;      0x1000..0x1FFF: V_q8[16][256] s8      (cooperative LDG.E.128.EF -> 48x reuse!)
;      0x2000..0x20FF: K_sc[16][4]   f32     (FP32 scales, 0 FP16 overflow!)
;      0x2100..0x21FF: V_sc[16][4]   f32
;      0x2200..0xE1FF: O_smem[12w][4k][2 planes][32l][4 f32] (0-way bank-conflict-free! unused when B<=2)
;      0xE200..0xE3FF: ml_smem[12w][4k][2 f32]     (unused when B <= 2!)
;    cbuf0 ABI:
;      0x160 u64 sk_buf_va      0x168 u64 q_f32_va       0x170 u64 kv_k_q8_va
;      0x178 u64 kv_k_sc_va     0x180 u64 kv_v_q8_va     0x188 u64 kv_v_sc_va
;      0x190 u64 state_va       0x198 u32 split_k (0->32)
;      0x19c u32 start_pos_imm  0x1a0 u32 B_imm
; ============================================================================
align 256
k_flash_decode_q8_0_64_idp4a_sm70:
    S_S2R               R56, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..383)
    S_S2R               R60, SR_CTAID_X, CTRL_WR(1, 1)      ; kh  (0..1)
    S_S2R               R61, SR_CTAID_Y, CTRL_WR(2, 1)      ; split_id
    S_S2R               R57, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    S_MOV_C0            R42, 0x190, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R43, 0x194, CTRL_ALU(1)
    S_MOV_C0            R48, 0x19c, CTRL_ALU(1)             ; start_pos_imm
    S_MOV_C0            R49, 0x1a0, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R44, 0x198, CTRL_ALU(6)             ; split_k

    S_LOP3_R            R45, R42, R43, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R44, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R45, 0, CTRL_YLD(12)
    S_LDG_E             R48, R42, 0,  CTRL_WR(4, 1), PRED_P0 ; start_pos (bar 4)
    S_LDG_E             R49, R42, 16, CTRL_WR(4, 2), PRED_P0 ; B         (bar 4)
    S_SEL_I             R44, R44, 32, P1, CTRL_WAIT(15, 6)  ; split_k (default 32), wait S2R!

    S_SHF_R_U32_I       R58, R56, 5, CTRL_ALU(1)            ; warp_id (0..11)
    S_MOV_I             R55, 1, CTRL_ALU(1)                 ; const 1 (ODD!)
    S_ISETP_U32_I       CMP_EQ, P0, R49, 0, CTRL_WAIT_YLD(16, 13) ; wait bar 4!
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P0, R49, 8, CTRL_YLD(13)
    S_SEL_I             R49, R49, 8, P0, CTRL_ALU(6)        ; clamp B <= 8

    ; max_end (R46) = start_pos + B; chunk (R47) = max(16, ceil(max_end / split_k))
    S_IADD3_R           R46, R48, R49, RZ, CTRL_ALU(6)      ; max_end
    DIA_CEIL_DIV_U32    R47, R46, R44, R30, R31, R32, R33
    S_ISETP_U32_I       CMP_GE, P0, R47, 16, CTRL_YLD(13)
    S_SEL_I             R47, R47, 16, P0, CTRL_ALU(6)       ; chunk = max(chunk, 16)
    S_IMAD_R            R59, R61, R47, RZ, CTRL_ALU(6)      ; p_start = split_id * chunk
    S_ISETP_U32_R       CMP_GE, P0, R59, R46, CTRL_YLD(13)  ; CTA-wide early exit!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IADD3_R           R45, R59, R47, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R45, R45, R46, CTRL_ALU(6)          ; p_end_cta = min(p_start+chunk, max_end)

    ; Token assignment for warp_id (0..11): qh_loc = warp_id>>1 (0..5), th = warp_id&1 (0..1)
    ; Tokens owned by this warp: t = k*2 + th for k = 0..k_cnt-1
    ; k_cnt (R51) = (B > th) ? (((B - 1 - th) >> 1) + 1) : 0
    S_LOP3_I            R30, R58, 1, LOP3_AND, CTRL_ALU(6)  ; th
    S_ISETP_U32_R       CMP_GT, P1, R49, R30, CTRL_ALU(1)   ; B > th
    S_ISUB_R            R31, R49, R30, CTRL_ALU(6)
    S_IADD3_I           R31, R31, -1, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R31, R31, 1,  CTRL_ALU(6)
    S_IADD3_I           R31, R31, 1,  RZ, CTRL_YLD(12)
    S_SEL_I             R51, R31, 0,  P1, CTRL_ALU(6)       ; k_cnt (0..4)

    ; Pre-quantize Q[t, qh, lane*8..+7] into registers R10..R17 (Q_i8) & R18..R21 (Q_sc_eff)
    ; Also zero O_smem / init ml_smem when k_cnt > 1!
    S_MOV_I             R10, 0, CTRL_ALU(1)
    S_MOV_I             R11, 0, CTRL_ALU(1)
    S_MOV_I             R12, 0, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(1)
    S_MOV_I             R14, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R50, 0, CTRL_ALU(6)                 ; k = 0

.fd_qlp:
    S_ISETP_U32_R       CMP_GE, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .fd_qdone, PRED_P0, CTRL_ALU(5)

    ; t = k*2 + th; qh = kh*6 + (warp_id>>1)
    S_LOP3_I            R30, R58, 1, LOP3_AND, CTRL_ALU(1)  ; th
    S_SHF_R_U32_I       R31, R58, 1, CTRL_ALU(6)            ; qh_loc (0..5)
    S_IMAD_I            R30, R50, 2, R30, CTRL_ALU(1)       ; t
    S_IMAD_I            R31, R60, 6, R31, CTRL_ALU(6)       ; qh (0..11)
    S_IMAD_I            R32, R30, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R32, R31, 256,  R32, CTRL_ALU(6)
    S_IMAD_I            R32, R57, 8,    R32, CTRL_ALU(1)    ; t*3072 + qh*256 + lane*8
    S_MOV_C0            R42, 0x168, CTRL_ALU(1)             ; q_f32_va
    S_MOV_C0            R43, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R32, 4, R42, CTRL_ALU(6)
    S_LDG_E_128         R0, R42, 0,  CTRL_WR(0, 1)          ; q[0..3] (bar 0)
    S_LDG_E_128         R4, R42, 16, CTRL_WR(0, 2)          ; q[4..7] (bar 0)

    ; Exact g=64 absmax across 8 lanes (lane >> 3 = grp 0..3!)
    S_FMAX_ABS_R        R34, RZ,  R0, CTRL_WAIT(1, 1)       ; |q0| (100% isa.py S_FMAX_ABS_R!)
    S_FMAX_ABS_R        R35, RZ,  R2, CTRL_ALU(1)           ; |q2|
    S_FMAX_ABS_R        R36, RZ,  R4, CTRL_ALU(1)           ; |q4|
    S_FMAX_ABS_R        R37, RZ,  R6, CTRL_ALU(4)           ; |q6|
    S_FMAX_ABS_R        R34, R34, R1, CTRL_ALU(1)           ; max(|q0|, |q1|)
    S_FMAX_ABS_R        R35, R35, R3, CTRL_ALU(1)           ; max(|q2|, |q3|)
    S_FMAX_ABS_R        R36, R36, R5, CTRL_ALU(1)           ; max(|q4|, |q5|)
    S_FMAX_ABS_R        R37, R37, R7, CTRL_ALU(4)           ; max(|q6|, |q7|)
    S_FMAX_R            R34, R34, R35, CTRL_ALU(1)
    S_FMAX_R            R36, R36, R37, CTRL_ALU(4)
    S_FMAX_R            R34, R34, R36, CTRL_ALU(6)
    DIA_SUB8_MAX_F32    R34, R35                            ; q_amax[grp]

    ; q_sc_eff (R24) = (q_amax / 127.0f) * 0.0625f; q_inv (R35) = (q_amax > 0) ? (127.0f/q_amax) : 0
    S_FMUL_I            R24, R34, DIA_F32_INV_127, CTRL_ALU(1)
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1)
    S_MUFU              MUFU_RCP, R35, R34, CTRL_WR(0, 5)   ; 1 / q_amax (bar 0; R36->FSETP = 6c!)
    S_FSETP_R           CMP_GT, P2, R34, R36, CTRL_ALU(1)
    S_FMUL_I            R24, R24, F32_INV_SQRT256, CTRL_YLD(11) ; P2 >= 12c!
    S_FMUL_I            R35, R35, DIA_F32_127, CTRL_WAIT(1, 6)
    S_FSEL_R            R35, R35, R36, P2, CTRL_ALU(6)      ; q_inv

    ; Quantize q[0..7] -> signed int8 [-127..+127] & pack via 6 PRMTs -> (R22, R23)!
    ; Use distinct XU write barriers 0..3 per group of 4 F2I (zero XU barrier reuse!)
    S_FMUL_R            R0, R0, R35, CTRL_ALU(1)
    S_FMUL_R            R1, R1, R35, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R35, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R35, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R35, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R35, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R35, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R35, CTRL_ALU(6)

    S_F2I_S32_RN        R0, R0, CTRL_WR(0, 1)
    S_F2I_S32_RN        R1, R1, CTRL_WR(1, 1)
    S_F2I_S32_RN        R2, R2, CTRL_WR(2, 1)
    S_F2I_S32_RN        R3, R3, CTRL_WR(3, 4)

    S_IMIN_S32_I        R0, R0, 127,  CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R0, R0, -127, CTRL_ALU(6)
    S_IMIN_S32_I        R1, R1, 127,  CTRL_WAIT(2, 6)
    S_IMAX_S32_I        R1, R1, -127, CTRL_ALU(6)
    S_IMIN_S32_I        R2, R2, 127,  CTRL_WAIT(4, 6)
    S_IMAX_S32_I        R2, R2, -127, CTRL_ALU(6)
    S_IMIN_S32_I        R3, R3, 127,  CTRL_WAIT(8, 6)
    S_IMAX_S32_I        R3, R3, -127, CTRL_ALU(6)
    S_PRMT_I            R34, R0, 0x0040, R1, CTRL_ALU(1)
    S_PRMT_I            R35, R2, 0x0040, R3, CTRL_ALU(4)
    S_PRMT_I            R22, R34, 0x5410, R35, CTRL_ALU(1)  ; q_i8[0..3]

    S_F2I_S32_RN        R4, R4, CTRL_WR(0, 1)
    S_F2I_S32_RN        R5, R5, CTRL_WR(1, 1)
    S_F2I_S32_RN        R6, R6, CTRL_WR(2, 1)
    S_F2I_S32_RN        R7, R7, CTRL_WR(3, 4)

    S_IMIN_S32_I        R4, R4, 127,  CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R4, R4, -127, CTRL_ALU(6)
    S_IMIN_S32_I        R5, R5, 127,  CTRL_WAIT(2, 6)
    S_IMAX_S32_I        R5, R5, -127, CTRL_ALU(6)
    S_IMIN_S32_I        R6, R6, 127,  CTRL_WAIT(4, 6)
    S_IMAX_S32_I        R6, R6, -127, CTRL_ALU(6)
    S_IMIN_S32_I        R7, R7, 127,  CTRL_WAIT(8, 6)
    S_IMAX_S32_I        R7, R7, -127, CTRL_ALU(6)
    S_PRMT_I            R34, R4, 0x0040, R5, CTRL_ALU(1)
    S_PRMT_I            R35, R6, 0x0040, R7, CTRL_ALU(4)
    S_PRMT_I            R23, R34, 0x5410, R35, CTRL_ALU(1)  ; q_i8[4..7]

    ; Commit (R22, R23, R24) into slot k in {0,1,2,3}
    S_ISETP_U32_I       CMP_EQ, P1, R50, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R50, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R50, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R50, 3, CTRL_YLD(12)
    S_MOV_R             R10, R22, CTRL_ALU(1), PRED_P1
    S_MOV_R             R11, R23, CTRL_ALU(1), PRED_P1
    S_MOV_R             R18, R24, CTRL_ALU(1), PRED_P1
    S_MOV_R             R12, R22, CTRL_ALU(1), PRED_P2
    S_MOV_R             R13, R23, CTRL_ALU(1), PRED_P2
    S_MOV_R             R19, R24, CTRL_ALU(1), PRED_P2
    S_MOV_R             R14, R22, CTRL_ALU(1), PRED_P3
    S_MOV_R             R15, R23, CTRL_ALU(1), PRED_P3
    S_MOV_R             R20, R24, CTRL_ALU(1), PRED_P3
    S_MOV_R             R16, R22, CTRL_ALU(1), PRED_P4
    S_MOV_R             R17, R23, CTRL_ALU(1), PRED_P4
    S_MOV_R             R21, R24, CTRL_ALU(1), PRED_P4

    ; If k_cnt > 1, zero O_smem[warp, k] and init ml_smem[warp, k] = {-big, 0}
    S_ISETP_U32_I       CMP_GT, P1, R51, 1, CTRL_YLD(13)
    S_BRA               .fd_qnxt, PRED_NP1, CTRL_ALU(5)

    S_MOV_I             R0, 0, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(1)
    S_MOV_I             R2, 0, CTRL_ALU(1)
    S_MOV_I             R3, 0, CTRL_ALU(1)
    S_MOV_I             R8, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R9, 0, CTRL_ALU(1)
    S_IMAD_I            R53, R58, 4, R50, CTRL_ALU(6)       ; wk = warp_id*4 + k
    S_SHF_R_U32_2R      R54, RZ, 29, R53, CTRL_ALU(1)       ; wk * 8
    S_SHF_R_U32_2R      R53, RZ, 22, R53, CTRL_ALU(1)       ; wk * 1024
    S_SHF_R_U32_2R      R30, RZ, 28, R57, CTRL_ALU(4)       ; lane * 16 (0-way STS.128!)
    S_IADD3_R           R53, R53, R30, RZ, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_YLD(12)
    S_STS_128           R53, 0x2200, R0, CTRL_RD(5, 1)
    S_STS_128           R53, 0x2400, R0, CTRL_RD(5, 1)
    S_STS_64            R54, 0xE200, R8, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.fd_qnxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R50, R50, 1, RZ, CTRL_ALU(6)
    S_BRA               .fd_qlp, PRED_PT, CTRL_ALU(5)

.fd_qdone:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; Initialize in-register O[0..7], m, l (used directly without O_smem when k_cnt == 1!)
    %assign _fdz 0
    %rep 8
        S_MOV_I         _fdz, F32_ZERO, CTRL_ALU(1)
        %assign _fdz (_fdz + 1)
    %endrep
    S_MOV_I             R8, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I             R9, F32_ZERO,    CTRL_ALU(1)
    S_MOV_R             R44, R59,        CTRL_ALU(6)        ; p_tile = p_start

    ; ========================================================================
    ; Main Cooperative KV Tile Loop (TILE_P = 16 -> 1x HBM2 read, 48x reuse!)
    ; ========================================================================
.fd_tilelp:
    S_ISETP_U32_R       CMP_GE, P0, R44, R45, CTRL_YLD(13)  ; p_tile >= p_end_cta?
    S_BRA               .fd_ep, PRED_P0, CTRL_ALU(5)

    ; tile_len (R47) = min(16, p_end_cta - p_tile)
    S_ISUB_R            R47, R45, R44, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R47, 16, CTRL_YLD(13)
    S_SEL_I             R47, R47, 16, P0, CTRL_ALU(6)

    ; Cooperative LDG.E.128.EF wave across all 384 threads:
    ;   tid 0..255:   K_q8[p_loc, vec16*16] & V_q8[p_loc, vec16*16] -> SMEM 0x0000 / 0x1000
    ;   tid 256..271: K_sc[sc_p, 0..3]                              -> SMEM 0x2000
    ;   tid 272..287: V_sc[sc_p, 0..3]                              -> SMEM 0x2100
    S_ISETP_U32_I       CMP_LT, P1, R56, 256, CTRL_YLD(13)
    S_BRA               .fd_ld_sc, PRED_NP1, CTRL_ALU(5)

    ; Volta ITS-safe predicated KV load (ZERO intra-warp branch divergence before BAR.SYNC!)
    S_SHF_R_U32_I       R30, R56, 4,  CTRL_ALU(1)           ; p_loc = tid >> 4 (0..15)
    S_LOP3_I            R31, R56, 15, LOP3_AND, CTRL_ALU(6) ; vec16 = tid & 15
    S_ISETP_U32_R       CMP_LT, P2, R30, R47, CTRL_ALU(6)   ; p_loc < tile_len? (warp-converged!)

    S_IADD3_R           R30, R44, R30, RZ, CTRL_ALU(6)      ; p_glob = p_tile + p_loc
    S_IMAD_I            R30, R30, 512, RZ, CTRL_ALU(6)
    S_IMAD_I            R30, R60, 256, R30, CTRL_ALU(6)     ; p_glob*512 + kh*256
    S_IMAD_I            R30, R31, 16,  R30, CTRL_ALU(1)     ; + vec16*16
    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; kv_k_q8_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_MOV_C0            R26, 0x180, CTRL_ALU(1)             ; kv_v_q8_va
    S_MOV_C0            R27, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R30, 1, R42, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R30, 1, R26, CTRL_ALU(6)
    S_LDG_E_128_EF      R32, R42, 0, CTRL_WR(0, 1), PRED_P2 ; K_q8 (bar 0, predicated!)
    S_LDG_E_128_EF      R36, R26, 0, CTRL_WR(1, 1), PRED_P2 ; V_q8 (bar 1, predicated!)
    S_SHF_R_U32_2R      R31, RZ, 28, R56, CTRL_ALU(6)       ; tid * 16
    S_STS_128           R31, 0x0000, R32, CTRL_RD_WAIT(5, 1, 1), PRED_P2
    S_STS_128           R31, 0x1000, R36, CTRL_RD_WAIT(5, 2, 2), PRED_P2
    S_BRA               .fd_ld_sync, PRED_PT, CTRL_ALU(5)

.fd_ld_sc:
    S_IADD3_I           R30, R56, -256, RZ, CTRL_ALU(6)     ; sc_idx (0..127; warp 8 is 0..31 uniform!)
    S_ISETP_U32_I       CMP_LT, P2, R30, 32, CTRL_YLD(13)   ; warp-uniform: warp 8 vs warps 9..11!
    S_BRA               .fd_ld_sync, PRED_NP2, CTRL_ALU(5)

    S_LOP3_I            R31, R30, 15, LOP3_AND, CTRL_ALU(1) ; sc_p (0..15)
    S_SHF_R_U32_I       R32, R30, 4,  CTRL_ALU(6)           ; is_v (0 or 1)
    S_ISETP_U32_R       CMP_LT, P3, R31, R47, CTRL_ALU(6)   ; sc_p < tile_len? (predicated, 0 ITS split!)

    S_IADD3_R           R33, R44, R31, RZ, CTRL_ALU(6)      ; p_glob
    S_IMAD_I            R33, R33, 8, RZ, CTRL_ALU(6)
    S_IMAD_I            R33, R60, 4, R33, CTRL_ALU(6)       ; (p_glob*2 + kh)*4 floats
    S_ISETP_U32_I       CMP_EQ, P4, R32, 0, CTRL_ALU(1)
    S_MOV_C0            R42, 0x178, CTRL_ALU(1)             ; kv_k_sc_va
    S_MOV_C0            R43, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)             ; kv_v_sc_va
    S_MOV_C0            R27, 0x18c, CTRL_YLD(10)
    S_SEL_R             R42, R42, R26, P4, CTRL_ALU(1)
    S_SEL_R             R43, R43, R27, P4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R33, 4, R42, CTRL_ALU(6)
    S_LDG_E_128_EF      R36, R42, 0, CTRL_WR(0, 1), PRED_P3 ; 4 FP32 scales (bar 0, predicated!)
    S_SHF_R_U32_2R      R30, RZ, 28, R30, CTRL_ALU(6)       ; sc_idx * 16 (0..511)
    S_STS_128           R30, 0x2000, R36, CTRL_RD_WAIT(5, 1, 2), PRED_P3

.fd_ld_sync:
    S_WARPSYNC_ALL      CTRL_WAIT(32, 6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ========================================================================
    ; Per-Warp Compute Loop over k = 0..k_cnt-1 (0 O-SMEM touches when k_cnt==1!)
    ; ========================================================================
    S_MOV_I             R50, 0, CTRL_ALU(6)                 ; k = 0

.fd_klp:
    S_ISETP_U32_R       CMP_GE, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .fd_tilenxt, PRED_P0, CTRL_ALU(5)

    ; t = k*2 + th; causal limit p_end_tok (R52) = min(p_tile + tile_len, start_pos + t + 1)
    S_LOP3_I            R30, R58, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R30, R50, 2, R30, CTRL_ALU(6)       ; t
    S_IADD3_R           R52, R48, R30, RZ, CTRL_ALU(6)
    S_IADD3_I           R52, R52, 1,   RZ, CTRL_ALU(6)      ; end_pos = start_pos + t + 1
    S_ISETP_U32_R       CMP_GE, P0, R44, R52, CTRL_YLD(13)  ; whole tile past causal end?
    S_BRA               .fd_knxt, PRED_P0, CTRL_ALU(5)

    S_IADD3_R           R30, R44, R47, RZ, CTRL_ALU(6)      ; p_tile + tile_len
    S_IMIN_U32_R        R52, R30, R52, CTRL_ALU(6)          ; p_end_tok
    S_ISUB_R            R52, R52, R44, CTRL_ALU(6)          ; p_cnt_tok (1..tile_len)

    ; Select active token's (cur_q0=R22, cur_q1=R23, cur_qsc=R24) from R10..R21!
    S_ISETP_U32_I       CMP_EQ, P1, R50, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R50, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R50, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P4, R50, 3, CTRL_YLD(12)
    S_MOV_R             R22, R10, CTRL_ALU(1), PRED_P1
    S_MOV_R             R23, R11, CTRL_ALU(1), PRED_P1
    S_MOV_R             R24, R18, CTRL_ALU(1), PRED_P1
    S_MOV_R             R22, R12, CTRL_ALU(1), PRED_P2
    S_MOV_R             R23, R13, CTRL_ALU(1), PRED_P2
    S_MOV_R             R24, R19, CTRL_ALU(1), PRED_P2
    S_MOV_R             R22, R14, CTRL_ALU(1), PRED_P3
    S_MOV_R             R23, R15, CTRL_ALU(1), PRED_P3
    S_MOV_R             R24, R20, CTRL_ALU(1), PRED_P3
    S_MOV_R             R22, R16, CTRL_ALU(1), PRED_P4
    S_MOV_R             R23, R17, CTRL_ALU(1), PRED_P4
    S_MOV_R             R24, R21, CTRL_ALU(1), PRED_P4

    ; If k_cnt > 1, load (O[0..7], m, l) from O_smem / ml_smem
    S_ISETP_U32_I       CMP_GT, P5, R51, 1, CTRL_YLD(13)
    S_BRA               .fd_pinit, PRED_NP5, CTRL_ALU(5)

    S_IMAD_I            R53, R58, 4, R50, CTRL_ALU(6)
    S_SHF_R_U32_2R      R54, RZ, 29, R53, CTRL_ALU(1)       ; ml_smem_off
    S_SHF_R_U32_2R      R53, RZ, 22, R53, CTRL_ALU(1)       ; wk * 1024
    S_SHF_R_U32_2R      R30, RZ, 28, R57, CTRL_ALU(4)       ; lane * 16 (0-way LDS.128!)
    S_IADD3_R           R53, R53, R30, RZ, CTRL_ALU(6)      ; o_smem_off
    S_LDS_128           R0, R53, 0x2200, CTRL_WR(0, 1)
    S_LDS_128           R4, R53, 0x2400, CTRL_WR(0, 1)
    S_LDS_64            R8, R54, 0xE200, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)

.fd_pinit:
    ; Inner loop over p_loc = 0..p_cnt_tok-1:
    ;   R46 = p_loc, R42 = lane*8 (KV SMEM col), R43 = (lane>>3)*4 (scale SMEM col)
    S_MOV_I             R46, 0, CTRL_ALU(1)
    S_SHF_R_U32_2R      R42, RZ, 29, R57, CTRL_ALU(1)       ; lane * 8
    S_SHF_R_U32_I       R43, R57, 3,  CTRL_ALU(4)           ; grp = lane >> 3
    S_SHF_R_U32_2R      R43, RZ, 30, R43, CTRL_ALU(6)       ; grp * 4

.fd_plp:
    S_ISETP_U32_R       CMP_GE, P0, R46, R52, CTRL_YLD(13)
    S_BRA               .fd_pdone, PRED_P0, CTRL_ALU(5)

    ; Dedicated SMEM address regs R34=kv_off, R35=sc_off (0 MIO-addr WAR: untouched until bar 0 & 1 waited!)
    S_SHF_R_U32_2R      R34, RZ, 24, R46, CTRL_ALU(1)       ; p_loc * 256
    S_SHF_R_U32_2R      R35, RZ, 28, R46, CTRL_ALU(4)       ; p_loc * 16
    S_IADD3_R           R34, R34, R42, RZ, CTRL_ALU(1)      ; kv_off (dedicated addr!)
    S_IADD3_R           R35, R35, R43, RZ, CTRL_ALU(6)      ; sc_off (dedicated addr!)

    ; Load K_q8 (R26:27, bar 0), V_q8 (R28:29, bar 1), K_sc (R30, bar 0), V_sc (R25, bar 1)
    S_LDS_64            R26, R34, 0x0000, CTRL_WR(0, 1)     ; k0=R26(E), k1=R27(O)
    S_LDS_64            R28, R34, 0x1000, CTRL_WR(1, 1)     ; v0=R28(E), v1=R29(O)
    S_LDS               R30, R35, 0x2000, CTRL_WR(0, 1)     ; k_sc=R30
    S_LDS               R25, R35, 0x2100, CTRL_WR(1, 2)     ; v_sc=R25

    ; Native Volta IDP.4A.S8.S8 (0 bank conflicts; interleaved FMUL gives >=6c IDP->IADD3!)
    S_IDP4A_S8          R32, R22, R26, RZ,  CTRL_WAIT(1, 4) ; dp0 = dot4(q0, k0)
    S_IDP4A_S8          R32, R23, R27, R32, CTRL_ALU(1)     ; dp  = dp0 + dot4(q1, k1)
    S_FMUL_R            R31, R24, R30, CTRL_ALU(5)          ; q_sc_eff[g] * k_sc[g] (IDP->IADD3 = 6c!)

    ; Exact 2-inst Magic-Float INT32 -> FP32 (bit-exact for |dp| <= 129,032 << 4,194,303, 0 XU!)
    S_IADD3_I           R32, R32, 0x4b400000, RZ, CTRL_ALU(6) ; INT->FP32 >= 6c!
    S_FADD_I            R32, R32, 0xcb400000, CTRL_ALU(6)   ; dp_f32
    S_FMUL_R            R31, R32, R31, CTRL_ALU(6)          ; partial score for 8 dims
    DIA_WARP_SUM_F32    R31, R32                            ; full 256-dim score s in R31!

    ; Online softmax: m_new (R30), alpha (R32, bar 2), w (R33, bar 3)
    S_FMAX_R            R30, R8,  R31, CTRL_ALU(6)          ; m_new = max(m, s)
    S_FSUB_R            R32, R8,  R30, CTRL_ALU(1)          ; m - m_new
    S_FSUB_R            R33, R31, R30, CTRL_ALU(6)          ; s - m_new
    S_FMUL_I            R32, R32, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R33, R33, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R32, R32, CTRL_WR(2, 1)   ; alpha (bar 2)
    S_MUFU              MUFU_EX2, R33, R33, CTRL_WR(3, 1)   ; w     (bar 3)

    ; Unpack 8 signed int8 V (R28, R29, bar 1) -> swapped-parity FP32 R35,R34,R37,R36,R39,R38,R41,R40!
    ; (Overlapped completely behind MUFU_EX2 latency!)
    S_MOV_I             R31, F32_MAGIC_U32, CTRL_WAIT(2, 1) ; 0x4b000000 (bytes {00,00,00,4b})
    S_LOP3_I            R28, R28, 0x80808080, LOP3_XOR, CTRL_ALU(1) ; u0..u3 = v_s8 + 128
    S_LOP3_I            R29, R29, 0x80808080, LOP3_XOR, CTRL_ALU(4) ; u4..u7
    S_PRMT_I            R35, R28, 0x7540, R31, (CTRL_ALU(1) | DIA_REUSE_C) ; V0 -> ODD  R35
    S_PRMT_I            R34, R28, 0x7541, R31, (CTRL_ALU(1) | DIA_REUSE_C) ; V1 -> EVEN R34
    S_PRMT_I            R37, R28, 0x7542, R31, (CTRL_ALU(1) | DIA_REUSE_C) ; V2 -> ODD  R37
    S_PRMT_I            R36, R28, 0x7543, R31, (CTRL_ALU(1) | DIA_REUSE_C) ; V3 -> EVEN R36
    S_PRMT_I            R39, R29, 0x7540, R31, (CTRL_ALU(1) | DIA_REUSE_C) ; V4 -> ODD  R39
    S_PRMT_I            R38, R29, 0x7541, R31, (CTRL_ALU(1) | DIA_REUSE_C) ; V5 -> EVEN R38
    S_PRMT_I            R41, R29, 0x7542, R31, (CTRL_ALU(1) | DIA_REUSE_C) ; V6 -> ODD  R41
    S_PRMT_I            R40, R29, 0x7543, R31, CTRL_ALU(1)                 ; V7 -> EVEN R40 (R35 gap=8c >= 6c!)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_P128, CTRL_ALU(1)          ; exact V0 (R35: 8c >= 6c!)
    S_FADD_I            R34, R34, F32_NEG_MAGIC_P128, CTRL_ALU(1)          ; exact V1 (8c)
    S_FADD_I            R37, R37, F32_NEG_MAGIC_P128, CTRL_ALU(1)          ; exact V2 (8c)
    S_FADD_I            R36, R36, F32_NEG_MAGIC_P128, CTRL_ALU(1)          ; exact V3 (8c)
    S_FADD_I            R39, R39, F32_NEG_MAGIC_P128, CTRL_ALU(1)          ; exact V4 (8c)
    S_FADD_I            R38, R38, F32_NEG_MAGIC_P128, CTRL_ALU(1)          ; exact V5 (8c)
    S_FADD_I            R41, R41, F32_NEG_MAGIC_P128, CTRL_ALU(1)          ; exact V6 (8c)
    S_FADD_I            R40, R40, F32_NEG_MAGIC_P128, CTRL_ALU(1)          ; exact V7 (8c)

    ; Wait alpha (bar 2) & w (bar 3) -> update m, l, rescale O, compute w_eff = w * v_sc -> O += w_eff * V!
    S_MOV_R             R8,  R30, CTRL_WAIT(12, 1)          ; m = m_new
    S_FFMA_R            R9,  R9,  R32, R33, CTRL_ALU(1)     ; l = l*alpha + w ({R9(O),R32(E),R33(O)}=0 conflict!)
    S_FMUL_R            R33, R33, R25, CTRL_ALU(1)          ; w_eff (ODD R33) = w * v_sc[g]
    S_FMUL_R            R0,  R0,  R32, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R1,  R1,  R32, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R2,  R2,  R32, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R3,  R3,  R32, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R4,  R4,  R32, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R5,  R5,  R32, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R6,  R6,  R32, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R7,  R7,  R32, CTRL_ALU(1)          ; R0..R3 >= 4c, R33 >= 9c, V >= 10c!

    ; 0-bank-conflict FFMA accumulation (R33=ODD, O_even+V_odd / O_odd+V_even!)
    S_FFMA_R            R0,  R33, R35, R0, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_FFMA_R            R1,  R33, R34, R1, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_FFMA_R            R2,  R33, R37, R2, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_FFMA_R            R3,  R33, R36, R3, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_FFMA_R            R4,  R33, R39, R4, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_FFMA_R            R5,  R33, R38, R5, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_FFMA_R            R6,  R33, R41, R6, (CTRL_ALU(1) | CTRL_REUSE_A)
    S_FFMA_R            R7,  R33, R40, R7, CTRL_ALU(1)

    S_IADD3_I           R46, R46, 1, RZ, CTRL_ALU(6)
    S_BRA               .fd_plp, PRED_PT, CTRL_ALU(5)

.fd_pdone:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    ; If k_cnt > 1, store (O[0..7], m, l) back to O_smem / ml_smem
    S_ISETP_U32_I       CMP_GT, P5, R51, 1, CTRL_YLD(13)
    S_BRA               .fd_knxt, PRED_NP5, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_YLD(13)
    S_STS_128           R53, 0x2200, R0, CTRL_RD(5, 1)
    S_STS_128           R53, 0x2400, R4, CTRL_RD(5, 1)
    S_STS_64            R54, 0xE200, R8, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.fd_knxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R50, R50, 1, RZ, CTRL_ALU(6)
    S_BRA               .fd_klp, PRED_PT, CTRL_ALU(5)

.fd_tilenxt:
    S_BAR_SYNC          CTRL_ALU(6)                         ; protect KV SMEM before next tile!
    S_IADD3_I           R44, R44, 16, RZ, CTRL_ALU(6)       ; p_tile += TILE_P
    S_BRA               .fd_tilelp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; Epilogue: Write Split-K partials (o_part, ml_part) to sk_buf_va
    ;   slot = (t*12 + qh)*split_k + split_id; ml_base = split_k * 98304 (96*1024)
    ; ========================================================================
.fd_ep:
    S_MOV_C0            R44, 0x198, CTRL_ALU(6)             ; split_k
    S_ISETP_U32_I       CMP_NE, P1, R44, 0, CTRL_YLD(13)
    S_SEL_I             R44, R44, 32, P1, CTRL_ALU(6)       ; split_k (default 32)
    S_MOV_I             R50, 0, CTRL_ALU(6)                 ; k = 0

.fd_eplp:
    S_ISETP_U32_R       CMP_GE, P0, R50, R51, CTRL_YLD(13)
    S_BRA               .fd_exit, PRED_P0, CTRL_ALU(5)

    S_LOP3_I            R30, R58, 1, LOP3_AND, CTRL_ALU(1)  ; th
    S_SHF_R_U32_I       R31, R58, 1, CTRL_ALU(6)            ; qh_loc
    S_IMAD_I            R30, R50, 2, R30, CTRL_ALU(1)       ; t
    S_IMAD_I            R31, R60, 6, R31, CTRL_ALU(6)       ; qh (0..11)
    S_IADD3_R           R32, R48, R30, RZ, CTRL_ALU(6)
    S_IADD3_I           R32, R32, 1,   RZ, CTRL_ALU(6)      ; end_pos = start_pos + t + 1
    S_ISETP_U32_R       CMP_GE, P0, R59, R32, CTRL_YLD(13)  ; empty split for this t?
    S_BRA               .fd_epnxt, PRED_P0, CTRL_ALU(5)

    ; Load final (O, m, l) from SMEM if k_cnt > 1
    S_ISETP_U32_I       CMP_GT, P5, R51, 1, CTRL_YLD(13)
    S_BRA               .fd_epst, PRED_NP5, CTRL_ALU(5)

    S_IMAD_I            R53, R58, 4, R50, CTRL_ALU(6)
    S_SHF_R_U32_2R      R54, RZ, 29, R53, CTRL_ALU(1)
    S_SHF_R_U32_2R      R53, RZ, 22, R53, CTRL_ALU(1)
    S_SHF_R_U32_2R      R33, RZ, 28, R57, CTRL_ALU(4)       ; lane * 16 (0-way LDS.128!)
    S_IADD3_R           R53, R53, R33, RZ, CTRL_ALU(6)
    S_LDS_128           R0, R53, 0x2200, CTRL_WR(0, 1)
    S_LDS_128           R4, R53, 0x2400, CTRL_WR(0, 1)
    S_LDS_64            R8, R54, 0xE200, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)

.fd_epst:
    ; slot (R34) = (t*12 + qh)*split_k + split_id
    S_IMAD_I            R34, R30, 12,  R31, CTRL_ALU(6)
    S_IMAD_R            R34, R34, R44, R61, CTRL_ALU(1)     ; {R34(E),R44(E),R61(O)} -> 0 conflict!
    S_MOV_C0            R42, 0x160, CTRL_ALU(1)             ; sk_buf_va -> o_ptr
    S_MOV_C0            R43, 0x164, CTRL_ALU(1)
    S_MOV_C0            R26, 0x160, CTRL_ALU(1)             ; sk_buf_va -> ml_ptr
    S_MOV_C0            R27, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R34, 1024, R42, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R57, 32,   R42, CTRL_ALU(1)    ; &o_part[slot, lane*8]
    S_IMAD_I            R35, R44, 98304, RZ, CTRL_ALU(6)    ; ml_off = split_k * 96 * 1024
    S_IMAD_WIDE_U32_R   R26, R55, R35, R26, CTRL_ALU(6)     ; {R55(O),R35(O),R26(E)} -> 0 conflict!
    S_IMAD_WIDE_U32_I   R26, R34, 8,   R26, CTRL_ALU(1)     ; &ml_part[slot]
    S_ISETP_U32_I       CMP_EQ, P2, R57, 0, CTRL_YLD(12)
    S_STG_E_128         R42, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R42, 16, R4, CTRL_RD(5, 1)
    S_STG_E_64          R26, 0,  R8, CTRL_RD(5, 2), PRED_P2
    S_NOP               CTRL_WAIT(32, 1)

.fd_epnxt:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_IADD3_I           R50, R50, 1, RZ, CTRL_ALU(6)
    S_BRA               .fd_eplp, PRED_PT, CTRL_ALU(5)

.fd_exit:
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DIA_PAD_256

; ============================================================================
; 8. k_flash_decode_q8_0_64_red_sm70 (Split-K Online LSE Reduce + Optional Gate)
;    grid = (12, B, 1) [ctaid.x=qh in 0..11, ctaid.y=t in 0..B-1], block = 32 (1w),
;    regs = 48 (max <= R45), smem = 0x0.
;    cbuf0 ABI:
;      0x160 u64 out_f16_va     ([B, 12, 256] f16)
;      0x168 u64 sk_buf_va      (o_part + ml_part at +split_k*98304)
;      0x170 u64 qg_f32_va      ([B, 6144] f32 gate at h*512+256; 0 -> ungated!)
;      0x178 u64 state_va       ([+0]=start_pos, [+16]=B; 0 -> imm below)
;      0x180 u32 split_k        (0 -> 32)
;      0x184 u32 start_pos_imm
;      0x188 u32 B_imm
; ============================================================================
align 256
k_flash_decode_q8_0_64_red_sm70:
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)       ; lane (0..31)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; qh   (0..11)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; t    (0..B-1)

    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R4,  0x184, CTRL_ALU(1)             ; start_pos_imm
    S_MOV_C0            R5,  0x188, CTRL_ALU(1)             ; B_imm
    S_MOV_C0            R3,  0x180, CTRL_ALU(6)             ; split_k

    S_LOP3_R            R6, R14, R15, LOP3_OR, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R6, 0, CTRL_YLD(12)
    S_LDG_E             R4, R14, 0,  CTRL_WR(3, 1), PRED_P0 ; start_pos (bar 3)
    S_LDG_E             R5, R14, 16, CTRL_WR(3, 2), PRED_P0 ; B         (bar 3)
    S_SEL_I             R3, R3, 32, P1, CTRL_WAIT(15, 6)    ; split_k, wait S2R + bar 3!

    S_ISETP_U32_I       CMP_LE, P0, R5, 8, CTRL_YLD(13)
    S_SEL_I             R5, R5, 8, P0, CTRL_ALU(6)          ; clamp B <= 8 (match idp4a!)
    S_ISETP_U32_R       CMP_GE, P0, R2, R5, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; max_end (R8) = start_pos + B; chunk (R6) = max(16, ceil(max_end / split_k))
    S_IADD3_R           R8, R4, R5, RZ, CTRL_ALU(6)
    DIA_CEIL_DIV_U32    R6, R8, R3, R16, R17, R18, R19
    S_ISETP_U32_I       CMP_GE, P0, R6, 16, CTRL_YLD(13)
    S_SEL_I             R6, R6, 16, P0, CTRL_ALU(6)         ; chunk = max(chunk, 16)

    S_IADD3_R           R7, R4, R2, RZ, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 1,  RZ, CTRL_ALU(6)         ; end_pos = start_pos + t + 1

    ; slot_base (R8) = (t*12 + qh) * split_k
    S_IMAD_I            R8, R2, 12, R1, CTRL_ALU(6)
    S_IMAD_R            R8, R8, R3, RZ, CTRL_ALU(1)
    S_IMAD_I            R9, R3, 98304, RZ, CTRL_ALU(1)      ; ml_off = split_k * 96 * 1024
    S_MOV_C0            R10, 0x168, CTRL_ALU(1)             ; sk_buf_va -> o_ptr
    S_MOV_C0            R11, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x168, CTRL_ALU(1)             ; sk_buf_va -> ml_ptr
    S_MOV_C0            R13, 0x16c, CTRL_ALU(1)
    S_MOV_I             R15, 1,     CTRL_ALU(6)             ; const 1 (ODD!)
    S_IMAD_WIDE_U32_I   R10, R8,  1024, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R0,  32,   R10, CTRL_ALU(1)    ; &o_part[slot_base, lane*8]
    S_IMAD_WIDE_U32_R   R12, R15, R9,   R12, CTRL_ALU(6)    ; {R15(O),R9(O),R12(E)} -> 0 conflict!
    S_IMAD_WIDE_U32_I   R12, R8,  8,    R12, CTRL_ALU(6)    ; &ml_part[slot_base]

    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R32, F32_NEG_BIG, CTRL_ALU(1)       ; m
    S_MOV_I             R33, 0, CTRL_ALU(1)                 ; l
    S_MOV_I             R14, 0, CTRL_ALU(6)                 ; p_cur = 0

.fdr_lp:
    S_ISETP_U32_R       CMP_GE, P0, R14, R7, CTRL_YLD(13)
    S_BRA               .fdr_done, PRED_P0, CTRL_ALU(5)

    S_LDG_E_64          R34, R12, 0,  CTRL_WR(0, 1)         ; m_s (R34), l_s (R35)
    S_LDG_E_128         R16, R10, 0,  CTRL_WR(1, 1)         ; o_s[0..3]
    S_LDG_E_128         R20, R10, 16, CTRL_WR(1, 2)         ; o_s[4..7]

    S_FMAX_R            R36, R32, R34, CTRL_WAIT(1, 6)      ; m_new
    S_FSUB_R            R37, R32, R36, CTRL_ALU(1)
    S_FSUB_R            R38, R34, R36, CTRL_ALU(6)
    S_FMUL_I            R37, R37, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R38, R38, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(2, 1)   ; a_old (bar 2)
    S_MUFU              MUFU_EX2, R38, R38, CTRL_WR(3, 4)   ; a_new (bar 3)

    S_MOV_R             R32, R36, CTRL_WAIT(14, 1)          ; wait bar 1 + bar 2 + bar 3
    S_FMUL_R            R33, R33, R37, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R24, R24, R37, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R25, R25, R37, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R26, R26, R37, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R27, R27, R37, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R28, R28, R37, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R29, R29, R37, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R30, R30, R37, (CTRL_ALU(1) | CTRL_REUSE_B)
    S_FMUL_R            R31, R31, R37, CTRL_ALU(6)

    ; Swapped-parity safe FFMA: R38 is EVEN! Notice R16..23 & R24..31 have SAME parity!
    ; Even O (R24,26,28,30) + Even o_s (R16,18,20,22) + Even R38 = 3 EVEN! -> Move a_new to ODD R39!
    S_MOV_R             R39, R38, CTRL_ALU(6)               ; a_new in ODD R39 -> 0 bank conflicts!
    S_FFMA_R            R33, R35, R38, R33, CTRL_ALU(1)     ; {R35(O),R38(E),R33(O)} = 0 conflict!
    S_FFMA_R            R24, R16, R39, R24, CTRL_ALU(1)     ; {R16(E),R39(O),R24(E)} = 0 conflict!
    S_FFMA_R            R25, R17, R38, R25, CTRL_ALU(1)     ; {R17(O),R38(E),R25(O)} = 0 conflict!
    S_FFMA_R            R26, R18, R39, R26, CTRL_ALU(1)
    S_FFMA_R            R27, R19, R38, R27, CTRL_ALU(1)
    S_FFMA_R            R28, R20, R39, R28, CTRL_ALU(1)
    S_FFMA_R            R29, R21, R38, R29, CTRL_ALU(1)
    S_FFMA_R            R30, R22, R39, R30, CTRL_ALU(1)
    S_FFMA_R            R31, R23, R38, R31, CTRL_ALU(1)

    S_IMAD_WIDE_U32_I   R10, R15, 1024, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R15, 8,    R12, CTRL_ALU(1)
    S_IADD3_R           R14, R14, R6,   RZ,  CTRL_ALU(6)
    S_BRA               .fdr_lp, PRED_PT, CTRL_ALU(5)

.fdr_done:
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; qg_f32_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)

    S_IMAD_I            R6, R2, 3072, RZ, CTRL_ALU(6)
    S_IMAD_I            R6, R1, 256,  R6, CTRL_ALU(6)
    S_IMAD_I            R6, R0, 8,    R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R6, 2,    R4, CTRL_ALU(1)       ; out_f16_ptr
    S_MUFU              MUFU_RCP, R33, R33, CTRL_WR(4, 4)   ; inv_l (bar 4)

    S_FMUL_R            R24, R24, R33, CTRL_WAIT(16, 1)
    S_FMUL_R            R25, R25, R33, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R33, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R33, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R33, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R33, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R33, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R33, CTRL_ALU(6)

    ; Optional * sigmoid(gate) iff qg_f32_va != 0!
    S_LOP3_R            R10, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_YLD(13)
    S_BRA               .fdr_pack, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R7, R2, 6144, RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R1, 512,  R7, CTRL_ALU(6)
    S_IADD3_I           R7, R7, 256,  RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R0, 8,    R7, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R7, 4,    R8, CTRL_ALU(6)       ; gate_ptr
    S_LDG_E_128         R36, R8, 0,  CTRL_WR(0, 1)          ; gate[0..3]
    S_LDG_E_128         R40, R8, 16, CTRL_WR(1, 2)          ; gate[4..7]

    S_FMUL_I            R36, R36, F32_NEG_LOG2E, CTRL_WAIT(1, 1)
    S_FMUL_I            R37, R37, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R38, R38, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R39, R39, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R38, R38, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(4, 4)
    S_FADD_I            R36, R36, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R38, R38, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R39, R39, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R38, R38, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R39, R39, CTRL_WR(4, 4)
    S_FMUL_R            R24, R24, R36, CTRL_WAIT(1, 1)
    S_FMUL_R            R25, R25, R37, CTRL_WAIT(4, 1)
    S_FMUL_R            R26, R26, R38, CTRL_WAIT(8, 1)
    S_FMUL_R            R27, R27, R39, CTRL_WAIT(16, 6)

    S_FMUL_I            R40, R40, F32_NEG_LOG2E, CTRL_WAIT(2, 1)
    S_FMUL_I            R41, R41, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R42, R42, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R43, R43, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R40, R40, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R41, R41, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R42, R42, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R43, R43, CTRL_WR(4, 4)
    S_FADD_I            R40, R40, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R41, R41, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R42, R42, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R43, R43, F32_ONE, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_RCP, R40, R40, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R42, R42, CTRL_WR(3, 1)
    S_MUFU              MUFU_RCP, R43, R43, CTRL_WR(4, 4)
    S_FMUL_R            R28, R28, R40, CTRL_WAIT(1, 1)
    S_FMUL_R            R29, R29, R41, CTRL_WAIT(4, 1)
    S_FMUL_R            R30, R30, R42, CTRL_WAIT(8, 1)
    S_FMUL_R            R31, R31, R43, CTRL_WAIT(16, 6)

.fdr_pack:
    ; Convert 8 FP32 -> 4 FP16x2 (distinct XU bars 0..3 -> 0 XU barrier reuse!) & coalesced STG.E.128!
    S_F2F_F16_F32       R24, R24, CTRL_WR(0, 1)
    S_F2F_F16_F32       R25, R25, CTRL_WR(1, 1)
    S_F2F_F16_F32       R26, R26, CTRL_WR(2, 1)
    S_F2F_F16_F32       R27, R27, CTRL_WR(3, 4)
    S_PRMT_I            R36, R24, 0x5410, R25, CTRL_WAIT(3, 1)
    S_PRMT_I            R37, R26, 0x5410, R27, CTRL_WAIT(12, 1)
    S_F2F_F16_F32       R28, R28, CTRL_WR(0, 1)
    S_F2F_F16_F32       R29, R29, CTRL_WR(1, 1)
    S_F2F_F16_F32       R30, R30, CTRL_WR(2, 1)
    S_F2F_F16_F32       R31, R31, CTRL_WR(3, 4)
    S_PRMT_I            R38, R28, 0x5410, R29, CTRL_WAIT(3, 1)
    S_PRMT_I            R39, R30, 0x5410, R31, CTRL_WAIT(12, 6)
    S_STG_E_128         R4, 0, R36, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    DIA_PAD_256

; ============================================================================
; 9. k_embed_i8g64_batch_q38 (DIAMOND QT_I8G64_RD32 Token Embedding Gather)
;    Drop-in cbuf0 ABI identical to k_embed_q4_k_batch_q38!
;    grid = (5, B, 1), block = 128 (4w = 4 SBs/CTA -> 20 SBs = 5120 dims),
;    regs = 48 (max <= R43), smem = 0x400.
; ============================================================================
align 256
k_embed_i8g64_batch_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; sb_blk (0..4)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; tok_b  (0..B-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane   (0..31)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f32_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; embd_va (QT_I8G64_RD32)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; tok_ids_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; B
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)             ; start_pos
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; call_seq
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; conv_parity
    S_MOV_C0            R18, 0x190, CTRL_ALU(6)             ; ce_call_seq

    S_LOP3_3R           R14, R0, R1, R2, LOP3_OR3, CTRL_WAIT(15, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_YLD(13)
    S_STG_E             R10, 0,  R13, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 16, R12, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 20, R16, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 24, R17, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 60, R18, CTRL_RD(5, 2), PRED_P0

    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 4)           ; tok_id (bar 0)

    S_SHF_R_U32_I       R15, R0, 5, CTRL_ALU(6)             ; warp (0..3)
    S_IMAD_I            R15, R1, 4, R15, CTRL_ALU(6)        ; sb_local (0..19)

    ; Wait tok_id (bar 0) + state STG (bar 5) = mask 33!
    S_SHF_R_U32_I       R19, R14, 5, CTRL_WAIT(33, 1)       ; mt = tok_id >> 5
    S_LOP3_I            R20, R14, 31, LOP3_AND, CTRL_ALU(6) ; local_row = tok_id & 31
    ; Self-inverse RD32 slot = w_row_slot(local_row) = (r&19) + (r&4)*2 + ((r&8)>>1)
    DIA_CALC_WROW       R21, R20, R22, R23, R24             ; R21 = slot (0..31)
    S_IMAD_I            R19, R19, 20, R15, CTRL_ALU(6)      ; tile_idx = mt*20 + sb_local
    S_IMAD_WIDE_U32_I   R6,  R19, 8448, R6, CTRL_ALU(6)     ; tile_base (R6:7)

    ; sub = lane >> 2 (0..7), chunk = lane & 3 (0..3), grp = sub >> 1 (0..3)
    S_SHF_R_U32_I       R22, R3,  2, CTRL_ALU(1)            ; sub (0..7)
    S_LOP3_I            R23, R3,  3, LOP3_AND, CTRL_ALU(4)  ; chunk (0..3)
    S_SHF_R_U32_I       R24, R22, 1, CTRL_ALU(1)            ; grp (0..3)
    S_SHF_R_U32_2R      R25, RZ, 22, R22, CTRL_ALU(1)       ; sub * 1024
    S_SHF_R_U32_2R      R26, RZ, 27, R21, CTRL_ALU(1)       ; slot * 32
    S_SHF_R_U32_2R      R27, RZ, 29, R23, CTRL_ALU(4)       ; chunk * 8
    S_IADD3_R           R25, R25, R26, R27, CTRL_ALU(6)     ; q8_off
    S_SHF_R_U32_2R      R28, RZ, 26, R24, CTRL_ALU(1)       ; grp * 64
    S_SHF_R_U32_2R      R29, RZ, 31, R21, CTRL_ALU(4)       ; slot * 2
    S_IADD3_R           R28, R28, R29, RZ,  CTRL_ALU(4)
    S_IADD3_I           R28, R28, 8192, RZ, CTRL_ALU(6)     ; sc_off
    S_IMAD_WIDE_U32_I   R10, R25, 1, R6, CTRL_ALU(1)        ; &q8[sub, slot, chunk*8]
    S_IMAD_WIDE_U32_I   R12, R28, 1, R6, CTRL_ALU(6)        ; &scales[grp, slot]
    S_LDG_E_64          R16, R10, 0, CTRL_WR(0, 1)          ; R16:17 = 8x u8 (bar 0)
    S_LDG_E_U16         R18, R12, 0, CTRL_WR(1, 2)          ; R18 = u16 FP16 scale (bar 1)

    ; Output ptr (R4:5) = out_f32_va + (tok_b*5120 + sb_local*256 + lane*8) * 4
    S_IMAD_I            R19, R2, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R15, 256, R19, CTRL_ALU(6)
    S_IMAD_I            R19, R3,  8,   R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R19, 4,   R4,  CTRL_ALU(6)

    ; Exact INT8 g=64 unpack -> 4x FP16x2 -> 8x FP32 (0.0 err!)
    S_MOV_I             R20, DIA_F16X2_1024,     CTRL_ALU(1)
    S_MOV_I             R21, DIA_F16X2_NEG_1152, CTRL_ALU(4)
    S_PRMT_I            R22, R18, 0x1010, RZ,    CTRL_WAIT(2, 1) ; wait scale bar 1 -> S_h2
    S_PRMT_I            R24, R16, 0x5150, R20,   CTRL_WAIT(1, 1) ; wait q8 bar 0!
    S_PRMT_I            R25, R16, 0x5352, R20,   CTRL_ALU(1)
    S_PRMT_I            R26, R17, 0x5150, R20,   CTRL_ALU(1)
    S_PRMT_I            R27, R17, 0x5352, R20,   CTRL_ALU(6)     ; INT->FP16x2 >= 6c!
    S_HADD2_R           R24, R24, R21, CTRL_ALU(1)
    S_HADD2_R           R25, R25, R21, CTRL_ALU(1)
    S_HADD2_R           R26, R26, R21, CTRL_ALU(1)
    S_HADD2_R           R27, R27, R21, CTRL_ALU(6)               ; HADD2->HMUL2 = 9c!
    S_HMUL2_R           R24, R24, R22, CTRL_ALU(1)
    S_HMUL2_R           R25, R25, R22, CTRL_ALU(1)
    S_HMUL2_R           R26, R26, R22, CTRL_ALU(1)
    S_HMUL2_R           R27, R27, R22, CTRL_ALU(9)               ; HMUL2->HADD2.F32 >= 9c!

    ; Convert 4x FP16x2 -> 8x FP32 into aligned R32..R35 & R36..R39
    S_F16_TO_F32_H0     R32, R24, CTRL_ALU(1)
    S_F16_TO_F32_H1     R33, R24, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R25, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R25, CTRL_ALU(1)
    S_F16_TO_F32_H0     R36, R26, CTRL_ALU(1)
    S_F16_TO_F32_H1     R37, R26, CTRL_ALU(1)
    S_F16_TO_F32_H0     R38, R27, CTRL_ALU(1)
    S_F16_TO_F32_H1     R39, R27, CTRL_ALU(9)                    ; HADD2.F32 -> STG >= 9c!
    S_STG_E_128         R4, 0,  R32, CTRL_RD(5, 1)
    S_STG_E_128         R4, 16, R36, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    DIA_PAD_256

; ============================================================================
; 10. k_embed_f16_batch_q38 (FP16 Token Embedding Gather, [V, 5120] F16 -> F32)
;     Drop-in cbuf0 ABI identical to k_embed_q4_k_batch_q38!
;     grid = (5, B, 1), block = 128, regs = 48, smem = 0x400.
; ============================================================================
align 256
k_embed_f16_batch_q38:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; out_f32_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; embd_va ([V, 5120] f16)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; tok_ids_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; B
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)             ; start_pos
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; call_seq
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; conv_parity
    S_MOV_C0            R18, 0x190, CTRL_ALU(6)             ; ce_call_seq

    S_LOP3_3R           R14, R0, R1, R2, LOP3_OR3, CTRL_WAIT(15, 6)
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_YLD(13)
    S_STG_E             R10, 0,  R13, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 16, R12, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 20, R16, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 24, R17, CTRL_RD(5, 1), PRED_P0
    S_STG_E             R10, 60, R18, CTRL_RD(5, 2), PRED_P0

    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E             R14, R8, 0, CTRL_WR(0, 4)           ; tok_id (bar 0)

    S_SHF_R_U32_I       R15, R0, 5, CTRL_ALU(6)             ; warp (0..3)
    S_IMAD_I            R15, R1, 4, R15, CTRL_ALU(6)        ; sb_local (0..19)
    S_IMAD_I            R19, R15, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R19, R3,  8,   R19, CTRL_ALU(6)     ; col = sb_local*256 + lane*8

    ; src = embd_va + (tok_id*5120 + col)*2
    S_IMAD_I            R20, R14, 5120, R19, CTRL_WAIT(33, 6) ; wait bar 0 + bar 5!
    S_IMAD_WIDE_U32_I   R6,  R20, 2, R6, CTRL_ALU(6)
    S_LDG_E_128         R24, R6,  0, CTRL_WR(0, 2)          ; 8x FP16 in R24..R27 (bar 0)

    ; dst = out_f32_va + (tok_b*5120 + col)*4
    S_IMAD_I            R21, R2, 5120, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R21, 4, R4, CTRL_ALU(6)

    S_F16_TO_F32_H0     R32, R24, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H1     R33, R24, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R25, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R25, CTRL_ALU(1)
    S_F16_TO_F32_H0     R36, R26, CTRL_ALU(1)
    S_F16_TO_F32_H1     R37, R26, CTRL_ALU(1)
    S_F16_TO_F32_H0     R38, R27, CTRL_ALU(1)
    S_F16_TO_F32_H1     R39, R27, CTRL_ALU(9)
    S_STG_E_128         R4, 0,  R32, CTRL_RD(5, 1)
    S_STG_E_128         R4, 16, R36, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    DIA_PAD_256

; ============================================================================
; 11. k_argmax_p1_b8_sm70 (Batched Multi-CTA Stage-1 Argmax for INT8 g=64 lm_head)
;     grid = (256, B, 1), block = 256 (8w), regs = 32, smem = 0x100.
;     Outputs {f32 val, u32 global_id} pairs into part_pair_va[(b*256 + cta_x)*8]
;     compatible directly with k_argmax_b8_reduce_sm70 (n_parts=256)!
; ============================================================================
align 256
k_argmax_p1_b8_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; blk (0..255)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; b   (0..B-1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)       ; lane (0..31)

    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; part_pair_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; logits_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)             ; vocab_off
    S_MOV_C0            R14, 0x180, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R15, R8, R9, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R8, 16, CTRL_WR(4, 2), PRED_P0 ; B = state[+16] (bar 4)

    S_ISETP_U32_R       CMP_GE, P0, R2, R14, CTRL_WAIT_YLD(31, 13) ; wait S2R + bar 4!
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; logits_row_va (R6:7) = logits_va + b * M * 4
    S_IMAD_R            R15, R2, R10, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R15, 4, R6, CTRL_ALU(1)

    ; idx (R15) = blk*256 + tid; best_val (R12) = -inf, best_idx (R13) = 0
    S_IMAD_I            R15, R1, 256, R0, CTRL_ALU(1)
    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(6)

.am8p1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R15, R10, CTRL_YLD(13)
    S_BRA               .am8p1_red, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R16, R15, 4, R6, CTRL_ALU(6)
    S_LDG_E             R18, R16, 0, CTRL_WR(0, 4)
    S_FSETP_R           CMP_GT, P1, R18, R12, CTRL_WAIT_YLD(1, 13)
    S_SEL_R             R12, R18, R12, P1, CTRL_ALU(1)
    S_SEL_R             R13, R15, R13, P1, CTRL_ALU(1)
    S_IADD3_I           R15, R15, 65536, RZ, CTRL_ALU(6)
    S_BRA               .am8p1_lp, PRED_PT, CTRL_ALU(5)

.am8p1_red:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    %assign _am_m 16
    %rep 5
        S_SHFL_BFLY     R16, R12, _am_m, CTRL_WR(0, 1)
        S_SHFL_BFLY     R17, R13, _am_m, CTRL_WR(1, 2)
        S_ISETP_U32_I   CMP_EQ, P3, RZ,  1,   CTRL_ALU(1)
        S_FSETP_R       CMP_GT, P1, R16, R12, CTRL_WAIT(3, 1)
        S_FSETP_R       CMP_EQ, P2, R16, R12, CTRL_YLD(13)
        S_ISETP_U32_R   CMP_LT, P3, R17, R13, CTRL_YLD(13), PRED_P2
        S_SEL_R         R13, R17, R13, P3, CTRL_ALU(6)
        S_SEL_R         R12, R16, R12, P1, CTRL_ALU(1)
        S_SEL_R         R13, R17, R13, P1, CTRL_ALU(6)
        %assign _am_m (_am_m >> 1)
    %endrep

    S_SHF_R_U32_I       R18, R0, 5, CTRL_ALU(6)             ; wid (0..7)
    S_SHF_R_U32_2R      R18, RZ, 29, R18, CTRL_ALU(1)       ; wid * 8
    S_ISETP_U32_I       CMP_EQ, P2, R3, 0, CTRL_YLD(12)
    S_STS_64            R18, 0, R12, CTRL_RD(5, 2), PRED_P2
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LT, P1, R3, 8, CTRL_YLD(13)
    S_SHF_R_U32_2R      R18, RZ, 29, R3, CTRL_ALU(6)
    S_MOV_I             R12, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R13, 0, CTRL_ALU(6)
    S_LDS_64            R12, R18, 0, CTRL_WR(0, 4), PRED_P1
    S_NOP               CTRL_WAIT(1, 1)

    %assign _am_m 4
    %rep 3
        S_SHFL_BFLY     R16, R12, _am_m, CTRL_WR(0, 1)
        S_SHFL_BFLY     R17, R13, _am_m, CTRL_WR(1, 2)
        S_ISETP_U32_I   CMP_EQ, P3, RZ,  1,   CTRL_ALU(1)
        S_FSETP_R       CMP_GT, P1, R16, R12, CTRL_WAIT(3, 1)
        S_FSETP_R       CMP_EQ, P2, R16, R12, CTRL_YLD(13)
        S_ISETP_U32_R   CMP_LT, P3, R17, R13, CTRL_YLD(13), PRED_P2
        S_SEL_R         R13, R17, R13, P3, CTRL_ALU(6)
        S_SEL_R         R12, R16, R12, P1, CTRL_ALU(1)
        S_SEL_R         R13, R17, R13, P1, CTRL_ALU(6)
        %assign _am_m (_am_m >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R3, 0, CTRL_YLD(13)
    S_EXIT              PRED_NP0, CTRL_ALU(4)
    S_IADD3_R           R13, R13, R11, RZ, CTRL_ALU(1)      ; global_id = vocab_off + idx
    S_IMAD_I            R15, R2, 256, R1, CTRL_ALU(6)       ; b*256 + blk
    S_IMAD_WIDE_U32_I   R4,  R15, 8, R4, CTRL_ALU(6)
    S_STG_E_64          R4, 0, R12, CTRL_RD(5, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    DIA_PAD_256
