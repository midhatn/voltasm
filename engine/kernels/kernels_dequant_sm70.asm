; ============================================================================
; kernels_dequant_sm70.asm - Hand-Assembled Volta SM70 (GV100) Raw-GGUF -> FP16
;                            Dequantization Kernels (ALL 6 Qwen3.8-27B Quants)
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; Reads UNMODIFIED raw GGUF weight blocks directly from HBM2 (zero host repack,
; zero extra weight VRAM) using Volta .EF.SYS streaming cache hints and writes
; coalesced row-major FP16[M, K] into a reusable scratch buffer for pure-FP16
; Volta HMMA.884 Tensor Core GEMMs!
;
; Common cbuf0 ABI (all 6 kernels):
;   0x160 u64 out_f16_va   [M, K] row-major FP16 (16-byte aligned)
;   0x168 u64 src_va       Raw GGUF tensor bytes in HBM2
;   0x170 u32 total_sb     Total 256-weight superblocks = M * (K / 256)
;
; Launch config:
;   grid  = ((total_sb + 3) / 4, 1, 1)
;   block = 128 (4 warps/CTA = 4 superblocks/CTA, 1 warp/superblock)
;   regs  = 48 (max GP reg <= R44)
;   shmem = 0 (Q5_K/Q4_K/Q6_K/Q8_0) or 0x100 (IQ4_XS/IQ4_NL 16-float LUT)
; ============================================================================

%define F32_MAGIC_U32       0x4b000000  ; 8388608.0f (2^23)
%define F32_NEG_MAGIC_U32   0xcb000000  ; -8388608.0f
%define F32_NEG_MAGIC_P32   0xcb000020  ; -(2^23 + 32)
%define F32_NEG_MAGIC_P128  0xcb000080  ; -(2^23 + 128)

global k_dq_q5_k_f16
global k_dq_q4_k_f16
global k_dq_q6_k_f16
global k_dq_q8_0_f16
global k_dq_iq4_xs_f16
global k_dq_iq4_nl_f16

; Helper: convert 4 FP32 regs (%1..%4) -> 2 packed FP16x2 regs (%5, %6) using XU bars 0..3
%macro DQ_PACK4_F16 6
    S_F2F_F16_F32       %1, %1, CTRL_WR(0, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(1, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(2, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(3, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(3, 1)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(12, 6)
%endmacro

; Helper: magic-float convert unsigned integer in [0..63] to exact FP32 (0 I2F!)
%macro DQ_U6_TO_F32 2
    S_LOP3_I            %1, %2, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            %1, %1, F32_NEG_MAGIC_U32, CTRL_ALU(6)
%endmacro

; Helper: magic-float convert u8 in [0..63] -> float(u - 32) (0 I2F!)
%macro DQ_U6M32_TO_F32 2
    S_LOP3_I            %1, %2, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            %1, %1, F32_NEG_MAGIC_P32, CTRL_ALU(6)
%endmacro

; Helper: magic-float convert signed s8 (in low 8 bits of %2) -> exact FP32 (0 I2F!)
%macro DQ_S8_TO_F32 2
    S_LOP3_I            %1, %2, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            %1, %1, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            %1, %1, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            %1, %1, F32_NEG_MAGIC_P128, CTRL_ALU(6)
%endmacro

; Helper: init 16-entry float32 IQ4_NL LUT in SMEM[0..63] (tid == 0)
%macro DQ_INIT_IQ4_LUT 0
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_BRA               %%lut_done, PRED_NP0, CTRL_ALU(5)
    S_MOV_I             R20, 0xc2fe0000, CTRL_ALU(1)    ; -127.0f
    S_MOV_I             R21, 0xc2d00000, CTRL_ALU(1)    ; -104.0f
    S_MOV_I             R22, 0xc2a60000, CTRL_ALU(1)    ;  -83.0f
    S_MOV_I             R23, 0xc2820000, CTRL_ALU(6)    ;  -65.0f
    S_STS_128           RZ,  0, R20, CTRL_RD(5, 2)
    S_MOV_I             R20, 0xc2440000, CTRL_WAIT(32, 1) ; -49.0f
    S_MOV_I             R21, 0xc20c0000, CTRL_ALU(1)    ;  -35.0f
    S_MOV_I             R22, 0xc1b00000, CTRL_ALU(1)    ;  -22.0f
    S_MOV_I             R23, 0xc1200000, CTRL_ALU(6)    ;  -10.0f
    S_STS_128           RZ, 16, R20, CTRL_RD(5, 2)
    S_MOV_I             R20, 0x3f800000, CTRL_WAIT(32, 1) ;  +1.0f
    S_MOV_I             R21, 0x41500000, CTRL_ALU(1)    ;  +13.0f
    S_MOV_I             R22, 0x41c80000, CTRL_ALU(1)    ;  +25.0f
    S_MOV_I             R23, 0x42180000, CTRL_ALU(6)    ;  +38.0f
    S_STS_128           RZ, 32, R20, CTRL_RD(5, 2)
    S_MOV_I             R20, 0x42540000, CTRL_WAIT(32, 1) ;  +53.0f
    S_MOV_I             R21, 0x428a0000, CTRL_ALU(1)    ;  +69.0f
    S_MOV_I             R22, 0x42b20000, CTRL_ALU(1)    ;  +89.0f
    S_MOV_I             R23, 0x42e20000, CTRL_ALU(6)    ; +113.0f
    S_STS_128           RZ, 48, R20, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
%%lut_done:
    S_BAR_SYNC          CTRL_ALU(6)
%endmacro

; ============================================================================
; SHARED MACRO: Q4_K / Q5_K Dequantizer (is_q5k: 0=Q4_K 144B, 1=Q5_K 176B)
;   1 warp = 1 superblock (256 weights):
;     chunk64 = lane >> 3 (0..3), j4 = (lane & 7) * 4 (0..28)
;     sub_lo = chunk64*2, sub_hi = chunk64*2 + 1
;     Writes 2x STG.E.64 (100% 64B-sector coalesced across 8 lanes!).
; ============================================================================
%macro DEFINE_DQ_Q45K_F16 3
    ; args: name, blk_bytes (144 or 176), is_q5k (0 or 1)
align 256
%1:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)              ; total_sb

    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(7, 6)          ; warp_id (0..3)
    S_IMAD_I            R9, R1, 4, R3, CTRL_ALU(6)          ; sb = cta*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; blk_ptr (R6:R7) = src_va + sb * blk_bytes
    S_IMAD_WIDE_U32_I   R6, R9, %2, R6, CTRL_ALU(6)

    ; Load header: d_dmin (R10), s0 (R11), s1 (R12), s2 (R13) via .EF.SYS
    S_LDG_E_EF          R10, R6,  0, CTRL_WR(0, 1)          ; d (lo16) | dmin (hi16)
    S_LDG_E_EF          R11, R6,  4, CTRL_WR(0, 1)          ; scales[0..3]
    S_LDG_E_EF          R12, R6,  8, CTRL_WR(0, 1)          ; scales[4..7]
    S_LDG_E_EF          R13, R6, 12, CTRL_WR(0, 2)          ; scales[8..11]

    ; chunk64 (R14) = lane >> 3 (0..3), j4 (R15) = (lane & 7) * 4
    S_SHF_R_U32_I       R14, R2, 3, CTRL_ALU(1)
    S_LOP3_I            R15, R2, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R15, R15, 2, CTRL_ALU(6)

    ; Load qs4 (R16) from blk + (16 or 48) + chunk64*32 + j4
    S_IMAD_I            R18, R14, 32, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R18, 1, R6, CTRL_ALU(6)
%if %3 == 1
    S_LDG_E_EF          R16, R20, 48, CTRL_WR(1, 1)         ; qs4 (Q5_K @ +48)
    S_IMAD_WIDE_U32_I   R22, R15, 1, R6, CTRL_ALU(6)
    S_LDG_E_EF          R17, R22, 16, CTRL_WR(1, 2)         ; qh4 (Q5_K @ +16 + j4)
%else
    S_LDG_E_EF          R16, R20, 16, CTRL_WR(1, 2)         ; qs4 (Q4_K @ +16)
%endif

    ; Output base pointer (R4:R5) = out_f16_va + (sb*256 + chunk64*64 + j4)*2
    S_SHL_I             R19, R9, 8, CTRL_ALU(6)             ; sb * 256
    S_IMAD_I            R19, R14, 64, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R15, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 2, R4, CTRL_ALU(2)         ; &out[sub_lo, j4]; sub_hi is +64B!

    ; Unpack d (R24) and dmin (R25) from R10 (wait bar 0)
    S_F16_TO_F32_H0     R24, R10, CTRL_WAIT(1, 1)           ; d
    S_F16_TO_F32_H1     R25, R10, CTRL_ALU(4)               ; dmin

    ; Branchless scale/min unpack for (sub_lo, sub_hi) from R11(s0), R12(s1), R13(s2)
    S_LOP3_I            R26, R14, 1, LOP3_AND, CTRL_ALU(6)  ; c1 = chunk64 & 1
    S_ISETP_U32_I       CMP_EQ, P3, R26, 0, CTRL_ALU(1)     ; P3 = (c1 == 0)
    S_ISETP_U32_I       CMP_GE, P2, R14, 2, CTRL_YLD(13)    ; P2 = (chunk64 >= 2)

    S_SHF_R_U32_I       R27, R11, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R12, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R13, 16, CTRL_ALU(6)
    S_SEL_R             R11, R11, R27, P3, CTRL_ALU(1)      ; w0
    S_SEL_R             R12, R12, R28, P3, CTRL_ALU(1)      ; w1
    S_SEL_R             R13, R13, R29, P3, CTRL_ALU(6)      ; w2

    ; Case chunk64 < 2 (!P2) -> R26=sc_lo, R27=m_lo, R28=sc_hi, R29=m_hi
    S_LOP3_I            R26, R11, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R12, 63, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R11, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R29, R12, 8, CTRL_ALU(6)
    S_LOP3_I            R28, R28, 63, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R29, R29, 63, LOP3_AND, CTRL_ALU(1)

    ; Case chunk64 >= 2 (P2) -> R30=sc_lo, R31=m_lo, R32=sc_hi, R33=m_hi
    S_LOP3_I            R30, R13, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R11, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R13, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R12, 2, CTRL_ALU(6)
    S_LOP3_I            R34, R34, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R34, LOP3_OR, CTRL_ALU(1) ; sc_lo (P2)
    S_LOP3_R            R31, R31, R35, LOP3_OR, CTRL_ALU(1) ; m_lo (P2)

    S_SHF_R_U32_I       R32, R13, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R11, 10, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R13, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R12, 10, CTRL_ALU(6)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R32, R32, R34, LOP3_OR, CTRL_ALU(1) ; sc_hi (P2)
    S_LOP3_R            R33, R33, R35, LOP3_OR, CTRL_ALU(6) ; m_hi (P2)

    S_SEL_R             R26, R30, R26, P2, CTRL_ALU(1)      ; final sc_lo
    S_SEL_R             R27, R31, R27, P2, CTRL_ALU(1)      ; final m_lo
    S_SEL_R             R28, R32, R28, P2, CTRL_ALU(1)      ; final sc_hi
    S_SEL_R             R29, R33, R29, P2, CTRL_ALU(6)      ; final m_hi

    ; Convert sc_lo, m_lo, sc_hi, m_hi -> d*sc, -dmin*m (magic float, 0 I2F!)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R28, R28, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R29, R29, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R28, R28, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R29, R29, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FMUL_R            R26, R26, R24, CTRL_ALU(1)          ; scale_lo = d * sc_lo
    S_FMUL_R            R27, R27, R25, CTRL_ALU(1)          ; min_lo   = dmin * m_lo
    S_FMUL_R            R28, R28, R24, CTRL_ALU(1)          ; scale_hi = d * sc_hi
    S_FMUL_R            R29, R29, R25, CTRL_ALU(6)          ; min_hi   = dmin * m_hi
    S_FSUB_R            R27, RZ, R27, CTRL_ALU(1)           ; -min_lo
    S_FSUB_R            R29, RZ, R29, CTRL_ALU(6)           ; -min_hi

    ; Wait bar 1 (R16 = qs4, R17 = qh4 for Q5_K)
%if %3 == 1
    ; Shift qh4 right by sub_lo = chunk64 * 2 (branchless SEL using P3=(c1==0), P2=(chunk64>=2))
    S_SHF_R_U32_I       R18, R17, 2, CTRL_WAIT(2, 6)
    S_SEL_R             R17, R17, R18, P3, CTRL_ALU(6)      ; shifted by (c1 ? 2 : 0)
    S_SHF_R_U32_I       R18, R17, 4, CTRL_ALU(6)
    S_SEL_R             R17, R18, R17, P2, CTRL_ALU(6)      ; qh_s = qh4 >> sub_lo!

    ; --- 4 weights of sub_lo (low nibbles + qh bit 0) -> R30..R33 ---
    S_LOP3_I            R30, R16, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R16, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R16, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R16, 24, CTRL_ALU(1)
    S_SHL_I             R34, R17, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R17, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R17, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R17, 20, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 16, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R34, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R31, R31, R35, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R32, R32, R36, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R33, R33, R37, LOP3_OR, CTRL_ALU(6)
%else
    ; --- 4 weights of sub_lo (Q4_K low nibbles only) -> R30..R33 ---
    S_LOP3_I            R30, R16, 15, LOP3_AND, CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R31, R16, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R16, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R16, 24, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(6)
%endif
    S_LOP3_I            R30, R30, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R31, R31, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FFMA_R            R30, R30, R26, R27, CTRL_ALU(1)
    S_FFMA_R            R31, R31, R26, R27, CTRL_ALU(1)
    S_FFMA_R            R32, R32, R26, R27, CTRL_ALU(1)
    S_FFMA_R            R33, R33, R26, R27, CTRL_ALU(6)
    DQ_PACK4_F16        R30, R31, R32, R33, R38, R39
    S_STG_E_64          R4, 0, R38, CTRL_RD(5, 1)

    ; --- 4 weights of sub_hi (high nibbles + qh bit 1) -> R30..R33 ---
    S_SHF_R_U32_I       R30, R16, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R16, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R16, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R16, 28, CTRL_ALU(6)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(1)
%if %3 == 1
    S_SHL_I             R34, R17, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R17, 5, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R17, 13, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R17, 21, CTRL_ALU(6)
    S_LOP3_I            R34, R34, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 16, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R34, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R31, R31, R35, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R32, R32, R36, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R33, R33, R37, LOP3_OR, CTRL_ALU(6)
%else
    S_NOP               CTRL_ALU(5)
%endif
    S_LOP3_I            R30, R30, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R31, R31, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_U32, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_U32, CTRL_ALU(6)
    S_FFMA_R            R30, R30, R28, R29, CTRL_ALU(1)
    S_FFMA_R            R31, R31, R28, R29, CTRL_ALU(1)
    S_FFMA_R            R32, R32, R28, R29, CTRL_ALU(1)
    S_FFMA_R            R33, R33, R28, R29, CTRL_ALU(6)
    DQ_PACK4_F16        R30, R31, R32, R33, R40, R41
    S_STG_E_64          R4, 64, R40, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
%endmacro

DEFINE_DQ_Q45K_F16 k_dq_q5_k_f16, 176, 1
DEFINE_DQ_Q45K_F16 k_dq_q4_k_f16, 144, 0

; ============================================================================
; KERNEL 3: k_dq_q6_k_f16 (raw 210B Q6_K -> FP16[M, K])
;   1 warp = 1 superblock (256 weights):
;     h = lane >> 4 (0..1 -> 128-weight half)
;     j2 = (lane & 15) * 2 (0, 2, ..., 30)
;     is = j2 >> 4 (0..1) -> both elements of the pair share exact same scale!
;     Writes 4x STG.E (each 4B = 2 FP16 -> 16 lanes * 4B = 64B coalesced!).
; ============================================================================
align 256
k_dq_q6_k_f16:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)              ; total_sb

    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(7, 6)
    S_IMAD_I            R9, R1, 4, R3, CTRL_ALU(6)          ; sb
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; blk_ptr (R6:R7) = src_va + sb * 210 (2-byte aligned!)
    S_IMAD_WIDE_U32_I   R6, R9, 210, R6, CTRL_ALU(6)
    S_LDG_E_U16_EF      R10, R6, 208, CTRL_WR(0, 1)         ; d_f16

    ; h (R11) = lane >> 4 (0..1), j2 (R12) = (lane & 15)*2 (0..30), is (R13) = j2 >> 4 (0..1)
    S_SHF_R_U32_I       R11, R2, 4, CTRL_ALU(1)
    S_LOP3_I            R12, R2, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 1, CTRL_ALU(6)
    S_SHF_R_U32_I       R13, R12, 4, CTRL_ALU(1)

    ; Load ql0 = u16[blk + h*64 + j2], ql1 = u16[blk + h*64 + 32 + j2], qh0 = u16[blk + 128 + h*32 + j2]
    S_IMAD_I            R14, R11, 64, R12, CTRL_ALU(1)
    S_IMAD_I            R15, R11, 32, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R14, 1, R6, CTRL_ALU(1)        ; ql0_ptr
    S_IMAD_WIDE_U32_I   R18, R15, 1, R6, CTRL_ALU(6)        ; qh_base (add +128)
    S_LDG_E_U16_EF      R20, R16, 0,   CTRL_WR(1, 1)        ; ql0 (2B)
    S_LDG_E_U16_EF      R21, R16, 32,  CTRL_WR(1, 1)        ; ql1 (2B)
    S_LDG_E_U16_EF      R22, R18, 128, CTRL_WR(1, 1)        ; qh0 (2B)

    ; Load 4 signed scales sc[h*8 + is + {0,2,4,6}] from blk + 192
    S_IMAD_I            R14, R11, 8, R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R14, 1, R6, CTRL_ALU(6)
    S_LDG_E_S8_EF       R24, R28, 192, CTRL_WR(2, 1)        ; sc0
    S_LDG_E_S8_EF       R25, R28, 194, CTRL_WR(2, 1)        ; sc2
    S_LDG_E_S8_EF       R26, R28, 196, CTRL_WR(2, 1)        ; sc4
    S_LDG_E_S8_EF       R27, R28, 198, CTRL_WR(2, 2)        ; sc6

    ; Output base (R4:R5) = out_f16_va + (sb*256 + h*128 + j2)*2 (use dead R15, NOT R19 = hi32(R18:R19)!)
    S_SHL_I             R15, R9, 8, CTRL_ALU(6)
    S_IMAD_I            R15, R11, 128, R15, CTRL_ALU(6)
    S_IADD3_R           R15, R15, R12, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R15, 2, R4, CTRL_ALU(2)         ; +0, +64, +128, +192 bytes!

    ; d (R10) and d*sc[0,2,4,6] -> R24..R27
    S_F16_TO_F32_H0     R10, R10, CTRL_WAIT(5, 4)           ; wait bar 0 + bar 2
    S_LOP3_I            R24, R24, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0xff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0xff, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R10, CTRL_ALU(1)          ; d * sc0
    S_FMUL_R            R25, R25, R10, CTRL_ALU(1)          ; d * sc2
    S_FMUL_R            R26, R26, R10, CTRL_ALU(1)          ; d * sc4
    S_FMUL_R            R27, R27, R10, CTRL_ALU(6)          ; d * sc6

    ; Wait bar 1 (R20=ql0, R21=ql1, R22=qh0). Extract 4 pairs (q1, q2, q3, q4):
    ; Pair 1 (+0B): (ql0 & 0xF) | ((qh0 & 3) << 4) for bytes 0 & 1
    S_LOP3_I            R30, R20, 15, LOP3_AND, CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R31, R20, 8, CTRL_ALU(1)
    S_SHL_I             R34, R22, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R22, 4, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R34, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R31, R31, R35, LOP3_OR, CTRL_ALU(1)

    ; Pair 2 (+64B): (ql1 & 0xF) | (((qh0 >> 2) & 3) << 4)
    S_LOP3_I            R32, R21, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R21, 8, CTRL_ALU(1)
    S_SHL_I             R36, R22, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R22, 6, CTRL_ALU(6)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R32, R32, R36, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R33, R33, R37, LOP3_OR, CTRL_ALU(6)

    S_LOP3_I            R30, R30, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R31, R31, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            R30, R30, R24, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R24, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R25, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R25, CTRL_ALU(6)
    DQ_PACK4_F16        R30, R31, R32, R33, R38, R39
    S_STG_E             R4,  0, R38, CTRL_RD(5, 1)
    S_STG_E             R4, 64, R39, CTRL_RD(5, 1)

    ; Pair 3 (+128B): (ql0 >> 4) | (((qh0 >> 4) & 3) << 4)
    S_SHF_R_U32_I       R30, R20, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R20, 12, CTRL_ALU(1)
    S_LOP3_I            R34, R22, 48, LOP3_AND, CTRL_ALU(1) ; (qh0 >> 4 & 3) << 4 == qh0 & 48!
    S_SHF_R_U32_I       R35, R22, 8, CTRL_ALU(6)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, R35, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R30, R30, R34, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R31, R31, R35, LOP3_OR, CTRL_ALU(1)

    ; Pair 4 (+192B): (ql1 >> 4) | (((qh0 >> 6) & 3) << 4)
    S_SHF_R_U32_I       R32, R21, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R21, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R22, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R22, 10, CTRL_ALU(6)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 48, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R32, R32, R36, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R33, R33, R37, LOP3_OR, CTRL_ALU(6)

    S_LOP3_I            R30, R30, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R31, R31, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_P32, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_P32, CTRL_ALU(6)
    S_FMUL_R            R30, R30, R26, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R26, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R27, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R27, CTRL_ALU(6)
    DQ_PACK4_F16        R30, R31, R32, R33, R40, R41
    S_STG_E             R4, 128, R40, CTRL_RD(5, 1)
    S_STG_E             R4, 192, R41, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 4: k_dq_q8_0_f16 (raw 34B Q8_0 -> FP16[M, K])
;   1 warp = 8 Q8_0 blocks (256 weights):
;     sub = lane >> 2 (0..7), j8 = (lane & 3) * 8 (0, 8, 16, 24)
;     Uses 4x LDG.E.U16 (safe for 2B-aligned 34B blocks!) -> STG.E.128!
; ============================================================================
align 256
k_dq_q8_0_f16:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)

    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(7, 6)
    S_IMAD_I            R9, R1, 4, R3, CTRL_ALU(6)          ; sb
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R10, R2, 2, CTRL_ALU(1)             ; sub (0..7)
    S_LOP3_I            R11, R2, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R11, R11, 3, CTRL_ALU(1)            ; j8 (0,8,16,24)
    S_IMAD_I            R12, R9, 8, R10, CTRL_ALU(6)        ; blk_idx = sb*8 + sub
    S_IMAD_WIDE_U32_I   R6, R12, 34, R6, CTRL_ALU(6)        ; &blk
    S_LDG_E_U16_EF      R14, R6, 0, CTRL_WR(0, 1)           ; d_f16
    S_IMAD_WIDE_U32_I   R16, R11, 1, R6, CTRL_ALU(6)        ; &blk + j8
    S_LDG_E_U16_EF      R20, R16, 2, CTRL_WR(1, 1)          ; q0,q1
    S_LDG_E_U16_EF      R21, R16, 4, CTRL_WR(1, 1)          ; q2,q3
    S_LDG_E_U16_EF      R22, R16, 6, CTRL_WR(1, 1)          ; q4,q5
    S_LDG_E_U16_EF      R23, R16, 8, CTRL_WR(1, 2)          ; q6,q7

    ; Output ptr (R4:R5) = out_f16_va + (blk_idx*32 + j8)*2 (16B aligned!)
    S_IMAD_I            R19, R12, 32, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 2, R4, CTRL_ALU(2)

    S_F16_TO_F32_H0     R14, R14, CTRL_WAIT(1, 4)           ; d_f32

    ; First 4 weights (q0..q3 from R20, R21) -> R36, R37
    S_LOP3_I            R24, R20, 0xff, LOP3_AND, CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R25, R20, 8, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R21, 8, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R14, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R14, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R14, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R14, CTRL_ALU(6)
    DQ_PACK4_F16        R24, R25, R26, R27, R36, R37

    ; Next 4 weights (q4..q7 from R22, R23) -> R38, R39
    S_LOP3_I            R24, R22, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R22, 8, CTRL_ALU(1)
    S_LOP3_I            R26, R23, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R23, 8, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R14, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R14, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R14, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R14, CTRL_ALU(6)
    DQ_PACK4_F16        R24, R25, R26, R27, R38, R39

    S_STG_E_128         R4, 0, R36, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 5: k_dq_iq4_xs_f16 (raw 136B IQ4_XS -> FP16[M, K], shmem=0x100)
;   1 warp = 1 superblock (256 weights = 8 sub-blocks of 32):
;     sub = lane >> 2 (0..7), j4 = (lane & 3) * 4 (0, 4, 8, 12)
;     Low nibbles -> sub*32 + j4; high nibbles -> sub*32 + 16 + j4
;     dl = d * (ls - 32), LUT lookup from SMEM[0..63] (already float32!)
; ============================================================================
align 256
k_dq_iq4_xs_f16:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)

    S_NOP               CTRL_WAIT(7, 1)
    DQ_INIT_IQ4_LUT

    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R9, R1, 4, R3, CTRL_ALU(6)          ; sb
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R6, R9, 136, R6, CTRL_ALU(6)        ; &blk (8B aligned!)
    S_LDG_E_EF          R10, R6, 0, CTRL_WR(0, 1)           ; d_f16 (lo16) | scales_h (hi16)
    S_LDG_E_EF          R11, R6, 4, CTRL_WR(0, 1)           ; scales_l[0..3]

    S_SHF_R_U32_I       R12, R2, 2, CTRL_ALU(1)             ; sub (0..7)
    S_LOP3_I            R13, R2, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R13, 2, CTRL_ALU(6)            ; j4 (0,4,8,12)
    S_IMAD_I            R14, R12, 16, R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R14, 1, R6, CTRL_ALU(6)
    S_LDG_E_EF          R15, R16, 8, CTRL_WR(1, 2)          ; qs4 (4B aligned!)

    ; Output base (R4:R5) = out_f16_va + (sb*256 + sub*32 + j4)*2
    S_SHL_I             R19, R9, 8, CTRL_ALU(6)
    S_IMAD_I            R19, R12, 32, R19, CTRL_ALU(6)
    S_IADD3_R           R19, R19, R13, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 2, R4, CTRL_ALU(2)         ; lo @ +0, hi @ +32 bytes!

    ; Unpack d (R20) and ls = ((scales_l >> (4*sub)) & 15) | (((scales_h >> (2*sub)) & 3) << 4)
    ; Branchless shift by sub (0..7) using 3 predicates on bits 0,1,2 of sub!
    S_F16_TO_F32_H0     R20, R10, CTRL_WAIT(1, 1)           ; d_f32
    S_SHF_R_U32_I       R21, R10, 16, CTRL_ALU(1)           ; scales_h (16b)
    S_LOP3_I            R22, R12, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R12, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R24, R12, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R22, 0, CTRL_ALU(1)     ; sub & 1
    S_ISETP_U32_I       CMP_NE, P2, R23, 0, CTRL_ALU(1)     ; sub & 2
    S_ISETP_U32_I       CMP_NE, P3, R24, 0, CTRL_YLD(13)    ; sub & 4

    ; Shift scales_l (R11) by 4*sub and scales_h (R21) by 2*sub
    S_SHF_R_U32_I       R25, R11, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R21, 2, CTRL_ALU(6)
    S_SEL_R             R11, R25, R11, P1, CTRL_ALU(1)
    S_SEL_R             R21, R26, R21, P1, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R11, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R21, 4, CTRL_ALU(6)
    S_SEL_R             R11, R25, R11, P2, CTRL_ALU(1)
    S_SEL_R             R21, R26, R21, P2, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R11, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R21, 8, CTRL_ALU(6)
    S_SEL_R             R11, R25, R11, P3, CTRL_ALU(1)
    S_SEL_R             R21, R26, R21, P3, CTRL_ALU(6)

    S_LOP3_I            R11, R11, 15, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R21, R21, 4, CTRL_ALU(6)
    S_LOP3_I            R21, R21, 48, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R11, R11, R21, LOP3_OR, CTRL_ALU(6) ; ls (0..63)
    DQ_U6M32_TO_F32     R11, R11                            ; float(ls - 32)
    S_FMUL_R            R20, R20, R11, CTRL_ALU(6)          ; dl = d * (ls - 32)

    ; Lookup 4 low nibbles via SMEM[nib * 4] -> R30..R33
    S_LOP3_I            R30, R15, 15, LOP3_AND, CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R31, R15, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R15, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R15, 24, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R30, R30, 2, CTRL_ALU(1)
    S_SHL_I             R31, R31, 2, CTRL_ALU(1)
    S_SHL_I             R32, R32, 2, CTRL_ALU(1)
    S_SHL_I             R33, R33, 2, CTRL_ALU(6)
    S_LDS               R30, R30, 0, CTRL_WR(0, 1)
    S_LDS               R31, R31, 0, CTRL_WR(0, 1)
    S_LDS               R32, R32, 0, CTRL_WR(0, 1)
    S_LDS               R33, R33, 0, CTRL_WR(0, 4)
    S_FMUL_R            R30, R30, R20, CTRL_WAIT(1, 1)
    S_FMUL_R            R31, R31, R20, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R20, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R20, CTRL_ALU(6)
    DQ_PACK4_F16        R30, R31, R32, R33, R38, R39
    S_STG_E_64          R4, 0, R38, CTRL_RD(5, 1)

    ; Lookup 4 high nibbles via SMEM[nib * 4] -> R30..R33
    S_SHF_R_U32_I       R30, R15, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R15, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R15, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R15, 28, CTRL_ALU(6)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R30, R30, 2, CTRL_ALU(1)
    S_SHL_I             R31, R31, 2, CTRL_ALU(1)
    S_SHL_I             R32, R32, 2, CTRL_ALU(1)
    S_SHL_I             R33, R33, 2, CTRL_ALU(6)
    S_LDS               R30, R30, 0, CTRL_WR(0, 1)
    S_LDS               R31, R31, 0, CTRL_WR(0, 1)
    S_LDS               R32, R32, 0, CTRL_WR(0, 1)
    S_LDS               R33, R33, 0, CTRL_WR(0, 4)
    S_FMUL_R            R30, R30, R20, CTRL_WAIT(1, 1)
    S_FMUL_R            R31, R31, R20, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R20, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R20, CTRL_ALU(6)
    DQ_PACK4_F16        R30, R31, R32, R33, R40, R41
    S_STG_E_64          R4, 32, R40, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; KERNEL 6: k_dq_iq4_nl_f16 (raw 18B IQ4_NL -> FP16[M, K], shmem=0x100)
;   1 warp = 8 IQ4_NL blocks (256 weights):
;     sub = lane >> 2 (0..7), j4 = (lane & 3) * 4 (0, 4, 8, 12)
;     Uses LDG.E.U16 (2B-aligned 18B blocks!) + SMEM float32 LUT -> 2x STG.E.64
; ============================================================================
align 256
k_dq_iq4_nl_f16:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(6)

    S_NOP               CTRL_WAIT(7, 1)
    DQ_INIT_IQ4_LUT

    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)
    S_IMAD_I            R9, R1, 4, R3, CTRL_ALU(6)          ; sb
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHF_R_U32_I       R12, R2, 2, CTRL_ALU(1)             ; sub (0..7)
    S_LOP3_I            R13, R2, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R13, 2, CTRL_ALU(1)            ; j4 (0,4,8,12)
    S_IMAD_I            R14, R9, 8, R12, CTRL_ALU(6)        ; blk_idx = sb*8 + sub
    S_IMAD_WIDE_U32_I   R6, R14, 18, R6, CTRL_ALU(6)        ; &blk (2B aligned!)
    S_LDG_E_U16_EF      R20, R6, 0, CTRL_WR(0, 1)           ; d_f16
    S_IMAD_WIDE_U32_I   R16, R13, 1, R6, CTRL_ALU(6)        ; &blk + j4
    S_LDG_E_U16_EF      R15, R16, 2, CTRL_WR(1, 1)          ; qs[j4..j4+1]
    S_LDG_E_U16_EF      R18, R16, 4, CTRL_WR(1, 2)          ; qs[j4+2..j4+3]

    ; Output base (R4:R5) = out_f16_va + (blk_idx*32 + j4)*2
    S_IMAD_I            R19, R14, 32, R13, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 2, R4, CTRL_ALU(2)         ; lo @ +0, hi @ +32 bytes!

    S_F16_TO_F32_H0     R20, R20, CTRL_WAIT(1, 4)           ; d_f32
    S_PRMT_I            R15, R15, 0x5410, R18, CTRL_WAIT(2, 6) ; pack 4 bytes into R15!

    ; Lookup 4 low nibbles
    S_LOP3_I            R30, R15, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R15, 8, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R15, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R15, 24, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R30, R30, 2, CTRL_ALU(1)
    S_SHL_I             R31, R31, 2, CTRL_ALU(1)
    S_SHL_I             R32, R32, 2, CTRL_ALU(1)
    S_SHL_I             R33, R33, 2, CTRL_ALU(6)
    S_LDS               R30, R30, 0, CTRL_WR(0, 1)
    S_LDS               R31, R31, 0, CTRL_WR(0, 1)
    S_LDS               R32, R32, 0, CTRL_WR(0, 1)
    S_LDS               R33, R33, 0, CTRL_WR(0, 4)
    S_FMUL_R            R30, R30, R20, CTRL_WAIT(1, 1)
    S_FMUL_R            R31, R31, R20, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R20, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R20, CTRL_ALU(6)
    DQ_PACK4_F16        R30, R31, R32, R33, R38, R39
    S_STG_E_64          R4, 0, R38, CTRL_RD(5, 1)

    ; Lookup 4 high nibbles
    S_SHF_R_U32_I       R30, R15, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R31, R15, 12, CTRL_ALU(1)
    S_SHF_R_U32_I       R32, R15, 20, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R15, 28, CTRL_ALU(6)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R32, 15, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R30, R30, 2, CTRL_ALU(1)
    S_SHL_I             R31, R31, 2, CTRL_ALU(1)
    S_SHL_I             R32, R32, 2, CTRL_ALU(1)
    S_SHL_I             R33, R33, 2, CTRL_ALU(6)
    S_LDS               R30, R30, 0, CTRL_WR(0, 1)
    S_LDS               R31, R31, 0, CTRL_WR(0, 1)
    S_LDS               R32, R32, 0, CTRL_WR(0, 1)
    S_LDS               R33, R33, 0, CTRL_WR(0, 4)
    S_FMUL_R            R30, R30, R20, CTRL_WAIT(1, 1)
    S_FMUL_R            R31, R31, R20, CTRL_ALU(1)
    S_FMUL_R            R32, R32, R20, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R20, CTRL_ALU(6)
    DQ_PACK4_F16        R30, R31, R32, R33, R40, R41
    S_STG_E_64          R4, 32, R40, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
