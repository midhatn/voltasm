; ============================================================================
; sass_sm70.inc - Complete Pure NASM Macro-Assembler for NVIDIA Volta SM70
;                 (GV100: Tesla V100-SXM2 / V100-PCIe) Native SASS Machine Code
;
; Zero nvcc. Zero ptxas. Zero CUDA runtime.
; Every 128-bit Volta SM70 SASS instruction (dq lo, hi) is encoded directly
; by NASM macros and verified 1:1 against CUDA 12.9.2 nvdisasm -b SM70.
;
; Key SM70 deltas vs SM86 (Ampere):
;   - LDG.E.* uses opcode 0x0381 (no URZ field) and hi scope 0x001eeX00 (.SYS)
;   - STG.E.* uses opcode 0x0386 (no URZ field) and hi scope 0x0010eX00 (.SYS)
;   - I2F uses opcode 0x0306 (variable-latency XU pipe on SM70 -> set wr_bar!)
;   - F2F.F16.F32 uses opcode 0x0304 (variable-latency XU pipe -> set wr_bar!)
;   - No IMNMX on SM70 -> use ISETP + SEL helper macros
;   - No IMMA / LDSM on SM70 -> Tensor Cores use HMMA.884.F32.F32.STEP0..3 (0x0236)
; ============================================================================
%ifndef SASS_SM70_INC
%define SASS_SM70_INC

; --- Register aliases ---
%assign _r 0
%rep 128
    %xdefine R%[_r] _r
    %assign _r _r+1
%endrep
%define RZ   255

; --- Predicate guard values (lo[15:12]) ---
%define PRED_P0   0
%define PRED_P1   1
%define PRED_P2   2
%define PRED_P3   3
%define PRED_P4   4
%define PRED_P5   5
%define PRED_P6   6
%define PRED_PT   7
%define PRED_NP0  8
%define PRED_NP1  9
%define PRED_NP2  10
%define PRED_NP3  11
%define PRED_NP4  12
%define PRED_NP5  13
%define PRED_NP6  14

; --- Predicate register indices ---
%define P0   0
%define P1   1
%define P2   2
%define P3   3
%define P4   4
%define P5   5
%define P6   6
%define PT   7

; --- Comparison codes for ISETP / FSETP ---
%define CMP_LT  1
%define CMP_EQ  2
%define CMP_LE  3
%define CMP_GT  4
%define CMP_NE  5
%define CMP_GE  6

; --- Special registers for S2R ---
%define SR_LANEID   0x00
%define SR_TID_X    0x21
%define SR_TID_Y    0x22
%define SR_TID_Z    0x23
%define SR_CTAID_X  0x25
%define SR_CTAID_Y  0x26
%define SR_CTAID_Z  0x27

; --- LOP3 truth table constants ---
%define LOP3_AND        0xc0
%define LOP3_OR         0xfc
%define LOP3_XOR        0x3c
%define LOP3_AB_OR_C    0xea    ; (A & B) | C
%define LOP3_A_OR_BC    0xf8    ; A | (B & C)
%define LOP3_AND_NOT_B  0x30    ; A & ~B

; --- MUFU subop codes (hi[13:10]) ---
%define MUFU_COS    0
%define MUFU_SIN    1
%define MUFU_EX2    2
%define MUFU_LG2    3
%define MUFU_RCP    4
%define MUFU_RSQ    5

; --- Scoreboard control word (hi[63:41]) ---
%define SASS_CTRL(st, yld, wr, rd, wt) ((((st) & 15) << 41) | (((yld) & 1) << 45) | (((wr) & 7) << 46) | (((rd) & 7) << 49) | (((wt) & 63) << 52))

%define CTRL_ALU(st)                  SASS_CTRL(st, 1, 7, 7, 0)
%define CTRL_YLD(st)                  SASS_CTRL(st, 0, 7, 7, 0)
%define CTRL_WAIT(wt, st)             SASS_CTRL(st, 1, 7, 7, wt)
%define CTRL_WAIT_YLD(wt, st)         SASS_CTRL(st, 0, 7, 7, wt)
%define CTRL_WR(bar, st)              SASS_CTRL(st, 1, bar, 7, 0)
%define CTRL_WR_WAIT(bar, wt, st)     SASS_CTRL(st, 1, bar, 7, wt)
%define CTRL_RD(bar, st)              SASS_CTRL(st, 1, 7, bar, 0)
%define CTRL_RD_WAIT(bar, wt, st)     SASS_CTRL(st, 1, 7, bar, wt)
%define CTRL_WR_RD_WAIT(w, r, wt, st) SASS_CTRL(st, 1, w, r, wt)
%define CTRL_REUSE_A                  (1 << 58)
%define CTRL_REUSE_B                  (1 << 59)
%define CTRL_REUSE_AB                 (3 << 58)

; Constant bank 0 offset encoding: byte_off (4-byte aligned) -> lo[53:40]
%define CBUF0_ENC(off) ((((off) >> 2) & 0x3fff) << 40)

; ============================================================================
; 1. Control Flow, Barriers & System Registers (identical to SM86)
; ============================================================================

%macro S_NOP 0-1 CTRL_ALU(1)
    dq (0x7918)
    dq (%1)
%endmacro

%macro S_EXIT 0-2 PRED_PT, CTRL_ALU(5)
    dq (0x094d | (((%1) & 15) << 12))
    dq (0x0000000003800000 | (%2))
%endmacro

%macro S_END_KERNEL 0
    dq 0xfffffff000007947
    dq 0x000fc0000383ffff
    %rep 8
        S_NOP CTRL_YLD(0)
    %endrep
%endmacro

%macro S_BRA 1-3 PRED_PT, CTRL_ALU(5)
    dq (0x0947 | (((%2) & 15) << 12) | ((((%1) - ($ + 16)) & 0xffffffff) << 32))
    dq (0x0000000003800000 | ((((%1) - ($ + 8)) >> 32) & 0x3ffff) | (%3))
%endmacro

%macro S_BAR_SYNC 0-1 CTRL_ALU(6)
    dq 0x0000000000007b1d
    dq (%1)
%endmacro

%macro S_S2R 3-4 PRED_PT
    dq (0x0919 | (((%4) & 15) << 12) | (((%1) & 255) << 16))
    dq ((((%2) & 255) << 8) | (%3))
%endmacro

; ============================================================================
; 2. Data Movement & Constant Bank 0 Loads
; ============================================================================

%macro S_MOV_C0 3-4 PRED_PT
    dq (0x0624 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | CBUF0_ENC(%2))
    dq (0x00000000078e00ff | (%3))
%endmacro

%macro S_MOV_I 3-4 PRED_PT
    dq (0x0424 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | (((%2) & 0xffffffff) << 32))
    dq (0x00000000078e00ff | (%3))
%endmacro

%macro S_MOV_R 3-4 PRED_PT
    dq (0x0210 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (255 << 32))
    dq (0x0000000007ffe0ff | (%3))
%endmacro

%macro S_SEL_R 5-6 PRED_PT
    dq (0x0207 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq ((((%4) & 7) << 23) | (%5))
%endmacro

; SEL with immediate Rb: Rd = Psrc ? Ra : imm32 (verified SM70: 0x0807)
%macro S_SEL_I 5-6 PRED_PT
    dq (0x0807 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq ((((%4) & 7) << 23) | (%5))
%endmacro

; ============================================================================
; 3. Integer ALU, Bitwise, Shifts, Byte Permute, DP4A, Vote, Popc
; ============================================================================

%macro S_IADD3_R 5-6 PRED_PT
    dq (0x0210 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000007ffe000 | ((%4) & 255) | (%5))
%endmacro

%macro S_IADD3_I 5-6 PRED_PT
    dq (0x0810 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000007ffe000 | ((%4) & 255) | (%5))
%endmacro

%macro S_ISUB_R 4-5 PRED_PT
    dq (0x0210 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (255 << 32))
    dq (0x0000000007ffe800 | ((%3) & 255) | (%4))
%endmacro

%macro S_IMAD_R 5-6 PRED_PT
    dq (0x0224 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e0000 | ((%4) & 255) | (%5))
%endmacro

%macro S_IMAD_I 5-6 PRED_PT
    dq (0x0824 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e0000 | ((%4) & 255) | (%5))
%endmacro

%macro S_IMAD_WIDE_U32_I 5-6 PRED_PT
    dq (0x0825 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e0000 | ((%4) & 255) | (%5))
%endmacro

%macro S_IMAD_WIDE_U32_R 5-6 PRED_PT
    dq (0x0225 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e0000 | ((%4) & 255) | (%5))
%endmacro

%macro S_SHF_R_U32_I 4-5 PRED_PT
    dq (0x0819 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | (((%3) & 31) << 32))
    dq (0x0000000000011600 | ((%2) & 255) | (%4))
%endmacro

%macro S_SHF_R_U32_2R 5-6 PRED_PT
    dq (0x0819 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 31) << 32))
    dq (0x0000000000001600 | ((%4) & 255) | (%5))
%endmacro

%macro S_SHF_L_U32_R 5-6 PRED_PT
    dq (0x0219 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000600 | ((%4) & 255) | (%5))
%endmacro

%macro S_SHL_I 4-5 PRED_PT
    S_IMAD_I %1, %2, (1 << (%3)), RZ, %4, %5
%endmacro

%macro S_LOP3_I 5-6 PRED_PT
    dq (0x0812 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e00ff | (((%4) & 255) << 8) | (%5))
%endmacro

%macro S_LOP3_R 5-6 PRED_PT
    dq (0x0212 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e00ff | (((%4) & 255) << 8) | (%5))
%endmacro

%macro S_LOP3_3I 6-7 PRED_PT
    dq (0x0812 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e0000 | (((%5) & 255) << 8) | ((%4) & 255) | (%6))
%endmacro

%macro S_LOP3_3R 6-7 PRED_PT
    dq (0x0212 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e0000 | (((%5) & 255) << 8) | ((%4) & 255) | (%6))
%endmacro

%macro S_PRMT_I 5-6 PRED_PT
    dq (0x0816 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffff) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

%macro S_IDP4A_S8 5-6 PRED_PT
    dq (0x0226 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000600 | ((%4) & 255) | (%5))
%endmacro

%macro S_VOTE_ANY 4-5 PRED_PT
    dq (0x0806 | (((%5) & 15) << 12) | (((%1) & 255) << 16))
    dq (0x0000000000000100 | (((%2) & 7) << 17) | (((%3) & 7) << 23) | (%4))
%endmacro

%macro S_POPC 3-4 PRED_PT
    dq (0x0309 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (%3)
%endmacro

%macro S_ISETP_U32_R 5-6 PRED_PT
    dq (0x020c | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000003f00070 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

%macro S_ISETP_U32_I 5-6 PRED_PT
    dq (0x080c | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 0xffffffff) << 32))
    dq (0x0000000003f00070 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

%macro S_ISETP_S32_R 5-6 PRED_PT
    dq (0x020c | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000003f00270 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

%macro S_ISETP_S32_I 5-6 PRED_PT
    dq (0x080c | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 0xffffffff) << 32))
    dq (0x0000000003f00270 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

; SM70 lacks IMNMX -> emulate with ISETP + SEL using scratch predicate P6
%macro S_IMIN_S32_I 4-5 PRED_PT
    S_ISETP_S32_I CMP_LT, P6, %2, %3, (((%4) & (63 << 52)) | CTRL_YLD(13)), %5
    S_SEL_I       %1, %2, %3, P6, ((%4) & ~(63 << 52)), %5
%endmacro

%macro S_IMAX_S32_I 4-5 PRED_PT
    S_ISETP_S32_I CMP_GT, P6, %2, %3, (((%4) & (63 << 52)) | CTRL_YLD(13)), %5
    S_SEL_I       %1, %2, %3, P6, ((%4) & ~(63 << 52)), %5
%endmacro

%macro S_IMIN_U32_R 4-5 PRED_PT
    S_ISETP_U32_R CMP_LT, P6, %2, %3, (((%4) & (63 << 52)) | CTRL_YLD(13)), %5
    S_SEL_R       %1, %2, %3, P6, ((%4) & ~(63 << 52)), %5
%endmacro

; ============================================================================
; 4. Volta SM70 Tensor Core: HMMA.884.F32.F32.STEP{0..3}
;    Verified against ptxas 12.9.86 -arch=sm_70:
;      HMMA.884.F32.F32.STEP0 Rd, Ra.ROW, Rb.COL, Rc => lo=0x0236, hi=0x00005400|Rc
;      STEP1 => 0x0000d400, STEP2 => 0x00015400, STEP3 => 0x0001d400
; ============================================================================
%macro S_HMMA_884_F32_RC 6-7 PRED_PT
    ; args: step(0..3), Rd2, Ra2, Rb2, Rc2, ctrl [, pred]
    dq (0x0236 | (((%7) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000000005400 | (((%1) & 3) << 15) | ((%5) & 255) | (%6))
%endmacro

%macro S_HMMA_884_F32_RR 6-7 PRED_PT
    ; args: step(0..3), Rd2, Ra2, Rb2, Rc2, ctrl [, pred] (A.ROW x B.ROW)
    dq (0x0236 | (((%7) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000000005000 | (((%1) & 3) << 15) | ((%5) & 255) | (%6))
%endmacro

; ============================================================================
; 5. FP32 / FP16 ALU, Conversions & SFU (MUFU)
; ============================================================================

; SM70 full-range I2F (opcode 0x0306 — variable-latency XU pipe! Set wr_bar and wait!)
%macro S_I2F_XU 3-4 PRED_PT
    dq (0x0306 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000201400 | (%3))
%endmacro

; SM70 fast full-rate ALU signed int -> float32 (Magic-Float: exact for all signed ints
; in [-4194304, +4194303], including all int8 weights; zero XU pipe, zero barriers!)
%macro S_I2F_S32 3-4 PRED_PT
    S_IADD3_I %1, %2, 0x4b400000, RZ, (((%3) & (63 << 52)) | CTRL_ALU(5)), %4
    S_FADD_I  %1, %1, 0xcb400000, ((%3) & ~(63 << 52)), %4
%endmacro

; SM70 F2I.NTZ (variable-latency XU pipe — set wr_bar!)
%macro S_F2I_S32_RN 3-4 PRED_PT
    dq (0x0305 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000203100 | (%3))
%endmacro

; SM70 F2F.F16.F32 (variable-latency XU pipe — set wr_bar!)
%macro S_F2F_F16_F32 3-4 PRED_PT
    dq (0x0304 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000200800 | (%3))
%endmacro

; SM70 HADD2.F32 Rd, Ra.H0_H0, -RZ.H0_H0 (low 16b FP16 -> FP32; verified ptxas sm_70!)
%macro S_F16_TO_F32_H0 3-4 PRED_PT
    dq (0xa00000ff00000230 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24))
    dq (0x0000000000004800 | (%3))
%endmacro

; SM70 HADD2.F32 Rd, Ra.H1_H1, -RZ.H0_H0 (high 16b FP16 -> FP32; verified ptxas sm_70!)
%macro S_F16_TO_F32_H1 3-4 PRED_PT
    dq (0xa00000ff00000230 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24))
    dq (0x0000000000004c00 | (%3))
%endmacro

%macro S_FADD_R 4-5 PRED_PT
    dq (0x0221 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

%macro S_FSUB_R 4-5 PRED_PT
    dq (0x8000000000000221 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

%macro S_FADD_I 4-5 PRED_PT
    dq (0x0421 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (%4)
%endmacro

%macro S_FMUL_R 4-5 PRED_PT
    dq (0x0220 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000400000 | (%4))
%endmacro

%macro S_FMUL_I 4-5 PRED_PT
    dq (0x0820 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x0000000000400000 | (%4))
%endmacro

%macro S_FFMA_R 5-6 PRED_PT
    dq (0x0223 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

%macro S_FFMA_NEGA_R 5-6 PRED_PT
    dq (0x0223 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000100 | ((%4) & 255) | (%5))
%endmacro

%macro S_FFMA_NEGC_R 5-6 PRED_PT
    dq (0x0223 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000800 | ((%4) & 255) | (%5))
%endmacro

%macro S_FFMA_I 5-6 PRED_PT
    dq (0x0823 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

%macro S_HADD2_R 4-5 PRED_PT
    dq (0x0230 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

%macro S_HFMA2_R 5-6 PRED_PT
    dq (0x0231 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

%macro S_HFMA2_NEGC_R 5-6 PRED_PT
    dq (0x0231 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000100000 | ((%4) & 255) | (%5))
%endmacro

%macro S_HMUL2_R 4-5 PRED_PT
    dq (0x0232 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

%macro S_FMAX_R 4-5 PRED_PT
    dq (0x0209 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000007800000 | (%4))
%endmacro

%macro S_FMIN_R 4-5 PRED_PT
    dq (0x0209 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000003800000 | (%4))
%endmacro

%macro S_FMAX_ABS_R 4-5 PRED_PT
    dq (0x4000000000000209 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000007800000 | (%4))
%endmacro

%macro S_FSETP_R 5-6 PRED_PT
    dq (0x020b | (((%6) & 15) << 12) | (((%3) & 255) << 24) | (((%4) & 255) << 32))
    dq (0x0000000003f00000 | (((%1) & 7) << 12) | (((%2) & 7) << 17) | (%5))
%endmacro

%macro S_FSEL_R 5-6 PRED_PT
    dq (0x0208 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq ((((%4) & 7) << 23) | (%5))
%endmacro

%macro S_MUFU 4-5 PRED_PT
    dq (0x0308 | (((%5) & 15) << 12) | (((%2) & 255) << 16) | (((%3) & 255) << 32))
    dq ((((%1) & 15) << 10) | (%4))
%endmacro

; ============================================================================
; 6. Warp Shuffles (Variable Latency -> set wr_bar!)
; ============================================================================

%macro S_SHFL_BFLY 4-5 PRED_PT
    dq (0x0c001f0000000f89 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 31) << 53))
    dq (0x00000000000e0000 | (%4))
%endmacro

%macro S_SHFL_IDX 4-5 PRED_PT
    dq (0x00001f0000000f89 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 31) << 53))
    dq (0x00000000000e0000 | (%4))
%endmacro

; ============================================================================
; 7. Global & Shared Memory Loads / Stores (SM70 native 0x0381 / 0x0386!)
;    Verified against ptxas 12.9.86 -arch=sm_70 + nvdisasm -b SM70:
;      LDG.E.<sz>.SYS Rd, [Ra + imm24] => lo = 0x0381 | (off<<40), hi = 0x001eeX00
;      STG.E.<sz>.SYS [Ra + imm24], Rb => lo = 0x0386 | (Rb<<32) | (off<<40), hi = 0x0010eX00
; ============================================================================

%macro S_LDG_E_U8 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001ee100 | (%4))
%endmacro

%macro S_LDG_E_S8 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001ee300 | (%4))
%endmacro

%macro S_LDG_E_U16 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001ee500 | (%4))
%endmacro

%macro S_LDG_E 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001ee900 | (%4))
%endmacro

%macro S_LDG_E_64 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001eeb00 | (%4))
%endmacro

%macro S_LDG_E_128 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001eed00 | (%4))
%endmacro

%macro S_STG_E_U8 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000010e100 | (%4))
%endmacro

%macro S_STG_E_U16 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000010e500 | (%4))
%endmacro

%macro S_STG_E 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000010e900 | (%4))
%endmacro

%macro S_STG_E_64 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000010eb00 | (%4))
%endmacro

%macro S_STG_E_128 4-5 PRED_PT
    dq (0x0386 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x000000000010ed00 | (%4))
%endmacro

; Shared memory 16/32/64/128-bit load/store (identical to SM86!)
%macro S_LDS_U16 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000400 | (%4))
%endmacro

%macro S_LDS 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000800 | (%4))
%endmacro

%macro S_LDS_64 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000a00 | (%4))
%endmacro

%macro S_LDS_128 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000c00 | (%4))
%endmacro

%macro S_STS_U16 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000400 | (%4))
%endmacro

%macro S_STS 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000800 | (%4))
%endmacro

%macro S_STS_64 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000a00 | (%4))
%endmacro

%macro S_STS_128 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000c00 | (%4))
%endmacro

%endif

; ============================================================================
; Volta SM70 System-Scope Memory Coherency & NVLink 2.0 Synchronization
; (Verified via ptxas 12.9.86 -arch=sm_70 + nvdisasm -hex)
; ============================================================================
; S_MEMBAR_ALL_SYS ctrl
%macro S_MEMBAR_ALL_SYS 1
    dq 0x0000000000007992
    dq 0x000000000000b000 | (%1)
%endmacro

; S_ERRBAR ctrl
%macro S_ERRBAR 1
    dq 0x00000000000079ab
    dq (%1)
%endmacro

; S_CCTL_IVALL ctrl  (Invalidate SM L1 cache so subsequent LDGs fetch fresh NVLink data)
%macro S_CCTL_IVALL 1
    dq 0x00000000ff00798f
    dq 0x0000000002000000 | (%1)
%endmacro

; S_STG_E_STRONG_SYS Ra, Rb, ctrl [, pred]  (STG.E.STRONG.SYS [Ra], Rb)
%macro S_STG_E_STRONG_SYS 3-4 PRED_PT
    dq (0x0000000000000386 | ((%4) << 12) | ((%1) << 24) | ((%2) << 32))
    dq (0x0000000000116900 | (%3))
%endmacro

; S_LDG_E_STRONG_SYS Rd, Ra, ctrl [, pred]  (LDG.E.STRONG.SYS Rd, [Ra])
%macro S_LDG_E_STRONG_SYS 3-4 PRED_PT
    dq (0x0000000000000381 | ((%4) << 12) | ((%1) << 16) | ((%2) << 24))
    dq (0x00000000001f6900 | (%3))
%endmacro
; LDG.E.128.STRONG.SYS Rd, [Ra + imm24] — L1-bypassing globally coherent 128-bit peer NVLink load
%macro S_LDG_E_128_STRONG_SYS 4
    dq (0x0000000000000381 | (7 << 12) | ((%1) << 16) | ((%2) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001f6d00 | (%4))
%endmacro

; S_WARPSYNC_ALL ctrl — Volta SM70 WARPSYNC 0xffffffff (reconverge all 32 lanes under ITS!)
%macro S_WARPSYNC_ALL 1
    dq 0xffffffff00007948
    dq 0x0000000003800000 | (%1)
%endmacro

; ============================================================================
; Bounded NVLink P2P Spin-Wait Watchdog (SM70 CS2R SR_GLOBALTIMERLO + Abort)
; ============================================================================
; Uniform cbuf0 trailer (unused by all kernels; QMD cbuf0 size = 0x300 = 768 B):
;   c0[0x2f0] u64 abort_va    (optional host-mapped u32 abort word; 0 = disabled)
;   c0[0x2f8] u32 timeout_us  (optional timeout in (globaltimer_ns >> 10) ticks;
;                              0 = NVL_WD_DEFAULT_TIMEOUT_US ~ 2.500 s)
; Status values stored in [abort_va]:
;   0 = healthy / running
;   1 = host-requested abort (SIGINT / SIGTERM / host wait timeout)
;   2 = GPU SM70 %globaltimer spin-wait watchdog timeout (sticky across chained QMDs)
%ifndef NVL_WD_ABORT_C0
%define NVL_WD_ABORT_C0           0x2f0
%endif
%ifndef NVL_WD_TIMEOUT_C0
%define NVL_WD_TIMEOUT_C0         0x2f8
%endif
%ifndef NVL_WD_DEFAULT_TIMEOUT_US
%define NVL_WD_DEFAULT_TIMEOUT_US 2441406       ; 2,441,406 * 1024 ns = 2.500000 s (< 3.0 s host wait)
%endif
%ifndef NVL_WD_POLL_MASK
%define NVL_WD_POLL_MASK          0xfff         ; check abort word & %globaltimer every 4096 misses (~245 us decode / ~740 us prefill)
%endif
%ifndef NVL_WD_STATUS_HOST_ABORT
%define NVL_WD_STATUS_HOST_ABORT  1
%endif
%ifndef NVL_WD_STATUS_TIMEOUT
%define NVL_WD_STATUS_TIMEOUT     2
%endif
%ifndef NVL_WD_SMEM_OFF
%define NVL_WD_SMEM_OFF           0x3fc         ; last u32 of mandatory >= 0x400 B CTA SMEM
%endif

; S_CS2R_GLOBALTIMER Rd_even, ctrl [, pred]
;   CS2R R(2k), SR_GLOBALTIMERLO  (64-bit ns clock -> R(2k):R(2k+1); verified vs nvdisasm SM70)
%macro S_CS2R_GLOBALTIMER 2-3 PRED_PT
    dq (0x0805 | (((%3) & 15) << 12) | (((%1) & 255) << 16))
    dq (0x0000000000015200 | (%2))
%endmacro

; S_NVL_SPIN_WATCHDOG pfx, bar_lbl, Rflag, Rexp, Rval, Rt_even, Rt0, Rcnt, nop_reps, smem_mode [, abort_lbl]
;   Cold-path-only bounded poll on LDG.E.STRONG.SYS [Rflag] >= Rexp.
;   When the 1st poll already matches Rexp, executes 0 CS2R, 0 counter ops, and 0 abort loads.
;   When smem_mode == 1, clears SMEM[NVL_WD_SMEM_OFF] = 0 inside the 1st LDG shadow and stores 1
;   on timeout/abort before joining bar_lbl (so all CTA threads pass BAR.SYNC and exit cleanly).
;   Clobbers: Rval, Rt_even, Rt_even+1, Rt0, Rcnt, P0, P1, bar 0, bar 1.
;   Preserves: Rflag, Rflag+1, Rexp, P2..P6, bar 2..5.
%macro S_NVL_SPIN_WATCHDOG 10-11 0
.%1_spin:
%if %10
    S_LDG_E_STRONG_SYS  %5, %3, CTRL_WR(0, 1)
    S_STS               RZ, NVL_WD_SMEM_OFF, RZ, CTRL_RD(1, 3)
    S_ISETP_U32_R       CMP_LT, P1, %5, %4, CTRL_WAIT_YLD(3, 13)
%else
    S_LDG_E_STRONG_SYS  %5, %3, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, %5, %4, CTRL_WAIT_YLD(1, 13)
%endif
    S_BRA               %2, PRED_NP1, CTRL_ALU(5)

    ; Cold miss path: lazily sample start timestamp & initialize miss counter
    S_CS2R_GLOBALTIMER  %6, CTRL_ALU(8)
    S_SHF_R_U32_2R      %7, %6, 10, (%6+1), CTRL_ALU(1)
    S_MOV_I             %8, 0, CTRL_ALU(6)

.%1_retry:
    %rep %9
        S_NOP           CTRL_YLD(15)
    %endrep
    S_LDG_E_STRONG_SYS  %5, %3, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, %5, %4, CTRL_WAIT_YLD(1, 13)
    S_BRA               %2, PRED_NP1, CTRL_ALU(5)

    ; Check host abort word & %globaltimer every (NVL_WD_POLL_MASK + 1) misses
    S_IADD3_I           %8, %8, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            %5, %8, NVL_WD_POLL_MASK, 0xc0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, %5, 0, CTRL_YLD(13)
    S_BRA               .%1_retry, PRED_P1, CTRL_ALU(5)

    ; (A) Optional host-mapped abort flag check: c0[NVL_WD_ABORT_C0]
    S_MOV_C0            %6,     NVL_WD_ABORT_C0,       CTRL_ALU(1)
    S_MOV_C0            (%6+1), (NVL_WD_ABORT_C0 + 4), CTRL_ALU(6)
    S_LOP3_R            %5, %6, (%6+1), 0xfc, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, %5, 0, CTRL_YLD(13)
    S_MOV_I             %5, 0, CTRL_ALU(6)
    S_LDG_E_STRONG_SYS  %5, %6, CTRL_WR_RD_WAIT(0, 1, 0, 2), PRED_P0
    S_ISETP_U32_I       CMP_NE, P1, %5, 0, CTRL_WAIT_YLD(3, 13)
    S_BRA               .%1_wd_abort, PRED_P1, CTRL_ALU(5)

    ; (B) %globaltimer watchdog timeout: ((now_ns >> 10) - t0_us) >= timeout_us
    S_CS2R_GLOBALTIMER  %6, CTRL_ALU(8)
    S_SHF_R_U32_2R      %5, %6, 10, (%6+1), CTRL_ALU(6)
    S_ISUB_R            %5, %5, %7, CTRL_ALU(6)
    S_MOV_C0            %6, NVL_WD_TIMEOUT_C0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, %6, 0, CTRL_YLD(13)
    S_SEL_I             %6, %6, NVL_WD_DEFAULT_TIMEOUT_US, P1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, %5, %6, CTRL_YLD(13)
    S_BRA               .%1_retry, PRED_P1, CTRL_ALU(5)

    ; Watchdog timeout: publish sticky status = 2 to [abort_va] if P0 (abort_va != 0)
    S_BRA               .%1_wd_abort, PRED_NP0, CTRL_ALU(5)
    S_MOV_C0            %6,     NVL_WD_ABORT_C0,       CTRL_ALU(1)
    S_MOV_C0            (%6+1), (NVL_WD_ABORT_C0 + 4), CTRL_ALU(1)
    S_MOV_I             %5,     NVL_WD_STATUS_TIMEOUT, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  %6, %5, CTRL_RD(1, 2)
    S_NOP               CTRL_WAIT(2, 1)

.%1_wd_abort:
%if %10
    S_MOV_I             %5, 1, CTRL_ALU(6)
    S_STS               RZ, NVL_WD_SMEM_OFF, %5, CTRL_RD(1, 2)
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               %2, PRED_PT, CTRL_ALU(5)
%else
    S_BRA               %11, PRED_PT, CTRL_ALU(5)
%endif
%endmacro

; S_NVL_BAR_CHECK_ABORT pfx, Rtmp, exit_wait_mask
;   Placed immediately after WARPSYNC + BAR.SYNC on sync-enabled paths.
;   Broadcasts tid==0 abort status to all CTA threads; drains exit_wait_mask ONLY on abort path.
;   Clobbers: Rtmp, P0, bar 0.
%macro S_NVL_BAR_CHECK_ABORT 3
    S_LDS               %2, RZ, NVL_WD_SMEM_OFF, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P0, %2, 0, CTRL_WAIT_YLD(1, 13)
%if (%3) != 0
    S_BRA               .%1_wd_ok, PRED_NP0, CTRL_ALU(5)
    S_EXIT              PRED_PT, CTRL_WAIT((%3), 5)
.%1_wd_ok:
%else
    S_EXIT              PRED_P0, CTRL_ALU(5)
%endif
%endmacro

; ============================================================================
; Dual-Format diamond-vfp6-v1 / diamond-vfp6-v2 (INT8 g=64) Per-QMD Unpack ABI
; ============================================================================
; Uniform cbuf0 trailer word (immediately below NVL_WD_ABORT_C0 = 0x2f0):
;   c0[0x2e8] u32 i8g64_v2_flag
;     0 = diamond-vfp6-v1 default: magic=0x64006400 (+1024.0h), bias=0xe480e480 (-1152.0h), scale_shift=1.0
;    !0 = diamond-vfp6-v2:         magic=0x48004800 (+8.0h),    bias=0xc880c880 (-9.0h),    scale_shift=128.0
; Zero K-loop instructions, zero extra GPRs, 100% per-QMD isolated (supports mixed v2 main + v1 auxiliary).
%ifndef DIA_I8G64_V2_C0
%define DIA_I8G64_V2_C0           0x2e8
%endif
%ifndef DIA_I8G64_MAGIC_V1
%define DIA_I8G64_MAGIC_V1        0x64006400
%endif
%ifndef DIA_I8G64_BIAS_V1
%define DIA_I8G64_BIAS_V1         0xe480e480
%endif
%ifndef DIA_I8G64_MAGIC_V2
%define DIA_I8G64_MAGIC_V2        0x48004800
%endif
%ifndef DIA_I8G64_BIAS_V2
%define DIA_I8G64_BIAS_V2         0xc880c880
%endif
%ifndef DIA_I8G64_F32_INV128
%define DIA_I8G64_F32_INV128      0x3c000000    ; 1.0f / 128.0f = 2^-7 (exact power-of-two FP32)
%endif

; S_LOAD_I8G64_BIAS r_magic, r_bias, pred_tmp, final_ctrl
;   Selects v1 (0x6400/-1152.0h) or v2 (0x4800/-9.0h) once in prologue using 0 extra GPRs.
;   Clobbers only r_magic, r_bias, and pred_tmp.
%macro S_LOAD_I8G64_BIAS 4
    S_MOV_C0            %1, DIA_I8G64_V2_C0, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, %3, %1, 0, CTRL_ALU(1)
    S_MOV_I             %1, DIA_I8G64_MAGIC_V2, CTRL_ALU(1)
    S_MOV_I             %2, DIA_I8G64_BIAS_V2,  CTRL_YLD(11)
    S_SEL_I             %1, %1, DIA_I8G64_MAGIC_V1, %3, CTRL_ALU(1)
    S_SEL_I             %2, %2, DIA_I8G64_BIAS_V1,  %3, %4
%endmacro

; Volta SM70 Streaming (.EF.SYS) and Constant (.CONSTANT.SYS) Cache-Hint Loads (verified via CUDA 12.x nvdisasm)
%macro S_LDG_E_EF 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000000ee900 | (%4))
%endmacro
%macro S_LDG_E_64_EF 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000000eeb00 | (%4))
%endmacro
%macro S_LDG_E_128_EF 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000000eed00 | (%4))
%endmacro
%macro S_LDG_E_S8_EF 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000000ee300 | (%4))
%endmacro
%macro S_LDG_E_U16_EF 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000000ee500 | (%4))
%endmacro
%macro S_LDG_E_NC 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001e6900 | (%4))
%endmacro
%macro S_LDG_E_64_NC 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001e6b00 | (%4))
%endmacro
%macro S_LDG_E_128_NC 4-5 PRED_PT
    dq (0x0381 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x00000000001e6d00 | (%4))
%endmacro
