; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_hw_sdc_sm70.asm - Pure Volta SM70 (GV100 / Tesla V100) Hardware
;   Thermal-Soak & Silent Data Corruption (SDC) Diagnostic Kernels.
;
; Zero CUDA. Zero nvcc. Zero ptxas. Zero libc. Pure NASM -> SM70 SASS.
;
; Three standalone Volta SM70 kernels (uniform 0x11 carveout, barriers 0..5,
; 0 XU reuse, 0 hazards, 0 RAW/WAR, all inner loops << 768 slots, 64-bit
; IMAD.WIDE.U32 addressing safe past 4 GiB up to 64 GiB):
;
;   1. k_sdc_hbm_fill_sm70
;      Fills n_u64 64-bit words (even; n_u128 = n_u64 >> 1 vectors) at dst_va
;      with a full-64-bit bijective coupled Murmur3 hash H(base_idx + i, seed)
;      via 128-bit STG.E.128 stores (full HBM2 bandwidth).
;      cbuf0 ABI:
;        c0[0x160] u64 dst_va            (16-byte aligned HBM2 VA)
;        c0[0x168] u64 n_u64             (even count of 64-bit words)
;        c0[0x170] u64 seed_u64          (64-bit pattern seed)
;        c0[0x178] u64 base_idx_u64      (starting 64-bit word index)
;        c0[0x180] u32 grid_stride_u128  (grid_x * block_x)
;      Launch: block_x=256, regs=40, smem=0x400, carveout=0x11.
;
;   2. k_sdc_hbm_verify_sm70
;      Streams n_u64 64-bit words from src_va (local HBM2 OR peer NVLink P2P!)
;      via evict-first LDG.E.EF.128.SYS, recomputes H(base_idx + i, seed), and
;      on ANY bit mismatch atomically increments u32 err_cnt at [err_va+0] via
;      ATOMG.E.ADD.STRONG.GPU and latches the first failing 64-bit word
;      (old==0) into [err_va+8..39]: {off_u64, exp_u64, got_u64, xor_u64}.
;      cbuf0 ABI:
;        c0[0x160] u64 src_va            (16-byte aligned local or peer VA)
;        c0[0x168] u64 n_u64             (even count of 64-bit words)
;        c0[0x170] u64 seed_u64          (64-bit pattern seed)
;        c0[0x178] u64 base_idx_u64      (starting 64-bit word index)
;        c0[0x180] u32 grid_stride_u128  (grid_x * block_x)
;        c0[0x188] u64 err_va            (local VRAM 64-byte error struct)
;      Launch: block_x=256, regs=48, smem=0x400, carveout=0x11.
;
;   3. k_sdc_hmma_soak_sm70
;      Sustained HMMA.884.F32.F32 Tensor Core thermal & determinism kernel.
;      Generates finite normal FP16 tiles in SMEM (0 bank conflicts), executes
;      iters x 32 double-buffered HMMA.884.F32.F32.STEP0..3 ops per warp into
;      32 FP32 accumulators, folds all 128 threads x 32 FP32 regs into a
;      single-bit-sensitive 64-bit CTA digest written to [out_va + cta_id*8],
;      and when (flags & 1) verifies against [golden_va] latching any single-
;      bit mismatch into [err_va+0..39] with off_u64 = cta_id.
;      cbuf0 ABI:
;        c0[0x160] u64 out_va            (grid_x * 8 bytes in local VRAM)
;        c0[0x168] u64 golden_va         (8 bytes in local VRAM, read if flags&1)
;        c0[0x170] u64 err_va            (64 bytes in local VRAM, zeroed)
;        c0[0x178] u32 iters             (>= 1 loop iterations)
;        c0[0x17c] u32 seed              (32-bit deterministic FP16 tile seed)
;        c0[0x180] u32 flags             (bit 0: 1=verify vs golden_va)
;      Launch: block_x=128 (4 warps), regs=72 (R0..R63 + 2 GV100 reserved), smem=0x1000, carveout=0x11.
; ============================================================================

%ifndef F32_ZERO
%define F32_ZERO        0x00000000
%endif
%ifndef LOP3_AND
%define LOP3_AND        0xc0
%endif
%ifndef LOP3_OR
%define LOP3_OR         0xfc
%endif
%ifndef LOP3_XOR
%define LOP3_XOR        0x3c
%endif

%define SDC_LOP3_XOR3   0x96            ; A ^ B ^ C
%define SDC_HASH_C1     0x9e3779b9      ; golden-ratio Weyl constant
%define SDC_HASH_M1     0x85ebca6b      ; Murmur3 fmix32 odd multiplier 1
%define SDC_HASH_M2     0xc2b2ae35      ; Murmur3 fmix32 odd multiplier 2
%define SDC_FP16_SM_MSK 0x83ff83ff      ; FP16x2 sign + 10-bit mantissa mask
%define SDC_FP16_EX_MSK 0x0c000c00      ; FP16x2 2-bit exponent selector (0..3)
%define SDC_FP16_EX_BAS 0x2c002c00      ; FP16x2 base exponent 11 (2^-4 .. 2^-1)

%macro SDC_PAD_256 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; GPU-scope atomic u32 add (ATOMG.E.ADD.STRONG.GPU PT, Rd, [Ra], Rb - isa.py)
%macro SDC_ATOMG_ADD_GPU 4-5 PRED_PT
    dq (0x03a8 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000001f41ff | (%4))
%endmacro

; Coupled 64-bit bijective hash pair:
;   Inputs:  R12:R13 = idx0, R20:R21 = idx1 (produced >= 6c earlier by IMAD.WIDE),
;            R18:R19 = seed_u64.
;   Outputs: R24:R25 = H(idx0, seed), R26:R27 = H(idx1, seed) (ready >= 6c at end).
;   Clobbers: R24..R27, R32..R35. Preserves R0..R23, R28..R31, R36..R63.
;   Mixed-parity 3-input LOP3 sources -> 0 hazards.py register-bank notes!
%macro SDC_MIX_U64_PAIR 0
    S_LOP3_R        R24, R12, R18, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R        R26, R20, R18, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R        R25, R13, R19, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R        R27, R21, R19, LOP3_XOR, CTRL_ALU(3)

    S_SHF_R_U32_I   R33, R24, 16, CTRL_ALU(1)
    S_SHF_R_U32_I   R35, R26, 16, CTRL_ALU(1)
    S_IADD3_I       R25, R25, SDC_HASH_C1, RZ, CTRL_ALU(1)
    S_IADD3_I       R27, R27, SDC_HASH_C1, RZ, CTRL_ALU(3)

    S_LOP3_R        R24, R24, R33, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R        R26, R26, R35, LOP3_XOR, CTRL_ALU(6)

    S_IMAD_I        R24, R24, SDC_HASH_M1, RZ, CTRL_ALU(1)
    S_IMAD_I        R26, R26, SDC_HASH_M1, RZ, CTRL_ALU(6)

    S_LOP3_R        R25, R25, R24, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R        R27, R27, R26, LOP3_XOR, CTRL_ALU(4)

    S_SHF_R_U32_I   R32, R25, 16, CTRL_ALU(1)
    S_SHF_R_U32_I   R34, R27, 16, CTRL_ALU(4)

    S_LOP3_R        R25, R25, R32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R        R27, R27, R34, LOP3_XOR, CTRL_ALU(6)

    S_IMAD_I        R25, R25, SDC_HASH_M2, RZ, CTRL_ALU(1)
    S_IMAD_I        R27, R27, SDC_HASH_M2, RZ, CTRL_ALU(6)

    S_SHF_R_U32_I   R33, R24, 13, CTRL_ALU(1)
    S_SHF_R_U32_I   R35, R26, 13, CTRL_ALU(4)

    S_LOP3_3R       R24, R24, R33, R25, SDC_LOP3_XOR3, CTRL_ALU(1)
    S_LOP3_3R       R26, R26, R35, R27, SDC_LOP3_XOR3, CTRL_ALU(6)

    S_IMAD_I        R24, R24, SDC_HASH_M2, RZ, CTRL_ALU(1)
    S_IMAD_I        R26, R26, SDC_HASH_M2, RZ, CTRL_ALU(6)

    S_SHF_R_U32_I   R33, R24, 16, CTRL_ALU(1)
    S_SHF_R_U32_I   R35, R26, 16, CTRL_ALU(4)

    S_LOP3_R        R24, R24, R33, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R        R26, R26, R35, LOP3_XOR, CTRL_ALU(4)

    S_SHF_R_U32_I   R32, R25, 13, CTRL_ALU(1)
    S_SHF_R_U32_I   R34, R27, 13, CTRL_ALU(4)

    S_LOP3_3R       R25, R25, R32, R24, SDC_LOP3_XOR3, CTRL_ALU(1)
    S_LOP3_3R       R27, R27, R34, R26, SDC_LOP3_XOR3, CTRL_ALU(6)

    S_IMAD_I        R25, R25, SDC_HASH_M1, RZ, CTRL_ALU(1)
    S_IMAD_I        R27, R27, SDC_HASH_M1, RZ, CTRL_ALU(6)

    S_SHF_R_U32_I   R32, R25, 16, CTRL_ALU(1)
    S_SHF_R_U32_I   R34, R27, 16, CTRL_ALU(4)

    S_LOP3_R        R25, R25, R32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R        R27, R27, R34, LOP3_XOR, CTRL_ALU(6)
%endmacro

; 4-step Volta HMMA.884.F32.F32 tile helper (stall=2, .reuse matching hmma_64x64_sm70.inc)
%macro SDC_HMMA_4STEP 5
    ; args: acc_base, ax, bw, first_ctrl, last_ctrl
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

global k_sdc_hbm_fill_sm70
global k_sdc_hbm_verify_sm70
global k_sdc_hmma_soak_sm70
global hw_sdc_sass_end

; ============================================================================
; KERNEL 1: k_sdc_hbm_fill_sm70
;   regs=40 (R0..R35), block_x=256, smem=0x400
; ============================================================================
align 256
k_sdc_hbm_fill_sm70:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 2)

    S_MOV_C0            R10, 0x160, CTRL_ALU(1)         ; dst_va_lo
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)         ; dst_va_hi
    S_MOV_C0            R2,  0x168, CTRL_ALU(1)         ; n_u64_lo
    S_MOV_C0            R3,  0x16c, CTRL_ALU(1)         ; n_u64_hi
    S_MOV_C0            R18, 0x170, CTRL_ALU(1)         ; seed_lo
    S_MOV_C0            R19, 0x174, CTRL_ALU(1)         ; seed_hi
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)         ; base_idx_lo
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)         ; base_idx_hi
    S_MOV_C0            R6,  0x180, CTRL_ALU(1)         ; grid_stride_u128
    S_MOV_I             R7,  1,     CTRL_ALU(6)         ; const 1

    ; n_u128 (R5) = n_u64 >> 1; R16:R17 = base_idx_u64 + 1 (64-bit exact)
    S_SHF_R_U32_2R      R5,  R2, 1, R3, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R16, R7, 1, R14, CTRL_ALU(1)
    ; vec_idx (R4) = cta_id * 256 + tid (wait bar 0 for S2R)
    S_IMAD_I            R4,  R1, 256, R0, CTRL_WAIT(1, 6)

    S_ISETP_U32_R       CMP_LT, P0, R4, R5, CTRL_YLD(13)
    S_EXIT              PRED_NP0, CTRL_ALU(5)

.fill_loop:
    ; Drain bar 1 (prev STG.E.128) before overwriting R8:R9 or R24..R27
    S_IMAD_WIDE_U32_I   R8,  R4, 16, R10, CTRL_WAIT(2, 1)  ; addr = dst_va + vec_idx * 16
    S_IMAD_WIDE_U32_I   R12, R4, 2,  R14, CTRL_ALU(1)      ; idx0 = base_idx + 2 * vec_idx
    S_IMAD_WIDE_U32_I   R20, R4, 2,  R16, CTRL_ALU(6)      ; idx1 = base_idx + 1 + 2 * vec_idx

    SDC_MIX_U64_PAIR

    ; Store 128-bit pair (R24..R27) -> [R8:R9], track addr+data on rd_bar 1
    S_STG_E_128         R8, 0, R24, CTRL_RD(1, 2)

    S_IADD3_R           R4, R4, R6, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R4, R5, CTRL_YLD(13)
    S_BRA               .fill_loop, PRED_P0, CTRL_ALU(5)

    S_EXIT              PRED_PT, CTRL_WAIT(2, 5)
    S_END_KERNEL
    SDC_PAD_256

; ============================================================================
; KERNEL 2: k_sdc_hbm_verify_sm70
;   regs=48 (R0..R43), block_x=256, smem=0x400
;   Streams via LDG.E.EF.128.SYS (local HBM2 OR peer NVLink P2P VA!).
;   Overlaps 36-op bijective hash completely under LDG.E.EF.128.SYS latency.
;   On any single-bit mismatch: ATOMG.E.ADD.STRONG.GPU + first-writer latch.
; ============================================================================
align 256
k_sdc_hbm_verify_sm70:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 2)

    S_MOV_C0            R10, 0x160, CTRL_ALU(1)         ; src_va_lo
    S_MOV_C0            R11, 0x164, CTRL_ALU(1)         ; src_va_hi
    S_MOV_C0            R2,  0x168, CTRL_ALU(1)         ; n_u64_lo
    S_MOV_C0            R3,  0x16c, CTRL_ALU(1)         ; n_u64_hi
    S_MOV_C0            R18, 0x170, CTRL_ALU(1)         ; seed_lo
    S_MOV_C0            R19, 0x174, CTRL_ALU(1)         ; seed_hi
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)         ; base_idx_lo
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)         ; base_idx_hi
    S_MOV_C0            R6,  0x180, CTRL_ALU(1)         ; grid_stride_u128
    S_MOV_C0            R40, 0x188, CTRL_ALU(1)         ; err_va_lo (even!)
    S_MOV_C0            R41, 0x18c, CTRL_ALU(1)         ; err_va_hi
    S_MOV_I             R7,  1,     CTRL_ALU(6)         ; const 1

    S_SHF_R_U32_2R      R5,  R2, 1, R3, CTRL_ALU(1)     ; n_u128 = n_u64 >> 1
    S_IMAD_WIDE_U32_I   R16, R7, 1, R14, CTRL_ALU(1)    ; base_idx_u64 + 1
    S_IMAD_I            R4,  R1, 256, R0, CTRL_WAIT(1, 6)

    S_ISETP_U32_R       CMP_LT, P0, R4, R5, CTRL_YLD(13)
    S_EXIT              PRED_NP0, CTRL_ALU(5)

.ver_loop:
    ; Drain bar 1 (prev LDG addr rd_bar) before overwriting R8:R9
    S_IMAD_WIDE_U32_I   R8,  R4, 16, R10, CTRL_WAIT(2, 1)  ; addr = src_va + vec_idx * 16
    S_IMAD_WIDE_U32_I   R12, R4, 2,  R14, CTRL_ALU(1)      ; idx0 = base_idx + 2 * vec_idx
    S_IMAD_WIDE_U32_I   R20, R4, 2,  R16, CTRL_ALU(6)      ; idx1 = base_idx + 1 + 2 * vec_idx

    ; Issue evict-first 128-bit load into R28..R31 (wr=0, rd=1) BEFORE hash!
    S_LDG_E_128_EF      R28, R8, 0, CTRL_WR_RD_WAIT(0, 1, 0, 2)

    ; Compute expected (R24:R25, R26:R27) in parallel with HBM2 / NVLink load
    SDC_MIX_U64_PAIR

    ; Wait bar 0 (LDG data in R28..R31), compute XOR masks into R32..R35
    S_LOP3_R            R32, R28, R24, LOP3_XOR, CTRL_WAIT(1, 1)
    S_LOP3_R            R33, R29, R25, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R34, R30, R26, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R35, R31, R27, LOP3_XOR, CTRL_ALU(4)

    ; Combined zero-branch-overhead check: diff0 = R32|R33, diff1 = R34|R35
    S_LOP3_R            R36, R32, R33, LOP3_OR,  CTRL_ALU(1)
    S_LOP3_R            R37, R34, R35, LOP3_OR,  CTRL_ALU(4)
    S_LOP3_R            R38, R36, R37, LOP3_OR,  CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_BRA               .ver_mismatch, PRED_P0, CTRL_ALU(5)

.ver_next:
    S_IADD3_R           R4, R4, R6, RZ, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R4, R5, CTRL_YLD(13)
    S_BRA               .ver_loop, PRED_P0, CTRL_ALU(5)

    S_EXIT              PRED_PT, CTRL_WAIT(2, 5)

; Cold mismatch handler: counts every failing 64-bit word & latches first fault!
.ver_mismatch:
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_YLD(13)
    S_BRA               .ver_chk_w1, PRED_NP1, CTRL_ALU(5)

    ; Word 0 mismatch -> atomic u32 increment at [err_va+0], wr=2 rd=3
    SDC_ATOMG_ADD_GPU   R42, R40, R7, CTRL_WR_RD_WAIT(2, 3, 0, 4)
    S_ISETP_U32_I       CMP_EQ, P3, R42, 0, CTRL_WAIT_YLD(12, 13)
    S_BRA               .ver_chk_w1, PRED_NP3, CTRL_ALU(5)

    S_STG_E_64          R40, 8,  R12, CTRL_RD(4, 1)     ; off_u64 = idx0
    S_STG_E_64          R40, 16, R24, CTRL_RD(4, 1)     ; exp_u64 = exp0
    S_STG_E_64          R40, 24, R28, CTRL_RD(4, 1)     ; got_u64 = got0
    S_STG_E_64          R40, 32, R32, CTRL_RD(4, 2)     ; xor_u64 = xor0
    S_NOP               CTRL_WAIT(16, 1)

.ver_chk_w1:
    S_BRA               .ver_next, PRED_NP2, CTRL_ALU(5)

    ; Word 1 mismatch -> atomic u32 increment at [err_va+0], wr=2 rd=3
    SDC_ATOMG_ADD_GPU   R42, R40, R7, CTRL_WR_RD_WAIT(2, 3, 0, 4)
    S_ISETP_U32_I       CMP_EQ, P3, R42, 0, CTRL_WAIT_YLD(12, 13)
    S_BRA               .ver_next, PRED_NP3, CTRL_ALU(5)

    S_STG_E_64          R40, 8,  R20, CTRL_RD(4, 1)     ; off_u64 = idx1
    S_STG_E_64          R40, 16, R26, CTRL_RD(4, 1)     ; exp_u64 = exp1
    S_STG_E_64          R40, 24, R30, CTRL_RD(4, 1)     ; got_u64 = got1
    S_STG_E_64          R40, 32, R34, CTRL_RD(4, 2)     ; xor_u64 = xor1
    S_NOP               CTRL_WAIT(16, 1)
    S_BRA               .ver_next, PRED_PT, CTRL_ALU(5)

    S_END_KERNEL
    SDC_PAD_256

; ============================================================================
; KERNEL 3: k_sdc_hmma_soak_sm70
;   regs=72 (R0..R63 + 2 GV100 reserved), block_x=128 (4 warps), smem=0x1000 (4 KiB), carveout=0x11
;   Inner loop: 32 HMMA.884.F32.F32 + 4 LDS.128 + 3 loop ops = 39 slots (<< 768)
; ============================================================================
align 256
k_sdc_hmma_soak_sm70:
    S_S2R               R16, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R17, SR_CTAID_X, CTRL_WR(0, 2)

    S_MOV_C0            R18, 0x178, CTRL_ALU(1)         ; iters
    S_MOV_C0            R19, 0x17c, CTRL_ALU(1)         ; seed

    ; Zero all 32 FP32 accumulators R32..R63 (4 tiles x 8 regs)
    %assign _r 32
    %rep 32
        S_MOV_I         _r, F32_ZERO, CTRL_ALU(1)
        %assign _r (_r + 1)
    %endrep

    ; Compute zero-bank-conflict SMEM offsets for 128 threads (4 KiB total):
    ;   R20 = tid * 16            (slice 0 A: SMEM[0x000..0x7ff])
    ;   R21 = (tid * 16) ^ 0x10   (slice 1 A: lane^1 permutation -> 0 bank conflicts)
    ;   R22 = tid * 16 + 0x800    (slice 0 B: SMEM[0x800..0xfff])
    ;   R23 = (tid*16+0x800)^0x20 (slice 1 B: lane^2 permutation -> 0 bank conflicts)
    S_IMAD_I            R20, R16, 16, RZ, CTRL_WAIT(1, 6)
    S_LOP3_I            R21, R20, 0x10, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R22, R20, 0x800, RZ, CTRL_ALU(4)
    S_LOP3_I            R23, R22, 0x20, LOP3_XOR, CTRL_ALU(1)

    ; Generate 8 deterministic finite normal FP16x2 words (R0..R7) per thread
    ; from (tid, seed) with magnitudes in [0.0625, 1.0) and balanced +/- signs:
    ;   word_k: h = ((tid + k*128) ^ seed) * M1; h ^= h >> 16; h *= M2
    ;   fp16x2 = (h & 0x83ff83ff) | ((h & 0x0c000c00) + 0x2c002c00)
    S_LOP3_R            R24, R16, R19, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_I            R24, R24, SDC_HASH_M1, RZ, CTRL_ALU(6)
    %assign _k 0
    %rep 8
        S_IADD3_I       R24, R24, SDC_HASH_C1, RZ, CTRL_ALU(6)
        S_IMAD_I        R25, R24, SDC_HASH_M2, RZ, CTRL_ALU(6)
        S_LOP3_I        R26, R25, SDC_FP16_SM_MSK, LOP3_AND, CTRL_ALU(1)
        S_LOP3_I        R27, R25, SDC_FP16_EX_MSK, LOP3_AND, CTRL_ALU(4)
        S_IADD3_I       R27, R27, SDC_FP16_EX_BAS, RZ, CTRL_ALU(4)
        S_LOP3_R        _k,  R26, R27, LOP3_OR, CTRL_ALU(4)
        %assign _k (_k + 1)
    %endrep

    ; Ensure >= 6c before STS.128 data & addr
    S_NOP               CTRL_ALU(2)
    S_STS_128           R20, 0, R0, CTRL_RD(1, 1)
    S_STS_128           R22, 0, R4, CTRL_RD(1, 2)
    S_NOP               CTRL_WAIT(2, 1)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Guard against iters == 0
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .hmma_reduce, PRED_NP0, CTRL_ALU(5)

    ; Preload Slice 0 (R0..R7, bar 2) and Slice 1 (R8..R15, bar 3)
    S_LDS_128           R0,  R20, 0, CTRL_WR(2, 1)
    S_LDS_128           R4,  R22, 0, CTRL_WR(2, 1)
    S_LDS_128           R8,  R21, 0, CTRL_WR(3, 1)
    S_LDS_128           R12, R23, 0, CTRL_WR(3, 2)

.hmma_loop:
    ; Slice 0: 4 tiles x 4 HMMA.884.F32.F32 steps = 16 HMMAs (wait bar 2 = mask 4)
    SDC_HMMA_4STEP      32, 0, 4, CTRL_WAIT(4, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    SDC_HMMA_4STEP      40, 0, 6, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    SDC_HMMA_4STEP      48, 2, 6, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    SDC_HMMA_4STEP      56, 2, 4, CTRL_ALU(2),     CTRL_RD(2, 2)

    ; Reload Slice 0 (R0..R7) overlapped with Slice 1 HMMAs (wait rd_bar 2 -> wr_bar 2)
    S_LDS_128           R0,  R20, 0, CTRL_WR_WAIT(2, 4, 1)
    S_LDS_128           R4,  R22, 0, CTRL_WR(2, 2)

    ; Slice 1: 4 tiles x 4 HMMA.884.F32.F32 steps = 16 HMMAs (wait bar 3 = mask 8)
    SDC_HMMA_4STEP      32, 8,  12, CTRL_WAIT(8, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
    SDC_HMMA_4STEP      40, 8,  14, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_B)
    SDC_HMMA_4STEP      48, 10, 14, CTRL_ALU(2),     (CTRL_ALU(2) | CTRL_REUSE_A)
    SDC_HMMA_4STEP      56, 10, 12, CTRL_ALU(2),     CTRL_RD(3, 2)

    ; Reload Slice 1 (R8..R15) (wait rd_bar 3 -> wr_bar 3)
    S_LDS_128           R8,  R21, 0, CTRL_WR_WAIT(3, 8, 1)
    S_LDS_128           R12, R23, 0, CTRL_WR(3, 2)

    S_IADD3_I           R18, R18, -1, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_BRA               .hmma_loop, PRED_P0, CTRL_ALU(5)

    ; Drain bar 2 | bar 3 (mask 12) + enforce >= 24c TENSOR_LATENCY before reading R32..R63
    S_NOP               CTRL_WAIT_YLD(12, 12)
    S_NOP               CTRL_YLD(12)

.hmma_reduce:
    ; Per-thread bit-exact 64-bit digest (R24:R25) over all 32 FP32 accumulators R32..R63
    S_LOP3_R            R24, R16, R19, LOP3_XOR, CTRL_ALU(1)
    S_IADD3_I           R25, R16, SDC_HASH_C1, RZ, CTRL_ALU(4)

    %assign _p 0
    %rep 16
        %assign _re (32 + _p * 2)
        %assign _ro (33 + _p * 2)
        S_LOP3_R        R24, R24, _re, LOP3_XOR, CTRL_ALU(1)
        S_LOP3_R        R25, R25, _ro, LOP3_XOR, CTRL_ALU(6)
        S_IMAD_I        R24, R24, SDC_HASH_M1, R25, CTRL_ALU(4)
        S_IMAD_I        R25, R25, SDC_HASH_M2, R24, CTRL_ALU(6)
        %assign _p (_p + 1)
    %endrep

    S_SHF_R_U32_I       R26, R24, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R25, 16, CTRL_ALU(4)
    S_LOP3_R            R24, R24, R26, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R25, R25, R27, LOP3_XOR, CTRL_ALU(6)

    ; Barrier before reusing SMEM[0x000..0x3ff] for 128-thread digest reduction
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Each thread stores its 8-byte digest at SMEM[tid * 8] (0 bank conflicts!)
    S_IMAD_I            R26, R16, 8, RZ, CTRL_ALU(6)
    S_STS_64            R26, 0, R24, CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Only thread 0 folds all 128 thread digests, writes out_va[cta_id], and checks golden
    S_ISETP_U32_I       CMP_NE, P0, R16, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    S_MOV_I             R24, 0x243f6a88, CTRL_ALU(1)    ; fixed initial state (lo)
    S_MOV_I             R25, 0x85a308d3, CTRL_ALU(1)    ; fixed initial state (hi)
    S_MOV_I             R26, 0, CTRL_ALU(6)             ; smem byte offset 0..1016

.hmma_fold_lp:
    S_LDS_64            R28, R26, 0, CTRL_WR_RD_WAIT(0, 1, 2, 4)
    S_LOP3_R            R24, R24, R28, LOP3_XOR, CTRL_WAIT(1, 1)
    S_LOP3_R            R25, R25, R29, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_I            R24, R24, SDC_HASH_M1, R25, CTRL_ALU(4)
    S_IMAD_I            R25, R25, SDC_HASH_M2, R24, CTRL_ALU(6)
    S_IADD3_I           R26, R26, 8, RZ, CTRL_WAIT(2, 4)
    S_ISETP_U32_I       CMP_LT, P0, R26, 1024, CTRL_YLD(13)
    S_BRA               .hmma_fold_lp, PRED_P0, CTRL_ALU(5)

    ; Final avalanche on CTA 64-bit digest (R24:R25)
    S_SHF_R_U32_I       R26, R24, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R25, 16, CTRL_ALU(4)
    S_LOP3_R            R24, R24, R26, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R25, R25, R27, LOP3_XOR, CTRL_ALU(6)

    ; Store CTA digest to [out_va + cta_id * 8]
    S_MOV_C0            R0,  0x160, CTRL_ALU(1)         ; out_va_lo
    S_MOV_C0            R1,  0x164, CTRL_ALU(1)         ; out_va_hi
    S_MOV_C0            R2,  0x168, CTRL_ALU(1)         ; golden_va_lo
    S_MOV_C0            R3,  0x16c, CTRL_ALU(1)         ; golden_va_hi
    S_MOV_C0            R4,  0x170, CTRL_ALU(1)         ; err_va_lo
    S_MOV_C0            R5,  0x174, CTRL_ALU(1)         ; err_va_hi
    S_MOV_C0            R6,  0x180, CTRL_ALU(6)         ; flags

    S_IMAD_WIDE_U32_I   R0,  R17, 8, R0, CTRL_ALU(6)
    S_STG_E_64          R0,  0, R24, CTRL_RD(4, 2)

    ; If (flags & 1) == 0, drain bar 4 and exit cleanly (calibration mode)
    S_LOP3_I            R6,  R6, 1, LOP3_AND, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R6, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_WAIT(16, 5)

    ; Compare CTA digest (R24:R25) vs golden [golden_va] (R28:R29)
    S_LDG_E_64          R28, R2, 0, CTRL_WR(0, 4)
    S_LOP3_R            R30, R24, R28, LOP3_XOR, CTRL_WAIT(1, 1)
    S_LOP3_R            R31, R25, R29, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_R            R7,  R30, R31, LOP3_OR,  CTRL_ALU(4)
    S_ISETP_U32_I       CMP_EQ, P0, R7, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_WAIT(16, 5)

    ; Mismatch! Atomic increment [err_va+0] & first-writer latch (old==0)
    S_MOV_I             R8,  1, CTRL_ALU(6)
    SDC_ATOMG_ADD_GPU   R9,  R4, R8, CTRL_WR_RD_WAIT(2, 3, 0, 4)
    S_ISETP_U32_I       CMP_NE, P1, R9, 0, CTRL_WAIT_YLD(12, 13)
    S_EXIT              PRED_P1, CTRL_WAIT(16, 5)

    ; Drain bar 4 (out_va STG) before reusing bar 4; pack u64 off = (cta_id, 0) into R20:R21
    S_MOV_R             R20, R17, CTRL_WAIT(16, 1)
    S_MOV_I             R21, 0,   CTRL_ALU(6)
    S_STG_E_64          R4,  8,  R20, CTRL_RD(4, 1)     ; off_u64 = cta_id
    S_STG_E_64          R4,  16, R28, CTRL_RD(4, 1)     ; exp_u64 = golden
    S_STG_E_64          R4,  24, R24, CTRL_RD(4, 1)     ; got_u64 = digest
    S_STG_E_64          R4,  32, R30, CTRL_RD(4, 2)     ; xor_u64 = xor
    S_EXIT              PRED_PT, CTRL_WAIT(16, 5)

    S_END_KERNEL
    SDC_PAD_256
hw_sdc_sass_end:
