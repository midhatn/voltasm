; SPDX-License-Identifier: MIT
; ============================================================================
; kernels_batch_top20_sm70.asm - Parallel 2-Stage Batched Register-Resident
;   Exact Top-20 Kernel for NVIDIA Volta SM70 (GV100: Tesla V100).
;   Pure NASM -> Native Volta SM70 SASS Machine Code (zero nvcc/ptxas/libc).
;
; k_top20_batch_sm70:
;   Single-pass coalesced register-resident Top-K (K=1..20) extractor with
;   exact strict total order (val DESC, id ASC), matching k_pr7_top20_merge_sm70
;   bit-for-bit (0 ULP, exact IDs, NaN -> -Inf, -Inf with id<0xFFFFFFFF valid,
;   empty/OOB padded with {-Inf, 0xFFFFFFFF}) across ALL B_tot in [1..32]!
;
;   Powers BOTH Stage 1 AND Stage 2 with ZERO global memory re-reads:
;     - Stage 1: grid=(80, B_tot, 1), N=124160, chunk_size=1552, in_id_va=0
;       -> 80 CTAs/row x B_tot rows (exact multiple of 80 SMs!), each thread
;          loads <= 7 coalesced FP32 logits ONCE into R0..R7, extracts exact
;          per-CTA Top-20 into ACT_SK_OFF ([B_tot, 1600] val + id, +0 B VRAM!).
;     - Stage 2: grid=(1, B_tot, 1), N=1600, chunk_size=1600, in_id_va!=0
;       -> each thread loads <= 7 (val, id) pairs ONCE from L2-resident
;          ACT_SK_OFF, extracts exact final Top-20 -> G_CTRL_VA (+SYSMEMBAR).
;
;   Resource budget:
;     - block = 256 (8 warps), regs = 48 (MaxR <= R45, +2 GV100 ITS = 48 ->
;       5 CTAs/SM = 40 warps/SM = 62.5% occupancy!), smem = 0x100 (256 B).
;     - Total slots << 768 (12 KiB L0I$), 0 local spills, 0 SMEM bank conflicts,
;       0 inter-warp SMEM WAR/RAW races (disjoint [0..0x3F] vs [0x40]).
;
;   cbuf0 ABI (0x160..0x190):
;     0x160 u64 out_val_va   ([B, grid_x * K] f32)
;     0x168 u64 out_id_va    ([B, grid_x * K] u32)
;     0x170 u64 in_val_va    ([B, N] f32)
;     0x178 u64 in_id_va     ([B, N] u32; 0 -> implicit idx + vocab_off)
;     0x180 u32 N            (row length; must satisfy chunk_size <= 2048)
;     0x184 u32 K            (top-K in 1..20; 0 -> 20; clamped <= 20)
;     0x188 u32 vocab_off    (added to idx when in_id_va == 0)
;     0x18c u32 grid_x       (CTAs per row; 0 -> 1)
;     0x190 u32 chunk_size   (elements per CTA, <= 2048; 0 -> min(N, 2048))
; ============================================================================

%ifndef T20B_MACROS_DEFINED
%define T20B_MACROS_DEFINED

%define T20B_F32_NEG_INF        0xff800000
%define T20B_INVALID_ID         0xffffffff

%macro T20B_PAD_256 0
    %rep 16
        %if (($ - $$) & 255) != 0
            S_NOP CTRL_YLD(0)
        %endif
    %endrep
%endmacro

; Compare 2 independent pairs in parallel using strict total order (val DESC, id ASC):
;   Pair A: (%1=vA0, %2=idA0) vs (%3=vA1, %4=idA1) -> (%5=dst_vA, %6=dst_idA) using P0, P1
;   Pair B: (%7=vB0, %8=idB0) vs (%9=vB1, %10=idB1) -> (%11=dst_vB, %12=dst_idB) using P2, P3
; Note: NaN is already sanitized to -Inf on load -> v0, v1 are never NaN!
%macro T20B_MAX2_PAIR 12
    S_FSETP_R           CMP_GT, P0, %1, %3, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P1, %1, %3, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P2, %7, %9, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P3, %7, %9, CTRL_YLD(11)        ; P1 gap = 13c >= 12c
    S_ISETP_U32_R       CMP_LT, P0, %2, %4, CTRL_ALU(1), PRED_P1 ; P3 gap = 12c >= 12c
    S_ISETP_U32_R       CMP_LT, P2, %8, %10, CTRL_YLD(12), PRED_P3 ; P0/P2 -> SEL >= 12c!
    S_SEL_R             %5,  %1, %3, P0, CTRL_ALU(1)
    S_SEL_R             %6,  %2, %4, P0, CTRL_ALU(1)
    S_SEL_R             %11, %7, %9, P2, CTRL_ALU(1)
    S_SEL_R             %12, %8, %10, P2, CTRL_ALU(6)
%endmacro

; Compare 1 pair using strict total order (val DESC, id ASC):
;   (%1=v0, %2=id0) vs (%3=v1, %4=id1) -> (%5=dst_v, %6=dst_id) using P0, P1
%macro T20B_MAX2_ONE 6
    S_FSETP_R           CMP_GT, P0, %1, %3, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P1, %1, %3, CTRL_YLD(12)        ; P1 gap = 12c
    S_ISETP_U32_R       CMP_LT, P0, %2, %4, CTRL_YLD(13), PRED_P1 ; P0 gap = 13c
    S_SEL_R             %5, %1, %3, P0, CTRL_ALU(1)
    S_SEL_R             %6, %2, %4, P0, CTRL_ALU(6)
%endmacro

; Single warp-butterfly reduction step (distance = %1) on (R16=v, R17=id) -> (R16, R17)
%macro T20B_WARP_STEP 1
    S_SHFL_BFLY         R18, R16, %1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R17, %1, CTRL_WR(1, 4)
    S_FSETP_R           CMP_GT, P0, R18, R16, CTRL_WAIT(3, 1)
    S_FSETP_R           CMP_EQ, P1, R18, R16, CTRL_YLD(12)
    S_ISETP_U32_R       CMP_LT, P0, R19, R17, CTRL_YLD(13), PRED_P1
    S_SEL_R             R16, R18, R16, P0, CTRL_ALU(1)
    S_SEL_R             R17, R19, R17, P0, CTRL_ALU(6)
%endmacro

%endif ; T20B_MACROS_DEFINED

global k_top20_batch_sm70

; ============================================================================
; KERNEL: k_top20_batch_sm70
;   grid=(grid_x, B, 1), block=256 (8w), regs=48 (MaxR<=R45), smem=0x100
; ============================================================================
align 256
k_top20_batch_sm70:
    S_S2R               R20, SR_TID_X,   CTRL_WR(0, 1)          ; tid (0..255) (E)
    S_S2R               R21, SR_LANEID,  CTRL_WR(1, 1)          ; lane (0..31) (O)
    S_S2R               R30, SR_CTAID_X, CTRL_WR(2, 1)          ; cta_x (E)
    S_S2R               R31, SR_CTAID_Y, CTRL_WR(3, 1)          ; b (0..B-1) (O)

    ; Initialize 8 local register slots (R0..R7 = -Inf, R8..R15 = 0xFFFFFFFF)
    %assign _t20i 0
    %rep 8
        S_MOV_I         _t20i, T20B_F32_NEG_INF, CTRL_ALU(1)
        S_MOV_I         (_t20i + 8), T20B_INVALID_ID, CTRL_ALU(1)
        %assign _t20i (_t20i + 1)
    %endrep

    S_MOV_C0            R24, 0x160, CTRL_ALU(1)                 ; out_val_va lo
    S_MOV_C0            R25, 0x164, CTRL_ALU(1)                 ; out_val_va hi
    S_MOV_C0            R26, 0x168, CTRL_ALU(1)                 ; out_id_va lo
    S_MOV_C0            R27, 0x16c, CTRL_ALU(1)                 ; out_id_va hi
    S_MOV_C0            R32, 0x170, CTRL_ALU(1)                 ; in_val_va lo
    S_MOV_C0            R33, 0x174, CTRL_ALU(1)                 ; in_val_va hi
    S_MOV_C0            R34, 0x178, CTRL_ALU(1)                 ; in_id_va lo
    S_MOV_C0            R35, 0x17c, CTRL_ALU(1)                 ; in_id_va hi
    S_MOV_C0            R36, 0x180, CTRL_ALU(1)                 ; N (E)
    S_MOV_C0            R23, 0x184, CTRL_ALU(1)                 ; K (O)
    S_MOV_C0            R37, 0x188, CTRL_ALU(1)                 ; vocab_off (O)
    S_MOV_C0            R38, 0x18c, CTRL_ALU(1)                 ; grid_x (E)
    S_MOV_C0            R39, 0x190, CTRL_ALU(6)                 ; chunk_size (O)

    ; Sanitize K (0 -> 20, clamp <= 20), grid_x (0 -> 1), chunk_size (0 -> min(N, 2048))
    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R38, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R39, 0, CTRL_YLD(12)
    S_SEL_I             R23, R23, 20, P0, CTRL_ALU(1)
    S_SEL_I             R38, R38, 1,  P1, CTRL_ALU(1)
    S_SEL_R             R39, R39, R36, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LE, P0, R23, 20, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LE, P1, R39, 2048, CTRL_YLD(12)
    S_SEL_I             R23, R23, 20, P0, CTRL_ALU(1)           ; K in [1..20]
    S_SEL_I             R39, R39, 2048, P1, CTRL_ALU(1)         ; chunk_size <= 2048

    ; P6 = (in_id_va != 0) (CTA-uniform!); initialize P1 = FALSE so Stage 1 (P6=0) never fires id LDG!
    S_LOP3_R            R40, R34, R35, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P6, R40, 0, CTRL_WAIT(15, 1)    ; wait S2R(0..3)
    S_ISETP_U32_R       CMP_NE, P1, RZ, RZ, CTRL_ALU(6)         ; P1 = FALSE (safe when P6 == 0)

    ; warp_id (R22) = tid >> 5
    S_SHF_R_U32_I       R22, R20, 5, CTRL_ALU(1)

    ; Output base pointers: out_va + ((b * grid_x + cta_x) * K) * 4
    ; Parity: R31(O), R38(E), R30(E) -> 1O + 2E = 0 bank notes
    S_IMAD_R            R40, R31, R38, R30, CTRL_ALU(6)
    S_IMAD_R            R40, R40, R23, RZ,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R40, 4, R24, CTRL_ALU(1)           ; out_val_ptr
    S_IMAD_WIDE_U32_I   R26, R40, 4, R26, CTRL_ALU(1)           ; out_id_ptr

    ; Input row base pointers: in_va + (b * N) * 4
    S_IMAD_R            R41, R31, R36, RZ, CTRL_ALU(6)          ; b * N
    S_IMAD_WIDE_U32_I   R32, R41, 4, R32, CTRL_ALU(1)           ; row_val_va
    S_IMAD_WIDE_U32_I   R34, R41, 4, R34, CTRL_ALU(1)           ; row_id_va

    ; Chunk bounds: start = cta_x * chunk_size; end = min(start + chunk_size, N) (uses P0, preserves P6!)
    S_IMAD_R            R30, R30, R39, RZ, CTRL_ALU(6)          ; start (E)
    S_IADD3_R           R31, R30, R39, RZ, CTRL_ALU(6)          ; start + chunk_size (O)
    S_ISETP_U32_R       CMP_LT, P0, R31, R36, CTRL_YLD(13)      ; P0 = (start + chunk_size < N)
    S_SEL_R             R31, R31, R36, P0, CTRL_ALU(6)          ; end = min(..., N) (O)

    ; ---- Single-pass coalesced load burst (8 slots -> R0..R7 vals, R8..R15 ids) ----
    ; All 8 LDGs overlap in flight on bar 0 (vals) & bar 1 (ids); bar 2 tracks addr pairs R42:43 & R38:39.
    S_IADD3_R           R40, R30, R20, RZ, CTRL_ALU(6)          ; idx = start + tid (E)
    %assign _t20j 0
    %rep 8
        %if _t20j == 0
            S_ISETP_U32_R CMP_LT, P0, R40, R31, CTRL_ALU(1)     ; P0 = (idx < end)
        %else
            S_ISETP_U32_R CMP_LT, P0, R40, R31, CTRL_WAIT(4, 1) ; wait bar 2 before modifying P0/P1/R42:43/R38:39!
        %endif
        S_ISETP_U32_R   CMP_LT, P1, R40, R31, CTRL_ALU(1), PRED_P6 ; P1 = P6 ? (idx < end) : FALSE
        S_IADD3_R       R41, R40, R37, RZ, CTRL_ALU(1), PRED_NP6 ; Stage 1: implicit id = idx + vocab_off
        S_IMAD_WIDE_U32_I R42, R40, 4, R32, CTRL_ALU(1)         ; &row_val[idx]
        S_IMAD_WIDE_U32_I R38, R40, 4, R34, CTRL_YLD(10)        ; &row_id[idx]; P0>=13c, P1>=12c, R41>=11c!
        S_SEL_R         (_t20j + 8), R41, (_t20j + 8), P0, CTRL_ALU(1), PRED_NP6 ; Stage 1 only (0 WAW w/ LDG!)
        S_LDG_E         _t20j,       R42, 0, CTRL_WR_RD_WAIT(0, 2, 0, 1), PRED_P0
        S_LDG_E         (_t20j + 8), R38, 0, CTRL_WR_RD_WAIT(1, 2, 0, 2), PRED_P1
        %if _t20j < 7
            S_IADD3_I   R40, R40, 256, RZ, CTRL_ALU(6)          ; idx += 256
        %endif
        %assign _t20j (_t20j + 1)
    %endrep

    ; Wait ALL global loads (bar 0 + bar 1 + bar 2 = mask 7) ONCE!
    S_MOV_I             R42, T20B_F32_NEG_INF, CTRL_WAIT(7, 6)

    ; Sanitize NaN (v != v -> -Inf) and invalid Stage-2 sentinels (id == 0xFFFFFFFF -> -Inf)
    %assign _t20s 0
    %rep 8
        S_FSETP_R       CMP_EQ, P0, _t20s, _t20s, CTRL_ALU(1)           ; P0 = !isNaN(v)
        S_ISETP_U32_I   CMP_NE, P1, (_t20s + 8), T20B_INVALID_ID, CTRL_YLD(12) ; P1 = (id != 0xFFFFFFFF)
        S_SEL_R         _t20s, _t20s, R42, P0, CTRL_ALU(6)
        S_SEL_R         _t20s, _t20s, R42, P1, CTRL_ALU(1)
        %assign _t20s (_t20s + 1)
    %endrep

    S_MOV_I             R28, 0, CTRL_ALU(6)                     ; k = 0

    ; ========================================================================
    ; Register-Resident Top-K Extraction Loop (K <= 20 iterations, 0 HBM2 reads!)
    ; ========================================================================
.t20b_klp:
    ; 1. 3-level binary tree max over thread's 8 register pairs (R0..R7, R8..R15) -> (R16, R17)
    T20B_MAX2_PAIR      R0,  R8,  R1,  R9,  R30, R31, R2,  R10, R3,  R11, R32, R33
    T20B_MAX2_PAIR      R4,  R12, R5,  R13, R34, R35, R6,  R14, R7,  R15, R36, R37
    T20B_MAX2_PAIR      R30, R31, R32, R33, R30, R31, R34, R35, R36, R37, R34, R35
    T20B_MAX2_ONE       R30, R31, R34, R35, R16, R17

    ; 2. 5-step warp reduction -> all 32 lanes hold warp best in (R16, R17)
    T20B_WARP_STEP      16
    T20B_WARP_STEP      8
    T20B_WARP_STEP      4
    T20B_WARP_STEP      2
    T20B_WARP_STEP      1

    ; 3. Lane 0 of each warp writes (R16, R17) -> SMEM[0x00..0x3F], BAR.SYNC #1
    S_SHL_I             R38, R22, 2, CTRL_ALU(1)                ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_YLD(13)        ; lane == 0?
    S_STS               R38, 0x0000, R16, CTRL_RD(5, 1), PRED_P0
    S_STS               R38, 0x0020, R17, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; 4. Warp 0 reduces 8 warps -> CTA winner (R16, R17), writes global out[k] & SMEM[0x40]
    S_ISETP_U32_I       CMP_EQ, P0, R22, 0, CTRL_YLD(13)        ; warp_id == 0?
    S_BRA               .t20b_bcast, PRED_NP0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_LT, P1, R21, 8, CTRL_ALU(1)         ; lane < 8?
    S_MOV_I             R16, T20B_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R17, T20B_INVALID_ID, CTRL_ALU(1)
    S_SHL_I             R38, R21, 2, CTRL_YLD(11)               ; P1 >= 12c!
    S_LDS               R16, R38, 0x0000, CTRL_WR(0, 1), PRED_P1
    S_LDS               R17, R38, 0x0020, CTRL_WR(1, 2), PRED_P1
    S_NOP               CTRL_WAIT(3, 1)

    T20B_WARP_STEP      4
    T20B_WARP_STEP      2
    T20B_WARP_STEP      1

    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_YLD(13)        ; tid == 0?
    S_BRA               .t20b_bcast, PRED_NP0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R40, R28, 4, R24, CTRL_ALU(1)           ; &out_val[k]
    S_IMAD_WIDE_U32_I   R42, R28, 4, R26, CTRL_ALU(6)           ; &out_id[k]
    S_STG_E             R40, 0, R16, CTRL_RD(5, 1)
    S_STG_E             R42, 0, R17, CTRL_RD(5, 1)
    S_STS               RZ, 0x0040, R17, CTRL_RD(5, 2)          ; broadcast win_id -> SMEM[0x40]
    S_NOP               CTRL_WAIT(32, 1)

.t20b_bcast:
    ; BAR.SYNC #2: guarantees Warp 0 finished reading [0..0x3F] and wrote win_id to [0x40]
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_I           R28, R28, 1, RZ, CTRL_ALU(6)            ; k++
    S_ISETP_U32_R       CMP_GE, P0, R28, R23, CTRL_YLD(13)      ; k >= K?
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Read win_id from SMEM[0x40] (wait bar 0 BEFORE next BAR.SYNC #1 -> 0 WAR on [0x40]!)
    S_LDS               R29, RZ, 0x0040, CTRL_WR(0, 2)
    S_MOV_I             R42, T20B_F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R43, T20B_INVALID_ID, CTRL_WAIT(1, 6)   ; wait bar 0!

    ; Knock out the winning slot (where id[j] == win_id) -> (-Inf, 0xFFFFFFFF)
    %assign _t20k 0
    %rep 8
        S_ISETP_U32_R   CMP_EQ, P0, (_t20k + 8), R29, CTRL_YLD(13)
        S_SEL_R         _t20k,       R42, _t20k,       P0, CTRL_ALU(1)
        S_SEL_R         (_t20k + 8), R43, (_t20k + 8), P0, CTRL_ALU(6)
        %assign _t20k (_t20k + 1)
    %endrep

    S_BRA               .t20b_klp, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    T20B_PAD_256
