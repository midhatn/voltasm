; ============================================================================
; kernels_gemm_f16_128x128_sm70.asm - CUTLASS-Style 128x128x32 8-Warp Pure-FP16
;                                     Volta SM70 (GV100) HMMA.884 Tensor Core GEMM
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; Architecture (inspired by CUTLASS volta_h884gemm_128x128_tn):
;   - Tile:  BM = 128 (W rows M, multiple of 128), BN = 128 (X tokens B), BK = 32
;   - CTA:   256 threads = 8 warps = 2(M) x 4(N) warp grid:
;              warp_m = warp_id & 1  (0..1 -> 64 W rows = W0, W1, W2, W3)
;              warp_n = warp_id >> 1 (0..3 -> 32 X rows = X0, X1)
;              Each warp owns 2x4 = 8 subtiles (16x16) = 64 FP32 accs (R60..R123)
;   - Regs:  128 (max_R = 124 -> 124 + 3 = 127 <= 128 Volta limit; 2 CTAs/SM!)
;   - SMEM:  32 KB (0x8000), 2 double-buffered stages of 16 KB (0x4000) each:
;              Stage s: +0x0000..+0x1FFF smem_W[128][32] f16 (XOR swizzled, 0 bank conflicts)
;                       +0x2000..+0x3FFF smem_X[128][32] f16 (XOR swizzled, 0 bank conflicts)
;              Requires Volta 64 KB SMEM carveout (smem_cfg = 0x11) for 2 CTAs/SM!
;   - Pipeline:
;       * Global prefetch: 2x LDG.E.128 (W, bar 0) + 2x LDG.E.128 (X, bar 4)
;         100% overlapped with 256 HMMA.884 instructions per BK=32 stage!
;       * Shared-to-reg: Double-buffered X (R0..R7 / R8..R15) + ping-pong
;         W pairs (W_a=R16..R23 / W_b=R24..R31) -> every LDS.128 is 100%
;         overlapped with 32 Gray-code .reuse HMMA.884 instructions!
;   - Epilogue: Direct coalesced 8x STG.E.64 (256B/warp/row, 0 SMEM transpose!)
;   - L2 Swizzle: swizzle_xy=1 sets ctaid.x=bn (0..ceil(B/128)-1), ctaid.y=bm
;                 so all N-tiles sharing the same W rows hit L2 simultaneously!
;
; cbuf0 ABI (identical to k_gemm_f16_64x64_sm70!):
;   0x160 u64 Y_va           [B, ldY] f32 row-major
;   0x168 u64 W_f16_va       [M, K] f16 row-major (M multiple of 128)
;   0x170 u64 X_f16_va       [B, K] f16 row-major
;   0x178 u64 state_va       ([+16] = u32 batch_B)
;   0x180 u32 M              (multiple of 128)
;   0x184 u32 K              (multiple of 64)
;   0x188 u32 W_row_stride   (= K * 2 bytes)
;   0x18c u32 add_res        (0=store, non-zero=Y += acc)
;   0x190 u32 ldY            (0 -> M, else row stride in floats)
;   0x194 u32 swizzle_xy     (0 -> ctaid.x=bm, ctaid.y=bn; 1 -> swapped for 4x L2 W reuse!)
; ============================================================================

global k_gemm_f16_128x128_sm70

; Execute 32 HMMA.884 (2 K4 steps x 4 subtiles x 4 steps) in Gray-code .reuse order!
; args: x_base (0 or 8), w_base (16 or 24), acc00, acc01, acc10, acc11,
;       wait_mask, end_bar_mode (0=rd_bar, 1=wr_bar), end_bar
%macro EMIT_128_HMMA_32 9
    %assign _ki 0
    %rep 2
        %assign _ax0 (%1 + 2*_ki)
        %assign _ax1 (%1 + 4 + 2*_ki)
        %assign _bw0 (%2 + 2*_ki)
        %assign _bw1 (%2 + 4 + 2*_ki)
        %if _ki == 0
            EMIT_VOLTA_HMMA_4STEP %3, _ax0, _bw0, CTRL_WAIT(%7, 2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %else
            EMIT_VOLTA_HMMA_4STEP %3, _ax0, _bw0, CTRL_ALU(2),      (CTRL_ALU(2) | CTRL_REUSE_A)
        %endif
        EMIT_VOLTA_HMMA_4STEP %4, _ax0, _bw1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_B)
        EMIT_VOLTA_HMMA_4STEP %6, _ax1, _bw1, CTRL_ALU(2), (CTRL_ALU(2) | CTRL_REUSE_A)
        %if _ki == 1
            %if %8 == 0
                EMIT_VOLTA_HMMA_4STEP %5, _ax1, _bw0, CTRL_ALU(2), CTRL_RD(%9, 2)
            %else
                EMIT_VOLTA_HMMA_4STEP %5, _ax1, _bw0, CTRL_ALU(2), CTRL_WR(%9, 2)
            %endif
        %else
            EMIT_VOLTA_HMMA_4STEP %5, _ax1, _bw0, CTRL_ALU(2), CTRL_ALU(2)
        %endif
        %assign _ki (_ki + 1)
    %endrep
%endmacro

; Full BK=32 compute macro on SMEM Stage (%1 = 0x0000 or 0x4000): 256 HMMA.884!
; Uses R0..R31 (frags), R54..R57 (LDS offsets, restored at end), bars 1, 2, 3.
; Preserves R32..R53, R58..R124, P0..P3 completely!
%macro EMIT_VOLTA_HMMA_128x128_BK32 1
    ; --- Slice 0 (k=0..7): load X_even(R0,R4) & W_a(R16,R20) -> bar 2, W_b(R24,R28) -> bar 1 ---
    S_LDS_128 R0,  R54, (%1 + 0x000), CTRL_WR(2, 1)
    S_LDS_128 R4,  R54, (%1 + 0x400), CTRL_WR(2, 1)
    S_LDS_128 R16, R56, (%1 + 0x000), CTRL_WR(2, 1)
    S_LDS_128 R20, R56, (%1 + 0x400), CTRL_WR(2, 1)
    S_LDS_128 R24, R56, (%1 + 0x800), CTRL_WR(1, 1)
    S_LDS_128 R28, R56, (%1 + 0xC00), CTRL_WR(1, 2)

    ; Half 0A: X_even * W_a -> (60, 68, 92, 100), wait bar 2, release W_a via rd_bar 2
    EMIT_128_HMMA_32 0, 16, 60, 68, 92, 100, 4, 0, 2

    ; Prefetch Slice 1 (k=8..15): X_odd(R8,R12) -> bar 3, W_a(R16,R20) wait bar 2 -> bar 3!
    S_LDS_128 R8,  R55, (%1 + 0x000), CTRL_WR(3, 1)
    S_LDS_128 R12, R55, (%1 + 0x400), CTRL_WR(3, 1)
    S_LDS_128 R16, R57, (%1 + 0x000), CTRL_WR_WAIT(3, 4, 1)
    S_LDS_128 R20, R57, (%1 + 0x400), CTRL_WR(3, 2)

    ; Half 0B: X_even * W_b -> (76, 84, 108, 116), wait bar 1, release X_even & W_b via rd_bar 1
    EMIT_128_HMMA_32 0, 24, 76, 84, 108, 116, 2, 0, 1

    ; --- Slice 1 (k=8..15): load W_b(R24,R28) wait bar 1 -> bar 1 ---
    S_NOP     CTRL_WAIT(2, 1)
    S_LDS_128 R24, R57, (%1 + 0x800), CTRL_WR(1, 1)
    S_LDS_128 R28, R57, (%1 + 0xC00), CTRL_WR(1, 2)

    ; Half 1A: X_odd * W_a -> (60, 68, 92, 100), wait bar 3, release W_a via rd_bar 3
    EMIT_128_HMMA_32 8, 16, 60, 68, 92, 100, 8, 0, 3

    ; Flip LDS offsets XOR 32 -> now R54/R56 = k=16..23, R55/R57 = k=24..31!
    S_LOP3_I  R54, R54, 32, LOP3_XOR, CTRL_WAIT(14, 1)
    S_LOP3_I  R55, R55, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I  R56, R56, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I  R57, R57, 32, LOP3_XOR, CTRL_ALU(6)

    ; Prefetch Slice 2 (k=16..23): X_even(R0,R4) -> bar 2, W_a(R16,R20) wait bar 3 -> bar 2!
    S_LDS_128 R0,  R54, (%1 + 0x000), CTRL_WR(2, 1)
    S_LDS_128 R4,  R54, (%1 + 0x400), CTRL_WR(2, 1)
    S_LDS_128 R16, R56, (%1 + 0x000), CTRL_WR_WAIT(2, 8, 1)
    S_LDS_128 R20, R56, (%1 + 0x400), CTRL_WR(2, 2)

    ; Half 1B: X_odd * W_b -> (76, 84, 108, 116), wait bar 1, release X_odd & W_b via rd_bar 1
    EMIT_128_HMMA_32 8, 24, 76, 84, 108, 116, 2, 0, 1

    ; --- Slice 2 (k=16..23): load W_b(R24,R28) wait bar 1 -> bar 1 ---
    S_NOP     CTRL_WAIT(2, 1)
    S_LDS_128 R24, R56, (%1 + 0x800), CTRL_WR(1, 1)
    S_LDS_128 R28, R56, (%1 + 0xC00), CTRL_WR(1, 2)

    ; Half 2A: X_even * W_a -> (60, 68, 92, 100), wait bar 2, release W_a via rd_bar 2
    EMIT_128_HMMA_32 0, 16, 60, 68, 92, 100, 4, 0, 2

    ; Prefetch Slice 3 (k=24..31): X_odd(R8,R12) -> bar 3, W_a(R16,R20) wait bar 2 -> bar 3!
    S_LDS_128 R8,  R55, (%1 + 0x000), CTRL_WR(3, 1)
    S_LDS_128 R12, R55, (%1 + 0x400), CTRL_WR(3, 1)
    S_LDS_128 R16, R57, (%1 + 0x000), CTRL_WR_WAIT(3, 4, 1)
    S_LDS_128 R20, R57, (%1 + 0x400), CTRL_WR(3, 2)

    ; Half 2B: X_even * W_b -> (76, 84, 108, 116), wait bar 1, release X_even & W_b via rd_bar 1
    EMIT_128_HMMA_32 0, 24, 76, 84, 108, 116, 2, 0, 1

    ; --- Slice 3 (k=24..31): load W_b(R24,R28) wait bar 1 -> bar 1 ---
    S_NOP     CTRL_WAIT(2, 1)
    S_LDS_128 R24, R57, (%1 + 0x800), CTRL_WR(1, 1)
    S_LDS_128 R28, R57, (%1 + 0xC00), CTRL_WR(1, 2)

    ; Half 3A: X_odd * W_a -> (60, 68, 92, 100), wait bar 3, release W_a via rd_bar 3
    EMIT_128_HMMA_32 8, 16, 60, 68, 92, 100, 8, 0, 3

    ; Restore LDS offsets XOR 32 -> back to k=0..7 & k=8..15 for next BK=32!
    S_LOP3_I  R54, R54, 32, LOP3_XOR, CTRL_WAIT(14, 1)
    S_LOP3_I  R55, R55, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I  R56, R56, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I  R57, R57, 32, LOP3_XOR, CTRL_ALU(2)

    ; Half 3B: X_odd * W_b -> (76, 84, 108, 116), wait bar 1, wr_bar 1 to fence all accumulators!
    EMIT_128_HMMA_32 8, 24, 76, 84, 108, 116, 2, 1, 1
    S_NOP     CTRL_WAIT(14, 1)                              ; wait bars 1+2+3
%endmacro

%macro EMIT_128_LOAD_WX 0
    S_LDG_E_128         R32, R48, 0,  CTRL_WR(0, 1)         ; W[0..7]
    S_LDG_E_128         R36, R48, 16, CTRL_WR(0, 1)         ; W[8..15]
    S_LDG_E_128         R40, R50, 0,  CTRL_WR(4, 1), PRED_P0 ; X[0..7]
    S_LDG_E_128         R44, R50, 16, CTRL_WR(4, 2), PRED_P0 ; X[8..15]
%endmacro

%macro EMIT_128_STORE_WX 1
    ; arg: stage_off (0x0000 or 0x4000)
    ; Wait global W(bar 0) + X(bar 4) + prev STS(bar 5) = mask 49 before mutating pointers or R40..R47!
    S_IMAD_WIDE_U32_I   R48, R124, 64, R48, CTRL_WAIT(49, 1)
    S_IMAD_WIDE_U32_I   R50, R124, 64, R50, CTRL_ALU(1)
    S_MOV_I             R40, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R41, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R42, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R43, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R44, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R45, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R46, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R47, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R52, (%1 + 0x0000), R32, CTRL_RD(5, 1)
    S_STS_128           R53, (%1 + 0x0000), R36, CTRL_RD(5, 1)
    S_STS_128           R52, (%1 + 0x2000), R40, CTRL_RD(5, 1)
    S_STS_128           R53, (%1 + 0x2000), R44, CTRL_RD(5, 2)
%endmacro

; Epilogue helper for 1 row of b (8x STG.E.64 = 64 floats across W0..W3!)
%macro EMIT_128_EP_ROW 6
    ; args: lbl, b_off, acc_w0, acc_w1, acc_w2, acc_w3
    S_IADD3_I           R26, R22, %2, RZ, CTRL_ALU(6)       ; b_glob
    S_ISETP_U32_R       CMP_LT, P0, R26, R18, CTRL_YLD(13)
    S_BRA               .%1_skip, PRED_NP0, CTRL_ALU(5)

    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; b_glob * ldY
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_WAIT(32, 6)  ; wait prev STG bar 5!
    S_BRA               .%1_st, PRED_NP5, CTRL_ALU(5)

    ; Optional add_res (P5)
    S_LDG_E_64          R32, R28, 0,   CTRL_WR(0, 1)
    S_LDG_E_64          R34, R28, 16,  CTRL_WR(0, 1)
    S_LDG_E_64          R36, R28, 64,  CTRL_WR(1, 1)
    S_LDG_E_64          R38, R28, 80,  CTRL_WR(1, 1)
    S_LDG_E_64          R40, R28, 128, CTRL_WR(2, 1)
    S_LDG_E_64          R42, R28, 144, CTRL_WR(2, 1)
    S_LDG_E_64          R44, R28, 192, CTRL_WR(3, 1)
    S_LDG_E_64          R46, R28, 208, CTRL_WR(3, 4)
    S_FADD_R            (%3+0), (%3+0), R32, CTRL_WAIT(1, 1)
    S_FADD_R            (%3+1), (%3+1), R33, CTRL_ALU(1)
    S_FADD_R            (%3+4), (%3+4), R34, CTRL_ALU(1)
    S_FADD_R            (%3+5), (%3+5), R35, CTRL_ALU(1)
    S_FADD_R            (%4+0), (%4+0), R36, CTRL_WAIT(2, 1)
    S_FADD_R            (%4+1), (%4+1), R37, CTRL_ALU(1)
    S_FADD_R            (%4+4), (%4+4), R38, CTRL_ALU(1)
    S_FADD_R            (%4+5), (%4+5), R39, CTRL_ALU(1)
    S_FADD_R            (%5+0), (%5+0), R40, CTRL_WAIT(4, 1)
    S_FADD_R            (%5+1), (%5+1), R41, CTRL_ALU(1)
    S_FADD_R            (%5+4), (%5+4), R42, CTRL_ALU(1)
    S_FADD_R            (%5+5), (%5+5), R43, CTRL_ALU(1)
    S_FADD_R            (%6+0), (%6+0), R44, CTRL_WAIT(8, 1)
    S_FADD_R            (%6+1), (%6+1), R45, CTRL_ALU(1)
    S_FADD_R            (%6+4), (%6+4), R46, CTRL_ALU(1)
    S_FADD_R            (%6+5), (%6+5), R47, CTRL_ALU(6)
.%1_st:
    S_STG_E_64          R28, 0,   (%3+0), CTRL_RD(5, 1)
    S_STG_E_64          R28, 16,  (%3+4), CTRL_RD(5, 1)
    S_STG_E_64          R28, 64,  (%4+0), CTRL_RD(5, 1)
    S_STG_E_64          R28, 80,  (%4+4), CTRL_RD(5, 1)
    S_STG_E_64          R28, 128, (%5+0), CTRL_RD(5, 1)
    S_STG_E_64          R28, 144, (%5+4), CTRL_RD(5, 1)
    S_STG_E_64          R28, 192, (%6+0), CTRL_RD(5, 1)
    S_STG_E_64          R28, 208, (%6+4), CTRL_RD(5, 4)
.%1_skip:
%endmacro

align 256
k_gemm_f16_128x128_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    ; Zero all 64 FP32 accumulators (R60..R123) while S2R resolves!
    %assign _ai 60
    %rep 64
        S_MOV_I         _ai, F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_C0            R4,  0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R15, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; W_row_stride (= K*2)
    S_MOV_C0            R12, 0x194, CTRL_ALU(6)             ; swizzle_xy
    S_LDG_E             R6,  R4, 16, CTRL_WR(4, 1)          ; batch_B (bar 4)
    S_MOV_I             R124, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R12, 0, CTRL_YLD(13)

    ; Optional swizzle_xy: when P1 != 0, bm = ctaid.y, bn = ctaid.x!
    S_MOV_R             R12, R1, CTRL_WAIT(15, 6)
    S_SEL_R             R1, R2, R12, P1, CTRL_ALU(1)        ; bm_idx
    S_SEL_R             R2, R12, R2, P1, CTRL_ALU(6)        ; bn_idx

    ; Global load mapping: row_ld (0..127) = tid >> 1, half (0..1) = tid & 1
    S_SHF_R_U32_I       R13, R0, 1, CTRL_ALU(1)
    S_LOP3_I            R14, R0, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R17, R1, 128, R13, CTRL_ALU(1)      ; m_row = bm*128 + row_ld
    S_IMAD_I            R18, R2, 128, R13, CTRL_ALU(6)      ; b_row = bn*128 + row_ld
    S_ISETP_U32_R       CMP_LT, P0, R18, R6, CTRL_WAIT(16, 2) ; P0 = (b_row < B)

    ; W_ptr (R48:R49) = W_f16_va + m_row * W_row_stride + half * 32
    S_MOV_C0            R48, 0x168, CTRL_ALU(1)
    S_MOV_C0            R49, 0x16c, CTRL_ALU(1)
    S_SHL_I             R19, R14, 5, CTRL_ALU(6)            ; half * 32 bytes
    S_IMAD_WIDE_U32_R   R48, R17, R16, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R19, 1, R48, CTRL_ALU(1)

    ; X_ptr (R50:R51) = X_f16_va + (b_row * K + half * 16) * 2
    S_MOV_C0            R50, 0x170, CTRL_ALU(1)
    S_MOV_C0            R51, 0x174, CTRL_ALU(1)
    S_SHL_I             R19, R14, 4, CTRL_ALU(6)            ; half * 16 elems
    S_IMAD_R            R19, R18, R15, R19, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R19, 2, R50, CTRL_ALU(1)

    ; XOR-swizzled SMEM store offsets (R52, R53) — shared for smem_W (+0) & smem_X (+0x2000)!
    S_SHF_R_U32_I       R20, R13, 1, CTRL_ALU(1)
    S_SHL_I             R21, R14, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R21, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R52, R13, 64, R20, CTRL_ALU(6)
    S_LOP3_I            R53, R52, 16, LOP3_XOR, CTRL_ALU(1)

    ; Warp coords: warp_m = warp_id & 1 (0..1), warp_n = warp_id >> 1 (0..3)
    S_SHF_R_U32_I       R22, R0, 5, CTRL_ALU(6)             ; warp_id (0..7)
    S_LOP3_I            R23, R22, 1, LOP3_AND, CTRL_ALU(1)  ; warp_m (0..1)
    S_SHF_R_U32_I       R24, R22, 1, CTRL_ALU(6)            ; warp_n (0..3)

    ; Volta HMMA.884 lane mapping (6c safe stalls!)
    S_LOP3_I            R25, R3, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R3, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R3, 4, CTRL_ALU(6)
    S_LOP3_I            R26, R26, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R29, R28, 4, R25, CTRL_ALU(1)
    S_IMAD_I            R30, R28, 4, R25, CTRL_ALU(6)
    S_IMAD_I            R29, R26, 8, R29, CTRL_ALU(1)       ; row_X (0..15)
    S_IMAD_I            R30, R27, 8, R30, CTRL_ALU(6)       ; row_W (0..15)

    ; smem_X LDS offsets (R54 = k0, R55 = k1 = R54 ^ 16)
    S_SHF_R_U32_I       R31, R29, 1, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I            R31, R29, 64, R31, CTRL_ALU(6)
    S_IMAD_I            R54, R24, 0x800, R31, CTRL_ALU(6)
    S_IADD3_I           R54, R54, 0x2000, RZ, CTRL_ALU(6)
    S_LOP3_I            R55, R54, 16, LOP3_XOR, CTRL_ALU(1)

    ; smem_W LDS offsets (R56 = k0, R57 = k1 = R56 ^ 16)
    S_SHF_R_U32_I       R31, R30, 1, CTRL_ALU(6)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I            R31, R30, 64, R31, CTRL_ALU(6)
    S_IMAD_I            R56, R23, 0x1000, R31, CTRL_ALU(6)
    S_LOP3_I            R57, R56, 16, LOP3_XOR, CTRL_ALU(1)

    ; k_iters (R58) = (K >> 5) - 2, k_ctr (R59) = 0
    S_SHF_R_U32_I       R58, R15, 5, CTRL_ALU(6)
    S_IADD3_I           R58, R58, -2, RZ, CTRL_ALU(1)
    S_MOV_I             R59, 0, CTRL_ALU(6)

    ; Prologue: load K-step 0 into Stage 0 (+0x0000)
    EMIT_128_LOAD_WX
    EMIT_128_STORE_WX   0x0000
    S_BAR_SYNC          CTRL_WAIT(32, 6)

.g128_lp:
    ; Stage 0 compute (256 HMMA) overlapped with Stage 1 global load!
    EMIT_128_LOAD_WX
    EMIT_VOLTA_HMMA_128x128_BK32 0x0000
    EMIT_128_STORE_WX   0x4000
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Check if more pairs remain (R59 < R58)
    S_ISETP_U32_R       CMP_LT, P3, R59, R58, CTRL_YLD(13)
    S_BRA               .g128_tail, PRED_NP3, CTRL_ALU(5)

    ; Stage 1 compute (256 HMMA) overlapped with next Stage 0 global load!
    EMIT_128_LOAD_WX
    EMIT_VOLTA_HMMA_128x128_BK32 0x4000
    EMIT_128_STORE_WX   0x0000
    S_IADD3_I           R59, R59, 2, RZ, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_BRA               .g128_lp, PRED_PT, CTRL_ALU(5)

.g128_tail:
    ; Final Stage 1 compute (256 HMMA)
    EMIT_VOLTA_HMMA_128x128_BK32 0x4000

    ; ======================== DIRECT COALESCED EPILOGUE ========================
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R3, SR_LANEID,  CTRL_WR(3, 1)

    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y_va
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R15, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x180, CTRL_ALU(1)             ; M
    S_MOV_C0            R17, 0x18c, CTRL_ALU(1)             ; add_res
    S_MOV_C0            R23, 0x190, CTRL_ALU(1)             ; ldY
    S_MOV_C0            R24, 0x194, CTRL_ALU(6)             ; swizzle_xy
    S_LDG_E             R18, R14, 16, CTRL_WR(4, 1)         ; batch_B (bar 4)

    S_ISETP_U32_I       CMP_NE, P4, R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R17, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R24, 0, CTRL_YLD(13)
    S_SEL_R             R16, R23, R16, P4, CTRL_ALU(2)      ; effective ldY

    S_MOV_R             R25, R1, CTRL_WAIT(15, 6)
    S_SEL_R             R1, R2, R25, P1, CTRL_ALU(1)        ; bm_idx
    S_SEL_R             R2, R25, R2, P1, CTRL_ALU(6)        ; bn_idx

    ; warp_m = warp_id & 1, warp_n = warp_id >> 1
    S_SHF_R_U32_I       R4, R0, 5, CTRL_ALU(6)
    S_LOP3_I            R5, R4, 1, LOP3_AND, CTRL_ALU(1)    ; warp_m (0..1)
    S_SHF_R_U32_I       R4, R4, 1, CTRL_ALU(6)              ; warp_n (0..3)

    ; Volta HMMA.884 accumulator lane mapping (6c safe stalls!)
    S_LOP3_I            R6,  R3, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7,  R3, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R8,  R3, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R9,  R3, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R10, R3, 4, CTRL_ALU(6)
    S_LOP3_I            R8,  R8,  1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R9,  1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R10, R10, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R6, R10, 4, R6, CTRL_ALU(1)
    S_IMAD_I            R7, R9,  8, R7, CTRL_ALU(6)         ; col_D
    S_IMAD_I            R6, R8,  8, R6, CTRL_ALU(6)         ; row_D

    ; b_base (R22) = bn*128 + warp_n*32 + row_D
    ; m_base (R21) = bm*128 + warp_m*64 + col_D
    S_IMAD_I            R22, R2, 128, R6, CTRL_ALU(1)
    S_IMAD_I            R21, R1, 128, R7, CTRL_ALU(6)
    S_IMAD_I            R22, R4, 32, R22, CTRL_ALU(1)
    S_IMAD_I            R21, R5, 64, R21, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_WAIT(16, 6)  ; wait batch_B bar 4!

    ; Store all 4 rows (each writes 64 floats across W0..W3!)
    EMIT_128_EP_ROW g128_r0, 0,  60, 68, 76, 84
    EMIT_128_EP_ROW g128_r1, 2,  62, 70, 78, 86
    EMIT_128_EP_ROW g128_r2, 16, 92, 100, 108, 116
    EMIT_128_EP_ROW g128_r3, 18, 94, 102, 110, 118

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
