; ============================================================================
; kernels_q21_compact_decode_sm70.asm - Experiment Q21 (--decode-compact)
;   Compact-Planar Fast Decode for Dual Tesla V100-SXM2-16GB (Volta SM70)
;   Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> Volta SM70 SASS.
;
; Why Compact-Planar Beats BOTH Unified SOA16 AND Raw GGUF (--decode-raw):
;   1. Unified SOA16 (Q19a): streams 14.34 GB/GPU -> 21.75 ms verify (671 GB/s).
;   2. Raw GGUF (Q19b --decode-raw): streams 9.38 GB/GPU, Q8_0 hits 859 GB/s
;      (19 insts / 272 B = 0.070 insts/B), but raw Q5_K (50 insts / 176 B =
;      0.284 insts/B -> 483 GB/s) and raw Q6_K (48 insts / 210 B = 0.229 ->
;      504 GB/s) are ALU-bound by qh bit-scatter and 12-byte scale scrambling!
;   3. Compact-Planar (Q21 --decode-compact): repacks Q5_K / Q6_K / Q4_K at
;      load time (staged via G_ACT_VA, 0 extra peak VRAM!) into lane-contiguous
;      32-lane x 8-weight planar superblocks with precomputed FP16 scales and
;      ZERO-CANCELLATION centered biases (1.0 + q/M - 1.5 -> (q - M/2)/M exact):
;        - Q5K_CP (192 B/SB = 0.750 B/wt, 2 LDGs/row, 21 unpack insts = 0.109/B)
;        - Q6K_CP (224 B/SB = 0.875 B/wt, 3 LDGs/row, 22 unpack insts = 0.098/B)
;        - Q4K_CP (160 B/SB = 0.625 B/wt, 2 LDGs/row, 19 unpack insts = 0.119/B)
;      Total streamed weights = 10.03 GB/GPU (-4.32 GB / -4.02 GiB/GPU vs SOA16!)
;      at Q8_0-class ~850 GB/s -> ~13.6-14.6 ms verify, ~68-74 tok/s B=1,
;      ~285-465 tok/s lossless --dflash2, AND rel_err = 2.7e-4..3.5e-4 (ideal FP16)!
;
; Exact Compact-Planar Superblock Layouts (256 weights = 32 lanes x 8 weights):
;   Lane l (0..31): sub = l >> 2 (0..7), g = l & 3 (0..3), weights k = l*8..l*8+7
;
;   1. Q5K_CP (192 B / SB, 64B-aligned, QT_Q5K_CP = 105):
;      Plane 0 [+0..127]   (128 B): 32 x u32 q_lo (1 u32/lane, LDG.E.EF)
;        bits  5..9,  21..25 = w0[4:0], w1[4:0]  (0 shift -> 0x3c00 | (q<<5)!)
;        bits  0..4,  16..20 = w2[4:0], w3[4:0]  (<< 5)
;        bits 10..14, 26..30 = w4[4:0], w5[4:0]  (>> 5)
;        bits 15, 31         = w6[4],   w7[4]    (>> 6 -> bit 9, 25!)
;      Plane 1 [+128..191] ( 64 B): 8 x {u32 hdr, u32 p3_4} (LDG.E.64.EF per sub!)
;        hdr  = {fp16(32*d*sc) [lo16], fp16(16*d*sc - dmin*m) [hi16]}
;        p3_4 = nibbles {g0..g3 w6[3:0] @ 0..15, g0..g3 w7[3:0] @ 16..31}
;               -> SHF.L((3-g)*4) + SHR 7 puts w6[3:0]@5..8, w7[3:0]@21..24!
;
;   2. Q6K_CP (224 B / SB, 32B-aligned, QT_Q6K_CP = 106):
;      Plane 0 [+0..127]   (128 B): 32 x u32 q012 (1 u32/lane, LDG.E.EF)
;        bits  4..9,  20..25 = w0[5:0], w1[5:0]  (0 shift -> 0x3c00 | (q<<4)!)
;        bits 10..15, 26..31 = w2[5:0], w3[5:0]  (>> 6)
;        bits  0..3,  16..19 = w4[3:0], w5[3:0]  (<< 4)
;      Plane 1 [+128..191] ( 64 B): 32 x u16 q3 (1 u16/lane, LDG.E.U16.EF)
;        bits  0..1 = w4[5:4], bits 2..3 = w5[5:4]
;        bits  4..9 = w6[5:0], bits 10..15 = w7[5:0]
;      Plane 2 [+192..223] ( 32 B): 16 x u16 sc64 (1 u16 per 2 lanes = 16 wts)
;        sc64 = fp16(64*d*sc[l >> 1]) (ZERO stored bias; HADD2(-1.5h) + HMUL2!)
;
;   3. Q4K_CP (160 B / SB, 32B-aligned, QT_Q4K_CP = 104):
;      Plane 0 [+0..127]   (128 B): 32 x u32 qs (1 u32/lane, LDG.E.EF)
;        bits  0..3,  16..19 = w0, w1  (<< 6 -> 0x3c00 | (q<<6)!)
;        bits  4..7,  20..23 = w2, w3  (<< 2)
;        bits  8..11, 24..27 = w4, w5  (>> 2)
;        bits 12..15, 28..31 = w6, w7  (>> 6)
;      Plane 1 [+128..159] ( 32 B): 8 x u32 hdr (LDG.E.EF per sub!)
;        hdr  = {fp16(16*d*sc) [lo16], fp16(8*d*sc - dmin*m) [hi16]}
;
; Kernel Inventory (9 SM70 SASS kernels across 3 groups):
;   Group 1 - Load-Time Compact-Planar Repack (G_ACT_VA staged, 0 extra VRAM):
;     1. k_repack_q5k_cp_sm70            grid=((total_sb+3)/4,1,1), blk=128, regs=48, smem=0x400
;     2. k_repack_q6k_cp_sm70            grid=((total_sb+3)/4,1,1), blk=128, regs=48, smem=0x400
;     3. k_repack_q4k_cp_sm70            grid=((total_sb+3)/4,1,1), blk=128, regs=48, smem=0x400
;   Group 2 - 8-Warp 100% FP16x2 BN=8 HMMA GEMV (4 CTAs/SM = 32 warps/SM @ 96KB carveout):
;     4. k_gemv_bn8_hmma_q5k_cp_sm70     grid=(M/32, sk, 1),        blk=256, regs=64, smem=0x5000
;     5. k_gemv_bn8_hmma_q6k_cp_sm70     grid=(M/32, sk, 1),        blk=256, regs=64, smem=0x5000
;     6. k_gemv_bn8_hmma_q4k_cp_sm70     grid=(M/32, sk, 1),        blk=256, regs=64, smem=0x5000
;   Group 3 - Prefill Runtime Dequant Fallback (B=1..512, 1x STG.E.128 coalesced):
;     7. k_dq_q5k_cp_f16_sm70            grid=((total_sb+3)/4,1,1), blk=128, regs=48, smem=0
;     8. k_dq_q6k_cp_f16_sm70            grid=((total_sb+3)/4,1,1), blk=128, regs=48, smem=0
;     9. k_dq_q4k_cp_f16_sm70            grid=((total_sb+3)/4,1,1), blk=128, regs=48, smem=0
; ============================================================================

; Guarded shared constants (zero collisions standalone or co-included!)
%ifndef F32_ZERO
%define F32_ZERO                0x00000000
%endif
%ifndef F32_ONE
%define F32_ONE                 0x3f800000
%endif
%ifndef F32_MAGIC_U32
%define F32_MAGIC_U32           0x4b000000
%endif
%ifndef F32_NEG_MAGIC_U32
%define F32_NEG_MAGIC_U32       0xcb000000
%endif
%ifndef F32_NEG_MAGIC_P128
%define F32_NEG_MAGIC_P128      0xcb000080
%endif
%ifndef LOP3_AB_OR_C
%define LOP3_AB_OR_C            0xea
%endif

%define Q21_F32_8               0x41000000  ; 8.0f
%define Q21_F32_16              0x41800000  ; 16.0f
%define Q21_F32_32              0x42000000  ; 32.0f
%define Q21_F32_64              0x42800000  ; 64.0f
%define Q21_F16X2_ONE           0x3c003c00  ; {1.0h, 1.0h}
%define Q21_F16X2_NEG_1P5       0xbe00be00  ; {-1.5h, -1.5h}

; Export all 9 Q21 SM70 SASS kernels
global k_repack_q5k_cp_sm70
global k_repack_q6k_cp_sm70
global k_repack_q4k_cp_sm70
global k_gemv_bn8_hmma_q5k_cp_sm70
global k_gemv_bn8_hmma_q6k_cp_sm70
global k_gemv_bn8_hmma_q4k_cp_sm70
global k_dq_q5k_cp_f16_sm70
global k_dq_q6k_cp_f16_sm70
global k_dq_q4k_cp_f16_sm70

; ============================================================================
; SHARED Q21 HELPER MACROS (100% Q21_ prefixed -> zero macro collisions!)
; ============================================================================

; 4-step Volta HMMA.884.F32.F32.ROW.COL macro
%macro Q21_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

; Double-buffered 0-way LDS.128 -> HMMA.884 K=32 (8 warps x K=32 = K=256!)
; Clobbers ONLY R16..R35 and bars 0, 1, 2 (preserves R0..R15, R36..R61, bars 3, 4, 5!)
%macro Q21_BN8_HMMA_K32 0
    S_LOP3_I            R24, R51, 0, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R52, 0, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_2R      R24, RZ, 28, R24, CTRL_ALU(1)
    S_SHF_R_U32_2R      R25, RZ, 28, R25, CTRL_ALU(4)
    S_IADD3_R           R24, R49, R24, RZ, CTRL_ALU(1)
    S_IADD3_R           R25, R50, R25, RZ, CTRL_ALU(6)
    S_LDS_128           R16, R24, 0, CTRL_WR(0, 1)
    S_LDS_128           R20, R25, 0, CTRL_WR(0, 2)
    %assign _q21_c4 0
    %rep 4
        %if _q21_c4 < 3
            %assign _q21_nx (_q21_c4 + 1)
            %if (_q21_nx & 1) == 1
                S_LOP3_I        R26, R51, _q21_nx, LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I        R27, R52, _q21_nx, LOP3_XOR, CTRL_ALU(4)
                S_SHF_R_U32_2R  R26, RZ, 28, R26, CTRL_ALU(1)
                S_SHF_R_U32_2R  R27, RZ, 28, R27, CTRL_ALU(4)
                S_IADD3_R       R26, R49, R26, RZ, CTRL_ALU(1)
                S_IADD3_R       R27, R50, R27, RZ, CTRL_ALU(6)
                %if _q21_c4 == 0
                    S_LDS_128   R28, R26, 0, CTRL_WR(2, 1)
                %else
                    S_LDS_128   R28, R26, 0, CTRL_WR_WAIT(2, 2, 1)
                %endif
                S_LDS_128       R32, R27, 0, CTRL_WR(2, 2)
            %else
                S_LOP3_I        R24, R51, _q21_nx, LOP3_XOR, CTRL_ALU(1)
                S_LOP3_I        R25, R52, _q21_nx, LOP3_XOR, CTRL_ALU(4)
                S_SHF_R_U32_2R  R24, RZ, 28, R24, CTRL_ALU(1)
                S_SHF_R_U32_2R  R25, RZ, 28, R25, CTRL_ALU(4)
                S_IADD3_R       R24, R49, R24, RZ, CTRL_ALU(1)
                S_IADD3_R       R25, R50, R25, RZ, CTRL_ALU(6)
                S_LDS_128       R16, R24, 0, CTRL_WR_WAIT(0, 2, 1)
                S_LDS_128       R20, R25, 0, CTRL_WR(0, 2)
            %endif
        %endif
        %if (_q21_c4 & 1) == 0
            Q21_HMMA_RC4        0, 16, 20, CTRL_WAIT(1, 2), CTRL_WR(1, 2)
            Q21_HMMA_RC4        0, 18, 22, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %else
            %if _q21_c4 == 3
                Q21_HMMA_RC4    0, 28, 32, CTRL_WAIT(6, 2), CTRL_WR(1, 2)
            %else
                Q21_HMMA_RC4    0, 28, 32, CTRL_WAIT(4, 2), CTRL_WR(1, 2)
            %endif
            Q21_HMMA_RC4        0, 30, 34, CTRL_WAIT(2, 2), CTRL_WR(1, 2)
        %endif
        %assign _q21_c4 (_q21_c4 + 1)
    %endrep
%endmacro

; 8-warp (block = 256 -> 4 CTAs/SM = 32 warps/SM @ 96KB carveout) Shared BN=8 Setup
; args: %1=label_prefix, %2=sb_bytes (192 / 224 / 160)
; Sets: R0..R7=0, R40:41=w_sb_ptr, R42:43=x_ptr, R46=8*row_bytes, R47=warp_id (0..7),
;       R48=s_x_st, R49..R52=HMMA LDS bases, R53=sb_start, R54=sb_end, R55=1,
;       R57=tid, R58=lane, P0=(tok < B).
%macro Q21_BN8_CP_SETUP_8W 2
    S_S2R               R57, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R8,  SR_CTAID_X, CTRL_WR(1, 1)      ; bm (0..M/32-1)
    S_S2R               R9,  SR_CTAID_Y, CTRL_WR(2, 1)      ; sk (0..split_k-1)
    S_S2R               R58, SR_LANEID,  CTRL_WR(3, 1)      ; lane (0..31)

    %assign _q21z 0
    %rep 8
        S_MOV_I         _q21z, F32_ZERO, CTRL_ALU(1)
        %assign _q21z (_q21z + 1)
    %endrep

    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; state_va lo
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)             ; state_va hi
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)             ; K
    S_MOV_C0            R13, 0x190, CTRL_ALU(1)             ; split_k
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R15, R10, R11, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R15, 0, CTRL_YLD(13)
    S_LDG_E             R14, R10, 16, CTRL_WR(4, 2), PRED_P2 ; B = state[+16] (bar 4)

    S_ISETP_U32_I       CMP_EQ, P2, R14, 0, CTRL_WAIT_YLD(31, 13)
    S_EXIT              PRED_P2, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_LE, P2, R14, 8, CTRL_YLD(13)
    S_SEL_I             R14, R14, 8, P2, CTRL_ALU(6)        ; clamp B <= 8

    S_SHF_R_U32_I       R55, R12, 8, CTRL_ALU(1)            ; n_sb = K / 256
    S_ISETP_U32_I       CMP_LE, P2, R13, 1, CTRL_ALU(1)
    S_MOV_I             R16, 1, CTRL_YLD(13)
    S_SEL_R             R13, R16, R13, P2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 1, CTRL_YLD(13)
    S_BRA               .%1_nosk, PRED_P2, CTRL_ALU(5)

    ; Exact integer ceil(n_sb / split_k) = floor((n_sb + split_k - 1) / split_k)
    S_IADD3_R           R16, R55, R13, RZ, CTRL_ALU(6)
    S_IADD3_I           R16, R16, -1, RZ, CTRL_ALU(6)
    S_IADD3_I           R17, R16, 0x4b400000, RZ, CTRL_ALU(6) ; >=6c INT->FP32!
    S_FADD_I            R17, R17, 0xcb400000, CTRL_ALU(6)
    S_IADD3_I           R18, R13, 0x4b400000, RZ, CTRL_ALU(6) ; >=6c INT->FP32!
    S_FADD_I            R18, R18, 0xcb400000, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(0, 4)
    S_FMUL_R            R17, R17, R18, CTRL_WAIT(1, 6)
    S_F2I_S32_RN        R19, R17, CTRL_WR(1, 4)
    S_IMAD_R            R20, R19, R13, RZ, CTRL_WAIT(2, 6)
    S_ISETP_U32_R       CMP_GT, P3, R20, R16, CTRL_YLD(13)
    S_IADD3_I           R19, R19, -1, RZ, CTRL_ALU(6), PRED_P3
    S_IADD3_I           R21, R19, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            R20, R21, R13, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P3, R20, R16, CTRL_YLD(13)
    S_SEL_R             R19, R21, R19, P3, CTRL_ALU(6)
    S_IMAD_R            R53, R9, R19, RZ, CTRL_ALU(6)       ; sb_start = sk * per_split
    S_IADD3_R           R54, R53, R19, RZ, CTRL_ALU(6)
    S_IMIN_U32_R        R54, R54, R55, CTRL_ALU(6)          ; sb_end = min(sb_start+per_split, n_sb)
    S_BRA               .%1_skok, PRED_PT, CTRL_ALU(5)

.%1_nosk:
    S_MOV_I             R53, 0, CTRL_ALU(1)
    S_MOV_R             R54, R55, CTRL_ALU(6)

.%1_skok:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; X loader (256 threads = 1x LDG.E.128/thread!): tok = tid>>5 (0..7), c32 = tid&31 (0..31)
    S_SHF_R_U32_I       R17, R57, 5,  CTRL_ALU(1)           ; tok (0..7) == warp_id!
    S_LOP3_I            R18, R57, 31, LOP3_AND, CTRL_ALU(6) ; c32 (0..31)
    S_ISETP_U32_R       CMP_LT, P0, R17, R14, CTRL_ALU(1)   ; P0 = (tok < B)
    S_SHF_R_U32_I       R19, R18, 3,  CTRL_ALU(1)           ; chunk64_x (0..3)
    S_LOP3_I            R20, R18, 7,  LOP3_AND, CTRL_ALU(6) ; c8_x (0..7)

    S_MOV_C0            R42, 0x170, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R43, 0x174, CTRL_ALU(1)
    S_SHL_I             R21, R53, 8, CTRL_ALU(1)            ; sb_start * 256
    S_SHL_I             R22, R18, 3, CTRL_ALU(6)            ; c32 * 8
    S_IADD3_R           R21, R21, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R21, R17, R12, R21, CTRL_ALU(6)     ; tok * K + sb*256 + c32*8
    S_IMAD_WIDE_U32_I   R42, R21, 2, R42, CTRL_ALU(6)       ; x_ptr

    ; s_x_st (R48) = chunk64_x*1024 + tok*128 + ((c8_x ^ tok) << 4)
    S_LOP3_R            R21, R20, R17, LOP3_XOR, CTRL_ALU(1)
    S_SHL_I             R22, R19, 10, CTRL_ALU(1)
    S_SHL_I             R23, R17, 7,  CTRL_ALU(6)
    S_SHL_I             R21, R21, 4,  CTRL_ALU(6)
    S_IADD3_R           R48, R22, R23, RZ, CTRL_ALU(6)
    S_IADD3_R           R48, R48, R21, RZ, CTRL_ALU(6)      ; s_x_st

    ; W base ptr (R40:41) at row (bm*32 + warp_id), sb_start; R46 = 8 * row_bytes!
    ; Use even R16 so IMAD.U32 sources {R16, R55, R53} have 0 register-bank conflicts!
    S_MOV_R             R47, R17, CTRL_ALU(1)               ; warp_id (0..7)
    S_IMAD_I            R46, R55, %2, RZ, CTRL_ALU(6)       ; row_bytes = n_sb * sb_bytes
    S_IMAD_I            R16, R8, 32, R47, CTRL_ALU(6)       ; bm*32 + warp_id
    S_IMAD_R            R16, R16, R55, R53, CTRL_ALU(6)     ; row*n_sb + sb_start (0 bank conflict!)
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)             ; w_va lo
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)             ; w_va hi
    S_IMAD_WIDE_U32_I   R40, R16, %2, R40, CTRL_ALU(6)      ; w_sb_ptr
    S_SHL_I             R46, R46, 3, CTRL_ALU(6)            ; 8 * row_bytes!

    ; HMMA_K32 0-way LDS bases (R49..R52): chunk64 = warp_id>>1 (0..3), half32 = (warp_id&1)<<2 (0 or 4)
    S_LOP3_I            R18, R58, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R20, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R47, 1,  CTRL_ALU(1)           ; chunk64 (0..3)
    S_LOP3_I            R24, R47, 1,  LOP3_AND, CTRL_ALU(6) ; half32 (0..1)
    S_IMAD_I            R21, R19, 4,  R18, CTRL_ALU(1)      ; x_row (0..7)
    S_SHL_I             R24, R24, 2,  CTRL_ALU(6)           ; h4 (0 or 4)
    S_IMAD_I            R22, R20, 2,  R21, CTRL_ALU(6)      ; w_row (0..31)
    S_SHL_I             R49, R23, 10, CTRL_ALU(1)           ; chunk64 * 1024
    S_SHL_I             R50, R23, 12, CTRL_ALU(1)           ; chunk64 * 4096
    S_LOP3_I            R51, R21, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R52, R22, 7,  LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R22, 8,  LOP3_AND, CTRL_ALU(6) ; bit 3 of w_row (eliminates W LDS.128 2-way conflict!)
    S_SHF_R_U32_I       R25, R25, 1,  CTRL_ALU(4)           ; ((w_row >> 3) & 1) << 2 (0 or 4)
    S_LOP3_R            R51, R51, R24, LOP3_XOR, CTRL_ALU(1) ; (x_row & 7) ^ h4
    S_LOP3_R            R52, R52, R24, LOP3_XOR, CTRL_ALU(4) ; (w_row & 7) ^ h4
    S_LOP3_R            R52, R52, R25, LOP3_XOR, CTRL_ALU(1) ; ((w_row & 7) ^ h4 ^ ((w_row>>3)<<2)) -> 0-way!
    S_IMAD_I            R49, R21, 128, R49, CTRL_ALU(1)
    S_IMAD_I            R50, R22, 128, R50, CTRL_ALU(6)
    S_IADD3_I           R50, R50, 0x1000, RZ, CTRL_ALU(6)
    S_MOV_I             R55, 1, CTRL_ALU(1)                 ; const 1 in ODD R55 -> 0 IMAD.WIDE bank conflicts!
%endmacro

; Precompute 0-way bank-conflict-free STS.128 SMEM bases R59 (even row_iters 0,2) & R61=R59^64 (odd 1,3)!
; Each lane l (0..31) writes 8 contiguous FP16 weights k = l*8..l*8+7 -> 0-way STS.128 AND 0-way LDS.128!
; Clobbers R26..R29. Preserves R47 (warp_id) and R58 (lane).
%macro Q21_BUILD_W_SMEM_BASE 0
    S_SHF_R_U32_I       R26, R58, 3, CTRL_ALU(1)            ; k64 = lane >> 3 (0..3)
    S_LOP3_I            R27, R58, 7, LOP3_AND, CTRL_ALU(1)  ; c8  = lane & 7  (0..7)
    S_LOP3_I            R29, R47, 7, LOP3_AND, CTRL_ALU(6)  ; warp_id & 7
    S_LOP3_R            R27, R27, R29, LOP3_XOR, CTRL_ALU(1) ; swz = c8 ^ (warp_id & 7)
    S_SHL_I             R26, R26, 12, CTRL_ALU(5)           ; k64 * 4096 (6c gap for R27!)
    S_SHL_I             R27, R27, 4,  CTRL_ALU(6)           ; swz * 16
    S_IMAD_I            R26, R47, 128, R26, CTRL_ALU(6)     ; k64*4096 + warp_id*128
    S_IADD3_R           R59, R26, R27, RZ, CTRL_ALU(6)
    S_IADD3_I           R59, R59, 0x1000, RZ, CTRL_ALU(6)   ; even rows (0, 2): bit3 == 0
    S_LOP3_I            R61, R59, 64, LOP3_XOR, CTRL_ALU(1) ; odd  rows (1, 3): bit3 == 1 (swz ^ 4 -> 0-way LDS.128!)
%endmacro

; 8-warp K-reduction & output epilogue (256 threads = exact 8x32 outputs, 0 loop, bounds-guarded!)
%macro Q21_BN8_8W_KRED_EPILOGUE 1
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_ALU(10)

    S_SHF_R_U32_I       R10, R57, 5,  CTRL_ALU(1)           ; warp_id (0..7)
    S_LOP3_I            R11, R58, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R58, 4,  CTRL_ALU(1)
    S_LOP3_I            R13, R58, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R58, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 4,  R11, CTRL_ALU(1)
    S_IMAD_I            R13, R13, 2,  R14, CTRL_ALU(6)
    ; 144B/tok (36 floats = +4 banks/tok) & 1152B/warp (9216B total <= 0x5000) -> 0-way STS.64 AND 0-way LDS!
    S_IMAD_I            R15, R10, 1152, RZ, CTRL_ALU(1)     ; warp_id * 1152 (0..8064)
    S_IMAD_I            R11, R11, 144,  RZ, CTRL_ALU(1)     ; tok_base * 144
    S_SHL_I             R13, R13, 2,  CTRL_ALU(6)           ; m_base * 4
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
    S_MOV_C0            R24, 0x198, CTRL_ALU(6)             ; B_imm

    S_LOP3_R            R25, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R25, 0, CTRL_YLD(13)
    S_LDG_E             R24, R18, 16, CTRL_WR(2, 2), PRED_P2

    S_ISETP_U32_I       CMP_NE, P3, R21, 0, CTRL_WAIT_YLD(7, 13)
    S_SEL_R             R21, R21, R20, P3, CTRL_ALU(6)      ; out_stride = (out_stride!=0) ? out_stride : M
    S_ISETP_U32_I       CMP_LE, P2, R24, 8, CTRL_YLD(13)
    S_SEL_I             R24, R24, 8, P2, CTRL_ALU(6)        ; clamp B <= 8

    ; tok = R10 (0..7), m_l = R58 (0..31); if tok >= B or m >= M exit!
    S_ISETP_U32_R       CMP_GE, P2, R10, R24, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_I            R26, R8, 32, R58, CTRL_ALU(6)       ; global m = bm*32 + m_l
    S_ISETP_U32_R       CMP_GE, P2, R26, R20, CTRL_YLD(13)
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_SHL_I             R27, R58, 2, CTRL_ALU(6)            ; m_l * 4
    S_IMAD_I            R27, R10, 144, R27, CTRL_ALU(6)     ; tok * 144 + m_l * 4 (0-way LDS!)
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
    S_PAD_256
%endmacro

; ============================================================================
; SHARED Q21 COMPACT-PLANAR CORE UNPACK MACROS (100% FP16x2, 0 IMAD, 0 F2F!)
; Strictly enforces:
;   - INT -> FP16x2 >= 6c
;   - FP16x2 (HADD2/HMUL2/HFMA2) -> ANY consumer >= 9c
;   - All R32..R35 writes gated by %wait_mask (prev STS bar 5 = 32, or 0 for DQ!)
; ============================================================================

; Q5K_CP core unpack: 20 insts -> R32..R35 = {w0..w7} FP16x2 (0 IMAD, 0 F2F, 36c!)
; args: %1=q_lo, %2=hdr, %3=p3_4, %4=wait_mask_r32 (32 in GEMV, 0 in DQ)
; Invariants: R47=(3-(lane&3))*4, R56=0x3c003c00, R60=0xbe00be00.
; Clobbers: R26..R28, R32..R35. Preserves %1..%3 (and all other regs).
%macro Q21_Q5K_CP_UNPACK_TO_R32 4
    S_SHF_L_U32_R       R28, %3, R47, RZ, CTRL_ALU(1)       ; w6[3:0]@12..15, w7[3:0]@28..31
    S_PRMT_I            R26, %2, 0x1010, RZ, CTRL_ALU(1)    ; sc32_h2
    S_PRMT_I            R27, %2, 0x3232, RZ, CTRL_ALU(1)    ; cb_h2
    S_LOP3_3I           R32, %1, 0x03e003e0, R56, LOP3_AB_OR_C, CTRL_WAIT(%4, 1) ; Pair 0: 1.0+q01/32
    S_SHF_R_U32_I       R28, R28, 7, CTRL_ALU(1)            ; w6[3:0]@5..8, w7[3:0]@21..24 (R28 gap=4c!)
    S_SHF_R_U32_2R      R33, RZ, 27, %1, CTRL_ALU(1)        ; %1 << 5
    S_SHF_R_U32_I       R34, %1, 5,  CTRL_ALU(1)            ; %1 >> 5
    S_SHF_R_U32_I       R35, %1, 6,  CTRL_ALU(1)            ; w6[4]@9, w7[4]@25
    S_LOP3_3I           R28, R28, 0x01e001e0, R56, LOP3_AB_OR_C, CTRL_ALU(1) ; 1.0+w67_lo/32 (R28 gap=4c!)
    S_HADD2_R           R32, R32, R60, CTRL_ALU(1)          ; (q01 - 16)/32 exact! (R32 INT->H16=6c!)
    S_LOP3_3I           R33, R33, 0x03e003e0, R56, LOP3_AB_OR_C, CTRL_ALU(1) ; Pair 1 (R33 gap=5c!)
    S_LOP3_3I           R34, R34, 0x03e003e0, R56, LOP3_AB_OR_C, CTRL_ALU(1) ; Pair 2 (R34 gap=5c!)
    S_LOP3_3I           R35, R35, 0x02000200, R28, LOP3_AB_OR_C, CTRL_ALU(4) ; Pair 3 (R28 gap=4c; R35 gap=5c!)
    S_HADD2_R           R33, R33, R60, CTRL_ALU(1)          ; (q23 - 16)/32 exact! (R33 INT->H16=6c!)
    S_HADD2_R           R34, R34, R60, CTRL_ALU(1)          ; (q45 - 16)/32 exact! (R34 INT->H16=6c!)
    S_HADD2_R           R35, R35, R60, CTRL_ALU(1)          ; (q67 - 16)/32 exact! (R35 INT->H16=6c!)
    S_HFMA2_R           R32, R32, R26, R27, CTRL_ALU(6)     ; w0, w1 (R32 H16->H16=10c>=9c!)
    S_HFMA2_R           R33, R33, R26, R27, CTRL_ALU(1)     ; w2, w3 (R33 H16->H16=9c!)
    S_HFMA2_R           R34, R34, R26, R27, CTRL_ALU(1)     ; w4, w5 (R34 H16->H16=9c!)
    S_HFMA2_R           R35, R35, R26, R27, CTRL_ALU(9)     ; w6, w7 (all >=9c -> STS/STG!)
%endmacro

; Q6K_CP core unpack: 21 insts -> R32..R35 = {w0..w7} FP16x2 (0 IMAD, 0 F2F!)
; args: %1=q012, %2=q3, %3=sc64, %4=wait_mask_r32 (32 in GEMV, 0 in DQ)
; Invariants: R56=0x3c003c00, R60=0xbe00be00.
; Clobbers: %2, R26, R28, R29, R32..R35.
%macro Q21_Q6K_CP_UNPACK_TO_R32 4
    S_PRMT_I            R26, %3, 0x1010, RZ, CTRL_ALU(1)    ; sc64_h2
    S_LOP3_3I           R32, %1, 0x03f003f0, R56, LOP3_AB_OR_C, CTRL_WAIT(%4, 1) ; Pair 0: 1.0+q01/64
    S_SHF_R_U32_I       R33, %1, 6,  CTRL_ALU(1)            ; Pair 1 @4..9, 20..25
    S_SHF_R_U32_2R      R34, RZ, 28, %1, CTRL_ALU(1)        ; w4[3:0]@4..7, w5[3:0]@20..23
    S_SHF_R_U32_2R      R28, RZ, 24, %2, CTRL_ALU(1)        ; w4[5:4]@8..9
    S_SHF_R_U32_2R      R29, RZ, 10, %2, CTRL_ALU(1)        ; w5[5:4]@24..25
    S_SHF_R_U32_2R      R35, RZ, 22, %2, CTRL_ALU(1)        ; w7[5:0]@20..25 (R33 gap=5c>=4c!)
    S_LOP3_3I           R33, R33, 0x03f003f0, R56, LOP3_AB_OR_C, CTRL_ALU(1) ; Pair 1 (R34 gap=5c!)
    S_LOP3_3I           R34, R34, 0x00f000f0, R56, LOP3_AB_OR_C, CTRL_ALU(1) ; Pair 2 lo4
    S_LOP3_3I           %2,  %2,  0x000003f0, R56, LOP3_AB_OR_C, CTRL_ALU(3) ; Pair 3 w6 (R34 gap=4c!)
    S_LOP3_3I           R34, R28, 0x00000300, R34, LOP3_AB_OR_C, CTRL_ALU(1) ; Pair 2 + w4[5:4] (%2 gap=4c!)
    S_LOP3_3I           R35, R35, 0x03f00000, %2,  LOP3_AB_OR_C, CTRL_ALU(3) ; Pair 3 (R34 gap=4c!)
    S_LOP3_3I           R34, R29, 0x03000000, R34, LOP3_AB_OR_C, CTRL_ALU(4) ; Pair 2 (R34->HADD2: 4+2=6c!)
    S_HADD2_R           R32, R32, R60, CTRL_ALU(1)          ; (q01 - 32)/64 exact!
    S_HADD2_R           R33, R33, R60, CTRL_ALU(1)          ; (q23 - 32)/64 exact!
    S_HADD2_R           R34, R34, R60, CTRL_ALU(1)          ; (q45 - 32)/64 exact!
    S_HADD2_R           R35, R35, R60, CTRL_ALU(6)          ; (q67 - 32)/64 exact! (all >=9c -> HMUL2!)
    S_HMUL2_R           R32, R32, R26, CTRL_ALU(1)          ; w0, w1
    S_HMUL2_R           R33, R33, R26, CTRL_ALU(1)          ; w2, w3
    S_HMUL2_R           R34, R34, R26, CTRL_ALU(1)          ; w4, w5
    S_HMUL2_R           R35, R35, R26, CTRL_ALU(9)          ; w6, w7 (all >=9c -> STS/STG!)
%endmacro

; Q4K_CP core unpack: 18 insts -> R32..R35 = {w0..w7} FP16x2 (0 IMAD, 0 F2F!)
; args: %1=qs, %2=hdr, %3=wait_mask_r32 (32 in GEMV, 0 in DQ)
; Invariants: R56=0x3c003c00, R60=0xbe00be00.
; Clobbers: R26, R27, R32..R35.
%macro Q21_Q4K_CP_UNPACK_TO_R32 3
    S_PRMT_I            R26, %2, 0x1010, RZ, CTRL_ALU(1)    ; sc16_h2
    S_PRMT_I            R27, %2, 0x3232, RZ, CTRL_ALU(1)    ; cb_h2
    S_SHF_R_U32_2R      R32, RZ, 26, %1, CTRL_WAIT(%3, 1)   ; qs << 6 (w0@6..9, w1@22..25)
    S_SHF_R_U32_2R      R33, RZ, 30, %1, CTRL_ALU(1)        ; qs << 2 (w2@6..9, w3@22..25)
    S_SHF_R_U32_I       R34, %1, 2,  CTRL_ALU(1)            ; qs >> 2 (w4@6..9, w5@22..25)
    S_SHF_R_U32_I       R35, %1, 6,  CTRL_ALU(1)            ; qs >> 6 (w6@6..9, w7@22..25)
    S_LOP3_3I           R32, R32, 0x03c003c0, R56, LOP3_AB_OR_C, CTRL_ALU(1) ; Pair 0 (R32 gap=4c!)
    S_LOP3_3I           R33, R33, 0x03c003c0, R56, LOP3_AB_OR_C, CTRL_ALU(1) ; Pair 1
    S_LOP3_3I           R34, R34, 0x03c003c0, R56, LOP3_AB_OR_C, CTRL_ALU(1) ; Pair 2
    S_LOP3_3I           R35, R35, 0x03c003c0, R56, LOP3_AB_OR_C, CTRL_ALU(3) ; Pair 3 (all >=6c -> HADD2!)
    S_HADD2_R           R32, R32, R60, CTRL_ALU(1)          ; (q01 - 8)/16 exact!
    S_HADD2_R           R33, R33, R60, CTRL_ALU(1)          ; (q23 - 8)/16 exact!
    S_HADD2_R           R34, R34, R60, CTRL_ALU(1)          ; (q45 - 8)/16 exact!
    S_HADD2_R           R35, R35, R60, CTRL_ALU(6)          ; (q67 - 8)/16 exact! (all >=9c -> HFMA2!)
    S_HFMA2_R           R32, R32, R26, R27, CTRL_ALU(1)     ; w0, w1
    S_HFMA2_R           R33, R33, R26, R27, CTRL_ALU(1)     ; w2, w3
    S_HFMA2_R           R34, R34, R26, R27, CTRL_ALU(1)     ; w4, w5
    S_HFMA2_R           R35, R35, R26, R27, CTRL_ALU(9)     ; w6, w7 (all >=9c -> STS/STG!)
%endmacro

; ============================================================================
; GROUP 1: LOAD-TIME COMPACT-PLANAR REPACK KERNELS (G_ACT_VA staged, 0 VRAM!)
;   Common ABI:
;     c0[0x160] u64 dst_cp_va   (Compact-Planar destination in permanent slab)
;     c0[0x168] u64 src_raw_va  (Raw GGUF superblocks staged in G_ACT_VA)
;     c0[0x170] u32 total_sb    (Total 256-weight superblocks = M_local * K/256)
;   Launch: grid = ((total_sb + 3) / 4, 1, 1), block = 128, regs = 48, smem = 0x400
; ============================================================================

; Shared Q4_K / Q5_K raw header unpack helper -> R24 = {fp16(mult*dsc), fp16((mult/2)*dsc - dm)}
; Inputs: R16={d, dmin}, R17=sc[0..3], R18=sc[4..7], R19=sc[8..11], R3=sub (0..7)
; args: %1=mult_f32_imm (Q21_F32_32 or Q21_F32_16), %2=half_f32_imm (Q21_F32_16 or Q21_F32_8)
; Clobbers R28..R37, P2. Writes R24! Uses XU bars 2, 3 (waited before returning!).
%macro Q21_REPACK_Q45K_HDR_TO_R24 2
    S_LOP3_I            R28, R3, 3, LOP3_AND, CTRL_ALU(1)   ; j2 = sub & 3 (0..3)
    S_ISETP_U32_I       CMP_GE, P2, R3, 4, CTRL_ALU(1)      ; P2 = (sub >= 4)
    S_MOV_I             R29, 3, CTRL_ALU(6)
    S_ISUB_R            R28, R29, R28, CTRL_ALU(4)          ; 3 - j2
    S_SHF_R_U32_2R      R28, RZ, 29, R28, CTRL_ALU(4)       ; sh = (3 - j2) * 8 (24, 16, 8, 0)

    ; Extract byte j2 from R17 (b0), R18 (b4), R19 (b8)
    S_SHF_L_U32_R       R29, R17, R28, RZ, CTRL_ALU(1)
    S_SHF_L_U32_R       R30, R18, R28, RZ, CTRL_ALU(1)
    S_SHF_L_U32_R       R31, R19, R28, RZ, CTRL_ALU(4)
    S_SHF_R_U32_I       R29, R29, 24, CTRL_ALU(1)           ; b0 = sc[j2]
    S_SHF_R_U32_I       R30, R30, 24, CTRL_ALU(1)           ; b4 = sc[j2+4]
    S_SHF_R_U32_I       R31, R31, 24, CTRL_ALU(4)           ; b8 = sc[j2+8]

    ; Compute sub<4 (R32=sc, R33=m) and sub>=4 (R34=sc, R35=m)
    S_LOP3_I            R32, R29, 63, LOP3_AND, CTRL_ALU(1) ; b0 & 63
    S_LOP3_I            R33, R30, 63, LOP3_AND, CTRL_ALU(1) ; b4 & 63
    S_SHF_R_U32_I       R34, R29, 2,  CTRL_ALU(1)           ; (b0 >> 6) << 4 at bits 4..5
    S_SHF_R_U32_I       R35, R30, 2,  CTRL_ALU(1)           ; (b4 >> 6) << 4 at bits 4..5
    S_LOP3_I            R36, R31, 15, LOP3_AND, CTRL_ALU(1) ; b8 & 15
    S_SHF_R_U32_I       R37, R31, 4,  CTRL_ALU(4)           ; b8 >> 4
    S_LOP3_3I           R34, R34, 48, R36, LOP3_AB_OR_C, CTRL_ALU(1) ; hi sc_u
    S_LOP3_3I           R35, R35, 48, R37, LOP3_AB_OR_C, CTRL_ALU(4) ; hi m_u
    S_SEL_R             R32, R34, R32, P2, CTRL_ALU(1)      ; sc_u (0..63)
    S_SEL_R             R33, R35, R33, P2, CTRL_ALU(4)      ; m_u  (0..63)

    ; Exact FP32 d, dmin, sc, m -> scM = mult*dsc, cb = (mult/2)*dsc - dm
    S_F16_TO_F32_H0     R34, R16, CTRL_ALU(1)               ; d_f32 (9c HADD2.F32)
    S_F16_TO_F32_H1     R35, R16, CTRL_ALU(1)               ; dmin_f32 (9c HADD2.F32)
    S_LOP3_I            R32, R32, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R33, R33, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6) ; >=6c INT->FP32!
    S_FADD_I            R32, R32, F32_NEG_MAGIC_U32, CTRL_ALU(1) ; sc_f32
    S_FADD_I            R33, R33, F32_NEG_MAGIC_U32, CTRL_ALU(6) ; m_f32 (d/dmin >=14c!)
    S_FMUL_R            R32, R34, R32, CTRL_ALU(1)          ; dsc = d * sc
    S_FMUL_R            R33, R35, R33, CTRL_ALU(6)          ; dm  = dmin * m
    S_MOV_I             R36, %2, CTRL_ALU(1)                ; half_mult (16.0f or 8.0f)
    S_FMUL_I            R34, R32, %1, CTRL_ALU(5)           ; scM = mult * dsc (R36>=6c!)
    S_FFMA_NEGC_R       R35, R32, R36, R33, CTRL_ALU(6)     ; cb  = (mult/2)*dsc - dm
    S_F2F_F16_F32       R34, R34, CTRL_WR(2, 1)             ; scM_f16 (bar 2)
    S_F2F_F16_F32       R35, R35, CTRL_WR(3, 4)             ; cb_f16  (bar 3)
    S_PRMT_I            R24, R34, 0x5410, R35, CTRL_WAIT(12, 6) ; hdr = {scM, cb}
%endmacro

; ----------------------------------------------------------------------------
; 1. k_repack_q5k_cp_sm70 (Raw Q5_K 176 B/SB -> Q5K_CP 192 B/SB)
;    grid = ((total_sb + 3) / 4, 1, 1), block = 128, regs = 48 (max <= R37), smem = 0x400
; ----------------------------------------------------------------------------
align 256
k_repack_q5k_cp_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bid
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)       ; lane (0..31)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_cp_va lo
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)              ; dst_cp_va hi
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_raw_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)              ; src_raw_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(4)              ; total_sb

    S_SHF_R_U32_I       R9, R0, 5, CTRL_WAIT(7, 6)          ; warp_id (0..3)
    S_IMAD_I            R9, R1, 4, R9, CTRL_ALU(6)          ; sb_idx = bid*4 + warp_id
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; src_sb (R6:R7) = src_raw_va + sb_idx*176; dst_sb (R4:R5) = dst_cp_va + sb_idx*192
    S_IMAD_WIDE_U32_I   R6, R9, 176, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R9, 192, R4, CTRL_ALU(1)

    ; Coords: R3=sub (l>>2), R26=g (l&3), R27=chunk64 (sub>>1), P1=(sub&1), P0=(g==0)
    S_SHF_R_U32_I       R3,  R2, 2, CTRL_ALU(1)             ; sub (0..7)
    S_LOP3_I            R26, R2, 3, LOP3_AND, CTRL_ALU(4)   ; g (0..3)
    S_SHF_R_U32_I       R27, R3, 1, CTRL_ALU(1)             ; chunk64 (0..3)
    S_LOP3_I            R28, R3, 1, LOP3_AND, CTRL_ALU(1)   ; half (0..1)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_ALU(1)     ; P0 = (g == 0)
    S_SHF_R_U32_2R      R29, RZ, 29, R26, CTRL_ALU(4)       ; j8 = g * 8 (0,8,16,24)
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(1)     ; P1 = (half != 0)
    S_SHF_R_U32_2R      R30, RZ, 27, R27, CTRL_ALU(4)       ; chunk64 * 32
    S_IADD3_R           R30, R30, R29, RZ, CTRL_ALU(4)      ; chunk64*32 + j8
    S_IADD3_I           R30, R30, 48, RZ, CTRL_ALU(1)       ; qs_off = 48 + chunk64*32 + j8
    S_IADD3_I           R29, R29, 16, RZ, CTRL_ALU(6)       ; qh_off = 16 + j8
    S_IMAD_WIDE_U32_I   R14, R30, 1, R6, CTRL_ALU(1)        ; qs_ptr (R14:R15)
    S_IMAD_WIDE_U32_I   R20, R29, 1, R6, CTRL_ALU(6)        ; qh_ptr (R20:R21)

    ; Load 8B qs (R10:R11), 8B qh (R12:R13), 16B header (R16..R19) — ALL 8B/16B aligned!
    S_LDG_E_64_EF       R10, R14, 0, CTRL_WR(0, 1)          ; qs[0..7] (bar 0)
    S_LDG_E_64_EF       R12, R20, 0, CTRL_WR(0, 1)          ; qh[0..7] (bar 0)
    S_LDG_E_128_EF      R16, R6,  0, CTRL_WR(1, 2)          ; d,dmin,scales[12] (bar 1)

    ; Wait bar 0 -> extract 8 x 5-bit quants into R10 (q0..q3) & R11 (q4..q7)
    S_MOV_I             R28, 7, CTRL_WAIT(1, 6)
    S_ISUB_R            R28, R28, R3, CTRL_ALU(4)           ; 7 - sub (0..7)
    S_SHF_R_U32_I       R29, R10, 4, CTRL_ALU(1)            ; qs_lo >> 4
    S_SHF_R_U32_I       R30, R11, 4, CTRL_ALU(1)            ; qs_hi >> 4
    S_SHF_L_U32_R       R12, R12, R28, RZ, CTRL_ALU(1)      ; qh_lo << (7 - sub)
    S_SHF_L_U32_R       R13, R13, R28, RZ, CTRL_ALU(4)      ; qh_hi << (7 - sub)
    S_SEL_R             R10, R29, R10, P1, CTRL_ALU(1)      ; select low/high nibble
    S_SEL_R             R11, R30, R11, P1, CTRL_ALU(1)
    S_LOP3_I            R12, R12, 0x80808080, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0x80808080, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R10, R10, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R12, 3, CTRL_ALU(1)            ; bit 4 in each byte (0x10101010)
    S_SHF_R_U32_I       R13, R13, 3, CTRL_ALU(4)
    S_LOP3_R            R10, R10, R12, LOP3_OR, CTRL_ALU(1) ; bytes {q0, q1, q2, q3}
    S_LOP3_R            R11, R11, R13, LOP3_OR, CTRL_ALU(4) ; bytes {q4, q5, q6, q7}

    ; Pair into {lo16, hi16} -> pack q_lo (R24) & partial p3_4 (R25)
    S_PRMT_I            R20, R10, 0x4140, RZ, CTRL_ALU(1)   ; {q0, q1}
    S_PRMT_I            R21, R10, 0x4342, RZ, CTRL_ALU(1)   ; {q2, q3}
    S_PRMT_I            R22, R11, 0x4140, RZ, CTRL_ALU(1)   ; {q4, q5}
    S_PRMT_I            R23, R11, 0x4342, RZ, CTRL_ALU(4)   ; {q6, q7}

    S_SHF_R_U32_2R      R20, RZ, 27, R20, CTRL_ALU(1)       ; {q0, q1} << 5
    S_SHF_R_U32_2R      R22, RZ, 22, R22, CTRL_ALU(1)       ; {q4, q5} << 10
    S_LOP3_I            R28, R23, 0x00100010, LOP3_AND, CTRL_ALU(1) ; {q6[4], q7[4]}
    S_LOP3_I            R25, R23, 0x000f000f, LOP3_AND, CTRL_ALU(1) ; {q6[3:0], q7[3:0]}
    S_SHF_R_U32_2R      R29, RZ, 30, R26, CTRL_ALU(4)       ; g * 4 (0, 4, 8, 12)
    S_LOP3_R            R24, R20, R21, LOP3_OR, CTRL_ALU(1) ; q01 | q23
    S_SHF_R_U32_2R      R28, RZ, 21, R28, CTRL_ALU(1)       ; {q6[4]@15, q7[4]@31}
    S_SHF_L_U32_R       R25, R25, R29, RZ, CTRL_ALU(4)      ; lane g's nibbles in slot g*4
    S_LOP3_R            R24, R24, R22, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R24, R24, R28, LOP3_OR, CTRL_ALU(1) ; final q_lo!

    ; Store Plane 0: dst_sb + lane*4 (100% coalesced 128B store!)
    S_IMAD_WIDE_U32_I   R14, R2, 4, R4, CTRL_ALU(6)         ; R14:R15 (bar 0 already waited!)
    S_STG_E             R14, 0, R24, CTRL_RD(5, 2)

    ; Combine p3_4 across 4 lanes g=0..3 via 2x SHFL.BFLY -> R25
    S_SHFL_BFLY         R28, R25, 1, CTRL_WR(0, 4)
    S_LOP3_R            R25, R25, R28, LOP3_OR, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R28, R25, 2, CTRL_WR(0, 4)
    S_LOP3_R            R25, R25, R28, LOP3_OR, CTRL_WAIT(1, 4) ; complete p3_4!

    ; Wait bar 1 (header R16..R19) + bar 5 (R24 free from STG!) -> compute hdr -> R24
    S_NOP               CTRL_WAIT(34, 1)
    Q21_REPACK_Q45K_HDR_TO_R24 Q21_F32_32, Q21_F32_16

    ; Store Plane 1: {hdr (R24), p3_4 (R25)} -> dst_sb + 128 + sub*8 (predicated g == 0!)
    S_IMAD_WIDE_U32_I   R14, R3, 8, R4, CTRL_ALU(6)
    S_STG_E_64          R14, 128, R24, CTRL_RD(5, 2), PRED_P0
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2. k_repack_q6k_cp_sm70 (Raw Q6_K 210 B/SB -> Q6K_CP 224 B/SB)
;    NOTE: Raw Q6_K is 210B/SB (2-byte aligned ONLY!) -> uses U16/S8 loads only!
;    grid = ((total_sb + 3) / 4, 1, 1), block = 128, regs = 48 (max <= R37), smem = 0x400
; ----------------------------------------------------------------------------
align 256
k_repack_q6k_cp_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bid
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)       ; lane (0..31)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_cp_va lo
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)              ; dst_cp_va hi
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_raw_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)              ; src_raw_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(4)              ; total_sb

    S_SHF_R_U32_I       R9, R0, 5, CTRL_WAIT(7, 6)          ; warp_id (0..3)
    S_IMAD_I            R9, R1, 4, R9, CTRL_ALU(6)          ; sb_idx
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; src_sb (R6:R7) = src_raw_va + sb_idx*210; dst_sb (R4:R5) = dst_cp_va + sb_idx*224
    S_IMAD_WIDE_U32_I   R6, R9, 210, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R9, 224, R4, CTRL_ALU(1)

    ; Coords: h=l>>4 (0..1), q4=(l>>2)&3 (0..3), pos32=(l&3)*8, sc_idx=l>>1 (0..15)
    S_SHF_R_U32_I       R26, R2, 4, CTRL_ALU(1)             ; h (0..1)
    S_SHF_R_U32_I       R27, R2, 2, CTRL_ALU(1)             ; l >> 2
    S_LOP3_I            R28, R2, 3, LOP3_AND, CTRL_ALU(1)   ; l & 3
    S_SHF_R_U32_I       R3,  R2, 1, CTRL_ALU(1)             ; sc_idx = l >> 1 (0..15)
    S_LOP3_I            R29, R2, 1, LOP3_AND, CTRL_ALU(4)   ; l & 1
    S_LOP3_I            R27, R27, 3, LOP3_AND, CTRL_ALU(1)  ; q4 (0..3)
    S_SHF_R_U32_2R      R28, RZ, 29, R28, CTRL_ALU(1)       ; pos32 = (l & 3) * 8
    S_ISETP_U32_I       CMP_EQ, P0, R29, 0, CTRL_ALU(4)     ; P0 = ((l & 1) == 0)
    S_LOP3_I            R30, R27, 1, LOP3_AND, CTRL_ALU(1)  ; q4 & 1
    S_LOP3_I            R31, R27, 2, LOP3_AND, CTRL_ALU(1)  ; q4 & 2
    S_SHF_R_U32_2R      R32, RZ, 26, R26, CTRL_ALU(1)       ; h * 64
    S_SHF_R_U32_2R      R33, RZ, 27, R26, CTRL_ALU(4)       ; h * 32
    S_SHF_R_U32_2R      R30, RZ, 27, R30, CTRL_ALU(1)       ; (q4 & 1) * 32
    S_ISETP_U32_I       CMP_NE, P1, R31, 0, CTRL_ALU(4)     ; P1 = (q4 >= 2)
    S_IADD3_R           R32, R32, R30, RZ, CTRL_ALU(1)      ; h*64 + (q4&1)*32
    S_IADD3_R           R33, R33, R28, RZ, CTRL_ALU(1)      ; h*32 + pos32
    S_IADD3_I           R34, R3,  192, RZ, CTRL_ALU(4)      ; sc_off = 192 + (l >> 1)
    S_IADD3_R           R32, R32, R28, RZ, CTRL_ALU(1)      ; ql_off = h*64 + (q4&1)*32 + pos32
    S_IADD3_I           R33, R33, 128, RZ, CTRL_ALU(6)      ; qh_off = 128 + h*32 + pos32
    S_IMAD_WIDE_U32_I   R30, R32, 1, R6, CTRL_ALU(1)        ; ql_ptr (R30:R31)
    S_IMAD_WIDE_U32_I   R32, R33, 1, R6, CTRL_ALU(1)        ; qh_ptr (R32:R33)
    S_IMAD_WIDE_U32_I   R34, R34, 1, R6, CTRL_ALU(6)        ; sc_ptr (R34:R35)

    ; Safe 2-byte aligned U16/S8 loads for 210B Q6_K superblock!
    S_LDG_E_U16_EF      R10, R30, 0, CTRL_WR(0, 1)          ; ql[0..1]
    S_LDG_E_U16_EF      R11, R30, 2, CTRL_WR(0, 1)          ; ql[2..3]
    S_LDG_E_U16_EF      R12, R30, 4, CTRL_WR(0, 1)          ; ql[4..5]
    S_LDG_E_U16_EF      R13, R30, 6, CTRL_WR(0, 1)          ; ql[6..7]
    S_LDG_E_U16_EF      R14, R32, 0, CTRL_WR(1, 1)          ; qh[0..1]
    S_LDG_E_U16_EF      R15, R32, 2, CTRL_WR(1, 1)          ; qh[2..3]
    S_LDG_E_U16_EF      R16, R32, 4, CTRL_WR(1, 1)          ; qh[4..5]
    S_LDG_E_U16_EF      R17, R32, 6, CTRL_WR(1, 1)          ; qh[6..7]
    S_LDG_E_S8_EF       R18, R34, 0, CTRL_WR(2, 1)          ; sc_s8
    S_LDG_E_U16_EF      R19, R6, 208, CTRL_WR(2, 2)         ; d_f16

    ; Pack ql bytes (wait bar 0) & qh bytes (wait bar 1)
    S_PRMT_I            R10, R10, 0x5410, R11, CTRL_WAIT(1, 1) ; ql[0..3]
    S_PRMT_I            R11, R12, 0x5410, R13, CTRL_ALU(1)     ; ql[4..7]
    S_PRMT_I            R12, R14, 0x5410, R15, CTRL_WAIT(2, 1) ; qh[0..3]
    S_PRMT_I            R13, R16, 0x5410, R17, CTRL_ALU(1)     ; qh[4..7]
    S_SHF_R_U32_2R      R28, RZ, 31, R27, CTRL_ALU(4)          ; q4 * 2 (0, 2, 4, 6)
    S_MOV_I             R29, 6, CTRL_ALU(6)
    S_ISUB_R            R28, R29, R28, CTRL_ALU(4)             ; sh = 6 - q4*2 (6, 4, 2, 0)

    S_SHF_R_U32_I       R29, R10, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R11, 4, CTRL_ALU(1)
    S_SHF_L_U32_R       R12, R12, R28, RZ, CTRL_ALU(1)         ; qh[0..3] << (6 - q4*2)
    S_SHF_L_U32_R       R13, R13, R28, RZ, CTRL_ALU(4)         ; qh[4..7] << (6 - q4*2)
    S_SEL_R             R10, R29, R10, P1, CTRL_ALU(1)
    S_SEL_R             R11, R36, R11, P1, CTRL_ALU(1)
    S_LOP3_I            R12, R12, 0xc0c0c0c0, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R13, R13, 0xc0c0c0c0, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R10, R10, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R12, 2, CTRL_ALU(1)               ; bits 4..5 in each byte (0x30303030)
    S_SHF_R_U32_I       R13, R13, 2, CTRL_ALU(4)
    S_LOP3_R            R10, R10, R12, LOP3_OR, CTRL_ALU(1)    ; bytes {q0, q1, q2, q3} (0..63)
    S_LOP3_R            R11, R11, R13, LOP3_OR, CTRL_ALU(4)    ; bytes {q4, q5, q6, q7} (0..63)

    ; Pair into {lo16, hi16} -> pack q012 (R24) & q3 (R25)
    S_PRMT_I            R20, R10, 0x4140, RZ, CTRL_ALU(1)      ; {q0, q1}
    S_PRMT_I            R21, R10, 0x4342, RZ, CTRL_ALU(1)      ; {q2, q3}
    S_PRMT_I            R22, R11, 0x4140, RZ, CTRL_ALU(1)      ; {q4, q5}
    S_PRMT_I            R23, R11, 0x4342, RZ, CTRL_ALU(4)      ; {q6, q7}

    ; q012 = (q01<<4) | (q23<<10) | (q45 & 0x000f000f)
    S_SHF_R_U32_2R      R20, RZ, 28, R20, CTRL_ALU(1)          ; q0@4..9, q1@20..25
    S_SHF_R_U32_2R      R21, RZ, 22, R21, CTRL_ALU(1)          ; q2@10..15, q3@26..31
    S_LOP3_I            R28, R22, 0x000f000f, LOP3_AND, CTRL_ALU(1) ; q4[3:0]@0..3, q5[3:0]@16..19
    ; q3 = ((q4>>4)&3) | ((q5>>18)&12) | ((q6&63)<<4) | ((q7>>6)&0xfc00)
    S_SHF_R_U32_I       R29, R22, 4,  CTRL_ALU(1)              ; q4[5:4]@0..1
    S_SHF_R_U32_I       R36, R22, 18, CTRL_ALU(1)              ; q5[5:4]@2..3
    S_SHF_R_U32_2R      R37, RZ, 28, R23, CTRL_ALU(1)          ; q6[5:0]@4..9
    S_SHF_R_U32_I       R23, R23, 6,  CTRL_ALU(1)              ; q7[5:0]@10..15
    S_LOP3_R            R24, R20, R21, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R29, R29, 3,      LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R36, R36, 12,     LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R37, 0x03f0, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R23, R23, 0xfc00, LOP3_AND, CTRL_ALU(1)
    S_LOP3_R            R24, R24, R28, LOP3_OR, CTRL_ALU(1)    ; final q012!
    S_LOP3_R            R25, R29, R36, LOP3_OR, CTRL_ALU(2)    ; R23 gap = 1+1+2 = 4c!
    S_LOP3_R            R37, R37, R23, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R25, R25, R37, LOP3_OR, CTRL_ALU(1)    ; final q3!

    ; Store Plane 0 (q012) & Plane 1 (q3)
    S_IMAD_WIDE_U32_I   R30, R2, 4, R4, CTRL_ALU(1)            ; dst_sb + lane*4
    S_IMAD_WIDE_U32_I   R32, R2, 2, R4, CTRL_ALU(6)            ; dst_sb + lane*2
    S_STG_E             R30, 0,   R24, CTRL_RD(5, 1)
    S_STG_E_U16         R32, 128, R25, CTRL_RD(5, 2)

    ; Wait bar 2 (R18=sc_s8, R19=d_f16) -> exact FP32 sc64 = 64.0f * d * sc -> FP16 -> Plane 2!
    S_F16_TO_F32_H0     R20, R19, CTRL_WAIT(4, 1)              ; d_f32 (9c HADD2.F32)
    S_LOP3_I            R21, R18, 0xff, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R21, R21, 0x80, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_I            R21, R21, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6) ; >=6c INT->FP32!
    S_FADD_I            R21, R21, F32_NEG_MAGIC_P128, CTRL_ALU(6)     ; sc_f32 (d_f32>=21c!)
    S_FMUL_R            R20, R20, R21, CTRL_ALU(6)             ; d * sc
    S_FMUL_I            R20, R20, Q21_F32_64, CTRL_ALU(6)      ; 64 * d * sc
    S_F2F_F16_F32       R20, R20, CTRL_WR(3, 4)                ; sc64_f16 (bar 3)

    S_IMAD_WIDE_U32_I   R34, R3, 2, R4, CTRL_WAIT(40, 6)       ; wait bar 5 (32) + bar 3 (8)
    S_STG_E_U16         R34, 192, R20, CTRL_RD(5, 2), PRED_P0  ; even lanes write Plane 2!
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3. k_repack_q4k_cp_sm70 (Raw Q4_K 144 B/SB -> Q4K_CP 160 B/SB)
;    grid = ((total_sb + 3) / 4, 1, 1), block = 128, regs = 48 (max <= R37), smem = 0x400
; ----------------------------------------------------------------------------
align 256
k_repack_q4k_cp_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; dst_cp_va lo
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)              ; dst_cp_va hi
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_raw_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)              ; src_raw_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(4)              ; total_sb

    S_SHF_R_U32_I       R9, R0, 5, CTRL_WAIT(7, 6)          ; warp_id (0..3)
    S_IMAD_I            R9, R1, 4, R9, CTRL_ALU(6)          ; sb_idx
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; src_sb = src_raw_va + sb_idx*144 (16B-aligned!); dst_sb = dst_cp_va + sb_idx*160 (32B-aligned!)
    S_IMAD_WIDE_U32_I   R6, R9, 144, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R9, 160, R4, CTRL_ALU(1)

    S_SHF_R_U32_I       R3,  R2, 2, CTRL_ALU(1)             ; sub (0..7)
    S_LOP3_I            R26, R2, 3, LOP3_AND, CTRL_ALU(4)   ; g (0..3)
    S_SHF_R_U32_I       R27, R3, 1, CTRL_ALU(1)             ; chunk64 (0..3)
    S_LOP3_I            R28, R3, 1, LOP3_AND, CTRL_ALU(1)   ; half (0..1)
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_ALU(1)     ; P0 = (g == 0)
    S_SHF_R_U32_2R      R29, RZ, 29, R26, CTRL_ALU(4)       ; j8 = g * 8
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(1)     ; P1 = (half != 0)
    S_SHF_R_U32_2R      R30, RZ, 27, R27, CTRL_ALU(4)       ; chunk64 * 32
    S_IADD3_R           R30, R30, R29, RZ, CTRL_ALU(4)
    S_IADD3_I           R30, R30, 16, RZ, CTRL_ALU(6)       ; qs_off = 16 + chunk64*32 + j8
    S_IMAD_WIDE_U32_I   R14, R30, 1, R6, CTRL_ALU(6)        ; qs_ptr

    S_LDG_E_64_EF       R10, R14, 0, CTRL_WR(0, 1)          ; qs[0..7] (bar 0)
    S_LDG_E_128_EF      R16, R6,  0, CTRL_WR(1, 2)          ; d,dmin,scales[12] (bar 1)

    S_SHF_R_U32_I       R29, R10, 4, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R30, R11, 4, CTRL_ALU(4)
    S_SEL_R             R10, R29, R10, P1, CTRL_ALU(1)
    S_SEL_R             R11, R30, R11, P1, CTRL_ALU(4)
    S_LOP3_I            R10, R10, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(4)

    S_PRMT_I            R20, R10, 0x4140, RZ, CTRL_ALU(1)   ; {q0@0..3, q1@16..19}
    S_PRMT_I            R21, R10, 0x4342, RZ, CTRL_ALU(1)   ; {q2@0..3, q3@16..19}
    S_PRMT_I            R22, R11, 0x4140, RZ, CTRL_ALU(1)   ; {q4@0..3, q5@16..19}
    S_PRMT_I            R23, R11, 0x4342, RZ, CTRL_ALU(4)   ; {q6@0..3, q7@16..19}

    S_SHF_R_U32_2R      R21, RZ, 28, R21, CTRL_ALU(1)       ; q2@4..7,  q3@20..23
    S_SHF_R_U32_2R      R22, RZ, 24, R22, CTRL_ALU(1)       ; q4@8..11, q5@24..27
    S_SHF_R_U32_2R      R23, RZ, 20, R23, CTRL_ALU(4)       ; q6@12..15, q7@28..31
    S_LOP3_R            R20, R20, R21, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R22, R22, R23, LOP3_OR, CTRL_ALU(4)
    S_LOP3_R            R24, R20, R22, LOP3_OR, CTRL_ALU(1) ; final qs_cp!

    ; Store Plane 0: dst_sb + lane*4
    S_IMAD_WIDE_U32_I   R14, R2, 4, R4, CTRL_ALU(6)
    S_STG_E             R14, 0, R24, CTRL_RD(5, 2)

    ; Wait bar 1 (header R16..R19) + bar 5 (R24 free!) -> compute hdr -> R24
    S_NOP               CTRL_WAIT(34, 1)
    Q21_REPACK_Q45K_HDR_TO_R24 Q21_F32_16, Q21_F32_8

    ; Store Plane 1: hdr -> dst_sb + 128 + sub*4 (predicated g == 0!)
    S_IMAD_WIDE_U32_I   R14, R3, 4, R4, CTRL_ALU(6)
    S_STG_E             R14, 128, R24, CTRL_RD(5, 2), PRED_P0
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; GROUP 2: 8-WARP 100% FP16x2 BN=8 HMMA COMPACT-PLANAR GEMV KERNELS
;   Drop-in identical cbuf0 ABI to Q19 raw BN=8 HMMA GEMVs (emit_bn8_gemm)!
;   Launch: grid = (M/32, split_k, 1), block = 256, regs = 64 (max <= R61),
;           smem = 0x5000 (96 KB SMEM carveout 0x19 -> 4 CTAs/SM = 32 warps/SM!)
; ============================================================================

; ----------------------------------------------------------------------------
; 4. k_gemv_bn8_hmma_q5k_cp_sm70 (Q5K_CP 192 B/SB: 2 LDGs/row, 21 unpack insts = 0.109/B!)
; ----------------------------------------------------------------------------
%macro Q21_Q5K_CP_UNPACK_ROW 5
    ; %1=q_lo, %2=hdr, %3=p3_4, %4=st_base_reg (R59 or R61), %5=st_off (0/1024/2048/3072)
    Q21_Q5K_CP_UNPACK_TO_R32 %1, %2, %3, 32
    S_STS_128           %4, (%5), R32, CTRL_RD(5, 2)
%endmacro

align 256
k_gemv_bn8_hmma_q5k_cp_sm70:
    Q21_BN8_CP_SETUP_8W q5cp, 192
    Q21_BUILD_W_SMEM_BASE
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)     ; {1.0h, 1.0h}
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1) ; {-1.5h, -1.5h}

    ; Invariants: R44=lane*4, R45=128+(lane>>2)*8, R47=(3-(lane&3))*4 (repurposes warp_id!)
    S_SHF_R_U32_2R      R44, RZ, 30, R58, CTRL_ALU(1)       ; qlo_off = lane * 4
    S_SHF_R_U32_I       R26, R58, 2, CTRL_ALU(1)            ; sub = lane >> 2
    S_LOP3_I            R27, R58, 3, LOP3_AND, CTRL_ALU(1)  ; g = lane & 3
    S_MOV_I             R28, 3, CTRL_ALU(6)
    S_SHF_R_U32_2R      R45, RZ, 29, R26, CTRL_ALU(1)       ; sub * 8
    S_ISUB_R            R47, R28, R27, CTRL_ALU(4)          ; 3 - g
    S_IADD3_I           R45, R45, 128, RZ, CTRL_ALU(1)      ; hp_off = 128 + sub*8
    S_SHF_R_U32_2R      R47, RZ, 30, R47, CTRL_ALU(6)       ; sh_p3 = (3 - g)*4 (12,8,4,0)

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q5cp_ep, PRED_P2, CTRL_ALU(5)

    ; --- Prologue: prefetch SB 0 Row 0 -> Buf A (R10:R11={hdr,p3_4}, R12=q_lo, bar 3) + X (bar 4) ---
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; qlo_ptr (R8:R9)
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(6)       ; hp_ptr  (R36:R37)
    S_LDG_E_64_EF       R10, R36, 0, CTRL_WR(3, 1)          ; {hdr, p3_4} (EVEN reg pair!)
    S_LDG_E_EF          R12, R8,  0, CTRL_WR(3, 1)          ; q_lo
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0 ; X (bar 4)

.q5cp_klp:
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_WAIT(40, 1) ; wait X STS (32) + Row 0 (8)

    ; === Row 0 -> prefetch Row 1 (Buf B: R16:R17, R18, bar 1) -> unpack Row 0 (+0) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R36, CTRL_ALU(6)
    S_LDG_E_64_EF       R16, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_EF          R18, R8,  0, CTRL_WR(1, 2)
    Q21_Q5K_CP_UNPACK_ROW R12, R10, R11, R59, 0

    ; === Row 1 -> prefetch Row 2 (Buf A: R10:R11, R12, bar 3) -> unpack Row 1 (+1024) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R22, CTRL_ALU(6)
    S_LDG_E_64_EF       R10, R22, 0, CTRL_WR(3, 1)
    S_LDG_E_EF          R12, R8,  0, CTRL_WR(3, 2)
    Q21_Q5K_CP_UNPACK_ROW R18, R16, R17, R61, 1024

    ; === Row 2 -> prefetch Row 3 (Buf B: R16:R17, R18, bar 1) -> unpack Row 2 (+2048) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R22, CTRL_ALU(6)
    S_LDG_E_64_EF       R16, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_EF          R18, R8,  0, CTRL_WR(1, 2)
    Q21_Q5K_CP_UNPACK_ROW R12, R10, R11, R59, 2048

    ; === Row 3 -> advance SB & prefetch NEXT SB Row 0 (bar 3) BEFORE Row 3 unpack + HMMA! ===
    S_IMAD_WIDE_U32_I   R40, R55, 192, R40, CTRL_WAIT(2, 1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; next qlo_ptr
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(10)      ; next hp_ptr (P6>=12c!)
    S_LDG_E_64_EF       R10, R36, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R12, R8,  0, CTRL_WR(3, 1), PRED_P6
    Q21_Q5K_CP_UNPACK_ROW R18, R16, R17, R61, 3072

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q21_BN8_HMMA_K32
    S_BAR_SYNC          CTRL_WAIT(2, 6)

    S_BRA               .q5cp_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .q5cp_klp, PRED_PT, CTRL_ALU(5)

.q5cp_ep:
    S_NOP               CTRL_WAIT(8, 1)
    Q21_BN8_8W_KRED_EPILOGUE q5cp

; ----------------------------------------------------------------------------
; 5. k_gemv_bn8_hmma_q6k_cp_sm70 (Q6K_CP 224 B/SB: 3 LDGs/row, 22 unpack insts = 0.098/B!)
; ----------------------------------------------------------------------------
%macro Q21_Q6K_CP_UNPACK_ROW 5
    ; %1=q012, %2=q3, %3=sc64, %4=st_base_reg (R59 or R61), %5=st_off (0/1024/2048/3072)
    Q21_Q6K_CP_UNPACK_TO_R32 %1, %2, %3, 32
    S_STS_128           %4, (%5), R32, CTRL_RD(5, 2)
%endmacro

align 256
k_gemv_bn8_hmma_q6k_cp_sm70:
    Q21_BN8_CP_SETUP_8W q6cp, 224
    Q21_BUILD_W_SMEM_BASE
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)

    ; Invariants: R44=lane*4, R45=128+lane*2, R47=192+(lane>>1)*2 (repurposes warp_id!)
    S_SHF_R_U32_2R      R44, RZ, 30, R58, CTRL_ALU(1)       ; lane * 4
    S_SHF_R_U32_2R      R45, RZ, 31, R58, CTRL_ALU(1)       ; lane * 2
    S_SHF_R_U32_I       R47, R58, 1, CTRL_ALU(4)            ; lane >> 1
    S_IADD3_I           R45, R45, 128, RZ, CTRL_ALU(1)      ; 128 + lane*2
    S_SHF_R_U32_2R      R47, RZ, 31, R47, CTRL_ALU(4)       ; (lane >> 1) * 2
    S_IADD3_I           R47, R47, 192, RZ, CTRL_ALU(6)      ; 192 + (lane >> 1)*2

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q6cp_ep, PRED_P2, CTRL_ALU(5)

    ; --- Prologue: prefetch SB 0 Row 0 -> Buf A (R10=q012, R11=q3, R12=sc64, bar 3) + X (bar 4) ---
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; q012_ptr (R8:R9)
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(1)       ; q3_ptr   (R36:R37)
    S_IMAD_WIDE_U32_I   R38, R47, 1, R40, CTRL_ALU(6)       ; sc_ptr   (R38:R39)
    S_LDG_E_EF          R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R11, R36, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R38, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.q6cp_klp:
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_WAIT(40, 1) ; wait X STS (32) + Row 0 (8)

    ; === Row 0 -> prefetch Row 1 (Buf B: R16..R18, bar 1) -> unpack Row 0 (+0) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R24, R55, R46, R38, CTRL_ALU(6)
    S_LDG_E_EF          R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R17, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R18, R24, 0, CTRL_WR(1, 2)
    Q21_Q6K_CP_UNPACK_ROW R10, R11, R12, R59, 0

    ; === Row 1 -> prefetch Row 2 (Buf A: R10..R12, bar 3) -> unpack Row 1 (+1024) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R24, R55, R46, R24, CTRL_ALU(6)
    S_LDG_E_EF          R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R11, R22, 0, CTRL_WR(3, 1)
    S_LDG_E_U16_EF      R12, R24, 0, CTRL_WR(3, 2)
    Q21_Q6K_CP_UNPACK_ROW R16, R17, R18, R61, 1024

    ; === Row 2 -> prefetch Row 3 (Buf B: R16..R18, bar 1) -> unpack Row 2 (+2048) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R24, R55, R46, R24, CTRL_ALU(6)
    S_LDG_E_EF          R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R17, R22, 0, CTRL_WR(1, 1)
    S_LDG_E_U16_EF      R18, R24, 0, CTRL_WR(1, 2)
    Q21_Q6K_CP_UNPACK_ROW R10, R11, R12, R59, 2048

    ; === Row 3 -> advance SB & prefetch NEXT SB Row 0 (bar 3) BEFORE Row 3 unpack + HMMA! ===
    S_IMAD_WIDE_U32_I   R40, R55, 224, R40, CTRL_WAIT(2, 1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; next q012_ptr
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(1)       ; next q3_ptr
    S_IMAD_WIDE_U32_I   R38, R47, 1, R40, CTRL_ALU(10)      ; next sc_ptr (P6>=13c!)
    S_LDG_E_EF          R10, R8,  0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R11, R36, 0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_U16_EF      R12, R38, 0, CTRL_WR(3, 1), PRED_P6
    Q21_Q6K_CP_UNPACK_ROW R16, R17, R18, R61, 3072

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q21_BN8_HMMA_K32
    S_BAR_SYNC          CTRL_WAIT(2, 6)

    S_BRA               .q6cp_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .q6cp_klp, PRED_PT, CTRL_ALU(5)

.q6cp_ep:
    S_NOP               CTRL_WAIT(8, 1)
    Q21_BN8_8W_KRED_EPILOGUE q6cp

; ----------------------------------------------------------------------------
; 6. k_gemv_bn8_hmma_q4k_cp_sm70 (Q4K_CP 160 B/SB: 2 LDGs/row, 19 unpack insts = 0.119/B!)
; ----------------------------------------------------------------------------
%macro Q21_Q4K_CP_UNPACK_ROW 4
    ; %1=qs, %2=hdr, %3=st_base_reg (R59 or R61), %4=st_off (0/1024/2048/3072)
    Q21_Q4K_CP_UNPACK_TO_R32 %1, %2, 32
    S_STS_128           %3, (%4), R32, CTRL_RD(5, 2)
%endmacro

align 256
k_gemv_bn8_hmma_q4k_cp_sm70:
    Q21_BN8_CP_SETUP_8W q4cp, 160
    Q21_BUILD_W_SMEM_BASE
    S_MOV_I             R56, Q21_F16X2_ONE, CTRL_ALU(1)
    S_MOV_I             R60, Q21_F16X2_NEG_1P5, CTRL_ALU(1)

    ; Invariants: R44=lane*4, R45=128+(lane>>2)*4
    S_SHF_R_U32_2R      R44, RZ, 30, R58, CTRL_ALU(1)       ; qs_off = lane * 4
    S_SHF_R_U32_I       R26, R58, 2, CTRL_ALU(4)            ; sub = lane >> 2
    S_SHF_R_U32_2R      R45, RZ, 30, R26, CTRL_ALU(4)       ; sub * 4
    S_IADD3_I           R45, R45, 128, RZ, CTRL_ALU(6)      ; hdr_off = 128 + sub*4

    S_ISETP_U32_R       CMP_GE, P2, R53, R54, CTRL_YLD(13)
    S_BRA               .q4cp_ep, PRED_P2, CTRL_ALU(5)

    ; --- Prologue: prefetch SB 0 Row 0 -> Buf A (R10=qs, R11=hdr, bar 3) + X (bar 4) ---
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; qs_ptr  (R8:R9)
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(6)       ; hdr_ptr (R36:R37)
    S_LDG_E_EF          R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_EF          R11, R36, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0

.q4cp_klp:
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R17, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R18, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R19, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R48, 0, R16, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R42, R55, 512, R42, CTRL_WAIT(40, 1) ; wait X STS (32) + Row 0 (8)

    ; === Row 0 -> prefetch Row 1 (Buf B: R16, R17, bar 1) -> unpack Row 0 (+0) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R36, CTRL_ALU(6)
    S_LDG_E_EF          R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_EF          R17, R22, 0, CTRL_WR(1, 2)
    Q21_Q4K_CP_UNPACK_ROW R10, R11, R59, 0

    ; === Row 1 -> prefetch Row 2 (Buf A: R10, R11, bar 3) -> unpack Row 1 (+1024) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R22, CTRL_ALU(6)
    S_LDG_E_EF          R10, R8,  0, CTRL_WR(3, 1)
    S_LDG_E_EF          R11, R22, 0, CTRL_WR(3, 2)
    Q21_Q4K_CP_UNPACK_ROW R16, R17, R61, 1024

    ; === Row 2 -> prefetch Row 3 (Buf B: R16, R17, bar 1) -> unpack Row 2 (+2048) ===
    S_IMAD_WIDE_U32_R   R8,  R55, R46, R8,  CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R22, R55, R46, R22, CTRL_ALU(6)
    S_LDG_E_EF          R16, R8,  0, CTRL_WR(1, 1)
    S_LDG_E_EF          R17, R22, 0, CTRL_WR(1, 2)
    Q21_Q4K_CP_UNPACK_ROW R10, R11, R59, 2048

    ; === Row 3 -> advance SB & prefetch NEXT SB Row 0 (bar 3) BEFORE Row 3 unpack + HMMA! ===
    S_IMAD_WIDE_U32_I   R40, R55, 160, R40, CTRL_WAIT(2, 1)
    S_IADD3_I           R53, R53, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P6, R53, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R44, 1, R40, CTRL_ALU(1)       ; next qs_ptr
    S_IMAD_WIDE_U32_I   R36, R45, 1, R40, CTRL_ALU(10)      ; next hdr_ptr (P6>=12c!)
    S_LDG_E_EF          R10, R8,  0, CTRL_WR(3, 1), PRED_P6
    S_LDG_E_EF          R11, R36, 0, CTRL_WR(3, 1), PRED_P6
    Q21_Q4K_CP_UNPACK_ROW R16, R17, R61, 3072

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    Q21_BN8_HMMA_K32
    S_BAR_SYNC          CTRL_WAIT(2, 6)

    S_BRA               .q4cp_ep, PRED_NP6, CTRL_ALU(5)
    S_LDG_E_128         R16, R42, 0, CTRL_WR(4, 2), PRED_P0
    S_BRA               .q4cp_klp, PRED_PT, CTRL_ALU(5)

.q4cp_ep:
    S_NOP               CTRL_WAIT(8, 1)
    Q21_BN8_8W_KRED_EPILOGUE q4cp

; ============================================================================
; GROUP 3: PREFILL RUNTIME DEQUANT FALLBACK KERNELS (B=1..512, 1x STG.E.128!)
;   Drop-in identical ABI to kernels_dequant_sm70.asm (get_dq_koff):
;     c0[0x160] u64 out_f16_va  ([M, K] row-major FP16, 16-byte aligned)
;     c0[0x168] u64 src_cp_va   (Compact-Planar weights in HBM2)
;     c0[0x170] u32 total_sb    (M * (K / 256))
;   Launch: grid = ((total_sb + 3) / 4, 1, 1), block = 128, regs = 48, smem = 0
;   Note: Uses registers <= R44 (R32..R35 for STG.E.128, R42..R44 invariants)
;         so max_r <= R44 -> fits QMD regs=48 with zero spill!
; ============================================================================

; Shared prologue for all 3 prefill DQ kernels:
; Sets: R2=lane (0..31), R4:R5=out_lane_ptr, R6:R7=src_sb_ptr, R42=0x3c003c00, R43=0xbe00be00
%macro Q21_DQ_CP_PROLOGUE 1
    ; %1 = cp_sb_bytes (192 / 224 / 160)
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..127)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; bid
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)       ; lane (0..31)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; out_f16_va lo
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)              ; out_f16_va hi
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; src_cp_va lo
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)              ; src_cp_va hi
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; total_sb
    S_MOV_I             R42, Q21_F16X2_ONE, CTRL_ALU(1)     ; {1.0h, 1.0h}
    S_MOV_I             R43, Q21_F16X2_NEG_1P5, CTRL_ALU(4) ; {-1.5h, -1.5h}

    S_SHF_R_U32_I       R9, R0, 5, CTRL_WAIT(7, 6)          ; warp_id (0..3)
    S_IMAD_I            R9, R1, 4, R9, CTRL_ALU(6)          ; sb_idx
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; out_lane_ptr (R4:R5) = out_f16_va + sb_idx*512 + lane*16
    S_IMAD_WIDE_U32_I   R4, R9, 512, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R9, %1,  R6, CTRL_ALU(6)        ; src_sb_ptr (R6:R7)
    S_IMAD_WIDE_U32_I   R4, R2, 16,  R4, CTRL_ALU(1)        ; out_lane_ptr
%endmacro

; ----------------------------------------------------------------------------
; 7. k_dq_q5k_cp_f16_sm70 (Q5K_CP 192 B/SB -> 512 B FP16 via 1x STG.E.128!)
;    regs = 48 (max <= R44), smem = 0
; ----------------------------------------------------------------------------
align 256
k_dq_q5k_cp_f16_sm70:
    Q21_DQ_CP_PROLOGUE 192

    S_SHF_R_U32_I       R14, R2, 2, CTRL_ALU(1)             ; sub = lane >> 2
    S_LOP3_I            R15, R2, 3, LOP3_AND, CTRL_ALU(1)   ; g = lane & 3
    S_MOV_I             R16, 3, CTRL_ALU(6)
    S_SHF_R_U32_2R      R17, RZ, 29, R14, CTRL_ALU(1)       ; sub * 8
    S_ISUB_R            R44, R16, R15, CTRL_ALU(4)          ; 3 - g
    S_IADD3_I           R17, R17, 128, RZ, CTRL_ALU(1)      ; 128 + sub*8
    S_SHF_R_U32_2R      R44, RZ, 30, R44, CTRL_ALU(4)       ; sh_p3 = (3 - g)*4
    S_IMAD_WIDE_U32_I   R18, R2,  4, R6, CTRL_ALU(1)        ; qlo_ptr
    S_IMAD_WIDE_U32_I   R20, R17, 1, R6, CTRL_ALU(6)        ; hp_ptr

    S_LDG_E_64_EF       R10, R20, 0, CTRL_WR(0, 1)          ; R10=hdr, R11=p3_4
    S_LDG_E_EF          R12, R18, 0, CTRL_WR(0, 2)          ; R12=q_lo

    ; Core 20-inst centered FP16x2 unpack (R42=0x3c003c00, R43=0xbe00be00, R44=sh_p3, 36c!)
    S_SHF_L_U32_R       R28, R11, R44, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R26, R10, 0x1010, RZ, CTRL_ALU(1)   ; sc32_h2
    S_PRMT_I            R27, R10, 0x3232, RZ, CTRL_ALU(1)   ; cb_h2
    S_LOP3_3I           R32, R12, 0x03e003e0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_I       R28, R28, 7,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R33, RZ,  27, R12, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R12, 5,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R12, 6,  CTRL_ALU(1)
    S_LOP3_3I           R28, R28, 0x01e001e0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_HADD2_R           R32, R32, R43, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x03e003e0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x03e003e0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R35, 0x02000200, R28, LOP3_AB_OR_C, CTRL_ALU(4)
    S_HADD2_R           R33, R33, R43, CTRL_ALU(1)
    S_HADD2_R           R34, R34, R43, CTRL_ALU(1)
    S_HADD2_R           R35, R35, R43, CTRL_ALU(1)
    S_HFMA2_R           R32, R32, R26, R27, CTRL_ALU(6)
    S_HFMA2_R           R33, R33, R26, R27, CTRL_ALU(1)
    S_HFMA2_R           R34, R34, R26, R27, CTRL_ALU(1)
    S_HFMA2_R           R35, R35, R26, R27, CTRL_ALU(9)

    S_STG_E_128         R4, 0, R32, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 8. k_dq_q6k_cp_f16_sm70 (Q6K_CP 224 B/SB -> 512 B FP16 via 1x STG.E.128!)
;    regs = 48 (max <= R43), smem = 0
; ----------------------------------------------------------------------------
align 256
k_dq_q6k_cp_f16_sm70:
    Q21_DQ_CP_PROLOGUE 224

    S_SHF_R_U32_2R      R14, RZ, 31, R2, CTRL_ALU(1)        ; lane * 2
    S_SHF_R_U32_I       R15, R2, 1,  CTRL_ALU(4)            ; lane >> 1
    S_IADD3_I           R14, R14, 128, RZ, CTRL_ALU(1)      ; 128 + lane*2
    S_SHF_R_U32_2R      R15, RZ, 31, R15, CTRL_ALU(4)       ; (lane >> 1) * 2
    S_IADD3_I           R15, R15, 192, RZ, CTRL_ALU(6)      ; 192 + (lane >> 1)*2
    S_IMAD_WIDE_U32_I   R18, R2,  4, R6, CTRL_ALU(1)        ; q012_ptr
    S_IMAD_WIDE_U32_I   R20, R14, 1, R6, CTRL_ALU(1)        ; q3_ptr
    S_IMAD_WIDE_U32_I   R22, R15, 1, R6, CTRL_ALU(6)        ; sc_ptr

    S_LDG_E_EF          R10, R18, 0, CTRL_WR(0, 1)          ; q012
    S_LDG_E_U16_EF      R11, R20, 0, CTRL_WR(0, 1)          ; q3
    S_LDG_E_U16_EF      R12, R22, 0, CTRL_WR(0, 2)          ; sc64

    ; Core 21-inst centered FP16x2 unpack (R42=0x3c003c00, R43=0xbe00be00)
    S_PRMT_I            R26, R12, 0x1010, RZ, CTRL_WAIT(1, 1)
    S_LOP3_3I           R32, R10, 0x03f003f0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R10, 6,  CTRL_ALU(1)
    S_SHF_R_U32_2R      R34, RZ,  28, R10, CTRL_ALU(1)
    S_SHF_R_U32_2R      R28, RZ,  24, R11, CTRL_ALU(1)
    S_SHF_R_U32_2R      R29, RZ,  10, R11, CTRL_ALU(1)
    S_SHF_R_U32_2R      R35, RZ,  22, R11, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x03f003f0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x00f000f0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R11, R11, 0x000003f0, R42, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R34, R28, 0x00000300, R34, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R35, 0x03f00000, R11, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R34, R29, 0x03000000, R34, LOP3_AB_OR_C, CTRL_ALU(4)
    S_HADD2_R           R32, R32, R43, CTRL_ALU(1)
    S_HADD2_R           R33, R33, R43, CTRL_ALU(1)
    S_HADD2_R           R34, R34, R43, CTRL_ALU(1)
    S_HADD2_R           R35, R35, R43, CTRL_ALU(6)
    S_HMUL2_R           R32, R32, R26, CTRL_ALU(1)
    S_HMUL2_R           R33, R33, R26, CTRL_ALU(1)
    S_HMUL2_R           R34, R34, R26, CTRL_ALU(1)
    S_HMUL2_R           R35, R35, R26, CTRL_ALU(9)

    S_STG_E_128         R4, 0, R32, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 9. k_dq_q4k_cp_f16_sm70 (Q4K_CP 160 B/SB -> 512 B FP16 via 1x STG.E.128!)
;    regs = 48 (max <= R43), smem = 0
; ----------------------------------------------------------------------------
align 256
k_dq_q4k_cp_f16_sm70:
    Q21_DQ_CP_PROLOGUE 160

    S_SHF_R_U32_I       R14, R2, 2, CTRL_ALU(4)             ; sub = lane >> 2
    S_SHF_R_U32_2R      R14, RZ, 30, R14, CTRL_ALU(4)       ; sub * 4
    S_IADD3_I           R14, R14, 128, RZ, CTRL_ALU(6)      ; 128 + sub*4
    S_IMAD_WIDE_U32_I   R18, R2,  4, R6, CTRL_ALU(1)        ; qs_ptr
    S_IMAD_WIDE_U32_I   R20, R14, 1, R6, CTRL_ALU(6)        ; hdr_ptr

    S_LDG_E_EF          R10, R18, 0, CTRL_WR(0, 1)          ; qs
    S_LDG_E_EF          R11, R20, 0, CTRL_WR(0, 2)          ; hdr

    ; Core 18-inst centered FP16x2 unpack (R42=0x3c003c00, R43=0xbe00be00)
    S_PRMT_I            R26, R11, 0x1010, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R27, R11, 0x3232, RZ, CTRL_ALU(1)
    S_SHF_R_U32_2R      R32, RZ,  26, R10, CTRL_ALU(1)
    S_SHF_R_U32_2R      R33, RZ,  30, R10, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R10, 2,  CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R10, 6,  CTRL_ALU(1)
    S_LOP3_3I           R32, R32, 0x03c003c0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R33, 0x03c003c0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R34, 0x03c003c0, R42, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R35, 0x03c003c0, R42, LOP3_AB_OR_C, CTRL_ALU(3)
    S_HADD2_R           R32, R32, R43, CTRL_ALU(1)
    S_HADD2_R           R33, R33, R43, CTRL_ALU(1)
    S_HADD2_R           R34, R34, R43, CTRL_ALU(1)
    S_HADD2_R           R35, R35, R43, CTRL_ALU(6)
    S_HFMA2_R           R32, R32, R26, R27, CTRL_ALU(1)
    S_HFMA2_R           R33, R33, R26, R27, CTRL_ALU(1)
    S_HFMA2_R           R34, R34, R26, R27, CTRL_ALU(1)
    S_HFMA2_R           R35, R35, R26, R27, CTRL_ALU(9)

    S_STG_E_128         R4, 0, R32, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
