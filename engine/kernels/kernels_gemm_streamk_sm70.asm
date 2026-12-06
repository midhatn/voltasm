; ============================================================================
; kernels_gemm_streamk_sm70.asm - Experiment Q6:
;   N_tiles-Lockstep Deterministic 160-CTA Stream-K GEMM + Coalesced Fixup
;   Targets all wave-quantized K=5120 shapes:
;     - ffn_gate / ffn_up (8704x5120, 272 tiles -> 40x4 lockstep = 160 CTAs)
;     - gdn_gate          (3072x5120,  96 tiles -> 40x4 lockstep = 160 CTAs)
;     - att_q             (6144x5120, 192 tiles -> 40x4 lockstep = 160 CTAs)
;     - att_k / att_v     ( 512x5120,  16 tiles -> 40x4 lockstep = 160 CTAs)
;
;   Key Innovation (L2-Lockstep Stream-K):
;     Groups CTAs as ctaid = sk_id * G_stride + bn (G_stride = 1, 2, or 4 for
;     N_tiles = 1, 2, or 3..4). All bn in 0..N_tiles-1 sharing sk_id march
;     through the EXACT SAME (bm, k) tiles in lockstep -> 4x L2 cache hit rate
;     on W (only 640 KB active W+X working set inside V100's 6 MB L2!) while
;     achieving 100.0% SM utilization (160 CTAs = 2 CTAs/SM = 1.000 wave) with
;     ZERO remainder (S = M_tiles * G_stride) and ZERO atomics!
;
;   Persistent registers in k_gemm_f16_128x128_4w_streamk_sm70 (R0..R250):
;     R244 = 1 (pointer stride helper for Q5_BK32_STAGE)
;     R245 = iter_cur
;     R246 = iter_end
;     R247 = B | (bn << 16)          (bn is constant per CTA!)
;     R248 = ctaid | (seg_k_start << 16)
;     R249 = seg_end
;     R250 = bm
; ============================================================================

global k_gemm_f16_128x128_4w_streamk_sm70
global k_streamk_fixup_sm70

; Exact integer floor division q = floor(x / d) for 0 <= x <= 43520, 1 <= d <= 272
; args: q_reg, x_reg, d_reg, rcp_d_f32, tmp1, tmp2
%macro SK_EXACT_DIV_U32 6
    S_I2F_S32           %5, %2, CTRL_ALU(6)
    S_FMUL_R            %5, %5, %4, CTRL_ALU(6)
    S_F2I_S32_RN        %1, %5, CTRL_WR(0, 4)
    S_IMAD_R            %5, %1, %3, RZ, CTRL_WAIT(1, 6)
    S_ISETP_U32_R       CMP_GT, P4, %5, %2, CTRL_YLD(13)
    S_IADD3_I           %1, %1, -1, RZ, CTRL_ALU(6), PRED_P4
    S_IADD3_I           %6, %1, 1, RZ, CTRL_ALU(6)
    S_IMAD_R            %5, %6, %3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, %5, %2, CTRL_YLD(13)
    S_IADD3_I           %1, %1, 1, RZ, CTRL_ALU(6), PRED_P4
%endmacro

; Stream-K epilogue store row (always add_res == 0; P0 guards row < n_limit)
%macro SK_EP_ROW 5
    S_IADD3_I           R150, R146, %1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R150, R142, CTRL_YLD(13)
    S_IMAD_R            R154, R150, R140, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R152, R154, 4, R136, CTRL_WAIT(32, 6)
    S_STG_E_64          R152, 0,   (%2+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 16,  (%2+4), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 64,  (%3+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 80,  (%3+4), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 128, (%4+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 144, (%4+4), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 192, (%5+0), CTRL_RD(5, 1), PRED_P0
    S_STG_E_64          R152, 208, (%5+4), CTRL_RD(5, 4), PRED_P0
%endmacro

; ============================================================================
; 1. k_gemm_f16_128x128_4w_streamk_sm70
;    grid = (160, 1, 1), block = 128, regs = 255 (R0..R250), smem = 0x8000
; ============================================================================
align 256
k_gemm_f16_128x128_4w_streamk_sm70:
    S_S2R               R128, SR_TID_X,   CTRL_WR(0, 1)     ; tid (0..127)
    S_S2R               R248, SR_CTAID_X, CTRL_WR(1, 1)     ; ctaid (0..159)
    S_S2R               R131, SR_LANEID,  CTRL_WR(3, 1)     ; lane (0..31)

    S_MOV_C0            R132, 0x178, CTRL_ALU(1)            ; state_va
    S_MOV_C0            R133, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R140, 0x180, CTRL_ALU(6)            ; M
    S_LDG_E             R247, R132, 16, CTRL_WR(4, 2)       ; batch_B (bar 4)
    S_MOV_I             R244, 1, CTRL_ALU(1)

    ; Precompute Stage-0 SMEM STS/LDS offsets (R232..R241) ONCE
    S_SHF_R_U32_I       R141, R128, 1, CTRL_WAIT(11, 1)     ; row_ld (0..63), wait tid+ctaid+lane
    S_LOP3_I            R142, R128, 1, LOP3_AND, CTRL_ALU(6); half (0..1)

    S_SHF_R_U32_I       R152, R141, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R154, R141, 2, CTRL_ALU(1)
    S_SHL_I             R153, R142, 1, CTRL_ALU(6)
    S_LOP3_I            R154, R154, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R152, R152, R154, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R152, R152, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R152, R153, R152, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R152, R152, 4, CTRL_ALU(6)
    S_IMAD_I            R232, R141, 64, R152, CTRL_ALU(6)
    S_LOP3_I            R233, R232, 16, LOP3_XOR, CTRL_ALU(1)

    S_SHF_R_U32_I       R154, R128, 5, CTRL_ALU(6)
    S_LOP3_I            R155, R154, 1, LOP3_AND, CTRL_ALU(1); warp_m
    S_SHF_R_U32_I       R156, R154, 1, CTRL_ALU(6)          ; warp_n

    S_LOP3_I            R157, R131, 3, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R158, R131, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R159, R131, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R160, R131, 4, CTRL_ALU(6)
    S_LOP3_I            R158, R158, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R159, R159, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R160, R160, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R161, R160, 4, R157, CTRL_ALU(1)
    S_IMAD_I            R162, R160, 4, R157, CTRL_ALU(6)
    S_IMAD_I            R161, R158, 8, R161, CTRL_ALU(1)
    S_IMAD_I            R162, R159, 8, R162, CTRL_ALU(6)

    ; smem_X LDS offsets (R234..R237)
    S_SHF_R_U32_I       R163, R161, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R164, R161, 2, CTRL_ALU(6)
    S_LOP3_I            R164, R164, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R163, R163, R164, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R163, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R163, R163, 4, CTRL_ALU(6)
    S_IMAD_I            R163, R161, 64, R163, CTRL_ALU(6)
    S_IMAD_I            R234, R156, 0x1000, R163, CTRL_ALU(6)
    S_IADD3_I           R234, R234, 0x2000, RZ, CTRL_ALU(6)
    S_LOP3_I            R235, R234, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R236, R234, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R237, R234, 48, LOP3_XOR, CTRL_ALU(1)

    ; smem_W LDS offsets (R238..R241)
    S_SHF_R_U32_I       R163, R162, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R164, R162, 2, CTRL_ALU(6)
    S_LOP3_I            R164, R164, 2, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R163, R163, R164, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R163, R163, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R163, R163, 4, CTRL_ALU(6)
    S_IMAD_I            R163, R162, 64, R163, CTRL_ALU(6)
    S_IMAD_I            R238, R155, 0x1000, R163, CTRL_ALU(6)
    S_LOP3_I            R239, R238, 16, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R240, R238, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R241, R238, 48, LOP3_XOR, CTRL_ALU(1)

    ; Wait bar 4 (batch_B in R247) -> L2-Lockstep Stream-K assignment:
    ;   G_stride = (N_tiles <= 1) ? 1 : (N_tiles == 2) ? 2 : 4
    ;   bn = ctaid & (G_stride - 1), sk_id = ctaid / G_stride
    ;   If bn >= N_tiles -> exit! (Only for N_tiles == 3, bn == 3)
    ;   S = M_tiles * G_stride, iter in [sk_id*S, (sk_id+1)*S)
    S_SHF_R_U32_I       R140, R140, 7, CTRL_WAIT(16, 1)     ; M_tiles = M >> 7
    S_IADD3_I           R142, R247, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R142, R142, 7, CTRL_ALU(6)          ; N_tiles (1..4)

    S_ISETP_U32_I       CMP_LE, P0, R142, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R142, 2, CTRL_YLD(13)

    S_MOV_I             R143, 2, CTRL_ALU(1)
    S_MOV_I             R144, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R145, R248, 1, CTRL_ALU(1)          ; ctaid >> 1
    S_SHF_R_U32_I       R146, R248, 2, CTRL_ALU(6)          ; ctaid >> 2

    S_SEL_R             R143, R143, R144, P1, CTRL_ALU(1)   ; (N_tiles==2) ? 2 : 4
    S_SEL_R             R145, R145, R146, P1, CTRL_ALU(6)   ; (N_tiles==2) ? ctaid>>1 : ctaid>>2
    S_SEL_R             R143, R244, R143, P0, CTRL_ALU(1)   ; G_stride (1, 2, or 4)
    S_SEL_R             R145, R248, R145, P0, CTRL_ALU(6)   ; sk_id (0..P_m-1)

    S_IADD3_I           R144, R143, -1, RZ, CTRL_ALU(6)     ; g_mask = G_stride - 1
    S_LOP3_R            R144, R248, R144, LOP3_AND, CTRL_ALU(6) ; bn = ctaid & g_mask
    S_ISETP_U32_R       CMP_GE, P2, R144, R142, CTRL_YLD(13); bn >= N_tiles?
    S_EXIT              PRED_P2, CTRL_ALU(4)

    S_IMAD_R            R141, R140, R143, RZ, CTRL_ALU(6)   ; S = M_tiles * G_stride
    S_IMAD_R            R245, R145, R141, RZ, CTRL_ALU(6)   ; iter_cur = sk_id * S
    S_IADD3_R           R246, R245, R141, RZ, CTRL_ALU(1)   ; iter_end = iter_cur + S
    S_IMAD_I            R247, R144, 65536, R247, CTRL_ALU(6); R247 = B | (bn << 16)

    ; ==================== Stream-K Segment Loop ====================
.sk_seg_lp:
    S_ISETP_U32_R       CMP_GE, P0, R245, R246, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_S2R               R128, SR_TID_X, CTRL_WR(1, 2)       ; tid (bar 1)

    ; bm (R250) = iter_cur / 160 = ((u64)iter_cur * 0xcccccccd) >> 39
    S_MOV_I             R142, 0, CTRL_ALU(1)
    S_MOV_I             R143, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R140, R245, 0xcccccccd, R142, CTRL_ALU(6)
    S_SHF_R_U32_I       R250, R141, 7, CTRL_ALU(6)          ; bm
    S_IMAD_I            R142, R250, 160, RZ, CTRL_ALU(6)    ; tile_start = bm * 160
    S_ISUB_R            R151, R245, R142, CTRL_ALU(1)       ; seg_k_start = iter_cur - tile_start
    S_IADD3_I           R143, R142, 160, RZ, CTRL_ALU(6)    ; tile_end = tile_start + 160
    S_IMIN_U32_R        R249, R246, R143, CTRL_ALU(6)       ; seg_end = min(iter_end, tile_end)
    S_ISUB_R            R242, R249, R245, CTRL_ALU(6)       ; k_steps = seg_end - iter_cur
    S_IADD3_I           R242, R242, -1, RZ, CTRL_ALU(1)     ; k_iters = k_steps - 1
    S_MOV_I             R243, 0, CTRL_ALU(1)                ; k_ctr = 0

    ; Pack seg_k_start into R248 upper 16 bits (keep ctaid in low 16 bits!)
    S_LOP3_I            R248, R248, 0xffff, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R248, R151, 65536, R248, CTRL_ALU(1)

    ; Unpack B (R152) and bn (R155) from R247
    S_LOP3_I            R152, R247, 0xffff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R155, R247, 16, CTRL_ALU(1)

    ; Zero accumulators R0..R127
    %assign _ai 0
    %rep 128
        S_MOV_I         _ai, F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    ; Compute W/X global pointers for (bm=R250, bn=R155, seg_k_start=R151, B=R152)
    S_SHF_R_U32_I       R141, R128, 1, CTRL_WAIT(2, 1)      ; row_ld (0..63), wait tid (bar 1)
    S_LOP3_I            R142, R128, 1, LOP3_AND, CTRL_ALU(1); half (0..1)
    S_MOV_C0            R144, 0x188, CTRL_ALU(6)            ; W_row_stride = 10240 (= X_row_stride!)

    S_IMAD_I            R145, R250, 128, R141, CTRL_ALU(1)  ; m0
    S_IMAD_I            R146, R155, 128, R141, CTRL_ALU(6)  ; n0
    S_IADD3_I           R147, R145, 64, RZ, CTRL_ALU(1)     ; m1
    S_IADD3_I           R148, R146, 64, RZ, CTRL_ALU(6)     ; n1

    S_IADD3_I           R149, R155, 1, RZ, CTRL_ALU(6)
    S_SHL_I             R149, R149, 7, CTRL_ALU(6)          ; (bn + 1) * 128
    S_ISETP_U32_R       CMP_LT, P0, R146, R152, CTRL_ALU(1) ; n0 < B
    S_ISETP_U32_R       CMP_LT, P2, R148, R152, CTRL_ALU(1) ; n1 < B
    S_ISETP_U32_R       CMP_LE, P6, R149, R152, CTRL_YLD(13); (bn+1)*128 <= B (CTA-uniform!)

    ; k_half_off_bytes (R149) = (seg_k_start << 6) + (half << 5)
    S_SHL_I             R149, R151, 6, CTRL_ALU(1)
    S_SHL_I             R150, R142, 5, CTRL_ALU(6)
    S_IADD3_R           R149, R149, R150, RZ, CTRL_ALU(6)

    S_MOV_C0            R224, 0x168, CTRL_ALU(1)            ; W_va
    S_MOV_C0            R225, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R226, R147, R144, R224, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R224, R145, R144, R224, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R226, R149, 1, R226, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R224, R149, 1, R224, CTRL_ALU(1)

    S_MOV_C0            R228, 0x170, CTRL_ALU(1)            ; X_va
    S_MOV_C0            R229, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R230, R148, R144, R228, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R228, R146, R144, R228, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R230, R149, 1, R230, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R228, R149, 1, R228, CTRL_ALU(1)

    ; Reset SMEM Stage bit 14 on R232..R241 to Stage 0 and sync across warps!
    S_LOP3_I            R232, R232, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R233, R233, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R234, R234, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R235, R235, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R236, R236, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R237, R237, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R238, R238, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R239, R239, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R240, R240, 0xffffbfff, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R241, R241, 0xffffbfff, LOP3_AND, CTRL_ALU(2)
    S_BAR_SYNC          CTRL_ALU(6)

    ; ---- Exact Q5 9.3KB L0-ICache Main K-Loop ----
    Q5_PROLOGUE_STAGE0

    S_ISETP_U32_R       CMP_LT, P3, R243, R242, CTRL_YLD(13)
    S_BRA               .sk_tail, PRED_NP3, CTRL_ALU(5)

.sk_lp:
    Q5_BK32_STAGE       1, sk0

    S_IADD3_I           R243, R243, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R243, R242, CTRL_YLD(13)
    S_BRA               .sk_lp, PRED_P3, CTRL_ALU(5)

.sk_tail:
    Q5_BK32_STAGE       0, skt

    ; ---- Segment Epilogue: Direct to Y (seg_k_start==0) or SK_PART[ctaid] (seg_k_start!=0) ----
    S_S2R               R128, SR_TID_X,  CTRL_WR(0, 1)
    S_S2R               R131, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R136, 0x160, CTRL_ALU(1)            ; Y_va
    S_MOV_C0            R137, 0x164, CTRL_ALU(1)
    S_MOV_C0            R138, 0x198, CTRL_ALU(1)            ; sk_va
    S_MOV_C0            R139, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R140, 0x180, CTRL_ALU(1)            ; M
    S_MOV_C0            R147, 0x190, CTRL_ALU(1)            ; ldY

    ; Unpack seg_k_start (R156), ctaid (R157), bn (R159), B (R160); bm = R250!
    S_SHF_R_U32_I       R156, R248, 16, CTRL_ALU(1)         ; seg_k_start
    S_LOP3_I            R157, R248, 0xffff, LOP3_AND, CTRL_ALU(1) ; ctaid
    S_SHF_R_U32_I       R159, R247, 16, CTRL_ALU(1)         ; bn
    S_LOP3_I            R160, R247, 0xffff, LOP3_AND, CTRL_ALU(6) ; B

    S_ISETP_U32_I       CMP_NE, P4, R147, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P1, R156, 0, CTRL_YLD(13)   ; P1 = (seg_k_start != 0) -> partial!
    S_SEL_R             R140, R147, R140, P4, CTRL_ALU(1)   ; ldY_eff

    ; Compute n_loc (R134) & m_loc (R135) inside 128x128 tile
    S_SHF_R_U32_I       R132, R128, 5, CTRL_WAIT(9, 6)      ; wait tid (bar 0) + lane (bar 3)
    S_LOP3_I            R133, R132, 1, LOP3_AND, CTRL_ALU(1); warp_m
    S_SHF_R_U32_I       R132, R132, 1, CTRL_ALU(6)          ; warp_n

    S_LOP3_I            R134, R131, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R135, R131, 2, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R143, R131, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R144, R131, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R145, R131, 4, CTRL_ALU(6)
    S_LOP3_I            R143, R143, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R144, R144, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R145, R145, 1, LOP3_AND, CTRL_ALU(6)

    S_IMAD_I            R134, R145, 4, R134, CTRL_ALU(1)
    S_IMAD_I            R135, R144, 8, R135, CTRL_ALU(6)
    S_IMAD_I            R134, R143, 8, R134, CTRL_ALU(6)
    S_IMAD_I            R134, R132, 64, R134, CTRL_ALU(1)   ; n_loc (0..127)
    S_IMAD_I            R135, R133, 64, R135, CTRL_ALU(6)   ; m_loc (0..127)

    ; Direct Y base & indices
    S_IMAD_I            R145, R250, 128, R135, CTRL_ALU(1)  ; m_glob
    S_IMAD_I            R146, R159, 128, R134, CTRL_ALU(6)  ; n_glob
    S_IMAD_WIDE_U32_I   R136, R145, 4, R136, CTRL_ALU(1)    ; Y_va + m_glob * 4

    ; Partial SK_PART[ctaid] base & limits
    S_IMAD_I            R147, R157, 16384, R135, CTRL_ALU(6); ctaid * 16384 + m_loc
    S_IMAD_WIDE_U32_I   R138, R147, 4, R138, CTRL_ALU(1)    ; sk_va + ctaid*65536 + m_loc*4
    S_SHL_I             R148, R159, 7, CTRL_ALU(6)          ; bn * 128
    S_ISUB_R            R148, R160, R148, CTRL_ALU(1)       ; B - bn * 128
    S_MOV_I             R147, 128, CTRL_ALU(6)              ; partial row stride = 128 floats

    ; Select Direct Y (!P1) vs Partial SK_PART[ctaid] (P1)
    S_SEL_R             R136, R138, R136, P1, CTRL_ALU(1)
    S_SEL_R             R137, R139, R137, P1, CTRL_ALU(1)
    S_SEL_R             R140, R147, R140, P1, CTRL_ALU(1)
    S_SEL_R             R146, R134, R146, P1, CTRL_ALU(1)
    S_SEL_R             R142, R148, R160, P1, CTRL_ALU(6)

    SK_EP_ROW 0,   0,  8, 16, 24
    SK_EP_ROW 2,   2, 10, 18, 26
    SK_EP_ROW 16, 32, 40, 48, 56
    SK_EP_ROW 18, 34, 42, 50, 58
    SK_EP_ROW 32, 64, 72, 80, 88
    SK_EP_ROW 34, 66, 74, 82, 90
    SK_EP_ROW 48, 96, 104, 112, 120
    SK_EP_ROW 50, 98, 106, 114, 122

    S_MOV_R             R245, R249, CTRL_WAIT(32, 6)        ; wait STG bar 5, iter_cur = seg_end
    S_BRA               .sk_seg_lp, PRED_PT, CTRL_ALU(5)

    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 2. k_streamk_fixup_sm70
;    grid = (M / 32, ceil(B / 128), 1), block = 256, regs = 64, smem = 0x400
;    Adds SK_PART[sk*G_stride + bn] for sk in [sk_first+1 .. sk_last] into Y.
; ============================================================================
align 256
k_streamk_fixup_sm70:
    S_S2R               R32, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..255)
    S_S2R               R33, SR_CTAID_X, CTRL_WR(1, 1)      ; bm*4 + sub
    S_S2R               R34, SR_CTAID_Y, CTRL_WR(2, 1)      ; bn
    S_MOV_C0            R36, 0x170, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R37, 0x174, CTRL_ALU(1)
    S_MOV_C0            R38, 0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R39, 0x17c, CTRL_ALU(6)             ; ldY
    S_LDG_E             R48, R36, 16, CTRL_WR(3, 2)         ; batch_B in R48 (bar 3, >=2c before wait!)

    S_SHF_R_U32_I       R40, R33, 2, CTRL_WAIT(15, 1)       ; bm, wait tid+ctaid_x+ctaid_y+B
    S_LOP3_I            R41, R33, 3, LOP3_AND, CTRL_ALU(6)  ; sub (0..3)

    ; Early exit 1: if bn*128 + sub*32 >= B -> exit!
    S_SHL_I             R42, R34, 7, CTRL_ALU(1)            ; bn * 128
    S_SHL_I             R43, R41, 5, CTRL_ALU(6)            ; sub * 32
    S_IADD3_R           R44, R42, R43, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R44, R48, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Compute G_stride (R49) = (N_tiles <= 1) ? 1 : (N_tiles == 2) ? 2 : 4
    S_SHF_R_U32_I       R44, R38, 7, CTRL_ALU(1)            ; M_tiles
    S_IADD3_I           R45, R48, 127, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R45, R45, 7, CTRL_ALU(6)            ; N_tiles
    S_ISETP_U32_I       CMP_LE, P0, R45, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R45, 2, CTRL_YLD(13)
    S_MOV_I             R49, 1, CTRL_ALU(1)
    S_MOV_I             R50, 2, CTRL_ALU(1)
    S_MOV_I             R51, 4, CTRL_ALU(6)
    S_SEL_R             R50, R50, R51, P1, CTRL_ALU(6)
    S_SEL_R             R49, R49, R50, P0, CTRL_ALU(6)      ; G_stride (1, 2, or 4)

    ; Compute sk_first = floor(160*bm / S) and sk_last = floor((160*bm + 159) / S), S = M_tiles * G_stride
    S_IMAD_R            R46, R44, R49, RZ, CTRL_ALU(1)      ; S = M_tiles * G_stride
    S_IMAD_I            R44, R40, 160, RZ, CTRL_ALU(6)      ; bm160 = bm * 160

    S_I2F_S32           R45, R46, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R45, R45, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    SK_EXACT_DIV_U32    R47, R44, R46, R45, R36, R37        ; sk_first (R47)
    S_IADD3_I           R44, R44, 159, RZ, CTRL_ALU(6)      ; bm160 + 159
    SK_EXACT_DIV_U32    R33, R44, R46, R45, R36, R37        ; sk_last (R33)

    ; Early exit 2: unsplit tile (sk_first >= sk_last) -> exit!
    S_ISETP_U32_R       CMP_GE, P0, R47, R33, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Row/col setup: warp (0..7) handles 4 rows, lane (0..31) handles float4 col=lane*4
    S_SHF_R_U32_I       R44, R32, 5, CTRL_ALU(1)            ; warp (0..7)
    S_LOP3_I            R45, R32, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_IMAD_I            R41, R44, 4, R43, CTRL_ALU(6)       ; n_loc0 = sub*32 + warp*4
    S_IADD3_R           R42, R42, R41, RZ, CTRL_ALU(6)      ; n_glob0 = bn*128 + n_loc0
    S_IADD3_I           R43, R42, 1, RZ, CTRL_ALU(1)
    S_IADD3_I           R44, R42, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R46, R42, 3, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R42, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P1, R43, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, R44, R48, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P3, R46, R48, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R39, 0, CTRL_YLD(13)
    S_SEL_R             R38, R39, R38, P4, CTRL_ALU(6)      ; ldY_eff
    S_SHL_I             R39, R38, 2, CTRL_ALU(1)            ; Y_stride_bytes = ldY_eff * 4

    S_SHL_I             R36, R45, 4, CTRL_ALU(1)            ; lane * 16
    S_SHL_I             R46, R40, 9, CTRL_ALU(6)            ; bm * 512
    S_IADD3_R           R46, R46, R36, RZ, CTRL_ALU(1)      ; col_bytes = bm*512 + lane*16
    S_IMAD_I            R36, R41, 512, R36, CTRL_ALU(6)     ; sk_tile_off = n_loc0*512 + lane*16

    S_MOV_R             R43, R33, CTRL_ALU(1)               ; R43 = sk_last
    S_IADD3_I           R44, R47, 1, RZ, CTRL_ALU(1)        ; R44 = sk_cur = sk_first + 1
    S_MOV_R             R45, R49, CTRL_ALU(1)               ; R45 = G_stride (step = G_stride * 65536B!)
    S_MOV_R             R47, R39, CTRL_ALU(6)               ; R47 = Y_stride_bytes

    ; Starting CTA index c_start (R50) = sk_cur * G_stride + bn (R34!)
    S_IMAD_R            R50, R44, R49, R34, CTRL_ALU(6)

    S_MOV_C0            R40, 0x168, CTRL_ALU(1)
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R50, 65536, R40, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R36, 1, R40, CTRL_ALU(1)

    S_MOV_C0            R32, 0x160, CTRL_ALU(1)
    S_MOV_C0            R33, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R32, R42, R47, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R32, R46, 1, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R34, R47, 1, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R47, 1, R34, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R47, 1, R36, CTRL_ALU(6)

    S_LDG_E_128         R0,  R32, 0, CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         R4,  R34, 0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E_128         R8,  R36, 0, CTRL_WR(0, 1), PRED_P2
    S_LDG_E_128         R12, R38, 0, CTRL_WR(0, 2), PRED_P3
    S_NOP               CTRL_WAIT(1, 1)

.fx_lp:
    S_LDG_E_128         R16, R40, 0,    CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128         R20, R40, 512,  CTRL_WR(1, 1), PRED_P1
    S_LDG_E_128         R24, R40, 1024, CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128         R28, R40, 1536, CTRL_WR(1, 2), PRED_P3
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P4, R44, R43, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_I   R40, R45, 65536, R40, CTRL_ALU(1)   ; + G_stride * 65536 bytes!

    S_FADD_R            R0,  R0,  R16, CTRL_ALU(1), PRED_P0
    S_FADD_R            R1,  R1,  R17, CTRL_ALU(1), PRED_P0
    S_FADD_R            R2,  R2,  R18, CTRL_ALU(1), PRED_P0
    S_FADD_R            R3,  R3,  R19, CTRL_ALU(1), PRED_P0
    S_FADD_R            R4,  R4,  R20, CTRL_ALU(1), PRED_P1
    S_FADD_R            R5,  R5,  R21, CTRL_ALU(1), PRED_P1
    S_FADD_R            R6,  R6,  R22, CTRL_ALU(1), PRED_P1
    S_FADD_R            R7,  R7,  R23, CTRL_ALU(1), PRED_P1
    S_FADD_R            R8,  R8,  R24, CTRL_ALU(1), PRED_P2
    S_FADD_R            R9,  R9,  R25, CTRL_ALU(1), PRED_P2
    S_FADD_R            R10, R10, R26, CTRL_ALU(1), PRED_P2
    S_FADD_R            R11, R11, R27, CTRL_ALU(1), PRED_P2
    S_FADD_R            R12, R12, R28, CTRL_ALU(1), PRED_P3
    S_FADD_R            R13, R13, R29, CTRL_ALU(1), PRED_P3
    S_FADD_R            R14, R14, R30, CTRL_ALU(1), PRED_P3
    S_FADD_R            R15, R15, R31, CTRL_ALU(6), PRED_P3
    S_BRA               .fx_lp, PRED_P4, CTRL_ALU(5)

    S_STG_E_128         R32, 0, R0,  CTRL_RD(5, 1), PRED_P0
    S_STG_E_128         R34, 0, R4,  CTRL_RD(5, 1), PRED_P1
    S_STG_E_128         R36, 0, R8,  CTRL_RD(5, 1), PRED_P2
    S_STG_E_128         R38, 0, R12, CTRL_RD(5, 2), PRED_P3
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_Q4K_PAD_256
