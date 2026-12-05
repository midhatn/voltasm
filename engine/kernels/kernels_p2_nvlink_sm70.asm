; ============================================================================
; kernels_p2_nvlink_sm70.asm — Research Pillar P2 NVLink 2.0 Overlap Kernels
;   Target: Dual Tesla V100-SXM2-16GB (Volta SM70 / GV100 / NV6)
;   Pure hand-assembled SM70 SASS (0 nvcc, 0 ptxas, 0 isa.py additions!)
;
;   Exported Kernels:
;     1. k_nvlink_ar_f16_res_rmsnorm_f16_v3_160_sm70
;        Stage 1 (Design F): 160-CTA persistent (2 CTAs/SM, block=640, regs=48,
;        40 warps/SM = 62.5% occ) fused NVLink barrier + FP16 AllReduce +
;        FP32 residual + optional G_TAP_VA capture (tap_mode 0/1/2/3/4) +
;        RMSNorm->FP16. Loads norm_w ONCE per CTA, pipelines Token t+1's
;        LDG.E.EF.128.SYS (peer) + LDG X + LDG self directly behind Token t's
;        BAR.SYNC + 20-warp reduction + RSQ + F2F + STG out_f16!
;        Double-buffered SMEM (0 / 128) -> 0 extra BAR.SYNC, 0 WAR races.
;        100% bit-exact vs live k_nvlink_ar_f16_res_rmsnorm_f16_v2_640!
;
;     2. k_nvlink_ar_last_tok_f32_sm70
;        Stage 1 & Stage 2: Layer-63 final 1-token (token B-1, 20 KiB FP32)
;        fused NVLink barrier + FP32 AllReduce + residual add (~95 us -> ~5 us).
;        Supports sp_mode=0 (normal local X[B-1]), sp_mode=1 (SP-TP GPU 0 reads
;        peer_x_va[(B-1)*dim]), sp_mode=2 (SP-TP GPU 0 reads flat 20 KiB
;        peer_x_va[0] mirrored by Layer-63 AR #1 tap_mode=4!).
;
;     3. k_nvlink_rs_f16_res_rmsnorm_f16_sp256_sm70
;        Stage 2 (Design E-Hybrid SP-TP): 160-CTA persistent (block=640,
;        regs=48) 1-pass Reduce-Scatter + Sharded Residual Add + Sharded
;        RMSNorm->FP16 over ONLY this GPU's token half:
;          rank==0: [0 .. (B>>1)-1]  (256 tokens at B=512 -> 2.50 MiB NVL)
;          rank==1: [B>>1 .. B-1]    (256 tokens at B=512 -> 2.50 MiB NVL)
;        Writes directly into local PEER_XF16[buf][my_tokens] for immediate
;        dedicated Async CE (NVC3B5) 1D DMA to peer! Supports tap_mode 0..4.
; ============================================================================

global k_nvlink_ar_f16_res_rmsnorm_f16_v3_160_sm70
global k_nvlink_ar_last_tok_f32_sm70
global k_nvlink_rs_f16_res_rmsnorm_f16_sp256_sm70
global k_df2_l33_sp_tap_copy_sm70
global k_nvlink_rs_f16_res_rmsnorm_f16_sp256_b1_sm70

%ifndef F32_EPS_1E6
%define F32_EPS_1E6         0x358637bd  ; 1.0e-6f
%endif
%ifndef F32_INV_5120
%define F32_INV_5120        0x394ccccd  ; 1.0f / 5120.0f
%endif

; Match live Track C peer NVLink load cache/ordering switch (-DAR_STRONG_PEER)
%ifndef P2_AR_PEER_LDG128_DEFINED
%define P2_AR_PEER_LDG128_DEFINED
%macro P2_PEER_LDG128 4
%ifdef AR_STRONG_PEER
    S_LDG_E_128_STRONG_SYS %1, %2, %3, %4
%else
    S_LDG_E_128_EF         %1, %2, %3, %4
%endif
%endmacro
%endif

; Warp-level FP32 sum reduction using ONLY bar 1 (never collides with pipelined
; bar 0 = peer_next, bar 2 = X_next, bar 3 = self_next!)
%macro P2_WARP_SUM_F32_B1 2
    S_SHFL_BFLY         %2, %1, 16, CTRL_WR(1, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         %2, %1, 8,  CTRL_WR(1, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         %2, %1, 4,  CTRL_WR(1, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         %2, %1, 2,  CTRL_WR(1, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(2, 6)
    S_SHFL_BFLY         %2, %1, 1,  CTRL_WR(1, 4)
    S_FADD_R            %1, %1, %2, CTRL_WAIT(2, 6)
%endmacro

; Pack 4 FP32 regs (%1..%4) -> 2 half2 regs (%5, %6) using ONLY bar 1 & bar 4
; (strictly disjoint from pipelined Token t+1 loads on bars 0, 2, 3 and STG bar 5!)
; Bit-exact equivalent of DQ_PACK4_F16.
%macro P2_PACK4_F16_B14 6
    S_F2F_F16_F32       %1, %1, CTRL_WR(1, 1)
    S_F2F_F16_F32       %2, %2, CTRL_WR(4, 4)
    S_PRMT_I            %5, %1, 0x5410, %2, CTRL_WAIT(18, 1)
    S_F2F_F16_F32       %3, %3, CTRL_WR(1, 1)
    S_F2F_F16_F32       %4, %4, CTRL_WR(4, 4)
    S_PRMT_I            %6, %3, 0x5410, %4, CTRL_WAIT(18, 6)
%endmacro

; ============================================================================
; Shared Persistent 160-CTA Pipelined AR / RS + Res + Tap + RMSNorm->FP16 Body
;   Parameter %1: 0 = full AllReduce [0..B-1]   (v3_160)
;                 1 = sharded SP-TP ReduceScatter (sp256, uses c0[0x1c0] = rank)
;
;   Launch: grid = (160, 1, 1), block = 640 (20 warps, 8 elems/thread exact),
;           regs = 48 (max GP = R45 <= R45 -> 2 CTAs/SM = 40 warps/SM!), smem = 0x400
;
;   cbuf0 ABI (100% superset of v2_640 and b8_sm70):
;     0x160 u64 out_f16_va     ([B, 5120] f16)
;     0x168 u64 x_va           ([B, 5120] f32, updated in-place)
;     0x170 u64 self_part_va   ([B, 5120] f16)
;     0x178 u64 peer_part_va   ([B, 5120] f16, remote via NVLink 2.0)
;     0x180 u64 norm_w_va      ([5120] f32)
;     0x188 u64 state_va       ([+16]=u32 B, [+20]=u32 monotonic call_seq)
;     0x190 u64 my_flag_va     (local sync flag; 0 = skip barrier sync)
;     0x198 u64 peer_flag_va   (remote peer sync flag; 0 = skip CTA-0 signal,
;                               e.g. when producer QMD RELEASE1 signals peer)
;     0x1a0 u64 reserved       (0)
;     0x1a8 u32 ar_slot_id     (1..128; expected_step = call_seq*128 + ar_slot_id)
;     0x1b0 u64 tap_dst_va     (optional G_TAP_VA slot base / PEER_XLAST_F32_OFF)
;     0x1b8 u32 tap_mode       (0=none, 1=all 5120, 2=lo 2560, 3=hi 2560,
;                               4=last-token-only [tok==tok_end-1] flat @ +0)
;     0x1bc u32 tap_stride_b   (row stride in bytes in G_TAP_VA, e.g. 51200)
;     0x1c0 u32 rank           (sp256 only: 0 -> [0..B/2-1], 1 -> [B/2..B-1])
;
;   Register Map (R0..R45 = 46 GP regs -> true regs=48 -> 2 CTAs/SM):
;     R0..R7   : x_curr[0..7] (FP32)
;     R8..R11  : peer_f16[0..7] (bar 0)
;     R12..R15 : self_f16[0..7] (bar 3)
;     R16..R23 : X_in[0..7] (bar 2)
;     R24..R31 : norm_w[0..7] (loaded ONCE before barrier on bar 4!)
;     R32..R35 : 4-reg aligned temp (HADD2 peer unpack / LDS.128 / packed out_f16)
;     R36:R37  : 64-bit address temp (ALWAYS protected by rd_bar 5!)
;     R38      : tid (0..639)
;     R39      : tok (current token index: tok_start + ctaid.x, += 160/iter)
;     R40      : tok_end (B for AR; B>>1 or B for SP-TP RS)
;     R41      : elem_off (tok*5120 + tid*8, += 819200/iter)
;     R42      : call_seq (pre-loop) / temp (in-loop)
;     R43      : sum_sq / rms_scale / temp
;     R44      : smem_base (ping-pong 0 <-> 128 across iterations!)
;     R45      : temp
; ============================================================================
%macro P2_AR_PERSISTENT_BODY 1
    S_S2R               R38, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..639)
    S_S2R               R39, SR_CTAID_X, CTRL_WR(1, 1)      ; cta (0..159)

    S_MOV_C0            R36, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R37, 0x18c, CTRL_ALU(6)
    S_LDG_E_64          R40, R36, 16, CTRL_WR_RD_WAIT(2, 5, 0, 2) ; R40=B, R41=call_seq (bar 2, addr bar 5)
    S_NOP               CTRL_WAIT(39, 1)                    ; wait bar 0(1)+bar 1(2)+bar 2(4)+bar 5(32) = 39!

    ; Save call_seq in R42 before computing tok_start/tok_end
    S_MOV_R             R42, R41, CTRL_ALU(6)               ; R42 = call_seq

    ; 0. Fused Barrier Signal (CTA 0 tid 0 fires IMMEDIATELY before any exit,
    ;    guaranteeing deadlock-freedom even on SP-TP rank 0 with B == 1!)
    S_MOV_C0            R32, 0x190, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R33, 0x194, CTRL_ALU(1)
    S_MOV_C0            R34, 0x198, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R35, 0x19c, CTRL_ALU(6)
    S_LOP3_R            R43, R32, R33, LOP3_OR, CTRL_ALU(1) ; my_flag_va != 0?
    S_LOP3_R            R44, R34, R35, LOP3_OR, CTRL_ALU(6) ; peer_flag_va != 0?
    S_ISETP_U32_I       CMP_NE, P4, R43, 0, CTRL_ALU(1)     ; P4 = sync_enabled (spin on my_flag)
    S_ISETP_U32_I       CMP_NE, P3, R44, 0, CTRL_YLD(13)    ; P3 = sm_signal_enabled
    S_BRA               %%skip_sig, PRED_NP4, CTRL_ALU(5)
    S_BRA               %%skip_sig, PRED_NP3, CTRL_ALU(5)

    S_IADD3_R           R45, R38, R39, RZ, CTRL_ALU(6)      ; tid + cta == 0 iff (cta==0 && tid==0)
    S_ISETP_U32_I       CMP_NE, P0, R45, 0, CTRL_YLD(13)
    S_BRA               %%skip_sig, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R43, 0x1a8, CTRL_ALU(6)             ; ar_slot_id
    S_IMAD_I            R45, R42, 128, R43, CTRL_ALU(6)     ; expected_step = call_seq*128 + slot
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R34, R45, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; release bar 5 inside branch!

%%skip_sig:
    S_WARPSYNC_ALL      CTRL_ALU(6)

%if %1 == 1
    ; SP-TP sharding: B_lo = (B > 256) ? 256 : (B >> 1)
    ;   Aligns rank-0 [0..255] == bn=0 and rank-1 [256..B-1] == bn=1 for ALL B in [257..512]!
    S_SHF_R_U32_I       R43, R40, 1, CTRL_ALU(1)            ; B >> 1
    S_MOV_I             R44, 256, CTRL_ALU(1)               ; 256
    S_ISETP_U32_I       CMP_GT, P0, R40, 256, CTRL_YLD(13)  ; P0 = (B > 256)
    S_SEL_R             R43, R44, R43, P0, CTRL_ALU(1)      ; B_lo = (B > 256) ? 256 : (B >> 1)
    S_MOV_C0            R45, 0x1c0, CTRL_ALU(6)             ; rank (0 or 1)
    S_ISETP_U32_I       CMP_EQ, P0, R45, 0, CTRL_YLD(13)    ; P0 = (rank == 0)
    S_SEL_R             R40, R43, R40, P0, CTRL_ALU(1)      ; tok_end = (rank==0) ? B_lo : B
    S_SEL_R             R43, RZ,  R43, P0, CTRL_ALU(6)      ; tok_start = (rank==0) ? 0 : B_lo
    S_IADD3_R           R39, R39, R43, RZ, CTRL_ALU(6)      ; tok = tok_start + ctaid.x
%endif

    ; Exit idle CTAs (tok >= tok_end) cleanly before any memory load or barrier spin!
    S_ISETP_U32_R       CMP_GE, P0, R39, R40, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; 1. Compute iter-0 elem_off (R41) = tok*5120 + tid*8 & prefetch norm_w, X, self BEFORE barrier spin!
    S_IMAD_I            R45, R39, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R41, R38, 8, R45, CTRL_ALU(6)       ; R41 = elem_off

    ; Load norm_w[0..7] ONCE into R24..R31 (bar 4, resident for ALL iterations!)
    S_MOV_C0            R36, 0x180, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R37, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R38, 32, R36, CTRL_ALU(6)      ; norm_w_va + tid*32
    S_LDG_E_128         R24, R36, 0,  CTRL_WR_RD_WAIT(4, 5, 0, 1)
    S_LDG_E_128         R28, R36, 16, CTRL_WR_RD_WAIT(4, 5, 0, 2)

    ; Prefetch iter-0 X_in[0..7] into R16..R23 (bar 2)
    S_MOV_C0            R36, 0x168, CTRL_WAIT(32, 1)        ; wait bar 5 before reusing R36:R37!
    S_MOV_C0            R37, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 4, R36, CTRL_ALU(6)       ; x_va + elem_off*4
    S_LDG_E_128         R16, R36, 0,  CTRL_WR_RD_WAIT(2, 5, 0, 1)
    S_LDG_E_128         R20, R36, 16, CTRL_WR_RD_WAIT(2, 5, 0, 2)

    ; Prefetch iter-0 self_part[0..7] into R12..R15 (bar 3)
    S_MOV_C0            R36, 0x170, CTRL_WAIT(32, 1)        ; wait bar 5!
    S_MOV_C0            R37, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 2, R36, CTRL_ALU(6)       ; self_part_va + elem_off*2
    S_LDG_E_128         R12, R36, 0,  CTRL_WR_RD_WAIT(3, 5, 0, 2)

    ; 2. Fused Barrier Spin: ONLY tid==0 polls LOCAL my_flag_va (skipped if !P4)
    S_BRA               %%after_bar, PRED_NP4, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_BRA               %%do_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R43, 0x1a8, CTRL_ALU(6)             ; ar_slot_id
    S_IMAD_I            R45, R42, 128, R43, CTRL_ALU(6)     ; expected_step

%%spin:
    S_LDG_E_STRONG_SYS  R43, R32, CTRL_WR(0, 4)             ; poll [my_flag_va] (R32:R33 intact!)
    S_ISETP_U32_R       CMP_LT, P1, R43, R45, CTRL_WAIT_YLD(1, 13)
    S_BRA               %%do_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               %%spin, PRED_PT, CTRL_ALU(5)

%%do_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

%%after_bar:
    ; Issue iter-0 peer_part[0..7] load into R8..R11 (bar 0) IMMEDIATELY!
    ; (Do NOT stall on norm_w bar 4 here — norm_w is not read until Pass 2 FMUL,
    ;  hiding 100% of norm_w HBM2 latency behind peer_part + Pass 1 + BAR.SYNC!)
    S_MOV_C0            R36, 0x178, CTRL_WAIT(32, 1)        ; wait bar 5 (self_part addr) only!
    S_MOV_C0            R37, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 2, R36, CTRL_ALU(6)       ; peer_part_va + elem_off*2
    P2_PEER_LDG128      R8,  R36, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2)
    S_MOV_I             R44, 0, CTRL_WAIT(32, 6)            ; smem_base = 0; wait bar 5!

    ; ========================================================================
    ; 3. Persistent Token Loop (3-4 iters/CTA at B=512 AR; 1-2 iters at SP-TP)
    ;    Invariant at loop entry:
    ;      R8..R11  = peer_f16 (bar 0)
    ;      R12..R15 = self_f16 (bar 3)
    ;      R16..R23 = X_in     (bar 2)
    ;      R24..R31 = norm_w   (ready!)
    ;      R38=tid, R39=tok, R40=tok_end, R41=elem_off, R44=smem_base (0|128)
    ; ========================================================================
%%tok_lp:
    ; Wait peer(0) + X(2) + self(3) + prev out_f16 STG(5) = mask 45!
    ; Unpack elems 0..3 via HADD2.F32 (>=9c gap!)
    S_F16_TO_F32_H0     R0,  R12, CTRL_WAIT(45, 1)          ; self[0..3] -> R0..R3
    S_F16_TO_F32_H1     R1,  R12, CTRL_ALU(1)
    S_F16_TO_F32_H0     R2,  R13, CTRL_ALU(1)
    S_F16_TO_F32_H1     R3,  R13, CTRL_ALU(1)
    S_F16_TO_F32_H0     R32, R8,  CTRL_ALU(1)               ; peer[0..3] -> R32..R35 (bar 5 cleared!)
    S_F16_TO_F32_H1     R33, R8,  CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R9,  CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R9,  CTRL_ALU(9)               ; >=9c HADD2 margin!

    ; Exact FP32 order: x_new[0..3] = X[0..3] + (self[0..3] + peer[0..3])
    S_FADD_R            R0,  R0,  R32, CTRL_ALU(1)
    S_FADD_R            R1,  R1,  R33, CTRL_ALU(1)
    S_FADD_R            R2,  R2,  R34, CTRL_ALU(1)
    S_FADD_R            R3,  R3,  R35, CTRL_ALU(6)
    S_FADD_R            R0,  R16, R0,  CTRL_ALU(1)
    S_FADD_R            R1,  R17, R1,  CTRL_ALU(1)
    S_FADD_R            R2,  R18, R2,  CTRL_ALU(1)
    S_FADD_R            R3,  R19, R3,  CTRL_ALU(1)

    ; Unpack elems 4..7 via HADD2.F32 (>=9c gap!)
    S_F16_TO_F32_H0     R4,  R14, CTRL_ALU(1)               ; self[4..7] -> R4..R7
    S_F16_TO_F32_H1     R5,  R14, CTRL_ALU(1)
    S_F16_TO_F32_H0     R6,  R15, CTRL_ALU(1)
    S_F16_TO_F32_H1     R7,  R15, CTRL_ALU(1)
    S_F16_TO_F32_H0     R32, R10, CTRL_ALU(1)               ; peer[4..7] -> R32..R35
    S_F16_TO_F32_H1     R33, R10, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R11, CTRL_ALU(9)               ; >=9c HADD2 margin!

    ; Exact FP32 order: x_new[4..7] = X[4..7] + (self[4..7] + peer[4..7])
    S_FADD_R            R4,  R4,  R32, CTRL_ALU(1)
    S_FADD_R            R5,  R5,  R33, CTRL_ALU(1)
    S_FADD_R            R6,  R6,  R34, CTRL_ALU(1)
    S_FADD_R            R7,  R7,  R35, CTRL_ALU(6)
    S_FADD_R            R4,  R20, R4,  CTRL_ALU(1)
    S_FADD_R            R5,  R21, R5,  CTRL_ALU(1)
    S_FADD_R            R6,  R22, R6,  CTRL_ALU(1)
    S_FADD_R            R7,  R23, R7,  CTRL_ALU(6)
    ; *** R8..R23 are now 100% DEAD and ready for Token t+1 pipelined loads! ***

    ; Store updated X_f32[0..7] -> x_va + elem_off*4
    S_MOV_C0            R36, 0x168, CTRL_ALU(1)
    S_MOV_C0            R37, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 4, R36, CTRL_ALU(6)
    S_STG_E_128         R36, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R36, 16, R4, CTRL_RD(5, 2)

    ; 3b. Optional G_TAP_VA / PEER_XLAST_F32_OFF capture (tap_mode 0..4)
    S_MOV_C0            R42, 0x1b8, CTRL_ALU(6)             ; tap_mode (0..4)
    S_ISETP_U32_I       CMP_EQ, P3, R42, 0, CTRL_YLD(13)
    S_BRA               %%notap, PRED_P3, CTRL_ALU(5)

    S_MOV_C0            R36, 0x1b0, CTRL_WAIT(32, 1)        ; wait X STG bar 5 before reusing R36:R37!
    S_MOV_C0            R37, 0x1b4, CTRL_ALU(6)

    ; tap_mode == 4: last-token-only (tok == tok_end - 1) flat 20 KiB @ tap_dst_va + tid*32
    S_ISETP_U32_I       CMP_EQ, P3, R42, 4, CTRL_YLD(13)
    S_BRA               %%tap123, PRED_NP3, CTRL_ALU(5)
    S_IADD3_I           R43, R40, -1, RZ, CTRL_ALU(6)       ; tok_end - 1
    S_ISETP_U32_R       CMP_NE, P3, R39, R43, CTRL_YLD(13)
    S_BRA               %%notap, PRED_P3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R38, 32, R36, CTRL_ALU(6)      ; tap_dst_va + tid*32
    S_STG_E_128         R36, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R36, 16, R4, CTRL_RD(5, 2)
    S_BRA               %%notap, PRED_PT, CTRL_ALU(5)

%%tap123:
    ; Row base = tap_dst_va + tok * tap_stride_b
    S_MOV_C0            R45, 0x1bc, CTRL_ALU(6)             ; tap_stride_b (e.g. 51200)
    S_IMAD_WIDE_U32_R   R36, R39, R45, R36, CTRL_ALU(6)     ; tap_row_base

    ; tap_mode == 1 (all 5120)
    S_ISETP_U32_I       CMP_EQ, P3, R42, 1, CTRL_YLD(13)
    S_BRA               %%tap23, PRED_NP3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R38, 32, R36, CTRL_ALU(6)      ; + tid*32
    S_STG_E_128         R36, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R36, 16, R4, CTRL_RD(5, 2)
    S_BRA               %%notap, PRED_PT, CTRL_ALU(5)

%%tap23:
    ; tap_mode == 2 (lo 2560: tid < 320, 100% warp-uniform warps 0..9!)
    S_ISETP_U32_I       CMP_EQ, P3, R42, 2, CTRL_YLD(13)
    S_BRA               %%tap3, PRED_NP3, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P5, R38, 320, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R38, 32, R36, CTRL_YLD(13)     ; >=13c P5 margin + >=6c MIO-addr!
    S_STG_E_128         R36, 0,  R0, CTRL_RD(5, 1), PRED_P5
    S_STG_E_128         R36, 16, R4, CTRL_RD(5, 2), PRED_P5
    S_BRA               %%notap, PRED_PT, CTRL_ALU(5)

%%tap3:
    ; tap_mode == 3 (hi 2560: tid >= 320, stored at (tid-320)*32, 100% warp-uniform warps 10..19!)
    S_ISETP_U32_I       CMP_GE, P5, R38, 320, CTRL_ALU(1)
    S_IADD3_I           R45, R38, -320, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R45, 32, R36, CTRL_YLD(13)     ; >=13c P5 margin + >=6c MIO-addr!
    S_STG_E_128         R36, 0,  R0, CTRL_RD(5, 1), PRED_P5
    S_STG_E_128         R36, 16, R4, CTRL_RD(5, 2), PRED_P5

%%notap:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; 3c. Exact 2-accumulator sum_sq -> 20-warp reduction -> ping-pong SMEM[R44 + warp_id*4]!
    S_FMUL_R            R43, R0, R0, CTRL_ALU(1)
    S_FMUL_R            R45, R1, R1, CTRL_ALU(6)
    S_FFMA_R            R43, R2, R2, R43, CTRL_ALU(1)
    S_FFMA_R            R45, R3, R3, R45, CTRL_ALU(6)
    S_FFMA_R            R43, R4, R4, R43, CTRL_ALU(1)
    S_FFMA_R            R45, R5, R5, R45, CTRL_ALU(6)
    S_FFMA_R            R43, R6, R6, R43, CTRL_ALU(1)
    S_FFMA_R            R45, R7, R7, R45, CTRL_ALU(6)
    S_FADD_R            R43, R43, R45, CTRL_ALU(6)

    P2_WARP_SUM_F32_B1  R43, R32

    S_SHF_R_U32_I       R45, R38, 5, CTRL_ALU(1)            ; warp_id (0..19)
    S_LOP3_I            R42, R38, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHL_I             R45, R45, 2, CTRL_ALU(6)            ; warp_id * 4
    S_IADD3_R           R45, R45, R44, RZ, CTRL_ALU(1)      ; smem_base + warp_id*4
    S_ISETP_U32_I       CMP_EQ, P1, R42, 0, CTRL_YLD(13)    ; >=13c P1 + >=6c R45 MIO-addr!
    S_STS               R45, 0, R43, CTRL_RD(5, 2), PRED_P1

    ; 3d. PIPELINE Token t+1 loads BEFORE BAR.SYNC! (P2 = next_tok < tok_end, live to loop end!)
    S_IADD3_I           R42, R39, 160, RZ, CTRL_ALU(6)      ; next_tok = tok + 160
    S_ISETP_U32_R       CMP_LT, P2, R42, R40, CTRL_YLD(13)  ; P2 = has_next (CTA-uniform!)
    S_BRA               %%no_pref, PRED_NP2, CTRL_ALU(5)

    S_IADD3_I           R42, R41, 819200, RZ, CTRL_WAIT(32, 6) ; next_elem_off = elem_off + 160*5120; wait bar 5!

    ; Issue peer_next FIRST (longest latency ~350 ns NVLink -> bar 0, addr bar 5!)
    S_MOV_C0            R36, 0x178, CTRL_ALU(1)             ; peer_part_va
    S_MOV_C0            R37, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R42, 2, R36, CTRL_ALU(6)
    P2_PEER_LDG128      R8,  R36, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2)

    ; Issue self_next (L2-warm -> bar 3, addr bar 5!)
    S_MOV_C0            R36, 0x170, CTRL_WAIT(32, 1)        ; wait bar 5!
    S_MOV_C0            R37, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R42, 2, R36, CTRL_ALU(6)
    S_LDG_E_128         R12, R36, 0, CTRL_WR_RD_WAIT(3, 5, 0, 2)

    ; Issue X_next (local HBM2 -> bar 2, addr bar 5!)
    S_MOV_C0            R36, 0x168, CTRL_WAIT(32, 1)        ; wait bar 5!
    S_MOV_C0            R37, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R42, 4, R36, CTRL_ALU(6)
    S_LDG_E_128         R16, R36, 0,  CTRL_WR_RD_WAIT(2, 5, 0, 1)
    S_LDG_E_128         R20, R36, 16, CTRL_WR_RD_WAIT(2, 5, 0, 2)

%%no_pref:
    ; BAR.SYNC for Token t while Token t+1's peer/self/X travel in background!
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; waits X/tap/STS + last addr bar 5!

    ; 3e. Pass 2: Exact 20-warp binary tree reduction (bit-identical to v2_640!) using bar 1 ONLY
    S_LDS_128           R32, R44, 0,  CTRL_WR(1, 2)         ; warps 0..3
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R42, R32, R34, CTRL_ALU(1)          ; R42 = g0

    S_LDS_128           R32, R44, 16, CTRL_WR(1, 2)         ; warps 4..7
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)          ; g1
    S_FADD_R            R42, R42, R32, CTRL_ALU(1)          ; R42 = g0 + g1

    S_LDS_128           R32, R44, 32, CTRL_WR(1, 2)         ; warps 8..11
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R43, R32, R34, CTRL_ALU(1)          ; R43 = g2

    S_LDS_128           R32, R44, 48, CTRL_WR(1, 2)         ; warps 12..15
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)          ; g3
    S_FADD_R            R43, R43, R32, CTRL_ALU(6)          ; R43 = g2 + g3
    S_FADD_R            R42, R42, R43, CTRL_ALU(1)          ; R42 = (g0+g1) + (g2+g3)

    S_LDS_128           R32, R44, 64, CTRL_WR(1, 2)         ; warps 16..19
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)          ; g4
    S_FADD_R            R43, R42, R32, CTRL_ALU(6)          ; ((g0+g1)+(g2+g3)) + g4

    S_FMUL_I            R43, R43, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R43, R43, F32_EPS_1E6,  CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R43, R43, CTRL_WR(1, 4)   ; rms_scale (bar 1)

    ; Scale x_curr[0..7] * rms_scale * resident norm_w[0..7] (R24..R31, 0 norm_w reloads!)
    S_FMUL_R            R0, R0, R43, CTRL_WAIT(2, 1)        ; wait rms_scale (bar 1)
    S_FMUL_R            R1, R1, R43, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R43, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R43, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R43, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R43, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R43, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R43, CTRL_ALU(6)

    S_FMUL_R            R0, R0, R24, CTRL_WAIT(16, 1)       ; wait resident norm_w (bar 4; 0c on iters 1..3!)
    S_FMUL_R            R1, R1, R25, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R26, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R27, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R28, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R29, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R30, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R31, CTRL_ALU(6)

    ; Compute out_f16 ptr in R36:R37 & pack 8 FP32 -> 4 half2 regs (R32..R35) using bar 1 & 4 ONLY
    S_MOV_C0            R36, 0x160, CTRL_ALU(1)             ; out_f16_va
    S_MOV_C0            R37, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 2, R36, CTRL_ALU(1)       ; out_f16_va + elem_off*2
    P2_PACK4_F16_B14    R0, R1, R2, R3, R32, R33
    P2_PACK4_F16_B14    R4, R5, R6, R7, R34, R35
    S_STG_E_128         R36, 0, R32, CTRL_RD(5, 2)

    ; Advance tok (+160), elem_off (+819200), flip ping-pong smem_base (0 <-> 128), loop while P2!
    S_IADD3_I           R39, R39, 160, RZ, CTRL_ALU(1)
    S_IADD3_I           R41, R41, 819200, RZ, CTRL_ALU(1)
    S_LOP3_I            R44, R44, 128, LOP3_XOR, CTRL_ALU(6)
    S_BRA               %%tok_lp, PRED_P2, CTRL_ALU(5)

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)           ; wait final out_f16 STG (bar 5)!
    S_END_KERNEL
    S_PAD_256
%endmacro

; ============================================================================
; 1. Stage 1 (Design F): k_nvlink_ar_f16_res_rmsnorm_f16_v3_160_sm70
; ============================================================================
align 256
k_nvlink_ar_f16_res_rmsnorm_f16_v3_160_sm70:
    P2_AR_PERSISTENT_BODY 0

; ============================================================================
; 2. Stage 1 & 2 (Layer-63 1-Token Final FP32 AR): k_nvlink_ar_last_tok_f32_sm70
;    Reduces ONLY token (B - 1) (5120 floats = 20 KiB vs 10.0 MiB!).
;    grid = (5, 1, 1), block = 256 (5 * 256 * 4 = 5120 exact), regs = 32 (max GP = R29), smem = 0x400
;    Also handles arbitrary dim != 5120 cleanly via grid-stride loop (stride = 5120).
;
;    cbuf0 ABI (100% compatible with k_nvlink_allreduce_batch_add_v2 + SP-TP extension):
;      0x160 u64 x_va          ([B, dim] f32; destination & normal source X[B-1])
;      0x168 u64 self_part_va  ([B, dim] f32)
;      0x170 u64 peer_part_va  ([B, dim] f32, remote via NVLink 2.0)
;      0x178 u64 state_va      ([+16]=u32 B, [+20]=u32 call_seq)
;      0x180 u32 dim           (5120)
;      0x188 u64 my_flag_va    (local G_PEER_VA + PEER_SYNC_OFF; 0 = skip sync)
;      0x190 u64 peer_flag_va  (remote peer sync flag; 0 = skip CTA-0 signal)
;      0x198 u32 ar_slot_id    (128; expected_step = call_seq*128 + ar_slot_id)
;      0x1a0 u64 peer_x_va     (SP-TP GPU 0 authoritative X source; ignored when sp_mode==0)
;      0x1a8 u32 sp_mode       (0 = read local x_va[(B-1)*dim];
;                               1 = read peer_x_va[(B-1)*dim] via NVLink [all B>=1];
;                               2 = read flat peer_x_va[0] [20 KiB PEER_XLAST, all B>=1])
; ============================================================================
align 256
k_nvlink_ar_last_tok_f32_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..255)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; cta (0..4)

    S_MOV_C0            R2,  0x160, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)             ; self_part_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; peer_part_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R26, 0x178, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(6)             ; dim (5120)

    S_LDG_E_64          R28, R26, 16, CTRL_WR_RD_WAIT(2, 5, 0, 2) ; R28=B, R29=call_seq (bar 2, addr bar 5)
    S_IMAD_I            R9,  R1, 256, R0, CTRL_WAIT(3, 6)   ; cta*256 + tid
    S_SHL_I             R9,  R9, 2, CTRL_WAIT(36, 6)        ; ch = (cta*256 + tid)*4; wait bar 2(4)+bar 5(32)

    ; 0. Fused Barrier Signal (CTA 0 tid 0, skipped if my_flag_va==0 or peer_flag_va==0)
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R13, 0x194, CTRL_ALU(6)
    S_LOP3_R            R26, R10, R11, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R27, R12, R13, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R26, 0, CTRL_ALU(1)     ; P4 = sync_enabled
    S_ISETP_U32_I       CMP_NE, P3, R27, 0, CTRL_YLD(13)    ; P3 = sm_signal_enabled
    S_BRA               .lt_after_sig, PRED_NP4, CTRL_ALU(5)
    S_BRA               .lt_after_sig, PRED_NP3, CTRL_ALU(5)

    S_IADD3_R           R26, R0, R1, RZ, CTRL_ALU(6)        ; tid + cta == 0?
    S_ISETP_U32_I       CMP_NE, P0, R26, 0, CTRL_YLD(13)
    S_BRA               .lt_after_sig, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R26, 0x198, CTRL_ALU(6)             ; ar_slot_id (128)
    S_IMAD_I            R27, R29, 128, R26, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R12, R27, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.lt_after_sig:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; Guard B == 0 cleanly
    S_ISETP_U32_I       CMP_EQ, P0, R28, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Compute base pointers for token (B - 1): tok_off = (B - 1) * dim
    S_IADD3_I           R26, R28, -1, RZ, CTRL_ALU(6)       ; last_tok = B - 1
    S_IMAD_R            R27, R26, R8, RZ, CTRL_ALU(6)       ; tok_off = (B - 1) * dim
    S_IMAD_WIDE_U32_I   R2,  R27, 4, R2, CTRL_ALU(1)        ; x_tok_va    = x_va + tok_off*4
    S_IMAD_WIDE_U32_I   R4,  R27, 4, R4, CTRL_ALU(1)        ; self_tok_va = self_part_va + tok_off*4
    S_IMAD_WIDE_U32_I   R6,  R27, 4, R6, CTRL_ALU(6)        ; peer_tok_va = peer_part_va + tok_off*4

    ; Determine whether SP-TP peer X read is active: honor explicit sp_mode for ALL B >= 1!
    ; (Under sp256, B_lo = B >> 1, so GPU 1 owns [B>>1 .. B-1] -> GPU 1 ALWAYS owns token B-1,
    ;  even at B == 1 where GPU 0 owns [0..0) empty and GPU 1 owns token 0!)
    S_MOV_C0            R26, 0x1a8, CTRL_ALU(6)             ; sp_mode (0, 1, 2)
    S_ISETP_U32_I       CMP_NE, P5, R26, 0, CTRL_ALU(1)     ; P5 = (sp_mode != 0)
    S_ISETP_U32_I       CMP_EQ, P6, R26, 1, CTRL_ALU(6)     ; P6 = (sp_mode == 1 -> indexed)

    ; Compute src_x_tok_va in R14:R15:
    ;   eff_sp_mode == 0 -> x_tok_va (local)
    ;   eff_sp_mode == 1 -> peer_x_va + tok_off*4 (remote peer full X_f32)
    ;   eff_sp_mode == 2 -> peer_x_va + 0         (remote peer flat 20 KiB PEER_XLAST)
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(1)             ; peer_x_va
    S_MOV_C0            R15, 0x1a4, CTRL_ALU(6)
    S_SEL_R             R27, R27, RZ, P6, CTRL_ALU(6)       ; offset = (mode==1) ? tok_off : 0
    S_IMAD_WIDE_U32_I   R14, R27, 4, R14, CTRL_ALU(6)       ; peer_x_tok_va
    S_SEL_R             R14, R14, R2, P5, CTRL_ALU(1)       ; src_x_tok_lo
    S_SEL_R             R15, R15, R3, P5, CTRL_ALU(6)       ; src_x_tok_hi

    ; 1. Fused Barrier Spin: ONLY tid==0 polls LOCAL my_flag_va (R10:R11)
    S_BRA               .lt_loop, PRED_NP4, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .lt_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R26, 0x198, CTRL_ALU(6)             ; ar_slot_id
    S_IMAD_I            R27, R29, 128, R26, CTRL_ALU(6)     ; expected_step

.lt_spin:
    S_LDG_E_STRONG_SYS  R26, R10, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R26, R27, CTRL_WAIT_YLD(1, 13)
    S_BRA               .lt_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .lt_spin, PRED_PT, CTRL_ALU(5)

.lt_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; 2. Reduce token (B - 1) across ch = (cta*256 + tid)*4 (+ 5120 stride if dim > 5120)
    ;    Note: R28:R29 (B, call_seq) are dead after .lt_bar -> safe for src_x_ptr!
.lt_loop:
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_BRA               .lt_done, PRED_P0, CTRL_ALU(5)

    ; Compute element pointers (wait bar 5 from any previous STG before touching R10:R11/R12:R13/R28:R29!)
    S_IMAD_WIDE_U32_I   R10, R9, 4, R4,  CTRL_WAIT(32, 1)   ; self_ptr
    S_IMAD_WIDE_U32_I   R12, R9, 4, R6,  CTRL_ALU(1)        ; peer_ptr
    S_IMAD_WIDE_U32_I   R28, R9, 4, R14, CTRL_ALU(6)        ; src_x_ptr (disjoint from R16..R27!)

    S_LDG_E_128         R20, R10, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1) ; self[0..3] (bar 1, addr bar 5)
    P2_PEER_LDG128      R24, R12, 0, CTRL_WR_RD_WAIT(2, 5, 0, 1) ; peer[0..3] (bar 2, addr bar 5)

    ; Load X[B-1]: local LDG.E.128 when !P5 (sp_mode==0), or coherent peer LDG when P5!
    S_BRA               .lt_x_peer, PRED_P5, CTRL_ALU(5)
    S_LDG_E_128         R16, R28, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2) ; local X (bar 0, addr bar 5)
    S_BRA               .lt_x_done, PRED_PT, CTRL_ALU(5)
.lt_x_peer:
    P2_PEER_LDG128      R16, R28, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2) ; peer X  (bar 0, addr bar 5)
.lt_x_done:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; Exact FP32 order: x_new = X + (self + peer)
    S_FADD_R            R20, R20, R24, CTRL_WAIT(6, 1)      ; wait self(1) + peer(2) = 6
    S_FADD_R            R21, R21, R25, CTRL_ALU(1)
    S_FADD_R            R22, R22, R26, CTRL_ALU(1)
    S_FADD_R            R23, R23, R27, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_WAIT(1, 1)      ; wait X(0) = 1
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    ; Store to local x_tok_va + ch*4 (wait bar 5 from LDG addresses before writing R10:R11!)
    S_IMAD_WIDE_U32_I   R10, R9, 4, R2, CTRL_WAIT(32, 6)
    S_STG_E_128         R10, 0, R16, CTRL_RD(5, 2)

    S_IADD3_I           R9, R9, 5120, RZ, CTRL_ALU(6)
    S_BRA               .lt_loop, PRED_PT, CTRL_ALU(5)

.lt_done:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256

; ============================================================================
; 3. Stage 2 (Design E-Hybrid SP-TP): k_nvlink_rs_f16_res_rmsnorm_f16_sp256_sm70
;    160-CTA persistent (block=640, regs=48, 2 CTAs/SM = 40 warps/SM!)
;    1-Pass Reduce-Scatter + Sharded Residual Add + Sharded RMSNorm -> FP16.
;    GPU 0 (rank==0): owns [0 .. (B>>1)-1]  (256 tokens @ B=512 -> 2.50 MiB NVL)
;    GPU 1 (rank==1): owns [B>>1 .. B-1]    (256 tokens @ B=512 -> 2.50 MiB NVL)
; ============================================================================
align 256
k_nvlink_rs_f16_res_rmsnorm_f16_sp256_sm70:
    P2_AR_PERSISTENT_BODY 1


; ============================================================================
; 4. Stage 2 (--dflash2 Layer-33 SP-TP Cross-GPU Tap Copy): k_df2_l33_sp_tap_copy_sm70
;    grid = (160, 1, 1), block = 320 (10 warps, 320 * 8 = 2560 floats exact!), regs = 32, smem = 0x400
;    cbuf0 ABI:
;      0x160 u64 src_x_va        (local G_ACT_VA + ACT_X_OFF, [B, 5120] f32)
;      0x168 u64 dst_peer_tap_va (rank 0 -> gpu1.DF2_TAP_VA+0; rank 1 -> gpu0.DF2_TAP_VA+40960)
;      0x170 u64 state_va        ([+16] = u32 B)
;      0x178 u32 rank            (0 -> copy [0..B_lo-1, 2560..5119]; 1 -> copy [B_lo..B-1, 0..2559])
; ============================================================================
align 256
k_df2_l33_sp_tap_copy_sm70:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)       ; tid (0..319)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; cta (0..159)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)              ; src_x_va
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; dst_peer_tap_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; state_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(6)              ; rank
    S_LDG_E             R9, R6, 16, CTRL_WR_RD_WAIT(2, 5, 0, 2) ; R9 = B
    S_NOP               CTRL_WAIT(39, 1)                    ; wait bars 0(1)+1(2)+2(4)+5(32)

    ; B_lo (R10) = (B > 256) ? 256 : (B >> 1)
    S_SHF_R_U32_I       R10, R9, 1, CTRL_ALU(1)
    S_MOV_I             R11, 256, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P0, R9, 256, CTRL_YLD(13)
    S_SEL_R             R10, R11, R10, P0, CTRL_ALU(6)      ; R10 = B_lo

    ; P0 = (rank == 0):
    ;   tok_start = rank==0 ? 0 : B_lo
    ;   tok_end   = rank==0 ? B_lo : B
    ;   src_col_b = (rank==0 ? 10240 : 0) + tid * 32
    S_ISETP_U32_I       CMP_EQ, P0, R8, 0, CTRL_ALU(1)
    S_MOV_I             R12, 10240, CTRL_ALU(1)
    S_SHL_I             R13, R0, 5, CTRL_YLD(13)            ; tid * 32 (also >=13c P0 margin!)
    S_SEL_R             R11, RZ,  R10, P0, CTRL_ALU(1)      ; tok_start
    S_SEL_R             R9,  R10, R9,  P0, CTRL_ALU(1)      ; tok_end
    S_SEL_R             R12, R12, RZ,  P0, CTRL_ALU(6)      ; 10240 or 0
    S_IADD3_R           R1,  R1,  R11, RZ, CTRL_ALU(1)      ; tok = tok_start + cta
    S_IADD3_R           R12, R12, R13, RZ, CTRL_ALU(6)      ; src_col_b = col_base_b + tid*32

    ; Pre-offset base pointers by column byte offsets!
    S_IMAD_WIDE_U32_I   R2, R12, 1, R2, CTRL_ALU(1)         ; src_base = src_x_va + src_col_b
    S_IMAD_WIDE_U32_I   R4, R13, 1, R4, CTRL_ALU(6)         ; dst_base = dst_peer_tap_va + tid*32

.l33_lp:
    S_ISETP_U32_R       CMP_GE, P0, R1, R9, CTRL_YLD(13)
    S_BRA               .l33_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R6, R1, 20480, R2, CTRL_WAIT(32, 1) ; src_ptr = src_base + tok*20480
    S_IMAD_WIDE_U32_I   R14, R1, 51200, R4, CTRL_ALU(6)     ; dst_ptr = dst_base + tok*51200
    S_LDG_E_128         R16, R6, 0,  CTRL_WR_RD_WAIT(0, 5, 0, 1)
    S_LDG_E_128         R20, R6, 16, CTRL_WR_RD_WAIT(0, 5, 0, 2)
    S_NOP               CTRL_WAIT(33, 1)                    ; wait bar 0(1) + bar 5(32)
    S_STG_E_128         R14, 0,  R16, CTRL_RD(5, 1)
    S_STG_E_128         R14, 16, R20, CTRL_RD(5, 2)
    S_IADD3_I           R1,  R1, 160, RZ, CTRL_ALU(6)
    S_BRA               .l33_lp, PRED_PT, CTRL_ALU(5)

.l33_done:
    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256


; ============================================================================
; 5. Q18c: 1-Token/CTA L2-Pinned SP-TP Reduce-Scatter + Res + Tap + RMSNorm->FP16
;    k_nvlink_rs_f16_res_rmsnorm_f16_sp256_b1_sm70
;    grid = (256, 1, 1), block = 640 (20 warps, 8 elems/thread exact), regs = 48, smem = 0x400
;    100% ABI-compatible with k_nvlink_rs_f16_res_rmsnorm_f16_sp256_sm70!
; ============================================================================
align 256
k_nvlink_rs_f16_res_rmsnorm_f16_sp256_b1_sm70:
    S_S2R               R38, SR_TID_X,   CTRL_WR(0, 1)      ; tid (0..639)
    S_S2R               R39, SR_CTAID_X, CTRL_WR(1, 1)      ; cta (0..255)

    S_MOV_C0            R36, 0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R37, 0x18c, CTRL_ALU(6)
    S_LDG_E_64          R40, R36, 16, CTRL_WR_RD_WAIT(2, 5, 0, 2) ; R40=B, R41=call_seq
    S_NOP               CTRL_WAIT(39, 1)                    ; wait bar 0(1)+1(2)+2(4)+5(32)
    S_MOV_R             R42, R41, CTRL_ALU(6)               ; R42 = call_seq

    ; 0. Fused Barrier Signal (CTA 0 tid 0 fires IMMEDIATELY before any exit!)
    S_MOV_C0            R32, 0x190, CTRL_ALU(1)             ; my_flag_va
    S_MOV_C0            R33, 0x194, CTRL_ALU(1)
    S_MOV_C0            R34, 0x198, CTRL_ALU(1)             ; peer_flag_va
    S_MOV_C0            R35, 0x19c, CTRL_ALU(6)
    S_LOP3_R            R43, R32, R33, LOP3_OR, CTRL_ALU(1)
    S_LOP3_R            R44, R34, R35, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R43, 0, CTRL_ALU(1)     ; P4 = sync_enabled
    S_ISETP_U32_I       CMP_NE, P3, R44, 0, CTRL_YLD(13)    ; P3 = sm_signal_enabled
    S_BRA               .spb1_skip_sig, PRED_NP4, CTRL_ALU(5)
    S_BRA               .spb1_skip_sig, PRED_NP3, CTRL_ALU(5)

    S_IADD3_R           R45, R38, R39, RZ, CTRL_ALU(6)      ; tid + cta == 0?
    S_ISETP_U32_I       CMP_NE, P0, R45, 0, CTRL_YLD(13)
    S_BRA               .spb1_skip_sig, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R43, 0x1a8, CTRL_ALU(6)             ; ar_slot_id
    S_IMAD_I            R45, R42, 128, R43, CTRL_ALU(6)     ; expected_step
    S_MEMBAR_ALL_SYS    CTRL_ALU(6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R34, R45, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)

.spb1_skip_sig:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; 1. SP-TP sharding: B_lo = (B > 256) ? 256 : (B >> 1)
    S_SHF_R_U32_I       R43, R40, 1, CTRL_ALU(1)
    S_MOV_I             R44, 256, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GT, P0, R40, 256, CTRL_YLD(13)
    S_SEL_R             R43, R44, R43, P0, CTRL_ALU(1)      ; B_lo
    S_MOV_C0            R45, 0x1c0, CTRL_ALU(6)             ; rank
    S_ISETP_U32_I       CMP_EQ, P0, R45, 0, CTRL_YLD(13)
    S_SEL_R             R40, R43, R40, P0, CTRL_ALU(1)      ; tok_end
    S_SEL_R             R43, RZ,  R43, P0, CTRL_ALU(6)      ; tok_start
    S_IADD3_R           R39, R39, R43, RZ, CTRL_ALU(6)      ; tok = tok_start + cta

    S_ISETP_U32_R       CMP_GE, P0, R39, R40, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; 2. Compute elem_off (R41) & prefetch norm_w, X_in (.EF!), self_part BEFORE barrier spin!
    S_IMAD_I            R45, R39, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R41, R38, 8, R45, CTRL_ALU(6)       ; elem_off = tok*5120 + tid*8

    ; Prefetch norm_w[0..7] -> R24..R31 (bar 4, hidden behind barrier + Pass 1 + BAR.SYNC!)
    S_MOV_C0            R36, 0x180, CTRL_ALU(1)
    S_MOV_C0            R37, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R38, 32, R36, CTRL_ALU(6)
    S_LDG_E_128         R24, R36, 0,  CTRL_WR_RD_WAIT(4, 5, 0, 1)
    S_LDG_E_128         R28, R36, 16, CTRL_WR_RD_WAIT(4, 5, 0, 2)

    ; Prefetch X_in[0..7] -> R16..R23 via EVICT-FIRST (.EF -> zero L2 pollution!) (bar 2)
    S_MOV_C0            R36, 0x168, CTRL_WAIT(32, 1)
    S_MOV_C0            R37, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 4, R36, CTRL_ALU(6)
    S_LDG_E_128_EF      R16, R36, 0,  CTRL_WR_RD_WAIT(2, 5, 0, 1)
    S_LDG_E_128_EF      R20, R36, 16, CTRL_WR_RD_WAIT(2, 5, 0, 2)

    ; Prefetch self_part[0..7] -> R12..R15 (L2-warm from producer GEMM!) (bar 3)
    S_MOV_C0            R36, 0x170, CTRL_WAIT(32, 1)
    S_MOV_C0            R37, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 2, R36, CTRL_ALU(6)
    S_LDG_E_128         R12, R36, 0,  CTRL_WR_RD_WAIT(3, 5, 0, 2)

    ; 3. Fused Barrier Spin: ONLY tid==0 polls LOCAL my_flag_va
    S_BRA               .spb1_after_bar, PRED_NP4, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R38, 0, CTRL_YLD(13)
    S_BRA               .spb1_bar, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R43, 0x1a8, CTRL_ALU(6)
    S_IMAD_I            R45, R42, 128, R43, CTRL_ALU(6)     ; expected_step

.spb1_spin:
    S_LDG_E_STRONG_SYS  R43, R32, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R43, R45, CTRL_WAIT_YLD(1, 13)
    S_BRA               .spb1_bar, PRED_NP1, CTRL_ALU(5)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_NOP               CTRL_YLD(15)
    S_BRA               .spb1_spin, PRED_PT, CTRL_ALU(5)

.spb1_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

.spb1_after_bar:
    ; 4. Issue peer_part[0..7] NVLink load -> R8..R11 (bar 0)
    S_MOV_C0            R36, 0x178, CTRL_WAIT(32, 1)
    S_MOV_C0            R37, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 2, R36, CTRL_ALU(6)
    P2_PEER_LDG128      R8,  R36, 0, CTRL_WR_RD_WAIT(0, 5, 0, 2)

    ; Wait peer(0) + X(2) + self(3) + addr(5) = mask 45 -> unpack 16x HADD2.F32!
    S_F16_TO_F32_H0     R0,  R12, CTRL_WAIT(45, 1)
    S_F16_TO_F32_H1     R1,  R12, CTRL_ALU(1)
    S_F16_TO_F32_H0     R2,  R13, CTRL_ALU(1)
    S_F16_TO_F32_H1     R3,  R13, CTRL_ALU(1)
    S_F16_TO_F32_H0     R32, R8,  CTRL_ALU(1)
    S_F16_TO_F32_H1     R33, R8,  CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R9,  CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R9,  CTRL_ALU(9)

    S_FADD_R            R0,  R0,  R32, CTRL_ALU(1)
    S_FADD_R            R1,  R1,  R33, CTRL_ALU(1)
    S_FADD_R            R2,  R2,  R34, CTRL_ALU(1)
    S_FADD_R            R3,  R3,  R35, CTRL_ALU(6)
    S_FADD_R            R0,  R16, R0,  CTRL_ALU(1)
    S_FADD_R            R1,  R17, R1,  CTRL_ALU(1)
    S_FADD_R            R2,  R18, R2,  CTRL_ALU(1)
    S_FADD_R            R3,  R19, R3,  CTRL_ALU(1)

    S_F16_TO_F32_H0     R4,  R14, CTRL_ALU(1)
    S_F16_TO_F32_H1     R5,  R14, CTRL_ALU(1)
    S_F16_TO_F32_H0     R6,  R15, CTRL_ALU(1)
    S_F16_TO_F32_H1     R7,  R15, CTRL_ALU(1)
    S_F16_TO_F32_H0     R32, R10, CTRL_ALU(1)
    S_F16_TO_F32_H1     R33, R10, CTRL_ALU(1)
    S_F16_TO_F32_H0     R34, R11, CTRL_ALU(1)
    S_F16_TO_F32_H1     R35, R11, CTRL_ALU(9)

    S_FADD_R            R4,  R4,  R32, CTRL_ALU(1)
    S_FADD_R            R5,  R5,  R33, CTRL_ALU(1)
    S_FADD_R            R6,  R6,  R34, CTRL_ALU(1)
    S_FADD_R            R7,  R7,  R35, CTRL_ALU(6)
    S_FADD_R            R4,  R20, R4,  CTRL_ALU(1)
    S_FADD_R            R5,  R21, R5,  CTRL_ALU(1)
    S_FADD_R            R6,  R22, R6,  CTRL_ALU(1)
    S_FADD_R            R7,  R23, R7,  CTRL_ALU(6)

    ; 5. Store updated X_f32 via EVICT-FIRST STG.E.EF.128 (pins out_f16 2.50 MiB in 6 MiB L2!)
    S_MOV_C0            R36, 0x168, CTRL_ALU(1)
    S_MOV_C0            R37, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 4, R36, CTRL_ALU(6)
    S_STG_E_EF_128      R36, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_EF_128      R36, 16, R4, CTRL_RD(5, 2)

    ; 5b. Optional tap capture (tap_mode 1..4)
    S_MOV_C0            R42, 0x1b8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R42, 0, CTRL_YLD(13)
    S_BRA               .spb1_notap, PRED_P3, CTRL_ALU(5)

    S_MOV_C0            R36, 0x1b0, CTRL_WAIT(32, 1)
    S_MOV_C0            R37, 0x1b4, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P3, R42, 4, CTRL_YLD(13)
    S_BRA               .spb1_tap123, PRED_NP3, CTRL_ALU(5)
    S_IADD3_I           R43, R40, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_NE, P3, R39, R43, CTRL_YLD(13)
    S_BRA               .spb1_notap, PRED_P3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R38, 32, R36, CTRL_ALU(6)
    S_STG_E_128         R36, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_128         R36, 16, R4, CTRL_RD(5, 2)
    S_BRA               .spb1_notap, PRED_PT, CTRL_ALU(5)

.spb1_tap123:
    S_MOV_C0            R45, 0x1bc, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R36, R39, R45, R36, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_EQ, P3, R42, 1, CTRL_YLD(13)
    S_BRA               .spb1_tap23, PRED_NP3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R38, 32, R36, CTRL_ALU(6)
    S_STG_E_EF_128      R36, 0,  R0, CTRL_RD(5, 1)
    S_STG_E_EF_128      R36, 16, R4, CTRL_RD(5, 2)
    S_BRA               .spb1_notap, PRED_PT, CTRL_ALU(5)

.spb1_tap23:
    S_ISETP_U32_I       CMP_EQ, P3, R42, 2, CTRL_YLD(13)
    S_BRA               .spb1_tap3, PRED_NP3, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P5, R38, 320, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R38, 32, R36, CTRL_YLD(13)
    S_STG_E_EF_128      R36, 0,  R0, CTRL_RD(5, 1), PRED_P5
    S_STG_E_EF_128      R36, 16, R4, CTRL_RD(5, 2), PRED_P5
    S_BRA               .spb1_notap, PRED_PT, CTRL_ALU(5)

.spb1_tap3:
    S_ISETP_U32_I       CMP_GE, P5, R38, 320, CTRL_ALU(1)
    S_IADD3_I           R45, R38, -320, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R45, 32, R36, CTRL_YLD(13)
    S_STG_E_EF_128      R36, 0,  R0, CTRL_RD(5, 1), PRED_P5
    S_STG_E_EF_128      R36, 16, R4, CTRL_RD(5, 2), PRED_P5

.spb1_notap:
    S_WARPSYNC_ALL      CTRL_ALU(6)

    ; 6. Exact 2-accumulator sum_sq -> 20-warp reduction -> SMEM[0..76]
    S_FMUL_R            R43, R0, R0, CTRL_ALU(1)
    S_FMUL_R            R45, R1, R1, CTRL_ALU(6)
    S_FFMA_R            R43, R2, R2, R43, CTRL_ALU(1)
    S_FFMA_R            R45, R3, R3, R45, CTRL_ALU(6)
    S_FFMA_R            R43, R4, R4, R43, CTRL_ALU(1)
    S_FFMA_R            R45, R5, R5, R45, CTRL_ALU(6)
    S_FFMA_R            R43, R6, R6, R43, CTRL_ALU(1)
    S_FFMA_R            R45, R7, R7, R45, CTRL_ALU(6)
    S_FADD_R            R43, R43, R45, CTRL_ALU(6)

    P2_WARP_SUM_F32_B1  R43, R32

    S_SHF_R_U32_I       R45, R38, 5, CTRL_ALU(1)            ; warp_id (0..19)
    S_LOP3_I            R42, R38, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_SHL_I             R45, R45, 2, CTRL_ALU(1)            ; warp_id * 4
    S_ISETP_U32_I       CMP_EQ, P1, R42, 0, CTRL_YLD(13)
    S_STS               R45, 0, R43, CTRL_RD(5, 2), PRED_P1
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Exact 20-warp binary tree reduction (bit-identical to v2_640!)
    S_LDS_128           R32, RZ, 0,  CTRL_WR(1, 2)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R42, R32, R34, CTRL_ALU(1)

    S_LDS_128           R32, RZ, 16, CTRL_WR(1, 2)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)
    S_FADD_R            R42, R42, R32, CTRL_ALU(1)

    S_LDS_128           R32, RZ, 32, CTRL_WR(1, 2)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R43, R32, R34, CTRL_ALU(1)

    S_LDS_128           R32, RZ, 48, CTRL_WR(1, 2)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)
    S_FADD_R            R43, R43, R32, CTRL_ALU(6)
    S_FADD_R            R42, R42, R43, CTRL_ALU(1)

    S_LDS_128           R32, RZ, 64, CTRL_WR(1, 2)
    S_FADD_R            R32, R32, R33, CTRL_WAIT(2, 1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(6)
    S_FADD_R            R32, R32, R34, CTRL_ALU(6)
    S_FADD_R            R43, R42, R32, CTRL_ALU(6)

    S_FMUL_I            R43, R43, F32_INV_5120, CTRL_ALU(6)
    S_FADD_I            R43, R43, F32_EPS_1E6,  CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R43, R43, CTRL_WR(1, 4)

    S_FMUL_R            R0, R0, R43, CTRL_WAIT(2, 1)
    S_FMUL_R            R1, R1, R43, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R43, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R43, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R43, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R43, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R43, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R43, CTRL_ALU(6)

    S_FMUL_R            R0, R0, R24, CTRL_WAIT(16, 1)       ; wait prefetched norm_w (bar 4)!
    S_FMUL_R            R1, R1, R25, CTRL_ALU(1)
    S_FMUL_R            R2, R2, R26, CTRL_ALU(1)
    S_FMUL_R            R3, R3, R27, CTRL_ALU(1)
    S_FMUL_R            R4, R4, R28, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R29, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R30, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R31, CTRL_ALU(6)

    ; 7. Pack & L2-WARM STG.E.128 to out_f16 (2.50 MiB pinned hot in 6 MiB L2 for Async CE TX & Wave-0!)
    S_MOV_C0            R36, 0x160, CTRL_ALU(1)
    S_MOV_C0            R37, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R41, 2, R36, CTRL_ALU(1)
    P2_PACK4_F16_B14    R0, R1, R2, R3, R32, R33
    P2_PACK4_F16_B14    R4, R5, R6, R7, R34, R35
    S_STG_E_128         R36, 0, R32, CTRL_RD(5, 2)

    S_EXIT              PRED_PT, CTRL_WAIT(32, 5)
    S_END_KERNEL
    S_PAD_256
