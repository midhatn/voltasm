; SPDX-License-Identifier: MIT
; ============================================================================
; spec_sass_judge.inc - Pure x86-64 NASM Zero-Copy NVLink Peer-GPU Shadow Judge
;
; Zero libc. Zero CUDA. Zero libcuda.so. Zero Python.
;
; Executes asynchronous, strict 0-ULP bitwise (+ IEEE-754 FP16/FP32 NaN/+-Inf)
; shadow verification on idle peer GPU 1 over NVLink 2.0 (0 MiB duplicate
; weights on GPU 1 via GPU_ALLOC_PEER unified virtual addressing, 0% SM tax
; on serving GPU 0 via dedicated NVC3B5 NON_PIPELINED FLUSH_SYS copy engine).
;
; Dedicated GPU 1 allocations (~7.1 MiB total; fits inside Mind-Git's 512 MiB
; peer reserve without touching GPU 0's static G_CTRL_VA + 0 pushbuffer):
;   - g_ssj_prog_va  : immutable Golden SASS mirror + appended 1-CTA SM70
;                      bitwise comparator ssj_k_cmp_u32_sm70 (2048 B, 128 slots)
;   - g_ssj_qmd_va   : 64 KiB low-VA BAR1 WC QMDv02_02 + cbuf0 slab (shadow,
;                      async cmp, sync cmp, and 8 exported ABBA bench slots)
;   - g_ssj_stage_va : 4 MiB GPU_ALLOC_PEER staging buffer on GPU 1:
;                        +0x000000 x_in   (1 MiB)
;                        +0x100000 y_cand (1 MiB)
;                        +0x200000 y_gold (1 MiB)
;                        +0x300000 aux    (1 MiB: state_256b, y1/y2, sk_ctr)
;   - g_ssj_ctrl_va  : 64 KiB low-VA cached sysmem (dual-mapped via UVM):
;                        +0x0000 pushbuf_gpu1      (4 KiB, async compute PB)
;                        +0x1000 sem_gpu1          (u64, async completion sem)
;                        +0x2000 verdict_16b       (16 B async verdict)
;                        +0x2040 sync_verdict_16b  (16 B sync verdict)
;                        +0x2080 sem_gpu1_sync     (u64, sync completion sem)
;                        +0x2100 ts_4w_a           (16 B 4W timestamp slot A)
;                        +0x2200 ts_4w_b           (16 B 4W timestamp slot B)
;                        +0x3000 pushbuf_gpu0_dma  (4 KiB, GPU 0 NVC3B5 PB)
;                        +0x4000 sem_gpu0_dma      (u64, cross-GPU DMA sem)
;                        +0x5000 pushbuf_gpu1_sync (4 KiB, sync compute PB)
;                        +0x6000 zero_4k           (4 KiB zero source for init)
;
; Comparator kernel notes (ssj_k_cmp_u32_sm70):
;   - grid=(1,1,1), block=(256,1,1), 28 live GPRs (QMD regs=32).
;   - Uses SHFL.BFLY warp reduction + 128 B SMEM (inside GV100's mandatory
;     0x400 B QMDv02_02 SMEM floor, 0 B above floor) + single thread-0
;     STG.E.128.STRONG.SYS + MEMBAR.ALL.SYS. Avoids PCIe AtomicOps hazards
;     when writing directly to host-mapped sysmem verdict_16b and produces
;     exact bad_count, nan_count (NaN/+-Inf), min first_idx (0xFFFFFFFF if clean), and
;     bitwise xor_acc across all 256 threads.
; ============================================================================
%ifndef SPEC_SASS_JUDGE_INC
%define SPEC_SASS_JUDGE_INC

extern gpu_submit_copy

; --- Fallback guard macros if included standalone ---
%ifndef QSLOT_STRIDE
%define QSLOT_STRIDE                0x400
%endif
%ifndef QSLOT_CBUF_OFF
%define QSLOT_CBUF_OFF              0x100
%endif

; --- Judge configuration & geometry constants ---
%define SSJ_DEFAULT_RATE            64
%define SSJ_MIN_RATE                1
%define SSJ_MAX_RATE                256
%define SSJ_BAN_CAP                 256
%define SSJ_BAN_MASK                (SSJ_BAN_CAP - 1)
%define SSJ_SHA256_BYTES            32
%define SSJ_BAN_RING_BYTES          (SSJ_BAN_CAP * SSJ_SHA256_BYTES) ; 8 KiB
%define SSJ_VA49_MASK               0x0001FFFFFFFFFFFF
%define SSJ_QMD_PROG_ADDR_OFF       192
%define SSJ_QMD_CLEAR_FLAGS_MASK    (~(QMD_DW4_DEP_LINK | QMD_DW4_REL0_EN | QMD_DW4_REL1_EN) & 0xFFFFFFFF)
%define SSJ_SEQ_WRAP_LIMIT          0xFFFFFFF0

; --- Comparator kernel launch geometry ---
%define SSJ_CMP_SLOTS               128
%define SSJ_CMP_PROG_BYTES          (SSJ_CMP_SLOTS * 16)             ; 2048 B
%define SSJ_CMP_BLOCK_X             256
%define SSJ_CMP_REGS                32
%define SSJ_CMP_SMEM_BYTES          0x400                            ; GV100 QMDv02_02 floor (uses 128 B)
%define SSJ_MAX_CMP_U32             (SSJ_STAGE_SLICE_BYTES >> 2)     ; 262,144 u32 words (1 MiB)

; --- Dedicated GPU 1 QMD slab layout (64 KiB low-VA BAR1 WC, 64 slots) ---
%define SSJ_QMD_SLAB_BYTES          0x10000
%define SSJ_QMD_SHADOW_OFF          0x0000                           ; slot 0: shadow Golden QMD + cbuf0
%define SSJ_QMD_CMP_OFF             0x0400                           ; slot 1: async comparator QMD + cbuf0
%define SSJ_QMD_SYNC_CMP_OFF        0x0800                           ; slot 2: sync comparator QMD + cbuf0
%define SSJ_QMD_ABBA_BASE_OFF       0x1000                           ; slots 4..11 exported for ABBA bench
%define SSJ_QMD_ABBA_SLOTS          8

; --- Dedicated 4 MiB GPU_ALLOC_PEER staging slab layout on GPU 1 ---
%define SSJ_STAGE_TOTAL_BYTES       0x400000                         ; 4 MiB
%define SSJ_STAGE_SLICE_BYTES       0x100000                         ; 1 MiB per slice
%define SSJ_STAGE_X_OFF             0x000000                         ; x_in   (1 MiB)
%define SSJ_STAGE_YCAND_OFF         0x100000                         ; y_cand (1 MiB)
%define SSJ_STAGE_YGOLD_OFF         0x200000                         ; y_gold (1 MiB)
%define SSJ_STAGE_AUX_OFF           0x300000                         ; aux    (1 MiB)
%define SSJ_STAGE_STATE_BYTES       256                              ; ACT_STATE_OFF snapshot
%define SSJ_STAGE_Y1_AUX_OFF        0x301000                         ; 448 KiB aux Y1 / sk_part
%define SSJ_STAGE_Y2_AUX_OFF        0x371000                         ; 448 KiB aux Y2 / sk_head
%define SSJ_STAGE_SK_CTR_OFF        0x3E1000                         ; 4 KiB zeroed split-K counters

; --- Dedicated 64 KiB low-VA cached sysmem control slab layout ---
%define SSJ_CTRL_SLAB_BYTES         0x10000
%define SSJ_CTRL_PB_GPU1_OFF        0x0000                           ; GPU 1 async compute pushbuffer
%define SSJ_CTRL_SEM_GPU1_OFF       0x1000                           ; GPU 1 async completion semaphore (u64)
%define SSJ_CTRL_VERDICT_OFF        0x2000                           ; 16 B async verdict struct
%define SSJ_CTRL_SYNC_VERDICT_OFF   0x2040                           ; 16 B sync verdict struct
%define SSJ_CTRL_SYNC_SEM_OFF       0x2080                           ; GPU 1 sync completion semaphore (u64)
%define SSJ_CTRL_TS_A_OFF           0x2100                           ; 16 B 4W timestamp slot A (ABBA)
%define SSJ_CTRL_TS_B_OFF           0x2200                           ; 16 B 4W timestamp slot B (ABBA)
%define SSJ_CTRL_PB_GPU0_DMA_OFF    0x3000                           ; GPU 0 async NVC3B5 capture DMA PB
%define SSJ_CTRL_SEM_GPU0_DMA_OFF   0x4000                           ; GPU 0->1 cross-GPU DMA semaphore (u64)
%define SSJ_CTRL_PB_GPU1_SYNC_OFF   0x5000                           ; GPU 1 sync compute pushbuffer
%define SSJ_CTRL_ZERO_4K_OFF        0x6000                           ; 4 KiB zeroed staging source

; --- 16-byte verdict struct offsets ---
%define SSJV_BAD_COUNT              0                                ; u32 count of i where a[i] != b[i]
%define SSJV_NAN_COUNT              4                                ; u32 total nonfinite (NaN/+-Inf) values across a and b
%define SSJV_FIRST_IDX              8                                ; u32 min bad/nonfinite index (0xFFFFFFFF=clean)
%define SSJV_XOR_ACC                12                               ; u32 XOR of (a[i] ^ b[i])

; --- Volta compute class >48 KiB SMEM opt-in method ---
%define SSJ_NVC3C0_SMEM_OPTIN_MTHD  0x023c

; --- Exported globals & functions ---
global g_ssj_enabled, g_ssj_ready, g_ssj_rate, g_ssj_force_next
global g_ssj_fault_flag, g_ssj_checks_run, g_ssj_faults_caught
global g_ssj_last_fault_step, g_ssj_last_fault_kid
global g_ssj_last_bad_cnt, g_ssj_last_nan_cnt, g_ssj_last_first_idx, g_ssj_last_xor_acc
global g_ssj_pending, g_ssj_pend_step, g_ssj_pend_kid
global g_ssj_prog_va, g_ssj_prog_bytes, g_ssj_golden_bytes, g_ssj_cmp_prog_va
global g_ssj_qmd_va, g_ssj_abba_qmd_va, g_ssj_stage_va, g_ssj_ctrl_va
global g_ssj_verdict_va, g_ssj_ts_a_va, g_ssj_ts_b_va
global g_ssj_ban_hashes, g_ssj_ban_count, g_ssj_ban_head
global ssj_k_cmp_u32_sm70, ssj_k_cmp_u32_sm70_end
global ssj_init, ssj_ban_add, ssj_ban_contains, ssj_ban_clear
global ssj_mark_hot_swap, ssj_should_sample
global ssj_submit_compare_async, ssj_submit_shadow_qmd
global ssj_poll_verdict, ssj_wait_verdict, ssj_handle_fault
global ssj_gpu1_run_cmp_sync

section .bss
alignb 64
g_ssj_enabled:          resd 1          ; 0=disabled, 1=enabled (--spec-sass)
g_ssj_ready:            resd 1          ; 1 after ssj_init succeeds
g_ssj_rate:             resd 1          ; 1..256 (default 64, --spec-sass-judge-rate)
g_ssj_force_next:       resd 1          ; >0 forces verification on next 1..2 steps after hot-swap
g_ssj_fault_flag:       resd 1          ; atomic u32: 1 when shadow fault detected
g_ssj_pending:          resd 1          ; 1 while async shadow compare is in flight on GPU 1
g_ssj_pend_step:        resd 1          ; decode step of in-flight async compare
g_ssj_pend_kid:         resd 1          ; kernel ID of in-flight async compare
g_ssj_last_fault_step:  resd 1          ; step of most recent fault
g_ssj_last_fault_kid:   resd 1          ; kernel ID of most recent fault
g_ssj_last_bad_cnt:     resd 1          ; bad_count of most recent fault
g_ssj_last_nan_cnt:     resd 1          ; nan_count of most recent fault
g_ssj_last_first_idx:   resd 1          ; first_idx of most recent fault
g_ssj_last_xor_acc:     resd 1          ; xor_acc of most recent fault
g_ssj_win_id:           resd 1          ; current step / K window index
g_ssj_win_phase:        resd 1          ; randomized phase in [0..K-1] for current window

alignb 8
g_ssj_checks_run:       resq 1          ; total completed async shadow comparisons
g_ssj_faults_caught:    resq 1          ; total faults/timeouts caught
g_ssj_rng_state:        resq 1          ; xorshift64* state for randomized phase selection
g_ssj_prog_va:          resq 1          ; GPU 1 immutable Golden SASS mirror base VA
g_ssj_prog_bytes:       resq 1          ; allocated bytes of g_ssj_prog_va (64 KiB aligned)
g_ssj_golden_bytes:     resq 1          ; exact (sass_kernels_end - sass_kernels_start)
g_ssj_cmp_prog_va:      resq 1          ; GPU 1 VA of appended ssj_k_cmp_u32_sm70 (256 B aligned)
g_ssj_qmd_va:           resq 1          ; GPU 1 64 KiB low-VA BAR1 WC QMD + cbuf0 slab
g_ssj_abba_qmd_va:      resq 1          ; GPU 1 exported ABBA QMD base (g_ssj_qmd_va + 0x1000)
g_ssj_stage_va:         resq 1          ; GPU 1 4 MiB GPU_ALLOC_PEER staging slab
g_ssj_ctrl_va:          resq 1          ; 64 KiB low-VA cached sysmem control slab (dual-mapped)
g_ssj_verdict_va:       resq 1          ; g_ssj_ctrl_va + SSJ_CTRL_VERDICT_OFF
g_ssj_ts_a_va:          resq 1          ; g_ssj_ctrl_va + SSJ_CTRL_TS_A_OFF
g_ssj_ts_b_va:          resq 1          ; g_ssj_ctrl_va + SSJ_CTRL_TS_B_OFF
g_ssj_gpu1_seq:         resq 1          ; monotonic 32-bit-bounded async completion seq
g_ssj_gpu1_sync_seq:    resq 1          ; monotonic 32-bit-bounded sync completion seq
g_ssj_gpu0_dma_seq:     resq 1          ; monotonic 32-bit-bounded GPU 0 capture DMA seq
g_ssj_prog_hmem:        resd 1          ; RM handle for g_ssj_prog_va
g_ssj_qmd_hmem:         resd 1          ; RM handle for g_ssj_qmd_va
g_ssj_stage_hmem:       resd 1          ; RM handle for g_ssj_stage_va
g_ssj_ctrl_hmem:        resd 1          ; RM handle for g_ssj_ctrl_va

alignb 64
g_ssj_ban_count:        resd 1          ; active entries in ban ring (0..256)
g_ssj_ban_head:         resd 1          ; next insertion cursor (0..255)
alignb 64
g_ssj_ban_hashes:       resb SSJ_BAN_RING_BYTES ; 256 x 32 B = 8 KiB SHA-256 ring

section .rodata
msg_ssj_ok1:        db "[OK] SPEC-JUDGE peer-GPU shadow judge ready (rate=1/", 0
msg_ssj_ok2:        db ", cmp_slots=128, stage=4 MiB, peer_weights=0 MiB dup, ban_cap=256)", 10, 0
msg_ssj_err_p2p:    db "[ERR] SPEC-JUDGE requires an NVLink peer GPU (peer mapping inactive)", 10, 0
msg_ssj_err_sz:     db "[ERR] SPEC-JUDGE Golden SASS image size invalid or exceeds PROG_ARENA_BYTES", 10, 0
msg_ssj_err_alc:    db "[ERR] SPEC-JUDGE peer GPU allocation failed", 10, 0
msg_ssj_err_init:   db "[ERR] SPEC-JUDGE peer GPU compute channel init wait failed", 10, 0

msg_ssj_flt_mg:     db "[SPEC-JUDGE] FAULT caught -> golden reverted + NVLink Mind-Git restored (kid=", 0
msg_ssj_flt_nomg:   db "[SPEC-JUDGE] FAULT caught -> golden reverted (vault inactive, kid=", 0
msg_ssj_flt_step:   db ", step=", 0
msg_ssj_flt_bad:    db ", bad=", 0
msg_ssj_flt_nan:    db ", nan=", 0
msg_ssj_flt_idx:    db ", first=", 0
msg_ssj_flt_xor:    db ", xor=", 0
msg_ssj_flt_pos:    db ", pos=", 0
msg_ssj_flt_end:    db ")", 10, 0

; ============================================================================
; ssj_k_cmp_u32_sm70 - 1-CTA (256-thread, 8-warp) Volta SM70 bitwise + nonfinite
; (NaN/+-Inf) comparator micro-kernel (128 slots = 2048 B, 28 GPRs, 128 B SMEM).
;
; cbuf0 arguments:
;   c[0x0][0x160] : ptr_a       (u64, 4-byte aligned, y_cand)
;   c[0x0][0x168] : ptr_b       (u64, 4-byte aligned, y_gold)
;   c[0x0][0x170] : out_verdict (u64, 16-byte aligned -> {bad, nan, first, xor})
;   c[0x0][0x178] : n_u32       (u32, number of 32-bit words)
;   c[0x0][0x17c] : is_fp16     (u32, 0=FP32 nonfinite check, 1=FP16 packed nonfinite check)
;
; Verified cleanly against Volta SM70 codec, scoreboard hazard audit (0
; findings), CFG RAW/WAR auditor (0 errs, 0 wars), and 32-lane SIMT emulator.
; ============================================================================
align 16
ssj_k_cmp_u32_sm70:
    dq 0x0000000000007919, 0x000e240000002100 ; /*0000*/ S2R R0, SR_TID.X | stall=2 wr=0
    dq 0x00005800ff027624, 0x000fe200078e00ff ; /*0010*/ IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=1
    dq 0x00005900ff037624, 0x000fe200078e00ff ; /*0020*/ IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=1
    dq 0x00005a00ff047624, 0x000fe200078e00ff ; /*0030*/ IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x168] | stall=1
    dq 0x00005b00ff057624, 0x000fe200078e00ff ; /*0040*/ IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x16c] | stall=1
    dq 0x00005e00ff067624, 0x000fe200078e00ff ; /*0050*/ IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x178] | stall=1
    dq 0x00005f00ff077624, 0x000fe200078e00ff ; /*0060*/ IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x17c] | stall=1
    dq 0x00000000ff0c7424, 0x000fe200078e00ff ; /*0070*/ IMAD.MOV.U32 R12, RZ, RZ, 0x0 | stall=1
    dq 0x00000000ff0d7424, 0x000fe200078e00ff ; /*0080*/ IMAD.MOV.U32 R13, RZ, RZ, 0x0 | stall=1
    dq 0xffffffffff0e7424, 0x000fe200078e00ff ; /*0090*/ IMAD.MOV.U32 R14, RZ, RZ, 0xffffffff | stall=1
    dq 0x00000000ff0f7424, 0x000fe200078e00ff ; /*00a0*/ IMAD.MOV.U32 R15, RZ, RZ, 0x0 | stall=1
    dq 0x00000001ff1b7424, 0x001fec00078e00ff ; /*00b0*/ IMAD.MOV.U32 R27, RZ, RZ, 0x1 | stall=6 wait=0x1
    dq 0x000000ff00017210, 0x000fe80007ffe0ff ; /*00c0*/ IADD3 R1, R0, RZ, RZ | stall=4
    dq 0x000000ff0700720c, 0x000fe20003f05070 ; /*00d0*/ ISETP.NE.U32.AND P0, PT, R7, RZ, PT | stall=1
    dq 0x000000060100720c, 0x000fd80003f21070 ; /*00e0*/ ISETP.LT.U32.AND P1, PT, R1, R6, PT | stall=12 yield=1
    dq 0x000002a000009947, 0x000fe20003800000 ; /*00f0*/ @!P1 BRA 0x3a0 | stall=1
    dq 0x0000000401087825, 0x000fe200078e0002 ; /*0100*/ IMAD.WIDE.U32 R8, R1, 0x4, R2 | stall=1
    dq 0x00000004010a7825, 0x000fec00078e0004 ; /*0110*/ IMAD.WIDE.U32 R10, R1, 0x4, R4 | stall=6
    dq 0x0000000008107381, 0x00046200001ee900 ; /*0120*/ LDG.E.SYS R16, [R8] | stall=1 wr=1 rd=2
    dq 0x000000000a117381, 0x00046400001ee900 ; /*0130*/ LDG.E.SYS R17, [R10] | stall=2 wr=1 rd=2
    dq 0x0000001110127212, 0x002fe800078e3cff ; /*0140*/ LOP3.LUT R18, R16, R17, RZ, 0x3c, !PT | stall=4 wait=0x2
    dq 0x000000ff1200720c, 0x000fe20003f45070 ; /*0150*/ ISETP.NE.U32.AND P2, PT, R18, RZ, PT | stall=1
    dq 0x000000120f0f7212, 0x000fe200078e3cff ; /*0160*/ LOP3.LUT R15, R15, R18, RZ, 0x3c, !PT | stall=1
    dq 0x0000008000000947, 0x000fe80003800000 ; /*0170*/ @P0 BRA 0x200 | stall=4
    dq 0x7fffffff10137812, 0x000fe200078ec0ff ; /*0180*/ LOP3.LUT R19, R16, 0x7fffffff, RZ, 0xc0, !PT | stall=1
    dq 0x7fffffff11147812, 0x000fe800078ec0ff ; /*0190*/ LOP3.LUT R20, R17, 0x7fffffff, RZ, 0xc0, !PT | stall=4
    dq 0x7f8000001300780c, 0x000fe20003f66070 ; /*01a0*/ ISETP.GE.U32.AND P3, PT, R19, 0x7f800000, PT | stall=1
    dq 0x7f8000001400780c, 0x000fec0003f86070 ; /*01b0*/ ISETP.GE.U32.AND P4, PT, R20, 0x7f800000, PT | stall=6
    dq 0x000000001b157807, 0x000fe20001800000 ; /*01c0*/ SEL R21, R27, 0x0, P3 | stall=1
    dq 0x000000001b1a7807, 0x000fe80002000000 ; /*01d0*/ SEL R26, R27, 0x0, P4 | stall=4
    dq 0x0000001a151a7210, 0x000fe80007ffe0ff ; /*01e0*/ IADD3 R26, R21, R26, RZ | stall=4
    dq 0x000000f000007947, 0x000fe20003800000 ; /*01f0*/ BRA 0x2f0 | stall=1
    dq 0x00007fff10137812, 0x000fe200078ec0ff ; /*0200*/ LOP3.LUT R19, R16, 0x7fff, RZ, 0xc0, !PT | stall=1
    dq 0x7fff000010147812, 0x000fe200078ec0ff ; /*0210*/ LOP3.LUT R20, R16, 0x7fff0000, RZ, 0xc0, !PT | stall=1
    dq 0x00007fff11157812, 0x000fe200078ec0ff ; /*0220*/ LOP3.LUT R21, R17, 0x7fff, RZ, 0xc0, !PT | stall=1
    dq 0x7fff0000111a7812, 0x000fe800078ec0ff ; /*0230*/ LOP3.LUT R26, R17, 0x7fff0000, RZ, 0xc0, !PT | stall=4
    dq 0x00007c001300780c, 0x000fe20003f66070 ; /*0240*/ ISETP.GE.U32.AND P3, PT, R19, 0x7c00, PT | stall=1
    dq 0x7c0000001400780c, 0x000fe20003f86070 ; /*0250*/ ISETP.GE.U32.AND P4, PT, R20, 0x7c000000, PT | stall=1
    dq 0x00007c001500780c, 0x000fe20003fa6070 ; /*0260*/ ISETP.GE.U32.AND P5, PT, R21, 0x7c00, PT | stall=1
    dq 0x7c0000001a00780c, 0x000fec0003fc6070 ; /*0270*/ ISETP.GE.U32.AND P6, PT, R26, 0x7c000000, PT | stall=6
    dq 0x000000001b137807, 0x000fe20001800000 ; /*0280*/ SEL R19, R27, 0x0, P3 | stall=1
    dq 0x000000001b147807, 0x000fe20002000000 ; /*0290*/ SEL R20, R27, 0x0, P4 | stall=1
    dq 0x000000001b157807, 0x000fe20002800000 ; /*02a0*/ SEL R21, R27, 0x0, P5 | stall=1
    dq 0x000000001b1a7807, 0x000fe80003000000 ; /*02b0*/ SEL R26, R27, 0x0, P6 | stall=4
    dq 0x0000001413137210, 0x000fe20007ffe0ff ; /*02c0*/ IADD3 R19, R19, R20, RZ | stall=1
    dq 0x0000001a151a7210, 0x000fe80007ffe0ff ; /*02d0*/ IADD3 R26, R21, R26, RZ | stall=4
    dq 0x0000001a131a7210, 0x000fe80007ffe0ff ; /*02e0*/ IADD3 R26, R19, R26, RZ | stall=4
    dq 0x000000001b137807, 0x000fe20001000000 ; /*02f0*/ SEL R19, R27, 0x0, P2 | stall=1
    dq 0x0000001a12147212, 0x000fe200078efcff ; /*0300*/ LOP3.LUT R20, R18, R26, RZ, 0xfc, !PT | stall=1
    dq 0x0000000e0100720c, 0x000fe80003f61070 ; /*0310*/ ISETP.LT.U32.AND P3, PT, R1, R14, PT | stall=4
    dq 0x000000130c0c7210, 0x000fe20007ffe0ff ; /*0320*/ IADD3 R12, R12, R19, RZ | stall=1
    dq 0x0000001a0d0d7210, 0x000fe20007ffe0ff ; /*0330*/ IADD3 R13, R13, R26, RZ | stall=1
    dq 0x000000ff1400720c, 0x000fe20003f85070 ; /*0340*/ ISETP.NE.U32.AND P4, PT, R20, RZ, PT | stall=1
    dq 0x0000000e01157207, 0x000fec0001800000 ; /*0350*/ SEL R21, R1, R14, P3 | stall=6
    dq 0x0000000e150e7207, 0x000fe20002000000 ; /*0360*/ SEL R14, R21, R14, P4 | stall=1
    dq 0x0000010001017810, 0x004fe80007ffe0ff ; /*0370*/ IADD3 R1, R1, 0x100, RZ | stall=4 wait=0x4
    dq 0x000000060100720c, 0x000fd80003f21070 ; /*0380*/ ISETP.LT.U32.AND P1, PT, R1, R6, PT | stall=12 yield=1
    dq 0xfffffd6000001947, 0x000fe2000383ffff ; /*0390*/ @P1 BRA 0x100 | stall=1
    dq 0xffffffff00007948, 0x000fec0003800000 ; /*03a0*/ WARPSYNC 0xffffffff | stall=6
    dq 0x0e001f000c107f89, 0x000e2200000e0000 ; /*03b0*/ SHFL.BFLY PT, R16, R12, 0x10, 0x1f | stall=1 wr=0
    dq 0x0e001f000d117f89, 0x000e2200000e0000 ; /*03c0*/ SHFL.BFLY PT, R17, R13, 0x10, 0x1f | stall=1 wr=0
    dq 0x0e001f000e127f89, 0x000e2200000e0000 ; /*03d0*/ SHFL.BFLY PT, R18, R14, 0x10, 0x1f | stall=1 wr=0
    dq 0x0e001f000f137f89, 0x000e2400000e0000 ; /*03e0*/ SHFL.BFLY PT, R19, R15, 0x10, 0x1f | stall=2 wr=0
    dq 0x000000100c0c7210, 0x001fe20007ffe0ff ; /*03f0*/ IADD3 R12, R12, R16, RZ | stall=1 wait=0x1
    dq 0x000000110d0d7210, 0x000fe20007ffe0ff ; /*0400*/ IADD3 R13, R13, R17, RZ | stall=1
    dq 0x0000000e1200720c, 0x000fe20003f41070 ; /*0410*/ ISETP.LT.U32.AND P2, PT, R18, R14, PT | stall=1
    dq 0x000000130f0f7212, 0x000fec00078e3cff ; /*0420*/ LOP3.LUT R15, R15, R19, RZ, 0x3c, !PT | stall=6
    dq 0x0000000e120e7207, 0x000fec0001000000 ; /*0430*/ SEL R14, R18, R14, P2 | stall=6
    dq 0x0d001f000c107f89, 0x000e2200000e0000 ; /*0440*/ SHFL.BFLY PT, R16, R12, 0x8, 0x1f | stall=1 wr=0
    dq 0x0d001f000d117f89, 0x000e2200000e0000 ; /*0450*/ SHFL.BFLY PT, R17, R13, 0x8, 0x1f | stall=1 wr=0
    dq 0x0d001f000e127f89, 0x000e2200000e0000 ; /*0460*/ SHFL.BFLY PT, R18, R14, 0x8, 0x1f | stall=1 wr=0
    dq 0x0d001f000f137f89, 0x000e2400000e0000 ; /*0470*/ SHFL.BFLY PT, R19, R15, 0x8, 0x1f | stall=2 wr=0
    dq 0x000000100c0c7210, 0x001fe20007ffe0ff ; /*0480*/ IADD3 R12, R12, R16, RZ | stall=1 wait=0x1
    dq 0x000000110d0d7210, 0x000fe20007ffe0ff ; /*0490*/ IADD3 R13, R13, R17, RZ | stall=1
    dq 0x0000000e1200720c, 0x000fe20003f41070 ; /*04a0*/ ISETP.LT.U32.AND P2, PT, R18, R14, PT | stall=1
    dq 0x000000130f0f7212, 0x000fec00078e3cff ; /*04b0*/ LOP3.LUT R15, R15, R19, RZ, 0x3c, !PT | stall=6
    dq 0x0000000e120e7207, 0x000fec0001000000 ; /*04c0*/ SEL R14, R18, R14, P2 | stall=6
    dq 0x0c801f000c107f89, 0x000e2200000e0000 ; /*04d0*/ SHFL.BFLY PT, R16, R12, 0x4, 0x1f | stall=1 wr=0
    dq 0x0c801f000d117f89, 0x000e2200000e0000 ; /*04e0*/ SHFL.BFLY PT, R17, R13, 0x4, 0x1f | stall=1 wr=0
    dq 0x0c801f000e127f89, 0x000e2200000e0000 ; /*04f0*/ SHFL.BFLY PT, R18, R14, 0x4, 0x1f | stall=1 wr=0
    dq 0x0c801f000f137f89, 0x000e2400000e0000 ; /*0500*/ SHFL.BFLY PT, R19, R15, 0x4, 0x1f | stall=2 wr=0
    dq 0x000000100c0c7210, 0x001fe20007ffe0ff ; /*0510*/ IADD3 R12, R12, R16, RZ | stall=1 wait=0x1
    dq 0x000000110d0d7210, 0x000fe20007ffe0ff ; /*0520*/ IADD3 R13, R13, R17, RZ | stall=1
    dq 0x0000000e1200720c, 0x000fe20003f41070 ; /*0530*/ ISETP.LT.U32.AND P2, PT, R18, R14, PT | stall=1
    dq 0x000000130f0f7212, 0x000fec00078e3cff ; /*0540*/ LOP3.LUT R15, R15, R19, RZ, 0x3c, !PT | stall=6
    dq 0x0000000e120e7207, 0x000fec0001000000 ; /*0550*/ SEL R14, R18, R14, P2 | stall=6
    dq 0x0c401f000c107f89, 0x000e2200000e0000 ; /*0560*/ SHFL.BFLY PT, R16, R12, 0x2, 0x1f | stall=1 wr=0
    dq 0x0c401f000d117f89, 0x000e2200000e0000 ; /*0570*/ SHFL.BFLY PT, R17, R13, 0x2, 0x1f | stall=1 wr=0
    dq 0x0c401f000e127f89, 0x000e2200000e0000 ; /*0580*/ SHFL.BFLY PT, R18, R14, 0x2, 0x1f | stall=1 wr=0
    dq 0x0c401f000f137f89, 0x000e2400000e0000 ; /*0590*/ SHFL.BFLY PT, R19, R15, 0x2, 0x1f | stall=2 wr=0
    dq 0x000000100c0c7210, 0x001fe20007ffe0ff ; /*05a0*/ IADD3 R12, R12, R16, RZ | stall=1 wait=0x1
    dq 0x000000110d0d7210, 0x000fe20007ffe0ff ; /*05b0*/ IADD3 R13, R13, R17, RZ | stall=1
    dq 0x0000000e1200720c, 0x000fe20003f41070 ; /*05c0*/ ISETP.LT.U32.AND P2, PT, R18, R14, PT | stall=1
    dq 0x000000130f0f7212, 0x000fec00078e3cff ; /*05d0*/ LOP3.LUT R15, R15, R19, RZ, 0x3c, !PT | stall=6
    dq 0x0000000e120e7207, 0x000fec0001000000 ; /*05e0*/ SEL R14, R18, R14, P2 | stall=6
    dq 0x0c201f000c107f89, 0x000e2200000e0000 ; /*05f0*/ SHFL.BFLY PT, R16, R12, 0x1, 0x1f | stall=1 wr=0
    dq 0x0c201f000d117f89, 0x000e2200000e0000 ; /*0600*/ SHFL.BFLY PT, R17, R13, 0x1, 0x1f | stall=1 wr=0
    dq 0x0c201f000e127f89, 0x000e2200000e0000 ; /*0610*/ SHFL.BFLY PT, R18, R14, 0x1, 0x1f | stall=1 wr=0
    dq 0x0c201f000f137f89, 0x000e2400000e0000 ; /*0620*/ SHFL.BFLY PT, R19, R15, 0x1, 0x1f | stall=2 wr=0
    dq 0x000000100c0c7210, 0x001fe20007ffe0ff ; /*0630*/ IADD3 R12, R12, R16, RZ | stall=1 wait=0x1
    dq 0x000000110d0d7210, 0x000fe20007ffe0ff ; /*0640*/ IADD3 R13, R13, R17, RZ | stall=1
    dq 0x0000000e1200720c, 0x000fe20003f41070 ; /*0650*/ ISETP.LT.U32.AND P2, PT, R18, R14, PT | stall=1
    dq 0x000000130f0f7212, 0x000fec00078e3cff ; /*0660*/ LOP3.LUT R15, R15, R19, RZ, 0x3c, !PT | stall=6
    dq 0x0000000e120e7207, 0x000fe20001000000 ; /*0670*/ SEL R14, R18, R14, P2 | stall=1
    dq 0x0000001f00187812, 0x000fe200078ec0ff ; /*0680*/ LOP3.LUT R24, R0, 0x1f, RZ, 0xc0, !PT | stall=1
    dq 0x00000005ff197819, 0x000fe80000011600 ; /*0690*/ SHF.R.U32.HI R25, RZ, 0x5, R0 | stall=4
    dq 0x000000ff1800720c, 0x000fe40003f42070 ; /*06a0*/ ISETP.EQ.U32.AND P2, PT, R24, RZ, PT | stall=2
    dq 0x0000001019197824, 0x000ff400078e00ff ; /*06b0*/ IMAD.U32 R25, R25, 0x10, RZ | stall=10
    dq 0x0000000c19002388, 0x0003e40000000c00 ; /*06c0*/ @P2 STS.128 [R25], R12 | stall=2 rd=1
    dq 0x0000000000007b1d, 0x002fe20000000000 ; /*06d0*/ BAR.SYNC 0x0 | stall=1 wait=0x2
    dq 0x000000ff0000720c, 0x000fd80003f42070 ; /*06e0*/ ISETP.EQ.U32.AND P2, PT, R0, RZ, PT | stall=12 yield=1
    dq 0x000000e00000a947, 0x000fe20003800000 ; /*06f0*/ @!P2 BRA 0x7e0 | stall=1
    dq 0x00000010ff197424, 0x000fec00078e00ff ; /*0700*/ IMAD.MOV.U32 R25, RZ, RZ, 0x10 | stall=6
    dq 0x0000000019107984, 0x0002240000000c00 ; /*0710*/ LDS.128 R16, [R25] | stall=2 wr=0 rd=1
    dq 0x000000100c0c7210, 0x003fe20007ffe0ff ; /*0720*/ IADD3 R12, R12, R16, RZ | stall=1 wait=0x3
    dq 0x000000110d0d7210, 0x000fe20007ffe0ff ; /*0730*/ IADD3 R13, R13, R17, RZ | stall=1
    dq 0x0000000e1200720c, 0x000fe20003f61070 ; /*0740*/ ISETP.LT.U32.AND P3, PT, R18, R14, PT | stall=1
    dq 0x000000130f0f7212, 0x000fe200078e3cff ; /*0750*/ LOP3.LUT R15, R15, R19, RZ, 0x3c, !PT | stall=1
    dq 0x0000001019197810, 0x000fea0007ffe0ff ; /*0760*/ IADD3 R25, R25, 0x10, RZ | stall=5
    dq 0x0000000e120e7207, 0x000fe20001800000 ; /*0770*/ SEL R14, R18, R14, P3 | stall=1
    dq 0x000000801900780c, 0x000fd80003f81070 ; /*0780*/ ISETP.LT.U32.AND P4, PT, R25, 0x80, PT | stall=12 yield=1
    dq 0xffffff7000004947, 0x000fe2000383ffff ; /*0790*/ @P4 BRA 0x710 | stall=1
    dq 0x00005c00ff167624, 0x000fe200078e00ff ; /*07a0*/ IMAD.MOV.U32 R22, RZ, RZ, c[0x0][0x170] | stall=1
    dq 0x00005d00ff177624, 0x000fec00078e00ff ; /*07b0*/ IMAD.MOV.U32 R23, RZ, RZ, c[0x0][0x174] | stall=6
    dq 0x0000000c16007386, 0x0003e40000116d00 ; /*07c0*/ STG.E.128.STRONG.SYS [R22], R12 | stall=2 rd=1
    dq 0x0000000000007992, 0x002fe4000000b000 ; /*07d0*/ MEMBAR.ALL.SYS | stall=2 wait=0x2
    dq 0x000000000000794d, 0x000fde0003800000 ; /*07e0*/ EXIT | stall=15 yield=1
    dq 0xfffffff000007947, 0x000fde000383ffff ; /*07f0*/ BRA 0x7f0 | stall=15 yield=1
ssj_k_cmp_u32_sm70_end:

section .text

; ----------------------------------------------------------------------------
; Internal: ssj_prng_next() -> rax (xorshift64*, clobbers rax, rcx)
; ----------------------------------------------------------------------------
ssj_prng_next:
    mov     rax, [rel g_ssj_rng_state]
    test    rax, rax
    jnz     .spn_nz
    mov     rax, 0x9E3779B97F4A7C15
.spn_nz:
    mov     rcx, rax
    shr     rcx, 12
    xor     rax, rcx
    mov     rcx, rax
    shl     rcx, 25
    xor     rax, rcx
    mov     rcx, rax
    shr     rcx, 27
    xor     rax, rcx
    mov     [rel g_ssj_rng_state], rax
    mov     rcx, 0x2545F4914F6CDD1D
    imul    rax, rcx
    ret

; ----------------------------------------------------------------------------
; Internal: ssj_next_u32_seq(rdi=seq_qword_ptr, rsi=sem_va) -> eax (1..0xFFFFFFF0)
; Keeps monotonic sequence within 32-bit unsigned range for QMD RELEASE0 1W
; and NVC3B5 1W semaphore releases while keeping upper 32 bits of [sem_va] 0.
; ----------------------------------------------------------------------------
ssj_next_u32_seq:
    mov     rax, [rdi]
    inc     rax
    mov     rcx, SSJ_SEQ_WRAP_LIMIT
    cmp     rax, rcx
    jbe     .sns_ok
    mov     qword [rsi], 0
    sfence
    mov     eax, 1
.sns_ok:
    mov     [rdi], rax
    ret

; ----------------------------------------------------------------------------
; Internal: ssj_submit_gpu0_dma(rdi=pb_va, esi=num_dwords) -> void
; Submits async NVC3B5 capture DMA on GPU 0 using dedicated Async NVLink CE
; when initialized (0% SM tax, independent of GR channel), falling back to
; GPU 0's standard COPY channel otherwise.
; ----------------------------------------------------------------------------
ssj_submit_gpu0_dma:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, esi
    sfence
    xor     edi, edi
    call    ace_ctx_ptr
    cmp     dword [rax + ACE_INITIALIZED], 0
    je      .sgd_fallback
    xor     edi, edi
    mov     rsi, rbx
    mov     edx, r12d
    call    ace_submit
    jmp     .sgd_done
.sgd_fallback:
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, rbx
    mov     esi, r12d
    call    gpu_submit_copy
.sgd_done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: ssj_wire_qmd_rel0_1w(rdi=qmd_va, rsi=sem_va, edx=seq32) -> void
; Wires QMDv02_02 RELEASE0 1-word host semaphore release + L1 sysmembar.
; ----------------------------------------------------------------------------
ssj_wire_qmd_rel0_1w:
    or      dword [rdi + 4*4], QMD_DW4_REL0_EN
    mov     dword [rdi + 11*4], QMD_DW11_SYSMEMBAR
    mov     [rdi + QMD_REL0_ADDR_LO_OFF], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_STRUCT_1W
    mov     [rdi + QMD_REL0_ADDR_HI_OFF], eax
    mov     [rdi + QMD_REL0_PAYLOAD_OFF], edx
    ret

; ----------------------------------------------------------------------------
; Internal: ssj_init_cmp_qmd(rdi=qmd_va, rsi=cbuf_va) -> void
; Pre-initializes a Volta QMDv02_02 descriptor for ssj_k_cmp_u32_sm70.
; ----------------------------------------------------------------------------
ssj_init_cmp_qmd:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     rdi, rbx
    mov     rsi, [rel g_ssj_cmp_prog_va]
    mov     edx, SSJ_CMP_PROG_BYTES
    mov     rcx, r12
    mov     r8d, SSJ_CMP_REGS
    mov     r9d, SSJ_CMP_SMEM_BYTES
    call    gpu_fill_qmd_base
    mov     dword [rbx + 12*4], 1
    mov     dword [rbx + 13*4], 1
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], (SSJ_CMP_BLOCK_X << 16) | QMD_VERSION_V02_02
    mov     dword [rbx + 19*4], 0x00010001
    or      dword [rbx + 5*4], (QMD_DW5_INVALIDATE | QMD_DW5_INV_CONST)
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: ssj_reset_verdict(rdi=verdict_va) -> void
; Clears 16-byte verdict buffer to {bad=0, nan=0, first_idx=0xFFFFFFFF, xor=0}.
; ----------------------------------------------------------------------------
ssj_reset_verdict:
    mov     dword [rdi + SSJV_BAD_COUNT], 0
    mov     dword [rdi + SSJV_NAN_COUNT], 0
    mov     dword [rdi + SSJV_FIRST_IDX], 0xFFFFFFFF
    mov     dword [rdi + SSJV_XOR_ACC], 0
    ret

; ----------------------------------------------------------------------------
; ssj_init() -> rax = 0 OK (or disabled no-op), -1 fail-closed error
; Allocates dedicated peer GPU 1 mirror, QMD slab, 4 MiB GPU_ALLOC_PEER stage,
; and 64 KiB dual-mapped low-VA cached sysmem control slab. Zero duplicate
; weights are allocated on GPU 1. Always restores g_active_gpu to rank 0.
; ----------------------------------------------------------------------------
ssj_init:
    cmp     dword [rel g_ssj_ready], 0
    jne     .si_noop
    cmp     dword [rel g_ssj_enabled], 0
    je      .si_noop

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    ; [rsp+0]=golden_bytes, [rsp+8]=cmp_off, [rsp+16]=prog_alloc_bytes

    ; Normalize sampling rate to [1..256] (default 64)
    mov     eax, [rel g_ssj_rate]
    test    eax, eax
    jnz     .si_rate_nz
    mov     eax, SSJ_DEFAULT_RATE
.si_rate_nz:
    cmp     eax, SSJ_MAX_RATE
    jbe     .si_rate_ok
    mov     eax, SSJ_MAX_RATE
.si_rate_ok:
    mov     [rel g_ssj_rate], eax

    ; Verify NVLink peer access is active
    cmp     dword [rel g_peer_enabled], 0
    jne     .si_peer_ok
    lea     rdi, [rel msg_ssj_err_p2p]
    call    sys_write_str
    jmp     .si_fail
.si_peer_ok:

    ; Compute immutable Golden SASS image size + 256B-aligned comparator offset
    lea     rsi, [rel sass_kernels_start]
    lea     rax, [rel sass_kernels_end]
    sub     rax, rsi
    test    rax, rax
    jle     .si_bad_sz
    cmp     rax, PROG_ARENA_BYTES
    ja      .si_bad_sz
    mov     [rsp + 0], rax
    mov     [rel g_ssj_golden_bytes], rax

    lea     rcx, [rax + 255]
    and     rcx, ~255
    mov     [rsp + 8], rcx                          ; cmp_off (256 B aligned)
    lea     rdx, [rcx + SSJ_CMP_PROG_BYTES + 0xFFFF]
    and     rdx, ~0xFFFF                            ; round up to 64 KiB
    mov     [rsp + 16], rdx

    ; Allocate all judge resources on peer GPU (rank 1)
    mov     edi, 1
    call    gpu_set_active

    ; 1. g_ssj_prog_va: immutable Golden SASS mirror + ssj_k_cmp_u32_sm70
    mov     rdi, [rsp + 16]
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_ssj_prog_va], rax
    mov     [rel g_ssj_prog_hmem], edx
    mov     rcx, [rsp + 16]
    mov     [rel g_ssj_prog_bytes], rcx
    mov     r12, rax

    ; Copy immutable Golden SASS from .rodata
    mov     rdi, r12
    lea     rsi, [rel sass_kernels_start]
    mov     rcx, [rsp + 0]
    rep     movsb

    ; Append 1-CTA SM70 bitwise comparator kernel at 256B-aligned offset
    mov     r13, r12
    add     r13, [rsp + 8]
    mov     rdi, r13
    lea     rsi, [rel ssj_k_cmp_u32_sm70]
    mov     ecx, (SSJ_CMP_PROG_BYTES >> 3)
    rep     movsq
    mov     rcx, SSJ_VA49_MASK
    and     r13, rcx
    mov     [rel g_ssj_cmp_prog_va], r13

    mfence
    mov     eax, [r12]                              ; drain BAR1 WC writes
    mov     eax, [r13]
    lfence

    ; 2. g_ssj_qmd_va: 64 KiB low-VA BAR1 WC QMDv02_02 + cbuf0 slab
    mov     rdi, SSJ_QMD_SLAB_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_ssj_qmd_va], rax
    mov     [rel g_ssj_qmd_hmem], edx
    mov     r14, rax
    lea     rcx, [rax + SSJ_QMD_ABBA_BASE_OFF]
    mov     [rel g_ssj_abba_qmd_va], rcx

    mov     rdi, r14
    xor     eax, eax
    mov     ecx, (SSJ_QMD_SLAB_BYTES >> 3)
    rep     stosq

    ; 3. g_ssj_stage_va: 4 MiB GPU_ALLOC_PEER staging buffer (identical VA on GPU 0 & GPU 1)
    mov     rdi, SSJ_STAGE_TOTAL_BYTES
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_ssj_stage_va], rax
    mov     [rel g_ssj_stage_hmem], edx

    ; 4. g_ssj_ctrl_va: 64 KiB low-VA cached sysmem slab (dual-mapped via UVM when g_peer_enabled=1)
    mov     rdi, SSJ_CTRL_SLAB_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_ssj_ctrl_va], rax
    mov     [rel g_ssj_ctrl_hmem], edx
    mov     r15, rax

    mov     rdi, r15
    xor     eax, eax
    mov     ecx, (SSJ_CTRL_SLAB_BYTES >> 3)
    rep     stosq

    lea     rdi, [r15 + SSJ_CTRL_VERDICT_OFF]
    mov     [rel g_ssj_verdict_va], rdi
    call    ssj_reset_verdict
    lea     rdi, [r15 + SSJ_CTRL_SYNC_VERDICT_OFF]
    call    ssj_reset_verdict
    lea     rax, [r15 + SSJ_CTRL_TS_A_OFF]
    mov     [rel g_ssj_ts_a_va], rax
    lea     rax, [r15 + SSJ_CTRL_TS_B_OFF]
    mov     [rel g_ssj_ts_b_va], rax
    sfence

    ; Reset ban-list, telemetry counters, and sampler state
    call    ssj_ban_clear
    mov     dword [rel g_ssj_fault_flag], 0
    mov     dword [rel g_ssj_pending], 0
    mov     dword [rel g_ssj_pend_step], 0
    mov     dword [rel g_ssj_pend_kid], 0
    mov     dword [rel g_ssj_force_next], 0
    mov     dword [rel g_ssj_last_fault_step], 0
    mov     dword [rel g_ssj_last_fault_kid], 0
    mov     dword [rel g_ssj_last_bad_cnt], 0
    mov     dword [rel g_ssj_last_nan_cnt], 0
    mov     dword [rel g_ssj_last_first_idx], 0xFFFFFFFF
    mov     dword [rel g_ssj_last_xor_acc], 0
    mov     dword [rel g_ssj_win_id], 0xFFFFFFFF
    mov     dword [rel g_ssj_win_phase], 0
    mov     qword [rel g_ssj_checks_run], 0
    mov     qword [rel g_ssj_faults_caught], 0
    mov     qword [rel g_ssj_gpu1_seq], 0
    mov     qword [rel g_ssj_gpu1_sync_seq], 0
    mov     qword [rel g_ssj_gpu0_dma_seq], 0

    call    sys_clock_ns
    mov     rcx, 0x9E3779B97F4A7C15
    xor     rax, rcx
    jnz     .si_rng_ok
    mov     rax, rcx
.si_rng_ok:
    mov     [rel g_ssj_rng_state], rax

    ; Pre-initialize async and sync comparator QMDv02_02 descriptors on GPU 1
    lea     rdi, [r14 + SSJ_QMD_CMP_OFF]
    lea     rsi, [r14 + SSJ_QMD_CMP_OFF + QSLOT_CBUF_OFF]
    call    ssj_init_cmp_qmd
    lea     rdi, [r14 + SSJ_QMD_SYNC_CMP_OFF]
    lea     rsi, [r14 + SSJ_QMD_SYNC_CMP_OFF + QSLOT_CBUF_OFF]
    call    ssj_init_cmp_qmd
    mfence
    mov     eax, [r14 + SSJ_QMD_SYNC_CMP_OFF + SSJ_QMD_PROG_ADDR_OFF]
    lfence

    ; Zero the 4 KiB split-K counter slice in g_ssj_stage_va via one-shot GPU 1 DMA
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_ssj_stage_va]
    add     rdi, SSJ_STAGE_SK_CTR_OFF
    lea     rsi, [r15 + SSJ_CTRL_ZERO_4K_OFF]
    mov     edx, 0x1000
    call    gpu_dma_copy
    test    rax, rax
    js      .si_init_err

    ; Enable GV100 >48 KiB SMEM/CTA opt-in + flush GPU 1 shader/SKED caches once
    lea     rdi, [rel g_ssj_gpu1_sync_seq]
    lea     rsi, [r15 + SSJ_CTRL_SYNC_SEM_OFF]
    call    ssj_next_u32_seq
    mov     r10d, eax                               ; seq (zero-extended)
    lea     r8, [r15 + SSJ_CTRL_PB_GPU1_SYNC_OFF]
    lea     r9, [r15 + SSJ_CTRL_SYNC_SEM_OFF]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, SSJ_NVC3C0_SMEM_OPTIN_MTHD, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 1
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     [r8 + rcx*4], r10d
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVC36F_SEM_EXEC_REL64
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_NON_STALL_INTR, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    sfence

    mov     rdi, r8
    mov     esi, ecx
    call    gpu_submit_compute
    lea     rdi, [r15 + SSJ_CTRL_SYNC_SEM_OFF]
    mov     rsi, [rel g_ssj_gpu1_sync_seq]
    call    gpu_wait_u64
    test    rax, rax
    js      .si_init_err

    ; Always restore active GPU context back to rank 0
    xor     edi, edi
    call    gpu_set_active
    mov     dword [rel g_ssj_ready], 1

    lea     rdi, [rel msg_ssj_ok1]
    call    sys_write_str
    mov     edi, [rel g_ssj_rate]
    call    sys_print_u64
    lea     rdi, [rel msg_ssj_ok2]
    call    sys_write_str

    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.si_bad_sz:
    lea     rdi, [rel msg_ssj_err_sz]
    call    sys_write_str
    jmp     .si_fail
.si_alc_err:
    lea     rdi, [rel msg_ssj_err_alc]
    call    sys_write_str
    jmp     .si_fail
.si_init_err:
    lea     rdi, [rel msg_ssj_err_init]
    call    sys_write_str
.si_fail:
    mov     dword [rel g_ssj_ready], 0
    xor     edi, edi
    call    gpu_set_active
    mov     rax, -1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.si_noop:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; ssj_ban_clear() -> void
; Resets the 256-entry SHA-256 candidate ban ring.
; ----------------------------------------------------------------------------
ssj_ban_clear:
    mov     dword [rel g_ssj_ban_count], 0
    mov     dword [rel g_ssj_ban_head], 0
    lea     rdi, [rel g_ssj_ban_hashes]
    xor     eax, eax
    mov     ecx, (SSJ_BAN_RING_BYTES >> 3)
    rep     stosq
    ret

; ----------------------------------------------------------------------------
; ssj_ban_contains(rdi=sha32_ptr) -> eax (1=banned, 0=clean)
; ----------------------------------------------------------------------------
ssj_ban_contains:
    test    rdi, rdi
    jz      .sbc_no
    mov     ecx, [rel g_ssj_ban_count]
    test    ecx, ecx
    jz      .sbc_no
    cmp     ecx, SSJ_BAN_CAP
    jbe     .sbc_cnt_ok
    mov     ecx, SSJ_BAN_CAP
.sbc_cnt_ok:
    mov     r8, [rdi + 0]
    mov     r9, [rdi + 8]
    mov     r10, [rdi + 16]
    mov     r11, [rdi + 24]
    lea     rsi, [rel g_ssj_ban_hashes]
.sbc_lp:
    cmp     [rsi + 0], r8
    jne     .sbc_nxt
    cmp     [rsi + 8], r9
    jne     .sbc_nxt
    cmp     [rsi + 16], r10
    jne     .sbc_nxt
    cmp     [rsi + 24], r11
    je      .sbc_yes
.sbc_nxt:
    add     rsi, SSJ_SHA256_BYTES
    dec     ecx
    jnz     .sbc_lp
.sbc_no:
    xor     eax, eax
    ret
.sbc_yes:
    mov     eax, 1
    ret

; ----------------------------------------------------------------------------
; ssj_ban_add(rdi=sha32_ptr) -> eax (1=inserted, 0=already present or null)
; Inserts a 32-byte vis_sha256 candidate digest into the 256-entry FIFO ring,
; deduplicating against existing entries.
; ----------------------------------------------------------------------------
ssj_ban_add:
    test    rdi, rdi
    jz      .sba_skip
    push    rbx
    mov     rbx, rdi
    call    ssj_ban_contains
    test    eax, eax
    jnz     .sba_dup
    mov     eax, [rel g_ssj_ban_head]
    and     eax, SSJ_BAN_MASK
    mov     ecx, eax
    shl     rcx, 5                                  ; * 32 B
    lea     rdx, [rel g_ssj_ban_hashes]
    add     rdx, rcx
    mov     r8, [rbx + 0]
    mov     r9, [rbx + 8]
    mov     r10, [rbx + 16]
    mov     r11, [rbx + 24]
    mov     [rdx + 0], r8
    mov     [rdx + 8], r9
    mov     [rdx + 16], r10
    mov     [rdx + 24], r11
    inc     eax
    and     eax, SSJ_BAN_MASK
    mov     [rel g_ssj_ban_head], eax
    mov     ecx, [rel g_ssj_ban_count]
    cmp     ecx, SSJ_BAN_CAP
    jae     .sba_ok
    inc     ecx
    mov     [rel g_ssj_ban_count], ecx
.sba_ok:
    mov     eax, 1
    pop     rbx
    ret
.sba_dup:
    xor     eax, eax
    pop     rbx
    ret
.sba_skip:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; ssj_mark_hot_swap() -> void
; Marks a fresh QMD hot-swap so ssj_should_sample forces verification on the
; immediately following decode step (1..2 step window).
; ----------------------------------------------------------------------------
ssj_mark_hot_swap:
    cmp     dword [rel g_ssj_force_next], 1
    jae     .smhs_done
    mov     dword [rel g_ssj_force_next], 1
.smhs_done:
    ret

; ----------------------------------------------------------------------------
; ssj_should_sample(edi=step) -> eax (1=sample now, 0=skip)
; Randomized-phase 1/K sampler: picks one fresh uniform phase in [0..K-1] per
; K-step window (step / K) so periodic bugs cannot dodge verification. Honors
; g_ssj_force_next immediately after a hot-swap.
; ----------------------------------------------------------------------------
ssj_should_sample:
    cmp     dword [rel g_ssj_ready], 0
    je      .sss_no
    cmp     dword [rel g_ssj_pending], 0
    jne     .sss_no

    ; Immediate post-swap verification trigger
    mov     eax, [rel g_ssj_force_next]
    test    eax, eax
    jz      .sss_window
    dec     eax
    mov     [rel g_ssj_force_next], eax
    mov     eax, 1
    ret

.sss_window:
    mov     ecx, [rel g_ssj_rate]
    test    ecx, ecx
    jnz     .sss_k_nz
    mov     ecx, SSJ_DEFAULT_RATE
.sss_k_nz:
    cmp     ecx, SSJ_MAX_RATE
    jbe     .sss_k_ok
    mov     ecx, SSJ_MAX_RATE
.sss_k_ok:
    cmp     ecx, 1
    je      .sss_yes

    ; eax = window_id = step / K, edx = rem = step % K
    mov     eax, edi
    xor     edx, edx
    div     ecx
    mov     r8d, edx                                ; r8d = rem
    mov     r9d, ecx                                ; r9d = K
    cmp     eax, [rel g_ssj_win_id]
    je      .sss_chk_phase
    mov     [rel g_ssj_win_id], eax
    call    ssj_prng_next                           ; rax = random u64
    xor     edx, edx
    mov     ecx, r9d
    div     rcx                                     ; rdx = phase in [0..K-1]
    mov     [rel g_ssj_win_phase], edx
.sss_chk_phase:
    cmp     r8d, [rel g_ssj_win_phase]
    je      .sss_yes
.sss_no:
    xor     eax, eax
    ret
.sss_yes:
    mov     eax, 1
    ret

; ----------------------------------------------------------------------------
; ssj_submit_compare_async(rdi=y_cand_gpu0_va, rsi=y_gold_gpu1_va, edx=n_u32,
;                          ecx=is_fp16, r8d=step, r9d=kid) -> eax (0 OK, -1 err)
; Copies y_cand from GPU 0 to GPU 1 staging via async NVC3B5 NON_PIPELINED
; FLUSH_SYS DMA (0% SM tax on GPU 0), then launches ssj_k_cmp_u32_sm70 on
; GPU 1 chained behind the cross-GPU hardware semaphore sem_gpu0_dma.
; ----------------------------------------------------------------------------
ssj_submit_compare_async:
    cmp     dword [rel g_ssj_ready], 0
    je      .sca_err0
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sca_err0
    cmp     dword [rel g_ssj_pending], 0
    jne     .sca_err0
    cmp     edx, SSJ_MAX_CMP_U32
    ja      .sca_err0
    test    edx, edx
    jz      .sca_args_ok
    test    rdi, rdi
    jz      .sca_err0
    test    rsi, rsi
    jz      .sca_err0
.sca_args_ok:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    ; [rsp+0]=y_cand_gpu0_va, [rsp+8]=y_gold_gpu1_va, [rsp+16]=n_u32, [rsp+20]=is_fp16
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    and     ecx, 1
    mov     [rsp + 20], ecx
    mov     [rel g_ssj_pend_step], r8d
    mov     [rel g_ssj_pend_kid], r9d

    mov     r12, [rel g_ssj_ctrl_va]
    mov     r13, [rel g_ssj_stage_va]
    mov     r14, [rel g_ssj_qmd_va]

    ; Reset async verdict before launch
    lea     rdi, [r12 + SSJ_CTRL_VERDICT_OFF]
    call    ssj_reset_verdict
    sfence

    ; Build GPU 0 async NVC3B5 capture pushbuffer (strict NON_PIPELINED + FLUSH_SYS)
    lea     rdi, [rel g_ssj_gpu0_dma_seq]
    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU0_DMA_OFF]
    call    ssj_next_u32_seq
    mov     ebp, eax                                ; ebp = dma_seq32

    lea     r15, [r12 + SSJ_CTRL_PB_GPU0_DMA_OFF]
    mov     rbx, r15
    mov     ecx, [rsp + 16]
    test    ecx, ecx
    jz      .sca_dma_flush
    shl     ecx, 2                                  ; bytes = n_u32 * 4
    mov     rdi, rbx
    mov     rsi, [rsp + 0]                          ; src = GPU 0 y_cand
    lea     rdx, [r13 + SSJ_STAGE_YCAND_OFF]        ; dst = GPU 1 peer stage y_cand
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax
.sca_dma_flush:
    mov     rdi, rbx
    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU0_DMA_OFF]
    mov     edx, ebp
    call    ace_pb_emit_flush_rel_overwrite
    mov     rbx, rax

    ; Populate GPU 1 async comparator QMD + cbuf0
    lea     rdi, [rel g_ssj_gpu1_seq]
    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU1_OFF]
    call    ssj_next_u32_seq
    mov     r10d, eax                               ; r10d = gpu1_seq32

    lea     rdi, [r14 + SSJ_QMD_CMP_OFF]
    lea     rsi, [rdi + QSLOT_CBUF_OFF]
    lea     rax, [r13 + SSJ_STAGE_YCAND_OFF]
    mov     [rsi + 0x160], rax                      ; ptr_a = staged y_cand
    mov     rax, [rsp + 8]
    mov     [rsi + 0x168], rax                      ; ptr_b = y_gold_gpu1_va
    lea     rax, [r12 + SSJ_CTRL_VERDICT_OFF]
    mov     [rsi + 0x170], rax                      ; out_verdict (16B aligned sysmem)
    mov     eax, [rsp + 16]
    mov     [rsi + 0x178], eax                      ; n_u32
    mov     eax, [rsp + 20]
    mov     [rsi + 0x17c], eax                      ; is_fp16

    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU1_OFF]
    mov     edx, r10d
    call    ssj_wire_qmd_rel0_1w
    mfence
    mov     eax, [r14 + SSJ_QMD_CMP_OFF + QMD_REL0_PAYLOAD_OFF] ; BAR1 WC readback
    lfence

    ; Build GPU 1 compute pushbuffer: acquire sem_gpu0_dma -> inv caches -> launch cmp_qmd
    lea     rdi, [r12 + SSJ_CTRL_PB_GPU1_OFF]
    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU0_DMA_OFF]
    mov     edx, ebp
    call    ace_pb_emit_acq_exec                    ; rax = pb + 24
    mov     dword [rax + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [rax + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [rax + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [rax + 12], 0
    mov     dword [rax + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    lea     rcx, [r14 + SSJ_QMD_CMP_OFF]
    shr     rcx, 8
    mov     [rax + 20], ecx
    mov     dword [rax + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [rax + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    lea     rax, [rax + 32]
    lea     r8, [r12 + SSJ_CTRL_PB_GPU1_OFF]
    sub     rax, r8
    shr     rax, 2
    mov     ebp, eax                                ; ebp = gpu1 pb dword count
    sfence

    ; Submit GPU 0 capture DMA first, then GPU 1 compute (non-blocking)
    sub     rbx, r15
    shr     rbx, 2
    mov     rdi, r15
    mov     esi, ebx
    call    ssj_submit_gpu0_dma

    lea     rdi, [r12 + SSJ_CTRL_PB_GPU1_OFF]
    mov     esi, ebp
    call    sse_gpu1_submit_compute

    mov     dword [rel g_ssj_pending], 1
    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sca_err0:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; ssj_submit_shadow_qmd(rdi=gpu0_qmd_ptr, esi=kid, edx=step, rcx=x_gpu0_va,
;                       r8d=x_bytes, r9=y_cand_gpu0_va, [rsp+8]=y_bytes)
;   -> eax = 0 submitted, -2 unsupported stateful kid (GDN_B8), -1 error
;
; Zero-copy shadow replay on GPU 1:
;   - Snapshots GPU 0 QMD (256 B) + cbuf0 (768 B) into GPU 1 QMD slot 0.
;   - Captures x, y_cand, and 256 B state over NVLink via GPU 0 async NVC3B5
;     NON_PIPELINED + FLUSH_SYS DMA (0% SM tax on GPU 0).
;   - Patches shadow QMD PROGRAM_ADDRESS to GPU 1's immutable Golden mirror
;     (g_ssj_prog_va + off) and output pointer to stage.y_gold while KEEPING
;     weight pointers referencing GPU 0's immutable GPU_ALLOC_PEER VA directly
;     (0 MiB weight duplication on GPU 1).
;   - Chains ssj_k_cmp_u32_sm70 via Volta hardware DEPENDENT_QMD (DW15).
; ----------------------------------------------------------------------------
ssj_submit_shadow_qmd:
    mov     r10d, [rsp + 8]                         ; y_bytes (read BEFORE any push!)
    cmp     dword [rel g_ssj_ready], 0
    je      .ssq_err0
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .ssq_err0
    cmp     dword [rel g_ssj_pending], 0
    jne     .ssq_err0
    test    rdi, rdi
    jz      .ssq_err0
    cmp     esi, SSW_MAX_KERNELS
    jae     .ssq_err0
    ; Fail closed on stateful GDN recurrent kernel (mutates live conv/ssm in place!)
    cmp     esi, SSW_KID_GDN_B8
    je      .ssq_unsup
    cmp     r8d, SSJ_STAGE_SLICE_BYTES
    ja      .ssq_err0
    test    r8d, r8d
    jz      .ssq_x_ok
    test    rcx, rcx
    jz      .ssq_err0
.ssq_x_ok:
    test    r10d, r10d
    jz      .ssq_err0
    cmp     r10d, SSJ_STAGE_SLICE_BYTES
    ja      .ssq_err0
    test    r10d, 3
    jnz     .ssq_err0
    test    r9, r9
    jz      .ssq_err0

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; [rsp+0]  = gpu0_qmd_ptr
    ; [rsp+8]  = x_gpu0_va
    ; [rsp+16] = y_cand_gpu0_va
    ; [rsp+24] = src_cbuf_va
    ; [rsp+32] = src_state_va
    ; [rsp+40] = kid (u32)
    ; [rsp+44] = x_bytes (u32)
    ; [rsp+48] = y_bytes (u32)
    ; [rsp+52] = is_fp16 (u32)
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rcx
    mov     [rsp + 16], r9
    mov     [rsp + 40], esi
    mov     [rsp + 44], r8d
    mov     [rsp + 48], r10d
    mov     [rel g_ssj_pend_step], edx
    mov     [rel g_ssj_pend_kid], esi

    ; Resolve immutable Golden offset for kid (independent of live Bank A/B swap)
    cmp     dword [rel g_ssw_ready], 0
    je      .ssq_off_from_qmd
    xor     edi, edi
    mov     esi, [rsp + 40]
    call    ssw_get_kernel
    test    rax, rax
    jz      .ssq_err
    mov     rax, [rax + SSWK_HOST_PTR]
    lea     rcx, [rel sass_kernels_start]
    sub     rax, rcx
    jmp     .ssq_off_chk
.ssq_off_from_qmd:
    mov     rdi, [rsp + 0]
    mov     rax, [rdi + SSJ_QMD_PROG_ADDR_OFF]
    mov     rcx, SSJ_VA49_MASK
    and     rax, rcx
    lea     rdx, [rel g_dev]
    sub     rax, [rdx + G_PROG_VA]
.ssq_off_chk:
    cmp     rax, [rel g_ssj_golden_bytes]
    jae     .ssq_err
    add     rax, [rel g_ssj_prog_va]
    mov     rcx, SSJ_VA49_MASK
    and     rax, rcx
    mov     r11, rax                                ; r11 = GPU 1 immutable Golden VA

    ; Extract source cbuf0 VA from GPU 0 QMD dw32..dw33
    mov     rbx, [rsp + 0]
    mov     eax, [rbx + 32*4]                       ; low 32 bits (zero-extended)
    mov     edx, [rbx + 33*4]
    and     edx, 0x1ffff                            ; high 17 bits (49-bit VA)
    shl     rdx, 32
    or      rax, rdx
    test    rax, rax
    jz      .ssq_err
    mov     [rsp + 24], rax                         ; src_cbuf_va
    mov     rcx, [rax + 0x178]
    mov     [rsp + 32], rcx                         ; src_state_va (may be 0)

    ; Determine output format (is_fp16): SwiGLU always FP16; else cbuf0[0x18c] != 0
    mov     edx, [rsp + 40]                         ; kid
    mov     ecx, 1
    cmp     edx, SSW_KID_I3_SWIGLU
    je      .ssq_fmt_ok
    cmp     edx, SSW_KID_VFP6_SWIGLU
    je      .ssq_fmt_ok
    cmp     edx, SSW_KID_GEMM_I3_SWI
    je      .ssq_fmt_ok
    xor     ecx, ecx
    cmp     dword [rax + 0x18c], 0
    setne   cl
.ssq_fmt_ok:
    mov     [rsp + 52], ecx

    mov     r12, [rel g_ssj_ctrl_va]
    mov     r13, [rel g_ssj_stage_va]
    mov     r14, [rel g_ssj_qmd_va]

    ; Snapshot 256 B QMD + 768 B cbuf0 into GPU 1 slot 0 (SSJ_QMD_SHADOW_OFF)
    lea     rdi, [r14 + SSJ_QMD_SHADOW_OFF]
    mov     rsi, [rsp + 0]
    mov     ecx, (QMD_SIZE >> 3)                    ; 32 qwords = 256 B
    rep     movsq

    lea     rdi, [r14 + SSJ_QMD_SHADOW_OFF + QSLOT_CBUF_OFF]
    mov     rsi, [rsp + 24]
    mov     ecx, 96                                 ; 96 qwords = 768 B
    rep     movsq

    ; Patch shadow QMD control/cache/address fields (preserve weight VAs in cbuf0!)
    lea     rbx, [r14 + SSJ_QMD_SHADOW_OFF]
    lea     rbp, [rbx + QSLOT_CBUF_OFF]

    and     dword [rbx + 4*4], SSJ_QMD_CLEAR_FLAGS_MASK
    mov     dword [rbx + QMD_DEP0_PTR_OFF], 0
    mov     dword [rbx + QMD_REL0_ADDR_LO_OFF], 0
    mov     dword [rbx + QMD_REL0_ADDR_HI_OFF], 0
    mov     dword [rbx + QMD_REL0_PAYLOAD_OFF], 0
    mov     dword [rbx + QMD_REL1_ADDR_LO_OFF], 0
    mov     dword [rbx + QMD_REL1_ADDR_HI_OFF], 0
    mov     dword [rbx + QMD_REL1_PAYLOAD_OFF], 0
    or      dword [rbx + 5*4], (QMD_DW5_INVALIDATE | QMD_DW5_INV_CONST)
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR

    ; Redirect shadow QMD cbuf0 pointer (dw32..dw33), preserving size_sh4 bits [31:19]
    mov     [rbx + 32*4], ebp
    mov     eax, [rbx + 33*4]
    and     eax, 0xFFF80000
    mov     rcx, rbp
    shr     rcx, 32
    and     ecx, 0x1ffff
    or      eax, ecx
    or      eax, QMD_DW33_CBUF0_INV
    mov     [rbx + 33*4], eax

    ; Point PROGRAM_ADDRESS (dw48..dw49) to GPU 1's immutable Golden SASS mirror
    mov     [rbx + SSJ_QMD_PROG_ADDR_OFF], r11

    ; Patch shadow cbuf0 activation/output pointers; keep weight VAs untouched!
    lea     rax, [r13 + SSJ_STAGE_YGOLD_OFF]
    mov     [rbp + 0x160], rax                      ; Y0_va -> stage.y_gold
    cmp     dword [rsp + 44], 0
    je      .ssq_no_x_patch
    lea     rax, [r13 + SSJ_STAGE_X_OFF]
    mov     [rbp + 0x170], rax                      ; X_va  -> stage.x_in
.ssq_no_x_patch:
    cmp     qword [rsp + 32], 0
    je      .ssq_no_st_patch
    lea     rax, [r13 + SSJ_STAGE_AUX_OFF]
    mov     [rbp + 0x178], rax                      ; state_va -> stage.aux
.ssq_no_st_patch:

    ; Redirect secondary outputs / scratch pointers so GPU 1 never touches GPU 0 ACT
    mov     eax, [rsp + 40]                         ; kid
    cmp     eax, SSW_KID_I3_BM32
    je      .ssq_patch_multi
    cmp     eax, SSW_KID_VFP6_BM32
    je      .ssq_patch_multi
    cmp     eax, SSW_KID_GEMM_I3
    jae     .ssq_patch_gemm
    jmp     .ssq_cbuf_done

.ssq_patch_multi:
    cmp     qword [rbp + 0x1a8], 0
    je      .ssq_pm_y2
    lea     rax, [r13 + SSJ_STAGE_Y1_AUX_OFF]
    mov     [rbp + 0x1a8], rax                      ; Y1_va -> aux (W1_va at +0x1a0 kept!)
.ssq_pm_y2:
    cmp     qword [rbp + 0x1c0], 0
    je      .ssq_cbuf_done
    lea     rax, [r13 + SSJ_STAGE_Y2_AUX_OFF]
    mov     [rbp + 0x1c0], rax                      ; Y2_va -> aux (W2_va at +0x1b8 kept!)
    jmp     .ssq_cbuf_done

.ssq_patch_gemm:
    lea     rcx, [r13 + SSJ_STAGE_Y1_AUX_OFF]
    mov     [rbp + 0x198], rcx                      ; sk_part_va -> aux
    lea     rcx, [r13 + SSJ_STAGE_Y2_AUX_OFF]
    mov     [rbp + 0x1a0], rcx                      ; sk_head_va -> aux
    lea     rcx, [r13 + SSJ_STAGE_SK_CTR_OFF]
    mov     [rbp + 0x1a8], rcx                      ; sk_ctr_va  -> zeroed aux
    cmp     eax, SSW_KID_GEMM_I3_SWI
    jne     .ssq_pg_y1
    mov     qword [rbp + 0x1c0], 0                  ; dual-GEMM ag_flag_va = 0 (no SP-TP wait)
    jmp     .ssq_cbuf_done
.ssq_pg_y1:
    cmp     qword [rbp + 0x1c0], 0
    je      .ssq_cbuf_done
    lea     rcx, [r13 + SSJ_STAGE_Y1_AUX_OFF]
    mov     [rbp + 0x1c0], rcx                      ; Y1_va -> aux
.ssq_cbuf_done:

    ; Reset async verdict buffer before launch
    lea     rdi, [r12 + SSJ_CTRL_VERDICT_OFF]
    call    ssj_reset_verdict
    sfence

    ; Configure chained comparator QMD (slot 1) to compare stage.y_cand vs stage.y_gold
    lea     rdi, [rel g_ssj_gpu1_seq]
    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU1_OFF]
    call    ssj_next_u32_seq
    mov     edx, eax                                ; gpu1_seq32

    lea     rdi, [r14 + SSJ_QMD_CMP_OFF]
    lea     rsi, [rdi + QSLOT_CBUF_OFF]
    lea     rax, [r13 + SSJ_STAGE_YCAND_OFF]
    mov     [rsi + 0x160], rax                      ; ptr_a = stage.y_cand
    lea     rax, [r13 + SSJ_STAGE_YGOLD_OFF]
    mov     [rsi + 0x168], rax                      ; ptr_b = stage.y_gold
    lea     rax, [r12 + SSJ_CTRL_VERDICT_OFF]
    mov     [rsi + 0x170], rax                      ; out_verdict
    mov     eax, [rsp + 48]
    shr     eax, 2                                  ; n_u32 = y_bytes / 4
    mov     [rsi + 0x178], eax
    mov     eax, [rsp + 52]
    mov     [rsi + 0x17c], eax                      ; is_fp16

    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU1_OFF]
    call    ssj_wire_qmd_rel0_1w

    ; Hardware-chain shadow_golden_qmd -> cmp_qmd via Volta DEPENDENT_QMD (DW15)
    lea     rax, [r14 + SSJ_QMD_CMP_OFF]
    shr     rax, 8
    mov     [rbx + QMD_DEP0_PTR_OFF], eax
    or      dword [rbx + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK

    ; Drain BAR1 WC writes for both shadow QMD and comparator QMD
    mfence
    mov     eax, [rbx + SSJ_QMD_PROG_ADDR_OFF]
    mov     eax, [r14 + SSJ_QMD_CMP_OFF + QMD_REL0_PAYLOAD_OFF]
    lfence

    ; Build batched GPU 0 async NVC3B5 capture DMA (x, y_cand, state)
    lea     rdi, [rel g_ssj_gpu0_dma_seq]
    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU0_DMA_OFF]
    call    ssj_next_u32_seq
    mov     ebp, eax                                ; ebp = dma_seq32

    lea     r15, [r12 + SSJ_CTRL_PB_GPU0_DMA_OFF]
    mov     rbx, r15

    mov     ecx, [rsp + 44]                         ; x_bytes
    test    ecx, ecx
    jz      .ssq_dma_y
    mov     rdi, rbx
    mov     rsi, [rsp + 8]                          ; x_gpu0_va
    lea     rdx, [r13 + SSJ_STAGE_X_OFF]
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax
.ssq_dma_y:
    mov     rdi, rbx
    mov     rsi, [rsp + 16]                         ; y_cand_gpu0_va
    lea     rdx, [r13 + SSJ_STAGE_YCAND_OFF]
    mov     ecx, [rsp + 48]                         ; y_bytes
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    mov     rsi, [rsp + 32]                         ; src_state_va
    test    rsi, rsi
    jz      .ssq_dma_flush
    mov     rdi, rbx
    lea     rdx, [r13 + SSJ_STAGE_AUX_OFF]
    mov     ecx, SSJ_STAGE_STATE_BYTES
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax
.ssq_dma_flush:
    mov     rdi, rbx
    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU0_DMA_OFF]
    mov     edx, ebp
    call    ace_pb_emit_flush_rel_overwrite
    mov     rbx, rax

    ; Build GPU 1 compute pushbuffer: acq sem_gpu0_dma -> inv caches -> launch shadow QMD
    lea     rdi, [r12 + SSJ_CTRL_PB_GPU1_OFF]
    lea     rsi, [r12 + SSJ_CTRL_SEM_GPU0_DMA_OFF]
    mov     edx, ebp
    call    ace_pb_emit_acq_exec
    mov     dword [rax + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [rax + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [rax + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [rax + 12], 0
    mov     dword [rax + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    lea     rcx, [r14 + SSJ_QMD_SHADOW_OFF]
    shr     rcx, 8
    mov     [rax + 20], ecx
    mov     dword [rax + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [rax + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    lea     rax, [rax + 32]
    lea     r8, [r12 + SSJ_CTRL_PB_GPU1_OFF]
    sub     rax, r8
    shr     rax, 2
    mov     ebp, eax
    sfence

    ; Submit GPU 0 capture DMA first, then GPU 1 shadow+cmp chain asynchronously
    sub     rbx, r15
    shr     rbx, 2
    mov     rdi, r15
    mov     esi, ebx
    call    ssj_submit_gpu0_dma

    lea     rdi, [r12 + SSJ_CTRL_PB_GPU1_OFF]
    mov     esi, ebp
    call    sse_gpu1_submit_compute

    mov     dword [rel g_ssj_pending], 1
    xor     eax, eax
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ssq_err:
    mov     eax, -1
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ssq_unsup:
    mov     eax, -2
    ret
.ssq_err0:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; ssj_poll_verdict() -> eax (0=idle/pending, 1=PASS, -1=FAULT detected)
; Non-blocking poll of GPU 1's async shadow comparator completion semaphore.
; On FAULT, records diagnostics and atomically sets g_ssj_fault_flag = 1.
; ----------------------------------------------------------------------------
ssj_poll_verdict:
    cmp     dword [rel g_ssj_pending], 0
    je      .spv_idle
    mov     rdx, [rel g_ssj_ctrl_va]
    test    rdx, rdx
    jz      .spv_idle
    lfence
    mov     rax, [rdx + SSJ_CTRL_SEM_GPU1_OFF]
    cmp     rax, [rel g_ssj_gpu1_seq]
    jb      .spv_idle

    ; Completed: consume verdict with load barrier
    lfence
    mov     dword [rel g_ssj_pending], 0
    inc     qword [rel g_ssj_checks_run]

    mov     r8d, [rdx + SSJ_CTRL_VERDICT_OFF + SSJV_BAD_COUNT]
    mov     r9d, [rdx + SSJ_CTRL_VERDICT_OFF + SSJV_NAN_COUNT]
    mov     eax, r8d
    or      eax, r9d
    jnz     .spv_fault
    mov     eax, 1
    ret

.spv_fault:
    mov     [rel g_ssj_last_bad_cnt], r8d
    mov     [rel g_ssj_last_nan_cnt], r9d
    mov     eax, [rdx + SSJ_CTRL_VERDICT_OFF + SSJV_FIRST_IDX]
    mov     [rel g_ssj_last_first_idx], eax
    mov     eax, [rdx + SSJ_CTRL_VERDICT_OFF + SSJV_XOR_ACC]
    mov     [rel g_ssj_last_xor_acc], eax
    mov     eax, [rel g_ssj_pend_step]
    mov     [rel g_ssj_last_fault_step], eax
    mov     eax, [rel g_ssj_pend_kid]
    mov     [rel g_ssj_last_fault_kid], eax
    inc     qword [rel g_ssj_faults_caught]
    lock or dword [rel g_ssj_fault_flag], 1
    mov     eax, -1
    ret

.spv_idle:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; ssj_wait_verdict() -> eax (1=PASS, -1=FAULT or timeout/poisoned)
; Blocking drain for strict SSE / rollback boundaries.
; ----------------------------------------------------------------------------
ssj_wait_verdict:
    cmp     dword [rel g_ssj_pending], 0
    jne     .swv_wait
    mov     eax, 1
    cmp     dword [rel g_ssj_fault_flag], 0
    je      .swv_ret
    mov     eax, -1
.swv_ret:
    ret
.swv_wait:
    sub     rsp, 8
    mov     rdi, [rel g_ssj_ctrl_va]
    add     rdi, SSJ_CTRL_SEM_GPU1_OFF
    mov     rsi, [rel g_ssj_gpu1_seq]
    call    gpu_wait_u64
    add     rsp, 8
    test    rax, rax
    js      .swv_timeout
    jmp     ssj_poll_verdict
.swv_timeout:
    mov     dword [rel g_ssj_pending], 0
    mov     eax, [rel g_ssj_pend_step]
    mov     [rel g_ssj_last_fault_step], eax
    mov     eax, [rel g_ssj_pend_kid]
    mov     [rel g_ssj_last_fault_kid], eax
    mov     dword [rel g_ssj_last_bad_cnt], 0xFFFFFFFF
    inc     qword [rel g_ssj_faults_caught]
    lock or dword [rel g_ssj_fault_flag], 1
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; ssj_handle_fault(edi=fault_kid, rsi=cand_sha32_or_0, edx=vault_slot)
;   -> eax = restored pos (>=0), or 0 if vault inactive, or -1 on error
;
; Atomic containment path on shadow mismatch:
;   1. Bans cand_sha32 in the 256-entry SHA-256 ring (if non-null).
;   2. Reverts all indexed hot-swap QMDs back to immutable Golden G_PROG_VA.
;   3. Restores Mind-Git NVLink rollback vault slot (if g_mg_vault_ready != 0).
;   4. Logs fault diagnostic summary and atomically clears g_ssj_fault_flag.
; ----------------------------------------------------------------------------
ssj_handle_fault:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12d, edi                               ; fault_kid
    mov     r13, rsi                                ; cand_sha32_or_0
    mov     r14d, edx                               ; vault_slot
    xor     ebx, ebx                                ; restored_pos = 0
    xor     ebp, ebp                                ; vault_restored = 0
    xor     r15d, r15d                              ; err_flag = 0

    ; 1. Record SHA-256 digest in 256-entry ban-list if supplied
    test    r13, r13
    jz      .shf_no_ban
    mov     rdi, r13
    call    ssj_ban_add
.shf_no_ban:

    ; 2. Revert all hot-swapped kernels back to immutable Golden G_PROG_VA
    cmp     dword [rel g_ssw_ready], 0
    je      .shf_no_ssw
    xor     edi, edi
    call    ssw_revert_all_golden
    test    rax, rax
    jns     .shf_ssw_r1
    mov     r15d, 1
.shf_ssw_r1:
    cmp     dword [rel g_n_ranks], 1
    jle     .shf_no_ssw
    mov     edi, 1
    call    ssw_revert_all_golden
    test    rax, rax
    jns     .shf_no_ssw
    mov     r15d, 1
.shf_no_ssw:

    ; 3. Restore NVLink Mind-Git vault slot if active and populated
    cmp     dword [rel g_mg_vault_ready], 0
    je      .shf_log
    mov     edi, r14d
    call    mg_vault_get_slot
    test    rax, rax
    jz      .shf_log
    mov     ecx, [rax + MGS_VALID]
    test    ecx, ecx
    jz      .shf_log
    mov     ebx, [rax + MGS_POS]                    ; slot.pos to return
    xor     esi, esi
    cmp     ecx, 2                                  ; FULL_VAULT -> restore_kv = 1
    sete    sil
    mov     edi, r14d
    xor     edx, edx                                ; rng_out = NULL
    call    mg_vault_restore
    test    rax, rax
    js      .shf_mg_err
    mov     ebp, 1
    jmp     .shf_log
.shf_mg_err:
    mov     r15d, 1

.shf_log:
    lea     rdi, [rel msg_ssj_flt_nomg]
    test    ebp, ebp
    jz      .shf_hdr
    lea     rdi, [rel msg_ssj_flt_mg]
.shf_hdr:
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel msg_ssj_flt_step]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_fault_step]
    call    sys_print_u64
    lea     rdi, [rel msg_ssj_flt_bad]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_bad_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_ssj_flt_nan]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_nan_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_ssj_flt_idx]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_first_idx]
    call    sys_print_u64
    lea     rdi, [rel msg_ssj_flt_xor]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_xor_acc]
    call    sys_print_hex64
    test    ebp, ebp
    jz      .shf_end_ln
    lea     rdi, [rel msg_ssj_flt_pos]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
.shf_end_ln:
    lea     rdi, [rel msg_ssj_flt_end]
    call    sys_write_str

    ; Atomically clear fault flag after containment completes
    xor     eax, eax
    xchg    [rel g_ssj_fault_flag], eax

    mov     eax, ebx
    test    r15d, r15d
    jz      .shf_ret
    mov     eax, -1
.shf_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ssj_gpu1_run_cmp_sync(rdi=va_a, rsi=va_b, edx=n_u32, ecx=is_fp16) -> eax
;   0  = strict 0-ULP exact match and zero nonfinite (NaN/+-Inf) values
;   >0 = bad_count + nan_count (saturated at 0x7FFFFFFF)
;   -1 = timeout, poisoned, uninitialized, or invalid null VA
;
; Uses dedicated sync QMD/PB/sem/verdict slots so evolver ABBA benchmarking
; can call this cleanly without colliding with an async shadow verdict.
; ----------------------------------------------------------------------------
ssj_gpu1_run_cmp_sync:
    cmp     dword [rel g_ssj_ready], 0
    je      .sgc_err0
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sgc_err0
    test    edx, edx
    jz      .sgc_zero
    test    rdi, rdi
    jz      .sgc_err0
    test    rsi, rsi
    jz      .sgc_err0

    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    and     ecx, 1
    mov     [rsp + 20], ecx

    mov     r12, [rel g_ssj_ctrl_va]
    mov     r13, [rel g_ssj_qmd_va]

    lea     rdi, [r12 + SSJ_CTRL_SYNC_VERDICT_OFF]
    call    ssj_reset_verdict
    sfence

    lea     rdi, [rel g_ssj_gpu1_sync_seq]
    lea     rsi, [r12 + SSJ_CTRL_SYNC_SEM_OFF]
    call    ssj_next_u32_seq
    mov     r14d, eax                               ; sync_seq32 (zero-extended in r14)

    lea     rbx, [r13 + SSJ_QMD_SYNC_CMP_OFF]
    lea     rsi, [rbx + QSLOT_CBUF_OFF]
    mov     rax, [rsp + 0]
    mov     [rsi + 0x160], rax                      ; ptr_a
    mov     rax, [rsp + 8]
    mov     [rsi + 0x168], rax                      ; ptr_b
    lea     rax, [r12 + SSJ_CTRL_SYNC_VERDICT_OFF]
    mov     [rsi + 0x170], rax                      ; out_verdict
    mov     eax, [rsp + 16]
    mov     [rsi + 0x178], eax                      ; n_u32
    mov     eax, [rsp + 20]
    mov     [rsi + 0x17c], eax                      ; is_fp16

    mov     rdi, rbx
    lea     rsi, [r12 + SSJ_CTRL_SYNC_SEM_OFF]
    mov     edx, r14d
    call    ssj_wire_qmd_rel0_1w
    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]       ; BAR1 WC flush readback
    lfence

    lea     r8, [r12 + SSJ_CTRL_PB_GPU1_SYNC_OFF]
    mov     dword [r8 + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    sfence

    mov     rdi, r8
    mov     esi, 8
    call    sse_gpu1_submit_compute

    lea     rdi, [r12 + SSJ_CTRL_SYNC_SEM_OFF]
    mov     rsi, r14
    call    gpu_wait_u64
    test    rax, rax
    js      .sgc_err

    lfence
    mov     eax, [r12 + SSJ_CTRL_SYNC_VERDICT_OFF + SSJV_BAD_COUNT]
    mov     edx, [r12 + SSJ_CTRL_SYNC_VERDICT_OFF + SSJV_NAN_COUNT]
    add     rax, rdx                                ; 64-bit sum avoids u32 wrap
    mov     rcx, 0x7FFFFFFF
    cmp     rax, rcx
    cmova   rax, rcx                                ; saturate to positive i32 max

    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.sgc_err:
    mov     eax, -1
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.sgc_zero:
    xor     eax, eax
    ret
.sgc_err0:
    mov     eax, -1
    ret

%endif ; SPEC_SASS_JUDGE_INC
