; SPDX-License-Identifier: MIT
; ============================================================================
; spec_sass_evolve.inc - Pure x86-64 NASM Background SM70 SASS Evolver,
;                        6-round ABBA Hardware-Timestamp Benchmarker,
;                        16-Feature FP64 Ridge Surrogate, 16-Replica Parallel
;                        Tempering Engine, Thermal Guard & .spatch Autotuner
;
; Zero libc. Zero libm. Zero CUDA. Zero libcuda.so. Zero Python at runtime.
;
; Include order inside engine/qwen38/qwen38_engine.asm (all same translation
; unit; do not duplicate extern declarations for sibling .inc labels):
;   1. spec_sass_mindgit.inc  (mg_vault_save, mg_vault_restore, g_mg_vault_ready)
;   2. spec_sass_swap.inc     (SSW_*, SSWK_*, ssw_get_kernel, ssw_upload_and_swap)
;   3. spec_sass_legal.inc    (ssv_verify_pair, SSV_MODE_ALL)
;   4. spec_sass_mutate.inc   (ssm_rng_seed, ssm_rng_next, ssm_mutate_candidate,
;                              ssm_inject_fault_m5, SSM_OP_DEFAULT)
;   5. spec_sass_judge.inc    (ssj_ban_contains, ssj_ban_add, ssj_poll_verdict,
;                              ssj_gpu1_run_cmp_sync, g_ssj_prog_va, g_ssj_qmd_va,
;                              g_ssj_stage_va, g_ssj_ctrl_va, g_ssj_fault_flag)
;   6. spec_sass_evolve.inc   (this file)
;
; Architecture & Safety Guarantees:
;   - Thread-safe GPU 1 compute submission directly targeting g_gpu1 GPFIFO
;     and doorbell (never mutates shared g_active_gpu from worker thread!).
;   - Dedicated 64 KiB GPU 1 BAR1 WC candidate slot (g_sse_cand_va), 4 KiB
;     dedicated QMDv02_02 pair (qmd_gold -> g_ssj_prog_va+off, qmd_cand ->
;     g_sse_cand_va), and 4 KiB dedicated sysmem control/timestamp slab
;     (zero offset collision with g_ssj_qmd_va / g_ssj_ctrl_va).
;   - Reads real captured activation x in g_ssj_stage_va and immutable weights
;     directly from GPU 0 over NVLink P2P (GPU_ALLOC_PEER, 0 MiB weight copy).
;   - 2 warmup launches + 6 interleaved ABBA rounds [gold, cand, cand, gold]
;     (12 gold + 12 cand timed runs) bracketed by Volta NVC3C0 4-word 1 ns
;     hardware PTIMER timestamps (addr+8), with CLOCK_MONOTONIC fallback.
;   - Strict promotion bar: gain_bps >= g_spec_sass_min_gain_bps (default 50),
;     gain_bps >= 3 * aa_noise_bps (measured gold-pair spread), exact 0-ULP
;     bitwise match via ssj_gpu1_run_cmp_sync, and !ssj_ban_contains(sha256).
;   - 16-replica parallel tempering (1 MiB replica arena allocated lazily via
;     SYS_mmap only when enabled — zero static .bss bloat!) with geometric
;     inverse-temperature ladder and pure SSE2 [3/3] Pade exp(x) (~6e-9 err).
;   - Thermal guard reads /sys/class/hwmon/hwmonN (filtering name="nvidia")
;     without issuing any unverified NVRM 580.x thermal ioctl struct; pauses
;     250 ms via SYS_nanosleep when GPU 0 >= 58 C or GPU 1 >= 68 C.
;   - Cache-line-padded (64 B) lock-free SPSC champion ring (4 slots) with
;     sfence on producer head publish and lfence after consumer head load.
;   - Before any live GPU 0 hot-swap, snapshots Mind-Git vault (mg_vault_save)
;     and rolls back + bans SHA-256 on any shadow judge fault or M5 drill.
; ============================================================================
%ifndef SPEC_SASS_EVOLVE_INC
%define SPEC_SASS_EVOLVE_INC

; --- Guarded Linux x86-64 syscall constants (zero duplicate %defines) ---
%ifndef SYS_read
%define SYS_read                0
%endif
%ifndef SYS_write
%define SYS_write               1
%endif
%ifndef SYS_close
%define SYS_close               3
%endif
%ifndef SYS_fstat
%define SYS_fstat               5
%endif
%ifndef SYS_mmap
%define SYS_mmap                9
%endif
%ifndef SYS_munmap
%define SYS_munmap              11
%endif
%ifndef SYS_ioctl
%define SYS_ioctl               16
%endif
%ifndef SYS_sched_yield
%define SYS_sched_yield         24
%endif
%ifndef SYS_nanosleep
%define SYS_nanosleep           35
%endif
%ifndef SYS_clone
%define SYS_clone               56
%endif
%ifndef SYS_fork
%define SYS_fork                57
%endif
%ifndef SYS_exit
%define SYS_exit                60
%endif
%ifndef SYS_wait4
%define SYS_wait4               61
%endif
%ifndef SYS_futex
%define SYS_futex               202
%endif
%ifndef SYS_clock_gettime
%define SYS_clock_gettime       228
%endif
%ifndef SYS_openat
%define SYS_openat              257
%endif

%ifndef AT_FDCWD
%define AT_FDCWD                -100
%endif
%ifndef O_RDONLY
%define O_RDONLY                0
%endif
%ifndef PROT_RW
%define PROT_RW                 3
%endif
%ifndef MAP_PRIV_ANON
%define MAP_PRIV_ANON           0x22
%endif
%ifndef STAT_SIZE
%define STAT_SIZE               144
%endif
%ifndef STAT_ST_SIZE
%define STAT_ST_SIZE            48
%endif

; Linux clone/futex constants private to spec_sass_evolve.inc
; Base: CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD = 0x00010F00
; Joined cleanly via CLONE_PARENT_SETTID (0x00100000) | CLONE_CHILD_CLEARTID (0x00200000)
%define SSE_CLONE_BASE_FLAGS    0x00010F00
%define SSE_CLONE_PARENT_SETTID 0x00100000
%define SSE_CLONE_CHILD_CLEARTID 0x00200000
%define SSE_CLONE_FLAGS         (SSE_CLONE_BASE_FLAGS | SSE_CLONE_PARENT_SETTID | SSE_CLONE_CHILD_CLEARTID)
; mm_release() wakes child_tid using shared FUTEX_WAKE (1), so parent waits with FUTEX_WAIT (0)
%define SSE_FUTEX_WAIT          0
%define SSE_JOIN_MAX_ITERS      200                 ; 200 * 25 ms = 5.0 s bounded thread join
%define SSE_JOIN_STEP_NS        25000000            ; 25 ms futex timeout quantum

; --- Guarded nvrm.asm g_gpu/g_gpu1 struct offsets (matches engine/driver/nvrm.asm) ---
%ifndef GPU_TOKEN_COMP
%define GPU_TOKEN_COMP          64
%endif
%ifndef GPU_MINOR
%define GPU_MINOR               72
%endif
%ifndef GPU_GPFIFO_VA
%define GPU_GPFIFO_VA           96
%endif
%ifndef GPU_COMP_PUT
%define GPU_COMP_PUT            112
%endif
%ifndef GPFIFO_COMP_OFF
%define GPFIFO_COMP_OFF         0x000000
%endif
%ifndef GPFIFO_COMP_USERD
%define GPFIFO_COMP_USERD       0x080000
%endif

; --- Volta NVC3C0 4-word hardware timestamp semaphore methods (580.196.07 clc3c0.h) ---
%ifndef NVC3C0_SET_REPORT_SEMAPHORE_A
%define NVC3C0_SET_REPORT_SEMAPHORE_A   0x1b00
%define NVC3C0_SET_REPORT_SEMAPHORE_B   0x1b04
%define NVC3C0_SET_REPORT_SEMAPHORE_C   0x1b08
%define NVC3C0_SET_REPORT_SEMAPHORE_D   0x1b0c
%endif
; OPERATION_RELEASE(0) | FLUSH_DISABLE_FALSE(0) | STRUCTURE_SIZE_FOUR_WORDS(0<<28)
; Writes 16-byte record: [addr+0]=u32 payload, [addr+4]=0, [addr+8]=u64 gpu_ts_ns (1 ns)
%define SSE_NVC3C0_SEM_REL4W    0x00000000

; --- Sibling ABI fallback constants (if included standalone in test harness) ---
%ifndef SSV_MODE_ALL
%define SSV_MODE_ALL            7
%endif
%ifndef SSM_OP_DEFAULT
%define SSM_OP_DEFAULT          0x0F
%endif
%ifndef QSLOT_STRIDE
%define QSLOT_STRIDE            0x400
%endif

%ifndef QMD_DW11_SYSMEMBAR
%define QMD_DW11_SYSMEMBAR      0x44014000
%endif
%ifndef GPU_ALLOC_PEER
%define GPU_ALLOC_PEER          64
%endif
%ifndef SSW_KID_I3_BM32
%define SSW_KID_I3_BM32         0
%define SSW_KID_I3_SWIGLU       1
%define SSW_KID_GDN_B8          4
%define SSW_KID_VFP6_SWIGLU     6
%define SSW_KID_VFP6_BM32       7
%define SSW_KID_GEMM_I3         10
%define SSW_KID_GEMM_I3_SWI     11
%endif
%ifndef G_ACT_VA
%define G_ACT_VA                16
%endif
%ifndef G_ST_VA
%define G_ST_VA                 24
%endif
%ifndef ACT_BUFA_OFF
%define ACT_BUFA_OFF            0x1300000
%endif
%ifndef ACT_BUFC_OFF
%define ACT_BUFC_OFF            0x3500000
%endif
%ifndef ACT_STATE_OFF
%define ACT_STATE_OFF           0x41E0000
%endif
%ifndef TP1_XNORM_OFF
%define TP1_XNORM_OFF           0x0000000
%endif
%ifndef ST_CONV_LAYER
%define ST_CONV_LAYER           (3 * 5120 * 4)
%endif
%ifndef ST_SSM_OFF
%define ST_SSM_OFF              0x0300000
%endif
%ifndef ST_SSM_LAYER
%define ST_SSM_LAYER            (24 * 128 * 128 * 4)
%endif
%ifndef ST_CONV1_OFF
%define ST_CONV1_OFF            0x4B00000
%endif
%ifndef MGS_POS
%define MGS_POS                 4
%define MGS_STEP                8
%define MGS_NEXT_TOK            16
%define MGS_SAVE_NS             56
%define MGS_RESTORE_NS          64
%endif
%ifndef SSJ_CTRL_ZERO_4K_OFF
%define SSJ_CTRL_ZERO_4K_OFF    0x6000
%endif

; --- Engine tunables & defaults ---
%define SSE_DEFAULT_MIN_GAIN    50                  ; +0.50% (50 bps)
%define SSE_DEFAULT_DUTY_PCT    50                  ; 50% GPU 1 evaluation duty cycle
%define SSE_DUTY_MIN            10
%define SSE_DUTY_MAX            100
%define SSE_TEMP_CAP_GPU0_DEF   58                  ; 58 C (4 C below 62 C hard limit!)
%define SSE_TEMP_CAP_GPU1_DEF   68                  ; 68 C
%define SSE_THERM_SLEEP_NS      250000000           ; 250 ms thermal pause quantum
%define SSE_DUTY_CHUNK_NS       250000000           ; 250 ms max sleep chunk for stop responsiveness
%define SSE_HWMON_MAX_SCAN      32                  ; scan /sys/class/hwmon/hwmon0..31
%define SSE_NOISE_MULT          3                   ; require gain_bps >= 3 * aa_noise_bps
%define SSE_DEFAULT_TUNE_ITERS  64                  ; default per-kernel iterations for --spec-sass-tune
%define SSE_DEFAULT_CMP_U32     5120                ; default decode output compare count (20 KiB)
%define SSE_STAGE_X_OFF         0x000000            ; aligned with SSJ_STAGE_X_OFF (1 MiB)
%define SSE_STAGE_YCAND_OFF     0x100000            ; aligned with SSJ_STAGE_YCAND_OFF (1 MiB)
%define SSE_STAGE_YGOLD_OFF     0x200000            ; aligned with SSJ_STAGE_YGOLD_OFF (1 MiB, non-overlapping!)
%define SSE_STAGE_AUX_OFF       0x300000            ; aligned with SSJ_STAGE_AUX_OFF (state_256b)
%define SSE_STAGE_Y1_AUX_OFF    0x301000            ; aligned with SSJ_STAGE_Y1_AUX_OFF (448 KiB)
%define SSE_STAGE_Y2_AUX_OFF    0x371000            ; aligned with SSJ_STAGE_Y2_AUX_OFF (448 KiB)
%define SSE_STAGE_SK_CTR_OFF    0x3E1000            ; aligned with SSJ_STAGE_SK_CTR_OFF (4 KiB zeroed)
%define SSE_AUX_SLAB_BYTES      0x2C00000           ; 44 MiB GPU 1 scratch (GDN A/B/ref + full 16M sk_part + 18M sk_head + 4M Y1/Y2)
%define SSE_AUX_GDN_A_OFF       0x000000            ; 2 MiB isolated GDN recurrent state (gold)
%define SSE_AUX_GDN_B_OFF       0x200000            ; 2 MiB isolated GDN recurrent state (cand)
%define SSE_AUX_GDN_REF_OFF     0x400000            ; 2 MiB clean captured GDN Layer-0 snapshot
%define SSE_AUX_GDN_CONV0_REL   0x000000            ; 64 KiB
%define SSE_AUX_GDN_CONV1_REL   0x010000            ; 64 KiB
%define SSE_AUX_GDN_SSM_REL     0x020000            ; 1.5 MiB
%define SSE_AUX_GDN_BUFB_REL    0x1A0000            ; 256 KiB
%define SSE_AUX_GDN_SYNC_REL    0x1E0000            ; 16 KiB monotonic GDN sync flags
%define SSE_AUX_GDN_COPY_BYTES  0x1E4000            ; full slice reset (conv0+conv1+ssm+bufB+16K sync)
%define SSE_AUX_GEMM_SK_OFF     0x600000            ; 16 MiB GEMM split-K partial accumulator (>= 10 MiB ACT_SK_OFF)
%define SSE_AUX_GEMM_HD_OFF     0x1600000           ; 18 MiB GEMM split-K head/bufB (>= 17 MiB ACT_BUFB_OFF)
%define SSE_AUX_GEMM_Y1_OFF     0x2800000           ; 4 MiB GEMM secondary output scratch (Y1/Y2)
%define SSE_CTRL_DMA_PB_OFF     0x900               ; 768 B aux DMA pushbuffer inside g_sse_ctrl_va
%define SSE_CTRL_DMA_SEM_OFF    0xC00               ; u64 aux DMA completion semaphore
%define SSE_CTRL_STATE_TMP_OFF  0xD00               ; 256 B host-mapped state staging slot
%define SSE_CTRL_G0_PB_OFF      0x000               ; GPU 0 standalone probe PB inside g_sse_g0_ctrl_va
%define SSE_CTRL_G0_SEM_OFF     0x800               ; u64 GPU 0 standalone probe completion sem

; --- Lazy SYS_mmap arena sizes (allocated ONLY when active!) ---
%define SSE_STACK_BYTES         (256 * 1024)        ; 256 KiB worker stack
%define SSE_N_REPLICAS          16                  ; 16-replica parallel tempering
%define SSE_N_PROPOSALS         8                   ; 8 surrogate-ranked proposals per eval
%define SSE_REPLICA_ARENA_BYTES (SSE_N_REPLICAS * SSW_SLOT_BYTES) ; 1,048,576 B (exact 1 MiB!)
%define SSE_PROP_ARENA_BYTES    (2 * SSW_SLOT_BYTES)              ; 131,072 B (tmp + best proposal)
%define SSE_MAX_SLOTS           (SSW_SLOT_BYTES >> 4)             ; 4096 SM70 16-byte slots

; --- Dedicated GPU 1 control & QMD slab offsets ---
%define SSE_QMD_SLAB_BYTES      4096                ; 2 x 1024 B QSLOTs (gold + cand) + margin
%define SSE_QMD_GOLD_OFF        0x000               ; QMDv02_02 (+0x000) + cbuf0 (+0x100)
%define SSE_QMD_CAND_OFF        0x400               ; QMDv02_02 (+0x400) + cbuf0 (+0x500)
%define SSE_CBUF0_OFF           0x100               ; embedded 768 B cbuf0 inside 1024 B QSLOT
%define SSE_CTRL_SLAB_BYTES     4096                ; low-VA sysmem WC
%define SSE_CTRL_PB_OFF         0x000               ; GPU 1 compute pushbuffer
%define SSE_CTRL_TS_START_OFF   0x800               ; 16 B 4-word pre-launch hardware timestamp
%define SSE_CTRL_TS_END_OFF     0x820               ; 16 B 4-word QMD RELEASE0 hardware timestamp
%define SSE_CTRL_SEM_OFF        0x840               ; u64 monotonic completion semaphore

; --- Lock-free cache-line-padded SPSC Champion Ring ---
%define SSE_RING_CAP            4
%define SSE_RING_MASK           (SSE_RING_CAP - 1)
%define SSE_RING_HDR_BYTES      128
%define SSE_RING_CODE_BYTES     SSW_SLOT_BYTES      ; 65536 B
%define SSE_RING_SLOT_BYTES     (SSE_RING_HDR_BYTES + SSE_RING_CODE_BYTES) ; 65664 B

; SPSC ring header field offsets (128 B total)
%define SSE_RHDR_KID            0                   ; u32 kernel id (0..13)
%define SSE_RHDR_N_SLOTS        4                   ; u32 SM70 slot count
%define SSE_RHDR_GAIN_BPS       8                   ; s32 median gain in bps
%define SSE_RHDR_AA_NOISE_BPS   12                  ; u32 paired A/A noise floor in bps
%define SSE_RHDR_GOLD_NS        16                  ; u64 median golden runtime (ns)
%define SSE_RHDR_CAND_NS        24                  ; u64 median candidate runtime (ns)
%define SSE_RHDR_OP_MASK        32                  ; u32 mutator op kind / mask
%define SSE_RHDR_FLAGS          36                  ; u32 reserved
%define SSE_RHDR_SHA256         40                  ; u8[32] candidate SHA-256
%define SSE_RHDR_GOLD_SHA256    72                  ; u8[32] golden SHA-256
%define SSE_RHDR_PAD            104                 ; u8[24] zero padding -> 128 B

; --- 16-Feature FP64 Ridge Surrogate ---
%define SSE_N_FEAT              16
%define SSE_RIDGE_AUG_COLS      (SSE_N_FEAT + 1)    ; 17 columns [XtX + lambda*I | Xty]
%define SSE_RIDGE_MIN_OBS       24                  ; min real GPU 1 evals before surrogate ranking

; --- 6-round Interleaved ABBA Parameters ---
%define SSE_ABBA_WARMUP         2                   ; 2 warmup launches (gold, cand)
%define SSE_ABBA_ROUNDS         6                   ; 6 x [gold, cand, cand, gold]
%define SSE_ABBA_SAMPLES        (SSE_ABBA_ROUNDS * 2) ; 12 gold + 12 cand timed runs

; SSE_EVAL_DESC struct offsets (80 B)
%define SSE_ED_KID              0                   ; u32 kernel id (0..13)
%define SSE_ED_N_SLOTS          4                   ; u32 exact SM70 slot count
%define SSE_ED_LOOP_START       8                   ; u32 primary hot-loop start slot
%define SSE_ED_LOOP_END         12                  ; u32 primary hot-loop end slot (incl)
%define SSE_ED_GOLD_HOST        16                  ; u64 immutable .rodata golden code ptr
%define SSE_ED_GOLD_PROG_VA     24                  ; u64 GPU 1 golden prog VA (g_ssj_prog_va+off)
%define SSE_ED_SRC_QMD          32                  ; u64 template 1024 B QSLOT ptr (rank 0)
%define SSE_ED_Y_GOLD_VA        40                  ; u64 GPU 1 staging output VA for golden
%define SSE_ED_Y_CAND_VA        48                  ; u64 GPU 1 staging output VA for candidate
%define SSE_ED_N_U32            56                  ; u32 output compare length in u32 words
%define SSE_ED_IS_FP16          60                  ; u32 1=FP16 output compare, 0=raw/FP32
%define SSE_ED_X_STAGE_VA       64                  ; u64 optional captured activation x in g_ssj_stage_va
%define SSE_ED_X_C0_OFF         72                  ; u32 cbuf0 byte offset for x (0=keep template)
%define SSE_ED_Y_C0_OFF         76                  ; u32 cbuf0 byte offset for y (0->default 0x160)
%define SSE_ED_SIZE             80

; SSE_ABBA_RES struct offsets (48 B)
%define SSE_AR_GOLD_MED_NS      0                   ; u64 median gold hardware ns
%define SSE_AR_CAND_MED_NS      8                   ; u64 median cand hardware ns
%define SSE_AR_GAIN_BPS         16                  ; s32 ((gold - cand) * 10000) / gold
%define SSE_AR_AA_NOISE_BPS     20                  ; u32 median |gold_2r - gold_{2r+1}| in bps
%define SSE_AR_CMP_RC           24                  ; s32 ssj_gpu1_run_cmp_sync return (0=exact)
%define SSE_AR_PROMOTED         28                  ; u32 1=passed all gates, 0=rejected
%define SSE_AR_TOTAL_NS         32                  ; u64 wall eval duration (ns) for duty cycle
%define SSE_AR_RESERVED         40                  ; u64 reserved
%define SSE_AR_SIZE             48

; --- .spatch Binary Header Format (exact 128 B + n_slots * 16 B payload) ---
;   Note: magic(4)+version(4)+kid(4)+n_slots(4)+gain_bps(4)+reserved(4) = 24 B,
;         gold_ns(8)+cand_ns(8) = 16 B (8-byte aligned!),
;         gold_sha256(32)+cand_sha256(32) = 64 B,
;         pad(24) = 24 B  ==>  24 + 16 + 64 + 24 = 128 B exact.
%define SSE_SPATCH_MAGIC        0x54415053          ; "SPAT" little-endian
%define SSE_SPATCH_VERSION      1
%define SSE_SPATCH_HDR_BYTES    128
%define SSE_SP_MAGIC            0                   ; u32 "SPAT" (0x54415053)
%define SSE_SP_VERSION          4                   ; u32 1
%define SSE_SP_KID              8                   ; u32 kernel id (0..13)
%define SSE_SP_N_SLOTS          12                  ; u32 SM70 slot count
%define SSE_SP_GAIN_BPS         16                  ; s32 measured ABBA gain (bps)
%define SSE_SP_RESERVED         20                  ; u32 0 (aligns gold_ns to +24)
%define SSE_SP_GOLD_NS          24                  ; u64 median golden runtime (ns)
%define SSE_SP_CAND_NS          32                  ; u64 median candidate runtime (ns)
%define SSE_SP_GOLD_SHA256      40                  ; u8[32] immutable golden SHA-256
%define SSE_SP_CAND_SHA256      72                  ; u8[32] candidate payload SHA-256
%define SSE_SP_PAD              104                 ; u8[24] zero pad -> 128 B total

; --- Exported globals & functions ---
global g_spec_sass_enabled, g_spec_sass_tune_path, g_spec_sass_fault_step
global g_spec_sass_min_gain_bps, g_spec_sass_duty_pct, g_spec_sass_strict_sse
global g_sse_temp_cap_gpu0, g_sse_temp_cap_gpu1
global g_sse_stop, g_sse_running, g_sse_tid, g_sse_ready
global g_sse_cand_va, g_sse_qmd_va, g_sse_ctrl_va, g_sse_gpu1_lock
global g_sse_ring_head, g_sse_ring_tail, g_sse_ring_slots
global g_sse_ridge_n_obs, g_sse_ridge_valid, g_sse_ridge_w
global g_sse_eval_count, g_sse_promo_count, g_sse_swap_applied
global g_sse_reject_legal, g_sse_reject_ban, g_sse_reject_ulp
global g_sse_reject_gain, g_sse_reject_noise, g_sse_rollback_count
global g_sse_thermal_pauses, g_sse_ts_fallback_cnt, g_sse_active_kid
global g_sse_fault_injected, g_sse_last_vault_slot

global sse_init, sse_clamp_config
global sse_ring_push, sse_ring_pop
global sse_extract_features
global sse_ridge_reset, sse_ridge_update, sse_ridge_solve, sse_ridge_predict
global sse_fast_exp_f64, sse_pt_init, sse_pt_try_swap, sse_pt_select_proposal
global sse_sort_u64, sse_compute_abba_stats, sse_should_promote, sse_eval_abba
global sse_read_gpu_temp_c, sse_thermal_guard, sse_duty_sleep, sse_fork_smoke_gate
global sse_start, sse_stop
global sse_write_spatch, sse_load_spatch
global sse_tune_offline, sse_live_step_hook, sse_live_probe_after_step
global g_spec_sass_bench, sse_run_bench_spec_sass, sse_capture_real_state
global g_sse_stage_lock, g_sse_aux_va

; ============================================================================
; Non-zero default config globals (initialized at ELF load before CLI parse)
; ============================================================================
section .data
align 8
g_spec_sass_fault_step:     dd -1                   ; -1 = disabled; >= 0 = --spec-sass-fault-step N
g_spec_sass_min_gain_bps:   dd SSE_DEFAULT_MIN_GAIN ; default 50 bps (+0.50%)
g_spec_sass_duty_pct:       dd SSE_DEFAULT_DUTY_PCT ; default 50% (clamped 10..100)
g_sse_temp_cap_gpu0:        dd SSE_TEMP_CAP_GPU0_DEF ; default 58 C (4 C below 62 C hard limit)
g_sse_temp_cap_gpu1:        dd SSE_TEMP_CAP_GPU1_DEF ; default 68 C
g_sse_active_kid:           dd -1                   ; currently hot-swapped kernel id on GPU 0 (-1=golden)

; ============================================================================
; Zero-initialized state (1 MiB replica arena NOT here — allocated via mmap!)
; ============================================================================
section .bss
alignb 64
g_spec_sass_enabled:        resd 1                  ; 1 = --spec-sass live background evolver
g_spec_sass_bench:          resd 1                  ; 1 = --bench-spec-sass live silicon self-test
g_spec_sass_strict_sse:     resd 1                  ; 1 = --spec-sass-strict-sse consumer re-verify
g_sse_stop:                 resd 1                  ; atomic shutdown flag (0=run, 1=stop)
g_sse_running:              resd 1                  ; 1 while SYS_clone worker thread is active
g_sse_tid:                  resd 1                  ; worker kernel TID (CLEARTID futex word)
g_sse_ready:                resd 1                  ; 1 after sse_init succeeds
g_sse_thermal_paused:       resd 1                  ; 1 while in thermal pause (log once per episode)
g_sse_rng_seeded:           resd 1                  ; 1 once ssm_rng_seed has been invoked
g_spec_sass_tune_path:      resq 1                  ; const char* from --spec-sass-tune <out.spatch>

; Dedicated GPU 1 allocations (72 KiB total; zero collision with g_ssj_*)
alignb 16
g_sse_cand_va:              resq 1                  ; 128 KiB BAR1 WC candidate (+0) & alt baseline (+64K) on GPU 1
g_sse_qmd_va:               resq 1                  ; 4 KiB low-VA BAR1 WC QMD pair (gold +0, cand +0x400)
g_sse_ctrl_va:              resq 1                  ; 4 KiB low-VA sysmem WC pushbuf + 4W ts + sem64 + aux DMA
g_sse_aux_va:               resq 1                  ; 18 MiB GPU_ALLOC_PEER GDN/GEMM scratch on GPU 1
g_sse_g0_qmd_va:            resq 1                  ; 4 KiB low-VA BAR1 WC probe QMD on GPU 0
g_sse_g0_ctrl_va:           resq 1                  ; 4 KiB low-VA sysmem WC probe PB+sem on GPU 0
g_sse_gpu1_sem_seq:         resq 1                  ; monotonic completion counter for g_sse_ctrl_va
g_sse_dma_sem_seq:          resq 1                  ; monotonic completion counter for aux DMA sem
g_sse_g0_sem_seq:           resq 1                  ; monotonic completion counter for GPU 0 probe sem
g_sse_cand_hmem:            resd 1
g_sse_qmd_hmem:             resd 1
g_sse_ctrl_hmem:            resd 1
g_sse_aux_hmem:             resd 1
g_sse_g0_qmd_hmem:          resd 1
g_sse_g0_ctrl_hmem:         resd 1
g_sse_gpu1_lock:            resd 1                  ; spinlock word for GPU 1 GPFIFO submit
g_sse_stage_lock:           resd 1                  ; exclusion lock for shared g_ssj_stage_va (worker vs async judge)
g_sse_act_captured:         resd 1                  ; 1 once real GPU 0 activations are staged on GPU 1
g_sse_bench_pad:            resd 1
g_sse_bench_ref_toks:       resd 16
g_sse_bench_rep_toks:       resd 16
g_sse_bench_sha_ref:        resb 32
g_sse_bench_sha_rep:        resb 32
alignb 16
g_sse_last_abba:            resb SSE_AR_SIZE        ; snapshot of most recent SSE_ABBA_RES
g_sse_last_tok_saved:       resd 1                  ; saved next_tok alongside last vault slot
g_sse_cur_eval_kid:         resd 1                  ; kid currently timed by sse_eval_abba (-1=none)

; Lazy SYS_mmap host arena handles (allocated in sse_start / sse_tune_offline)
alignb 16
g_sse_stack_base:           resq 1                  ; 256 KiB SYS_mmap worker stack
g_sse_replica_arena:        resq 1                  ; 1 MiB SYS_mmap (16 x 64 KiB replicas)
g_sse_prop_arena:           resq 1                  ; 128 KiB SYS_mmap (tmp + best proposal)
g_sse_cur_gold_host:        resq 1                  ; golden ptr exposed to fork smoke child
g_sse_m34_smoke_done:       resd 1                  ; bitmask: bit 3 (M3), bit 4 (M4) first-time smoke
g_sse_fault_injected:       resd 1                  ; 1 once deterministic M5 drill has fired
g_sse_last_vault_slot:      resd 1                  ; Mind-Git vault slot saved before active swap
g_sse_pad_ctrl:             resd 1
g_sse_active_sha:           resb 32                 ; SHA-256 of live candidate on GPU 0

; Snapshot target descriptor for background worker thread
alignb 16
g_sse_target_desc:          resb SSE_ED_SIZE        ; 80 B active target descriptor
g_sse_gold_sha:             resb 32                 ; SHA-256 of current target golden bytecode
g_sse_best_prop_sha:        resb 32                 ; SHA-256 of winning surrogate proposal
g_sse_best_prop_feat:       resq SSE_N_FEAT         ; 16 FP64 features of winning proposal
g_sse_best_prop_op:         resd 1                  ; mutator op kind (1..4) of winning proposal
g_sse_pad_prop:             resd 1

; Telemetry counters
alignb 64
g_sse_eval_count:           resq 1
g_sse_promo_count:          resq 1
g_sse_swap_applied:         resq 1
g_sse_reject_legal:         resq 1
g_sse_reject_ban:           resq 1
g_sse_reject_ulp:           resq 1
g_sse_reject_gain:          resq 1
g_sse_reject_noise:         resq 1
g_sse_rollback_count:       resq 1
g_sse_thermal_pauses:       resq 1
g_sse_ts_fallback_cnt:      resq 1

; Cache-line-padded (64 B) lock-free SPSC Champion Ring (SSE_RING_CAP = 4)
alignb 64
g_sse_ring_head:            resq 1                  ; producer-owned monotonic index (GPU 1 worker)
                            resb 56                 ; full 64 B cache-line isolation
alignb 64
g_sse_ring_tail:            resq 1                  ; consumer-owned monotonic index (GPU 0 main)
                            resb 56                 ; full 64 B cache-line isolation
alignb 64
g_sse_ring_slots:           resb (SSE_RING_CAP * SSE_RING_SLOT_BYTES)

; Main-thread pop / M5 injection scratch buffer (64 KiB + 128 B header)
alignb 64
g_sse_pop_hdr:              resb SSE_RING_HDR_BYTES
alignb 64
g_sse_pop_code:             resb SSW_SLOT_BYTES

; Offline autotuner global champion staging (64 KiB + 128 B header)
alignb 64
g_sse_tune_best_hdr:        resb SSE_RING_HDR_BYTES
alignb 64
g_sse_tune_best_code:       resb SSW_SLOT_BYTES

; 16-Feature FP64 Ridge Surrogate state (~4.5 KiB total)
alignb 64
g_sse_ridge_xtx:            resq (SSE_N_FEAT * SSE_N_FEAT)          ; 16x16 unregularized X^T X
g_sse_ridge_xty:            resq SSE_N_FEAT                         ; 16x1 X^T y
g_sse_ridge_w:              resq SSE_N_FEAT                         ; 16x1 solved weights
g_sse_ridge_aug:            resq (SSE_N_FEAT * SSE_RIDGE_AUG_COLS)  ; 16x17 Gauss-Jordan scratch
g_sse_ridge_n_obs:          resd 1
g_sse_ridge_valid:          resd 1

; 16-Replica Parallel Tempering metadata (O(1) pointer-swap table, tiny .bss)
alignb 64
g_sse_pt_ptrs:              resq SSE_N_REPLICAS     ; pointers into lazy 1 MiB g_sse_replica_arena
g_sse_pt_cur_ns:            resq SSE_N_REPLICAS     ; current replica median runtime (ns)
g_sse_pt_best_ns:           resq SSE_N_REPLICAS     ; best replica median runtime (ns)
g_sse_pt_beta:              resq SSE_N_REPLICAS     ; geometric inverse-temperature ladder (FP64)
g_sse_pt_gold_ns:           resq 1                  ; baseline golden median runtime (ns)
g_sse_pt_swaps_tried:       resq 1
g_sse_pt_swaps_acc:         resq 1
g_sse_pt_step:              resq 1
g_sse_pt_kid:               resd 1
g_sse_pt_n_slots:           resd 1

; ============================================================================
; Read-only IEEE-754 FP64 constants & log messages (zero double 0x!)
; ============================================================================
section .rodata
align 16
sse_abs_mask_f64:           dq 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF
sse_f64_one:                dq 0x3FF0000000000000   ; 1.0 (also ridge lambda = 1.0)
sse_f64_half:               dq 0x3FE0000000000000   ; 0.5
sse_f64_neg_half:           dq 0xBFE0000000000000   ; -0.5
sse_f64_six:                dq 0x4018000000000000   ; 6.0
sse_f64_twelve:             dq 0x4028000000000000   ; 12.0
sse_f64_fifteen:            dq 0x402E000000000000   ; 15.0
sse_f64_sixty:              dq 0x404E000000000000   ; 60.0
sse_f64_sixtyfour:          dq 0x4050000000000000   ; 64.0
sse_f64_hundred:            dq 0x4059000000000000   ; 100.0
sse_f64_onetwenty:          dq 0x405E000000000000   ; 120.0
sse_f64_ln2:                dq 0x3FE62E42FEFA39EF   ; ln(2)
sse_f64_inv_ln2:            dq 0x3FF71547652B82FE   ; 1 / ln(2)
sse_f64_inv_2p53:           dq 0x3CA0000000000000   ; 2^-53
sse_f64_eps_piv:            dq 0x3D719799812DEA11   ; 1e-12 near-singular pivot floor
sse_f64_max_target:         dq 0x41CDCD6500000000   ; 1e9 outlier clamp guard
sse_f64_exp_lo:             dq 0xC086200000000000   ; -708.0
sse_f64_exp_hi:             dq 0x4086200000000000   ; +708.0 (strictly finite 2^k * exp(r))
sse_f64_exp_cap:            dq 0x7FE1CCF385EBC8A0   ; 1e+308
sse_f64_neg_inf:            dq 0xC6293E5939A08CEA   ; -1e+30

align 8
; 16-replica geometric inverse-temperature ladder: beta[k] = 4.0 * (0.02/4.0)^(k/15)
; Applied to percentage energy E = (cur_ns - gold_ns) * 100.0 / gold_ns
sse_pt_beta_table:
    dq 0x4010000000000000   ; replica  0: 4.0000000000 (coldest / exploitative)
    dq 0x40067A3D58900C92   ; replica  1: 2.8096873206
    dq 0x3FFF93CE9BFDEC86   ; replica  2: 1.9735857099
    dq 0x3FF62E3E1817C1C4   ; replica  3: 1.3862896863
    dq 0x3FEF290B05AB228F   ; replica  4: 0.9737601386
    dq 0x3FE5E33FCA656A44   ; replica  5: 0.6839903787
    dq 0x3FDEBFB0683CD852   ; replica  6: 0.4804497736
    dq 0x3FD5993F0AB91332   ; replica  7: 0.3374784093
    dq 0x3FCE57B9FF3DE564   ; replica  8: 0.2370522019
    dq 0x3FC550387FCC0E6C   ; replica  9: 0.1665106415
    dq 0x3FBDF12316578878   ; replica 10: 0.1169607095
    dq 0x3FB50828DBAA2780   ; replica 11: 0.0821557556
    dq 0x3FAD8BE7091AE7E0   ; replica 12: 0.0577079962
    dq 0x3FA4C10CDB8B5BDE   ; replica 13: 0.0405353563
    dq 0x3F9D280142CB4A6B   ; replica 14: 0.0284729192
    dq 0x3F947AE147AE147B   ; replica 15: 0.0200000000 (hottest / exploratory)

sse_hwmon_pfx:              db "/sys/class/hwmon/hwmon", 0
sse_hwmon_name_sfx:         db "/name", 0
sse_hwmon_temp_sfx:         db "/temp1_input", 0
sse_hwmon_nvidia:           db "nvidia", 0

msg_sse_init_ok1:   db "[OK] SPEC-SASS evolver ready (gpu1_cand=", 0
msg_sse_init_ok2:   db ", min_gain=", 0
msg_sse_init_ok3:   db " bps, duty=", 0
msg_sse_init_ok4:   db "%, temp_caps=", 0
msg_sse_init_ok5:   db "C/", 0
msg_sse_init_ok6:   db "C)", 10, 0
msg_sse_err_peer:   db "[ERR] SPEC-SASS evolver requires NVLink peer GPU 1 (g_peer_enabled=0)", 10, 0
msg_sse_err_alloc:  db "[ERR] SPEC-SASS evolver GPU 1 BAR1/sysmem allocation failed", 10, 0
msg_sse_err_mmap:   db "[ERR] SPEC-SASS evolver SYS_mmap failed for stack/replica arena", 10, 0
msg_sse_err_clone:  db "[ERR] SPEC-SASS evolver SYS_clone failed", 10, 0
msg_sse_start1:     db "[OK] SPEC-SASS background evolver started (tid=", 0
msg_sse_start2:     db ", kid=", 0
msg_sse_start3:     db ", replicas=16, abba=6x)", 10, 0
msg_sse_stop_warn:  db "[WARN] SPEC-SASS evolver join timed out; preserving worker stack mapping", 10, 0
msg_sse_therm_p1:   db "[SPEC-SASS] Thermal guard pause (gpu0=", 0
msg_sse_therm_p2:   db "C cap=", 0
msg_sse_therm_p3:   db "C, gpu1=", 0
msg_sse_therm_p4:   db "C)", 10, 0
msg_sse_therm_res:  db "[SPEC-SASS] Thermal guard resumed (temperatures below caps)", 10, 0
msg_sse_swap1:      db "[SPEC-SASS] LIVE HOT-SWAP step=", 0
msg_sse_swap2:      db " kid=", 0
msg_sse_swap3:      db " gain=+", 0
msg_sse_swap4:      db " bps aa_noise=", 0
msg_sse_swap5:      db " bps swap_ns=", 0
msg_sse_swap6:      db " sha=", 0
msg_sse_nl:         db 10, 0
msg_sse_fault1:     db "[SPEC-SASS] FAULT DETECTED step=", 0
msg_sse_fault2:     db " -> banned sha, reverted golden G_PROG_VA, Mind-Git restored (rollbacks=", 0
msg_sse_rp_nl:      db ")", 10, 0
msg_sse_m5_1:       db "[SPEC-SASS] Injected M5 deterministic fault at step=", 0
msg_sse_m5_2:       db " (kid=", 0
msg_sse_m5_3:       db ", slot=", 0
msg_sse_tune_hdr1:  db "[SPEC-SASS] Offline .spatch autotuner starting (iters/kernel=", 0
msg_sse_tune_hdr2:  db ", min_gain=", 0
msg_sse_tune_hdr3:  db " bps, 3x A/A noise gate)...", 10, 0
msg_sse_tune_win1:  db "[SPEC-SASS] Wrote .spatch (kid=", 0
msg_sse_tune_win2:  db ", gain=+", 0
msg_sse_tune_win3:  db " bps, gold_ns=", 0
msg_sse_tune_win4:  db ", cand_ns=", 0
msg_sse_tune_none:  db "[SPEC-SASS] Offline tune complete: 0 candidates beat min_gain & 3x A/A noise gate", 10, 0
msg_sse_tune_ioerr: db "[ERR] SPEC-SASS failed to write .spatch output file", 10, 0
msg_sse_tk1:        db "[SPEC-SASS] tune kid=", 0
msg_sse_tk2:        db " slots=", 0
msg_sse_tk3:        db " evals=", 0
msg_sse_tk4:        db " gold_ns=", 0
msg_sse_tk5:        db " best_cand_ns=", 0
msg_sse_tk6:        db " best_gain_bps=", 0
msg_sse_tk7:        db " aa_noise_bps=", 0
msg_sse_tk8:        db " cmp_rc=", 0
msg_sse_tk9:        db " ts_fb=", 0
msg_sse_minus:      db "-", 0
msg_sse_fd_bad:     db " bad=", 0
msg_sse_fd_nan:     db " nan=", 0
msg_sse_fd_fidx:    db " first_idx=", 0
msg_sse_fd_xor:     db " xor=", 0
msg_sse_fd_rus:     db " restore_us=", 0
msg_sse_fd_sha:     db " sha=", 0
msg_sse_b_hdr:      db "[SPEC-SASS-BENCH] Starting full TP=1 + NVLink peer GPU 1 verification suite...", 10, 0
msg_sse_b_ref:      db "[SPEC-SASS-BENCH] (1) Golden 16-tok decode: ", 0
msg_sse_b_us_sha:   db " us, tok_sha256=", 0
msg_sse_b_cln:      db "[SPEC-SASS-BENCH] (2) Clean GPU 1 zero-copy shadow judge (kid=", 0
msg_sse_b_cln_ok:   db "): PASS bad=0 nan=0 first_idx=", 0
msg_sse_b_cln_bad:  db "): FAIL bad=", 0
msg_sse_b_m5_hdr:   db "[SPEC-SASS-BENCH] (3) M5 strip_lds_wait drill (kid=", 0
msg_sse_b_m5_s1:    db ", slot=", 0
msg_sse_b_m5_s2:    db ", inject_step=4, save_us=", 0
msg_sse_b_m5_det:   db "[SPEC-SASS-BENCH]     verdict=FAULT det_steps=", 0
msg_sse_b_m5_ban:   db " ban_contains=", 0
msg_sse_b_m5_sil:   db "[SPEC-SASS-BENCH]     verdict=SILENT (0 mismatches on GV100 for this slot)", 10, 0
msg_sse_b_m5_rep:   db "[SPEC-SASS-BENCH]     replay 16-tok: ", 0
msg_sse_b_m5_mat:   db " match=16/16 EXACT!", 10, 0
msg_sse_b_m5_mis:   db " match=MISMATCH!", 10, 0
msg_sse_b_ab_hdr:   db "[SPEC-SASS-BENCH] (4) 6-round ABBA 4W hw-timestamp GPU 1 benchmark (0 MiB dup weights):", 10, 0
msg_sse_b_abc1:     db "[SPEC-SASS-BENCH]     vs-stall11 kid=", 0
msg_sse_b_abc2:     db " cons_ns=", 0
msg_sse_b_abc3:     db " tight_ns=", 0
msg_sse_b_abc4:     db " gain_bps=", 0
msg_sse_b_abc5:     db " aa_noise_bps=", 0
msg_sse_b_abc6:     db " cmp_rc=", 0
msg_sse_b_abc7:     db " promoted=", 0
msg_sse_b_abm1:     db "[SPEC-SASS-BENCH]     vs-main-16it kid=", 0
msg_sse_b_done:     db "[SPEC-SASS-BENCH] Suite completed (rc=", 0
msg_sse_b_fail:     db "[SPEC-SASS-BENCH] FAILED!", 10, 0

; ============================================================================
; Text section
; ============================================================================
section .text

; ----------------------------------------------------------------------------
; sse_clamp_config() - Clamp runtime config globals into safe bounds
; ----------------------------------------------------------------------------
sse_clamp_config:
    mov     eax, [rel g_spec_sass_duty_pct]
    cmp     eax, SSE_DUTY_MIN
    jge     .scc_dlo_ok
    mov     eax, SSE_DUTY_MIN
.scc_dlo_ok:
    cmp     eax, SSE_DUTY_MAX
    jle     .scc_dhi_ok
    mov     eax, SSE_DUTY_MAX
.scc_dhi_ok:
    mov     [rel g_spec_sass_duty_pct], eax

    mov     eax, [rel g_spec_sass_min_gain_bps]
    test    eax, eax
    jns     .scc_mg_ok
    xor     eax, eax
    mov     [rel g_spec_sass_min_gain_bps], eax
.scc_mg_ok:
    mov     eax, [rel g_sse_temp_cap_gpu0]
    test    eax, eax
    jg      .scc_t0_ok
    mov     dword [rel g_sse_temp_cap_gpu0], SSE_TEMP_CAP_GPU0_DEF
.scc_t0_ok:
    mov     eax, [rel g_sse_temp_cap_gpu1]
    test    eax, eax
    jg      .scc_t1_ok
    mov     dword [rel g_sse_temp_cap_gpu1], SSE_TEMP_CAP_GPU1_DEF
.scc_t1_ok:
    ret

; ----------------------------------------------------------------------------
; Internal: sse_nanosleep_ns(rdi = ns)
; Sleeps via raw SYS_nanosleep (retries once on nothing; caller handles loops).
; ----------------------------------------------------------------------------
sse_nanosleep_ns:
    test    rdi, rdi
    jz      .sns_done
    sub     rsp, 24                             ; timespec (16 B) + alignment
    mov     rax, rdi
    xor     edx, edx
    mov     rcx, 1000000000
    div     rcx                                 ; rax = tv_sec, rdx = tv_nsec
    mov     [rsp + 0], rax
    mov     [rsp + 8], rdx
    mov     rdi, rsp
    xor     esi, esi
    mov     eax, SYS_nanosleep
    syscall
    add     rsp, 24
.sns_done:
    ret

; ----------------------------------------------------------------------------
; Internal: sse_read_exact(edi = fd, rsi = dst, rdx = len) -> eax = 0 OK, -1 err
; Handles partial reads and EINTR (-4).
; ----------------------------------------------------------------------------
sse_read_exact:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.sre_lp:
    test    r13, r13
    jz      .sre_ok
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                             ; EINTR
    je      .sre_lp
    test    rax, rax
    jle     .sre_err
    add     r12, rax
    sub     r13, rax
    jmp     .sre_lp
.sre_ok:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.sre_err:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: sse_mmap_rw(rdi = size) -> rax = ptr or -1
; Raw SYS_mmap(NULL, size, PROT_RW, MAP_PRIV_ANON, -1, 0).
; ----------------------------------------------------------------------------
sse_mmap_rw:
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4096
    ja      .smr_err
    ret
.smr_err:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; Internal: sse_arena_alloc() -> eax = 0 OK, -1 err
; Lazily maps 1 MiB replica arena + 128 KiB proposal arena via SYS_mmap.
; ----------------------------------------------------------------------------
sse_arena_alloc:
    sub     rsp, 8
    cmp     qword [rel g_sse_replica_arena], 0
    jne     .saa_chk_prop
    mov     rdi, SSE_REPLICA_ARENA_BYTES
    call    sse_mmap_rw
    test    rax, rax
    js      .saa_fail
    mov     [rel g_sse_replica_arena], rax
.saa_chk_prop:
    cmp     qword [rel g_sse_prop_arena], 0
    jne     .saa_ok
    mov     rdi, SSE_PROP_ARENA_BYTES
    call    sse_mmap_rw
    test    rax, rax
    js      .saa_fail_rep
    mov     [rel g_sse_prop_arena], rax
.saa_ok:
    xor     eax, eax
    add     rsp, 8
    ret
.saa_fail_rep:
    mov     rdi, [rel g_sse_replica_arena]
    mov     rsi, SSE_REPLICA_ARENA_BYTES
    mov     eax, SYS_munmap
    syscall
    mov     qword [rel g_sse_replica_arena], 0
.saa_fail:
    mov     eax, -1
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; Internal: sse_arena_free() - Unmaps lazy replica & proposal SYS_mmap arenas
; ----------------------------------------------------------------------------
sse_arena_free:
    mov     rdi, [rel g_sse_prop_arena]
    test    rdi, rdi
    jz      .saf_rep
    mov     rsi, SSE_PROP_ARENA_BYTES
    mov     eax, SYS_munmap
    syscall
    mov     qword [rel g_sse_prop_arena], 0
.saf_rep:
    mov     rdi, [rel g_sse_replica_arena]
    test    rdi, rdi
    jz      .saf_done
    mov     rsi, SSE_REPLICA_ARENA_BYTES
    mov     eax, SYS_munmap
    syscall
    mov     qword [rel g_sse_replica_arena], 0
.saf_done:
    ret

; ----------------------------------------------------------------------------
; Internal: sse_popcnt6(edi = mask) -> eax = popcount(mask & 0x3F)
; Pure baseline x86-64 (no SSE4.2 POPCNT dependency).
; ----------------------------------------------------------------------------
sse_popcnt6:
    and     edi, 0x3F
    xor     eax, eax
.sp6_lp:
    test    edi, edi
    jz      .sp6_done
    lea     edx, [edi - 1]
    and     edi, edx
    inc     eax
    jmp     .sp6_lp
.sp6_done:
    ret

; ----------------------------------------------------------------------------
; Internal: sse_gpu1_submit_compute(rdi = pushbuf_va, rsi = num_dwords)
; Thread-safe direct GPU 1 GPFIFO submit — NEVER reads/writes g_active_gpu!
; Uses lightweight spinlock g_sse_gpu1_lock in case another caller shares GPU 1.
; ----------------------------------------------------------------------------
sse_gpu1_submit_compute:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sg1_ret
    push    r9
    push    r10
.sg1_acq:
    mov     eax, 1
    xchg    eax, [rel g_sse_gpu1_lock]
    test    eax, eax
    jz      .sg1_locked
    pause
    jmp     .sg1_acq
.sg1_locked:
    lea     r8, [rel g_gpu1]
    mov     rcx, [r8 + GPU_COMP_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK
    mov     rax, rsi
    shl     rax, 42
    mov     rdx, 1
    shl     rdx, 41
    or      rax, rdx
    or      rax, rdi
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COMP_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COMP_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     dword [r10 + GPFIFO_COMP_USERD + USERD_GPPUT], ecx
    sfence
    mov     r11, [r8 + GPU_MMIO_PTR]
    mov     eax, [r8 + GPU_TOKEN_COMP]
    mov     dword [r11 + USERMODE_DOORBELL_OFF], eax
    sfence
    mov     dword [rel g_sse_gpu1_lock], 0
    pop     r10
    pop     r9
.sg1_ret:
    ret

; ============================================================================
; 1. Cache-Line-Padded (64 B) Lock-Free SPSC Champion Ring (SSE_RING_CAP = 4)
; ============================================================================

; ----------------------------------------------------------------------------
; sse_ring_push(rdi = slot_hdr_ptr, rsi = code_ptr) -> eax = 0 OK, -1 full/bad
; Producer-only (GPU 1 worker). Issues sfence BEFORE publishing head!
; ----------------------------------------------------------------------------
sse_ring_push:
    test    rdi, rdi
    jz      .srp_err
    test    rsi, rsi
    jz      .srp_err
    mov     edx, [rdi + SSE_RHDR_N_SLOTS]
    cmp     edx, SSE_MAX_SLOTS
    ja      .srp_err

    mov     r8, [rel g_sse_ring_head]
    mov     r9, [rel g_sse_ring_tail]
    lfence
    mov     rax, r8
    sub     rax, r9
    cmp     rax, SSE_RING_CAP
    jae     .srp_err                            ; ring full

    push    rdi
    push    rsi
    mov     r10, rdi                            ; src hdr
    mov     r11, rsi                            ; src code

    mov     rax, r8
    and     rax, SSE_RING_MASK
    imul    rax, SSE_RING_SLOT_BYTES
    lea     rdi, [rel g_sse_ring_slots]
    add     rdi, rax                            ; dst slot base

    ; Copy 128 B header (16 qwords)
    mov     rsi, r10
    mov     ecx, (SSE_RING_HDR_BYTES >> 3)
    rep     movsq

    ; Copy n_slots * 16 B code (n_slots * 2 qwords)
    mov     rsi, r11
    mov     ecx, edx
    shl     ecx, 1
    rep     movsq

    ; Release fence before publishing incremented monotonic head
    sfence
    inc     r8
    mov     [rel g_sse_ring_head], r8
    pop     rsi
    pop     rdi
    xor     eax, eax
    ret
.srp_err:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; sse_ring_pop(rdi = out_hdr_ptr, rsi = out_code_ptr) -> eax = 1 popped, 0 empty
; Consumer-only (GPU 0 main thread). Issues lfence AFTER reading head!
; ----------------------------------------------------------------------------
sse_ring_pop:
    mov     r8, [rel g_sse_ring_tail]
    mov     r9, [rel g_sse_ring_head]
    cmp     r9, r8
    jbe     .srpop_empty
    lfence                                      ; acquire fence after reading head

    push    rbx
    mov     r10, rdi                            ; out_hdr_ptr (may be 0)
    mov     r11, rsi                            ; out_code_ptr (may be 0)

    mov     rax, r8
    and     rax, SSE_RING_MASK
    imul    rax, SSE_RING_SLOT_BYTES
    lea     rbx, [rel g_sse_ring_slots]
    add     rbx, rax                            ; src slot base

    mov     edx, [rbx + SSE_RHDR_N_SLOTS]
    cmp     edx, SSE_MAX_SLOTS
    jbe     .srpop_ns_ok
    mov     edx, SSE_MAX_SLOTS
.srpop_ns_ok:
    test    r10, r10
    jz      .srpop_code
    mov     rdi, r10
    mov     rsi, rbx
    mov     ecx, (SSE_RING_HDR_BYTES >> 3)
    rep     movsq
.srpop_code:
    test    r11, r11
    jz      .srpop_pub
    mov     rdi, r11
    lea     rsi, [rbx + SSE_RING_HDR_BYTES]
    mov     ecx, edx
    shl     ecx, 1
    rep     movsq
.srpop_pub:
    mfence                                      ; ensure all slot reads complete before tail store
    inc     r8
    mov     [rel g_sse_ring_tail], r8
    pop     rbx
    mov     eax, 1
    ret
.srpop_empty:
    xor     eax, eax
    ret

; ============================================================================
; 2. 16-Feature SM70 Schedule Descriptor + FP64 Ridge Surrogate (Pure SSE2)
; ============================================================================

; ----------------------------------------------------------------------------
; sse_extract_features(rdi = code_buf, esi = loop_start, edx = loop_end,
;                      rcx = out_f64_16)
; Extracts 16 normalized FP64 features over inclusive [loop_start..loop_end]:
;   f[0]  = 1.0 (bias)
;   f[1]  = mean_stall / 15.0
;   f[2]  = frac_stall_1
;   f[3]  = frac_stall_2_3
;   f[4]  = frac_stall_4_5
;   f[5]  = frac_stall_6_8
;   f[6]  = frac_stall_9_11
;   f[7]  = frac_stall_ge12
;   f[8]  = frac_yield               (hi[45] == 0)
;   f[9]  = frac_reuse_any           ((hi >> 58) & 0x7 != 0)
;   f[10] = frac_wait_any            ((hi >> 52) & 0x3F != 0)
;   f[11] = mean_wait_popcnt / 6.0
;   f[12] = distinct_bars / 6.0      (union of wr<6, rd<6, wait_mask)
;   f[13] = frac_bc3_same_bank       (3 non-RZ scalar regs sharing R%4 / R%2 bank)
;   f[14] = frac_hmma_step_stall1    (op12 == 0x236 && stall == 1)
;   f[15] = mean_ldg_to_wait_dist / 64.0
; ----------------------------------------------------------------------------
sse_extract_features:
    test    rcx, rcx
    jz      .sef_ret0
    ; Zero all 16 output doubles and set f[0] = 1.0
    xorpd   xmm0, xmm0
    xor     eax, eax
.sef_zlp:
    movsd   [rcx + rax*8], xmm0
    inc     eax
    cmp     eax, SSE_N_FEAT
    jl      .sef_zlp
    movsd   xmm0, [rel sse_f64_one]
    movsd   [rcx + 0], xmm0

    test    rdi, rdi
    jz      .sef_ret0
    test    esi, esi
    js      .sef_ret0
    cmp     edx, esi
    jl      .sef_ret0

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack locals (104 B -> 6 pushes + ret + 104 = 160 B, 16 B aligned):
    ;   [rsp+0]   sum_stall (u64)      [rsp+8]   sum_wait_pop (u64)
    ;   [rsp+16]  sum_ldg_dist (u64)   [rsp+24]  cnt_ldg_wait (u64)
    ;   [rsp+32]  cnt_s1 (u32)         [rsp+36]  cnt_s23 (u32)
    ;   [rsp+40]  cnt_s45 (u32)        [rsp+44]  cnt_s68 (u32)
    ;   [rsp+48]  cnt_s911 (u32)       [rsp+52]  cnt_sge12 (u32)
    ;   [rsp+56]  cnt_yield (u32)      [rsp+60]  cnt_reuse (u32)
    ;   [rsp+64]  cnt_wait_any (u32)   [rsp+68]  seen_bars (u32)
    ;   [rsp+72]  cnt_bc3 (u32)        [rsp+76]  cnt_hmma_s1 (u32)
    ;   [rsp+80..103] ldg_last_pos[6] (s32, init -1)
    sub     rsp, 104

    mov     r12, rdi                            ; code_buf
    mov     r13d, esi                           ; i = loop_start
    mov     r14d, edx                           ; loop_end (incl)
    mov     r15, rcx                            ; out_f64_16
    mov     ebp, edx
    sub     ebp, esi
    inc     ebp                                 ; N = loop_end - loop_start + 1

    ; Zero counters [rsp+0..79]
    xor     eax, eax
    mov     ecx, 10
    mov     rdi, rsp
    rep     stosq
    ; Init ldg_last_pos[0..5] = -1
    mov     eax, -1
    mov     ecx, 6
    lea     rdi, [rsp + 80]
    rep     stosd

.sef_lp:
    mov     eax, r13d
    shl     rax, 4
    mov     r8, [r12 + rax + 0]                 ; lo
    mov     r9, [r12 + rax + 8]                 ; hi

    ; stall = (hi >> 41) & 0xF
    mov     rax, r9
    shr     rax, 41
    and     eax, 0xF
    mov     ebx, eax                            ; ebx = stall
    add     [rsp + 0], rax                      ; sum_stall += stall

    ; Stall bucket classification
    cmp     ebx, 1
    je      .sef_b_s1
    cmp     ebx, 2
    jb      .sef_b_done                         ; stall == 0
    cmp     ebx, 3
    jbe     .sef_b_s23
    cmp     ebx, 5
    jbe     .sef_b_s45
    cmp     ebx, 8
    jbe     .sef_b_s68
    cmp     ebx, 11
    jbe     .sef_b_s911
    inc     dword [rsp + 52]                    ; cnt_sge12
    jmp     .sef_b_done
.sef_b_s1:
    inc     dword [rsp + 32]                    ; cnt_s1
    jmp     .sef_b_done
.sef_b_s23:
    inc     dword [rsp + 36]                    ; cnt_s23
    jmp     .sef_b_done
.sef_b_s45:
    inc     dword [rsp + 40]                    ; cnt_s45
    jmp     .sef_b_done
.sef_b_s68:
    inc     dword [rsp + 44]                    ; cnt_s68
    jmp     .sef_b_done
.sef_b_s911:
    inc     dword [rsp + 48]                    ; cnt_s911
.sef_b_done:

    ; f[8]: yield active when hi[45] == 0
    bt      r9, 45
    jc      .sef_no_yld
    inc     dword [rsp + 56]
.sef_no_yld:

    ; f[9]: reuse_any when ((hi >> 58) & 0x7) != 0 (Ra/Rb/Rc reuse bits)
    mov     rax, r9
    shr     rax, 58
    test    eax, 0x7
    jz      .sef_no_reuse
    inc     dword [rsp + 60]
.sef_no_reuse:

    ; wr_bar = (hi >> 46) & 7; rd_bar = (hi >> 49) & 7; wait_mask = (hi >> 52) & 0x3F
    mov     rax, r9
    shr     rax, 46
    mov     ecx, eax
    and     ecx, 7                              ; wr_bar
    cmp     ecx, 6
    jae     .sef_no_wbar
    mov     edx, 1
    shl     edx, cl
    or      [rsp + 68], edx
.sef_no_wbar:
    mov     r10d, ecx                           ; save wr_bar in r10d
    shr     rax, 3
    mov     ecx, eax
    and     ecx, 7                              ; rd_bar
    cmp     ecx, 6
    jae     .sef_no_rbar
    mov     edx, 1
    shl     edx, cl
    or      [rsp + 68], edx
.sef_no_rbar:
    shr     rax, 3
    and     eax, 0x3F                           ; wait_mask
    mov     r11d, eax                           ; save wait_mask in r11d
    test    r11d, r11d
    jz      .sef_no_wait
    inc     dword [rsp + 64]                    ; cnt_wait_any
    or      [rsp + 68], r11d                    ; seen_bars |= wait_mask
    mov     edi, r11d
    call    sse_popcnt6
    add     [rsp + 8], rax                      ; sum_wait_pop += popcnt(wait_mask)

    ; f[15] consumer side: measure distance from most recent LDG setting each waited bar
    xor     ecx, ecx
.sef_wdist_lp:
    bt      r11d, ecx
    jnc     .sef_wdist_nxt
    mov     edx, [rsp + 80 + rcx*4]
    test    edx, edx
    js      .sef_wdist_nxt
    mov     eax, r13d
    sub     eax, edx
    add     [rsp + 16], rax                     ; sum_ldg_dist += (i - ldg_last_pos[b])
    inc     qword [rsp + 24]                    ; cnt_ldg_wait++
    mov     dword [rsp + 80 + rcx*4], -1        ; consume first wait
.sef_wdist_nxt:
    inc     ecx
    cmp     ecx, 6
    jl      .sef_wdist_lp
.sef_no_wait:

    ; Opcode 12-bit dispatch (op12 = lo & 0xFFF)
    mov     eax, r8d
    and     eax, 0xFFF

    ; f[15] producer side: LDG (0x381 SM70 / 0x981 ext) with wr_bar < 6
    cmp     eax, 0x381
    je      .sef_is_ldg
    cmp     eax, 0x981
    jne     .sef_chk_hmma
.sef_is_ldg:
    cmp     r10d, 6
    jae     .sef_nxt
    mov     [rsp + 80 + r10*4], r13d            ; ldg_last_pos[wr_bar] = i
    jmp     .sef_nxt

.sef_chk_hmma:
    ; f[14]: HMMA.884 (0x236) with stall == 1
    cmp     eax, 0x236
    jne     .sef_chk_bc3
    cmp     ebx, 1
    jne     .sef_nxt
    inc     dword [rsp + 76]
    jmp     .sef_nxt

.sef_chk_bc3:
    ; f[13]: 3-scalar-reg-source ALU ops (Ra=lo[31:24], Rb=lo[39:32], Rc=hi[7:0])
    ; If Ra, Rb, Rc < 255 (non-RZ) and any distinct pair shares R%4 bank
    ; (note: by pigeonhole, 3 distinct regs sharing R%2 always share an R%4 pair!).
    cmp     eax, 0x210                          ; IADD3_R
    je      .sef_do_bc3
    cmp     eax, 0x212                          ; LOP3_R / LOP3_3R
    je      .sef_do_bc3
    cmp     eax, 0x216                          ; PRMT_R
    je      .sef_do_bc3
    cmp     eax, 0x219                          ; SHF_R
    je      .sef_do_bc3
    cmp     eax, 0x223                          ; FFMA_R
    je      .sef_do_bc3
    cmp     eax, 0x224                          ; IMAD_R
    je      .sef_do_bc3
    cmp     eax, 0x226                          ; IDP4A_S8
    je      .sef_do_bc3
    cmp     eax, 0x231                          ; HFMA2_R
    jne     .sef_nxt
.sef_do_bc3:
    mov     rax, r8
    shr     rax, 24
    movzx   ecx, al                             ; Ra
    shr     rax, 8
    movzx   edx, al                             ; Rb
    movzx   esi, r9b                            ; Rc = hi[7:0]
    cmp     ecx, 255
    je      .sef_nxt
    cmp     edx, 255
    je      .sef_nxt
    cmp     esi, 255
    je      .sef_nxt
    ; Distinct pair sharing R & 3 bank?
    cmp     ecx, edx
    je      .sef_bc_ac
    mov     eax, ecx
    xor     eax, edx
    test    eax, 3
    jz      .sef_bc_hit
.sef_bc_ac:
    cmp     ecx, esi
    je      .sef_bc_bc
    mov     eax, ecx
    xor     eax, esi
    test    eax, 3
    jz      .sef_bc_hit
.sef_bc_bc:
    cmp     edx, esi
    je      .sef_nxt
    mov     eax, edx
    xor     eax, esi
    test    eax, 3
    jnz     .sef_nxt
.sef_bc_hit:
    inc     dword [rsp + 72]

.sef_nxt:
    inc     r13d
    cmp     r13d, r14d
    jle     .sef_lp

    ; --- Normalize into 16 FP64 outputs via baseline SSE2 ---
    cvtsi2sd xmm7, ebp                          ; xmm7 = (double)N
    movsd   xmm6, [rel sse_f64_one]
    divsd   xmm6, xmm7                          ; xmm6 = 1.0 / N

    ; f[1] = sum_stall / (N * 15.0)
    cvtsi2sd xmm0, qword [rsp + 0]
    movsd   xmm1, xmm7
    mulsd   xmm1, [rel sse_f64_fifteen]
    divsd   xmm0, xmm1
    movsd   [r15 + 1*8], xmm0

    ; f[2..7] = stall bucket counts / N
    cvtsi2sd xmm0, dword [rsp + 32]
    mulsd   xmm0, xmm6
    movsd   [r15 + 2*8], xmm0
    cvtsi2sd xmm0, dword [rsp + 36]
    mulsd   xmm0, xmm6
    movsd   [r15 + 3*8], xmm0
    cvtsi2sd xmm0, dword [rsp + 40]
    mulsd   xmm0, xmm6
    movsd   [r15 + 4*8], xmm0
    cvtsi2sd xmm0, dword [rsp + 44]
    mulsd   xmm0, xmm6
    movsd   [r15 + 5*8], xmm0
    cvtsi2sd xmm0, dword [rsp + 48]
    mulsd   xmm0, xmm6
    movsd   [r15 + 6*8], xmm0
    cvtsi2sd xmm0, dword [rsp + 52]
    mulsd   xmm0, xmm6
    movsd   [r15 + 7*8], xmm0

    ; f[8] = frac_yield
    cvtsi2sd xmm0, dword [rsp + 56]
    mulsd   xmm0, xmm6
    movsd   [r15 + 8*8], xmm0

    ; f[9] = frac_reuse_any
    cvtsi2sd xmm0, dword [rsp + 60]
    mulsd   xmm0, xmm6
    movsd   [r15 + 9*8], xmm0

    ; f[10] = frac_wait_any
    cvtsi2sd xmm0, dword [rsp + 64]
    mulsd   xmm0, xmm6
    movsd   [r15 + 10*8], xmm0

    ; f[11] = mean_wait_popcnt / 6.0
    cvtsi2sd xmm0, qword [rsp + 8]
    movsd   xmm1, xmm7
    mulsd   xmm1, [rel sse_f64_six]
    divsd   xmm0, xmm1
    movsd   [r15 + 11*8], xmm0

    ; f[12] = distinct_bars / 6.0
    mov     edi, [rsp + 68]
    call    sse_popcnt6
    cvtsi2sd xmm0, eax
    divsd   xmm0, [rel sse_f64_six]
    movsd   [r15 + 12*8], xmm0

    ; Reload 1.0 / N (sse_popcnt6 preserves xmm6, reload defensively not needed)
    ; f[13] = frac_bc3_same_bank
    cvtsi2sd xmm0, dword [rsp + 72]
    mulsd   xmm0, xmm6
    movsd   [r15 + 13*8], xmm0

    ; f[14] = frac_hmma_step_stall1
    cvtsi2sd xmm0, dword [rsp + 76]
    mulsd   xmm0, xmm6
    movsd   [r15 + 14*8], xmm0

    ; f[15] = mean_ldg_to_wait_dist / 64.0 (0.0 if cnt_ldg_wait == 0)
    mov     rax, [rsp + 24]
    test    rax, rax
    jz      .sef_done
    cvtsi2sd xmm0, qword [rsp + 16]
    cvtsi2sd xmm1, rax
    mulsd   xmm1, [rel sse_f64_sixtyfour]
    divsd   xmm0, xmm1
    movsd   [r15 + 15*8], xmm0

.sef_done:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.sef_ret0:
    ret

; ----------------------------------------------------------------------------
; sse_ridge_reset() - Zero incremental XtX[16][16], Xty[16], w[16], n_obs
; ----------------------------------------------------------------------------
sse_ridge_reset:
    push    rdi
    xor     eax, eax
    lea     rdi, [rel g_sse_ridge_xtx]
    mov     ecx, (SSE_N_FEAT * SSE_N_FEAT)
    rep     stosq
    lea     rdi, [rel g_sse_ridge_xty]
    mov     ecx, SSE_N_FEAT
    rep     stosq
    lea     rdi, [rel g_sse_ridge_w]
    mov     ecx, SSE_N_FEAT
    rep     stosq
    mov     dword [rel g_sse_ridge_n_obs], 0
    mov     dword [rel g_sse_ridge_valid], 0
    pop     rdi
    ret

; ----------------------------------------------------------------------------
; sse_ridge_update(rdi = feat_f64_16, xmm0 = target_gain_bps)
; Incrementally accumulates XtX += x * x^T and Xty += x * y.
; Rejects NULL pointer, NaN, or |y| > 1e9.
; ----------------------------------------------------------------------------
sse_ridge_update:
    test    rdi, rdi
    jz      .sru_ret
    ucomisd xmm0, xmm0
    jp      .sru_ret                            ; reject NaN
    movapd  xmm1, xmm0
    andpd   xmm1, [rel sse_abs_mask_f64]
    ucomisd xmm1, [rel sse_f64_max_target]
    ja      .sru_ret                            ; reject Inf / extreme outlier

    lea     r8, [rel g_sse_ridge_xtx]
    lea     r9, [rel g_sse_ridge_xty]
    xor     ecx, ecx                            ; i = 0..15
.sru_i:
    movsd   xmm1, [rdi + rcx*8]                 ; xi
    movsd   xmm2, xmm1
    mulsd   xmm2, xmm0                          ; xi * y
    addsd   xmm2, [r9 + rcx*8]
    movsd   [r9 + rcx*8], xmm2

    mov     rax, rcx
    shl     rax, 4                              ; i * 16
    lea     r10, [r8 + rax*8]                   ; &XtX[i][0]
    xor     edx, edx                            ; j = 0..15
.sru_j:
    movsd   xmm2, [rdi + rdx*8]                 ; xj
    mulsd   xmm2, xmm1                          ; xi * xj
    addsd   xmm2, [r10 + rdx*8]
    movsd   [r10 + rdx*8], xmm2
    inc     edx
    cmp     edx, SSE_N_FEAT
    jl      .sru_j

    inc     ecx
    cmp     ecx, SSE_N_FEAT
    jl      .sru_i

    inc     dword [rel g_sse_ridge_n_obs]
.sru_ret:
    ret

; ----------------------------------------------------------------------------
; sse_ridge_solve() -> eax = 0 OK, -1 near-singular/NaN pivot (fail-safe)
; Pure SSE2 16x16 Gauss-Jordan with partial pivoting on (XtX + lambda*I) w = Xty
; with ridge diagonal lambda = 1.0. Never mutates g_sse_ridge_xtx / xty.
; ----------------------------------------------------------------------------
sse_ridge_solve:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    lea     r12, [rel g_sse_ridge_aug]          ; 16 x 17 f64
    lea     r13, [rel g_sse_ridge_xtx]          ; 16 x 16 f64
    lea     r14, [rel g_sse_ridge_xty]          ; 16 f64
    movsd   xmm7, [rel sse_f64_one]             ; lambda = 1.0

    ; Build augmented matrix [XtX + 1.0*I | Xty]
    xor     ecx, ecx                            ; row i = 0..15
.srs_copy_i:
    mov     rax, rcx
    imul    rax, SSE_RIDGE_AUG_COLS
    lea     r8, [r12 + rax*8]                   ; &aug[i][0]
    mov     rax, rcx
    shl     rax, 4
    lea     r9, [r13 + rax*8]                   ; &xtx[i][0]
    xor     edx, edx                            ; col j = 0..15
.srs_copy_j:
    movsd   xmm0, [r9 + rdx*8]
    cmp     edx, ecx
    jne     .srs_no_diag
    addsd   xmm0, xmm7                          ; + ridge lambda = 1.0
.srs_no_diag:
    movsd   [r8 + rdx*8], xmm0
    inc     edx
    cmp     edx, SSE_N_FEAT
    jl      .srs_copy_j
    movsd   xmm0, [r14 + rcx*8]
    movsd   [r8 + SSE_N_FEAT*8], xmm0
    inc     ecx
    cmp     ecx, SSE_N_FEAT
    jl      .srs_copy_i

    ; Gauss-Jordan elimination with partial pivoting across col = 0..15
    xor     ebx, ebx                            ; col = 0..15
.srs_col:
    mov     ebp, ebx                            ; piv_row = col
    mov     rax, rbx
    imul    rax, SSE_RIDGE_AUG_COLS
    add     rax, rbx
    movsd   xmm0, [r12 + rax*8]
    andpd   xmm0, [rel sse_abs_mask_f64]        ; max_abs

    lea     ecx, [ebx + 1]
.srs_piv_scan:
    cmp     ecx, SSE_N_FEAT
    jge     .srs_piv_found
    mov     rax, rcx
    imul    rax, SSE_RIDGE_AUG_COLS
    add     rax, rbx
    movsd   xmm1, [r12 + rax*8]
    andpd   xmm1, [rel sse_abs_mask_f64]
    ucomisd xmm1, xmm0
    jbe     .srs_piv_nxt
    movapd  xmm0, xmm1
    mov     ebp, ecx
.srs_piv_nxt:
    inc     ecx
    jmp     .srs_piv_scan

.srs_piv_found:
    ; Reject NaN or near-singular pivot (|piv| < 1e-12)
    ucomisd xmm0, xmm0
    jp      .srs_fail
    ucomisd xmm0, [rel sse_f64_eps_piv]
    jb      .srs_fail

    ; Row pointer r8 = &aug[col][0]
    mov     rax, rbx
    imul    rax, SSE_RIDGE_AUG_COLS
    lea     r8, [r12 + rax*8]

    ; Swap row col and row piv_row if distinct
    cmp     ebp, ebx
    je      .srs_no_swap
    mov     rax, rbp
    imul    rax, SSE_RIDGE_AUG_COLS
    lea     r9, [r12 + rax*8]
    xor     edx, edx
.srs_swap_lp:
    mov     r10, [r8 + rdx*8]
    mov     r11, [r9 + rdx*8]
    mov     [r8 + rdx*8], r11
    mov     [r9 + rdx*8], r10
    inc     edx
    cmp     edx, SSE_RIDGE_AUG_COLS
    jl      .srs_swap_lp
.srs_no_swap:

    ; Scale pivot row: inv_piv = 1.0 / aug[col][col]
    movsd   xmm1, [rel sse_f64_one]
    divsd   xmm1, [r8 + rbx*8]
    mov     edx, ebx
.srs_scale_lp:
    movsd   xmm0, [r8 + rdx*8]
    mulsd   xmm0, xmm1
    movsd   [r8 + rdx*8], xmm0
    inc     edx
    cmp     edx, SSE_RIDGE_AUG_COLS
    jl      .srs_scale_lp
    movsd   xmm0, [rel sse_f64_one]
    movsd   [r8 + rbx*8], xmm0

    ; Eliminate col from all other rows (0..15, row != col)
    xor     r15d, r15d                          ; row = 0..15
.srs_elim_row:
    cmp     r15d, ebx
    je      .srs_elim_nxt
    mov     rax, r15
    imul    rax, SSE_RIDGE_AUG_COLS
    lea     r9, [r12 + rax*8]                   ; &aug[row][0]
    movsd   xmm2, [r9 + rbx*8]                  ; factor = aug[row][col]
    xorpd   xmm3, xmm3
    ucomisd xmm2, xmm3
    jp      .srs_fail                           ; reject NaN factor immediately
    je      .srs_elim_nxt
    mov     edx, ebx
.srs_elim_k:
    movsd   xmm0, [r8 + rdx*8]
    mulsd   xmm0, xmm2
    movsd   xmm1, [r9 + rdx*8]
    subsd   xmm1, xmm0
    movsd   [r9 + rdx*8], xmm1
    inc     edx
    cmp     edx, SSE_RIDGE_AUG_COLS
    jl      .srs_elim_k
    movsd   [r9 + rbx*8], xmm3                  ; exact 0.0
.srs_elim_nxt:
    inc     r15d
    cmp     r15d, SSE_N_FEAT
    jl      .srs_elim_row

    inc     ebx
    cmp     ebx, SSE_N_FEAT
    jl      .srs_col

    ; Validate all 16 resulting weights are finite before committing
    xor     ecx, ecx
.srs_chk_lp:
    mov     rax, rcx
    imul    rax, SSE_RIDGE_AUG_COLS
    movsd   xmm0, [r12 + rax*8 + SSE_N_FEAT*8]
    ucomisd xmm0, xmm0
    jp      .srs_fail
    inc     ecx
    cmp     ecx, SSE_N_FEAT
    jl      .srs_chk_lp

    ; Commit solution into g_sse_ridge_w[0..15]
    lea     r10, [rel g_sse_ridge_w]
    xor     ecx, ecx
.srs_store_lp:
    mov     rax, rcx
    imul    rax, SSE_RIDGE_AUG_COLS
    movsd   xmm0, [r12 + rax*8 + SSE_N_FEAT*8]
    movsd   [r10 + rcx*8], xmm0
    inc     ecx
    cmp     ecx, SSE_N_FEAT
    jl      .srs_store_lp

    mov     dword [rel g_sse_ridge_valid], 1
    xor     eax, eax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.srs_fail:
    mov     eax, -1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; sse_ridge_predict(rdi = feat_f64_16) -> xmm0 = predicted gain_bps (FP64)
; Returns 0.0 when pointer is NULL or surrogate not yet solved.
; ----------------------------------------------------------------------------
sse_ridge_predict:
    xorpd   xmm0, xmm0
    test    rdi, rdi
    jz      .srpr_ret
    cmp     dword [rel g_sse_ridge_valid], 0
    je      .srpr_ret
    lea     r8, [rel g_sse_ridge_w]
    xor     ecx, ecx
.srpr_lp:
    movsd   xmm1, [r8 + rcx*8]
    mulsd   xmm1, [rdi + rcx*8]
    addsd   xmm0, xmm1
    inc     ecx
    cmp     ecx, SSE_N_FEAT
    jl      .srpr_lp
.srpr_ret:
    ret

; ============================================================================
; 3. 16-Replica Parallel Tempering + Pure SSE2 [3/3] Pade exp(x) (Zero libm!)
; ============================================================================

; ----------------------------------------------------------------------------
; sse_fast_exp_f64(xmm0 = x) -> xmm0 = exp(x)
; Range reduction x = k*ln(2) + r (|r| <= ln(2)/2) + [3/3] Pade rational:
;   exp(r) ~= (120 + 60r + 12r^2 + r^3) / (120 - 60r + 12r^2 - r^3)
; Max relative error < 6e-9 on [-708, +708]; NaN -> 0.0 (fail-closed).
; ----------------------------------------------------------------------------
sse_fast_exp_f64:
    ucomisd xmm0, xmm0
    jp      .sfe_zero                           ; NaN -> 0.0
    ucomisd xmm0, [rel sse_f64_exp_lo]
    jbe     .sfe_zero
    ucomisd xmm0, [rel sse_f64_exp_hi]
    jae     .sfe_cap

    ; t = x * (1 / ln2); k = round_nearest(t) without touching MXCSR
    movsd   xmm1, xmm0
    mulsd   xmm1, [rel sse_f64_inv_ln2]
    xorpd   xmm2, xmm2
    ucomisd xmm1, xmm2
    jb      .sfe_neg
    addsd   xmm1, [rel sse_f64_half]
    jmp     .sfe_cvt
.sfe_neg:
    addsd   xmm1, [rel sse_f64_neg_half]
.sfe_cvt:
    cvttsd2si rax, xmm1                         ; k in [-1021..+1021]
    cvtsi2sd xmm1, rax                          ; (double)k
    mulsd   xmm1, [rel sse_f64_ln2]
    subsd   xmm0, xmm1                          ; r = x - k * ln(2)

    ; r2 = r*r, r3 = r2*r
    movsd   xmm1, xmm0
    mulsd   xmm1, xmm0                          ; r2
    movsd   xmm2, xmm1
    mulsd   xmm2, xmm0                          ; r3

    ; even = 120 + 12*r2
    movsd   xmm3, xmm1
    mulsd   xmm3, [rel sse_f64_twelve]
    addsd   xmm3, [rel sse_f64_onetwenty]

    ; odd = 60*r + r3
    movsd   xmm4, xmm0
    mulsd   xmm4, [rel sse_f64_sixty]
    addsd   xmm4, xmm2

    ; er = (even + odd) / (even - odd)
    movsd   xmm0, xmm3
    addsd   xmm0, xmm4
    subsd   xmm3, xmm4
    divsd   xmm0, xmm3

    ; Multiply by 2^k via IEEE-754 exponent ((k + 1023) << 52)
    add     rax, 1023
    shl     rax, 52
    movq    xmm1, rax
    mulsd   xmm0, xmm1
    ret
.sfe_zero:
    xorpd   xmm0, xmm0
    ret
.sfe_cap:
    movsd   xmm0, [rel sse_f64_exp_cap]
    ret

; ----------------------------------------------------------------------------
; Internal: sse_rng_uniform_f64() -> xmm0 in [0.0, 1.0)
; ----------------------------------------------------------------------------
sse_rng_uniform_f64:
    sub     rsp, 8
    call    ssm_rng_next
    shr     rax, 11                             ; 53-bit unsigned mantissa
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rel sse_f64_inv_2p53]
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; sse_pt_init(rdi = gold_host_buf, esi = kid, edx = n_slots, rcx = gold_ns)
;   -> eax = 0 OK, -1 err
; Seeds all 16 parallel-tempering replicas inside lazy g_sse_replica_arena.
; ----------------------------------------------------------------------------
sse_pt_init:
    test    rdi, rdi
    jz      .spi_err
    cmp     edx, SSE_MAX_SLOTS
    ja      .spi_err
    test    edx, edx
    jz      .spi_err
    mov     r8, [rel g_sse_replica_arena]
    test    r8, r8
    jz      .spi_err

    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi                            ; gold_host_buf
    mov     r13d, edx                           ; n_slots
    mov     r14, rcx                            ; gold_ns (0 -> 1 placeholder)
    test    r14, r14
    jnz     .spi_gok
    mov     r14, 1
.spi_gok:
    mov     [rel g_sse_pt_kid], esi
    mov     [rel g_sse_pt_n_slots], edx
    mov     [rel g_sse_pt_gold_ns], r14
    mov     qword [rel g_sse_pt_swaps_tried], 0
    mov     qword [rel g_sse_pt_swaps_acc], 0
    mov     qword [rel g_sse_pt_step], 0

    xor     ebx, ebx                            ; k = 0..15
.spi_lp:
    mov     rax, rbx
    shl     rax, 16                             ; k * 65536 (SSW_SLOT_BYTES)
    add     rax, [rel g_sse_replica_arena]
    lea     r9, [rel g_sse_pt_ptrs]
    mov     [r9 + rbx*8], rax

    ; Copy golden bytecode into replica k
    mov     rdi, rax
    mov     rsi, r12
    mov     ecx, r13d
    shl     ecx, 1                              ; qwords = n_slots * 2
    rep     movsq

    lea     r9, [rel g_sse_pt_cur_ns]
    mov     [r9 + rbx*8], r14
    lea     r9, [rel g_sse_pt_best_ns]
    mov     [r9 + rbx*8], r14
    lea     r9, [rel sse_pt_beta_table]
    mov     rax, [r9 + rbx*8]
    lea     r9, [rel g_sse_pt_beta]
    mov     [r9 + rbx*8], rax

    inc     ebx
    cmp     ebx, SSE_N_REPLICAS
    jl      .spi_lp

    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    xor     eax, eax
    ret
.spi_err:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; sse_pt_try_swap(edi = k) -> eax = 1 swapped, 0 rejected
; Attempts Metropolis-Hastings replica exchange between replicas k and k+1
; (0 <= k <= 14) using O(1) pointer swap on g_sse_pt_ptrs.
;   log_acc = (beta[k] - beta[k+1]) * (E[k] - E[k+1])
;   where E[i] = (cur_ns[i] - gold_ns) * 100.0 / gold_ns.
; ----------------------------------------------------------------------------
sse_pt_try_swap:
    cmp     edi, (SSE_N_REPLICAS - 1)
    jae     .spts_rej0
    push    rbx
    sub     rsp, 16                             ; save log_acc across RNG call (16B aligned)
    mov     ebx, edi
    inc     qword [rel g_sse_pt_swaps_tried]

    mov     rax, [rel g_sse_pt_gold_ns]
    test    rax, rax
    jnz     .spts_gok
    mov     rax, 1
.spts_gok:
    cvtsi2sd xmm3, rax                          ; gold_ns

    lea     r8, [rel g_sse_pt_cur_ns]
    mov     rcx, [r8 + rbx*8]                   ; cur_ns[k]
    mov     rdx, [r8 + rbx*8 + 8]               ; cur_ns[k+1]
    cmp     rdx, rcx
    jbe     .spts_do_swap                       ; hotter replica <= colder -> always accept!

    ; E[k] - E[k+1] = (cur_ns[k] - cur_ns[k+1]) * 100.0 / gold_ns  (< 0)
    sub     rcx, rdx                            ; signed negative delta_ns
    cvtsi2sd xmm0, rcx
    mulsd   xmm0, [rel sse_f64_hundred]
    divsd   xmm0, xmm3

    lea     r9, [rel g_sse_pt_beta]
    movsd   xmm1, [r9 + rbx*8]                  ; beta[k]
    subsd   xmm1, [r9 + rbx*8 + 8]              ; beta[k] - beta[k+1] (> 0)
    mulsd   xmm0, xmm1                          ; log_acc (< 0)
    call    sse_fast_exp_f64
    movsd   [rsp + 0], xmm0                     ; prob = exp(log_acc)

    call    sse_rng_uniform_f64                 ; u in [0, 1)
    ucomisd xmm0, [rsp + 0]
    jae     .spts_rej

.spts_do_swap:
    ; O(1) pointer swap + cur_ns swap (zero 64 KiB memcpy!)
    lea     r8, [rel g_sse_pt_ptrs]
    mov     rax, [r8 + rbx*8]
    mov     rcx, [r8 + rbx*8 + 8]
    mov     [r8 + rbx*8], rcx
    mov     [r8 + rbx*8 + 8], rax

    lea     r8, [rel g_sse_pt_cur_ns]
    mov     rax, [r8 + rbx*8]
    mov     rcx, [r8 + rbx*8 + 8]
    mov     [r8 + rbx*8], rcx
    mov     [r8 + rbx*8 + 8], rax

    inc     qword [rel g_sse_pt_swaps_acc]
    mov     eax, 1
    add     rsp, 16
    pop     rbx
    ret
.spts_rej:
    xor     eax, eax
    add     rsp, 16
    pop     rbx
    ret
.spts_rej0:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; sse_pt_select_proposal(edi = replica_idx, rsi = golden_buf, edx = n_slots,
;                        ecx = loop_start, r8d = loop_end, r9d = op_mask)
;   -> rax = ptr to winning proposal (g_sse_prop_arena + SSW_SLOT_BYTES) or 0,
;      edx = winning mutator op kind (1..4).
; Generates up to 8 proposals, checks ssv_verify_pair(..., SSV_MODE_ALL) and
; !ssj_ban_contains(sha256), and picks the top sse_ridge_predict scorer once
; g_sse_ridge_n_obs >= SSE_RIDGE_MIN_OBS (24).
; ----------------------------------------------------------------------------
sse_pt_select_proposal:
    cmp     edi, SSE_N_REPLICAS
    jae     .spsp_none0
    cmp     qword [rel g_sse_prop_arena], 0
    je      .spsp_none0
    cmp     qword [rel g_sse_replica_arena], 0
    je      .spsp_none0

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (216 B -> 6 pushes + ret + 216 = 272 B, 16 B aligned):
    ;   [rsp+0..127]   tmp_feat[16] (f64)
    ;   [rsp+128..159] tmp_sha[32]
    ;   [rsp+160]      best_score (f64)
    ;   [rsp+168]      replica_code_ptr (u64)
    ;   [rsp+176]      golden_buf (u64)
    ;   [rsp+184]      n_slots (u32)    [rsp+188] loop_start (u32)
    ;   [rsp+192]      loop_end (u32)   [rsp+196] op_mask (u32)
    ;   [rsp+200]      have_best (u32)  [rsp+204] use_ridge (u32)
    ;   [rsp+208]      cur_op (u32)
    sub     rsp, 216

    mov     eax, edi
    lea     r10, [rel g_sse_pt_ptrs]
    mov     rax, [r10 + rax*8]
    mov     [rsp + 168], rax
    mov     [rsp + 176], rsi
    mov     [rsp + 184], edx
    mov     [rsp + 188], ecx
    mov     [rsp + 192], r8d
    mov     [rsp + 196], r9d
    mov     dword [rsp + 200], 0
    mov     dword [rel g_sse_best_prop_op], 0
    mov     rax, [rel sse_f64_neg_inf]
    mov     [rsp + 160], rax

    xor     eax, eax
    cmp     dword [rel g_sse_ridge_n_obs], SSE_RIDGE_MIN_OBS
    jb      .spsp_ur_set
    cmp     dword [rel g_sse_ridge_valid], 0
    je      .spsp_ur_set
    mov     eax, 1
.spsp_ur_set:
    mov     [rsp + 204], eax

    mov     r12, [rel g_sse_prop_arena]         ; tmp_prop_buf
    lea     r13, [r12 + SSW_SLOT_BYTES]         ; best_prop_buf
    xor     ebx, ebx                            ; proposal p = 0..7
.spsp_lp:
    cmp     ebx, SSE_N_PROPOSALS
    jge     .spsp_done

    mov     rdi, [rsp + 168]                    ; replica current bytecode
    mov     rsi, r12                            ; tmp_prop_buf
    mov     edx, [rsp + 184]                    ; n_slots
    mov     ecx, [rsp + 188]                    ; loop_start
    mov     r8d, [rsp + 192]                    ; loop_end
    mov     r9d, [rsp + 196]                    ; op_mask
    call    ssm_mutate_candidate
    test    eax, eax
    jle     .spsp_nxt
    mov     [rsp + 208], eax                    ; op kind 1..4

    ; Legal check against immutable golden bytecode (all Volta laws)
    mov     rdi, [rsp + 176]
    mov     rsi, r12
    mov     edx, [rsp + 184]
    mov     ecx, SSV_MODE_ALL
    call    ssv_verify_pair
    test    eax, eax
    jz      .spsp_leg_ok
    inc     qword [rel g_sse_reject_legal]
    jmp     .spsp_nxt
.spsp_leg_ok:

    ; Compute SHA-256 and check permanent ban list
    mov     rdi, r12
    mov     esi, [rsp + 184]
    shl     rsi, 4                              ; n_slots * 16 bytes
    lea     rdx, [rsp + 128]
    call    vis_sha256
    lea     rdi, [rsp + 128]
    call    ssj_ban_contains
    test    eax, eax
    jz      .spsp_not_ban
    inc     qword [rel g_sse_reject_ban]
    jmp     .spsp_nxt
.spsp_not_ban:

    ; Extract 16 SM70 schedule features
    mov     rdi, r12
    mov     esi, [rsp + 188]
    mov     edx, [rsp + 192]
    mov     rcx, rsp                            ; tmp_feat[16]
    call    sse_extract_features

    cmp     dword [rsp + 204], 0
    je      .spsp_take                          ; cold-start (<24 obs): take first legal candidate

    mov     rdi, rsp
    call    sse_ridge_predict                   ; xmm0 = score
    cmp     dword [rsp + 200], 0
    je      .spsp_take_score
    ucomisd xmm0, [rsp + 160]
    jbe     .spsp_nxt
.spsp_take_score:
    movsd   [rsp + 160], xmm0
.spsp_take:
    ; Copy tmp_prop_buf -> best_prop_buf, save sha, features, op
    mov     rdi, r13
    mov     rsi, r12
    mov     ecx, [rsp + 184]
    shl     ecx, 1
    rep     movsq

    lea     rdi, [rel g_sse_best_prop_sha]
    lea     rsi, [rsp + 128]
    mov     ecx, 4
    rep     movsq

    lea     rdi, [rel g_sse_best_prop_feat]
    mov     rsi, rsp
    mov     ecx, SSE_N_FEAT
    rep     movsq

    mov     eax, [rsp + 208]
    mov     [rel g_sse_best_prop_op], eax
    mov     dword [rsp + 200], 1

    cmp     dword [rsp + 204], 0
    je      .spsp_done                          ; fast bootstrap exit on cold-start
.spsp_nxt:
    inc     ebx
    jmp     .spsp_lp

.spsp_done:
    cmp     dword [rsp + 200], 0
    je      .spsp_none
    mov     rax, r13
    mov     edx, [rel g_sse_best_prop_op]
    add     rsp, 216
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.spsp_none:
    xor     eax, eax
    xor     edx, edx
    add     rsp, 216
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.spsp_none0:
    xor     eax, eax
    xor     edx, edx
    ret

; ============================================================================
; 4. 6-round Interleaved ABBA Hardware-Timestamp Evaluation on GPU 1
; ============================================================================

; ----------------------------------------------------------------------------
; sse_sort_u64(rdi = arr_u64, esi = count) - In-place ascending insertion sort
; ----------------------------------------------------------------------------
sse_sort_u64:
    cmp     esi, 2
    jl      .ssu_done
    mov     ecx, 1                              ; i = 1..count-1
.ssu_outer:
    cmp     ecx, esi
    jge     .ssu_done
    mov     rax, [rdi + rcx*8]                  ; key = arr[i]
    lea     rdx, [rcx - 1]                      ; j = i - 1 (signed 64-bit!)
.ssu_inner:
    test    rdx, rdx
    js      .ssu_ins
    mov     r8, [rdi + rdx*8]
    cmp     r8, rax
    jbe     .ssu_ins
    mov     [rdi + rdx*8 + 8], r8
    dec     rdx
    jmp     .ssu_inner
.ssu_ins:
    mov     [rdi + rdx*8 + 8], rax
    inc     ecx
    jmp     .ssu_outer
.ssu_done:
    ret

; ----------------------------------------------------------------------------
; sse_compute_abba_stats(rdi = gold_12_u64, rsi = cand_12_u64, rdx = out_res)
;   -> eax = 0 OK, -1 if gold_med == 0 or NULL
; Computes paired A/A gold spread noise floor across the 6 ABBA rounds FIRST,
; then sorts gold[12] and cand[12] via sse_sort_u64 for overflow-safe medians.
; ----------------------------------------------------------------------------
sse_compute_abba_stats:
    test    rdi, rdi
    jz      .scas_err0
    test    rsi, rsi
    jz      .scas_err0
    test    rdx, rdx
    jz      .scas_err0

    push    rbx
    push    r12
    push    r13
    ; Stack (48 B for pair_diff[6] u64; 3 pushes + ret + 48 = 80 B, 16 B aligned)
    sub     rsp, 48
    mov     r12, rdi                            ; gold_12
    mov     r13, rsi                            ; cand_12
    mov     rbx, rdx                            ; out_res (SSE_ABBA_RES)

    ; 1. Compute within-round paired gold spreads |gold[2*r] - gold[2*r+1]|
    xor     ecx, ecx
.scas_pair_lp:
    mov     eax, ecx
    shl     eax, 1
    mov     r8, [r12 + rax*8]
    mov     r9, [r12 + rax*8 + 8]
    sub     r8, r9
    jnc     .scas_abs_ok
    neg     r8
.scas_abs_ok:
    mov     [rsp + rcx*8], r8
    inc     ecx
    cmp     ecx, SSE_ABBA_ROUNDS
    jl      .scas_pair_lp

    ; Sort pair_diff[0..5] -> median = avg(d[2], d[3])
    mov     rdi, rsp
    mov     esi, SSE_ABBA_ROUNDS
    call    sse_sort_u64

    ; Sort gold[0..11] and cand[0..11]
    mov     rdi, r12
    mov     esi, SSE_ABBA_SAMPLES
    call    sse_sort_u64
    mov     rdi, r13
    mov     esi, SSE_ABBA_SAMPLES
    call    sse_sort_u64

    ; Overflow-safe medians of 12 elements: a + ((b - a) >> 1)
    mov     r8, [r12 + 5*8]
    mov     rax, [r12 + 6*8]
    sub     rax, r8
    shr     rax, 1
    add     r8, rax                             ; r8 = gold_med
    test    r8, r8
    jz      .scas_err

    mov     r9, [r13 + 5*8]
    mov     rax, [r13 + 6*8]
    sub     rax, r9
    shr     rax, 1
    add     r9, rax                             ; r9 = cand_med

    mov     [rbx + SSE_AR_GOLD_MED_NS], r8
    mov     [rbx + SSE_AR_CAND_MED_NS], r9

    ; Signed gain_bps = ((gold_med - cand_med) * 10000) / gold_med
    ; Guard against #DE overflow if cand_med >> gold_med or gold_med >= 2^62
    mov     rax, 0x3FFFFFFFFFFFFFFF
    cmp     r8, rax
    ja      .scas_err
    mov     rax, r8
    mov     rcx, 101
    mul     rcx                                 ; rdx:rax = gold_med * 101
    test    rdx, rdx
    jnz     .scas_do_gain
    cmp     r9, rax
    jbe     .scas_do_gain
    mov     eax, -1000000
    jmp     .scas_g_store
.scas_do_gain:
    mov     rax, r8
    sub     rax, r9                             ; signed delta_ns
    mov     rcx, 10000
    imul    rcx                                 ; rdx:rax = delta_ns * 10000 (128-bit signed)
    idiv    r8                                  ; rax = gain_bps (signed)
    ; Clamp to s32 range [-1000000, +1000000]
    cmp     rax, 1000000
    jle     .scas_g_hi_ok
    mov     rax, 1000000
.scas_g_hi_ok:
    cmp     rax, -1000000
    jge     .scas_g_store
    mov     rax, -1000000
.scas_g_store:
    mov     [rbx + SSE_AR_GAIN_BPS], eax

    ; Unsigned aa_noise_bps = (med_pair_diff * 10000) / gold_med
    mov     r10, [rsp + 2*8]
    mov     rax, [rsp + 3*8]
    sub     rax, r10
    shr     rax, 1
    add     r10, rax                            ; med_pair_diff
    mov     rax, r10
    mov     rcx, 10000
    mul     rcx                                 ; rdx:rax = med_pair_diff * 10000
    cmp     rdx, r8
    jae     .scas_n_cap                         ; prevent #DE if quotient >= 2^64
    div     r8                                  ; rax = aa_noise_bps
    cmp     rax, 1000000
    jbe     .scas_n_ok
.scas_n_cap:
    mov     rax, 1000000
.scas_n_ok:
    mov     [rbx + SSE_AR_AA_NOISE_BPS], eax

    xor     eax, eax
    add     rsp, 48
    pop     r13
    pop     r12
    pop     rbx
    ret
.scas_err:
    mov     eax, -1
    add     rsp, 48
    pop     r13
    pop     r12
    pop     rbx
    ret
.scas_err0:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; sse_should_promote(edi = gain_bps [s32], esi = aa_noise_bps [u32],
;                    edx = cmp_rc [s32], ecx = is_banned [u32]) -> eax = 1/0
; Enforces ALL 4 gates:
;   1. cmp_rc == 0 (exact 0-ULP bitwise match)
;   2. is_banned == 0 (!ssj_ban_contains)
;   3. gain_bps >= g_spec_sass_min_gain_bps (default 50 bps)
;   4. gain_bps >= 3 * aa_noise_bps (measured gold-pair A/A spread)
; ----------------------------------------------------------------------------
sse_should_promote:
    test    edx, edx
    jnz     .ssp_rej
    test    ecx, ecx
    jnz     .ssp_rej
    cmp     edi, [rel g_spec_sass_min_gain_bps]
    jl      .ssp_rej
    mov     eax, esi                            ; zero-extend u32 aa_noise_bps to rax
    imul    rax, SSE_NOISE_MULT                 ; 3 * aa_noise_bps in 64-bit (no overflow)
    movsxd  r8, edi                             ; sign-extend gain_bps
    cmp     r8, rax
    jl      .ssp_rej
    mov     eax, 1
    ret
.ssp_rej:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: sse_prepare_gpu1_qmd(rdi = dst_qslot_va, rsi = src_qslot_ptr,
;                                rdx = prog_va, rcx = y_out_va, r8 = desc)
; Clones 1024 B QSLOT (256 B QMDv02_02 + 768 B cbuf0), strips DEP_LINK so the
; QMD executes standalone on GPU 1, enables 4-word RELEASE0 timestamp at
; g_sse_ctrl_va + SSE_CTRL_TS_END_OFF, rebinds cbuf0 (dw32/dw33), keeps all
; GPU 0 immutable weights over NVLink P2P (GPU_ALLOC_PEER, 0 MiB weight copy!),
; redirects y_out (and optional x_stage) into g_ssj_stage_va.
; ----------------------------------------------------------------------------
sse_prepare_gpu1_qmd:
    push    rbx
    push    r12
    mov     rbx, rdi                            ; dst QMD VA
    mov     r12, r8                             ; SSE_EVAL_DESC*

    ; Copy full 1024 B QSLOT (128 qwords)
    push    rcx
    push    rdx
    mov     ecx, (QSLOT_STRIDE >> 3)
    rep     movsq
    pop     rdx                                 ; prog_va
    pop     rcx                                 ; y_out_va

    ; Strip DEPENDENT_QMD chain link & enable RELEASE0 4-word timestamp
    mov     eax, [rbx + 4*4]
    and     eax, (~QMD_DW4_DEP_LINK & 0xFFFFFFFF)
    or      eax, QMD_DW4_REL0_EN
    mov     [rbx + 4*4], eax
    mov     dword [rbx + QMD_DEP0_PTR_OFF], 0
    or      dword [rbx + 5*4], (QMD_DW5_INVALIDATE | QMD_DW5_INV_CONST)

    ; Configure RELEASE0 4-word hardware timestamp -> g_sse_ctrl_va + SSE_CTRL_TS_END_OFF
    mov     r9, [rel g_sse_ctrl_va]
    add     r9, SSE_CTRL_TS_END_OFF
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], r9d
    shr     r9, 32
    and     r9d, 0xFF
    or      r9d, QMD_REL0_STRUCT_4W
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], r9d
    mov     dword [rbx + QMD_REL0_PAYLOAD_OFF], 1

    ; Set SYSMEMBAR so L1 flushes before RELEASE0 4W timestamp & comparator read
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR

    ; Rebind CONSTANT_BUFFER_0 (dw32..dw33) to dst_qslot_va + 0x100 (768 B) + inv bit
    lea     r9, [rbx + SSE_CBUF0_OFF]
    mov     [rbx + 32*4], r9d
    mov     rax, r9
    shr     rax, 32
    and     eax, 0x1FFFF
    or      eax, ((0x30 << 19) | QMD_DW33_CBUF0_INV)
    mov     [rbx + 33*4], eax

    ; Bind 49-bit PROGRAM_ADDRESS (dw48..dw49, offset +192)
    mov     rax, SSW_VA49_MASK
    and     rdx, rax
    mov     [rbx + SSW_QMD_PROG_ADDR_OFF], rdx

    ; Redirect output buffer pointer inside cloned cbuf0 (never touch GPU 0 live acts!)
    test    rcx, rcx
    jz      .spq_chk_x
    mov     eax, [r12 + SSE_ED_Y_C0_OFF]
    test    eax, eax
    jnz     .spq_yoff_ok
    mov     eax, 0x160                          ; default cbuf0 output VA offset
.spq_yoff_ok:
    cmp     eax, (0x300 - 8)
    ja      .spq_chk_x
    mov     [r9 + rax], rcx
.spq_chk_x:
    ; Redirect all non-weight cbuf0 pointers into GPU 1 peer-mapped staging/aux slabs
    ; so GPU 1 NEVER dereferences unmapped GPU 0 G_ACT_VA / g_tp1_scratch_va / G_ST_VA!
    ; (Immutable weight pointers remain pointing directly at GPU 0 GPU_ALLOC_PEER slabs.)
    mov     r10, [rel g_ssj_stage_va]
    test    r10, r10
    jz      .spq_opt_x
    mov     eax, [r12 + SSE_ED_KID]
    cmp     eax, SSW_KID_GDN_B8
    je      .spq_redir_gdn

    ; GEMV / SwiGLU / GEMM: X at +0x170, state_256b at +0x178
    lea     rdx, [r10 + SSE_STAGE_X_OFF]
    mov     [r9 + 0x170], rdx
    cmp     qword [r9 + 0x178], 0
    je      .spq_chk_sub
    lea     rdx, [r10 + SSE_STAGE_AUX_OFF]
    mov     [r9 + 0x178], rdx
.spq_chk_sub:
    cmp     eax, SSW_KID_I3_BM32
    je      .spq_redir_multi
    cmp     eax, SSW_KID_VFP6_BM32
    je      .spq_redir_multi
    cmp     eax, SSW_KID_GEMM_I3
    jae     .spq_redir_gemm
    jmp     .spq_opt_x

.spq_redir_multi:
    cmp     qword [r9 + 0x1a8], 0
    je      .spq_rm_y2
    lea     rdx, [r10 + SSE_STAGE_Y1_AUX_OFF]
    mov     [r9 + 0x1a8], rdx
.spq_rm_y2:
    cmp     qword [r9 + 0x1c0], 0
    je      .spq_opt_x
    lea     rdx, [r10 + SSE_STAGE_Y2_AUX_OFF]
    mov     [r9 + 0x1c0], rdx
    jmp     .spq_opt_x

.spq_redir_gemm:
    mov     r11, [rel g_sse_aux_va]
    test    r11, r11
    jz      .spq_rg_fb
    lea     rdx, [r11 + SSE_AUX_GEMM_SK_OFF]
    mov     [r9 + 0x198], rdx
    lea     rdx, [r11 + SSE_AUX_GEMM_HD_OFF]
    mov     [r9 + 0x1a0], rdx
    jmp     .spq_rg_ctr
.spq_rg_fb:
    lea     rdx, [r10 + SSE_STAGE_Y1_AUX_OFF]
    mov     [r9 + 0x198], rdx
    lea     rdx, [r10 + SSE_STAGE_Y2_AUX_OFF]
    mov     [r9 + 0x1a0], rdx
.spq_rg_ctr:
    lea     rdx, [r10 + SSE_STAGE_SK_CTR_OFF]
    mov     [r9 + 0x1a8], rdx
    cmp     eax, SSW_KID_GEMM_I3_SWI
    jne     .spq_rg_y1
    mov     qword [r9 + 0x1c0], 0               ; disable cross-GPU SP-TP wait flag
    jmp     .spq_opt_x
.spq_rg_y1:
    mov     qword [r9 + 0x1e8], 0               ; disable cross-GPU SP-TP wait flag
    cmp     qword [r9 + 0x1c0], 0
    je      .spq_rg_y2
    mov     r11, [rel g_sse_aux_va]
    test    r11, r11
    jz      .spq_rg_y1fb
    lea     rdx, [r11 + SSE_AUX_GEMM_Y1_OFF]
    mov     [r9 + 0x1c0], rdx
    jmp     .spq_rg_y2
.spq_rg_y1fb:
    lea     rdx, [r10 + SSE_STAGE_Y1_AUX_OFF]
    mov     [r9 + 0x1c0], rdx
.spq_rg_y2:
    cmp     qword [r9 + 0x1d8], 0
    je      .spq_opt_x
    mov     r11, [rel g_sse_aux_va]
    test    r11, r11
    jz      .spq_opt_x
    lea     rdx, [r11 + SSE_AUX_GEMM_Y1_OFF + 0x200000]
    mov     [r9 + 0x1d8], rdx
    jmp     .spq_opt_x

.spq_redir_gdn:
    ; GDN decode megakernel: separate recurrent state slices for gold (A) vs cand (B)!
    lea     rdx, [r10 + SSE_STAGE_X_OFF]
    mov     [r9 + 0x168], rdx                   ; xnorm
    lea     rdx, [r10 + SSE_STAGE_X_OFF + 0x10000]
    mov     [r9 + 0x170], rdx                   ; bufA (qkv)
    lea     rdx, [r10 + SSE_STAGE_X_OFF + 0x20000]
    mov     [r9 + 0x178], rdx                   ; bufC (gate)
    mov     r11, [rel g_sse_aux_va]
    test    r11, r11
    jz      .spq_opt_x
    cmp     rcx, [r12 + SSE_ED_Y_GOLD_VA]
    je      .spq_gdn_slota
    add     r11, SSE_AUX_GDN_B_OFF
.spq_gdn_slota:
    lea     rdx, [r11 + SSE_AUX_GDN_CONV0_REL]
    mov     [r9 + 0x1b0], rdx                   ; conv0
    lea     rdx, [r11 + SSE_AUX_GDN_CONV1_REL]
    mov     [r9 + 0x1b8], rdx                   ; conv1
    lea     rdx, [r11 + SSE_AUX_GDN_SSM_REL]
    mov     [r9 + 0x1c0], rdx                   ; ssm
    lea     rdx, [r11 + SSE_AUX_GDN_BUFB_REL]
    mov     [r9 + 0x1c8], rdx                   ; bufB scratch
    lea     rdx, [r11 + SSE_AUX_GDN_SYNC_REL]
    mov     [r9 + 0x1d0], rdx                   ; gdn_sync
    lea     rdx, [r10 + SSE_STAGE_AUX_OFF]
    mov     [r9 + 0x1d8], rdx                   ; state_256b

.spq_opt_x:
    ; Optional explicit captured real activation x override in g_ssj_stage_va
    mov     rax, [r12 + SSE_ED_X_STAGE_VA]
    test    rax, rax
    jz      .spq_flush
    mov     edx, [r12 + SSE_ED_X_C0_OFF]
    test    edx, edx
    jz      .spq_flush
    cmp     edx, (0x300 - 8)
    ja      .spq_flush
    mov     [r9 + rdx], rax
.spq_flush:
    mfence
    mov     eax, [rbx + SSW_QMD_PROG_ADDR_OFF]  ; uncached BAR1 WC readback drain
    lfence
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: sse_launch_gpu1_timed(rdi = qmd_va) -> rax = elapsed_ns, or -1 err
; Executes one standalone QMD on GPU 1 bracketed by Volta NVC3C0 4-word 1 ns
; hardware timestamps:
;   t0 = NVC3C0_SET_REPORT_SEMAPHORE_A..D (0x1b00, REL4W) -> [ts_start + 8]
;   t1 = QMDv02_02 RELEASE0 (QMD_REL0_STRUCT_4W)           -> [ts_end + 8]
; Falls back to sys_clock_ns delta if t1 <= t0 (incrementing g_sse_ts_fallback_cnt).
; ----------------------------------------------------------------------------
sse_launch_gpu1_timed:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .slgt_err0
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16
    mov     rbx, rdi                            ; qmd_va
    mov     r12, [rel g_sse_ctrl_va]
    test    r12, r12
    jz      .slgt_err

    ; Reset monotonic 16 KiB GDN sync flags or 4 KiB GEMM split-K counters BEFORE t0!
    mov     eax, [rel g_sse_cur_eval_kid]
    cmp     eax, SSW_KID_GDN_B8
    jne     .slgt_chk_gemm_rst
    call    sse_gpu1_zero_gdn_sync
    test    eax, eax
    js      .slgt_err
    jmp     .slgt_clr_ts
.slgt_chk_gemm_rst:
    cmp     eax, SSW_KID_GEMM_I3
    jl      .slgt_clr_ts
    call    sse_gpu1_zero_sk_ctr
    test    eax, eax
    js      .slgt_err
.slgt_clr_ts:
    ; Clear 4-word timestamp records before launch
    mov     qword [r12 + SSE_CTRL_TS_START_OFF + 0], 0
    mov     qword [r12 + SSE_CTRL_TS_START_OFF + 8], 0
    mov     qword [r12 + SSE_CTRL_TS_END_OFF + 0], 0
    mov     qword [r12 + SSE_CTRL_TS_END_OFF + 8], 0

    inc     qword [rel g_sse_gpu1_sem_seq]
    mov     r13, [rel g_sse_gpu1_sem_seq]

    ; Build pushbuffer at [r12 + SSE_CTRL_PB_OFF]
    lea     r8, [r12 + SSE_CTRL_PB_OFF]
    xor     ecx, ecx
    ; 1. Flush I$/D$/C$ + SKED caches + WFI for clean cold-cache parity
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_WAIT_FOR_IDLE, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    ; 2. Pre-launch 4-word NVC3C0 hardware PTIMER timestamp -> ts_start_va
    lea     r9, [r12 + SSE_CTRL_TS_START_OFF]
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SET_REPORT_SEMAPHORE_A, 4)
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    and     eax, 0xFF
    mov     [r8 + rcx*4], eax                   ; SEMAPHORE_A (addr upper)
    inc     ecx
    mov     [r8 + rcx*4], r9d                   ; SEMAPHORE_B (addr lower)
    inc     ecx
    mov     dword [r8 + rcx*4], 1               ; SEMAPHORE_C (payload)
    inc     ecx
    mov     dword [r8 + rcx*4], SSE_NVC3C0_SEM_REL4W ; SEMAPHORE_D (4W release)
    inc     ecx
    ; 3. Launch QMD (writes 4-word RELEASE0 timestamp -> ts_end_va upon grid exit)
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    inc     ecx
    ; 4. WFI + 64-bit host completion semaphore release + non-stall interrupt
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_WAIT_FOR_IDLE, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    lea     r9, [r12 + SSE_CTRL_SEM_OFF]
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     [r8 + rcx*4], r13d
    inc     ecx
    mov     rax, r13
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVC36F_SEM_EXEC_REL64
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_NON_STALL_INTR, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     [rsp + 8], rcx
    sfence

    call    sys_clock_ns
    mov     [rsp + 0], rax                      ; host fallback t0

    lea     rdi, [r12 + SSE_CTRL_PB_OFF]
    mov     rsi, [rsp + 8]
    call    sse_gpu1_submit_compute

    lea     rdi, [r12 + SSE_CTRL_SEM_OFF]
    mov     rsi, r13
    call    gpu_wait_u64
    test    rax, rax
    js      .slgt_err
    lfence

    ; Read 64-bit hardware 1 ns timestamps at +8 of each 4-word record
    mov     rcx, [r12 + SSE_CTRL_TS_START_OFF + 8]
    mov     rax, [r12 + SSE_CTRL_TS_END_OFF + 8]
    test    rcx, rcx
    jz      .slgt_fallback
    cmp     rax, rcx
    jbe     .slgt_fallback
    sub     rax, rcx                            ; exact hardware GPU ns delta!
    jmp     .slgt_ok

.slgt_fallback:
    inc     qword [rel g_sse_ts_fallback_cnt]
    call    sys_clock_ns
    sub     rax, [rsp + 0]
    test    rax, rax
    jnz     .slgt_ok
    mov     rax, 1
.slgt_ok:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret
.slgt_err:
    mov     rax, -1
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret
.slgt_err0:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; sse_eval_abba(rdi = eval_desc, rsi = cand_buf, rdx = cand_sha32_or_0,
;               rcx = out_res) -> eax = 0 OK, -1 err
; Streams candidate into GPU 1 BAR1 WC slot, prepares qmd_gold & qmd_cand,
; runs 2 warmup launches + 6 interleaved ABBA rounds [gold, cand, cand, gold]
; (12 gold + 12 cand timed runs), verifies exact 0-ULP + finite output after
; every (A1, B1) and (B2, A2) pair via ssj_gpu1_run_cmp_sync (12 fail-fast
; checks total, preserving equal step counts for stateful GDN_B8 kernels),
; computes median gain & paired A/A noise floor, bans any mismatch/nonfinite
; candidate, and writes SSE_ABBA_RES.
; ----------------------------------------------------------------------------
sse_eval_abba:
    cmp     dword [rel g_sse_ready], 0
    je      .sea_err0
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sea_err0
    test    rdi, rdi
    jz      .sea_err0
    test    rsi, rsi
    jz      .sea_err0
    test    rcx, rcx
    jz      .sea_err0

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (248 B -> 6 pushes + ret + 248 = 304 B, 16 B aligned):
    ;   [rsp+0..95]    gold_ns[12] (u64)
    ;   [rsp+96..191]  cand_ns[12] (u64)
    ;   [rsp+192..223] local_sha[32]
    ;   [rsp+224]      t_start_wall_ns (u64)
    ;   [rsp+232]      sha_ptr (u64)
    ;   [rsp+240]      out_res (u64)
    sub     rsp, 248

    mov     r12, rdi                            ; eval_desc
    mov     r13, rsi                            ; cand_buf
    mov     [rsp + 232], rdx                    ; cand_sha32 or 0
    mov     [rsp + 240], rcx                    ; out_res

    ; Zero out_res
    mov     rdi, rcx
    xor     eax, eax
    mov     ecx, (SSE_AR_SIZE >> 3)
    rep     stosq

    mov     ebp, [r12 + SSE_ED_N_SLOTS]
    test    ebp, ebp
    jz      .sea_err
    cmp     ebp, SSE_MAX_SLOTS
    ja      .sea_err
    cmp     qword [r12 + SSE_ED_SRC_QMD], 0
    je      .sea_err
    cmp     qword [r12 + SSE_ED_GOLD_PROG_VA], 0
    je      .sea_err

    ; Ensure SHA-256 pointer is populated
    cmp     qword [rsp + 232], 0
    jne     .sea_sha_ok
    mov     rdi, r13
    mov     esi, ebp
    shl     rsi, 4
    lea     rdx, [rsp + 192]
    call    vis_sha256
    lea     rax, [rsp + 192]
    mov     [rsp + 232], rax
.sea_sha_ok:

    call    sys_clock_ns
    mov     [rsp + 224], rax

    ; 1. Stream candidate SM70 bytecode into dedicated GPU 1 BAR1 WC slot + readback flush
    mov     rdi, [rel g_sse_cand_va]
    mov     rsi, r13
    mov     ecx, ebp
    shl     ecx, 1                              ; n_slots * 2 qwords
    rep     movsq
    mfence
    mov     rax, [rel g_sse_cand_va]
    mov     eax, [rax]
    lfence

    ; 2. Prepare isolated qmd_gold (-> g_ssj_prog_va+off) & qmd_cand (-> g_sse_cand_va)
    mov     r14, [rel g_sse_qmd_va]             ; qmd_gold VA
    lea     r15, [r14 + SSE_QMD_CAND_OFF]       ; qmd_cand VA

    mov     rdi, r14
    mov     rsi, [r12 + SSE_ED_SRC_QMD]
    mov     rdx, [r12 + SSE_ED_GOLD_PROG_VA]
    mov     rcx, [r12 + SSE_ED_Y_GOLD_VA]
    mov     r8, r12
    call    sse_prepare_gpu1_qmd

    mov     rdi, r15
    mov     rsi, [r12 + SSE_ED_SRC_QMD]
    mov     rdx, [rel g_sse_cand_va]
    mov     rcx, [r12 + SSE_ED_Y_CAND_VA]
    mov     r8, r12
    call    sse_prepare_gpu1_qmd

    mov     eax, [r12 + SSE_ED_KID]
    mov     [rel g_sse_cur_eval_kid], eax
    ; Reset isolated GDN recurrent state slices A (gold) & B (cand) from clean snapshot
    cmp     eax, SSW_KID_GDN_B8
    jne     .sea_warmup
    call    sse_gpu1_reset_gdn_ab
    test    eax, eax
    js      .sea_err

.sea_warmup:
    ; 3. 2 warmup launches (1 gold, 1 cand)
    mov     rdi, r14
    call    sse_launch_gpu1_timed
    test    rax, rax
    js      .sea_err
    mov     rdi, r15
    call    sse_launch_gpu1_timed
    test    rax, rax
    js      .sea_err

    ; 4. 6 interleaved ABBA rounds: [gold, cand, cand, gold] (12 gold + 12 cand)
    ;    Verify exact 0-ULP + finite output after every (A1, B1) and (B2, A2) pair
    ;    (12 checks total, fail-fast on first mismatch/nonfinite; equal step counts
    ;    in both slots are preserved for stateful GDN_B8 kernels).
    xor     ebx, ebx                            ; round r = 0..5
.sea_abba_lp:
    cmp     dword [rel g_sse_stop], 0
    jne     .sea_err
    mov     ebp, ebx
    shl     ebp, 1                              ; idx = 2*r

    ; A1: gold[2*r]
    mov     rdi, r14
    call    sse_launch_gpu1_timed
    test    rax, rax
    js      .sea_err
    mov     [rsp + rbp*8], rax

    ; B1: cand[2*r]
    mov     rdi, r15
    call    sse_launch_gpu1_timed
    test    rax, rax
    js      .sea_err
    mov     [rsp + 96 + rbp*8], rax

    ; Verify (A1, B1) pair immediately before B2 overwrites y_cand
    mov     rdi, [r12 + SSE_ED_Y_CAND_VA]
    mov     rsi, [r12 + SSE_ED_Y_GOLD_VA]
    mov     edx, [r12 + SSE_ED_N_U32]
    mov     ecx, [r12 + SSE_ED_IS_FP16]
    call    ssj_gpu1_run_cmp_sync
    test    eax, eax
    js      .sea_err
    jnz     .sea_cmp_fail

    ; B2: cand[2*r + 1]
    mov     rdi, r15
    call    sse_launch_gpu1_timed
    test    rax, rax
    js      .sea_err
    mov     [rsp + 96 + rbp*8 + 8], rax

    ; A2: gold[2*r + 1]
    mov     rdi, r14
    call    sse_launch_gpu1_timed
    test    rax, rax
    js      .sea_err
    mov     [rsp + rbp*8 + 8], rax

    ; Verify (B2, A2) pair immediately before next round overwrites y_gold/y_cand
    mov     rdi, [r12 + SSE_ED_Y_CAND_VA]
    mov     rsi, [r12 + SSE_ED_Y_GOLD_VA]
    mov     edx, [r12 + SSE_ED_N_U32]
    mov     ecx, [r12 + SSE_ED_IS_FP16]
    call    ssj_gpu1_run_cmp_sync
    test    eax, eax
    js      .sea_err
    jnz     .sea_cmp_fail

    inc     ebx
    cmp     ebx, SSE_ABBA_ROUNDS
    jl      .sea_abba_lp

    ; 5. All 12 ABBA pair comparisons passed (0-ULP exact, finite in both slots)
    ;    Compute medians, signed gain_bps, and paired A/A noise floor
    mov     rdi, rsp
    lea     rsi, [rsp + 96]
    mov     rdx, [rsp + 240]
    call    sse_compute_abba_stats
    test    eax, eax
    js      .sea_err

    mov     rbx, [rsp + 240]
    mov     dword [rbx + SSE_AR_CMP_RC], 0

    ; Wall elapsed ns for duty-cycle throttling
    call    sys_clock_ns
    sub     rax, [rsp + 224]
    mov     [rbx + SSE_AR_TOTAL_NS], rax
    inc     qword [rel g_sse_eval_count]
    jmp     .sea_chk_ban

.sea_cmp_fail:
    ; Fail-fast abort on first >0 ULP mismatch or nonfinite (NaN/+-Inf) fault
    mov     r14d, eax                           ; positive cmp_rc (bad + nonfinite)
    mov     rbx, [rsp + 240]
    mov     [rbx + SSE_AR_CMP_RC], r14d
    call    sys_clock_ns
    sub     rax, [rsp + 224]
    mov     [rbx + SSE_AR_TOTAL_NS], rax
    inc     qword [rel g_sse_eval_count]
    inc     qword [rel g_sse_reject_ulp]
    mov     rdi, [rsp + 232]
    call    ssj_ban_add
    mov     dword [rbx + SSE_AR_PROMOTED], 0
    jmp     .sea_ok

.sea_chk_ban:
    mov     rdi, [rsp + 232]
    call    ssj_ban_contains
    mov     ecx, eax
    test    ecx, ecx
    jz      .sea_chk_gates
    inc     qword [rel g_sse_reject_ban]
    mov     dword [rbx + SSE_AR_PROMOTED], 0
    jmp     .sea_ok

.sea_chk_gates:
    mov     edi, [rbx + SSE_AR_GAIN_BPS]
    mov     esi, [rbx + SSE_AR_AA_NOISE_BPS]
    xor     edx, edx
    xor     ecx, ecx
    call    sse_should_promote
    mov     [rbx + SSE_AR_PROMOTED], eax
    test    eax, eax
    jnz     .sea_ok

    ; Attribute exact rejection reason for telemetry
    mov     edi, [rbx + SSE_AR_GAIN_BPS]
    cmp     edi, [rel g_spec_sass_min_gain_bps]
    jge     .sea_rej_noise
    inc     qword [rel g_sse_reject_gain]
    jmp     .sea_ok
.sea_rej_noise:
    inc     qword [rel g_sse_reject_noise]

.sea_ok:
    mov     dword [rel g_sse_cur_eval_kid], -1
    lea     rdi, [rel g_sse_last_abba]
    mov     rsi, rbx
    mov     ecx, (SSE_AR_SIZE >> 3)
    rep     movsq
    xor     eax, eax
    add     rsp, 248
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sea_err:
    mov     dword [rel g_sse_cur_eval_kid], -1
    mov     eax, -1
    add     rsp, 248
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sea_err0:
    mov     eax, -1
    ret

; ============================================================================
; 5. Thermal & Safety Guard + SYS_fork Trap Sandbox Hook
; ============================================================================

; ----------------------------------------------------------------------------
; Internal: sse_build_hwmon_path(rdi = dst_buf, esi = idx, rdx = suffix_cstr)
; Formats "/sys/class/hwmon/hwmon<idx><suffix>\0" (idx in 0..99).
; ----------------------------------------------------------------------------
sse_build_hwmon_path:
    push    rsi
    lea     rsi, [rel sse_hwmon_pfx]
.sbhp_p:
    lodsb
    test    al, al
    jz      .sbhp_num
    stosb
    jmp     .sbhp_p
.sbhp_num:
    pop     rax                                 ; idx
    cmp     eax, 10
    jb      .sbhp_1d
    push    rdx
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
    pop     rdx
.sbhp_1d:
    add     al, '0'
    stosb
    mov     rsi, rdx
.sbhp_s:
    lodsb
    stosb
    test    al, al
    jnz     .sbhp_s
    ret

; ----------------------------------------------------------------------------
; sse_read_gpu_temp_c(edi = rank) -> eax = temp in Celsius, or -1 unavailable
;
; NVRM ioctl note: NVIDIA 580.196.07 ctrl2080thermal.h struct layout is not
; vendored in engine/driver/nvrm_consts.inc. To avoid issuing an unverified
; kernel RM ioctl, this reads /sys/class/hwmon/hwmonN/temp1_input for the
; rank-th hwmon device whose /name begins with "nvidia", dividing millidegrees
; Celsius by 1000. Returns -1 cleanly if no NVIDIA hwmon entry is present.
; ----------------------------------------------------------------------------
sse_read_gpu_temp_c:
    cmp     edi, 16
    jae     .srgt_unavail0
    push    rbx
    push    rbp
    push    r12
    ; Stack (112 B: path[64] at +0, rbuf[48] at +64; 3 pushes+ret+112=144, 16B aligned)
    sub     rsp, 112
    mov     r12d, edi                           ; target rank (0-based match index)
    xor     ebx, ebx                            ; hwmon index 0..31
    xor     ebp, ebp                            ; matched nvidia device count

.srgt_scan:
    cmp     ebx, SSE_HWMON_MAX_SCAN
    jge     .srgt_unavail

    mov     rdi, rsp
    mov     esi, ebx
    lea     rdx, [rel sse_hwmon_name_sfx]
    call    sse_build_hwmon_path

    mov     rdi, AT_FDCWD
    mov     rsi, rsp
    xor     edx, edx                            ; O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .srgt_nxt

    push    rax                                 ; save fd (temporarily shifts rsp by 8)
    mov     edi, eax
    lea     rsi, [rsp + 64 + 8]
    mov     edx, 32
    mov     eax, SYS_read
    syscall
    mov     rcx, rax
    pop     rdi                                 ; fd
    push    rcx
    mov     eax, SYS_close
    syscall
    pop     rcx

    cmp     rcx, 6
    jl      .srgt_nxt
    ; Compare first 6 bytes against "nvidia"
    lea     rsi, [rsp + 64]
    lea     rdi, [rel sse_hwmon_nvidia]
    xor     edx, edx
.srgt_cmp:
    mov     al, [rsi + rdx]
    cmp     al, [rdi + rdx]
    jne     .srgt_nxt
    inc     edx
    cmp     edx, 6
    jl      .srgt_cmp

    ; Matched an NVIDIA hwmon node; check if it matches requested rank
    cmp     ebp, r12d
    je      .srgt_read_temp
    inc     ebp
.srgt_nxt:
    inc     ebx
    jmp     .srgt_scan

.srgt_read_temp:
    mov     rdi, rsp
    mov     esi, ebx
    lea     rdx, [rel sse_hwmon_temp_sfx]
    call    sse_build_hwmon_path

    mov     rdi, AT_FDCWD
    mov     rsi, rsp
    xor     edx, edx
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .srgt_unavail

    push    rax
    mov     edi, eax
    lea     rsi, [rsp + 64 + 8]
    mov     edx, 31
    mov     eax, SYS_read
    syscall
    mov     rcx, rax
    pop     rdi
    push    rcx
    mov     eax, SYS_close
    syscall
    pop     rcx

    test    rcx, rcx
    jle     .srgt_unavail
    mov     byte [rsp + 64 + rcx], 0

    ; Parse unsigned millidegrees Celsius ASCII
    lea     rsi, [rsp + 64]
    xor     eax, eax
    xor     r8d, r8d                            ; saw_digit
.srgt_parse:
    movzx   edx, byte [rsi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .srgt_pdone
    imul    rax, rax, 10
    add     rax, rdx
    mov     r8d, 1
    inc     rsi
    jmp     .srgt_parse
.srgt_pdone:
    test    r8d, r8d
    jz      .srgt_unavail
    xor     edx, edx
    mov     ecx, 1000
    div     rcx                                 ; millideg C -> whole C
    cmp     eax, 200
    ja      .srgt_unavail                       ; sanity guard
    add     rsp, 112
    pop     r12
    pop     rbp
    pop     rbx
    ret

.srgt_unavail:
    mov     eax, -1
    add     rsp, 112
    pop     r12
    pop     rbp
    pop     rbx
    ret
.srgt_unavail0:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; sse_thermal_guard() -> eax = 0 safe to proceed, -1 if stop/poisoned
; Sleeps 250 ms via SYS_nanosleep while gpu0_temp >= 58 C or gpu1_temp >= 68 C
; (configurable via g_sse_temp_cap_gpu0 / g_sse_temp_cap_gpu1). Logs pause once.
; ----------------------------------------------------------------------------
sse_thermal_guard:
    push    rbx
    push    r12
    sub     rsp, 8
.stg_lp:
    cmp     dword [rel g_sse_stop], 0
    jne     .stg_stop
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .stg_stop

    xor     edi, edi
    call    sse_read_gpu_temp_c
    mov     ebx, eax                            ; t0 (-1 if unavailable)
    mov     edi, 1
    call    sse_read_gpu_temp_c
    mov     r12d, eax                           ; t1 (-1 if unavailable)

    test    ebx, ebx
    js      .stg_chk1
    cmp     ebx, [rel g_sse_temp_cap_gpu0]
    jge     .stg_hot
.stg_chk1:
    test    r12d, r12d
    js      .stg_cool
    cmp     r12d, [rel g_sse_temp_cap_gpu1]
    jl      .stg_cool

.stg_hot:
    cmp     dword [rel g_sse_thermal_paused], 0
    jne     .stg_sleep
    mov     dword [rel g_sse_thermal_paused], 1
    inc     qword [rel g_sse_thermal_pauses]
    lea     rdi, [rel msg_sse_therm_p1]
    call    sys_write_str
    xor     edi, edi
    test    ebx, ebx
    cmovns  edi, ebx
    call    sys_print_u64
    lea     rdi, [rel msg_sse_therm_p2]
    call    sys_write_str
    mov     edi, [rel g_sse_temp_cap_gpu0]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_therm_p3]
    call    sys_write_str
    xor     edi, edi
    test    r12d, r12d
    cmovns  edi, r12d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_therm_p2]
    call    sys_write_str
    mov     edi, [rel g_sse_temp_cap_gpu1]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_therm_p4]
    call    sys_write_str
.stg_sleep:
    mov     rdi, SSE_THERM_SLEEP_NS             ; 250 ms
    call    sse_nanosleep_ns
    jmp     .stg_lp

.stg_cool:
    cmp     dword [rel g_sse_thermal_paused], 0
    je      .stg_ok
    mov     dword [rel g_sse_thermal_paused], 0
    lea     rdi, [rel msg_sse_therm_res]
    call    sys_write_str
.stg_ok:
    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.stg_stop:
    mov     eax, -1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; sse_duty_sleep(rdi = eval_ns)
; Sleeps eval_ns * (100 - duty) / duty via SYS_nanosleep when duty < 100.
; Chunks sleeps at 250 ms so g_sse_stop cancels promptly.
; ----------------------------------------------------------------------------
sse_duty_sleep:
    test    rdi, rdi
    jz      .sds_done0
    mov     ecx, [rel g_spec_sass_duty_pct]
    cmp     ecx, SSE_DUTY_MIN
    jge     .sds_lo_ok
    mov     ecx, SSE_DUTY_MIN
.sds_lo_ok:
    cmp     ecx, SSE_DUTY_MAX
    jge     .sds_done0

    mov     eax, SSE_DUTY_MAX
    sub     eax, ecx                            ; 100 - duty
    mul     rdi                                 ; rdx:rax = eval_ns * (100 - duty)
    mov     r8d, ecx                            ; zero-extend duty
    div     r8                                  ; rax = total sleep_ns
    test    rax, rax
    jz      .sds_done0

    push    rbx
    mov     rbx, rax                            ; remaining sleep_ns
.sds_lp:
    test    rbx, rbx
    jz      .sds_done
    cmp     dword [rel g_sse_stop], 0
    jne     .sds_done
    mov     rdi, rbx
    mov     rax, SSE_DUTY_CHUNK_NS
    cmp     rdi, rax
    cmova   rdi, rax
    sub     rbx, rdi
    call    sse_nanosleep_ns
    jmp     .sds_lp
.sds_done:
    pop     rbx
.sds_done0:
    ret

; ----------------------------------------------------------------------------
; sse_fork_smoke_gate(rdi = cand_buf, esi = n_slots) -> eax = 0 OK, -1 fail
; Optional SYS_fork + SYS_wait4 child verifier isolation hook (used for first-
; time M3/M4 candidates). Child runs pure-CPU ssv_verify_pair ONLY — never
; touches any GPU FD or UVM mapping — and terminates immediately via SYS_exit.
; ----------------------------------------------------------------------------
sse_fork_smoke_gate:
    test    rdi, rdi
    jz      .sfsg_err0
    test    esi, esi
    jz      .sfsg_err0
    cmp     esi, SSE_MAX_SLOTS
    ja      .sfsg_err0

    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                             ; [rsp+0] = wstatus (int32)
    mov     r12, rdi                            ; cand_buf
    mov     r13d, esi                           ; n_slots

    mov     eax, SYS_fork
    syscall
    test    rax, rax
    js      .sfsg_err
    jz      .sfsg_child

    ; Parent: wait4(child_pid, &wstatus, 0, NULL), retrying on EINTR
    mov     rbx, rax
    mov     dword [rsp + 0], -1
.sfsg_wait:
    mov     rdi, rbx
    mov     rsi, rsp
    xor     edx, edx
    xor     r10d, r10d
    mov     eax, SYS_wait4
    syscall
    cmp     rax, -4                             ; EINTR
    je      .sfsg_wait
    cmp     rax, rbx
    jne     .sfsg_err
    mov     eax, [rsp + 0]
    and     eax, 0xFFFF                         ; WIFEXITED && WEXITSTATUS == 0
    jnz     .sfsg_err

    xor     eax, eax
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

.sfsg_child:
    ; Pure-CPU isolated child verifier (zero GPU FD access!)
    mov     rdi, [rel g_sse_cur_gold_host]
    test    rdi, rdi
    jnz     .sfsg_c_gold
    mov     rdi, r12
.sfsg_c_gold:
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, SSV_MODE_ALL
    call    ssv_verify_pair
    xor     edi, edi
    test    eax, eax
    jz      .sfsg_c_exit
    mov     edi, 1
.sfsg_c_exit:
    mov     eax, SYS_exit
    syscall
    hlt

.sfsg_err:
    mov     eax, -1
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret
.sfsg_err0:
    mov     eax, -1
    ret

; ============================================================================
; 6. Internal One-Step Parallel Tempering + Ridge + ABBA Driver
; ============================================================================

; ----------------------------------------------------------------------------
; Internal: sse_build_default_desc(edi = kid, rsi = out_desc) -> eax = 0 / -1
; Populates SSE_EVAL_DESC from rank-0 SswKernel metadata + g_ssj_prog_va /
; g_ssj_stage_va so immutable GPU 0 weights are read over NVLink P2P directly.
; ----------------------------------------------------------------------------
sse_build_default_desc:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi                           ; kid
    mov     r13, rsi                            ; out_desc

    ; Zero descriptor
    mov     rdi, r13
    xor     eax, eax
    mov     ecx, (SSE_ED_SIZE >> 3)
    rep     stosq

    xor     edi, edi                            ; rank 0
    mov     esi, r12d
    call    ssw_get_kernel
    test    rax, rax
    jz      .sbdd_err
    mov     rbx, rax
    cmp     dword [rbx + SSWK_N_QMDS], 0
    je      .sbdd_err
    mov     ecx, [rbx + SSWK_LOOP_START]
    mov     edx, [rbx + SSWK_LOOP_END]
    cmp     edx, ecx
    jle     .sbdd_err

    mov     [r13 + SSE_ED_KID], r12d
    mov     eax, [rbx + SSWK_N_SLOTS]
    mov     [r13 + SSE_ED_N_SLOTS], eax
    mov     [r13 + SSE_ED_LOOP_START], ecx
    mov     [r13 + SSE_ED_LOOP_END], edx
    mov     r8, [rbx + SSWK_HOST_PTR]
    mov     [r13 + SSE_ED_GOLD_HOST], r8

    ; GPU 1 golden program VA = g_ssj_prog_va + (host_ptr - sass_kernels_start)
    mov     r9, [rel g_ssj_prog_va]
    test    r9, r9
    jz      .sbdd_err
    lea     rax, [rel sass_kernels_start]
    sub     r8, rax
    add     r9, r8
    mov     [r13 + SSE_ED_GOLD_PROG_VA], r9

    ; First indexed QMD on rank 0 (keeps GPU 0 peer weight pointers intact)
    xor     edi, edi
    mov     esi, r12d
    call    ssw_qmd_list_ptr
    mov     rax, [rax]
    test    rax, rax
    jz      .sbdd_err
    mov     [r13 + SSE_ED_SRC_QMD], rax

    ; Staging outputs inside g_ssj_stage_va (non-overlapping with x_in at +0x000000!)
    mov     r9, [rel g_ssj_stage_va]
    test    r9, r9
    jz      .sbdd_err
    lea     rdx, [r9 + SSE_STAGE_YGOLD_OFF]
    mov     [r13 + SSE_ED_Y_GOLD_VA], rdx
    lea     rdx, [r9 + SSE_STAGE_YCAND_OFF]
    mov     [r13 + SSE_ED_Y_CAND_VA], rdx
    lea     rdx, [r9 + SSE_STAGE_X_OFF]
    mov     [r13 + SSE_ED_X_STAGE_VA], rdx
    mov     dword [r13 + SSE_ED_X_C0_OFF], 0x170
    mov     dword [r13 + SSE_ED_Y_C0_OFF], 0x160

    ; Infer exact output element format & compare word count from template cbuf0
    mov     rcx, [r13 + SSE_ED_SRC_QMD]
    add     rcx, SSE_CBUF0_OFF
    cmp     r12d, SSW_KID_GDN_B8
    je      .sbdd_gdn
    cmp     r12d, SSW_KID_I3_SWIGLU
    je      .sbdd_swiglu
    cmp     r12d, SSW_KID_VFP6_SWIGLU
    je      .sbdd_swiglu
    cmp     r12d, SSW_KID_GEMM_I3_SWI
    je      .sbdd_gemm_swi
    cmp     r12d, SSW_KID_GEMM_I3
    jae     .sbdd_gemm
    cmp     r12d, SSW_KID_I3_BM32
    je      .sbdd_multi
    cmp     r12d, SSW_KID_VFP6_BM32
    je      .sbdd_multi
    ; Standard emit_bn8_gemm (B=1 decode)
    mov     eax, [rcx + 0x180]                  ; M
    test    eax, eax
    jnz     .sbdd_bn8_m
    mov     eax, SSE_DEFAULT_CMP_U32
.sbdd_bn8_m:
    xor     edx, edx
    cmp     dword [rcx + 0x18c], 0
    je      .sbdd_bn8_sz
    mov     edx, 1
    shr     eax, 1                              ; FP16 -> 2 elems per u32
.sbdd_bn8_sz:
    mov     [r13 + SSE_ED_IS_FP16], edx
    cmp     eax, 262144
    jbe     .sbdd_set_n
    mov     eax, 262144
    jmp     .sbdd_set_n
.sbdd_multi:
    mov     eax, [rcx + 0x188]                  ; N0
    test    eax, eax
    jnz     .sbdd_m_ok
    mov     eax, SSE_DEFAULT_CMP_U32
.sbdd_m_ok:
    xor     edx, edx
    cmp     dword [rcx + 0x18c], 0
    je      .sbdd_m_set
    mov     edx, 1
    shr     eax, 1
.sbdd_m_set:
    mov     [r13 + SSE_ED_IS_FP16], edx
    jmp     .sbdd_set_n
.sbdd_swiglu:
    mov     dword [r13 + SSE_ED_IS_FP16], 1
    mov     eax, [rcx + 0x180]
    shr     eax, 1
    test    eax, eax
    jnz     .sbdd_set_n
    mov     eax, 4352
    jmp     .sbdd_set_n
.sbdd_gdn:
    mov     dword [r13 + SSE_ED_X_C0_OFF], 0x168
    mov     dword [r13 + SSE_ED_IS_FP16], 1
    mov     eax, 1536                           ; [1, 3072] FP16 = 6144 B = 1536 u32
    jmp     .sbdd_set_n
.sbdd_gemm_swi:
    mov     dword [r13 + SSE_ED_IS_FP16], 1
    mov     eax, 8192                           ; check first 32 KiB FP16
    jmp     .sbdd_set_n
.sbdd_gemm:
    xor     edx, edx
    cmp     dword [rcx + 0x18c], 0
    setne   dl
    mov     [r13 + SSE_ED_IS_FP16], edx
    mov     eax, 8192                           ; check first 32 KiB
.sbdd_set_n:
    mov     [r13 + SSE_ED_N_U32], eax

    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.sbdd_err:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: sse_ensure_rng_seeded()
; ----------------------------------------------------------------------------
sse_ensure_rng_seeded:
    cmp     dword [rel g_sse_rng_seeded], 0
    jne     .sers_ok
    sub     rsp, 8
    call    sys_clock_ns
    mov     rcx, 0x9E3779B97F4A7C15
    mov     rdi, rax
    xor     rdi, rcx
    or      rdi, 1
    call    ssm_rng_seed
    mov     dword [rel g_sse_rng_seeded], 1
    add     rsp, 8
.sers_ok:
    ret

; ----------------------------------------------------------------------------
; Internal: sse_run_one_pt_iter(rdi = desc, esi = replica_idx,
;                               rdx = out_hdr_or_0, rcx = out_total_ns_or_0)
;   -> eax = 1 promoted (hdr written; winning code stays in best_prop_buf),
;            0 evaluated/not promoted, -1 fatal/stop error.
; ----------------------------------------------------------------------------
sse_run_one_pt_iter:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (88 B: SSE_ABBA_RES[48] at +0, prob f64 at +48, out_hdr at +56,
    ;        out_ns at +64, op_kind at +72; 6 pushes+ret+88=144, 16B aligned)
    sub     rsp, 88

    mov     r12, rdi                            ; desc
    mov     r13d, esi                           ; replica_idx (0..15)
    mov     [rsp + 56], rdx                     ; out_hdr_or_0
    mov     [rsp + 64], rcx                     ; out_total_ns_or_0
    test    rcx, rcx
    jz      .srpi_no_zns
    mov     qword [rcx], 0
.srpi_no_zns:

    mov     rax, [r12 + SSE_ED_GOLD_HOST]
    mov     [rel g_sse_cur_gold_host], rax

    ; 1. Select best legal non-banned candidate out of 8 surrogate-scored proposals
    mov     edi, r13d
    mov     rsi, [r12 + SSE_ED_GOLD_HOST]
    mov     edx, [r12 + SSE_ED_N_SLOTS]
    mov     ecx, [r12 + SSE_ED_LOOP_START]
    mov     r8d, [r12 + SSE_ED_LOOP_END]
    mov     r9d, SSM_OP_DEFAULT
    call    sse_pt_select_proposal
    test    rax, rax
    jz      .srpi_no_promo                      ; no legal proposal this step
    mov     r14, rax                            ; best_prop_buf ptr
    mov     [rsp + 72], edx                     ; op_kind (1..4)

    ; 2. First-time M3 (op=3) / M4 (op=4) SYS_fork isolated verifier smoke gate
    cmp     edx, 3
    jb      .srpi_smoke_ok
    cmp     edx, 4
    ja      .srpi_smoke_ok
    mov     ecx, edx
    mov     eax, 1
    shl     eax, cl
    test    [rel g_sse_m34_smoke_done], eax
    jnz     .srpi_smoke_ok
    mov     [rsp + 76], eax                     ; preserve op bit (keeps rsp 16B aligned!)
    mov     rdi, r14
    mov     esi, [r12 + SSE_ED_N_SLOTS]
    call    sse_fork_smoke_gate
    mov     ecx, [rsp + 76]
    test    eax, eax
    js      .srpi_no_promo
    or      [rel g_sse_m34_smoke_done], ecx
.srpi_smoke_ok:

    ; 3. 6-round interleaved ABBA GPU 1 hardware-timestamp eval + 0-ULP compare
    mov     rdi, r12
    mov     rsi, r14
    lea     rdx, [rel g_sse_best_prop_sha]
    mov     rcx, rsp                            ; SSE_ABBA_RES
    call    sse_eval_abba
    test    eax, eax
    js      .srpi_err

    mov     rcx, [rsp + 64]
    test    rcx, rcx
    jz      .srpi_upd_gold
    mov     rax, [rsp + SSE_AR_TOTAL_NS]
    mov     [rcx], rax
.srpi_upd_gold:
    mov     rax, [rsp + SSE_AR_GOLD_MED_NS]
    test    rax, rax
    jz      .srpi_skip_gold
    mov     [rel g_sse_pt_gold_ns], rax
.srpi_skip_gold:

    ; 4. Feed exact 0-ULP observation into 16-feature FP64 ridge surrogate
    cmp     dword [rsp + SSE_AR_CMP_RC], 0
    jne     .srpi_no_promo
    lea     rdi, [rel g_sse_best_prop_feat]
    cvtsi2sd xmm0, dword [rsp + SSE_AR_GAIN_BPS]
    call    sse_ridge_update
    ; Refit periodically once >= SSE_RIDGE_MIN_OBS (every 4 new obs or right at 24)
    mov     eax, [rel g_sse_ridge_n_obs]
    cmp     eax, SSE_RIDGE_MIN_OBS
    jb      .srpi_metro
    cmp     eax, SSE_RIDGE_MIN_OBS
    je      .srpi_solve
    test    eax, 3
    jnz     .srpi_metro
.srpi_solve:
    call    sse_ridge_solve

.srpi_metro:
    ; 5. Metropolis acceptance update on replica r13d
    mov     r8, [rsp + SSE_AR_CAND_MED_NS]
    lea     r9, [rel g_sse_pt_cur_ns]
    mov     r10, [r9 + r13*8]                   ; cur_ns[r]
    cmp     r8, r10
    jbe     .srpi_acc_rep                       ; faster or equal -> always accept

    ; Worse candidate: accept with prob exp(-beta[r] * (cand - cur) * 100 / gold)
    mov     rax, r10
    sub     rax, r8                             ; negative delta_ns
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rel sse_f64_hundred]
    cvtsi2sd xmm1, qword [rel g_sse_pt_gold_ns]
    divsd   xmm0, xmm1
    lea     r9, [rel g_sse_pt_beta]
    mulsd   xmm0, [r9 + r13*8]                  ; log_acc < 0
    call    sse_fast_exp_f64
    movsd   [rsp + 48], xmm0
    call    sse_rng_uniform_f64
    ucomisd xmm0, [rsp + 48]
    jae     .srpi_pt_swap

.srpi_acc_rep:
    lea     r9, [rel g_sse_pt_ptrs]
    mov     rdi, [r9 + r13*8]
    mov     rsi, r14
    mov     ecx, [r12 + SSE_ED_N_SLOTS]
    shl     ecx, 1
    rep     movsq
    mov     r8, [rsp + SSE_AR_CAND_MED_NS]
    lea     r9, [rel g_sse_pt_cur_ns]
    mov     [r9 + r13*8], r8
    lea     r9, [rel g_sse_pt_best_ns]
    cmp     r8, [r9 + r13*8]
    jae     .srpi_pt_swap
    mov     [r9 + r13*8], r8

.srpi_pt_swap:
    ; 6. Alternating even/odd parallel-tempering replica exchange sweep every 4 steps
    inc     qword [rel g_sse_pt_step]
    mov     rax, [rel g_sse_pt_step]
    test    eax, 3
    jnz     .srpi_chk_promo
    shr     eax, 2
    and     eax, 1                              ; parity: 0 (even pairs) or 1 (odd pairs)
    mov     ebx, eax
.srpi_sw_lp:
    cmp     ebx, (SSE_N_REPLICAS - 1)
    jge     .srpi_chk_promo
    mov     edi, ebx
    call    sse_pt_try_swap
    add     ebx, 2
    jmp     .srpi_sw_lp

.srpi_chk_promo:
    cmp     dword [rsp + SSE_AR_PROMOTED], 0
    je      .srpi_no_promo

    ; Populate champion ring header if requested
    mov     r15, [rsp + 56]
    test    r15, r15
    jz      .srpi_promo_ret
    mov     rdi, r15
    xor     eax, eax
    mov     ecx, (SSE_RING_HDR_BYTES >> 3)
    rep     stosq
    mov     eax, [r12 + SSE_ED_KID]
    mov     [r15 + SSE_RHDR_KID], eax
    mov     eax, [r12 + SSE_ED_N_SLOTS]
    mov     [r15 + SSE_RHDR_N_SLOTS], eax
    mov     eax, [rsp + SSE_AR_GAIN_BPS]
    mov     [r15 + SSE_RHDR_GAIN_BPS], eax
    mov     eax, [rsp + SSE_AR_AA_NOISE_BPS]
    mov     [r15 + SSE_RHDR_AA_NOISE_BPS], eax
    mov     rax, [rsp + SSE_AR_GOLD_MED_NS]
    mov     [r15 + SSE_RHDR_GOLD_NS], rax
    mov     rax, [rsp + SSE_AR_CAND_MED_NS]
    mov     [r15 + SSE_RHDR_CAND_NS], rax
    mov     eax, [rsp + 72]
    mov     [r15 + SSE_RHDR_OP_MASK], eax
    lea     rdi, [r15 + SSE_RHDR_SHA256]
    lea     rsi, [rel g_sse_best_prop_sha]
    mov     ecx, 4
    rep     movsq
    lea     rdi, [r15 + SSE_RHDR_GOLD_SHA256]
    lea     rsi, [rel g_sse_gold_sha]
    mov     ecx, 4
    rep     movsq
.srpi_promo_ret:
    mov     eax, 1
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.srpi_no_promo:
    xor     eax, eax
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.srpi_err:
    mov     eax, -1
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 7. Init, SYS_clone + SYS_futex Worker Lifecycle, .spatch, Autotuner, Hook
; ============================================================================

; ----------------------------------------------------------------------------
; sse_init() -> eax = 0 OK (or disabled no-op), -1 fail-closed error
; MUST run on main thread before sse_start() spawns worker!
; Allocates 64 KiB BAR1 WC candidate code slot + 4 KiB QMD pair + 4 KiB ctrl
; slab on GPU 1 (72 KiB total).
; ----------------------------------------------------------------------------
sse_init:
    cmp     dword [rel g_sse_ready], 0
    jne     .si_noop
    cmp     dword [rel g_spec_sass_enabled], 0
    jne     .si_active
    cmp     dword [rel g_spec_sass_bench], 0
    jne     .si_active
    cmp     qword [rel g_spec_sass_tune_path], 0
    je      .si_noop
.si_active:
    push    rbx
    push    r12
    sub     rsp, 8
    call    sse_clamp_config

    cmp     dword [rel g_peer_enabled], 0
    jne     .si_peer_ok
    lea     rdi, [rel msg_sse_err_peer]
    call    sys_write_str
    jmp     .si_fail
.si_peer_ok:
    mov     edi, 1
    call    gpu_set_active

    ; 1. Dedicated 128 KiB BAR1 WC executable slots (+0 cand, +64K alt baseline) on GPU 1
    mov     rdi, (2 * SSW_SLOT_BYTES)
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_sse_cand_va], rax
    mov     [rel g_sse_cand_hmem], edx

    ; 2. Dedicated 4 KiB low-VA BAR1 WC QMD pair (qmd_gold + qmd_cand) on GPU 1
    mov     rdi, SSE_QMD_SLAB_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_sse_qmd_va], rax
    mov     [rel g_sse_qmd_hmem], edx

    ; 3. Dedicated 4 KiB low-VA sysmem WC control/timestamp/DMA slab on GPU 1
    mov     rdi, SSE_CTRL_SLAB_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_sse_ctrl_va], rax
    mov     [rel g_sse_ctrl_hmem], edx

    ; Zero sysmem control slab
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, (SSE_CTRL_SLAB_BYTES >> 3)
    rep     stosq

    ; 4. Dedicated 18 MiB GPU_ALLOC_PEER GDN/GEMM scratch on GPU 1 (0 MiB dup weights!)
    mov     rdi, SSE_AUX_SLAB_BYTES
    mov     rsi, GPU_ALLOC_PEER
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_sse_aux_va], rax
    mov     [rel g_sse_aux_hmem], edx

    ; 5. Dedicated 4 KiB probe QMD + 4 KiB probe ctrl on GPU 0 (never clobbers G_CTRL_VA!)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, SSE_QMD_SLAB_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_sse_g0_qmd_va], rax
    mov     [rel g_sse_g0_qmd_hmem], edx

    mov     rdi, SSE_CTRL_SLAB_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .si_alc_err
    mov     [rel g_sse_g0_ctrl_va], rax
    mov     [rel g_sse_g0_ctrl_hmem], edx
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, (SSE_CTRL_SLAB_BYTES >> 3)
    rep     stosq

    mov     qword [rel g_sse_gpu1_sem_seq], 0
    mov     qword [rel g_sse_dma_sem_seq], 0
    mov     qword [rel g_sse_g0_sem_seq], 0
    mov     qword [rel g_sse_ring_head], 0
    mov     qword [rel g_sse_ring_tail], 0
    mov     dword [rel g_sse_gpu1_lock], 0
    mov     dword [rel g_sse_stage_lock], 0
    mov     dword [rel g_sse_act_captured], 0
    mov     dword [rel g_sse_cur_eval_kid], -1
    mov     dword [rel g_sse_thermal_paused], 0
    mov     dword [rel g_sse_fault_injected], 0
    mov     dword [rel g_sse_m34_smoke_done], 0
    mov     dword [rel g_sse_active_kid], -1
    call    sse_ridge_reset
    mov     dword [rel g_sse_ready], 1

    ; Log confirmation (note: sys_print_hex64 emits its own "0x" prefix!)
    lea     rdi, [rel msg_sse_init_ok1]
    call    sys_write_str
    mov     rdi, [rel g_sse_cand_va]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_init_ok2]
    call    sys_write_str
    mov     edi, [rel g_spec_sass_min_gain_bps]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_init_ok3]
    call    sys_write_str
    mov     edi, [rel g_spec_sass_duty_pct]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_init_ok4]
    call    sys_write_str
    mov     edi, [rel g_sse_temp_cap_gpu0]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_init_ok5]
    call    sys_write_str
    mov     edi, [rel g_sse_temp_cap_gpu1]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_init_ok6]
    call    sys_write_str

    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.si_alc_err:
    xor     edi, edi
    call    gpu_set_active
    lea     rdi, [rel msg_sse_err_alloc]
    call    sys_write_str
.si_fail:
    mov     eax, -1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.si_noop:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: sse_worker_entry - Background SYS_clone thread main loop
; Terminates exclusively via SYS_exit(0) (kernel clears & wakes g_sse_tid).
; ----------------------------------------------------------------------------
sse_worker_entry:
    and     rsp, -16
    ; Stack (144 B: champ_hdr[128] at +0, eval_ns[8] at +128; 16B aligned)
    sub     rsp, 144
    xor     ebx, ebx                            ; replica cursor 0..15

.swe_lp:
    cmp     dword [rel g_sse_stop], 0
    jne     .swe_exit
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .swe_exit

    call    sse_thermal_guard
    test    eax, eax
    js      .swe_exit

    ; Yield staging slab whenever an async shadow judge verification is pending
    cmp     dword [rel g_ssj_pending], 0
    jne     .swe_wait_stage
    mov     eax, 1
    xchg    eax, [rel g_sse_stage_lock]
    test    eax, eax
    jnz     .swe_wait_stage

    lea     rdi, [rel g_sse_target_desc]
    mov     esi, ebx
    mov     rdx, rsp                            ; champ_hdr
    lea     rcx, [rsp + 128]                    ; eval_ns
    call    sse_run_one_pt_iter
    mov     dword [rel g_sse_stage_lock], 0
    test    eax, eax
    js      .swe_backoff
    jz      .swe_duty

    ; Verified champion passed all gates -> push into lock-free SPSC ring!
    mov     rdi, rsp
    mov     rsi, [rel g_sse_prop_arena]
    add     rsi, SSW_SLOT_BYTES                 ; best_prop_buf
    call    sse_ring_push
    test    eax, eax
    jnz     .swe_duty
    inc     qword [rel g_sse_promo_count]

.swe_duty:
    mov     rdi, [rsp + 128]
    call    sse_duty_sleep
    inc     ebx
    and     ebx, (SSE_N_REPLICAS - 1)
    jmp     .swe_lp

.swe_wait_stage:
    mov     rdi, 2000000                        ; 2 ms yield while shadow judge owns staging
    call    sse_nanosleep_ns
    jmp     .swe_lp

.swe_backoff:
    cmp     dword [rel g_sse_stop], 0
    jne     .swe_exit
    mov     rdi, 10000000                       ; 10 ms backoff on transient error
    call    sse_nanosleep_ns
    jmp     .swe_lp

.swe_exit:
    sfence
    mov     dword [rel g_sse_running], 0
    sfence
    xor     edi, edi
    mov     eax, SYS_exit
    syscall
    hlt

; ----------------------------------------------------------------------------
; sse_start(rdi = target_snapshot_desc_or_0) -> eax = 0 OK, -1 err
; Allocates 256 KiB stack + 1 MiB replica arena + 128 KiB prop arena via
; SYS_mmap and spawns background GPU 1 evolver via SYS_clone + CLEARTID.
; ----------------------------------------------------------------------------
sse_start:
    cmp     dword [rel g_sse_running], 0
    jne     .sst_already
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rdi                            ; target_snapshot_desc or 0

    call    sse_clamp_config
    cmp     dword [rel g_sse_ready], 0
    jne     .sst_ready
    mov     dword [rel g_spec_sass_enabled], 1
    call    sse_init
    test    eax, eax
    js      .sst_fail
.sst_ready:

    ; Copy caller descriptor or pick first active indexed SSW kernel
    test    r12, r12
    jz      .sst_auto_desc
    lea     rdi, [rel g_sse_target_desc]
    mov     rsi, r12
    mov     ecx, (SSE_ED_SIZE >> 3)
    rep     movsq
    jmp     .sst_desc_ok
.sst_auto_desc:
    xor     ebx, ebx
.sst_find_k:
    cmp     ebx, SSW_MAX_KERNELS
    jge     .sst_fail
    mov     edi, ebx
    lea     rsi, [rel g_sse_target_desc]
    call    sse_build_default_desc
    test    eax, eax
    jz      .sst_desc_ok
    inc     ebx
    jmp     .sst_find_k
.sst_desc_ok:

    ; Hash target golden bytecode into g_sse_gold_sha
    mov     rdi, [rel g_sse_target_desc + SSE_ED_GOLD_HOST]
    mov     esi, [rel g_sse_target_desc + SSE_ED_N_SLOTS]
    shl     rsi, 4
    lea     rdx, [rel g_sse_gold_sha]
    call    vis_sha256

    ; Lazily map 1 MiB replica arena + 128 KiB proposal arena + 256 KiB worker stack
    call    sse_arena_alloc
    test    eax, eax
    js      .sst_mmap_err
    mov     rdi, SSE_STACK_BYTES
    call    sse_mmap_rw
    test    rax, rax
    js      .sst_mmap_err
    mov     [rel g_sse_stack_base], rax

    call    sse_ensure_rng_seeded
    cmp     dword [rel g_sse_act_captured], 0
    jne     .sst_act_ok
    xor     edi, edi
    call    sse_capture_real_state
.sst_act_ok:
    call    sse_ridge_reset
    mov     rdi, [rel g_sse_target_desc + SSE_ED_GOLD_HOST]
    mov     esi, [rel g_sse_target_desc + SSE_ED_KID]
    mov     edx, [rel g_sse_target_desc + SSE_ED_N_SLOTS]
    mov     rcx, 100000                         ; placeholder baseline ns until first ABBA
    call    sse_pt_init
    test    eax, eax
    js      .sst_cleanup_fail

    ; Launch background worker thread via raw Linux x86-64 SYS_clone
    mov     dword [rel g_sse_stop], 0
    mov     dword [rel g_sse_tid], 0
    mov     dword [rel g_sse_running], 1
    sfence

    mov     rsi, [rel g_sse_stack_base]
    add     rsi, (SSE_STACK_BYTES - 16)         ; 16-byte aligned child stack top
    mov     edi, SSE_CLONE_FLAGS                ; 0x00010F00 | PARENT_SETTID | CHILD_CLEARTID
    lea     rdx, [rel g_sse_tid]                ; parent_tidptr
    lea     r10, [rel g_sse_tid]                ; child_tidptr (futex woken on SYS_exit)
    xor     r8d, r8d                            ; tls = 0
    mov     eax, SYS_clone
    syscall
    test    rax, rax
    jz      sse_worker_entry                    ; child runs immediately on new stack
    js      .sst_clone_err

    ; Parent: save child TID across sys_write_str and print confirmation banner
    mov     rbx, rax
    lea     rdi, [rel msg_sse_start1]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_u64
    lea     rdi, [rel msg_sse_start2]
    call    sys_write_str
    mov     edi, [rel g_sse_target_desc + SSE_ED_KID]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_start3]
    call    sys_write_str

    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.sst_clone_err:
    mov     dword [rel g_sse_running], 0
    lea     rdi, [rel msg_sse_err_clone]
    call    sys_write_str
    jmp     .sst_cleanup_fail
.sst_mmap_err:
    lea     rdi, [rel msg_sse_err_mmap]
    call    sys_write_str
.sst_cleanup_fail:
    mov     rdi, [rel g_sse_stack_base]
    test    rdi, rdi
    jz      .sst_cf_arena
    mov     rsi, SSE_STACK_BYTES
    mov     eax, SYS_munmap
    syscall
    mov     qword [rel g_sse_stack_base], 0
.sst_cf_arena:
    call    sse_arena_free
.sst_fail:
    mov     eax, -1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.sst_already:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; sse_stop() - Signal stop, futex-join on g_sse_tid (bounded), unmap arenas
; Idempotent; safe to call when evolver was never started.
; ----------------------------------------------------------------------------
sse_stop:
    mov     dword [rel g_sse_stop], 1
    sfence
    cmp     qword [rel g_sse_stack_base], 0
    jne     .ssp_join
    cmp     dword [rel g_sse_running], 0
    jne     .ssp_join
    jmp     sse_arena_free
.ssp_join:
    push    rbx
    sub     rsp, 16                             ; struct timespec timeout (16 B)
    xor     ebx, ebx                            ; wait iteration counter
.ssp_wlp:
    lfence
    mov     edx, [rel g_sse_tid]
    test    edx, edx
    jnz     .ssp_futex
    cmp     dword [rel g_sse_running], 0
    je      .ssp_joined
    ; Brief sleep if kernel hasn't cleared tid yet or thread in epilogue
    cmp     ebx, SSE_JOIN_MAX_ITERS
    jae     .ssp_timeout
    mov     rdi, 1000000                        ; 1 ms
    call    sse_nanosleep_ns
    inc     ebx
    jmp     .ssp_wlp
.ssp_futex:
    cmp     ebx, SSE_JOIN_MAX_ITERS
    jae     .ssp_timeout
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], SSE_JOIN_STEP_NS   ; 25 ms bounded wait
    lea     rdi, [rel g_sse_tid]
    mov     esi, SSE_FUTEX_WAIT                 ; matches kernel mm_release() FUTEX_WAKE
    ; edx = observed non-zero g_sse_tid
    mov     r10, rsp
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    inc     ebx
    jmp     .ssp_wlp

.ssp_joined:
    mov     rdi, [rel g_sse_stack_base]
    test    rdi, rdi
    jz      .ssp_unmap_arena
    mov     rsi, SSE_STACK_BYTES
    mov     eax, SYS_munmap
    syscall
    mov     qword [rel g_sse_stack_base], 0
.ssp_unmap_arena:
    call    sse_arena_free
    add     rsp, 16
    pop     rbx
    ret

.ssp_timeout:
    ; Do NOT munmap stack if worker failed to exit cleanly (prevents UAF!)
    lea     rdi, [rel msg_sse_stop_warn]
    call    sys_write_str
    add     rsp, 16
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; sse_write_spatch(rdi = path, esi = kid, edx = n_slots, rcx = gold_sha32,
;                  r8 = cand_buf, r9d = gain_bps,
;                  [rsp+8] = gold_ns, [rsp+16] = cand_ns) -> eax = 0 OK, -1 err
; Writes exact 128-byte "SPAT" v1 header followed by n_slots * 16 B SM70 code.
; ----------------------------------------------------------------------------
sse_write_spatch:
    ; Capture stack args BEFORE modifying rsp!
    mov     r10, [rsp + 8]                      ; gold_ns
    mov     r11, [rsp + 16]                     ; cand_ns

    test    rdi, rdi
    jz      .sws_err0
    test    rcx, rcx
    jz      .sws_err0
    test    r8, r8
    jz      .sws_err0
    cmp     esi, SSW_MAX_KERNELS
    jae     .sws_err0
    test    edx, edx
    jz      .sws_err0
    cmp     edx, SSE_MAX_SLOTS
    ja      .sws_err0

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack: 128 B header + 8 B pad = 136 B (6 pushes+ret+136 = 192, 16B aligned)
    sub     rsp, 136

    mov     r12, rdi                            ; path
    mov     r13d, esi                           ; kid
    mov     r14d, edx                           ; n_slots
    mov     r15, r8                             ; cand_buf
    mov     ebx, r9d                            ; gain_bps
    mov     rbp, rcx                            ; gold_sha32

    ; Zero 128-byte header
    mov     rdi, rsp
    xor     eax, eax
    mov     ecx, (SSE_SPATCH_HDR_BYTES >> 3)
    rep     stosq

    mov     dword [rsp + SSE_SP_MAGIC], SSE_SPATCH_MAGIC
    mov     dword [rsp + SSE_SP_VERSION], SSE_SPATCH_VERSION
    mov     [rsp + SSE_SP_KID], r13d
    mov     [rsp + SSE_SP_N_SLOTS], r14d
    mov     [rsp + SSE_SP_GAIN_BPS], ebx
    mov     dword [rsp + SSE_SP_RESERVED], 0
    mov     [rsp + SSE_SP_GOLD_NS], r10
    mov     [rsp + SSE_SP_CAND_NS], r11

    ; Copy gold_sha256[32]
    lea     rdi, [rsp + SSE_SP_GOLD_SHA256]
    mov     rsi, rbp
    mov     ecx, 4
    rep     movsq

    ; Compute cand_sha256[32] over exact n_slots * 16 B payload
    mov     rdi, r15
    mov     esi, r14d
    shl     rsi, 4
    lea     rdx, [rsp + SSE_SP_CAND_SHA256]
    call    vis_sha256

    ; Open output file (O_WRONLY | O_CREAT | O_TRUNC, 0644)
    mov     rdi, r12
    call    sys_openat_wr
    test    rax, rax
    js      .sws_err
    mov     ebx, eax                            ; fd

    ; Write 128-byte header
    mov     edi, ebx
    mov     rsi, rsp
    mov     edx, SSE_SPATCH_HDR_BYTES
    call    sys_write_all
    test    rax, rax
    js      .sws_err_close

    ; Write n_slots * 16 B SM70 bytecode payload
    mov     edi, ebx
    mov     rsi, r15
    mov     edx, r14d
    shl     rdx, 4
    call    sys_write_all
    test    rax, rax
    js      .sws_err_close

    mov     edi, ebx
    call    sys_close
    xor     eax, eax
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sws_err_close:
    mov     edi, ebx
    call    sys_close
.sws_err:
    mov     eax, -1
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sws_err0:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; sse_load_spatch(rdi = path, rsi = out_hdr, rdx = out_code_64k)
;   -> eax = 0 OK, -1 err (fail-closed on magic/ver/size/SHA-256 mismatch)
; ----------------------------------------------------------------------------
sse_load_spatch:
    test    rdi, rdi
    jz      .sls_err0
    test    rsi, rsi
    jz      .sls_err0
    test    rdx, rdx
    jz      .sls_err0

    push    rbx
    push    r12
    push    r13
    push    r14
    ; Stack: statbuf[144] at +0, calc_sha[32] at +144, pad 8 -> 184 B (4p+ret+184=224, 16B)
    sub     rsp, 184
    mov     r12, rsi                            ; out_hdr (128 B)
    mov     r13, rdx                            ; out_code_64k

    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    xor     edx, edx                            ; O_RDONLY
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .sls_err
    mov     ebx, eax                            ; fd

    ; fstat to check exact file length
    mov     edi, ebx
    mov     rsi, rsp
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .sls_err_close

    ; Read exact 128-byte header
    mov     edi, ebx
    mov     rsi, r12
    mov     edx, SSE_SPATCH_HDR_BYTES
    call    sse_read_exact
    test    eax, eax
    js      .sls_err_close

    ; Validate magic, version, kid, n_slots, and exact file byte size
    cmp     dword [r12 + SSE_SP_MAGIC], SSE_SPATCH_MAGIC
    jne     .sls_err_close
    cmp     dword [r12 + SSE_SP_VERSION], SSE_SPATCH_VERSION
    jne     .sls_err_close
    cmp     dword [r12 + SSE_SP_KID], SSW_MAX_KERNELS
    jae     .sls_err_close
    mov     r14d, [r12 + SSE_SP_N_SLOTS]
    test    r14d, r14d
    jz      .sls_err_close
    cmp     r14d, SSE_MAX_SLOTS
    ja      .sls_err_close

    mov     rax, r14
    shl     rax, 4
    add     rax, SSE_SPATCH_HDR_BYTES
    cmp     rax, [rsp + STAT_ST_SIZE]
    jne     .sls_err_close

    ; Read exact n_slots * 16 B SM70 bytecode payload
    mov     edi, ebx
    mov     rsi, r13
    mov     rdx, r14
    shl     rdx, 4
    call    sse_read_exact
    test    eax, eax
    js      .sls_err_close

    mov     edi, ebx
    call    sys_close

    ; Recompute SHA-256 over payload and verify exact 32-byte match
    mov     rdi, r13
    mov     rsi, r14
    shl     rsi, 4
    lea     rdx, [rsp + 144]
    call    vis_sha256

    lea     rsi, [rsp + 144]
    lea     rdi, [r12 + SSE_SP_CAND_SHA256]
    xor     eax, eax
    xor     ecx, ecx
.sls_cmp:
    mov     rdx, [rsi + rcx*8]
    xor     rdx, [rdi + rcx*8]
    or      rax, rdx
    inc     ecx
    cmp     ecx, 4
    jl      .sls_cmp
    test    rax, rax
    jnz     .sls_err

    xor     eax, eax
    add     rsp, 184
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.sls_err_close:
    mov     edi, ebx
    call    sys_close
.sls_err:
    mov     eax, -1
    add     rsp, 184
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.sls_err0:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; sse_tune_offline(rdi = out_path, esi = max_iters_per_kernel) -> eax = 0 / -1
; Synchronous --spec-sass-tune <out.spatch> offline autotuner across all 14
; indexed SM70 kernels on GPU 1. Writes .spatch ONLY when a verified 0-ULP
; candidate beats min_gain_bps AND 3 * aa_noise_bps.
; ----------------------------------------------------------------------------
sse_tune_offline:
    test    rdi, rdi
    jz      .sto_err0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (248 B: desc[80] at +0, cur_hdr[128] at +80, eval_ns at +208,
    ;        have_win at +216, best_gain at +220, max_iters at +224, pad)
    ; 6 pushes + ret + 248 = 304 B (16 B aligned)
    sub     rsp, 248

    mov     r12, rdi                            ; out_path
    mov     eax, esi
    test    eax, eax
    jg      .sto_it_ok
    mov     eax, SSE_DEFAULT_TUNE_ITERS
.sto_it_ok:
    mov     [rsp + 224], eax
    mov     dword [rsp + 216], 0                ; have_win = 0
    mov     dword [rsp + 220], -1000000         ; best_gain_bps

    mov     [rel g_spec_sass_tune_path], r12
    call    sse_clamp_config
    call    sse_init
    test    eax, eax
    js      .sto_err
    call    sse_arena_alloc
    test    eax, eax
    js      .sto_err
    call    sse_ensure_rng_seeded

    mov     dword [rel g_sse_stop], 0

    lea     rdi, [rel msg_sse_tune_hdr1]
    call    sys_write_str
    mov     edi, [rsp + 224]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tune_hdr2]
    call    sys_write_str
    mov     edi, [rel g_spec_sass_min_gain_bps]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tune_hdr3]
    call    sys_write_str

    ; Capture real Diamond v3 activations (prefill B=16 + decode B=1) before tuning!
    call    q38_engine_reset
    lea     rdi, [rel ssw_bench_prompt]
    mov     esi, 16
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .sto_err_free
    mov     [rsp + 232], eax                    ; tok0 from prefill
    lea     rdi, [rsp + 232]
    mov     esi, 1
    mov     edx, 16
    call    q38_forward_batch
    test    eax, eax
    js      .sto_err_free
    xor     edi, edi                            ; decode B=1 real activations
    call    sse_capture_real_state
    test    eax, eax
    js      .sto_err_free

    xor     r13d, r13d                          ; kid = 0..13
    mov     dword [rsp + 236], 0                ; 0=decode(B=1) staged, 1=prefill(B=16) staged
.sto_k_lp:
    cmp     r13d, SSW_MAX_KERNELS
    jge     .sto_done_k
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sto_err_free

    ; Switch staged real activations to prefill B=16 once reaching GEMM kids (10..13)
    cmp     r13d, SSW_KID_GEMM_I3
    jl      .sto_st_ok
    cmp     dword [rsp + 236], 0
    jne     .sto_st_ok
    call    q38_engine_reset
    lea     rdi, [rel ssw_bench_prompt]
    mov     esi, 16
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .sto_err_free
    mov     edi, 1                              ; prefill B=16 real activations
    call    sse_capture_real_state
    test    eax, eax
    js      .sto_err_free
    mov     dword [rsp + 236], 1
.sto_st_ok:

    mov     edi, r13d
    mov     rsi, rsp                            ; desc
    call    sse_build_default_desc
    test    eax, eax
    js      .sto_k_nxt

    ; Hash golden bytecode
    mov     rdi, [rsp + SSE_ED_GOLD_HOST]
    mov     esi, [rsp + SSE_ED_N_SLOTS]
    shl     rsi, 4
    lea     rdx, [rel g_sse_gold_sha]
    call    vis_sha256

    call    sse_ridge_reset
    mov     rdi, [rsp + SSE_ED_GOLD_HOST]
    mov     esi, r13d
    mov     edx, [rsp + SSE_ED_N_SLOTS]
    mov     rcx, 100000
    call    sse_pt_init
    test    eax, eax
    js      .sto_k_nxt

    mov     qword [rel g_sse_last_abba + SSE_AR_GOLD_MED_NS], 0
    mov     qword [rel g_sse_last_abba + SSE_AR_CAND_MED_NS], 0
    mov     dword [rel g_sse_last_abba + SSE_AR_GAIN_BPS], -1000000
    mov     dword [rel g_sse_last_abba + SSE_AR_AA_NOISE_BPS], 0
    mov     dword [rel g_sse_last_abba + SSE_AR_CMP_RC], 0
    mov     r14d, -1000000                      ; per-kernel best_gain_bps
    xor     r15d, r15d                          ; per-kernel eval count
    push    qword 0                             ; [rsp+24] best_gold_ns
    push    qword 0                             ; [rsp+16] best_cand_ns
    push    qword 0                             ; [rsp+8]  best_noise | (best_cmp << 32)
    push    qword 0                             ; [rsp+0]  align

    xor     ebx, ebx                            ; iter = 0..max_iters-1
.sto_it_lp:
    cmp     ebx, [rsp + 32 + 224]
    jge     .sto_k_log
    call    sse_thermal_guard
    test    eax, eax
    js      .sto_k_pop_done

    mov     rax, [rel g_sse_eval_count]
    mov     [rsp + 0], rax
    lea     rdi, [rsp + 32]                     ; desc
    mov     esi, ebx
    and     esi, (SSE_N_REPLICAS - 1)
    lea     rdx, [rsp + 32 + 80]                ; cur_hdr
    lea     rcx, [rsp + 32 + 208]               ; eval_ns
    call    sse_run_one_pt_iter
    mov     rcx, [rel g_sse_eval_count]
    cmp     rcx, [rsp + 0]
    je      .sto_it_chk_rc
    inc     r15d
    mov     ecx, [rel g_sse_last_abba + SSE_AR_GAIN_BPS]
    cmp     r15d, 1
    je      .sto_k_upd
    cmp     dword [rel g_sse_last_abba + SSE_AR_CMP_RC], 0
    jne     .sto_it_chk_rc
    cmp     ecx, r14d
    jle     .sto_it_chk_rc
.sto_k_upd:
    mov     r14d, ecx
    mov     rcx, [rel g_sse_last_abba + SSE_AR_GOLD_MED_NS]
    mov     [rsp + 24], rcx
    mov     rcx, [rel g_sse_last_abba + SSE_AR_CAND_MED_NS]
    mov     [rsp + 16], rcx
    mov     ecx, [rel g_sse_last_abba + SSE_AR_AA_NOISE_BPS]
    mov     [rsp + 8], ecx
    mov     ecx, [rel g_sse_last_abba + SSE_AR_CMP_RC]
    mov     [rsp + 12], ecx
.sto_it_chk_rc:
    test    eax, eax
    js      .sto_k_log
    jz      .sto_it_duty

    ; Compare against global best champion
    mov     eax, [rsp + 32 + 80 + SSE_RHDR_GAIN_BPS]
    cmp     dword [rsp + 32 + 216], 0
    je      .sto_save_win
    cmp     eax, [rsp + 32 + 220]
    jle     .sto_it_duty
.sto_save_win:
    mov     [rsp + 32 + 220], eax
    mov     dword [rsp + 32 + 216], 1
    lea     rdi, [rel g_sse_tune_best_hdr]
    lea     rsi, [rsp + 32 + 80]
    mov     ecx, (SSE_RING_HDR_BYTES >> 3)
    rep     movsq
    lea     rdi, [rel g_sse_tune_best_code]
    mov     rsi, [rel g_sse_prop_arena]
    add     rsi, SSW_SLOT_BYTES
    mov     ecx, [rsp + 32 + SSE_ED_N_SLOTS]
    shl     ecx, 1
    rep     movsq

.sto_it_duty:
    mov     rdi, [rsp + 32 + 208]
    call    sse_duty_sleep
    inc     ebx
    jmp     .sto_it_lp

.sto_k_log:
    lea     rdi, [rel msg_sse_tk1]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk2]
    call    sys_write_str
    mov     edi, [rsp + 32 + SSE_ED_N_SLOTS]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk3]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk4]
    call    sys_write_str
    mov     rdi, [rsp + 24]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk5]
    call    sys_write_str
    mov     rdi, [rsp + 16]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk6]
    call    sys_write_str
    mov     edi, r14d
    test    r15d, r15d
    jnz     .sto_kl_g
    xor     edi, edi
.sto_kl_g:
    call    sse_print_i32
    lea     rdi, [rel msg_sse_tk7]
    call    sys_write_str
    mov     edi, [rsp + 8]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk8]
    call    sys_write_str
    mov     edi, [rsp + 12]
    call    sse_print_i32
    lea     rdi, [rel msg_sse_tk9]
    call    sys_write_str
    mov     rdi, [rel g_sse_ts_fallback_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_nl]
    call    sys_write_str
    add     rsp, 32
    jmp     .sto_k_nxt

.sto_k_pop_done:
    add     rsp, 32
    jmp     .sto_done_k

.sto_k_nxt:
    inc     r13d
    jmp     .sto_k_lp

.sto_done_k:
    cmp     dword [rsp + 216], 0
    je      .sto_no_win

    ; Write winning .spatch (push cand_ns then gold_ns for [rsp+8]=gold, [rsp+16]=cand)
    lea     rbp, [rel g_sse_tune_best_hdr]
    push    qword [rbp + SSE_RHDR_CAND_NS]
    push    qword [rbp + SSE_RHDR_GOLD_NS]
    mov     rdi, r12
    mov     esi, [rbp + SSE_RHDR_KID]
    mov     edx, [rbp + SSE_RHDR_N_SLOTS]
    lea     rcx, [rbp + SSE_RHDR_GOLD_SHA256]
    lea     r8, [rel g_sse_tune_best_code]
    mov     r9d, [rbp + SSE_RHDR_GAIN_BPS]
    call    sse_write_spatch
    add     rsp, 16
    test    eax, eax
    js      .sto_io_err

    lea     rdi, [rel msg_sse_tune_win1]
    call    sys_write_str
    mov     edi, [rbp + SSE_RHDR_KID]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tune_win2]
    call    sys_write_str
    mov     edi, [rbp + SSE_RHDR_GAIN_BPS]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tune_win3]
    call    sys_write_str
    mov     rdi, [rbp + SSE_RHDR_GOLD_NS]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tune_win4]
    call    sys_write_str
    mov     rdi, [rbp + SSE_RHDR_CAND_NS]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_rp_nl]
    call    sys_write_str
    jmp     .sto_ok

.sto_no_win:
    lea     rdi, [rel msg_sse_tune_none]
    call    sys_write_str
.sto_ok:
    call    sse_arena_free
    xor     eax, eax
    add     rsp, 248
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sto_io_err:
    lea     rdi, [rel msg_sse_tune_ioerr]
    call    sys_write_str
.sto_err_free:
    call    sse_arena_free
.sto_err:
    mov     eax, -1
    add     rsp, 248
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sto_err0:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; sse_live_step_hook(edi = step, esi = pos)
;   -> eax = 0 normal, 1 champion hot-swapped, 2 fault rolled back, -1 error
; Called on GPU 0 decode step boundary between tokens:
;   1. Polls ssj_poll_verdict() and checks g_ssj_fault_flag; on fault, bans
;      active candidate SHA-256, reverts to immutable golden G_PROG_VA, and
;      restores pre-swap Mind-Git snapshot (mg_vault_restore).
;   2. If step == g_spec_sass_fault_step, injects deterministic M5 fault drill
;      (saving Mind-Git vault BEFORE hot-swapping!).
;   3. Pops any verified champion from lock-free SPSC ring, snapshots Mind-Git
;      vault BEFORE calling ssw_upload_and_swap(0, kid, code, n_slots).
; ----------------------------------------------------------------------------
sse_live_step_hook:
    cmp     dword [rel g_spec_sass_enabled], 0
    je      .slsh_noop
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .slsh_err0

    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 24                             ; 4 pushes + ret + 24 = 64 (16B aligned)
    mov     r12d, edi                           ; step
    mov     r13d, esi                           ; pos
    mov     [rsp + 8], edx                      ; next_tok (optional caller token)

    ; --- 1. Poll shadow judge verdict & check fault flag ---
    call    ssj_poll_verdict
    test    eax, eax
    jz      .slsh_chk_ff
    mov     dword [rel g_sse_stage_lock], 0     ; async shadow check done -> release stage slab
    test    eax, eax
    js      .slsh_fault
.slsh_chk_ff:
    cmp     dword [rel g_ssj_fault_flag], 0
    je      .slsh_no_fault

.slsh_fault:
    mov     dword [rel g_ssj_fault_flag], 0
    mov     dword [rel g_sse_stage_lock], 0
    mov     ebx, [rel g_sse_active_kid]
    test    ebx, ebx
    js      .slsh_rev_all
    lea     rdi, [rel g_sse_active_sha]
    call    ssj_ban_add
    xor     edi, edi
    mov     esi, ebx
    call    ssw_revert_golden
    jmp     .slsh_rev_done
.slsh_rev_all:
    xor     edi, edi
    call    ssw_revert_all_golden
.slsh_rev_done:
    mov     dword [rel g_sse_active_kid], -1
    mov     qword [rsp + 16], 0                 ; restore_ns
    cmp     dword [rel g_mg_vault_ready], 0
    je      .slsh_fault_log
    call    sys_clock_ns
    mov     rbp, rax
    mov     edi, [rel g_sse_last_vault_slot]
    mov     esi, [rel g_nvl_vault_full]
    xor     edx, edx
    call    mg_vault_restore
    call    sys_clock_ns
    sub     rax, rbp
    mov     [rsp + 16], rax
.slsh_fault_log:
    inc     qword [rel g_sse_rollback_count]
    lea     rdi, [rel msg_sse_fault1]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_bad]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_bad_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_nan]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_nan_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_fidx]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_first_idx]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_fd_xor]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_xor_acc]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_fd_rus]
    call    sys_write_str
    mov     rax, [rsp + 16]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_sha]
    call    sys_write_str
    mov     rdi, [rel g_sse_active_sha]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_fault2]
    call    sys_write_str
    mov     rdi, [rel g_sse_rollback_count]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_rp_nl]
    call    sys_write_str
    mov     eax, 2
    jmp     .slsh_out

.slsh_no_fault:
    ; --- 2. Optional deterministic M5 fault injection drill ---
    mov     eax, [rel g_spec_sass_fault_step]
    test    eax, eax
    js      .slsh_chk_ring
    cmp     r12d, eax
    jne     .slsh_chk_ring
    cmp     dword [rel g_sse_fault_injected], 0
    jne     .slsh_chk_ring
    mov     dword [rel g_sse_fault_injected], 1

    ; Pick active non-GDN kid or first indexed non-GDN decode kernel on rank 0
    mov     ebx, [rel g_sse_active_kid]
    test    ebx, ebx
    js      .slsh_m5_scan
    cmp     ebx, SSW_KID_GDN_B8
    jne     .slsh_m5_have_k
.slsh_m5_scan:
    xor     ebx, ebx
.slsh_m5_find:
    cmp     ebx, SSW_MAX_KERNELS
    jge     .slsh_chk_ring
    cmp     ebx, SSW_KID_GDN_B8
    je      .slsh_m5_nxt
    xor     edi, edi
    mov     esi, ebx
    call    ssw_get_kernel
    test    rax, rax
    jz      .slsh_m5_nxt
    cmp     dword [rax + SSWK_N_QMDS], 0
    jne     .slsh_m5_have_ptr
.slsh_m5_nxt:
    inc     ebx
    jmp     .slsh_m5_find
.slsh_m5_have_k:
    xor     edi, edi
    mov     esi, ebx
    call    ssw_get_kernel
    test    rax, rax
    jz      .slsh_chk_ring
.slsh_m5_have_ptr:
    mov     rbp, rax                            ; SswKernel*
    ; Prefer tight post-loop epilogue LDS->FADD reduction wait (falls back to loop)
    mov     rdi, [rbp + SSWK_HOST_PTR]
    lea     rsi, [rel g_sse_pop_code]
    mov     edx, [rbp + SSWK_N_SLOTS]
    mov     ecx, [rbp + SSWK_LOOP_END]
    inc     ecx
    lea     r8d, [edx - 1]
    cmp     ecx, r8d
    jle     .slsh_m5_call
    mov     ecx, [rbp + SSWK_LOOP_START]
    mov     r8d, [rbp + SSWK_LOOP_END]
.slsh_m5_call:
    call    ssm_inject_fault_m5
    test    eax, eax
    js      .slsh_chk_ring
    mov     [rsp + 0], eax                      ; save mutated slot index

    ; Record active SHA-256 and save Mind-Git snapshot BEFORE injecting fault
    lea     rdi, [rel g_sse_pop_code]
    mov     esi, [rbp + SSWK_N_SLOTS]
    shl     rsi, 4
    lea     rdx, [rel g_sse_active_sha]
    call    vis_sha256

    cmp     dword [rel g_mg_vault_ready], 0
    je      .slsh_m5_swap
    xor     edi, edi                            ; slot 0
    mov     esi, r13d                           ; pos
    mov     edx, r12d                           ; step
    mov     ecx, [rsp + 8]                      ; next_tok
    mov     [rel g_sse_last_tok_saved], ecx
    mov     r8d, [rel g_nvl_vault_full]
    xor     r9d, r9d
    call    mg_vault_save
    test    rax, rax
    js      .slsh_err
    mov     dword [rel g_sse_last_vault_slot], 0
.slsh_m5_swap:
    xor     edi, edi
    mov     esi, ebx
    lea     rdx, [rel g_sse_pop_code]
    mov     ecx, [rbp + SSWK_N_SLOTS]
    call    ssw_upload_and_swap
    test    rax, rax
    js      .slsh_err
    mov     [rel g_sse_active_kid], ebx
    mov     dword [rel g_ssj_force_next], 1     ; immediately shadow-judge on next token!

    lea     rdi, [rel msg_sse_m5_1]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_m5_2]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [rel msg_sse_m5_3]
    call    sys_write_str
    mov     edi, [rsp + 0]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_rp_nl]
    call    sys_write_str
    xor     eax, eax
    jmp     .slsh_out

.slsh_chk_ring:
    ; --- 3. Pop verified champion from lock-free SPSC ring ---
    lea     rdi, [rel g_sse_pop_hdr]
    lea     rsi, [rel g_sse_pop_code]
    call    sse_ring_pop
    test    eax, eax
    jz      .slsh_ok

    ; Defense-in-depth ban check on consumer thread
    lea     rdi, [rel g_sse_pop_hdr + SSE_RHDR_SHA256]
    call    ssj_ban_contains
    test    eax, eax
    jnz     .slsh_ok

    mov     ebx, [rel g_sse_pop_hdr + SSE_RHDR_KID]
    xor     edi, edi
    mov     esi, ebx
    call    ssw_get_kernel
    test    rax, rax
    jz      .slsh_ok
    mov     rbp, rax
    mov     edx, [rel g_sse_pop_hdr + SSE_RHDR_N_SLOTS]
    cmp     edx, [rbp + SSWK_N_SLOTS]
    jne     .slsh_ok

    ; Optional strict consumer-side re-verification (--spec-sass-strict-sse)
    cmp     dword [rel g_spec_sass_strict_sse], 0
    je      .slsh_vault_save
    mov     rdi, [rbp + SSWK_HOST_PTR]
    lea     rsi, [rel g_sse_pop_code]
    mov     ecx, SSV_MODE_ALL
    call    ssv_verify_pair
    test    eax, eax
    jnz     .slsh_ok

.slsh_vault_save:
    ; Snapshot Mind-Git rollback slot BEFORE atomic hot-swap!
    cmp     dword [rel g_mg_vault_ready], 0
    je      .slsh_do_swap
    mov     ecx, [rel g_nvl_vault_slots]
    test    ecx, ecx
    jz      .slsh_do_swap
    mov     rax, [rel g_sse_swap_applied]
    xor     edx, edx
    div     rcx                                 ; edx = slot = swap_applied % n_slots
    mov     [rsp + 0], edx
    mov     edi, edx
    mov     esi, r13d                           ; pos
    mov     edx, r12d                           ; step
    mov     ecx, [rsp + 8]                      ; next_tok
    mov     [rel g_sse_last_tok_saved], ecx
    mov     r8d, [rel g_nvl_vault_full]
    xor     r9d, r9d
    call    mg_vault_save
    test    rax, rax
    js      .slsh_err                           ; fail closed: never swap without vault!
    mov     eax, [rsp + 0]
    mov     [rel g_sse_last_vault_slot], eax

.slsh_do_swap:
    xor     edi, edi                            ; rank 0 (serving GPU)
    mov     esi, ebx                            ; kid
    lea     rdx, [rel g_sse_pop_code]
    mov     ecx, [rel g_sse_pop_hdr + SSE_RHDR_N_SLOTS]
    call    ssw_upload_and_swap
    test    rax, rax
    js      .slsh_err
    mov     rbp, rax                            ; total swap_ns

    ; Commit active candidate metadata
    lea     rdi, [rel g_sse_active_sha]
    lea     rsi, [rel g_sse_pop_hdr + SSE_RHDR_SHA256]
    mov     ecx, 4
    rep     movsq
    mov     [rel g_sse_active_kid], ebx
    mov     dword [rel g_ssj_force_next], 1     ; shadow-verify swapped champion on next token!
    inc     qword [rel g_sse_swap_applied]

    ; Print live hot-swap log (zero double 0x before sys_print_hex64!)
    lea     rdi, [rel msg_sse_swap1]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_swap2]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [rel msg_sse_swap3]
    call    sys_write_str
    mov     edi, [rel g_sse_pop_hdr + SSE_RHDR_GAIN_BPS]
    xor     eax, eax
    test    edi, edi
    cmovs   edi, eax
    call    sys_print_u64
    lea     rdi, [rel msg_sse_swap4]
    call    sys_write_str
    mov     edi, [rel g_sse_pop_hdr + SSE_RHDR_AA_NOISE_BPS]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_swap5]
    call    sys_write_str
    mov     rdi, rbp
    call    sys_print_u64
    lea     rdi, [rel msg_sse_swap6]
    call    sys_write_str
    mov     rdi, [rel g_sse_active_sha]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_nl]
    call    sys_write_str

    mov     eax, 1
    jmp     .slsh_out
.slsh_ok:
    xor     eax, eax
.slsh_out:
    add     rsp, 24
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.slsh_err:
    mov     eax, -1
    add     rsp, 24
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.slsh_err0:
    mov     eax, -1
    ret
.slsh_noop:
    xor     eax, eax
    ret

; ============================================================================
; 8. Signed Print, Real Activation Staging, Live Shadow Probe & Silicon Bench
; ============================================================================

; Internal: sse_print_i32(edi = signed i32)
sse_print_i32:
    push    rbx
    movsxd  rbx, edi
    test    rbx, rbx
    jns     .spi_pos
    lea     rdi, [rel msg_sse_minus]
    call    sys_write_str
    neg     rbx
.spi_pos:
    mov     rdi, rbx
    call    sys_print_u64
    pop     rbx
    ret

; Internal: sse_next_dma_seq() -> eax = next u32 nonzero seq (zeroes u64 sem on wrap)
sse_next_dma_seq:
    mov     rax, [rel g_sse_dma_sem_seq]
    inc     rax
    cmp     eax, 0xFFFFFFF0
    jb      .snds_ok
    mov     rdx, [rel g_sse_ctrl_va]
    mov     qword [rdx + SSE_CTRL_DMA_SEM_OFF], 0
    sfence
    mov     eax, 1
.snds_ok:
    mov     [rel g_sse_dma_sem_seq], rax
    ret

; Internal: sse_gpu1_reset_gdn_ab() -> eax = 0 OK, -1 err
; Thread-safe (uses rank-1 Async CE directly, never mutates g_active_gpu!).
sse_gpu1_reset_gdn_ab:
    push    rbx
    push    r12
    push    r13
    mov     r12, [rel g_sse_ctrl_va]
    mov     r13, [rel g_sse_aux_va]
    test    r12, r12
    jz      .sgrg_err
    test    r13, r13
    jz      .sgrg_err

    call    sse_next_dma_seq
    mov     ebx, eax                            ; seq32
    lea     rdi, [r12 + SSE_CTRL_DMA_PB_OFF]
    lea     rsi, [r13 + SSE_AUX_GDN_REF_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_A_OFF]
    mov     ecx, SSE_AUX_GDN_COPY_BYTES
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r13 + SSE_AUX_GDN_REF_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_B_OFF]
    mov     ecx, SSE_AUX_GDN_COPY_BYTES
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     edx, ebx
    call    ace_pb_emit_flush_rel_overwrite
    lea     rsi, [r12 + SSE_CTRL_DMA_PB_OFF]
    sub     rax, rsi
    shr     rax, 2
    mov     edx, eax
    mov     edi, 1                              ; rank 1 Async CE
    sfence
    call    ace_submit
    lea     rdi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     esi, ebx
    call    gpu_wait_u64
    test    rax, rax
    js      .sgrg_err
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.sgrg_err:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: sse_gpu1_zero_gdn_sync() -> eax = 0 OK, -1 err
; Zeroes 16 KiB monotonic GDN sync flags in both slot A and slot B on GPU 1.
sse_gpu1_zero_gdn_sync:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, [rel g_sse_ctrl_va]
    mov     r13, [rel g_sse_aux_va]
    mov     r14, [rel g_ssj_ctrl_va]
    test    r12, r12
    jz      .sgzgs_err
    test    r13, r13
    jz      .sgzgs_err
    test    r14, r14
    jz      .sgzgs_err
    call    sse_next_dma_seq
    mov     ebx, eax
    lea     rax, [r12 + SSE_CTRL_DMA_PB_OFF]
    ; 4 x 4 KiB -> slot A sync (16 KiB)
    mov     rdi, rax
    lea     rsi, [r14 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_A_OFF + SSE_AUX_GDN_SYNC_REL + 0x0000]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r14 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_A_OFF + SSE_AUX_GDN_SYNC_REL + 0x1000]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r14 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_A_OFF + SSE_AUX_GDN_SYNC_REL + 0x2000]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r14 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_A_OFF + SSE_AUX_GDN_SYNC_REL + 0x3000]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    ; 4 x 4 KiB -> slot B sync (16 KiB)
    mov     rdi, rax
    lea     rsi, [r14 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_B_OFF + SSE_AUX_GDN_SYNC_REL + 0x0000]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r14 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_B_OFF + SSE_AUX_GDN_SYNC_REL + 0x1000]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r14 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_B_OFF + SSE_AUX_GDN_SYNC_REL + 0x2000]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r14 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_AUX_GDN_B_OFF + SSE_AUX_GDN_SYNC_REL + 0x3000]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     edx, ebx
    call    ace_pb_emit_flush_rel_overwrite
    lea     rsi, [r12 + SSE_CTRL_DMA_PB_OFF]
    sub     rax, rsi
    shr     rax, 2
    mov     edx, eax
    mov     edi, 1
    sfence
    call    ace_submit
    lea     rdi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     esi, ebx
    call    gpu_wait_u64
    test    rax, rax
    js      .sgzgs_err
    xor     eax, eax
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.sgzgs_err:
    mov     eax, -1
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: sse_gpu1_zero_sk_ctr() -> eax = 0 OK, -1 err
; Zeroes 4 KiB GEMM split-K arrival counter slice on GPU 1.
sse_gpu1_zero_sk_ctr:
    push    rbx
    push    r12
    push    r13
    mov     r12, [rel g_sse_ctrl_va]
    mov     r13, [rel g_ssj_ctrl_va]
    test    r12, r12
    jz      .sgzsk_err
    test    r13, r13
    jz      .sgzsk_err
    call    sse_next_dma_seq
    mov     ebx, eax
    lea     rdi, [r12 + SSE_CTRL_DMA_PB_OFF]
    lea     rsi, [r13 + SSJ_CTRL_ZERO_4K_OFF]
    mov     rdx, [rel g_ssj_stage_va]
    add     rdx, SSE_STAGE_SK_CTR_OFF
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     edx, ebx
    call    ace_pb_emit_flush_rel_overwrite
    lea     rsi, [r12 + SSE_CTRL_DMA_PB_OFF]
    sub     rax, rsi
    shr     rax, 2
    mov     edx, eax
    mov     edi, 1
    sfence
    call    ace_submit
    lea     rdi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     esi, ebx
    call    gpu_wait_u64
    test    rax, rax
    js      .sgzsk_err
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.sgzsk_err:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; sse_capture_real_state(edi = is_prefill_b16) -> eax = 0 OK, -1 err
; Captures real GPU 0 layer activations (TP1_XNORM_OFF, ACT_BUFA_OFF, ACT_BUFC_OFF,
; ACT_STATE_OFF) and Layer-0 GDN state over NVLink into GPU 1 staging/aux slabs.
; Uses GPU 0 dedicated Async CE (NVC3B5 NON_PIPELINED + FLUSH_SYS).
sse_capture_real_state:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebp, edi                            ; is_prefill_b16 (0=decode, 1=prefill B=16)

    mov     r12, [rel g_sse_ctrl_va]
    mov     r13, [rel g_ssj_stage_va]
    mov     r14, [rel g_sse_aux_va]
    mov     r15, [rel g_ssj_ctrl_va]
    test    r12, r12
    jz      .scrs_err
    test    r13, r13
    jz      .scrs_err
    test    r14, r14
    jz      .scrs_err
    test    r15, r15
    jz      .scrs_err

    lea     r8, [rel g_dev]
    mov     r9, [r8 + G_ACT_VA]
    mov     r10, [rel g_tp1_scratch_va]
    test    r9, r9
    jz      .scrs_err
    test    r10, r10
    jz      .scrs_err

    call    sse_next_dma_seq
    mov     ebx, eax

    lea     rdi, [r12 + SSE_CTRL_DMA_PB_OFF]
    lea     rsi, [r10 + TP1_XNORM_OFF]
    lea     rdx, [r13 + SSE_STAGE_X_OFF]
    mov     ecx, 0x10000                        ; 64 KiB decode xnorm
    test    ebp, ebp
    jz      .scrs_xn_go
    mov     ecx, 0x40000                        ; 256 KiB prefill B=16 xnorm
.scrs_xn_go:
    call    ace_pb_emit_dma_1d_bare

    test    ebp, ebp
    jnz     .scrs_state
    ; Decode mode: also stage real bufA (qkv) and bufC (gate) for GDN
    mov     rdi, rax
    lea     r8, [rel g_dev]
    mov     r9, [r8 + G_ACT_VA]
    lea     rsi, [r9 + ACT_BUFA_OFF]
    lea     rdx, [r13 + SSE_STAGE_X_OFF + 0x10000]
    mov     ecx, 0x10000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     r8, [rel g_dev]
    mov     r9, [r8 + G_ACT_VA]
    lea     rsi, [r9 + ACT_BUFC_OFF]
    lea     rdx, [r13 + SSE_STAGE_X_OFF + 0x20000]
    mov     ecx, 0x10000
    call    ace_pb_emit_dma_1d_bare

    ; Stage Layer-0 real GDN recurrent state snapshot (conv0, conv1, ssm) + zero sync
    mov     rdi, rax
    lea     r8, [rel g_dev]
    mov     r9, [r8 + G_ST_VA]
    mov     rsi, r9
    lea     rdx, [r14 + SSE_AUX_GDN_REF_OFF + SSE_AUX_GDN_CONV0_REL]
    mov     ecx, ST_CONV_LAYER
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     r8, [rel g_dev]
    mov     r9, [r8 + G_ST_VA]
    lea     rsi, [r9 + ST_CONV1_OFF]
    lea     rdx, [r14 + SSE_AUX_GDN_REF_OFF + SSE_AUX_GDN_CONV1_REL]
    mov     ecx, ST_CONV_LAYER
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     r8, [rel g_dev]
    mov     r9, [r8 + G_ST_VA]
    lea     rsi, [r9 + ST_SSM_OFF]
    lea     rdx, [r14 + SSE_AUX_GDN_REF_OFF + SSE_AUX_GDN_SSM_REL]
    mov     ecx, ST_SSM_LAYER
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r15 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r14 + SSE_AUX_GDN_REF_OFF + SSE_AUX_GDN_SYNC_REL]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare

.scrs_state:
    ; Copy 256 B ACT_STATE_OFF into host-visible scratch first so decode mode clamps B=1 safely
    mov     rdi, rax
    lea     r8, [rel g_dev]
    mov     r9, [r8 + G_ACT_VA]
    lea     rsi, [r9 + ACT_STATE_OFF]
    lea     rdx, [r12 + SSE_CTRL_STATE_TMP_OFF]
    mov     ecx, 256
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r15 + SSJ_CTRL_ZERO_4K_OFF]
    lea     rdx, [r13 + SSE_STAGE_SK_CTR_OFF]
    mov     ecx, 0x1000
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     edx, ebx
    call    ace_pb_emit_flush_rel_overwrite

    lea     rsi, [r12 + SSE_CTRL_DMA_PB_OFF]
    sub     rax, rsi
    shr     rax, 2
    mov     edx, eax
    xor     edi, edi                            ; rank 0 Async CE
    sfence
    call    ace_submit
    lea     rdi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     esi, ebx
    call    gpu_wait_u64
    test    rax, rax
    js      .scrs_err
    lfence

    ; Guarantee B=1 in staged decode state even right after a multi-token prefill
    test    ebp, ebp
    jnz     .scrs_st_push
    mov     dword [r12 + SSE_CTRL_STATE_TMP_OFF + 16], 1
    sfence
.scrs_st_push:
    call    sse_next_dma_seq
    mov     ebx, eax
    lea     rdi, [r12 + SSE_CTRL_DMA_PB_OFF]
    lea     rsi, [r12 + SSE_CTRL_STATE_TMP_OFF]
    lea     rdx, [r13 + SSE_STAGE_AUX_OFF]
    mov     ecx, 256
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    lea     rsi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     edx, ebx
    call    ace_pb_emit_flush_rel_overwrite
    lea     rsi, [r12 + SSE_CTRL_DMA_PB_OFF]
    sub     rax, rsi
    shr     rax, 2
    mov     edx, eax
    xor     edi, edi
    sfence
    call    ace_submit
    lea     rdi, [r12 + SSE_CTRL_DMA_SEM_OFF]
    mov     esi, ebx
    call    gpu_wait_u64
    test    rax, rax
    js      .scrs_err

    mov     dword [rel g_sse_act_captured], 1
    xor     eax, eax
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.scrs_err:
    mov     eax, -1
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: sse_gpu0_run_probe_qmd(edi = kid) -> rax = src_qmd_ptr (0 on err)
; Executes rank 0's FIRST indexed QMD of `kid` standalone on GPU 0 using its LIVE
; dw48..dw49 PROGRAM_ADDRESS (Golden or Bank A/B!) via dedicated g_sse_g0_qmd_va.
; Never mutates G_QMD_VA or G_CTRL_VA! Main thread only (g_active_gpu == 0).
sse_gpu0_run_probe_qmd:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12d, edi                           ; kid
    mov     rbx, [rel g_sse_g0_qmd_va]
    mov     r13, [rel g_sse_g0_ctrl_va]
    test    rbx, rbx
    jz      .sg0p_err
    test    r13, r13
    jz      .sg0p_err

    xor     edi, edi
    mov     esi, r12d
    call    ssw_get_kernel
    test    rax, rax
    jz      .sg0p_err
    cmp     dword [rax + SSWK_N_QMDS], 0
    je      .sg0p_err

    xor     edi, edi
    mov     esi, r12d
    call    ssw_qmd_list_ptr
    mov     rbp, [rax]                          ; live src_qmd on GPU 0
    test    rbp, rbp
    jz      .sg0p_err

    ; Clone 1024 B QSLOT (preserves LIVE [rbp + 192] PROGRAM_ADDRESS + cbuf0!)
    mov     rdi, rbx
    mov     rsi, rbp
    mov     ecx, (QSLOT_STRIDE >> 3)
    rep     movsq

    and     dword [rbx + 4*4], (~(QMD_DW4_DEP_LINK | QMD_DW4_REL0_EN | 0x800) & 0xFFFFFFFF)
    mov     dword [rbx + QMD_DEP0_PTR_OFF], 0
    or      dword [rbx + 5*4], (QMD_DW5_INVALIDATE | QMD_DW5_INV_CONST)
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR

    lea     r9, [rbx + SSE_CBUF0_OFF]
    mov     [rbx + 32*4], r9d
    mov     rax, r9
    shr     rax, 32
    and     eax, 0x1FFFF
    or      eax, ((0x30 << 19) | QMD_DW33_CBUF0_INV)
    mov     [rbx + 33*4], eax
    mfence
    mov     eax, [rbx + SSW_QMD_PROG_ADDR_OFF]
    lfence

    inc     qword [rel g_sse_g0_sem_seq]
    mov     r10, [rel g_sse_g0_sem_seq]
    lea     r8, [r13 + SSE_CTRL_G0_PB_OFF]
    lea     r9, [r13 + SSE_CTRL_G0_SEM_OFF]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_WAIT_FOR_IDLE, 1)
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
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax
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
    lea     rdi, [r13 + SSE_CTRL_G0_SEM_OFF]
    mov     rsi, [rel g_sse_g0_sem_seq]
    call    gpu_wait_u64
    test    rax, rax
    js      .sg0p_err

    mov     rax, rbp                            ; return live src_qmd ptr
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sg0p_err:
    xor     eax, eax
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: sse_submit_live_shadow(edi = kid, esi = step) -> eax = 0 submitted, -1 err
; Runs GPU 0 standalone probe of live kid and submits async GPU 1 shadow verify.
sse_submit_live_shadow:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi                           ; kid
    mov     r13d, esi                           ; step
    cmp     r12d, SSW_KID_GDN_B8
    je      .ssls_err

    mov     edi, r12d
    call    sse_gpu0_run_probe_qmd
    test    rax, rax
    jz      .ssls_err
    mov     rbx, rax                            ; src_qmd ptr

    ; Compute x_va, x_bytes (K*2), y_va, y_bytes (N0 * (is_fp16 ? 2 : 4)) for B=1
    lea     r10, [rbx + SSE_CBUF0_OFF]
    mov     rcx, [r10 + 0x170]                  ; x_gpu0_va
    mov     r8d, [r10 + 0x184]                  ; K
    shl     r8d, 1                              ; x_bytes = K * 2 (FP16)
    test    r8d, r8d
    jnz     .ssls_xok
    mov     r8d, 10240
.ssls_xok:
    mov     r9, [r10 + 0x160]                   ; y_cand_gpu0_va
    mov     eax, [r10 + 0x188]                  ; N0 (bm32_multi)
    cmp     r12d, SSW_KID_I3_BM32
    je      .ssls_have_n
    cmp     r12d, SSW_KID_VFP6_BM32
    je      .ssls_have_n
    mov     eax, [r10 + 0x180]                  ; M (standard / SwiGLU)
.ssls_have_n:
    test    eax, eax
    jnz     .ssls_nok
    mov     eax, 5120
.ssls_nok:
    shl     eax, 2                              ; FP32 -> *4
    cmp     r12d, SSW_KID_I3_SWIGLU
    je      .ssls_f16
    cmp     r12d, SSW_KID_VFP6_SWIGLU
    je      .ssls_f16
    cmp     dword [r10 + 0x18c], 0
    je      .ssls_go
.ssls_f16:
    shr     eax, 1                              ; FP16 -> *2
.ssls_go:
    push    rax                                 ; [rsp+0] -> becomes [rsp+8] inside callee (y_bytes)
    mov     rdi, rbx                            ; gpu0_qmd_ptr
    mov     esi, r12d                           ; kid
    mov     edx, r13d                           ; step
    call    ssj_submit_shadow_qmd
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbx
    ret
.ssls_err:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; sse_live_probe_after_step(edi = step) -> eax = 1 submitted, 0 skipped, -1 err
; Called right after q38_forward_batch on GPU 0 when --spec-sass is enabled.
sse_live_probe_after_step:
    cmp     dword [rel g_spec_sass_enabled], 0
    je      .slpas_skip
    cmp     dword [rel g_ssj_pending], 0
    jne     .slpas_skip
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi                           ; step
    mov     ebx, [rel g_ssj_force_next]
    test    ebx, ebx
    jnz     .slpas_acq_force
    mov     edi, r12d
    call    ssj_should_sample
    test    eax, eax
    jz      .slpas_out0
    ; Routine sample: non-blocking try-lock on staging slab (0 stall if worker busy!)
    mov     eax, 1
    xchg    eax, [rel g_sse_stage_lock]
    test    eax, eax
    jnz     .slpas_out0
    jmp     .slpas_pick_k
.slpas_acq_force:
    mov     eax, 1
    xchg    eax, [rel g_sse_stage_lock]
    test    eax, eax
    jz      .slpas_clr_force
    pause
    jmp     .slpas_acq_force
.slpas_clr_force:
    mov     dword [rel g_ssj_force_next], 0
.slpas_pick_k:
    mov     edi, [rel g_sse_active_kid]
    test    edi, edi
    js      .slpas_def_k
    cmp     edi, SSW_KID_GDN_B8
    jne     .slpas_run
.slpas_def_k:
    xor     edi, edi                            ; kid 0 default (k_gemv_bn8_i3g128_bm32_multi_sm70)
.slpas_run:
    mov     esi, r12d
    call    sse_submit_live_shadow
    test    eax, eax
    js      .slpas_rel_err
    mov     eax, 1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.slpas_rel_err:
    mov     dword [rel g_sse_stage_lock], 0
    mov     eax, -1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.slpas_out0:
    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.slpas_skip:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; sse_run_bench_spec_sass() -> eax = 0 PASS, -1 FAIL
; Deterministic live silicon self-test (--bench-spec-sass):
;   (1) Golden 16-token TP=1 decode reference (us + SHA-256)
;   (2) Clean GPU 1 zero-copy P2P shadow judge pass (bad=0, nan=0)
;   (3) Live M5 strip_lds_wait fault injection at step 4 -> async GPU 1 shadow
;       detection -> SHA-256 ban -> revert to immutable Golden -> Mind-Git NVLink
;       vault restore -> deterministic replay -> 16/16 exact Token SHA-256 match
;   (4) 6-round interleaved ABBA 4W hw-timestamp GPU 1 benchmark on real captured
;       activations (kid=0, kid=4, kid=10) vs stall=11 conservative AND vs main
; ----------------------------------------------------------------------------
sse_run_bench_spec_sass:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (264 B -> 6 pushes+ret+264 = 320 B, 16B aligned):
    ;   [rsp+0..79]    SSE_EVAL_DESC (80 B)
    ;   [rsp+80..127]  SSE_ABBA_RES  (48 B)
    ;   [rsp+128..159] m5_sha256     (32 B)
    ;   [rsp+160]      tok_tmp       (u32)
    ;   [rsp+164]      m5_slot       (u32)
    ;   [rsp+168]      m5_kid        (u32)
    ;   [rsp+172]      m5_caught     (u32)
    ;   [rsp+176]      save_ns       (u64)
    ;   [rsp+184]      restore_ns    (u64)
    ;   [rsp+192]      t0_ns         (u64)
    ;   [rsp+200]      eval_ns       (u64)
    ;   [rsp+208]      overall_rc    (i32)
    ;   [rsp+212]      det_steps     (u32)
    ;   [rsp+216]      klist[3]      (3 x u32 = 12 B)
    ;   [rsp+232]      best_gold_ns  (u64)
    ;   [rsp+240]      best_cand_ns  (u64)
    ;   [rsp+248]      best_gain_bps (i32)
    ;   [rsp+252]      best_noise    (u32)
    ;   [rsp+256]      best_cmp      (i32)
    sub     rsp, 264
    mov     dword [rsp + 208], 0

    lea     rdi, [rel msg_sse_b_hdr]
    call    sys_write_str

    ; Find first active non-GDN decode kernel (prefer kid=0)
    mov     r12d, -1
    xor     ebx, ebx
.srbss_fk:
    cmp     ebx, 10
    jge     .srbss_fail
    cmp     ebx, SSW_KID_GDN_B8
    je      .srbss_fkn
    xor     edi, edi
    mov     esi, ebx
    call    ssw_get_kernel
    test    rax, rax
    jz      .srbss_fkn
    cmp     dword [rax + SSWK_N_QMDS], 0
    je      .srbss_fkn
    mov     r12d, ebx
    mov     r13, rax
    jmp     .srbss_fk_ok
.srbss_fkn:
    inc     ebx
    jmp     .srbss_fk
.srbss_fk_ok:
    mov     [rsp + 168], r12d

    ; --- (1) Golden 16-token TP=1 reference (warmup + timed) ---
    lea     rdi, [rel g_sse_bench_ref_toks]
    mov     esi, -1
    call    ssw_run_16_decode
    test    rax, rax
    js      .srbss_fail
    lea     rdi, [rel g_sse_bench_ref_toks]
    mov     esi, -1
    call    ssw_run_16_decode
    test    rax, rax
    js      .srbss_fail
    mov     r14, rax                            ; ref_ns
    lea     rdi, [rel g_sse_bench_ref_toks]
    mov     esi, 64
    lea     rdx, [rel g_sse_bench_sha_ref]
    call    vis_sha256

    lea     rdi, [rel msg_sse_b_ref]
    call    sys_write_str
    mov     rax, r14
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_us_sha]
    call    sys_write_str
    mov     rdi, [rel g_sse_bench_sha_ref]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_nl]
    call    sys_write_str

    ; --- (2) Clean GPU 1 zero-copy P2P shadow judge on Golden kid ---
    mov     edi, r12d
    xor     esi, esi
    call    sse_submit_live_shadow
    test    eax, eax
    js      .srbss_fail
    call    ssj_wait_verdict
    mov     ebx, eax                            ; 1=PASS, -1=FAULT
    lea     rdi, [rel msg_sse_b_cln]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    cmp     ebx, 1
    jne     .srbss_cln_fail
    lea     rdi, [rel msg_sse_b_cln_ok]
    call    sys_write_str
    mov     rax, [rel g_ssj_ctrl_va]
    mov     edi, [rax + 0x2000 + 8]             ; first_idx
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_fd_xor]
    call    sys_write_str
    mov     rax, [rel g_ssj_ctrl_va]
    mov     edi, [rax + 0x2000 + 12]            ; xor_acc
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_nl]
    call    sys_write_str
    jmp     .srbss_m5
.srbss_cln_fail:
    lea     rdi, [rel msg_sse_b_cln_bad]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_bad_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_nan]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_nan_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_nl]
    call    sys_write_str
    mov     dword [rsp + 208], -1

.srbss_m5:
    ; --- (3) Live M5 strip_lds_wait fault injection + Mind-Git rollback + 16/16 replay ---
    mov     dword [rel g_ssj_fault_flag], 0
    mov     dword [rsp + 172], 0                ; m5_caught = 0
    mov     dword [rsp + 212], 0                ; det_steps = 0
    mov     qword [rsp + 176], 0                ; save_ns
    mov     qword [rsp + 184], 0                ; restore_ns

    ; Build real 1-bit M5 strip_lds_wait mutant (prefer tight epilogue LDS->FADD reduction)
    mov     rdi, [r13 + SSWK_HOST_PTR]
    lea     rsi, [rel g_sse_pop_code]
    mov     edx, [r13 + SSWK_N_SLOTS]
    mov     ecx, [r13 + SSWK_LOOP_END]
    inc     ecx
    lea     r8d, [edx - 1]
    cmp     ecx, r8d
    jle     .srbss_m5_call
    mov     ecx, [r13 + SSWK_LOOP_START]
    mov     r8d, [r13 + SSWK_LOOP_END]
.srbss_m5_call:
    call    ssm_inject_fault_m5
    test    eax, eax
    js      .srbss_fail
    mov     [rsp + 164], eax                    ; m5_slot

    lea     rdi, [rel g_sse_pop_code]
    mov     esi, [r13 + SSWK_N_SLOTS]
    shl     rsi, 4
    lea     rdx, [rsp + 128]                    ; m5_sha256
    call    vis_sha256

    call    q38_engine_reset
    lea     rdi, [rel ssw_bench_prompt]
    mov     esi, 16
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .srbss_fail
    mov     [rsp + 160], eax                    ; next input tok

    call    sys_clock_ns
    mov     [rsp + 192], rax

    xor     ebx, ebx                            ; step = 0..15
    xor     r15d, r15d                          ; injected_flag = 0
.srbss_m5_lp:
    cmp     ebx, 16
    jge     .srbss_m5_done

    ; If fault was injected at step 4, wait/poll GPU 1 async verdict at step boundary (step 5)
    cmp     r15d, 1
    jne     .srbss_m5_chkinj
    call    ssj_wait_verdict
    cmp     eax, -1
    jne     .srbss_m5_was_clean
    ; Caught real M5 mismatch on GV100 silicon!
    mov     dword [rsp + 172], 1
    mov     eax, ebx
    sub     eax, 4
    mov     [rsp + 212], eax                    ; det_steps = step - 4
    mov     dword [rel g_ssj_fault_flag], 0
    lea     rdi, [rsp + 128]
    call    ssj_ban_add
    xor     edi, edi
    mov     esi, r12d
    call    ssw_revert_golden
    test    rax, rax
    js      .srbss_fail
    call    sys_clock_ns
    mov     rbp, rax
    xor     edi, edi                            ; vault slot 0
    mov     esi, [rel g_nvl_vault_full]
    xor     edx, edx
    call    mg_vault_restore
    test    rax, rax
    js      .srbss_fail
    call    sys_clock_ns
    sub     rax, rbp
    mov     [rsp + 184], rax                    ; restore_ns
    ; Restore exact step, pos, and next_tok from Mind-Git slot 0
    xor     edi, edi
    call    mg_vault_get_slot
    mov     ebx, [rax + MGS_STEP]               ; rewind step = 4
    mov     ecx, [rax + MGS_NEXT_TOK]
    mov     [rsp + 160], ecx
    mov     r15d, 2                             ; recovered!
    jmp     .srbss_m5_fwd

.srbss_m5_was_clean:
    ; If silent at step 5..6, keep checking up to step 7 then revert cleanly
    cmp     ebx, 7
    jl      .srbss_m5_fwd
    xor     edi, edi
    mov     esi, r12d
    call    ssw_revert_golden
    mov     r15d, 2
    jmp     .srbss_m5_fwd

.srbss_m5_chkinj:
    cmp     r15d, 0
    jne     .srbss_m5_fwd
    cmp     ebx, 4
    jne     .srbss_m5_fwd
    ; Save Mind-Git NVLink vault slot 0 BEFORE swapping live M5 mutant!
    call    sys_clock_ns
    mov     rbp, rax
    xor     edi, edi                            ; slot 0
    lea     esi, [ebx + 16]                     ; pos = 20
    mov     edx, ebx                            ; step = 4
    mov     ecx, [rsp + 160]                    ; next_tok
    mov     r8d, [rel g_nvl_vault_full]
    xor     r9d, r9d
    call    mg_vault_save
    test    rax, rax
    js      .srbss_fail
    call    sys_clock_ns
    sub     rax, rbp
    mov     [rsp + 176], rax                    ; save_ns
    xor     edi, edi
    mov     esi, r12d
    lea     rdx, [rel g_sse_pop_code]
    mov     ecx, [r13 + SSWK_N_SLOTS]
    call    ssw_upload_and_swap
    test    rax, rax
    js      .srbss_fail
    mov     r15d, 1

.srbss_m5_fwd:
    lea     rdi, [rsp + 160]
    mov     esi, 1
    lea     edx, [ebx + 16]
    call    q38_forward_batch
    test    eax, eax
    js      .srbss_fail
    lea     rcx, [rel g_sse_bench_rep_toks]
    mov     [rcx + rbx*4], eax
    mov     [rsp + 160], eax

    ; While M5 mutant is active, submit async GPU 1 shadow check after token
    cmp     r15d, 1
    jne     .srbss_m5_nxt
    mov     edi, r12d
    mov     esi, ebx
    call    sse_submit_live_shadow
    test    eax, eax
    js      .srbss_fail

.srbss_m5_nxt:
    inc     ebx
    jmp     .srbss_m5_lp

.srbss_m5_done:
    call    sys_clock_ns
    sub     rax, [rsp + 192]
    mov     r14, rax                            ; total replay+m5 ns

    lea     rdi, [rel g_sse_bench_rep_toks]
    mov     esi, 64
    lea     rdx, [rel g_sse_bench_sha_rep]
    call    vis_sha256

    lea     rdi, [rel msg_sse_b_m5_hdr]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_m5_s1]
    call    sys_write_str
    mov     edi, [rsp + 164]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_m5_s2]
    call    sys_write_str
    mov     rax, [rsp + 176]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_sse_rp_nl]
    call    sys_write_str

    cmp     dword [rsp + 172], 0
    je      .srbss_m5_pr_sil
    lea     rdi, [rel msg_sse_b_m5_det]
    call    sys_write_str
    mov     edi, [rsp + 212]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_bad]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_bad_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_nan]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_nan_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_fidx]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_first_idx]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_fd_xor]
    call    sys_write_str
    mov     edi, [rel g_ssj_last_xor_acc]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_fd_rus]
    call    sys_write_str
    mov     rax, [rsp + 184]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_m5_ban]
    call    sys_write_str
    lea     rdi, [rsp + 128]
    call    ssj_ban_contains
    mov     edi, eax
    call    sys_print_u64
    lea     rdi, [rel msg_sse_fd_sha]
    call    sys_write_str
    mov     rdi, [rsp + 128]
    call    sys_print_hex64
    lea     rdi, [rel msg_sse_nl]
    call    sys_write_str
    jmp     .srbss_m5_pr_rep
.srbss_m5_pr_sil:
    lea     rdi, [rel msg_sse_b_m5_sil]
    call    sys_write_str
.srbss_m5_pr_rep:
    lea     rdi, [rel msg_sse_b_m5_rep]
    call    sys_write_str
    mov     rax, r14
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_us_sha]
    call    sys_write_str
    mov     rdi, [rel g_sse_bench_sha_rep]
    call    sys_print_hex64

    ; Check 16/16 exact token & SHA-256 equality
    lea     r8, [rel g_sse_bench_sha_ref]
    lea     r9, [rel g_sse_bench_sha_rep]
    xor     eax, eax
    xor     ecx, ecx
.srbss_cmps:
    mov     rdx, [r8 + rcx*8]
    xor     rdx, [r9 + rcx*8]
    or      rax, rdx
    inc     ecx
    cmp     ecx, 4
    jl      .srbss_cmps
    test    rax, rax
    jnz     .srbss_m5_bad
    lea     rdi, [rel msg_sse_b_m5_mat]
    call    sys_write_str
    jmp     .srbss_abba
.srbss_m5_bad:
    lea     rdi, [rel msg_sse_b_m5_mis]
    call    sys_write_str
    mov     dword [rsp + 208], -1

.srbss_abba:
    ; --- (4) 6-round interleaved ABBA GPU 1 hw-timestamp benchmark ---
    lea     rdi, [rel msg_sse_b_ab_hdr]
    call    sys_write_str

    call    sse_arena_alloc
    test    eax, eax
    js      .srbss_fail
    call    sse_ensure_rng_seeded

    mov     dword [rsp + 216], SSW_KID_I3_BM32  ; kid 0: k_gemv_bn8_i3g128_bm32_multi_sm70
    mov     dword [rsp + 220], SSW_KID_GDN_B8   ; kid 4: k_gdn_decode_fused_b8_sm70
    mov     dword [rsp + 224], SSW_KID_GEMM_I3  ; kid 10: k_gemm_i3g128_rd32_h884_sm70

    xor     r12d, r12d                          ; idx = 0..2
.srbss_ab_lp:
    cmp     r12d, 3
    jge     .srbss_ab_done
    mov     r13d, [rsp + 216 + r12*4]           ; kid

    ; Capture matching real activation (decode B=1 for kid 0,4; prefill B=16 for kid 10)
    call    q38_engine_reset
    lea     rdi, [rel ssw_bench_prompt]
    mov     esi, 16
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .srbss_ab_err
    mov     [rsp + 160], eax
    cmp     r13d, SSW_KID_GEMM_I3
    jge     .srbss_cap_pf
    lea     rdi, [rsp + 160]
    mov     esi, 1
    mov     edx, 16
    call    q38_forward_batch
    test    eax, eax
    js      .srbss_ab_err
    xor     edi, edi
    call    sse_capture_real_state
    jmp     .srbss_cap_dn
.srbss_cap_pf:
    mov     edi, 1
    call    sse_capture_real_state
.srbss_cap_dn:
    test    eax, eax
    js      .srbss_ab_err

    mov     edi, r13d
    mov     rsi, rsp                            ; desc
    call    sse_build_default_desc
    test    eax, eax
    js      .srbss_ab_nxt

    ; (i) Conservative stall=11 (uploaded to g_sse_cand_va + 64K) vs tight main Golden!
    lea     rdi, [rel g_sse_tune_best_code]
    mov     rsi, [rsp + SSE_ED_GOLD_HOST]
    mov     ecx, [rsp + SSE_ED_N_SLOTS]
    shl     ecx, 1
    rep     movsq
    lea     rdi, [rel g_sse_tune_best_code]
    mov     esi, [rsp + SSE_ED_LOOP_START]
    mov     edx, [rsp + SSE_ED_LOOP_END]
    mov     ecx, [rsp + SSE_ED_N_SLOTS]
    call    ssw_inflate_stalls_legal
    mov     rdi, [rel g_sse_cand_va]
    add     rdi, SSW_SLOT_BYTES                 ; alt baseline slot (+64 KiB)
    lea     rsi, [rel g_sse_tune_best_code]
    mov     ecx, [rsp + SSE_ED_N_SLOTS]
    shl     ecx, 1
    rep     movsq
    mfence
    mov     rax, [rel g_sse_cand_va]
    mov     eax, [rax + SSW_SLOT_BYTES]
    lfence

    mov     r14, [rsp + SSE_ED_GOLD_PROG_VA]    ; save immutable Golden VA
    mov     rax, [rel g_sse_cand_va]
    add     rax, SSW_SLOT_BYTES
    mov     [rsp + SSE_ED_GOLD_PROG_VA], rax    ; baseline = stall=11 conservative
    mov     rdi, rsp
    mov     rsi, [rsp + SSE_ED_GOLD_HOST]       ; cand = tight main Golden
    xor     edx, edx
    lea     rcx, [rsp + 80]                     ; SSE_ABBA_RES
    call    sse_eval_abba
    mov     [rsp + SSE_ED_GOLD_PROG_VA], r14    ; restore immutable Golden VA
    test    eax, eax
    js      .srbss_ab_err

    lea     rdi, [rel msg_sse_b_abc1]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_abc2]
    call    sys_write_str
    mov     rdi, [rsp + 80 + SSE_AR_GOLD_MED_NS]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_abc3]
    call    sys_write_str
    mov     rdi, [rsp + 80 + SSE_AR_CAND_MED_NS]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_abc4]
    call    sys_write_str
    mov     edi, [rsp + 80 + SSE_AR_GAIN_BPS]
    call    sse_print_i32
    lea     rdi, [rel msg_sse_b_abc5]
    call    sys_write_str
    mov     edi, [rsp + 80 + SSE_AR_AA_NOISE_BPS]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_b_abc6]
    call    sys_write_str
    mov     edi, [rsp + 80 + SSE_AR_CMP_RC]
    call    sse_print_i32
    lea     rdi, [rel msg_sse_b_abc7]
    call    sys_write_str
    mov     edi, [rsp + 80 + SSE_AR_PROMOTED]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk9]
    call    sys_write_str
    mov     rdi, [rel g_sse_ts_fallback_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_nl]
    call    sys_write_str

    ; (ii) 16-iter live PT + mutator search vs tuned main Golden
    mov     rdi, [rsp + SSE_ED_GOLD_HOST]
    mov     esi, [rsp + SSE_ED_N_SLOTS]
    shl     rsi, 4
    lea     rdx, [rel g_sse_gold_sha]
    call    vis_sha256
    call    sse_ridge_reset
    mov     rdi, [rsp + SSE_ED_GOLD_HOST]
    mov     esi, r13d
    mov     edx, [rsp + SSE_ED_N_SLOTS]
    mov     rcx, [rsp + 80 + SSE_AR_CAND_MED_NS]
    call    sse_pt_init
    test    eax, eax
    js      .srbss_ab_nxt

    mov     qword [rsp + 232], 0
    mov     qword [rsp + 240], 0
    mov     dword [rsp + 248], -1000000
    mov     dword [rsp + 252], 0
    mov     dword [rsp + 256], 0
    xor     ebx, ebx
    xor     ebp, ebp                            ; valid evals
.srbss_pt_lp:
    cmp     ebx, 16
    jge     .srbss_pt_pr
    mov     r15, [rel g_sse_eval_count]
    mov     rdi, rsp
    mov     esi, ebx
    and     esi, (SSE_N_REPLICAS - 1)
    xor     edx, edx
    lea     rcx, [rsp + 200]
    call    sse_run_one_pt_iter
    test    eax, eax
    js      .srbss_pt_pr
    cmp     r15, [rel g_sse_eval_count]
    je      .srbss_pt_nxt
    inc     ebp
    mov     ecx, [rel g_sse_last_abba + SSE_AR_GAIN_BPS]
    cmp     ebp, 1
    je      .srbss_pt_upd
    cmp     dword [rel g_sse_last_abba + SSE_AR_CMP_RC], 0
    jne     .srbss_pt_nxt
    cmp     ecx, [rsp + 248]
    jle     .srbss_pt_nxt
.srbss_pt_upd:
    mov     [rsp + 248], ecx
    mov     rcx, [rel g_sse_last_abba + SSE_AR_GOLD_MED_NS]
    mov     [rsp + 232], rcx
    mov     rcx, [rel g_sse_last_abba + SSE_AR_CAND_MED_NS]
    mov     [rsp + 240], rcx
    mov     ecx, [rel g_sse_last_abba + SSE_AR_AA_NOISE_BPS]
    mov     [rsp + 252], ecx
    mov     ecx, [rel g_sse_last_abba + SSE_AR_CMP_RC]
    mov     [rsp + 256], ecx
.srbss_pt_nxt:
    inc     ebx
    jmp     .srbss_pt_lp
.srbss_pt_pr:
    lea     rdi, [rel msg_sse_b_abm1]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk3]
    call    sys_write_str
    mov     edi, ebp
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk4]
    call    sys_write_str
    mov     rdi, [rsp + 232]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk5]
    call    sys_write_str
    mov     rdi, [rsp + 240]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk6]
    call    sys_write_str
    mov     edi, [rsp + 248]
    test    ebp, ebp
    jnz     .srbss_pt_pg
    xor     edi, edi
.srbss_pt_pg:
    call    sse_print_i32
    lea     rdi, [rel msg_sse_tk7]
    call    sys_write_str
    mov     edi, [rsp + 252]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_tk8]
    call    sys_write_str
    mov     edi, [rsp + 256]
    call    sse_print_i32
    lea     rdi, [rel msg_sse_tk9]
    call    sys_write_str
    mov     rdi, [rel g_sse_ts_fallback_cnt]
    call    sys_print_u64
    lea     rdi, [rel msg_sse_nl]
    call    sys_write_str

.srbss_ab_nxt:
    inc     r12d
    jmp     .srbss_ab_lp

.srbss_ab_done:
    call    sse_arena_free
    lea     rdi, [rel msg_sse_b_done]
    call    sys_write_str
    mov     edi, [rsp + 208]
    call    sse_print_i32
    lea     rdi, [rel msg_sse_rp_nl]
    call    sys_write_str
    mov     eax, [rsp + 208]
    add     rsp, 264
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.srbss_ab_err:
    call    sse_arena_free
.srbss_fail:
    lea     rdi, [rel msg_sse_b_fail]
    call    sys_write_str
    mov     eax, -1
    add     rsp, 264
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; SPEC_SASS_EVOLVE_INC
