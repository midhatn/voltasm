; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; serve_scale_runtime.inc - Pure x86-64 NASM PR #4 Scale Runtime Wiring for
;   Dual-V100 TP=2 Qwen3.8-27B (Included at bottom of qwen38_engine.asm)
;
; Subsystems:
;   1. Hybrid DDR4 Unified Radix Prefix Cache (--prefix-cache [MiB]):
;      - 256K-token capacity, 2 MiB MAP_HUGETLB + SYS_mbind(Node 0) + vmovntdq
;      - Layer-wise Overlapped Concurrent Dual-GPU NVC3B5 Async Copy Engine DMA
;        (2x2 MiB ping-pong staging per GPU; CPU AVX2 NT copy overlaps GPU PCIe!)
;      - Supports BOTH Q8_0_64 KV (Diamond / --kv-q8) and FP16 KV (GGUF default)
;      - Enforces g_conv_parity, g_kv_fp16_valid_end, rope_delta, namespace_salt,
;        and 4-path PFX_SLF_DMA_INFLIGHT eviction guard.
;   2. Continuous Trajectory Batching (B=1..16, --batch-max N, --bench-batch):
;      - Native SM70 BN=16 / BN=32 HMMA.884 GEMV (V100-FP6 & INT8 g=64) reading
;        27B weights ONCE across all B=2..16 slots / Sarathi / TETRIS rows <= 32!
;      - Per-slot isolated GDN states (75 MiB + private 10 KiB L2 sync flag inside
;        each slot's 80 MiB slab tail -> 0 cross-slot contention!) & per-slot KV
;      - ReplaySSM exact rollback (k_delta128_flush_tail_sm70) verification
;      - Sarathi chunked prefill + decode piggybacking (C_prefill + B_decode <= 32)
;   3. 72-Thread AVX2 HGCA-Exact Host-RAM Attention (--hgca, --hgca-threads N,
;      --bench-hgca):
;      - Zero-libc SYS_clone + SYS_futex persistent worker pool (up to 72T)
;      - Multi-threaded hgca_attn_q8_0_64_avx2 + hgca_lse_merge_avx2 reduction
;      - Live Dual-V100 real-tensor numerical parity check vs GPU Q8_0_64 FlashDec
;   4. Silicon-Lottery Asymmetric TP=2 Probe (--tp-asym auto):
;      - Startup <2 ms concurrent Dual-V100 NVC3B5 HBM2 bandwidth probe
;      - Enforces r >= 1.030 MLP crossover guard (symmetric 8704/8704 when r<1.030)
; ============================================================================
%ifndef PR4_SCALE_RUNTIME_INC
%define PR4_SCALE_RUNTIME_INC

; Non-overlapping Async CE Pushbuffer & Semaphore slots inside ACE_PB_VA (64 KiB):
;   SP-TP  uses PB +0x0000..+0x25D4, sem +0x8000
;   Vision uses PB +0x4000..+0x47FF, sem +0x8100
;   Prefix uses PB +0x5000..+0x7FFF (12 KiB), sem +0x8200
;   Scale  uses PB +0x3000..+0x37FF (2 KiB),  sem +0x8300
%define PFX_ACE_PB_OFF          0x5000
%define PFX_ACE_SEM_OFF         0x8200
%define PR4_ACE_PB_OFF          0x3000
%define PR4_ACE_SEM_OFF         0x8300

; Prefix cache dual-port ping-pong staging: 2 x 3 MiB = 6 MiB/rank
;   Half 0: +0x000000 (3 MiB: holds 2.81 MiB conv OR 1.5 MiB SSM layer OR 2 MiB FP16/1.06 MiB Q8 KV block!)
;   Half 1: +0x300000 (3 MiB: second ping-pong half for true CPU<->PCIe overlap!)
%define PFX_STAGE_HALF_BYTES    0x400000
%define PFX_STAGE_TOTAL_BYTES   0x800000

; Per-slot free tail inside each 80 MiB ST_TOTAL_BYTES slab (0x4DD0000..0x4FFFFFF = 2.18 MiB FREE!)
%define ST_SLOT_SYNC_OFF        0x4E00000   ; 4 x 16 KiB = 64 KiB private per-slot/per-subchunk GDN sync_va
%define ST_SLOT_STATE_OFF       0x4E10000   ; 256 B  private per-slot state_va (4 x 64 B sub-chunks)

; Continuous batching QMD arena & static pushbuffer offset inside G_CTRL_VA
%define PBT_MAX_QMDS            4096
%define PBT_QMD_ARENA_BYTES     (PBT_MAX_QMDS * QSLOT_STRIDE)  ; 4 MiB BAR1 WC
%define PBT_GDN_DESC_STRIDE     64          ; sizeof(GdnSlotDesc), 64 B aligned
%define PBT_GDN_DESC_OFF        0x3D0000    ; Top 192 KiB of 4 MiB BAR1 WC arena (48L x 4 waves x 16 slots x 64 B; +0 B VRAM, leaves 3,904 QMDs!)
%define PBT_GDN_SPEC_MAX_WAVE   6           ; Law 7 co-residency cap for spec_mode=1 (24*6=144 <= 160 resident CTAs @ blk=512, regs=64)
%define PBT_ATTN_DESC_STRIDE    64          ; sizeof(AttnSlotDesc), 64 B aligned
%define PBT_ATTN_DESC_OFF       0x3A0000    ; 64 KiB inside 4 MiB BAR1 WC arena (16L x 4 waves x 16 slots x 64 B; disjoint from 0x3D0000 GDN desc!)
%define PBT_ATTN_SPLIT_K        40          ; static T14-Bc32 split_k (exact 0-ULP match vs single-slot B=1..8)
%define PBT_ATTN_SK_ACT_MAX_B   20          ; 20 * 12 * 40 * 1032 = 9.45 MiB <= 10.0 MiB ACT_SK_OFF
%define PBT_ATTN_SK_OVF_OFF     (ACT_BUFB_OFF + 0x100000) ; 16.0 MiB free tail for 21 <= B_wave <= 32 (15.12 MiB)
%define CTRL_PB_PBT_OFF         0x0580      ; 32 B static compute PB for batched graph
%define CTRL_PB_ONE_OFF         0x0500      ; 32 B scratch single-QMD PB (HGCA live check)
%define CTRL_PBT_STATES_OFF     0x7400      ; 16 * 64 B = 1024 B host mirror of slot states
%define CTRL_PBT_T20_VAL_OFF    0xB000      ; [<=32, 20] f32 <= 2560 B (0xB000..0xBBFF free in 64 KiB G_CTRL_VA)
%define CTRL_PBT_T20_ID_OFF     0xBC00      ; [<=32, 20] u32 <= 2560 B (0xBC00..0xC7FF free in 64 KiB G_CTRL_VA)
%define CTRL_PBT_DF2_T16_VAL_OFF 0xC800     ; [<=16, 16] f32 <= 1024 B (0xC800..0xCBFF free in 64 KiB G_CTRL_VA)
%define CTRL_PBT_DF2_T16_ID_OFF  0xCC00     ; [<=16, 16] u32 <= 1024 B (0xCC00..0xCFFF free in 64 KiB G_CTRL_VA)

; HGCA worker pool limits & Linux clone/futex syscalls
%define HGCA_MAX_WORKERS        72
%define HGCA_WORKER_STACK_SZ    65536
%define SYS_clone               56
%define SYS_exit                60
%define SYS_futex               202
%define SYS_sched_getaffinity   204
%define CLONE_THREAD_FLAGS      0x00050F00  ; VM|FS|FILES|SIGHAND|THREAD|SYSVSEM
%define FUTEX_WAIT_PRIVATE      128
%define FUTEX_WAKE_PRIVATE      129

; Exported symbols to main.asm & serve_runtime.inc
global g_serve_mode
global g_pfx_budget_mib, g_pfx_active
global g_pc_evict_only, g_pc_min_tokens, g_host_reserve_mib, g_embed_host_mode
global g_pfx_last_restore_ns, g_pfx_last_save_ns
global g_pfx_last_cached_toks, g_pfx_last_slot_id, g_pfx_ctx
global g_batch_max, g_bench_batch
global g_hgca_enabled, g_hgca_threads, g_bench_hgca
global g_tp_asym_mode, g_tp_asym_ffn0, g_tp_asym_ffn1, g_tp_asym_ratio_milli
global g_dec_inv_all
global q38_pr4_init, q38_pr4_shutdown, q38_check_host_ram_and_auto_embed
global q38_pfx_lookup_and_restore, q38_pfx_peek_longest, q38_pfx_save_checkpoint, q38_pfx_save_checkpoint_async
global q38_pfx_async_fence, q38_async_kv_poll_hook, q38_pfx_print_stats
global q38_pfx_effective_ns_salt, pr4_pfx_ce_submit_kv_blk
global pbt_fill_slot_kv_q8, pbt_build_graph
global g_pbt_kv_va, g_pbt_kv_slot_bytes, g_pbt_qmd_va, g_pbt_st_va, g_pbt_nqmd, g_pbt_first_qmd, g_pbt_last_qmd, g_pbt_fa_qmd_cnt
global g_kv_v_center_va
global q38_batch_reset_slot, q38_batch_clone_slot_gpu, q38_batch_forward_ragged
global q38_run_bench_batch, q38_run_bench_hgca, q38_tp_asym_probe
global q38_hgca_attention_mt

extern gg_im_end, write_f64_2dp, sys_munmap

section .rodata
align 8
pr4_d_1e6:      dq 1000000.0
pr4_d_1e9:      dq 1000000000.0
pr4_d_1000:     dq 1000.0
pr4_d_64m:      dq 67108864.0
pr4_d_1030:     dq 1.030
pr4_d_1095:     dq 1.095
pr4_f_00625:    dd 0x3d800000               ; 1.0 / sqrt(256.0) = 0.0625f
pr4_f_neg_inf:  dd 0xff800000

m_pfx_init1:    db "[PrefixCache] Initialized ", 0
m_pfx_init2:    db " MiB DDR4 URC (slots=", 0
m_pfx_init3:    db ", kv_blks=", 0
m_pfx_init4:    db ", kv_mode=", 0
m_pfx_q8:       db "Q8_0_64", 0
m_pfx_k8v4:     db "K8V4", 0
m_pfx_fp4:      db "FP4-NoPE", 0
m_pfx_f16:      db "FP16", 0
m_pfx_init5:    db ", NVC3B5_overlapped=1, flags=", 0
m_pfx_end:      db ")", 10, 0
m_pfx_err:      db "[ERR] Prefix cache initialization failed!", 10, 0
m_pfx_ce_tout:  db "[ERR] Prefix cache NVC3B5 DMA timeout!", 10, 0
m_mem_mi_err:   db "[ERR] Host RAM admission: failed to read /proc/meminfo", 10, 0
m_mem_pfx_deny: db "[ERR] Host RAM admission denied for --prefix-cache (requested=", 0
m_mem_eh_deny:  db "[ERR] Host RAM admission denied for --embed-host (requested=", 0
m_mem_av:       db " MiB, avail=", 0
m_mem_res:      db " MiB, reserve=", 0
m_mem_end:      db " MiB)", 10, 0
m_auto_eh_on1:  db "[AUTO] Enabled --embed-host (est_vram=", 0
m_auto_eh_on2:  db " MiB > limit=", 0
m_auto_eh_on3:  db " MiB, embd=", 0
m_auto_eh_sk1:  db "[AUTO] Skipped --embed-host: insufficient host RAM (need=", 0

m_asym_h1:      db "[TP-Asym] Dual-V100 NVC3B5 HBM2 probe: GPU0=", 0
m_asym_h2:      db " GB/s, GPU1=", 0
m_asym_h3:      db " GB/s, ratio=", 0
m_asym_sym:     db " (< 1.030 guard) -> staying symmetric (8704/8704)", 10, 0
m_asym_84:      db " (>= 1.030) -> recommended 8448/8960 (symmetric 8704/8704 loader active)", 10, 0
m_asym_81:      db " (>= 1.095) -> recommended 8192/9216 (symmetric 8704/8704 loader active)", 10, 0

m_pbt_init1:    db "[Batch] Continuous batching engine ready (batch_max=", 0
m_pbt_init2:    db ", BN16/BN32 HMMA, +", 0
m_pbt_init3:    db " MiB/GPU VRAM)", 10, 0
m_pbt_hdr:      db "=== Dual-V100 Continuous Batching + BN16/32 + Sarathi + ReplaySSM Benchmark ===", 10, 0
m_pbt_row1:     db "  B=", 0
m_pbt_row2:     db " (tile=BN", 0
m_pbt_row3:     db "): ", 0
m_pbt_row4:     db " ms/step -> ", 0
m_pbt_row5:     db " tok/s agg (parity_vs_B1=", 0
m_pbt_row6:     db "/16 BIT-EXACT)", 10, 0
m_pbt_sar1:     db "  Sarathi (C_prefill=16 + B_decode=8, B_tot=24, BN32): ", 0
m_pbt_sar2:     db " ms/step -> ", 0
m_pbt_sar3:     db " tok/s agg (decode_parity=", 0
m_pbt_sar4:     db "/8, prefill_parity=", 0
m_pbt_sar5:     db "/1 BIT-EXACT)", 10, 0
m_pbt_tet1:     db "  TETRIS uneven verify (K={4,3,2,1}, B_tot=10, BN16): ", 0
m_pbt_tet2:     db " ms/step (parity=", 0
m_pbt_tet3:     db "/4 BIT-EXACT)", 10, 0
m_pbt_rpl1:     db "  ReplaySSM rollback (K=8, acc=3, rej=5): ", 0
m_pbt_rpl2:     db " ms (post-rollback next_tok=", 0
m_pbt_rpl3:     db ", ref=", 0
m_pbt_rpl4:     db ", BIT-EXACT=", 0
m_pbt_rpl5:     db ")", 10, 0
m_pbt_need_dia: db "[ERR] Continuous batching (--batch-max > 1 / --bench-batch) requires V100-FP6 Diamond model with Q8_0_64 KV", 10, 0

m_hgca_init1:   db "[HGCA-Exact] Initialized ", 0
m_hgca_init2:   db "-thread AVX2+FMA worker pool (zero-libc SYS_clone+futex)", 10, 0
m_hgca_hdr:     db "=== 72T AVX2 HGCA-Exact Live Dual-V100 Parity & DDR4 Roofline Benchmark ===", 10, 0
m_hgca_par1:    db "  Live Layer-63 Q8_0_64 KV (L=", 0
m_hgca_par2:    db ", 12 Q-heads, real GPU tensors): max_abs_err=", 0
m_hgca_par3:    db " (mean_abs_err=", 0
m_hgca_par4:    db ", L2_norm_Q=", 0
m_hgca_par5:    db ") -> PASS", 10, 0
m_hgca_bw1:     db "  AVX2 DDR4 Q8_0_64 Attention (T=", 0
m_hgca_bw2:     db ", L=", 0
m_hgca_bw3:     db ", 16L x 2KVh): ", 0
m_hgca_bw4:     db " ms (", 0
m_hgca_bw5:     db " GB/s)", 10, 0
m_hgca_need_q8: db "[ERR] --bench-hgca requires Q8_0_64 KV cache (--kv-q8 or Diamond model)", 10, 0

section .bss
alignb 64
g_serve_mode:           resd 1
g_pfx_budget_mib:       resd 1
g_pfx_active:           resd 1
g_pc_evict_only:        resd 1              ; 1 = skip normal release snapshots, dump only on diverging eviction
g_pc_min_tokens:        resd 1              ; minimum held token count for evict-only dump (default 1024)
g_host_reserve_mib:     resd 1              ; host RAM safety reserve in MiB (default 1536)
g_embed_host_mode:      resd 1              ; 0 = auto, 1 = explicit --embed-host, -1 = explicit --no-embed-host
g_pfx_last_cached_toks: resd 1
g_pfx_last_slot_id:     resd 1
g_pfx_last_restore_ns:  resq 1
g_pfx_last_save_ns:     resq 1
g_pfx_stage_va:         resq 2              ; 8 MiB/rank (2x4 MiB ping-pong) GPU-mappable sysmem
g_pfx_df2_tail_off:     resq 1              ; byte offset of DFlash2 5L ring tail inside GDN buffer
g_akv_in_poll:          resd 1              ; re-entrancy guard for gpu_wait_u64 poll hook
alignb 64
g_async_kv_st:          resb AKVS_SIZE
alignb 8
g_async_kv_ops:         resb AKVO_SIZE
alignb 8
g_urc_df2_ops:          resb DF2O_SIZE
g_pfx_ce_seq:           resq 2              ; monotonic host sem seq for PFX_ACE_SEM_OFF
alignb 64
g_pfx_ctx:              resb PFX_CTX_SIZE

alignb 64
g_dec_inv_all:          resd 1              ; llm.asm 1948c13a: 1 -> invalidate C$ on head QMD
g_tp_asym_mode:         resd 1              ; 0=off, 1=auto
g_tp_asym_ffn0:         resd 1              ; local FFN rows on rank 0 (default 8704)
g_tp_asym_ffn1:         resd 1              ; local FFN rows on rank 1 (default 8704)
g_tp_asym_ratio_milli:  resd 1              ; r * 1000
g_pr4_ce_seq:           resq 2

; Continuous Batching state (B = 1..16)
alignb 64
g_batch_max:            resd 1              ; default 1 (1..16)
g_bench_batch:          resd 1
g_pbt_inited:           resd 1
g_pbt_vram_mib:         resd 1
g_pbt_qmd_va:           resq 2              ; 4 MiB BAR1 WC QMD arena per rank
g_pbt_st_va:            resq 2              ; (batch_max - 1) * ST_TOTAL_BYTES per rank
g_pbt_kv_va:            resq 2              ; (batch_max - 1) * 16 * kv_layer_bytes per rank
g_pbt_kv_slot_bytes:    resq 1              ; bytes per slot KV slab (16 * layer_bytes)
g_pbt_first_qmd:        resq 2
g_pbt_last_qmd:         resq 2
g_pbt_nqmd:             resd 2
g_pbt_global_ar_seq:    resd 1              ; monotonic AR call_seq (shared with g_call_seq!)
g_pbt_cache_valid:      resd 1
g_pbt_cache_jspec:      resd 1
g_pbt_want_t20:         resd 1              ; 0 = greedy argmax tail, 1 = k_pr7_top20_merge_sm70 tail
g_pbt_cache_t20:        resd 1              ; cached tail mode for g_pbt_cache_valid
g_pbt_tap_ar512:        resd 1              ; 1 = emit AR512 (tap_en=0) on tap layers [5,19,33,47,61]
g_pbt_cache_tap512:     resd 1              ; cached tap-AR512 mode for g_pbt_cache_valid
g_pbt_cache_n:          resd 1
g_pbt_cache_btot:       resd 1
g_pbt_cache_slots:      resd 16
g_pbt_cache_ks:         resd 16
g_pbt_slot_pos:         resd 16
g_pbt_slot_cseq:        resd 16
g_pbt_slot_cpar:        resd 16
%ifndef ATTN_MULTISLOT_LEGACY
alignb 8
g_pbt_fa_qmd_ptrs:      resq (2 * 4 * 16)   ; [rank][wave][fa_idx] Stage-1 FA QMD VA for dynamic grid_y trim
g_pbt_fa_qmd_cnt:       resd (2 * 4)        ; [rank][wave] recorded Stage-1 FA QMD count (0..16)
g_pbt_fa_last_gy:       resd (2 * 4)        ; [rank][wave] last written grid_y (init PBT_ATTN_SPLIT_K)
%endif
alignb 64
g_par_ctx:              resb PCTX_SIZE
alignb 64
g_pbt_bench_toks:       resd 64
g_pbt_bench_slots:      resd 16
g_pbt_bench_ks:         resd 16
g_pbt_bench_out:        resd 64
g_pbt_ref_toks:         resd 32
alignb 64
g_pbt_merged_t20_val:   resd (32 * 20)      ; 2560 B host-merged target Top-20 logits
g_pbt_merged_t20_id:    resd (32 * 20)      ; 2560 B host-merged target Top-20 canonical IDs

; 72T AVX2 HGCA-Exact thread pool state
alignb 64
g_hgca_enabled:         resd 1
g_hgca_threads:         resd 1
g_bench_hgca:           resd 1
g_hgca_pool_inited:     resd 1
g_hgca_n_threads:       resd 1              ; total active threads (1..72, incl. main thread)
g_hgca_futex_gen:       resd 1              ; monotonically bumped to wake workers
g_hgca_shutdown:        resd 1              ; 1 -> workers exit
g_hgca_pending:         resd 1              ; atomic remaining workers in current job
g_hgca_alive:           resd 1              ; atomic live worker count (n_threads - 1)
g_hgca_stacks:          resq HGCA_MAX_WORKERS
g_hgca_job_ptr:         resq 1              ; current HgcaMtJob*
alignb 64
; Per-thread partial LSE outputs for up to 72 threads x 12 Q-heads (or B<=8):
;   To stay cache-line-isolated: each worker t gets 12*256*4 = 12288 B O + 64B m + 64B l -> allocated via mmap on init!
g_hgca_part_buf:        resq 1              ; 72 * 16384 B = 1.125 MiB mmap'd on init
g_hgca_cpu_mask:        resq 16             ; 128 B cpu_set_t for sched_getaffinity

section .text

; ============================================================================
; 0a. Host-RAM Startup Admission & VRAM-Overflow Auto --embed-host Gate
; ============================================================================
; i32 q38_check_host_ram_and_auto_embed() -> eax = 0 ok, -1 explicit denial
q38_check_host_ram_and_auto_embed:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (104 B -> 6 pushes + ret + 104 = 160B, 16B aligned!):
    ;   [0..63] = AutoEmbedParams, [64] = embd_bytes, [72] = avail_mib, [80] = est_vram_mib, [88] = limit_mib
    sub     rsp, 104

    mov     qword [rsp + 64], 0
    mov     qword [rsp + 72], 0
    mov     eax, [rel g_embed_host_mode]
    test    eax, eax
    js      .cae_ok                         ; explicit --no-embed-host

    ; Exact dry-run weight + embedding size from loaded checkpoint (zero VRAM alloc)
    cmp     qword [rel g_vfp6_dir], 0
    je      .cae_est_gguf
    mov     edi, [rel g_n_ranks]
    lea     rsi, [rsp + 64]
    call    st_vfp6_estimate_vram_tp2
    jmp     .cae_got_w
.cae_est_gguf:
    lea     rdi, [rsp + 64]
    call    q38_gguf_estimate_vram_tp2
.cae_got_w:
    mov     r12, rax                        ; weights_bytes (or -1)

    ; Compute embd_req_mib = ceil(embd_bytes / 1 MiB) + 64 MiB sysmem headroom (or default 1384 MiB)
    mov     rax, [rsp + 64]
    test    rax, rax
    jz      .cae_def_embd
    add     rax, 0xFFFFF
    shr     rax, 20
    add     rax, 64
    mov     r13, rax
    jmp     .cae_read_mi
.cae_def_embd:
    mov     r13d, SS_DEF_EMBD_HOST_MIB

.cae_read_mi:
    xor     edi, edi
    lea     rsi, [rsp + 72]
    call    meminfo_read_avail_mib
    mov     ebx, eax                        ; 0 ok, -1 err
    mov     ebp, [rel g_host_reserve_mib]

    ; Explicit --embed-host: fail closed if /proc/meminfo unreadable or insufficient host RAM
    cmp     dword [rel g_embed_host_mode], 0
    jle     .cae_auto
    test    ebx, ebx
    js      .cae_mi_fail
    mov     rdi, [rsp + 72]
    mov     rsi, rbp
    mov     rdx, r13
    call    mem_admit_host_mib
    test    eax, eax
    jnz     .cae_ok
    lea     rdi, [rel m_mem_eh_deny]
    call    sys_write_str
    mov     rdi, r13
    call    sys_print_u64
    lea     rdi, [rel m_mem_av]
    call    sys_write_str
    mov     rdi, [rsp + 72]
    call    sys_print_u64
    lea     rdi, [rel m_mem_res]
    call    sys_write_str
    mov     rdi, rbp
    call    sys_print_u64
    lea     rdi, [rel m_mem_end]
    call    sys_write_str
    jmp     .cae_fail
.cae_mi_fail:
    lea     rdi, [rel m_mem_mi_err]
    call    sys_write_str
    jmp     .cae_fail

.cae_auto:
    ; Graceful skip if /proc/meminfo unreadable or weight dry-run unavailable
    test    ebx, ebx
    js      .cae_ok
    test    r12, r12
    jle     .cae_ok

    ; weights_mib = ceil(weights_bytes / 1 MiB)
    lea     rax, [r12 + 0xFFFFF]
    shr     rax, 20
    mov     [rsp + AEP_WEIGHTS_MIB], rax

    ; Effective batch_max (accounts for --bench-batch raising to 16)
    mov     r14d, [rel g_batch_max]
    cmp     dword [rel g_bench_batch], 0
    je      .cae_bm_ok
    cmp     r14d, 16
    jae     .cae_bm_ok
    mov     r14d, 16
.cae_bm_ok:
    cmp     r14d, 1
    jae     .cae_bm_ge1
    mov     r14d, 1
.cae_bm_ge1:

    ; kv_pool_bytes: TP=1 allocates 2 head-halves on GPU 0 and skips FP16 G_KV_VA when Q8/FP4 active!
    cmp     dword [rel g_tp1_mode], 0
    je      .cae_kv_tp2
    cmp     dword [rel g_kv_q8], 0
    je      .cae_tp1_fp4
    mov     rax, [rel g_kv_q8_layer_bytes]
    shl     rax, 5                          ; 2 halves * 16 FA layers
    jmp     .cae_kv_done
.cae_tp1_fp4:
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .cae_tp1_fp16
    mov     rax, [rel g_kv_fp4_layer_bytes]
    shl     rax, 5                          ; 2 halves * 16 FA layers
    jmp     .cae_kv_done
.cae_tp1_fp16:
    mov     rax, (2 * KV_TOTAL_BYTES)
    jmp     .cae_kv_done
.cae_kv_tp2:
    ; kv_pool_bytes = KV_TOTAL_BYTES + active Q8/FP4 slab + (batch_eff - 1) * kv_slab
    mov     rax, KV_TOTAL_BYTES
    mov     rcx, KV_TOTAL_BYTES
    cmp     dword [rel g_kv_q8], 0
    je      .cae_chk_fp4
    mov     rcx, [rel g_kv_q8_layer_bytes]
    shl     rcx, 4
    add     rax, rcx
    jmp     .cae_kv_bat
.cae_chk_fp4:
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .cae_kv_bat
    mov     rcx, [rel g_kv_fp4_layer_bytes]
    shl     rcx, 4
    add     rax, rcx
.cae_kv_bat:
    mov     edx, r14d
    dec     edx
    jz      .cae_kv_done
    imul    rcx, rdx
    add     rax, rcx
.cae_kv_done:
    add     rax, 0xFFFFF
    shr     rax, 20
    mov     [rsp + AEP_KV_POOL_MIB], rax

    ; scratch_bytes = fixed runtime slabs + G_WF16_VA + RoPE + NVRM rings/lmem + DF2 + batch ST/QMD
    cmp     dword [rel g_tp1_mode], 0
    je      .cae_sc_tp2
    mov     rax, (PROG_ARENA_BYTES + QMD_ARENA_BYTES + ACT_TOTAL_BYTES + (2 * ST_TOTAL_BYTES) + TP1_SCRATCH_BYTES + (19 << 20))
    add     rax, [rel g_rope_invf_off]
    add     rax, 0x1000
    mov     rdx, (1 << 20)
    cmp     dword [rel df2_enabled], 0
    je      .cae_tp1_wf_chk
    mov     rdx, (6 << 20)
.cae_tp1_wf_chk:
    mov     rsi, (176 << 20)
    cmp     dword [rel g_tp1_needs_wf16_dq], 0
    cmovnz  rdx, rsi
    add     rax, rdx
    cmp     dword [rel df2_enabled], 0
    je      .cae_sc_done
    ; TP=1 DFlash2: aux0 (68 MiB) + aux1 (44 MiB) + VFP6 (1522 MiB) or FP8 (1910 MiB) + optional 1-bit (156 MiB)
    add     rax, (DF2_AUX_TOTAL_BYTES + TP1_DF2_AUX1_BYTES)
    mov     rdx, 0x5F200000                 ; VFP6: 788 + 668 + 66 = 1522 MiB
    mov     rsi, 0x77600000                 ; FP8:  988 + 856 + 66 = 1910 MiB
    cmp     dword [rel df2_mode], 2
    cmove   rdx, rsi
    add     rax, rdx
    cmp     dword [rel g_lmh_1bit_kg], 0
    je      .cae_sc_done
    add     rax, (2 * LMH1B_ALLOC_BYTES)
    jmp     .cae_sc_done
.cae_sc_tp2:
    mov     rax, (PROG_ARENA_BYTES + QMD_ARENA_BYTES + ACT_TOTAL_BYTES + ST_TOTAL_BYTES + PEER_TOTAL_BYTES + (19 << 20))
    add     rax, [rel g_rope_invf_off]
    add     rax, 0x1000
    mov     ecx, [rel g_decode_raw]
    or      ecx, [rel g_decode_compact]
    or      ecx, [rel g_vis_n_images]
    cmp     qword [rel g_vis_mmproj_path], 0
    je      .cae_w16_d
    or      ecx, 1
.cae_w16_d:
    cmp     qword [rel g_vfp6_dir], 0
    je      .cae_w16_c
    or      ecx, 1
.cae_w16_c:
    mov     rdx, (1 << 20)
    mov     rsi, (176 << 20)
    test    ecx, ecx
    cmovnz  rdx, rsi
    add     rax, rdx
    cmp     dword [rel df2_enabled], 0
    je      .cae_sc_bat
    add     rax, (DF2_AUX_TOTAL_BYTES + 0x40E00000)
    mov     ecx, [rel g_df2_ret_cap]
    cmp     ecx, 16384
    jne     .cae_chk_df2r32
    add     rax, (88 << 20)
    jmp     .cae_chk_lmh1b
.cae_chk_df2r32:
    cmp     ecx, 32768
    jne     .cae_chk_lmh1b
    add     rax, (174 << 20)
.cae_chk_lmh1b:
    cmp     dword [rel g_lmh_1bit_kg], 0
    je      .cae_sc_bat
    add     rax, LMH1B_ALLOC_BYTES
.cae_sc_bat:
    mov     edx, r14d
    dec     edx
    jz      .cae_sc_done
    imul    rcx, rdx, ST_TOTAL_BYTES
    add     rax, rcx
    add     rax, PBT_QMD_ARENA_BYTES
.cae_sc_done:
    add     rax, 0xFFFFF
    shr     rax, 20
    mov     [rsp + AEP_SCRATCH_MIB], rax

    ; vram_total_mib = gpu0_fb (TP=1) or min(gpu0_fb, gpu1_fb) (TP=2) >> 20
    xor     edi, edi
    call    gpu_get_fb_size
    mov     r15, rax
    cmp     dword [rel g_tp1_mode], 0
    jne     .cae_fb_ok
    mov     edi, 1
    call    gpu_get_fb_size
    cmp     rax, r15
    cmovb   r15, rax
.cae_fb_ok:
    shr     r15, 20
    mov     [rsp + AEP_VRAM_TOTAL_MIB], r15
    mov     qword [rsp + AEP_VRAM_MARGIN_MIB], SS_DEF_VRAM_MARGIN_MIB
    mov     rax, [rsp + 72]
    mov     [rsp + AEP_HOST_AVAIL_MIB], rax

    ; Protect any explicit --prefix-cache budget inside effective host reserve
    mov     eax, [rel g_pfx_budget_mib]
    mov     rdx, rbp
    test    eax, eax
    jz      .cae_res_ok
    add     rdx, rax
    add     rdx, 16
.cae_res_ok:
    mov     [rsp + AEP_HOST_RESERVE_MIB], rdx
    mov     [rsp + AEP_EMBD_HOST_MIB], r13d
    mov     dword [rsp + AEP_EXPLICIT_MODE], 0

    mov     rax, [rsp + AEP_WEIGHTS_MIB]
    add     rax, [rsp + AEP_KV_POOL_MIB]
    add     rax, [rsp + AEP_SCRATCH_MIB]
    mov     [rsp + 80], rax
    mov     rax, r15
    sub     rax, SS_DEF_VRAM_MARGIN_MIB
    mov     [rsp + 88], rax

    mov     rdi, rsp
    call    mem_should_auto_embed_host
    cmp     eax, AUTO_EMBD_ON_AUTO
    je      .cae_enable
    cmp     eax, AUTO_EMBD_SKIP_LOW_RAM
    je      .cae_skip_log
    jmp     .cae_ok

.cae_enable:
    mov     dword [rel g_embed_host], 1
    lea     rdi, [rel m_auto_eh_on1]
    call    sys_write_str
    mov     rdi, [rsp + 80]
    call    sys_print_u64
    lea     rdi, [rel m_auto_eh_on2]
    call    sys_write_str
    mov     rdi, [rsp + 88]
    call    sys_print_u64
    lea     rdi, [rel m_auto_eh_on3]
    call    sys_write_str
    mov     rdi, r13
    call    sys_print_u64
    lea     rdi, [rel m_mem_av]
    call    sys_write_str
    mov     rdi, [rsp + 72]
    call    sys_print_u64
    lea     rdi, [rel m_mem_res]
    call    sys_write_str
    mov     rdi, [rsp + AEP_HOST_RESERVE_MIB]
    call    sys_print_u64
    lea     rdi, [rel m_mem_end]
    call    sys_write_str
    jmp     .cae_ok

.cae_skip_log:
    lea     rdi, [rel m_auto_eh_sk1]
    call    sys_write_str
    mov     rdi, r13
    call    sys_print_u64
    lea     rdi, [rel m_mem_av]
    call    sys_write_str
    mov     rdi, [rsp + 72]
    call    sys_print_u64
    lea     rdi, [rel m_mem_res]
    call    sys_write_str
    mov     rdi, [rsp + AEP_HOST_RESERVE_MIB]
    call    sys_print_u64
    lea     rdi, [rel m_mem_end]
    call    sys_write_str
.cae_ok:
    xor     eax, eax
    jmp     .cae_ret
.cae_fail:
    mov     eax, -1
.cae_ret:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 0. PR #4 Master Init & Shutdown
; ============================================================================
q38_pr4_init:
    push    rbx
    push    r12
    mov     dword [rel g_tp_asym_ffn0], FFN_LOCAL
    mov     dword [rel g_tp_asym_ffn1], FFN_LOCAL
    mov     dword [rel g_tp_asym_ratio_milli], 1000
    mov     dword [rel g_dec_inv_all], 1

    ; 1. Optional --tp-asym auto probe (< 2 ms)
    cmp     dword [rel g_tp_asym_mode], 0
    je      .pr4_no_asym
    call    q38_tp_asym_probe
    test    rax, rax
    js      .pr4_fail
.pr4_no_asym:

    ; 2. Optional --prefix-cache [MiB] DDR4 URC + NVC3B5 Async DMA staging
    cmp     dword [rel g_pfx_budget_mib], 0
    je      .pr4_no_pfx
    call    q38_pfx_init_engine
    test    rax, rax
    js      .pr4_fail
.pr4_no_pfx:

    ; 3. Optional --batch-max N (>1), --bench-batch, or --bench-joint-spec [2..4] arenas
    cmp     dword [rel g_bench_jspec], 0
    je      .pr4_no_jsp_pre
    call    q38_jspec_preflight_init
    test    eax, eax
    js      .pr4_fail
.pr4_no_jsp_pre:
    mov     eax, [rel g_batch_max]
    cmp     dword [rel g_bench_batch], 0
    je      .pr4_chk_bm
    cmp     eax, 16
    jae     .pr4_chk_bm
    mov     dword [rel g_batch_max], 16
    mov     eax, 16
.pr4_chk_bm:
    cmp     eax, 1
    jbe     .pr4_no_batch
    call    q38_batch_init_engine
    test    rax, rax
    js      .pr4_fail
    cmp     dword [rel g_bench_jspec], 0
    je      .pr4_no_batch
    mov     edi, [rel g_bench_jspec]
    call    q38_jspec_init
    test    eax, eax
    js      .pr4_fail
.pr4_no_batch:

    ; 4. Optional --hgca / --bench-hgca 72T AVX2 thread pool
    mov     eax, [rel g_hgca_enabled]
    or      eax, [rel g_bench_hgca]
    jz      .pr4_ok
    call    q38_hgca_init_pool
    test    rax, rax
    js      .pr4_fail

.pr4_ok:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret
.pr4_fail:
    mov     rax, -1
    pop     r12
    pop     rbx
    ret

q38_pr4_shutdown:
    push    rbx
    call    q38_pfx_async_fence
    call    q38_jspec_shutdown
    call    q38_loop_shutdown
    call    sse_stop
    cmp     dword [rel g_hgca_pool_inited], 0
    je      .pr4s_no_hgca
    call    q38_hgca_destroy_pool
.pr4s_no_hgca:
    cmp     dword [rel g_pfx_active], 0
    je      .pr4s_done
    lea     rdi, [rel g_pfx_ctx]
    call    pfx_destroy
    mov     dword [rel g_pfx_active], 0
.pr4s_done:
    pop     rbx
    ret

; ============================================================================
; 1. Dual-V100 NVC3B5 Async Copy Engine Helper (dedicated non-overlapping PB!)
;    Uses ACE_PB_VA + PFX_ACE_PB_OFF (0x5000) and ACE_PB_VA + PFX_ACE_SEM_OFF (0x8200)
; ============================================================================

; pr4_pfx_ce_submit_1d(edi = rank, rsi = src_va, rdx = dst_va, ecx = bytes) -> rax = target_seq
pr4_pfx_ce_submit_1d:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    call    ace_ctx_ptr
    mov     rbx, rax
    mov     r13, [rbx + ACE_PB_VA]
    lea     r8,  [r13 + PFX_ACE_SEM_OFF]
    add     r13, PFX_ACE_PB_OFF

    lea     r9, [rel g_pfx_ce_seq]
    inc     qword [r9 + r12*8]
    mov     r10, [r9 + r12*8]

    mov     rdi, r13
    ; rsi=src, rdx=dst, ecx=bytes
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax
    mov     rsi, r8
    mov     rdx, r10
    call    ace_pb_emit_rel64_host

    sub     rax, r13
    shr     rax, 2
    mov     edi, r12d
    mov     rsi, r13
    mov     edx, eax
    push    r10
    call    ace_submit
    pop     rax
    pop     r13
    pop     r12
    pop     rbx
    ret

; pr4_pfx_ce_wait(edi = rank, rsi = target_seq) -> rax = 0 OK / <0 timeout
pr4_pfx_ce_wait:
    push    rbx
    mov     ebx, edi
    call    ace_ctx_ptr
    mov     rdi, [rax + ACE_PB_VA]
    add     rdi, PFX_ACE_SEM_OFF
    call    gpu_wait_u64
    pop     rbx
    ret

; pr4_pfx_ce_submit_kv_blk(edi = rank, rsi = stage_va, edx = blk_idx, ecx = is_h2d) -> rax = target_seq
;   Builds ONE batched NVC3B5 pushbuffer for all 16 Full-Attn layers of 64-tok block `blk_idx`!
;   Supports FP16 (32 DMAs = 1184 B), Q8_0_64 (64 DMAs = 2336 B), K8V4 (64 DMAs = 2336 B),
;   and FP4-NoPE (96 DMAs = 3488 B) -- all well within the 12 KiB PFX_ACE_PB_OFF budget!
pr4_pfx_ce_submit_kv_blk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; [rsp+0]=rank, [rsp+8]=stage_va, [rsp+16]=blk_idx, [rsp+24]=is_h2d, [rsp+32]=pb_start

    mov     [rsp + 0], edi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    mov     [rsp + 24], ecx

    call    ace_ctx_ptr
    mov     rbx, rax
    mov     r12, [rbx + ACE_PB_VA]
    add     r12, PFX_ACE_PB_OFF
    mov     [rsp + 32], r12                 ; pb_start
    mov     rbp, r12                        ; pb_cur

    mov     eax, [rsp + 0]
    imul    rax, G_STRIDE
    lea     r13, [rel g_dev]
    add     r13, rax                        ; dev_ptr

    mov     r14, [rsp + 8]                  ; stage_cur
    xor     r15d, r15d                      ; fa = 0..15

    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .pkb_fp4_lp
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pkb_k8v4_lp
    cmp     dword [rel g_kv_q8], 0
    je      .pkb_fp16_lp

    ; --- Q8_0_64 KV: 16 layers x 4 sub-tensors (K_q8 32K, K_sc 2K, V_q8 32K, V_sc 2K) ---
.pkb_q8_lp:
    cmp     r15d, 16
    jae     .pkb_q8_extra
    mov     r8, r15
    imul    r8, [rel g_kv_q8_layer_bytes]
    add     r8, [r13 + G_KV_Q8_VA]          ; layer base (K_q8[0])
    mov     eax, [rel g_max_seq]
    mov     r9, rax
    shl     r9, 9                           ; max_seq * 512 (K_q8 / V_q8 plane size)
    mov     r10, rax
    shl     r10, 5                          ; max_seq * 32  (K_sc / V_sc plane size)
    mov     r11d, [rsp + 16]                ; blk_idx

    ; 1. K_q8: 64 * 512 = 32768 B at layer_base + blk_idx * 32768
    mov     rax, r11
    shl     rax, 15
    lea     rdx, [r8 + rax]                 ; vram_va
    mov     rsi, r14                        ; host_stage_va
    cmp     dword [rsp + 24], 0
    jne     .pkb_q8_kq_h2d
    xchg    rsi, rdx
.pkb_q8_kq_h2d:
    mov     rdi, rbp
    mov     ecx, 32768
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 32768
    add     r8, r9                          ; K_sc base

    ; 2. K_sc: 64 * 32 = 2048 B at K_sc_base + blk_idx * 2048
    mov     rax, r11
    shl     rax, 11
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_q8_ks_h2d
    xchg    rsi, rdx
.pkb_q8_ks_h2d:
    mov     rdi, rbp
    mov     ecx, 2048
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 2048
    add     r8, r10                         ; V_q8 base

    ; 3. V_q8: 32768 B
    mov     rax, r11
    shl     rax, 15
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_q8_vq_h2d
    xchg    rsi, rdx
.pkb_q8_vq_h2d:
    mov     rdi, rbp
    mov     ecx, 32768
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 32768
    add     r8, r9                          ; V_sc base

    ; 4. V_sc: 2048 B
    mov     rax, r11
    shl     rax, 11
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_q8_vs_h2d
    xchg    rsi, rdx
.pkb_q8_vs_h2d:
    mov     rdi, rbp
    mov     ecx, 2048
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 2048

    inc     r15d
    jmp     .pkb_q8_lp

.pkb_q8_extra:
    cmp     dword [rel g_loop_active], 0
    je      .pkb_emit_rel
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .pkb_emit_rel
    dec     eax
    shl     eax, 2
    mov     [rsp + 28], eax
    xor     r15d, r15d
.pkb_q8e_lp:
    cmp     r15d, [rsp + 28]
    jae     .pkb_emit_rel
    mov     eax, [rsp + 0]
    lea     r8, [rel g_loop_kv_q8_va]
    mov     r8, [r8 + rax*8]
    mov     rax, r15
    imul    rax, [rel g_kv_q8_layer_bytes]
    add     r8, rax
    mov     eax, [rel g_max_seq]
    mov     r9, rax
    shl     r9, 9
    mov     r10, rax
    shl     r10, 5
    mov     r11d, [rsp + 16]
    mov     rax, r11
    shl     rax, 15
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_q8e_1
    xchg    rsi, rdx
.pkb_q8e_1:
    mov     rdi, rbp
    mov     ecx, 32768
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 32768
    add     r8, r9
    mov     rax, r11
    shl     rax, 11
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_q8e_2
    xchg    rsi, rdx
.pkb_q8e_2:
    mov     rdi, rbp
    mov     ecx, 2048
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 2048
    add     r8, r10
    mov     rax, r11
    shl     rax, 15
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_q8e_3
    xchg    rsi, rdx
.pkb_q8e_3:
    mov     rdi, rbp
    mov     ecx, 32768
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 32768
    add     r8, r9
    mov     rax, r11
    shl     rax, 11
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_q8e_4
    xchg    rsi, rdx
.pkb_q8e_4:
    mov     rdi, rbp
    mov     ecx, 2048
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 2048
    inc     r15d
    jmp     .pkb_q8e_lp

    ; --- K8V4 KV (kv_mode=3): 16 layers x 4 sub-tensors (K_q8 32K, K_sc 2K, V_fp4 16K, V_sc 2K) ---
    ;   Exact 53,248 B/blk/layer -> 851,968 B/blk/rank; 64 DMAs * 36 B + 32 B rel = 2,336 B <= 12 KiB PB!
.pkb_k8v4_lp:
    cmp     r15d, 16
    jae     .pkb_emit_rel
    mov     r8, r15
    imul    r8, [rel g_kv_q8_layer_bytes]   ; max_seq * 832 B/layer
    add     r8, [r13 + G_KV_Q8_VA]          ; layer base (K_q8[0])
    mov     eax, [rel g_max_seq]
    mov     r9, rax
    shl     r9, 9                           ; max_seq * 512 (K_q8 plane size)
    mov     r10, rax
    shl     r10, 5                          ; max_seq * 32  (K_sc / V_sc plane size)
    mov     r11d, [rsp + 16]                ; blk_idx

    ; 1. K_q8: 64 * 512 = 32,768 B at layer_base + blk_idx * 32768
    mov     rax, r11
    shl     rax, 15
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_k8_kq_h2d
    xchg    rsi, rdx
.pkb_k8_kq_h2d:
    mov     rdi, rbp
    mov     ecx, 32768
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 32768
    add     r8, r9                          ; K_sc base (+max_seq * 512)

    ; 2. K_sc: 64 * 32 = 2,048 B at K_sc_base + blk_idx * 2048
    mov     rax, r11
    shl     rax, 11
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_k8_ks_h2d
    xchg    rsi, rdx
.pkb_k8_ks_h2d:
    mov     rdi, rbp
    mov     ecx, 2048
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 2048
    add     r8, r10                         ; V_fp4 base (+max_seq * 32)

    ; 3. V_fp4: 64 * 256 = 16,384 B at V_fp4_base + blk_idx * 16384
    mov     rax, r11
    shl     rax, 14
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_k8_vp_h2d
    xchg    rsi, rdx
.pkb_k8_vp_h2d:
    mov     rdi, rbp
    mov     ecx, 16384
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 16384
    shr     r9, 1                           ; max_seq * 256 (V_fp4 plane size)
    add     r8, r9                          ; V_sc base (+max_seq * 256)

    ; 4. V_sc: 64 * 32 = 2,048 B at V_sc_base + blk_idx * 2048
    mov     rax, r11
    shl     rax, 11
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_k8_vs_h2d
    xchg    rsi, rdx
.pkb_k8_vs_h2d:
    mov     rdi, rbp
    mov     ecx, 2048
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 2048

    inc     r15d
    jmp     .pkb_k8v4_lp

    ; --- FP4-NoPE KV: 16 layers x 6 sub-planes (40,960 B/blk/layer, 96 DMAs = 3488 B <= 12 KiB PB!) ---
.pkb_fp4_lp:
    cmp     r15d, 16
    jae     .pkb_emit_rel
    mov     eax, [rsp + 0]
    lea     r8, [rel g_kv_fp4_va]
    mov     r8, [r8 + rax*8]
    mov     rax, r15
    imul    rax, [rel g_kv_fp4_layer_bytes]
    add     r8, rax                         ; layer base
    mov     r11d, [rsp + 16]                ; blk_idx
    lea     r9, [rel g_kv_fp4_sub_off]

    ; 1. K_rope_q8: 64 * 128 = 8192 B
    mov     rax, r11
    shl     rax, 13
    mov     rdx, r8
    add     rdx, [r9 + 0]
    add     rdx, rax
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_fp4_0
    xchg    rsi, rdx
.pkb_fp4_0:
    mov     rdi, rbp
    mov     ecx, 8192
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 8192

    ; 2. K_rope_sc: 64 * 8 = 512 B
    mov     rax, r11
    shl     rax, 9
    mov     rdx, r8
    add     rdx, [r9 + 8]
    add     rdx, rax
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_fp4_1
    xchg    rsi, rdx
.pkb_fp4_1:
    mov     rdi, rbp
    mov     ecx, 512
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 512

    ; 3. K_nope_fp4: 64 * 192 = 12288 B
    imul    rax, r11, 12288
    mov     rdx, r8
    add     rdx, [r9 + 16]
    add     rdx, rax
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_fp4_2
    xchg    rsi, rdx
.pkb_fp4_2:
    mov     rdi, rbp
    mov     ecx, 12288
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 12288

    ; 4. K_nope_sc: 64 * 24 = 1536 B
    imul    rax, r11, 1536
    mov     rdx, r8
    add     rdx, [r9 + 24]
    add     rdx, rax
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_fp4_3
    xchg    rsi, rdx
.pkb_fp4_3:
    mov     rdi, rbp
    mov     ecx, 1536
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 1536

    ; 5. V_fp4: 64 * 256 = 16384 B
    mov     rax, r11
    shl     rax, 14
    mov     rdx, r8
    add     rdx, [r9 + 32]
    add     rdx, rax
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_fp4_4
    xchg    rsi, rdx
.pkb_fp4_4:
    mov     rdi, rbp
    mov     ecx, 16384
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 16384

    ; 6. V_sc: 64 * 32 = 2048 B
    mov     rax, r11
    shl     rax, 11
    mov     rdx, r8
    add     rdx, [r9 + 40]
    add     rdx, rax
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_fp4_5
    xchg    rsi, rdx
.pkb_fp4_5:
    mov     rdi, rbp
    mov     ecx, 2048
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 2048

    inc     r15d
    jmp     .pkb_fp4_lp

    ; --- FP16 KV: 16 layers x 2 sub-tensors (K 64 KiB + V 64 KiB = 128 KiB/layer) ---
.pkb_fp16_lp:
    cmp     r15d, 16
    jae     .pkb_fp16_extra
    mov     r8, r15
    imul    r8, KV_LAYER_BYTES
    add     r8, [r13 + G_KV_VA]             ; K layer base
    mov     eax, [rsp + 16]
    shl     rax, 16                         ; blk_idx * 65536 (64 tok * 2 KVh * 256 * 2 B)
    lea     rdx, [r8 + rax]                 ; K vram_va
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_f16_k_h2d
    xchg    rsi, rdx
.pkb_f16_k_h2d:
    mov     rdi, rbp
    mov     ecx, 65536
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 65536

    mov     eax, [rsp + 16]
    shl     rax, 16
    lea     rdx, [r8 + KV_V_OFF]
    add     rdx, rax                        ; V vram_va
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_f16_v_h2d
    xchg    rsi, rdx
.pkb_f16_v_h2d:
    mov     rdi, rbp
    mov     ecx, 65536
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 65536

    inc     r15d
    jmp     .pkb_fp16_lp

.pkb_fp16_extra:
    cmp     dword [rel g_loop_active], 0
    je      .pkb_emit_rel
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .pkb_emit_rel
    dec     eax
    shl     eax, 2
    mov     [rsp + 28], eax
    xor     r15d, r15d
.pkb_f16e_lp:
    cmp     r15d, [rsp + 28]
    jae     .pkb_emit_rel
    mov     eax, r15d
    shr     eax, 2
    mov     ecx, r15d
    and     ecx, 3
    imul    rax, LOOP_KV_PASS_STRIDE
    mov     edx, [rsp + 0]
    lea     r8, [rel g_loop_kv_va]
    add     rax, [r8 + rdx*8]
    imul    rcx, KV_LAYER_BYTES
    lea     r8, [rax + rcx]
    mov     eax, [rsp + 16]
    shl     rax, 16
    lea     rdx, [r8 + rax]
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_f16e_k
    xchg    rsi, rdx
.pkb_f16e_k:
    mov     rdi, rbp
    mov     ecx, 65536
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 65536
    mov     eax, [rsp + 16]
    shl     rax, 16
    lea     rdx, [r8 + LOOP_KV_V_OFF]
    add     rdx, rax
    mov     rsi, r14
    cmp     dword [rsp + 24], 0
    jne     .pkb_f16e_v
    xchg    rsi, rdx
.pkb_f16e_v:
    mov     rdi, rbp
    mov     ecx, 65536
    call    ace_pb_emit_dma_1d_bare
    mov     rbp, rax
    add     r14, 65536
    inc     r15d
    jmp     .pkb_f16e_lp

.pkb_emit_rel:
    mov     ecx, [rsp + 0]                  ; rank
    lea     r9, [rel g_pfx_ce_seq]
    inc     qword [r9 + rcx*8]
    mov     r10, [r9 + rcx*8]
    mov     rsi, [rbx + ACE_PB_VA]
    add     rsi, PFX_ACE_SEM_OFF
    mov     rdi, rbp
    mov     rdx, r10
    call    ace_pb_emit_rel64_host
    mov     r12, [rsp + 32]
    sub     rax, r12
    shr     rax, 2
    mov     edi, [rsp + 0]
    mov     rsi, r12
    mov     edx, eax
    push    r10
    call    ace_submit
    pop     rax

    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 2. Prefix Cache Engine Init, Overlapped NVC3B5 Restore & Save
; ============================================================================
q38_pfx_init_engine:
    push    rbx
    push    rbp
    push    r12
    sub     rsp, (PFX_CFG_SIZE + 80 + 16)   ; [rsp+0]=PfxConfig(64B), [rsp+64]=PfxStats(80B)

    ; Host-RAM admission for explicit --prefix-cache (+ 16 MiB dual-rank ping-pong staging)
    xor     edi, edi
    lea     rsi, [rsp + PFX_CFG_SIZE + 80]
    call    meminfo_read_avail_mib
    test    eax, eax
    jns     .pie_adm_chk
    lea     rdi, [rel m_mem_mi_err]
    call    sys_write_str
    jmp     .pie_fail
.pie_adm_chk:
    mov     rdi, [rsp + PFX_CFG_SIZE + 80]  ; avail_mib
    mov     esi, [rel g_host_reserve_mib]   ; reserve_mib
    mov     edx, [rel g_pfx_budget_mib]
    add     rdx, 16                         ; arena + 2x8 MiB staging
    call    mem_admit_host_mib
    test    eax, eax
    jnz     .pie_adm_ok
    lea     rdi, [rel m_mem_pfx_deny]
    call    sys_write_str
    mov     edi, [rel g_pfx_budget_mib]
    add     rdi, 16
    call    sys_print_u64
    lea     rdi, [rel m_mem_av]
    call    sys_write_str
    mov     rdi, [rsp + PFX_CFG_SIZE + 80]
    call    sys_print_u64
    lea     rdi, [rel m_mem_res]
    call    sys_write_str
    mov     edi, [rel g_host_reserve_mib]
    call    sys_print_u64
    lea     rdi, [rel m_mem_end]
    call    sys_write_str
    jmp     .pie_fail
.pie_adm_ok:

    ; Zero PfxConfig
    cld
    mov     rdi, rsp
    xor     eax, eax
    mov     ecx, PFX_CFG_SIZE / 8
    rep     stosq

    ; Fill PfxConfig
    mov     eax, [rel g_pfx_budget_mib]
    shl     rax, 20
    mov     [rsp + PFX_CFG_RAM_BUDGET], rax
    mov     rax, 0x4B00000
    mov     ecx, 16
    cmp     dword [rel g_loop_active], 0
    je      .pie_sz_ok
    mov     edx, [rel g_loop_eff_t]
    cmp     edx, 2
    jl      .pie_sz_ok
    dec     edx
    imul    r8, rdx, (12 * ST_CONV_LAYER + 12 * ST_SSM_LAYER)
    add     rax, r8
    shl     edx, 2
    add     ecx, edx
.pie_sz_ok:
    mov     [rel g_pfx_df2_tail_off], rax
    cmp     dword [rel df2_enabled], 0
    je      .pie_df2_ok
    add     rax, DF2_URC_TOTAL_BYTES
.pie_df2_ok:
    mov     [rsp + PFX_CFG_GDN_BYTES], rax
    mov     edi, PFX_KV_MODE_FP4_NOPE
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .pie_kv_ok
    mov     edi, PFX_KV_MODE_K8V4
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pie_kv_ok
    mov     edi, PFX_KV_MODE_Q8
    cmp     dword [rel g_kv_q8], 0
    jne     .pie_kv_ok
    mov     edi, PFX_KV_MODE_FP16
.pie_kv_ok:
    call    pfx_kv_blk_bytes_per_layer
    imul    eax, ecx
    mov     [rsp + PFX_CFG_KV_BLK_BYTES], eax
    mov     dword [rsp + PFX_CFG_BLK_TOKS], 64
    mov     dword [rsp + PFX_CFG_MAX_BLKS_SLOT], 4096
    mov     dword [rsp + PFX_CFG_MAX_TOKS_SLOT], 262144
    mov     dword [rsp + PFX_CFG_N_RANKS], 2
    mov     dword [rsp + PFX_CFG_FLAGS], PFX_CFGF_NUMA_NODE0
    mov     dword [rsp + PFX_CFG_STRIDE], 2048
    mov     eax, [rel gg_im_end]
    test    eax, eax
    jg      .pie_sem_ok
    mov     eax, PFX_TOK_IM_END
.pie_sem_ok:
    mov     [rsp + PFX_CFG_SEM_TOK], eax

    lea     rdi, [rel g_pfx_ctx]
    mov     rsi, rsp
    xor     edx, edx                        ; DMA handled via Layer-Wise Overlapped NVC3B5!
    call    pfx_init
    test    eax, eax
    js      .pie_fail

    ; Allocate 6 MiB/rank (2x3 MiB ping-pong) GPU-mappable cached sysmem staging on GPU 0 & GPU 1
    xor     r12d, r12d
.pie_st_lp:
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, PFX_STAGE_TOTAL_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax, rax
    jz      .pie_fail
    lea     rcx, [rel g_pfx_stage_va]
    mov     [rcx + r12*8], rax
    ; Zero dedicated host sem at ACE_PB_VA + PFX_ACE_SEM_OFF
    mov     edi, r12d
    call    ace_ctx_ptr
    mov     rcx, [rax + ACE_PB_VA]
    mov     qword [rcx + PFX_ACE_SEM_OFF], 0
    lea     rcx, [rel g_pfx_ce_seq]
    mov     qword [rcx + r12*8], 0
    inc     r12d
    cmp     r12d, 2
    jl      .pie_st_lp

    mov     dword [rel g_pfx_active], 1
    mov     dword [rel g_pfx_last_slot_id], PFX_INVALID_ID
    mov     dword [rel g_akv_in_poll], 0
    mov     qword [rel g_gpu_wait_poll_fn], 0
    lea     rdi, [rel g_async_kv_st]
    call    pr7_async_kv_init
    mov     dword [rel g_async_kv_st + AKVS_N_RANKS], 2
    lea     rcx, [rel g_async_kv_ops]
    lea     rax, [rel pr4_pfx_ce_submit_kv_blk]
    mov     [rcx + AKVO_SUBMIT_KV], rax
    lea     rax, [rel pr4_pfx_ce_wait]
    mov     [rcx + AKVO_CE_WAIT], rax
    lea     rax, [rel pfx_handle_read_kv_block]
    mov     [rcx + AKVO_GET_KV_PTR], rax
    lea     rax, [rel pfx_memcpy_nt]
    mov     [rcx + AKVO_MEMCPY_NT], rax
    lea     rax, [rel pr7_pfx_clear_inflight_cb]
    mov     [rcx + AKVO_CLEAR_INFLIGHT], rax
    lea     rax, [rel g_pfx_ctx]
    mov     [rcx + AKVO_PFX_CTX], rax
    mov     rax, [rel g_pfx_stage_va]
    mov     [rcx + AKVO_STAGE0_VA], rax
    mov     rax, [rel g_pfx_stage_va + 8]
    mov     [rcx + AKVO_STAGE1_VA], rax
    mov     qword [rcx + AKVO_STAGE_HALF_BYTES], PFX_STAGE_HALF_BYTES
    xor     edi, edi
    call    ace_ctx_ptr
    mov     rax, [rax + ACE_PB_VA]
    add     rax, PFX_ACE_SEM_OFF
    mov     [rel g_async_kv_ops + AKVO_SEM0_PTR], rax
    mov     edi, 1
    call    ace_ctx_ptr
    mov     rax, [rax + ACE_PB_VA]
    add     rax, PFX_ACE_SEM_OFF
    mov     [rel g_async_kv_ops + AKVO_SEM1_PTR], rax
    lea     rcx, [rel g_urc_df2_ops]
    lea     rax, [rel pr4_pfx_ce_submit_1d]
    mov     [rcx + DF2O_CE_SUBMIT_1D], rax
    lea     rax, [rel pr4_pfx_ce_wait]
    mov     [rcx + DF2O_CE_WAIT], rax
    lea     rax, [rel pfx_memcpy_nt]
    mov     [rcx + DF2O_MEMCPY_NT], rax
    mov     rax, [rel g_pfx_stage_va]
    mov     [rcx + DF2O_STAGE0_VA], rax
    mov     rax, [rel g_pfx_stage_va + 8]
    mov     [rcx + DF2O_STAGE1_VA], rax
    mov     qword [rcx + DF2O_STAGE_HALF_BYTES], PFX_STAGE_HALF_BYTES
    mov     rax, [rel g_dev + G_DF2_AUX_VA]
    mov     [rcx + DF2O_AUX0_VA], rax
    mov     rax, [rel g_dev + G_STRIDE + G_DF2_AUX_VA]
    mov     [rcx + DF2O_AUX1_VA], rax
    mov     dword [rcx + DF2O_N_RANKS], 2
    mov     dword [rcx + DF2O_PAD], 0
    mov     qword [rcx + DF2O_RESERVED], 0

    ; Pre-fault first min(arena_bytes, 1 GiB) pages once at startup so live NVC3B5 saves hit zero kernel page-zero stalls!
    mov     rdi, [rel g_pfx_ctx + PFX_CTX_ARENA]
    mov     rcx, [rel g_pfx_ctx + PFX_CTX_ABYTES]
    mov     rax, (1024 << 20)
    cmp     rcx, rax
    jbe     .pie_pf_lp
    mov     rcx, rax
.pie_pf_lp:
    xor     rdx, rdx
.pie_pf_t:
    cmp     rdx, rcx
    jae     .pie_pf_dn
    mov     byte [rdi + rdx], 0
    add     rdx, 4096
    jmp     .pie_pf_t
.pie_pf_dn:

    ; Print init telemetry
    lea     rdi, [rel g_pfx_ctx]
    lea     rsi, [rsp + PFX_CFG_SIZE]
    call    pfx_stats

    lea     rdi, [rel m_pfx_init1]
    call    sys_write_str
    mov     rdi, [rsp + PFX_CFG_SIZE + PFX_ST_RAM_ALLOC]
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel m_pfx_init2]
    call    sys_write_str
    mov     edi, [rsp + PFX_CFG_SIZE + PFX_ST_MAX_SLOTS]
    call    sys_print_u64
    lea     rdi, [rel m_pfx_init3]
    call    sys_write_str
    mov     edi, [rsp + PFX_CFG_SIZE + PFX_ST_MAX_KV_BLKS]
    call    sys_print_u64
    lea     rdi, [rel m_pfx_init4]
    call    sys_write_str
    lea     rdi, [rel m_pfx_fp4]
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .pie_pm
    lea     rdi, [rel m_pfx_k8v4]
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pie_pm
    lea     rdi, [rel m_pfx_q8]
    cmp     dword [rel g_kv_q8], 0
    jne     .pie_pm
    lea     rdi, [rel m_pfx_f16]
.pie_pm:
    call    sys_write_str
    lea     rdi, [rel m_pfx_init5]
    call    sys_write_str
    mov     edi, [rel g_pfx_ctx + PFX_CTX_ALLOC_FLAGS]
    call    sys_print_hex64
    lea     rdi, [rel m_pfx_end]
    call    sys_write_str

    xor     eax, eax
    jmp     .pie_ret
.pie_fail:
    lea     rdi, [rel m_pfx_err]
    call    sys_write_str
    mov     rax, -1
.pie_ret:
    add     rsp, (PFX_CFG_SIZE + 80 + 16)
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u64 q38_pfx_effective_ns_salt(rdi = base_salt) -> rax
;   Mixes Loop T/adapter/LoopCD salt + URC kv_mode (isolating kv_mode=3 K8V4)
;   + g_kv_v_center_hash uniformly across peek, lookup/restore, and save!
; ----------------------------------------------------------------------------
q38_pfx_effective_ns_salt:
    call    q38_loop_mix_ns_salt
    mov     rdi, rax
    mov     esi, PFX_KV_MODE_FP4_NOPE
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .pens_go
    mov     esi, PFX_KV_MODE_K8V4
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pens_go
    mov     esi, PFX_KV_MODE_Q8
    cmp     dword [rel g_kv_q8], 0
    jne     .pens_go
    mov     esi, PFX_KV_MODE_FP16
.pens_go:
    mov     rdx, [rel g_kv_v_center_hash]
    jmp     pfx_mix_kv_salt

; ----------------------------------------------------------------------------
; u32 q38_pfx_peek_longest(rdi = toks_ptr, esi = n_toks, rdx = ns_salt)
;   -> eax = longest cached prefix len <= (n_toks - 1), or 0 on miss.
;   Strictly read-only (zero GPU DMA, preserves URC namespace salt & LRU stats).
; ----------------------------------------------------------------------------
q38_pfx_peek_longest:
    push    rbx
    push    r12
    push    r13
    cmp     dword [rel g_pfx_active], 0
    je      .ppkl_zero
    cmp     esi, 2
    jb      .ppkl_zero
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13, [rel g_pfx_ctx + PFX_CTX_NS_SALT]
    mov     rdi, rdx
    call    q38_pfx_effective_ns_salt
    mov     [rel g_pfx_ctx + PFX_CTX_NS_SALT], rax
    lea     rdi, [rel g_pfx_ctx]
    mov     rsi, rbx
    lea     edx, [r12d - 1]
    call    pfx_peek_longest_len
    mov     [rel g_pfx_ctx + PFX_CTX_NS_SALT], r13
    jmp     .ppkl_ret
.ppkl_zero:
    xor     eax, eax
.ppkl_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_pfx_lookup_and_restore(rdi = toks_ptr, esi = n_toks, rdx = ns_salt)
;   -> eax = restored_tok_len (0 on miss, >0 on hit, <0 on DMA error)
;   Searches strictly <= (n_toks - 1) so >=1 suffix token always produces logits!
;   Executes true Layer-Wise Overlapped Dual-GPU NVC3B5 H2D Async DMA!
; ----------------------------------------------------------------------------
q38_pfx_lookup_and_restore:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (120 B): [0]=slot_id, [4]=restored_len, [8]=t0, [16]=gdn0, [24]=gdn1,
    ;                [32]=seq0, [40]=seq1, [48]=n_kv_blks, [56]=kv_raw_bytes,
    ;                [64]=saved_slot_flags, [72..103]=Pr7Df2Meta
    sub     rsp, 120

    mov     dword [rel g_pfx_last_cached_toks], 0
    mov     dword [rel g_pfx_last_slot_id], PFX_INVALID_ID
    mov     dword [rel g_pfx_last_df2_restored], 0
    mov     qword [rel g_pfx_last_restore_ns], 0
    push    rdi
    push    rsi
    sub     rsp, 8
    push    rdx
    call    q38_pfx_async_fence
    pop     rdx
    add     rsp, 8
    pop     rsi
    pop     rdi

    cmp     dword [rel g_pfx_active], 0
    je      .plr_miss
    cmp     esi, 2
    jb      .plr_miss

    ; Set active namespace salt (vision hash + Loop salt + kv_mode=3 + V-center hash!)
    push    rdi
    push    rsi
    mov     rdi, rdx
    call    q38_pfx_effective_ns_salt
    mov     rsi, rax
    lea     rdi, [rel g_pfx_ctx]
    call    pfx_set_namespace_salt
    pop     rsi
    pop     rdi

    ; Search longest cached prefix <= (n_toks - 1)
    ; pfx_lookup_longest(ctx, toks, max_len, &out_matched_len) -> eax = slot_id (>=0) or <0 NOTFOUND
    lea     edx, [esi - 1]
    mov     rsi, rdi
    lea     rdi, [rel g_pfx_ctx]
    lea     rcx, [rsp + 4]                  ; &restored_len
    call    pfx_lookup_longest
    test    eax, eax
    js      .plr_miss
    mov     r12d, eax                       ; slot_id
    mov     [rsp + 0], eax
    cmp     dword [rsp + 4], 0
    je      .plr_miss

    ; Capture pre-pin slot flags (PFX_SLF_HAS_DF2_RING / PFX_SLF_DMA_INFLIGHT) BEFORE pinning!
    mov     dword [rsp + 64], 0
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    lea     rdx, [rsp + 64]
    call    pfx_slot_get_flags

    ; Pin slot against eviction during overlapped Async DMA (PFX_SLF_DMA_INFLIGHT)
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, PFX_SLF_DMA_INFLIGHT
    xor     ecx, ecx
    call    pfx_slot_set_flags

    call    sys_clock_ns
    mov     [rsp + 8], rax                  ; t0

    ; Fetch host DDR4 GDN pointers for rank 0 and rank 1
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    xor     edx, edx
    call    pfx_handle_gdn_ptr
    mov     [rsp + 16], rax                 ; gdn0
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, 1
    call    pfx_handle_gdn_ptr
    mov     [rsp + 24], rax                 ; gdn1

    ; --- Phase 1: Conv states (2,949,120 B/rank) -> G_ST_VA + 0 (concurrent GPU0+GPU1 NVC3B5!) ---
    mov     rdi, [rel g_pfx_stage_va]
    mov     rsi, [rsp + 16]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    pfx_memcpy_nt
    mov     rdi, [rel g_pfx_stage_va + 8]
    mov     rsi, [rsp + 24]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    pfx_memcpy_nt
    sfence

    xor     edi, edi
    mov     rsi, [rel g_pfx_stage_va]
    mov     rdx, [rel g_dev + G_ST_VA]
    mov     ecx, (48 * ST_CONV_LAYER)
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 32], rax

    mov     edi, 1
    mov     rsi, [rel g_pfx_stage_va + 8]
    mov     rdx, [rel g_dev + G_STRIDE + G_ST_VA]
    mov     ecx, (48 * ST_CONV_LAYER)
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 40], rax

    ; Overlap CPU prep of SSM Layer 0 into Staging Half 1 while Conv DMAs run over PCIe!
    mov     rdi, [rel g_pfx_stage_va]
    add     rdi, PFX_STAGE_HALF_BYTES
    mov     rsi, [rsp + 16]
    add     rsi, ST_SSM_OFF
    mov     rdx, ST_SSM_LAYER
    call    pfx_memcpy_nt
    mov     rdi, [rel g_pfx_stage_va + 8]
    add     rdi, PFX_STAGE_HALF_BYTES
    mov     rsi, [rsp + 24]
    add     rsi, ST_SSM_OFF
    mov     rdx, ST_SSM_LAYER
    call    pfx_memcpy_nt
    sfence

    ; Wait Conv DMAs on both GPUs
    xor     edi, edi
    mov     rsi, [rsp + 32]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 40]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err

    ; --- Phase 2: Layer-Wise Overlapped SSM States (48 layers x 1.5 MiB/rank, ping-pong!) ---
    ; Layer 0 is already staged in Half 1; layer L uses half ((L + 1) & 1)!
    xor     r13d, r13d                      ; L = 0..47
.plr_ssm_lp:
    cmp     r13d, GDN_LAYERS
    jae     .plr_ep_start

    lea     eax, [r13d + 1]
    and     eax, 1
    imul    r14, rax, PFX_STAGE_HALF_BYTES  ; cur_half_off
    mov     r15, r13
    imul    r15, ST_SSM_LAYER
    add     r15, ST_SSM_OFF                 ; vram_off

    ; Submit Layer L H2D on GPU 0 and GPU 1 concurrently!
    xor     edi, edi
    mov     rsi, [rel g_pfx_stage_va]
    add     rsi, r14
    mov     rdx, [rel g_dev + G_ST_VA]
    add     rdx, r15
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 32], rax

    mov     edi, 1
    mov     rsi, [rel g_pfx_stage_va + 8]
    add     rsi, r14
    mov     rdx, [rel g_dev + G_STRIDE + G_ST_VA]
    add     rdx, r15
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 40], rax

    ; WHILE GPU0+GPU1 NVC3B5 DMA LAYER L, CPU AVX2-copies Layer L+1 into the OTHER staging half!
    lea     ebx, [r13d + 1]
    cmp     ebx, GDN_LAYERS
    jae     .plr_ssm_wait
    lea     eax, [ebx + 1]
    and     eax, 1
    imul    rbp, rax, PFX_STAGE_HALF_BYTES  ; nxt_half_off
    mov     rax, rbx
    imul    rax, ST_SSM_LAYER
    add     rax, ST_SSM_OFF

    mov     rdi, [rel g_pfx_stage_va]
    add     rdi, rbp
    mov     rsi, [rsp + 16]
    add     rsi, rax
    mov     rdx, ST_SSM_LAYER
    push    rax
    call    pfx_memcpy_nt
    pop     rax

    mov     rdi, [rel g_pfx_stage_va + 8]
    add     rdi, rbp
    mov     rsi, [rsp + 24]
    add     rsi, rax
    mov     rdx, ST_SSM_LAYER
    call    pfx_memcpy_nt
    sfence

.plr_ssm_wait:
    xor     edi, edi
    mov     rsi, [rsp + 32]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 40]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err

    inc     r13d
    jmp     .plr_ssm_lp

    ; --- Phase 2b: Restore Extra-Pass Loop GDN Conv + SSM States (if effective T >= 2) ---
.plr_ep_start:
    cmp     dword [rel g_loop_active], 0
    je      .plr_kv_phase
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .plr_kv_phase
    dec     eax
    mov     r14d, eax
    xor     r13d, r13d
.plr_ep_lp:
    cmp     r13d, r14d
    jae     .plr_kv_phase
    imul    r15, r13, (12 * ST_CONV_LAYER + 12 * ST_SSM_LAYER)
    add     r15, 0x4B00000
    imul    rbp, r13, LOOP_ST_PASS_STRIDE
    mov     rdi, [rel g_pfx_stage_va]
    mov     rsi, [rsp + 16]
    add     rsi, r15
    mov     rdx, (12 * ST_CONV_LAYER)
    call    pfx_memcpy_nt
    mov     rdi, [rel g_pfx_stage_va + 8]
    mov     rsi, [rsp + 24]
    add     rsi, r15
    mov     rdx, (12 * ST_CONV_LAYER)
    call    pfx_memcpy_nt
    sfence
    xor     edi, edi
    mov     rsi, [rel g_pfx_stage_va]
    mov     rdx, [rel g_loop_st_va]
    add     rdx, rbp
    mov     ecx, (12 * ST_CONV_LAYER)
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 32], rax
    mov     edi, 1
    mov     rsi, [rel g_pfx_stage_va + 8]
    mov     rdx, [rel g_loop_st_va + 8]
    add     rdx, rbp
    mov     ecx, (12 * ST_CONV_LAYER)
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 40], rax
    xor     edi, edi
    mov     rsi, [rsp + 32]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 40]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err
    add     r15, (12 * ST_CONV_LAYER)
    xor     ebx, ebx
.plr_essm_lp:
    cmp     ebx, 12
    jae     .plr_ep_nx
    mov     r10, rbx
    imul    r10, ST_SSM_LAYER
    mov     rdi, [rel g_pfx_stage_va]
    mov     rsi, [rsp + 16]
    add     rsi, r15
    add     rsi, r10
    mov     rdx, ST_SSM_LAYER
    call    pfx_memcpy_nt
    mov     r10, rbx
    imul    r10, ST_SSM_LAYER
    mov     rdi, [rel g_pfx_stage_va + 8]
    mov     rsi, [rsp + 24]
    add     rsi, r15
    add     rsi, r10
    mov     rdx, ST_SSM_LAYER
    call    pfx_memcpy_nt
    sfence
    mov     r10, rbx
    imul    r10, ST_SSM_LAYER
    xor     edi, edi
    mov     rsi, [rel g_pfx_stage_va]
    mov     rdx, [rel g_loop_st_va]
    add     rdx, rbp
    add     rdx, LOOP_ST_SSM_OFF
    add     rdx, r10
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 32], rax
    mov     r10, rbx
    imul    r10, ST_SSM_LAYER
    mov     edi, 1
    mov     rsi, [rel g_pfx_stage_va + 8]
    mov     rdx, [rel g_loop_st_va + 8]
    add     rdx, rbp
    add     rdx, LOOP_ST_SSM_OFF
    add     rdx, r10
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 40], rax
    xor     edi, edi
    mov     rsi, [rsp + 32]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 40]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err
    inc     ebx
    jmp     .plr_essm_lp
.plr_ep_nx:
    inc     r13d
    jmp     .plr_ep_lp

    ; --- Phase 3: Overlapped Batched 16-Layer KV Block H2D Restore ---
.plr_kv_phase:
    mov     eax, [rsp + 4]                  ; restored_len
    add     eax, 63
    shr     eax, 6                          ; n_kv_blks = ceil(restored_len / 64)
    mov     [rsp + 48], eax
    mov     rcx, [rel g_pfx_ctx + PFX_CTX_KV_RAW_BYTES]
    mov     [rsp + 56], rcx
    test    eax, eax
    jz      .plr_done_dma

    ; Pre-stage block 0 into Half 0
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    xor     edx, edx
    xor     ecx, ecx
    call    pfx_handle_read_kv_block
    test    rax, rax
    jz      .plr_dma_err
    mov     rdi, [rel g_pfx_stage_va]
    mov     rsi, rax
    mov     rdx, [rsp + 56]
    call    pfx_memcpy_nt

    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    xor     edx, edx
    mov     ecx, 1
    call    pfx_handle_read_kv_block
    test    rax, rax
    jz      .plr_dma_err
    mov     rdi, [rel g_pfx_stage_va + 8]
    mov     rsi, rax
    mov     rdx, [rsp + 56]
    call    pfx_memcpy_nt
    sfence

    xor     r13d, r13d                      ; b = 0..n_kv_blks-1
.plr_kv_lp:
    cmp     r13d, [rsp + 48]
    jae     .plr_done_dma
    mov     eax, r13d
    and     eax, 1
    imul    r14, rax, PFX_STAGE_HALF_BYTES

    xor     edi, edi
    mov     rsi, [rel g_pfx_stage_va]
    add     rsi, r14
    mov     edx, r13d
    mov     ecx, 1                          ; is_h2d = 1
    call    pr4_pfx_ce_submit_kv_blk
    mov     [rsp + 32], rax

    mov     edi, 1
    mov     rsi, [rel g_pfx_stage_va + 8]
    add     rsi, r14
    mov     edx, r13d
    mov     ecx, 1
    call    pr4_pfx_ce_submit_kv_blk
    mov     [rsp + 40], rax

    ; Overlap CPU prep of block b+1 into other staging half!
    lea     ebx, [r13d + 1]
    cmp     ebx, [rsp + 48]
    jae     .plr_kv_wait
    mov     eax, ebx
    and     eax, 1
    imul    rbp, rax, PFX_STAGE_HALF_BYTES

    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, ebx
    xor     ecx, ecx
    call    pfx_handle_read_kv_block
    test    rax, rax
    jz      .plr_dma_err
    mov     rdi, [rel g_pfx_stage_va]
    add     rdi, rbp
    mov     rsi, rax
    mov     rdx, [rsp + 56]
    call    pfx_memcpy_nt

    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, ebx
    mov     ecx, 1
    call    pfx_handle_read_kv_block
    test    rax, rax
    jz      .plr_dma_err
    mov     rdi, [rel g_pfx_stage_va + 8]
    add     rdi, rbp
    mov     rsi, rax
    mov     rdx, [rsp + 56]
    call    pfx_memcpy_nt
    sfence

.plr_kv_wait:
    xor     edi, edi
    mov     rsi, [rsp + 32]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 40]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .plr_dma_err

    inc     r13d
    jmp     .plr_kv_lp

.plr_done_dma:
    ; Item #1: Warm-URC DFlash2 5-layer KV ring restore (zero VRAM overhead!)
    cmp     dword [rel df2_enabled], 0
    je      .plr_no_df2_res
    cmp     qword [rel g_dev + G_DF2_AUX_VA], 0
    je      .plr_no_df2_res
    lea     rdi, [rel g_urc_df2_ops]
    mov     rsi, [rsp + 16]
    add     rsi, [rel g_pfx_df2_tail_off]
    mov     rdx, [rsp + 24]
    add     rdx, [rel g_pfx_df2_tail_off]
    mov     ecx, [rsp + 64]
    mov     r8d, [rsp + 4]
    lea     r9,  [rsp + 72]
    call    pr7_urc_df2_restore
    cmp     eax, DF2_URC_RESTORED
    jne     .plr_no_df2_res
    mov     dword [rel g_pfx_last_df2_restored], 1
    mov     eax, [rsp + 72 + DF2M_CTX_POS0]
    mov     [rel g_df2_ctx_pos0], eax
    mov     eax, [rsp + 72 + DF2M_CTX_LEN]
    mov     [rel g_df2_ctx_len], eax
    mov     dword [rel g_df2_n_ctx], 0
    mov     dword [rel g_df2_prev_a], 0
    mov     dword [rel g_df2_log_slot], 0
.plr_no_df2_res:
    ; Warm-URC prefix snapshots store only the W=2048 ring (no Far-KV archive);
    ; clear far_pos/far_cpos to -1 so restored turns never leak prior-request chunks
    ; and cleanly fall back to n_far=0 stock W=2048 SWA.
    call    q38_df2_far_reset
    call    sys_clock_ns
    sub     rax, [rsp + 8]
    mov     [rel g_pfx_last_restore_ns], rax

    ; Clear PFX_SLF_DMA_INFLIGHT guard
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    xor     edx, edx
    mov     ecx, PFX_SLF_DMA_INFLIGHT
    call    pfx_slot_set_flags

    ; Restore engine invariants: conv_parity=0 (active conv in G_ST_VA+0!), kv_fp16_valid_end, rope_delta
    mov     dword [rel g_conv_parity], 0
    mov     eax, [rsp + 4]                  ; restored_len
    mov     ecx, eax
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .plr_kvv_zero
    cmp     dword [rel g_kv_q8], 0
    je      .plr_kvv_ok
.plr_kvv_zero:
    xor     ecx, ecx                        ; under --kv-q8/--kv-fp4-nope, never read stale FP16 KV!
.plr_kvv_ok:
    mov     [rel g_kv_fp16_valid_end], ecx
    mov     [rel g_pfx_last_cached_toks], eax
    mov     [rel g_pfx_last_slot_id], r12d

    ; Restore clean 1D RoPE if this is a text-only warm cache hit after an earlier multimodal turn!
    cmp     dword [rel g_vis_n_images], 0
    jne     .plr_keep_mrope
    call    q38_vision_restore_rope1d
.plr_keep_mrope:
    ; Restore persisted M-RoPE delta: pfx_slot_get_rope_delta(ctx [rdi], slot_id [esi], i32 *out [rdx]) -> 0 OK / -1 ERR
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    lea     rdx, [rel g_vis_rope_delta]
    call    pfx_slot_get_rope_delta
    test    eax, eax
    jns     .plr_rd_ok
    mov     dword [rel g_vis_rope_delta], 0
.plr_rd_ok:

    mov     eax, [rsp + 4]
    jmp     .plr_ret

.plr_dma_err:
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    xor     edx, edx
    mov     ecx, PFX_SLF_DMA_INFLIGHT
    call    pfx_slot_set_flags
    lea     rdi, [rel m_pfx_ce_tout]
    call    sys_write_str
    mov     eax, -1
    jmp     .plr_ret
.plr_miss:
    xor     eax, eax
.plr_ret:
    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_pfx_save_checkpoint(rdi = toks_ptr, esi = n_toks, rdx = ns_salt,
;                         ecx = parent_slot_id, r8d = ckpt_flags) -> eax = slot_id (or <0)
;   Saves GDN (reading active g_conv_parity bank!) + newly populated KV blocks
;   [parent_full_blks .. ceil(n_toks/64)-1] via Layer-Wise Overlapped NVC3B5 D2H!
; ----------------------------------------------------------------------------
q38_pfx_save_checkpoint_async:
    mov     r9d, 1
    jmp     _q38_pfx_save_ckpt_impl
q38_pfx_save_checkpoint:
    xor     r9d, r9d
_q38_pfx_save_ckpt_impl:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (136 B -> 16B aligned!): [0]=toks, [8]=n_toks, [12]=n_kv_blks, [16]=parent_id, [20]=start_blk,
    ;               [24]=t0, [32]=gdn0, [40]=gdn1, [48]=seq0, [56]=seq1, [64]=kv_raw_bytes, [72]=conv_vram_off,
    ;               [80]=async_mode, [84]=async_end_blk, [88..119]=Pr7Df2Meta
    sub     rsp, 136

    cmp     dword [rel g_pfx_active], 0
    je      .psc_noop
    test    esi, esi
    jz      .psc_noop

    mov     [rsp + 0], rdi
    mov     [rsp + 8], esi
    mov     [rsp + 16], ecx
    mov     [rsp + 80], r9d
    push    rdx
    push    r8
    call    q38_pfx_async_fence
    pop     r8
    pop     rdx
    mov     esi, [rsp + 8]
    mov     eax, esi
    add     eax, 63
    shr     eax, 6
    mov     [rsp + 12], eax                 ; n_kv_blks

    ; Active conv_states bank (C3 ping-pong parity!)
    xor     eax, eax
    cmp     dword [rel g_conv_parity], 0
    je      .psc_cp0
    mov     eax, ST_CONV1_OFF
.psc_cp0:
    mov     [rsp + 72], rax

    ; Set namespace salt (incl. Loop salt + kv_mode=3 + V-center hash!) + current rope_delta
    push    r8
    mov     rdi, rdx
    call    q38_pfx_effective_ns_salt
    mov     rsi, rax
    lea     rdi, [rel g_pfx_ctx]
    call    pfx_set_namespace_salt
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, [rel g_vis_rope_delta]
    call    pfx_set_rope_delta
    pop     r8

    ; Snapshot cumulative COW-shared KV blocks before insert so start_blk is GUARANTEED
    ; to equal the exact number of blocks shared by pfx_insert_checkpoint_cow (never skipping fresh blocks!).
    mov     r15, [rel g_pfx_ctx + PFX_CTX_COW_SAVED_BLKS]

.psc_do_ins:
    ; Insert checkpoint with PFX_SLF_DMA_INFLIGHT set atomically (keep 16B alignment: sub 8 + push r8 = 16B)!
    or      r8d, PFX_SLF_DMA_INFLIGHT
    sub     rsp, 8
    push    r8                              ; [rsp+8] after call = ckpt_flags for pfx_insert_checkpoint_cow
    lea     rdi, [rel g_pfx_ctx]
    mov     rsi, [rsp + 16 + 0]             ; toks
    mov     edx, [rsp + 16 + 8]             ; n_toks
    mov     ecx, [rsp + 16 + 12]            ; n_kv_blks
    xor     r8d, r8d                        ; kv_gpu_vas = NULL (we do overlapped NVC3B5!)
    mov     r9d, [rsp + 16 + 16]            ; parent_slot_id
    call    pfx_insert_checkpoint_cow
    add     rsp, 16
    test    eax, eax
    js      .psc_ret
    mov     r12d, eax                       ; slot_id
    mov     rax, [rel g_pfx_ctx + PFX_CTX_COW_SAVED_BLKS]
    sub     rax, r15
    mov     [rsp + 20], eax                 ; exact start_blk actually COW-shared!

    call    sys_clock_ns
    mov     [rsp + 24], rax

    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    xor     edx, edx
    call    pfx_handle_gdn_ptr
    mov     [rsp + 32], rax
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, 1
    call    pfx_handle_gdn_ptr
    mov     [rsp + 40], rax

    ; --- Phase 1: Conv states D2H from active g_conv_parity bank -> Half 0 ---
    xor     edi, edi
    mov     rsi, [rel g_dev + G_ST_VA]
    add     rsi, [rsp + 72]
    mov     rdx, [rel g_pfx_stage_va]
    mov     ecx, (48 * ST_CONV_LAYER)
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 48], rax

    mov     edi, 1
    mov     rsi, [rel g_dev + G_STRIDE + G_ST_VA]
    add     rsi, [rsp + 72]
    mov     rdx, [rel g_pfx_stage_va + 8]
    mov     ecx, (48 * ST_CONV_LAYER)
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 56], rax

    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err

    ; Kick off SSM Layer 0 D2H into Half 1 IMMEDIATELY so Conv AVX2 copy overlaps Layer 0 PCIe DMA!
    xor     edi, edi
    mov     rsi, [rel g_dev + G_ST_VA]
    add     rsi, ST_SSM_OFF
    mov     rdx, [rel g_pfx_stage_va]
    add     rdx, PFX_STAGE_HALF_BYTES
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 48], rax

    mov     edi, 1
    mov     rsi, [rel g_dev + G_STRIDE + G_ST_VA]
    add     rsi, ST_SSM_OFF
    mov     rdx, [rel g_pfx_stage_va + 8]
    add     rdx, PFX_STAGE_HALF_BYTES
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 56], rax

    ; Copy Conv from Half 0 -> DDR4 while Layer 0 DMAs into Half 1!
    mov     rdi, [rsp + 32]
    mov     rsi, [rel g_pfx_stage_va]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    pfx_memcpy_nt
    mov     rdi, [rsp + 40]
    mov     rsi, [rel g_pfx_stage_va + 8]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    pfx_memcpy_nt

    ; --- Phase 2: Overlapped 48-layer SSM D2H pipeline ---
    xor     r13d, r13d                      ; L = 0..47 (already submitted!)
.psc_ssm_lp:
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err

    lea     eax, [r13d + 1]
    and     eax, 1
    imul    r14, rax, PFX_STAGE_HALF_BYTES  ; completed half for layer L

    ; Submit Layer L+1 into the OTHER half BEFORE CPU copies Layer L -> DDR4!
    lea     ebx, [r13d + 1]
    cmp     ebx, GDN_LAYERS
    jae     .psc_ssm_cp
    lea     eax, [ebx + 1]
    and     eax, 1
    imul    rbp, rax, PFX_STAGE_HALF_BYTES
    mov     r15, rbx
    imul    r15, ST_SSM_LAYER
    add     r15, ST_SSM_OFF

    xor     edi, edi
    mov     rsi, [rel g_dev + G_ST_VA]
    add     rsi, r15
    mov     rdx, [rel g_pfx_stage_va]
    add     rdx, rbp
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 48], rax

    mov     edi, 1
    mov     rsi, [rel g_dev + G_STRIDE + G_ST_VA]
    add     rsi, r15
    mov     rdx, [rel g_pfx_stage_va + 8]
    add     rdx, rbp
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 56], rax

.psc_ssm_cp:
    ; Copy completed Layer L from staging -> DDR4 via AVX2 vmovntdq!
    mov     rax, r13
    imul    rax, ST_SSM_LAYER
    add     rax, ST_SSM_OFF
    mov     rdi, [rsp + 32]
    add     rdi, rax
    mov     rsi, [rel g_pfx_stage_va]
    add     rsi, r14
    mov     rdx, ST_SSM_LAYER
    push    rax
    call    pfx_memcpy_nt
    pop     rax
    mov     rdi, [rsp + 40]
    add     rdi, rax
    mov     rsi, [rel g_pfx_stage_va + 8]
    add     rsi, r14
    mov     rdx, ST_SSM_LAYER
    call    pfx_memcpy_nt

    inc     r13d
    cmp     r13d, GDN_LAYERS
    jb      .psc_ssm_lp

    ; --- Phase 2b: Save Extra-Pass Loop GDN Conv + SSM States (if effective T >= 2) ---
    cmp     dword [rel g_loop_active], 0
    je      .psc_kv_start
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .psc_kv_start
    dec     eax
    mov     r14d, eax
    xor     r13d, r13d
.psc_ep_lp:
    cmp     r13d, r14d
    jae     .psc_kv_start
    imul    r15, r13, (12 * ST_CONV_LAYER + 12 * ST_SSM_LAYER)
    add     r15, 0x4B00000
    imul    rbp, r13, LOOP_ST_PASS_STRIDE
    mov     r10, LOOP_ST_CONV0_OFF
    cmp     dword [rel g_conv_parity], 0
    je      .psc_ec_ok
    mov     r10, LOOP_ST_CONV1_OFF
.psc_ec_ok:
    xor     edi, edi
    mov     rsi, [rel g_loop_st_va]
    add     rsi, rbp
    add     rsi, r10
    mov     rdx, [rel g_pfx_stage_va]
    mov     ecx, (12 * ST_CONV_LAYER)
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 48], rax
    mov     r10, LOOP_ST_CONV0_OFF
    cmp     dword [rel g_conv_parity], 0
    je      .psc_ec_ok1
    mov     r10, LOOP_ST_CONV1_OFF
.psc_ec_ok1:
    mov     edi, 1
    mov     rsi, [rel g_loop_st_va + 8]
    add     rsi, rbp
    add     rsi, r10
    mov     rdx, [rel g_pfx_stage_va + 8]
    mov     ecx, (12 * ST_CONV_LAYER)
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 56], rax
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    mov     rdi, [rsp + 32]
    add     rdi, r15
    mov     rsi, [rel g_pfx_stage_va]
    mov     rdx, (12 * ST_CONV_LAYER)
    call    pfx_memcpy_nt
    mov     rdi, [rsp + 40]
    add     rdi, r15
    mov     rsi, [rel g_pfx_stage_va + 8]
    mov     rdx, (12 * ST_CONV_LAYER)
    call    pfx_memcpy_nt
    add     r15, (12 * ST_CONV_LAYER)
    xor     ebx, ebx
.psc_essm_lp:
    cmp     ebx, 12
    jae     .psc_ep_nx
    mov     r10, rbx
    imul    r10, ST_SSM_LAYER
    xor     edi, edi
    mov     rsi, [rel g_loop_st_va]
    add     rsi, rbp
    add     rsi, LOOP_ST_SSM_OFF
    add     rsi, r10
    mov     rdx, [rel g_pfx_stage_va]
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 48], rax
    mov     r10, rbx
    imul    r10, ST_SSM_LAYER
    mov     edi, 1
    mov     rsi, [rel g_loop_st_va + 8]
    add     rsi, rbp
    add     rsi, LOOP_ST_SSM_OFF
    add     rsi, r10
    mov     rdx, [rel g_pfx_stage_va + 8]
    mov     ecx, ST_SSM_LAYER
    call    pr4_pfx_ce_submit_1d
    mov     [rsp + 56], rax
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    mov     r10, rbx
    imul    r10, ST_SSM_LAYER
    mov     rdi, [rsp + 32]
    add     rdi, r15
    add     rdi, r10
    mov     rsi, [rel g_pfx_stage_va]
    mov     rdx, ST_SSM_LAYER
    call    pfx_memcpy_nt
    mov     r10, rbx
    imul    r10, ST_SSM_LAYER
    mov     rdi, [rsp + 40]
    add     rdi, r15
    add     rdi, r10
    mov     rsi, [rel g_pfx_stage_va + 8]
    mov     rdx, ST_SSM_LAYER
    call    pfx_memcpy_nt
    inc     ebx
    jmp     .psc_essm_lp
.psc_ep_nx:
    inc     r13d
    jmp     .psc_ep_lp

.psc_kv_start:
    ; --- Phase 2b (Item #1): Snapshot DFlash2 5-layer KV ring into DDR4 tail (when active & synced!) ---
    cmp     dword [rel df2_enabled], 0
    je      .psc_kv_phase3
    cmp     dword [rel g_df2_ring_synced], 0
    je      .psc_kv_phase3
    cmp     dword [rel g_df2_n_ctx], 0
    jne     .psc_kv_phase3
    cmp     qword [rel g_dev + G_DF2_AUX_VA], 0
    je      .psc_kv_phase3
    mov     eax, [rsp + 8]
    mov     [rsp + 88 + DF2M_CTX_POS0], eax
    mov     [rsp + 88 + DF2M_CTX_LEN], eax
    mov     dword [rsp + 88 + DF2M_N_CTX], 0
    mov     dword [rsp + 88 + DF2M_PREV_A], 0
    mov     dword [rsp + 88 + DF2M_LOG_SLOT], 0
    mov     dword [rsp + 88 + DF2M_RESERVED0], 0
    mov     qword [rsp + 88 + DF2M_RESERVED1], 0
    lea     rdi, [rel g_urc_df2_ops]
    mov     rsi, [rsp + 32]
    add     rsi, [rel g_pfx_df2_tail_off]
    mov     rdx, [rsp + 40]
    add     rdx, [rel g_pfx_df2_tail_off]
    lea     rcx, [rsp + 88]
    call    pr7_urc_df2_snapshot
    test    eax, eax
    js      .psc_kv_phase3
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, PFX_SLF_HAS_DF2_RING
    xor     ecx, ecx
    call    pfx_slot_set_flags

.psc_kv_phase3:
    ; --- Phase 3 (Item #2): Async KV Checkpoint Split when async_mode != 0 ---
    cmp     dword [rsp + 80], 0
    je      .psc_kv_sync
    mov     edi, [rsp + 20]
    mov     esi, [rsp + 8]
    call    pr7_async_kv_split_plan
    mov     [rsp + 84], edx                 ; async_end_blk = floor(n_toks / 64)
    mov     ebx, eax                        ; sync_tail_blk (-1 if 64-aligned)
    mov     rax, [rel g_pfx_ctx + PFX_CTX_KV_RAW_BYTES]
    mov     [rsp + 64], rax
    test    ebx, ebx
    js      .psc_akv_kick
    ; Synchronously save the single partial tail block BEFORE decode mutates it!
    xor     edi, edi
    mov     rsi, [rel g_pfx_stage_va]
    mov     edx, ebx
    xor     ecx, ecx
    call    pr4_pfx_ce_submit_kv_blk
    mov     [rsp + 48], rax
    mov     edi, 1
    mov     rsi, [rel g_pfx_stage_va + 8]
    mov     edx, ebx
    xor     ecx, ecx
    call    pr4_pfx_ce_submit_kv_blk
    mov     [rsp + 56], rax
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, ebx
    xor     ecx, ecx
    call    pfx_handle_read_kv_block
    test    rax, rax
    jz      .psc_dma_err
    mov     rdi, rax
    mov     rsi, [rel g_pfx_stage_va]
    mov     rdx, [rsp + 64]
    call    pfx_memcpy_nt
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, ebx
    mov     ecx, 1
    call    pfx_handle_read_kv_block
    test    rax, rax
    jz      .psc_dma_err
    mov     rdi, rax
    mov     rsi, [rel g_pfx_stage_va + 8]
    mov     rdx, [rsp + 64]
    call    pfx_memcpy_nt
    sfence
.psc_akv_kick:
    lea     rdi, [rel g_async_kv_st]
    lea     rsi, [rel g_async_kv_ops]
    mov     edx, r12d
    mov     ecx, [rsp + 20]
    mov     r8d, [rsp + 84]
    mov     r9,  [rsp + 64]
    call    pr7_async_kv_begin
    test    eax, eax
    js      .psc_dma_err
    cmp     eax, PR7_AKV_INFLIGHT
    jne     .psc_akv_done
    lea     rcx, [rel q38_async_kv_poll_hook]
    mov     [rel g_gpu_wait_poll_fn], rcx
.psc_akv_done:
    call    sys_clock_ns
    sub     rax, [rsp + 24]
    mov     [rel g_pfx_last_save_ns], rax
    mov     eax, r12d
    jmp     .psc_ret

.psc_kv_sync:
    ; --- Phase 3: Overlapped Batched 16-Layer KV Block D2H Save (only new blocks!) ---
    mov     r13d, [rsp + 20]                ; start_blk (skips COW-shared parent blocks!)
    cmp     r13d, [rsp + 12]
    jae     .psc_done_dma
    mov     rax, [rel g_pfx_ctx + PFX_CTX_KV_RAW_BYTES]
    mov     [rsp + 64], rax

    ; Submit first new KV block into Half (start_blk & 1)
    mov     eax, r13d
    and     eax, 1
    imul    r14, rax, PFX_STAGE_HALF_BYTES
    xor     edi, edi
    mov     rsi, [rel g_pfx_stage_va]
    add     rsi, r14
    mov     edx, r13d
    xor     ecx, ecx                        ; is_h2d = 0 (D2H)
    call    pr4_pfx_ce_submit_kv_blk
    mov     [rsp + 48], rax

    mov     edi, 1
    mov     rsi, [rel g_pfx_stage_va + 8]
    add     rsi, r14
    mov     edx, r13d
    xor     ecx, ecx
    call    pr4_pfx_ce_submit_kv_blk
    mov     [rsp + 56], rax

.psc_kv_lp:
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    pr4_pfx_ce_wait
    test    rax, rax
    js      .psc_dma_err

    mov     eax, r13d
    and     eax, 1
    imul    r14, rax, PFX_STAGE_HALF_BYTES

    ; Submit block b+1 BEFORE CPU copies block b -> DDR4!
    lea     ebx, [r13d + 1]
    cmp     ebx, [rsp + 12]
    jae     .psc_kv_cp
    mov     eax, ebx
    and     eax, 1
    imul    rbp, rax, PFX_STAGE_HALF_BYTES
    xor     edi, edi
    mov     rsi, [rel g_pfx_stage_va]
    add     rsi, rbp
    mov     edx, ebx
    xor     ecx, ecx
    call    pr4_pfx_ce_submit_kv_blk
    mov     [rsp + 48], rax

    mov     edi, 1
    mov     rsi, [rel g_pfx_stage_va + 8]
    add     rsi, rbp
    mov     edx, ebx
    xor     ecx, ecx
    call    pr4_pfx_ce_submit_kv_blk
    mov     [rsp + 56], rax

.psc_kv_cp:
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, r13d
    xor     ecx, ecx
    call    pfx_handle_read_kv_block
    test    rax, rax
    jz      .psc_dma_err
    mov     rdi, rax
    mov     rsi, [rel g_pfx_stage_va]
    add     rsi, r14
    mov     rdx, [rsp + 64]
    call    pfx_memcpy_nt

    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, 1
    call    pfx_handle_read_kv_block
    test    rax, rax
    jz      .psc_dma_err
    mov     rdi, rax
    mov     rsi, [rel g_pfx_stage_va + 8]
    add     rsi, r14
    mov     rdx, [rsp + 64]
    call    pfx_memcpy_nt

    inc     r13d
    cmp     r13d, [rsp + 12]
    jb      .psc_kv_lp

.psc_done_dma:
    sfence
    call    sys_clock_ns
    sub     rax, [rsp + 24]
    mov     [rel g_pfx_last_save_ns], rax

    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    xor     edx, edx
    mov     ecx, PFX_SLF_DMA_INFLIGHT
    call    pfx_slot_set_flags

    mov     eax, r12d
    jmp     .psc_ret
.psc_dma_err:
    lea     rdi, [rel g_pfx_ctx]
    mov     esi, r12d
    xor     edx, edx
    mov     ecx, PFX_SLF_DMA_INFLIGHT
    call    pfx_slot_set_flags
    lea     rdi, [rel m_pfx_ce_tout]
    call    sys_write_str
    mov     eax, -1
    jmp     .psc_ret
.psc_noop:
    mov     eax, PFX_INVALID_ID
.psc_ret:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

q38_pfx_print_stats:
    ret

pr7_pfx_clear_inflight_cb:
    xor     edx, edx
    mov     ecx, PFX_SLF_DMA_INFLIGHT
    jmp     pfx_slot_set_flags

q38_async_kv_poll_hook:
    cmp     dword [rel g_akv_in_poll], 0
    jne     .akp_ret
    cmp     dword [rel g_async_kv_st + AKVS_ACTIVE], 0
    je      .akp_disarm
    sub     rsp, 8                          ; 16B System V ABI stack alignment before call
    mov     dword [rel g_akv_in_poll], 1
    lea     rdi, [rel g_async_kv_st]
    lea     rsi, [rel g_async_kv_ops]
    call    pr7_async_kv_poll
    mov     dword [rel g_akv_in_poll], 0
    add     rsp, 8
    test    eax, eax
    jg      .akp_ret
.akp_disarm:
    mov     qword [rel g_gpu_wait_poll_fn], 0
.akp_ret:
    ret

q38_pfx_async_fence:
    mov     qword [rel g_gpu_wait_poll_fn], 0
    cmp     dword [rel g_async_kv_st + AKVS_ACTIVE], 0
    je      .akf_ok
    sub     rsp, 8                          ; 16B System V ABI stack alignment before call
    mov     dword [rel g_akv_in_poll], 1
    lea     rdi, [rel g_async_kv_st]
    lea     rsi, [rel g_async_kv_ops]
    call    pr7_async_kv_fence
    mov     dword [rel g_akv_in_poll], 0
    add     rsp, 8
    ret
.akf_ok:
    xor     eax, eax
    ret

; ============================================================================
; 3. --tp-asym auto: Startup <2 ms Concurrent Dual-V100 HBM2 Bandwidth Probe
;    Enforces r >= 1.030 MLP crossover guard!
; ============================================================================
q38_tp_asym_probe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 48                         ; [0]=ns0, [8]=ns1, [16]=bw0, [24]=bw1, [32]=ratio

    ; Measure each GPU's sustained HBM2 D2D bandwidth (16 x 32 MiB = 512 MiB copied = 1 GiB HBM2 traffic
    ; in a single batched NVC3B5 pushbuffer after 2 warmups -> eliminates host-sync jitter!)
    xor     r12d, r12d
.tap_gpu_lp:
    ; Warmup 2x 16-copy bursts to ramp HBM2/CE clocks cleanly
    mov     edi, r12d
    call    .tap_burst_16x32m
    test    rax, rax
    js      .tap_fail
    mov     edi, r12d
    call    .tap_burst_16x32m
    test    rax, rax
    js      .tap_fail

    call    sys_clock_ns
    mov     r13, rax
    mov     edi, r12d
    call    .tap_burst_16x32m
    test    rax, rax
    js      .tap_fail
    call    sys_clock_ns
    sub     rax, r13
    mov     [rsp + r12*8], rax              ; ns_rank (for 16 * 32 MiB * 2 R+W = 1024 MiB HBM2 traffic!)
    inc     r12d
    cmp     r12d, 2
    jl      .tap_gpu_lp

    ; Re-zero G_ST_VA cleanly
    call    q38_engine_reset

    ; bw_gbs = (16 * 64 MiB) / (ns * 1e-9) / 1e9 = 1073741824.0 / ns_rank
    mov     rax, 1073741824
    cvtsi2sd xmm2, rax
    cvtsi2sd xmm0, qword [rsp + 0]
    movsd   xmm1, xmm2
    divsd   xmm1, xmm0                      ; bw0 (GB/s)
    movsd   [rsp + 16], xmm1

    cvtsi2sd xmm0, qword [rsp + 8]
    movsd   xmm3, xmm2
    divsd   xmm3, xmm0                      ; bw1 (GB/s)
    movsd   [rsp + 24], xmm3

    ; ratio = max(bw0, bw1) / min(bw0, bw1)
    movsd   xmm4, xmm1
    maxsd   xmm4, xmm3
    movsd   xmm5, xmm1
    minsd   xmm5, xmm3
    divsd   xmm4, xmm5
    movsd   [rsp + 32], xmm4

    movsd   xmm0, xmm4
    mulsd   xmm0, [rel pr4_d_1000]
    cvttsd2si eax, xmm0
    mov     [rel g_tp_asym_ratio_milli], eax

    lea     rdi, [rel m_asym_h1]
    call    sys_write_str
    movsd   xmm0, [rsp + 16]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_asym_h2]
    call    sys_write_str
    movsd   xmm0, [rsp + 24]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_asym_h3]
    call    sys_write_str
    movsd   xmm0, [rsp + 32]
    mov     edi, 1
    call    write_f64_2dp

    movsd   xmm4, [rsp + 32]
    ucomisd xmm4, [rel pr4_d_1030]
    jae     .tap_gt_1030
    ; Stay symmetric (8704 / 8704) when r < 1.030!
    mov     dword [rel g_tp_asym_ffn0], 8704
    mov     dword [rel g_tp_asym_ffn1], 8704
    lea     rdi, [rel m_asym_sym]
    call    sys_write_str
    jmp     .tap_ok

.tap_gt_1030:
    movsd   xmm0, [rsp + 16]                ; bw0
    movsd   xmm1, [rsp + 24]                ; bw1
    ucomisd xmm4, [rel pr4_d_1095]
    jae     .tap_gt_1095
    mov     eax, 8448
    mov     ecx, 8960
    ucomisd xmm0, xmm1
    jbe     .tap_set_84
    xchg    eax, ecx
.tap_set_84:
    mov     [rel g_tp_asym_ffn0], eax
    mov     [rel g_tp_asym_ffn1], ecx
    lea     rdi, [rel m_asym_84]
    call    sys_write_str
    jmp     .tap_ok

.tap_gt_1095:
    mov     eax, 8192
    mov     ecx, 9216
    ucomisd xmm0, xmm1
    jbe     .tap_set_81
    xchg    eax, ecx
.tap_set_81:
    mov     [rel g_tp_asym_ffn0], eax
    mov     [rel g_tp_asym_ffn1], ecx
    lea     rdi, [rel m_asym_81]
    call    sys_write_str

.tap_ok:
    xor     eax, eax
    jmp     .tap_ret
.tap_fail:
    mov     rax, -1
.tap_ret:
    add     rsp, 48
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: 16x 32 MiB D2D copies batched into ONE NVC3B5 pushbuffer on rank edi (1 GiB HBM2 traffic)
.tap_burst_16x32m:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    call    ace_ctx_ptr
    mov     rbx, rax
    mov     r13, [rbx + ACE_PB_VA]
    lea     r8,  [r13 + PR4_ACE_SEM_OFF]
    add     r13, PR4_ACE_PB_OFF
    lea     r9,  [rel g_pr4_ce_seq]
    inc     qword [r9 + r12*8]
    mov     r10, [r9 + r12*8]

    mov     rax, r12
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    mov     r14, [rcx + rax + G_ST_VA]
    mov     rdi, r13
    mov     ebp, 16
.tap_b_lp:
    mov     rsi, r14
    lea     rdx, [r14 + 0x2000000]          ; +32 MiB inside 80 MiB G_ST_VA
    mov     ecx, 0x2000000
    push    r8
    push    r10
    call    ace_pb_emit_dma_1d_bare
    pop     r10
    pop     r8
    mov     rdi, rax
    dec     ebp
    jnz     .tap_b_lp

    mov     rsi, r8
    mov     rdx, r10
    call    ace_pb_emit_rel64_host
    sub     rax, r13
    shr     rax, 2
    mov     edi, r12d
    mov     rsi, r13
    mov     edx, eax
    push    r8
    push    r10
    call    ace_submit
    pop     rsi
    pop     rdi
    call    gpu_wait_u64
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 4. Continuous Batching (B=1..16) + BN16/BN32 HMMA + TETRIS + Sarathi + ReplaySSM
; ============================================================================
q38_batch_init_engine:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 16

    ; Continuous batching QMD graph dispatches BN16/32 VFP6+I8G64 + Q8_0_64 FlashDecode; fail closed on GGUF/FP16 KV!
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .pbi_unsupported
    cmp     dword [rel g_kv_q8], 0
    je      .pbi_unsupported

    mov     eax, [rel g_batch_max]
    cmp     eax, PAR_MAX_BATCH
    jbe     .pbi_cap_ok
    mov     eax, PAR_MAX_BATCH
    mov     [rel g_batch_max], eax
.pbi_cap_ok:
    mov     r13d, eax                       ; B_max (2..16)

    ; Per-slot KV slab size (16 full-attn layers)
    mov     rax, KV_TOTAL_BYTES
    cmp     dword [rel g_kv_q8], 0
    je      .pbi_kv_sz_ok
    mov     rax, [rel g_kv_q8_layer_bytes]
    shl     rax, 4
.pbi_kv_sz_ok:
    mov     [rel g_pbt_kv_slot_bytes], rax

    xor     r12d, r12d                      ; rank = 0, 1
.pbi_rk_lp:
    mov     edi, r12d
    call    gpu_set_active

    ; 1. 4 MiB BAR1 WC low-VA QMD arena for batched graph
    mov     rdi, PBT_QMD_ARENA_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .pbi_fail
    lea     rcx, [rel g_pbt_qmd_va]
    mov     [rcx + r12*8], rax

    ; 2. (B_max - 1) * ST_TOTAL_BYTES GDN state slabs (Slot 0 uses G_ST_VA!)
    lea     rdi, [r13 - 1]
    imul    rdi, ST_TOTAL_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .pbi_fail
    lea     rcx, [rel g_pbt_st_va]
    mov     [rcx + r12*8], rax

    ; 3. (B_max - 1) * g_pbt_kv_slot_bytes KV slabs (Slot 0 uses G_KV_Q8_VA / G_KV_VA!)
    lea     rdi, [r13 - 1]
    imul    rdi, [rel g_pbt_kv_slot_bytes]
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .pbi_fail
    lea     rcx, [rel g_pbt_kv_va]
    mov     [rcx + r12*8], rax

    ; Compute VRAM delta MiB/GPU
    lea     rax, [r13 - 1]
    mov     rcx, ST_TOTAL_BYTES
    add     rcx, [rel g_pbt_kv_slot_bytes]
    imul    rax, rcx
    add     rax, PBT_QMD_ARENA_BYTES
    shr     rax, 20
    mov     [rel g_pbt_vram_mib], eax

    inc     r12d
    cmp     r12d, 2
    jl      .pbi_rk_lp

    ; Zero slot 0..B_max-1 sync & GDN states
    xor     ebx, ebx
.pbi_rst_lp:
    cmp     ebx, r13d
    jae     .pbi_rst_dn
    mov     edi, ebx
    call    q38_batch_reset_slot
    inc     ebx
    jmp     .pbi_rst_lp
.pbi_rst_dn:
    ; Init ParBatchCtx scheduler
    lea     rdi, [rel g_par_ctx]
    mov     esi, r13d
    xor     edx, edx
    mov     ecx, [rel g_max_seq]
    mov     r8d, [rel gg_im_end]
    call    par_batch_init

    mov     dword [rel g_pbt_inited], 1
    mov     dword [rel g_pbt_cache_valid], 0
    mov     dword [rel g_pbt_want_t20], 0
    mov     dword [rel g_pbt_cache_t20], 0
    mov     dword [rel g_pbt_tap_ar512], 0
    mov     dword [rel g_pbt_cache_tap512], 0

    lea     rdi, [rel m_pbt_init1]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel m_pbt_init2]
    call    sys_write_str
    mov     edi, [rel g_pbt_vram_mib]
    call    sys_print_u64
    lea     rdi, [rel m_pbt_init3]
    call    sys_write_str

    xor     eax, eax
    jmp     .pbi_ret
.pbi_unsupported:
    lea     rdi, [rel m_pbt_need_dia]
    call    sys_write_str
.pbi_fail:
    mov     rax, -1
.pbi_ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Helper: pbt_slot_st_va(edi = rank, esi = slot_id) -> rax = VRAM VA of slot's 80 MiB ST slab
pbt_slot_st_va:
    push    rcx
    test    esi, esi
    jnz     .pss_gt0
    mov     eax, edi
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    mov     rax, [rcx + rax + G_ST_VA]
    pop     rcx
    ret
.pss_gt0:
    lea     rax, [rsi - 1]
    imul    rax, ST_TOTAL_BYTES
    lea     rcx, [rel g_pbt_st_va]
    add     rax, [rcx + rdi*8]
    pop     rcx
    ret

; Helper: pbt_slot_kv_va(edi = rank, esi = slot_id) -> rax = VRAM VA of slot's KV slab
pbt_slot_kv_va:
    push    rcx
    test    esi, esi
    jnz     .psk_gt0
    mov     eax, edi
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    cmp     dword [rel g_kv_q8], 0
    je      .psk_f16_0
    mov     rax, [rcx + rax + G_KV_Q8_VA]
    pop     rcx
    ret
.psk_f16_0:
    mov     rax, [rcx + rax + G_KV_VA]
    pop     rcx
    ret
.psk_gt0:
    lea     rax, [rsi - 1]
    imul    rax, [rel g_pbt_kv_slot_bytes]
    lea     rcx, [rel g_pbt_kv_va]
    add     rax, [rcx + rdi*8]
    pop     rcx
    ret

; q38_batch_reset_slot(edi = slot_id): zeroes 80 MiB ST slab (incl. private sync_va!) on BOTH GPUs
q38_batch_reset_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     ebx, edi                        ; slot_id
    ; Zero 16 MiB staging
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (16 << 20) / 8
    rep     stosq
    sfence

    xor     r12d, r12d
.brs_rk:
    mov     edi, r12d
    call    gpu_set_active
    mov     edi, r12d
    mov     esi, ebx
    call    pbt_slot_st_va
    mov     r13, rax
    mov     ebp, 5
.brs_z:
    mov     rdi, r13
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    add     r13, (16 << 20)
    dec     ebp
    jnz     .brs_z
    inc     r12d
    cmp     r12d, 2
    jl      .brs_rk

    lea     rax, [rel g_pbt_slot_pos]
    mov     dword [rax + rbx*4], 0
    lea     rax, [rel g_pbt_slot_cseq]
    mov     dword [rax + rbx*4], 0
    lea     rax, [rel g_pbt_slot_cpar]
    mov     dword [rax + rbx*4], 0
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_batch_clone_slot_gpu(edi = src_slot, esi = dst_slot):
;   Fast concurrent Dual-GPU HBM2 D2D clone (< 0.25 ms!) of GDN + KV state from src -> dst!
q38_batch_clone_slot_gpu:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 32                         ; [0]=seq0, [8]=seq1

    mov     r12d, edi                       ; src
    mov     r13d, esi                       ; dst

    ; Zero 64 KiB in g_zero_stage for dst's 4 private sub-chunk sync_va banks
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, 8192
    rep     stosq
    sfence

    ; Submit D2D clone of GDN (0x4DD0000 = conv0+ssm+conv1) + KV slab on GPU 0 & GPU 1 concurrently!
    xor     ebx, ebx
.bcs_sub:
    mov     edi, ebx
    call    ace_ctx_ptr
    mov     rbp, rax
    mov     r14, [rbp + ACE_PB_VA]
    add     r14, PR4_ACE_PB_OFF
    push    r14                             ; save pb_start

    ; 1. GDN (conv0 + ssm + conv1 = 0x4DD0000) in <= 16 MiB chunks (strict NVC3B5 1D LINE_LENGTH_IN bound!)
    mov     edi, ebx
    mov     esi, r12d
    call    pbt_slot_st_va
    push    rax                             ; save src_st BEFORE setting esi = r13d!
    mov     edi, ebx
    mov     esi, r13d
    call    pbt_slot_st_va
    mov     rdx, rax
    pop     rsi
    mov     r8, 0x4DD0000
.bcs_st_lp:
    test    r8, r8
    jz      .bcs_st_dn
    mov     rcx, r8
    cmp     rcx, 0x1000000
    jbe     .bcs_st_ck
    mov     rcx, 0x1000000
.bcs_st_ck:
    push    rsi
    push    rdx
    push    r8
    push    rcx
    mov     rdi, r14
    call    ace_pb_emit_dma_1d_bare
    mov     r14, rax
    pop     rcx
    pop     r8
    pop     rdx
    pop     rsi
    add     rsi, rcx
    add     rdx, rcx
    sub     r8, rcx
    jmp     .bcs_st_lp
.bcs_st_dn:

    ; 2. KV slab (in <= 16 MiB chunks)
    mov     edi, ebx
    mov     esi, r12d
    call    pbt_slot_kv_va
    push    rax                             ; src_kv
    mov     edi, ebx
    mov     esi, r13d
    call    pbt_slot_kv_va
    mov     rdx, rax                        ; dst_kv
    pop     rsi                             ; src_kv
    mov     r8, [rel g_pbt_kv_slot_bytes]
.bcs_kv_lp:
    test    r8, r8
    jz      .bcs_kv_dn
    mov     rcx, r8
    cmp     rcx, 0x1000000
    jbe     .bcs_kv_ck
    mov     rcx, 0x1000000
.bcs_kv_ck:
    push    rsi
    push    rdx
    push    r8
    push    rcx
    mov     rdi, r14
    call    ace_pb_emit_dma_1d_bare
    mov     r14, rax
    pop     rcx
    pop     r8
    pop     rdx
    pop     rsi
    add     rsi, rcx
    add     rdx, rcx
    sub     r8, rcx
    jmp     .bcs_kv_lp
.bcs_kv_dn:
    ; 3. Zero dst 4 private sub-chunk sync_va banks (+0x4E00000, 64 KiB)
    mov     edi, ebx
    mov     esi, r13d
    call    pbt_slot_st_va
    lea     rdx, [rax + ST_SLOT_SYNC_OFF]
    mov     rsi, [rel g_zero_stage]
    mov     rdi, r14
    mov     ecx, 65536
    call    ace_pb_emit_dma_1d_bare
    mov     r14, rax

    ; Emit host sem release
    lea     r9, [rel g_pr4_ce_seq]
    inc     qword [r9 + rbx*8]
    mov     r10, [r9 + rbx*8]
    mov     rsi, [rbp + ACE_PB_VA]
    add     rsi, PR4_ACE_SEM_OFF
    mov     rdi, r14
    mov     rdx, r10
    call    ace_pb_emit_rel64_host
    pop     r14                             ; pb_start
    sub     rax, r14
    shr     rax, 2
    mov     edi, ebx
    mov     rsi, r14
    mov     edx, eax
    mov     [rsp + rbx*8], r10
    call    ace_submit

    inc     ebx
    cmp     ebx, 2
    jl      .bcs_sub

    ; Wait both GPUs
    xor     ebx, ebx
.bcs_w:
    mov     edi, ebx
    call    ace_ctx_ptr
    mov     rdi, [rax + ACE_PB_VA]
    add     rdi, PR4_ACE_SEM_OFF
    mov     rsi, [rsp + rbx*8]
    call    gpu_wait_u64
    test    rax, rax
    js      .bcs_ret
    inc     ebx
    cmp     ebx, 2
    jl      .bcs_w

    ; Mirror logical metadata (fresh private sync_va -> cseq=0!)
    lea     rax, [rel g_pbt_slot_pos]
    mov     ecx, [rax + r12*4]
    mov     [rax + r13*4], ecx
    lea     rax, [rel g_pbt_slot_cpar]
    mov     ecx, [rax + r12*4]
    mov     [rax + r13*4], ecx
    lea     rax, [rel g_pbt_slot_cseq]
    mov     dword [rax + r13*4], 0

.bcs_ret:
    add     rsp, 32
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: pbt_emit_qmd(r13 = rank, rsi = kern_sym, edx = gx, ecx = gy, r8d = bx, r9d = regs, [rsp+8] = smem)
;   Emits QMD into g_pbt_qmd_va[rank], automatically chaining DEP0! Returns rax = qmd, rdx = cbuf0.
pbt_emit_qmd:
    push    rbx
    push    rbp
    push    r12
    push    r14
    push    r15
    ; [rsp+40]=ret, [rsp+48]=smem
    mov     r14d, edx                       ; gx
    mov     r15d, ecx                       ; gy
    mov     r12d, r8d                       ; bx
    mov     ebp, r9d                        ; regs

    lea     rcx, [rel g_pbt_nqmd]
    mov     eax, [rcx + r13*4]
    mov     ebx, eax
    inc     dword [rcx + r13*4]
    shl     rbx, 10
    lea     rcx, [rel g_pbt_qmd_va]
    add     rbx, [rcx + r13*8]              ; qmd_ptr

    test    eax, eax
    jnz     .peq_chain
    lea     rcx, [rel g_pbt_first_qmd]
    mov     [rcx + r13*8], rbx
    jmp     .peq_upd
.peq_chain:
    lea     rcx, [rbx - QSLOT_STRIDE]
    mov     rax, rbx
    shr     rax, 8
    mov     [rcx + QMD_DEP0_PTR_OFF], eax
    or      dword [rcx + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK
.peq_upd:
    lea     rcx, [rel g_pbt_last_qmd]
    mov     [rcx + r13*8], rbx

    ; prog_va
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    add     rcx, rax
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [rcx + G_PROG_VA]

    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    mov     r8d, ebp
    mov     r9d, [rsp + 48]
    call    gpu_fill_qmd_base

    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     [rbx + 12*4], r14d
    mov     [rbx + 13*4], r15d
    mov     dword [rbx + 14*4], 1
    mov     eax, r12d
    shl     eax, 16
    or      eax, QMD_VERSION_V02_02
    mov     [rbx + 18*4], eax

    mov     rax, rbx
    lea     rdx, [rbx + QSLOT_CBUF_OFF]
%ifndef CTRL_NVL_ABORT_OFF
%define CTRL_NVL_ABORT_OFF      0xA400
%endif
%ifndef NVL_WD_ABORT_C0
%define NVL_WD_ABORT_C0         0x2f0
%endif
%ifndef NVL_WD_TIMEOUT_C0
%define NVL_WD_TIMEOUT_C0       0x2f8
%endif
    mov     rcx, r13
    imul    rcx, G_STRIDE
    lea     rsi, [rel g_dev]
    mov     rcx, [rsi + rcx + G_CTRL_VA]
    test    rcx, rcx
    jz      .peq_no_nvl_ab
    add     rcx, CTRL_NVL_ABORT_OFF
.peq_no_nvl_ab:
    mov     [rdx + NVL_WD_ABORT_C0], rcx
    mov     qword [rdx + NVL_WD_TIMEOUT_C0], 0
%ifndef DIA_I8G64_V2_C0
%define DIA_I8G64_V2_C0         0x2e8
%endif
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rdx + DIA_I8G64_V2_C0], ecx
    pop     r15
    pop     r14
    pop     r12
    pop     rbp
    pop     rbx
    ret

%macro PBT_Q 6
    push    qword %6
    lea     rsi, [rel %1]
    mov     edx, %2
    mov     ecx, %3
    mov     r8d, %4
    mov     r9d, %5
    call    pbt_emit_qmd
    add     rsp, 8
%endmacro

; Internal: pbt_emit_bn_gemm(r12=dev_ptr, r13=rank, rdi=gslot_ptr, rsi=out_va, rdx=x_f16_va,
;                            ecx=M, r8d=K, r9d=out_flag, [rsp+8]=B_tot) -> rax=qmd
;   Selects k_gemv_bn16_hmma_{vfp6,i8g64}_sm70 (B_tot<=16) OR k_gemv_bn32_hmma_{vfp6,i8g64}_sm70 (B_tot<=32)!
pbt_emit_bn_gemm:
    push    rbx
    push    rbp
    push    r14
    push    r15
    sub     rsp, 40                         ; [0]=gslot, [8]=out, [16]=x, [24]=M, [28]=K, [32]=out_flag, [36]=B_tot

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], ecx
    mov     [rsp + 28], r8d
    mov     [rsp + 32], r9d
    mov     eax, [rsp + 40 + 40]            ; caller arg [rsp+8]
    mov     [rsp + 36], eax

    mov     ebx, [rdi + GSLOT_QTYPE]
    mov     r15d, 0x4000                    ; default smem = 16 KiB
    cmp     eax, 16
    ja      .pbg_bn32
    cmp     ebx, QT_I8G64_RD32
    je      .pbg_16_i8
    cmp     ebx, QT_I3G128_RD32
    je      .pbg_16_i3
%ifdef BN16_LEGACY
    ; Legacy un-pipelined BN=16 VFP6 (A/B compile-time fallback): regs=64, smem=0x4000
    mov     r14d, 64
    lea     rsi, [rel k_gemv_bn16_hmma_vfp6_sm70]
%elifdef BN16_NO_PIPE
    mov     r14d, 64
    lea     rsi, [rel k_gemv_bn16_hmma_vfp6_sm70]
%else
    ; Pipelined BN=16 VFP6 (1-SB-ahead X+W + ping-pong LDS): regs=80 (MaxR=R77, 3 CTAs/SM = 240/wave on 80 SMs).
    ; Guard M <= 7680 (grid_x <= 240) so M=8704 (gx=272, e.g. under -DBN16_NO_FUSED_SWIGLU) keeps
    ; regs=64 legacy (4 CTAs/SM = 320/wave) instead of spilling into a 32-CTA second tail wave!
    cmp     dword [rsp + 24], 7680
    ja      .pbg_16_vfp6_leg
    mov     r14d, 80
    lea     rsi, [rel k_gemv_bn16_hmma_vfp6_pipe_sm70]
    jmp     .pbg_go
.pbg_16_vfp6_leg:
    mov     r14d, 64
    lea     rsi, [rel k_gemv_bn16_hmma_vfp6_sm70]
%endif
    jmp     .pbg_go
.pbg_16_i8:
    mov     r14d, 64
    lea     rsi, [rel k_gemv_bn16_hmma_i8g64_sm70]
    jmp     .pbg_go
.pbg_16_i3:
    mov     r14d, 64
    lea     rsi, [rel k_gemv_bn16_hmma_i3g128_sm70]
    jmp     .pbg_go
.pbg_bn32:
    ; BN=32: default regs=80, smem=0x4000 (I8G64 / I3G128 / -DBN32_V2_LEGACY)
    mov     r14d, 80
    cmp     ebx, QT_I8G64_RD32
    je      .pbg_32_i8
    cmp     ebx, QT_I3G128_RD32
    je      .pbg_32_i3
%ifdef BN32_V2_LEGACY
    lea     rsi, [rel k_gemv_bn32_hmma_vfp6_sm70]
%else
    ; Pipelined double-buffered 32 KiB BN=32 VFP6 (1 BAR.SYNC/SB + B<=24 C3 skip): regs=96, smem=0x8000
    mov     r14d, 96
    mov     r15d, 0x8000
    lea     rsi, [rel k_gemv_bn32_hmma_vfp6_v2_sm70]
%endif
    jmp     .pbg_go
.pbg_32_i8:
    lea     rsi, [rel k_gemv_bn32_hmma_i8g64_sm70]
    jmp     .pbg_go
.pbg_32_i3:
    lea     rsi, [rel k_gemv_bn32_hmma_i3g128_sm70]
.pbg_go:
    mov     edx, [rsp + 24]
    shr     edx, 5                          ; grid_x = M / 32
    mov     ecx, 1                          ; split_k = 1
    mov     r8d, 256
    mov     r9d, r14d
    push    r15
    call    pbt_emit_qmd
    add     rsp, 8

    mov     rcx, [rsp + 8]
    mov     [rdx + 0x160], rcx              ; out_va
    mov     rcx, [rsp + 0]
    mov     rcx, [rcx + GSLOT_VA]
    mov     [rdx + 0x168], rcx              ; w_va
    mov     rcx, [rsp + 16]
    mov     [rdx + 0x170], rcx              ; x_f16_va
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_STATE_OFF
    mov     [rdx + 0x178], rcx              ; state_va ([+16] = B_tot)
    mov     ecx, [rsp + 24]
    mov     [rdx + 0x180], ecx              ; M
    mov     ecx, [rsp + 28]
    mov     [rdx + 0x184], ecx              ; K
    mov     dword [rdx + 0x188], 0          ; out_stride = M
    mov     ecx, [rsp + 32]
    mov     [rdx + 0x18c], ecx              ; out_flag
    mov     dword [rdx + 0x190], 1          ; split_k = 1
    mov     dword [rdx + 0x194], 0          ; M_active = M
    mov     ecx, [rsp + 36]
    mov     [rdx + 0x198], ecx              ; B_imm

    add     rsp, 40
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret

; Internal: pbt_fill_slot_kv_q8(r12=dev_ptr, r13=rank, edi=slot_id, rbp=fa_idx, rdx=cbuf0, esi=base_off)
pbt_fill_slot_kv_q8:
    push    rdi
    push    rsi
    push    rdx
    mov     esi, edi                        ; slot_id
    mov     edi, r13d                       ; rank
    call    pbt_slot_kv_va                  ; rax = slot kv base
    pop     rdx
    pop     rsi
    pop     rdi
    mov     r8, rbp
    imul    r8, [rel g_kv_q8_layer_bytes]
    add     r8, rax
    mov     r11d, [rel g_max_seq]
    mov     r9, r11
    shl     r9, 9
    mov     r10, r11
    shl     r10, 5
    mov     [rdx + rsi + 0],  r8
    add     r8, r9
    mov     [rdx + rsi + 8],  r8
    add     r8, r10
    mov     [rdx + rsi + 16], r8
    cmp     dword [rel g_kv_k8v4], 0
    je      .pfsk_v_q8
    shr     r9, 1                           ; max_seq * 256 (V FP4-E2M1 packed bytes)
.pfsk_v_q8:
    add     r8, r9
    mov     [rdx + rsi + 24], r8
    ret

; Internal: pbt_build_graph(rdi = slot_ids, rsi = k_per_slot, edx = n_active, ecx = B_tot)
;   Compiles full 64-layer BN16/BN32 hardware-chained Volta DEPENDENT_QMD graph on BOTH GPUs!
pbt_build_graph:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (88 B): [0]=slot_ids, [8]=k_per_slot, [16]=n_active, [20]=B_tot, [24]=peer_dev,
    ;               [32]=layer_slots, [40]=gdn_idx, [44]=fa_idx, [48]=row_off, [52]=s_idx, [56]=rem_k, [60]=sub_off
    sub     rsp, 88

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    mov     [rsp + 20], ecx

    xor     r13d, r13d                      ; rank = 0, 1
.pbg_rk_lp:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rax, r13
    xor     rax, 1
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    add     rcx, rax
    mov     [rsp + 24], rcx                 ; peer_dev

    lea     rcx, [rel g_pbt_nqmd]
    mov     dword [rcx + r13*4], 0
%ifndef ATTN_MULTISLOT_LEGACY
    mov     rax, r13
    shl     rax, 2
    lea     rcx, [rel g_pbt_fa_qmd_cnt]
    lea     r8,  [rel g_pbt_fa_last_gy]
    xor     edx, edx
.pbg_fa_rst:
    mov     dword [rcx + rax*4], 0
    mov     dword [r8  + rax*4], PBT_ATTN_SPLIT_K
    inc     rax
    inc     edx
    cmp     edx, 4
    jb      .pbg_fa_rst
%endif

    ; --- QMD 0: k_embed_*_batch_q38 (exact emit_embed_q38 ABI: grid=(5, B_tot, 1), blk=128, regs=48, smem=0x400!) ---
    mov     eax, [rel q38_gpu_embd + GSLOT_QTYPE]
    lea     rsi, [rel k_embed_q4_k_batch_q38]
    cmp     eax, QT_I8G64_RD32
    jne     .pbg_e_i4
    lea     rsi, [rel k_embed_i8g64_batch_q38]
    jmp     .pbg_e_go
.pbg_e_i4:
    cmp     eax, QT_I4G64_RD32
    jne     .pbg_e_f16
    lea     rsi, [rel k_embed_i4g64_batch_q38]
    jmp     .pbg_e_go
.pbg_e_f16:
    cmp     eax, QT_F16
    jne     .pbg_e_go
    lea     rsi, [rel k_embed_f16_batch_q38]
.pbg_e_go:
    mov     edx, 5
    mov     ecx, [rsp + 20]                 ; B_tot
    mov     r8d, 128
    mov     r9d, 48
    push    qword 0x400
    call    pbt_emit_qmd
    add     rsp, 8
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx              ; x_f32
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel q38_gpu_embd]
    mov     rcx, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], rcx
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_TOKS_OFF
    mov     [rdx + 0x170], rcx
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_STATE_OFF
    mov     [rdx + 0x178], rcx
    mov     ecx, [rsp + 20]
    mov     [rdx + 0x180], ecx              ; B_tot
    mov     dword [rdx + 0x184], 0          ; start_pos = 0
    mov     dword [rdx + 0x188], 0          ; call_seq (patched per step!)
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0

    ; Populate FP64 modular RoPE cos/sin[pos..pos+sub_k-1] per slot when --rope-fp64 is active (L > 4096)
    cmp     dword [rel g_rope_fp64], 0
    je      .pbg_no_rf64
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     edx, [rsp + 16]
    call    pbt_emit_rope_fp64_slots
.pbg_no_rf64:

    ; L0 attn_norm (grid_x = B_tot)
    mov     ecx, [rsp + 20]
    PBT_Q   k_rmsnorm_batch_f16_q38, ecx, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     rax, r13
    shl     rax, 6
    shl     rax, 8
    lea     r8, [rel q38_gpu_layers]
    add     r8, rax
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8

    xor     r14d, r14d                      ; layer = 0..63
    mov     dword [rsp + 40], 0             ; gdn_idx
    mov     dword [rsp + 44], 0             ; fa_idx

.pbg_l_lp:
    mov     rax, r13
    shl     rax, 6
    add     rax, r14
    shl     rax, 8
    lea     rcx, [rel q38_gpu_layers]
    add     rcx, rax
    mov     [rsp + 32], rcx                 ; layer_slots

    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .pbg_full_attn

    ; ============== GDN LAYER (r15 = gdn_idx 0..47) ==============
    ; 1. gdn_qkv (M=5120, K=5120) -> ACT_BUFA_OFF (1 QMD for ALL B_tot rows!)
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_GDN_QKV * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 5120
    xor     r9d, r9d
    call    pbt_emit_bn_gemm
    add     rsp, 8

    ; 2. gdn_gate (M=3072, K=5120) -> ACT_BUFC_OFF (1 QMD for ALL B_tot rows!)
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_GDN_GATE * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFC_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 3072
    mov     r8d, 5120
    xor     r9d, r9d
    call    pbt_emit_bn_gemm
    add     rsp, 8

    ; 3. Fused GDN: batched multi-slot k_gdn_decode_fused_multislot_sm70 (default: 48 QMDs total!)
    ;    or -DGDN_MULTISLOT_LEGACY per-slot k_gdn_decode_fused_b8_sm70 (48*n_slots QMDs) for ABBA!
%ifdef GDN_MULTISLOT_LEGACY
    mov     dword [rsp + 48], 0             ; row_off = 0
    mov     dword [rsp + 52], 0             ; s_idx = 0
.pbg_gdn_sl_lp:
    mov     ebx, [rsp + 52]
    cmp     ebx, [rsp + 16]
    jae     .pbg_gdn_sl_dn
    mov     rax, [rsp + 0]
    mov     ebp, [rax + rbx*4]              ; slot_id
    mov     rax, [rsp + 8]
    mov     eax, [rax + rbx*4]              ; K_s
    mov     [rsp + 56], eax                 ; rem_k
    mov     dword [rsp + 60], 0             ; sub_idx (0, 1 for K_s <= 16)
.pbg_gdn_sub_lp:
    cmp     dword [rsp + 56], 0
    jle     .pbg_gdn_sl_nx

    ; Emit k_gdn_decode_fused_b8_sm70 for this slot's slice
    PBT_Q   k_gdn_decode_fused_b8_sm70, 96, 1, 256, 64, 0x2C00
    mov     rcx, [r12 + G_ACT_VA]
    mov     r15d, [rsp + 48]                ; row_off

    ; out_f16_va = ACT_BUFY_OFF + row_off * 3072 * 2
    mov     r8, r15
    imul    r8, 6144
    add     r8, ACT_BUFY_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8

    ; x_f16_va = ACT_XF16_OFF + row_off * 5120 * 2
    mov     r8, r15
    imul    r8, 10240
    add     r8, ACT_XF16_OFF
    add     r8, rcx
    mov     [rdx + 0x168], r8

    ; qkv_in_va = ACT_BUFA_OFF + row_off * 5120 * 4
    mov     r8, r15
    imul    r8, 20480
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x170], r8

    ; z_f32_va = ACT_BUFC_OFF + row_off * 3072 * 4
    mov     r8, r15
    imul    r8, 12288
    add     r8, ACT_BUFC_OFF
    add     r8, rcx
    mov     [rdx + 0x178], r8

    mov     r9, [rsp + 32]
    mov     r8, [r9 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [r9 + SL_GDN_BETA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x188], r8
    mov     r8, [r9 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r9 + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r9 + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a8], r8

    ; Slot-private GDN conv_st0, conv_st1, ssm_st, sync_va, state_va!
    push    rdx
    mov     edi, r13d
    mov     esi, ebp
    call    pbt_slot_st_va                  ; rax = slot ST slab base
    pop     rdx

    mov     r9d, [rsp + 40]                 ; gdn_idx
    mov     r8, r9
    imul    r8, ST_CONV_LAYER
    add     r8, rax
    mov     [rdx + 0x1b0], r8               ; conv_st0
    lea     r10, [r8 + ST_CONV1_OFF]
    mov     [rdx + 0x1b8], r10              ; conv_st1
    mov     r8, r9
    imul    r8, ST_SSM_LAYER
    add     r8, ST_SSM_OFF
    add     r8, rax
    mov     [rdx + 0x1c0], r8               ; ssm_st
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1c8], r8               ; qk_buf_va (64 KiB L2 scratch)
    ; Each Sarathi sub-chunk (0..3 for K_s<=32) gets a disjoint 16 KiB sync_va bank inside
    ; [ST_SLOT_SYNC_OFF .. ST_SLOT_STATE_OFF) so sub_idx=0 and sub_idx=1 NEVER race on
    ; monotonic L2 barrier epochs across GDN layers 0..47!
    mov     r10d, [rsp + 60]
    shl     r10, 14
    lea     r8, [rax + ST_SLOT_SYNC_OFF]
    add     r8, r10
    mov     [rdx + 0x1d0], r8               ; slot+subchunk-private sync_va!
    ; If Sarathi sub-chunk > 0, use state_va + sub_idx * 64!
    mov     r10d, [rsp + 60]
    shl     r10, 6
    lea     r8, [rax + ST_SLOT_STATE_OFF]
    add     r8, r10
    mov     [rdx + 0x1d8], r8               ; slot-private state_va
    mov     qword [rdx + 0x1e0], 0
    mov     qword [rdx + 0x1e8], 0
    cmp     dword [rel g_jspec_build_mode], 0
    je      .pbg_gdn_md_ok
    push    rdx
    push    r9
    mov     edi, r13d
    mov     esi, ebp
    mov     edx, r9d
    call    jspec_slot_mechd_va
    pop     r9
    pop     rdx
    lea     r8, [rax + MECHD_CONVH_OFF]
    mov     [rdx + 0x1b8], r8               ; Mech-D conv_hist_va
    lea     r8, [rax + MECHD_KVPOST_OFF]
    mov     [rdx + 0x1e0], r8               ; Mech-D kv_post_va (spec_mode=1)
    lea     r8, [rax + MECHD_GBLOG_OFF]
    mov     [rdx + 0x1e8], r8               ; Mech-D gb_log_va
.pbg_gdn_md_ok:
    mov     [rdx + 0x1f0], r9d              ; gdn_layer_id

    mov     eax, [rsp + 56]
    cmp     eax, 8
    jbe     .pbg_gdn_ck_ok
    mov     eax, 8
.pbg_gdn_ck_ok:
    add     [rsp + 48], eax
    sub     [rsp + 56], eax
    inc     dword [rsp + 60]
    jmp     .pbg_gdn_sub_lp
.pbg_gdn_sl_nx:
    inc     dword [rsp + 52]
    jmp     .pbg_gdn_sl_lp
%else
    ; Group slots by sub-chunk wave (0..3, <=8 tokens/slot/wave) so Sarathi K_s > 8
    ; stays strictly ordered per slot via hardware DEP_TYPE_GRID between waves, while
    ; all active slots in a wave execute in ONE batched multi-slot QMD (+0 B VRAM)!
    ; Single-slot waves (n_wave == 1) retain 96-CTA k_gdn_decode_fused_b8_sm70 (80/80 SMs).
    ; Extra stack scratch inside existing 88 B frame:
    ;   [64]=n_wave, [68]=last_slot_id, [72]=w_desc_va, [80]=last_tok_off, [84]=chunk_off
    mov     dword [rsp + 60], 0             ; wave = 0..3 (sub_idx)
.pbg_gdn_wv_lp:
    mov     eax, [rsp + 60]
    cmp     eax, 4
    jae     .pbg_gdn_sl_dn
    shl     eax, 3                          ; wave_off = wave * 8 (0, 8, 16, 24)
    mov     [rsp + 56], eax

    ; w_desc_va = g_pbt_qmd_va[rank] + PBT_GDN_DESC_OFF + ((gdn_idx*4 + wave) << 10)
    mov     eax, [rsp + 40]                 ; gdn_idx (0..47)
    shl     eax, 2
    add     eax, [rsp + 60]                 ; 0..191
    shl     rax, 10                         ; * 1024 B (16 x 64 B GdnSlotDesc)
    add     rax, PBT_GDN_DESC_OFF
    lea     rcx, [rel g_pbt_qmd_va]
    add     rax, [rcx + r13*8]
    mov     [rsp + 72], rax

    mov     dword [rsp + 48], 0             ; row_base = 0
    mov     dword [rsp + 52], 0             ; s_idx = 0
    mov     dword [rsp + 64], 0             ; n_wave = 0
.pbg_gdn_sc_lp:
    mov     ebx, [rsp + 52]
    cmp     ebx, [rsp + 16]
    jae     .pbg_gdn_sc_dn
    mov     rax, [rsp + 8]                  ; k_per_slot
    mov     ecx, [rax + rbx*4]              ; K_s
    test    ecx, ecx
    jle     .pbg_gdn_sc_nx                  ; skip zero-length slot cleanly
    mov     edx, [rsp + 48]                 ; row_base_s
    add     [rsp + 48], ecx                 ; advance row_base for subsequent slots
    sub     ecx, [rsp + 56]                 ; rem = K_s - wave*8
    jle     .pbg_gdn_sc_nx                  ; slot finished in an earlier wave
    cmp     ecx, 8
    jbe     .pbg_gdn_bsub_ok
    mov     ecx, 8
.pbg_gdn_bsub_ok:
    add     edx, [rsp + 56]                 ; tok_off = row_base_s + wave*8
    mov     rax, [rsp + 0]                  ; slot_ids
    mov     ebp, [rax + rbx*4]              ; slot_id
    mov     [rsp + 68], ebp                 ; last_slot_id (for n_wave == 1 fast path)
    mov     [rsp + 80], edx                 ; last_tok_off (for n_wave == 1 fast path)

    mov     r15d, [rsp + 64]
    cmp     r15d, PAR_MAX_BATCH
    jae     .pbg_gdn_sc_nx
    inc     dword [rsp + 64]
    shl     r15, 6                          ; * PBT_GDN_DESC_STRIDE (64 B)
    add     r15, [rsp + 72]                 ; &desc[wave_slot_idx] (BAR1 WC write-only!)

    push    rdx
    push    rcx
    mov     edi, r13d
    mov     esi, ebp
    call    pbt_slot_st_va                  ; rax = slot ST slab base
    pop     rcx
    pop     rdx

    mov     r9d, [rsp + 40]                 ; gdn_idx
    mov     r8, r9
    imul    r8, ST_CONV_LAYER
    add     r8, rax
    mov     [r15 + 0x00], r8                ; conv_st0_va
    lea     r10, [r8 + ST_CONV1_OFF]
    mov     [r15 + 0x08], r10               ; conv_st1_va (overridden in Mech-D)
    mov     r8, r9
    imul    r8, ST_SSM_LAYER
    add     r8, ST_SSM_OFF
    add     r8, rax
    mov     [r15 + 0x10], r8                ; ssm_state_va
    mov     r10d, [rsp + 60]                ; wave (= sub_idx)
    shl     r10, 6
    lea     r8, [rax + ST_SLOT_STATE_OFF]
    add     r8, r10
    mov     [r15 + 0x18], r8                ; state_va (+ wave*64)
    mov     qword [r15 + 0x20], 0           ; kv_post_va (0 = normal)
    mov     qword [r15 + 0x28], 0           ; gb_log_va  (0 = normal)
    mov     r10d, [rsp + 60]                ; wave (= sub_idx)
    shl     r10, 14
    lea     r8, [rax + ST_SLOT_SYNC_OFF]
    add     r8, r10
    mov     [r15 + 0x30], r8                ; sync_va (+ wave*16 KiB)
    mov     [r15 + 0x38], edx               ; tok_off
    mov     [r15 + 0x3c], ecx               ; b_slot_hint (1..8)

    cmp     dword [rel g_jspec_build_mode], 0
    je      .pbg_gdn_sc_nx
    mov     edi, r13d
    mov     esi, ebp
    mov     edx, r9d
    call    jspec_slot_mechd_va
    lea     r8, [rax + MECHD_CONVH_OFF]
    mov     [r15 + 0x08], r8                ; Mech-D conv_hist_va
    lea     r8, [rax + MECHD_KVPOST_OFF]
    mov     [r15 + 0x20], r8                ; Mech-D kv_post_va (spec_mode=1)
    lea     r8, [rax + MECHD_GBLOG_OFF]
    mov     [r15 + 0x28], r8                ; Mech-D gb_log_va
.pbg_gdn_sc_nx:
    inc     dword [rsp + 52]
    jmp     .pbg_gdn_sc_lp

.pbg_gdn_sc_dn:
    mov     ebx, [rsp + 64]                 ; n_wave
    test    ebx, ebx
    jz      .pbg_gdn_sl_dn                  ; all slots finished in earlier waves
    cmp     ebx, 1
    je      .pbg_gdn_emit_1                 ; single slot -> 96-CTA b8 (80/80 SMs, 0 WC readback)

    ; Batched multi-slot wave (n_wave >= 2): 1 QMD in normal mode (0 spinlocks);
    ; in Mech-D (spec_mode=1), chunk by <= PBT_GDN_SPEC_MAX_WAVE (6) for Law 7 co-residency.
    mov     dword [rsp + 84], 0             ; chunk_off = 0
.pbg_gdn_ck_lp:
    mov     ebx, [rsp + 64]
    sub     ebx, [rsp + 84]
    jle     .pbg_gdn_wv_nx
    cmp     dword [rel g_jspec_build_mode], 0
    je      .pbg_gdn_ck_ok
    cmp     ebx, PBT_GDN_SPEC_MAX_WAVE
    jbe     .pbg_gdn_ck_ok
    mov     ebx, PBT_GDN_SPEC_MAX_WAVE
.pbg_gdn_ck_ok:
%ifdef GDN_MS_V1
    PBT_Q   k_gdn_decode_fused_multislot_sm70, 24, ebx, 512, 64, 0x4100
%else
    PBT_Q   k_gdn_decode_fused_multislot_v2_sm70, 24, ebx, 512, 64, 0x5100
%endif
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x160], r8               ; out_f16_base_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x168], r8               ; x_f16_base_va
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8               ; qkv_in_base_va
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x178], r8               ; z_f32_base_va
    mov     r9, [rsp + 32]
    mov     r8, [r9 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [r9 + SL_GDN_BETA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x188], r8
    mov     r8, [r9 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r9 + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r9 + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a8], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1b0], r8               ; qk_buf_base_va ([n_slots, 64 KiB]; spec_mode=1 only)
    mov     r8d, [rsp + 84]
    shl     r8, 6
    add     r8, [rsp + 72]
    mov     [rdx + 0x1b8], r8               ; desc_va
    mov     r8d, [rsp + 40]
    mov     [rdx + 0x1c0], r8d              ; gdn_layer_id
    mov     [rdx + 0x1c4], ebx              ; n_slots
    add     [rsp + 84], ebx
    jmp     .pbg_gdn_ck_lp

.pbg_gdn_emit_1:
    ; Single-slot wave fallback (B=1 or Sarathi single-prefill tail): 96-CTA b8 kernel
    mov     ebp, [rsp + 68]                 ; slot_id
    PBT_Q   k_gdn_decode_fused_b8_sm70, 96, 1, 256, 64, 0x2C00
    mov     rcx, [r12 + G_ACT_VA]
    mov     r15d, [rsp + 80]                ; tok_off
    mov     r8, r15
    imul    r8, 6144
    add     r8, ACT_BUFY_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8
    mov     r8, r15
    imul    r8, 10240
    add     r8, ACT_XF16_OFF
    add     r8, rcx
    mov     [rdx + 0x168], r8
    mov     r8, r15
    imul    r8, 20480
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x170], r8
    mov     r8, r15
    imul    r8, 12288
    add     r8, ACT_BUFC_OFF
    add     r8, rcx
    mov     [rdx + 0x178], r8
    mov     r9, [rsp + 32]
    mov     r8, [r9 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [r9 + SL_GDN_BETA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x188], r8
    mov     r8, [r9 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r9 + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r9 + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a8], r8
    push    rdx
    mov     edi, r13d
    mov     esi, ebp
    call    pbt_slot_st_va
    pop     rdx
    mov     r9d, [rsp + 40]                 ; gdn_idx
    mov     r8, r9
    imul    r8, ST_CONV_LAYER
    add     r8, rax
    mov     [rdx + 0x1b0], r8
    lea     r10, [r8 + ST_CONV1_OFF]
    mov     [rdx + 0x1b8], r10
    mov     r8, r9
    imul    r8, ST_SSM_LAYER
    add     r8, ST_SSM_OFF
    add     r8, rax
    mov     [rdx + 0x1c0], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1c8], r8
    mov     r10d, [rsp + 60]
    shl     r10, 14
    lea     r8, [rax + ST_SLOT_SYNC_OFF]
    add     r8, r10
    mov     [rdx + 0x1d0], r8
    mov     r10d, [rsp + 60]
    shl     r10, 6
    lea     r8, [rax + ST_SLOT_STATE_OFF]
    add     r8, r10
    mov     [rdx + 0x1d8], r8
    mov     qword [rdx + 0x1e0], 0
    mov     qword [rdx + 0x1e8], 0
    cmp     dword [rel g_jspec_build_mode], 0
    je      .pbg_gdn_1md_ok
    push    rdx
    push    r9
    mov     edi, r13d
    mov     esi, ebp
    mov     edx, r9d
    call    jspec_slot_mechd_va
    pop     r9
    pop     rdx
    lea     r8, [rax + MECHD_CONVH_OFF]
    mov     [rdx + 0x1b8], r8
    lea     r8, [rax + MECHD_KVPOST_OFF]
    mov     [rdx + 0x1e0], r8
    lea     r8, [rax + MECHD_GBLOG_OFF]
    mov     [rdx + 0x1e8], r8
.pbg_gdn_1md_ok:
    mov     [rdx + 0x1f0], r9d

.pbg_gdn_wv_nx:
    inc     dword [rsp + 60]
    jmp     .pbg_gdn_wv_lp
%endif
.pbg_gdn_sl_dn:

    ; 4. gdn_out (M=5120, K=3072, out_flag=2 FP16 -> PEER_PART0_OFF)
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_GDN_OUT * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART0_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFY_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    mov     r9d, 2
    call    pbt_emit_bn_gemm
    add     rsp, 8
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR

    inc     dword [rsp + 40]
    jmp     .pbg_after_seq

    ; ============== FULL ATTENTION LAYER (fa_idx 0..15) ==============
.pbg_full_attn:
    ; Fused 3-way VFP6 att_q (6144) + att_k (512) + att_v (512) = 7168 rows (224 CTAs, -32 QMDs!)
    mov     rdi, [rsp + 32]
    cmp     dword [rdi + SL_ATT_Q*GSLOT_SIZE + GSLOT_QTYPE], QT_VFP6_RD32
    jne     .pbg_att_qkv_unfused
    cmp     dword [rdi + SL_ATT_K*GSLOT_SIZE + GSLOT_QTYPE], QT_VFP6_RD32
    jne     .pbg_att_qkv_unfused
    cmp     dword [rdi + SL_ATT_V*GSLOT_SIZE + GSLOT_QTYPE], QT_VFP6_RD32
    jne     .pbg_att_qkv_unfused
    cmp     dword [rsp + 20], 16
    ja      .pbg_att_qkv_m32
%ifndef BN16_LEGACY
%ifndef BN16_NO_MULTI
    PBT_Q   k_gemv_bn16_vfp6_bm32_multi_sm70, 224, 1, 256, 80, 0x4000
    jmp     .pbg_att_qkv_multi_cb
%endif
%endif
    jmp     .pbg_att_qkv_unfused
.pbg_att_qkv_m32:
%ifndef BN32_V2_LEGACY
%ifndef BN32_NO_MULTI
    PBT_Q   k_gemv_bn32_vfp6_bm32_multi_sm70, 224, 1, 256, 96, 0x8000
    jmp     .pbg_att_qkv_multi_cb
%endif
%endif
    jmp     .pbg_att_qkv_unfused
.pbg_att_qkv_multi_cb:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8               ; Y0_va = att_q [B, 6144]
    mov     rdi, [rsp + 32]
    mov     r8, [rdi + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8               ; W0_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8               ; x_f16_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8               ; state_va ([+16] = B_tot)
    mov     dword [rdx + 0x180], 7168       ; M_total = 6144 + 512 + 512
    mov     dword [rdx + 0x184], 5120       ; K = 5120
    mov     dword [rdx + 0x188], 6144       ; ldY0 = 6144
    mov     dword [rdx + 0x18c], 0          ; out_flag = FP32
    mov     dword [rdx + 0x190], 192        ; bm_split1 = 6144 / 32
    mov     dword [rdx + 0x194], 208        ; bm_split2 = (6144 + 512) / 32
    mov     r8d, [rsp + 20]
    mov     [rdx + 0x198], r8d              ; B_imm = B_tot
    mov     r8, [rdi + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8               ; W1_va = att_k
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8               ; Y1_va = att_k [B, 512]
    mov     dword [rdx + 0x1b0], 512        ; ldY1 = 512
    mov     dword [rdx + 0x1b4], 512        ; ldY2 = 512
    mov     r8, [rdi + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b8], r8               ; W2_va = att_v
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x1c0], r8               ; Y2_va = att_v [B, 512]
    jmp     .pbg_att_qkv_done
.pbg_att_qkv_unfused:
    ; 1. att_q (M=6144, K=5120) -> ACT_BUFA_OFF
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_ATT_Q * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 6144
    mov     r8d, 5120
    xor     r9d, r9d
    call    pbt_emit_bn_gemm
    add     rsp, 8

    ; 2. att_k (M=512, K=5120) -> ACT_BUFC_OFF
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_ATT_K * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFC_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 512
    mov     r8d, 5120
    xor     r9d, r9d
    call    pbt_emit_bn_gemm
    add     rsp, 8

    ; 3. att_v (M=512, K=5120) -> ACT_BUFY_OFF
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_ATT_V * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFY_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 512
    mov     r8d, 5120
    xor     r9d, r9d
    call    pbt_emit_bn_gemm
    add     rsp, 8
.pbg_att_qkv_done:

    ; 4. Full-Attention Q/K norm+RoPE + Q8_0_64/K8V4 KV write + HMMA.884 Split-K FlashDecode + Reduce!
    ;    Both Q8_0_64 and --kv-k8v4 use batched multi-slot waves (16L x 3 = 48 QMDs at B=16,
    ;    -976 QMDs/GPU/step, dynamic active_sk grid_y trim, +0 B VRAM, 0-ULP bit-exact).
    ;    Opt-out via -DATTN_MULTISLOT_LEGACY restores 16L * n_slots * 4 serial QMDs for ABBA.
%ifdef ATTN_MULTISLOT_LEGACY
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pbg_fa_k8v4
    mov     dword [rsp + 48], 0             ; row_off = 0
    mov     dword [rsp + 52], 0             ; s_idx = 0
.pbg_fa_sl_lp:
    mov     ebx, [rsp + 52]
    cmp     ebx, [rsp + 16]
    jae     .pbg_fa_sl_dn
    mov     rax, [rsp + 0]
    mov     ebp, [rax + rbx*4]              ; slot_id
    mov     rax, [rsp + 8]
    mov     eax, [rax + rbx*4]              ; K_s
    mov     [rsp + 56], eax
    mov     dword [rsp + 60], 0             ; sub_idx
.pbg_fa_sub_lp:
    mov     eax, [rsp + 56]
    test    eax, eax
    jle     .pbg_fa_sl_nx
    cmp     eax, 8
    jbe     .pbg_fa_ck_ok
    mov     eax, 8
.pbg_fa_ck_ok:
    push    rax                             ; [rsp+0] = sub_k (1..8)

    ; Slot state_va -> r11
    mov     edi, r13d
    mov     esi, ebp
    call    pbt_slot_st_va
    mov     r11d, [rsp + 8 + 60]
    shl     r11, 6
    lea     r11, [rax + ST_SLOT_STATE_OFF + r11]
    push    r11                             ; [rsp+0]=slot_state_va, [rsp+8]=sub_k

    mov     r15d, [rsp + 16 + 48]           ; row_off
    mov     ecx, [rsp + 8]                  ; sub_k

    ; (a) Q-only RMSNorm + RoPE64 (grid=(12, sub_k, 1))
    PBT_Q   k_qk_norm_rope_kv_256_batch_q38, 12, ecx, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    imul    r8, 24576                       ; row_off * 6144 * 4
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8
    mov     r8, r15
    shl     r8, 11                          ; row_off * 512 * 4
    add     r8, ACT_BUFC_OFF
    add     r8, rcx
    mov     [rdx + 0x168], r8
    mov     r8, r15
    shl     r8, 11
    add     r8, ACT_BUFY_OFF
    add     r8, rcx
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]        ; Q scratch [sub_k, 12, 256]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     r9, [rsp + 16 + 32]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rsp + 0]                   ; slot_state_va
    mov     [rdx + 0x1b0], r8

    ; (b) K-RMSNorm + RoPE64 + Q8_0_64 KV Write (grid=(2, sub_k, 1))
    mov     ecx, [rsp + 8]
    PBT_Q   k_kv_write_q8_0_64_sm70, 2, ecx, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    shl     r8, 11
    add     r8, ACT_BUFC_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8
    mov     r8, r15
    shl     r8, 11
    add     r8, ACT_BUFY_OFF
    add     r8, rcx
    mov     [rdx + 0x168], r8
    push    rbp
    mov     edi, ebp                        ; slot_id
    mov     ebp, [rsp + 24 + 44]            ; fa_idx
    mov     esi, 0x170
    call    pbt_fill_slot_kv_q8
    pop     rbp
    mov     r9, [rsp + 16 + 32]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8
    mov     r8, [rsp + 0]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0

    ; (c) Split-K Single-Pass T14-Bc32 HMMA.884 FlashDecoding (62.75 KiB SMEM, 96r, gx=2, gy=40, uniform 0x11)
    ;     sub_k is chunked <= 8; static sk=40 fills exact 80-CTA wave (3.78 MiB <= 10.0 MiB ACT_SK_OFF).
    PBT_Q   k_fa_verify_hmma_q8_0_64_sm70, 2, 40, 384, 96, 0xFB00
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    push    rbp
    mov     edi, ebp
    mov     ebp, [rsp + 24 + 44]
    mov     esi, 0x170
    call    pbt_fill_slot_kv_q8
    pop     rbp
    mov     r8, [rsp + 0]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x198], 40
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 0

    ; (d) Split-K LSE Reduce + Attention Gate -> ACT_XF16_OFF + row_off * 3072 * 2
    mov     ecx, [rsp + 8]
    PBT_Q   k_flash_decode_q8_0_64_red_sm70, 12, ecx, 32, 48, 0
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    imul    r8, 6144
    add     r8, ACT_XF16_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, r15
    imul    r8, 24576
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x170], r8
    mov     r8, [rsp + 0]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 40
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     qword [rdx + 0x190], 0

    pop     r11
    pop     rax                             ; sub_k
    add     [rsp + 48], eax
    sub     [rsp + 56], eax
    inc     dword [rsp + 60]
    jmp     .pbg_fa_sub_lp
.pbg_fa_sl_nx:
    inc     dword [rsp + 52]
    jmp     .pbg_fa_sl_lp

    ; --- Legacy Serial Per-Slot K8V4 Full-Attention Loop (ABBA toggle only) ---
    ; Stack scratch inside existing 88 B frame (zero mid-loop pushes -> strict 16B alignment):
    ;   [48]=row_off, [52]=s_idx, [56]=rem_k, [60]=sub_idx, [64]=sub_k,
    ;   [68]=slot_id, [72]=slot_state_va (u64)
.pbg_fa_k8v4:
    mov     dword [rsp + 48], 0             ; row_off = 0
    mov     dword [rsp + 52], 0             ; s_idx = 0
.pbg_fa_k8_sl_lp:
    mov     ebx, [rsp + 52]
    cmp     ebx, [rsp + 16]
    jae     .pbg_fa_sl_dn
    mov     rax, [rsp + 0]
    mov     eax, [rax + rbx*4]
    mov     [rsp + 68], eax                 ; slot_id
    mov     rax, [rsp + 8]
    mov     eax, [rax + rbx*4]
    mov     [rsp + 56], eax                 ; rem_k = K_s
    mov     dword [rsp + 60], 0             ; sub_idx = 0
.pbg_fa_k8_sub_lp:
    mov     eax, [rsp + 56]
    test    eax, eax
    jle     .pbg_fa_k8_sl_nx
    cmp     eax, 8
    jbe     .pbg_fa_k8_ck_ok
    mov     eax, 8
.pbg_fa_k8_ck_ok:
    mov     [rsp + 64], eax                 ; sub_k (1..8)

    mov     edi, r13d                       ; rank
    mov     esi, [rsp + 68]                 ; slot_id
    call    pbt_slot_st_va
    mov     r11d, [rsp + 60]                ; sub_idx
    shl     r11, 6
    lea     r11, [rax + ST_SLOT_STATE_OFF + r11]
    mov     [rsp + 72], r11                 ; slot_state_va

    mov     r15d, [rsp + 48]                ; row_off
    mov     ecx, [rsp + 64]                 ; sub_k

    ; (a) Q-only RMSNorm + RoPE64 (grid=(12, sub_k, 1), never touches KV!)
    PBT_Q   k_qk_norm_rope_kv_256_batch_q38, 12, ecx, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    imul    r8, 24576                       ; row_off * 6144 * 4
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8               ; qg_f32_va
    mov     r8, r15
    shl     r8, 11                          ; row_off * 512 * 4
    add     r8, ACT_BUFC_OFF
    add     r8, rcx
    mov     [rdx + 0x168], r8               ; k_f32_va
    mov     r8, r15
    shl     r8, 11
    add     r8, ACT_BUFY_OFF
    add     r8, rcx
    mov     [rdx + 0x170], r8               ; v_f32_va
    lea     r8, [rcx + ACT_BUFB_OFF]        ; q_out_f32_va scratch [sub_k, 12, 256]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     r9, [rsp + 32]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8               ; q_norm_va
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8               ; k_norm_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8               ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8               ; rope_sin_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x1b0], r8               ; slot_state_va

    ; (b) Fused K-RMSNorm + RoPE64 + K8V4 KV Write (grid=(2, sub_k, 1), v_center_va at 0x1b8)
    mov     ecx, [rsp + 64]
    PBT_Q   k_kv_write_k8v4_sm70, 2, ecx, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    shl     r8, 11
    add     r8, ACT_BUFC_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8               ; k_in_f32_va
    mov     r8, r15
    shl     r8, 11
    add     r8, ACT_BUFY_OFF
    add     r8, rcx
    mov     [rdx + 0x168], r8               ; v_in_f32_va
    mov     edi, [rsp + 68]                 ; slot_id
    mov     ebp, [rsp + 44]                 ; fa_idx (zero-extended into rbp)
    mov     esi, 0x170
    call    pbt_fill_slot_kv_q8
    mov     r9, [rsp + 32]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8               ; k_norm_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8               ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8               ; rope_sin_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x1a8], r8               ; slot_state_va
    mov     dword [rdx + 0x1b0], 0          ; start_pos_imm
    mov     dword [rdx + 0x1b4], 0          ; B_imm
    call    get_kv_v_center_layer_va        ; rbp = fa_idx, r13d = rank -> r8
    mov     [rdx + 0x1b8], r8               ; v_center_va ([2, 256] f32 or 0)

    ; (c) Split-K Single-Pass T14-Bc32 HMMA.884 K8V4 FlashDecoding (grid=(2, 40, 1))
    PBT_Q   k_fa_verify_hmma_k8v4_sm70, 2, PBT_ATTN_SPLIT_K, 384, 96, 0xFB00
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8               ; sk_buf_va
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8               ; q_f32_va
    mov     edi, [rsp + 68]                 ; slot_id
    mov     ebp, [rsp + 44]                 ; fa_idx
    mov     esi, 0x170
    call    pbt_fill_slot_kv_q8
    mov     r8, [rsp + 72]
    mov     [rdx + 0x190], r8               ; slot_state_va
    mov     dword [rdx + 0x198], PBT_ATTN_SPLIT_K
    mov     dword [rdx + 0x19c], 0          ; start_pos_imm
    mov     dword [rdx + 0x1a0], 0          ; B_imm

    ; (d) Split-K LSE Reduce + Attention Gate + V-Center Add -> ACT_XF16_OFF + row_off * 6144
    mov     ecx, [rsp + 64]
    PBT_Q   k_flash_decode_q8_0_64_red_sm70, 12, ecx, 32, 48, 0
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    imul    r8, 6144
    add     r8, ACT_XF16_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8               ; out_f16_va
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8               ; sk_buf_va
    mov     r8, r15
    imul    r8, 24576
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x170], r8               ; qg_f32_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x178], r8               ; slot_state_va
    mov     dword [rdx + 0x180], PBT_ATTN_SPLIT_K
    mov     dword [rdx + 0x184], 0          ; start_pos_imm
    mov     dword [rdx + 0x188], 0          ; B_imm
    mov     dword [rdx + 0x18c], 0          ; _pad
    mov     ebp, [rsp + 44]                 ; fa_idx
    call    get_kv_v_center_layer_va        ; rbp = fa_idx, r13d = rank -> r8
    mov     [rdx + 0x190], r8               ; v_center_va ([2, 256] f32 or 0)

    mov     eax, [rsp + 64]
    add     [rsp + 48], eax                 ; row_off += sub_k
    sub     [rsp + 56], eax                 ; rem_k -= sub_k
    inc     dword [rsp + 60]                ; sub_idx++
    jmp     .pbg_fa_k8_sub_lp
.pbg_fa_k8_sl_nx:
    inc     dword [rsp + 52]
    jmp     .pbg_fa_k8_sl_lp
%else
    ; Group active slots by sub-chunk wave (0..3, <=8 tokens/slot/wave) so Sarathi K_s > 8
    ; stays strictly ordered per slot via hardware DEP_TYPE_GRID between waves, while all
    ; active slots in a wave execute in 3 batched multi-slot QMDs (+0 B VRAM, 0 spinlocks!).
    ; Works identically for both Q8_0_64 and --kv-k8v4 (pbt_fill_slot_kv_q8 fills 4-plane
    ; Q8 or K8V4 pointers into AttnSlotDesc; active_sk dynamic grid_y trim covers both!).
    ; Stack scratch inside existing 88 B frame:
    ;   [48]=row_base, [52]=s_idx, [56]=wave_off, [60]=wave, [64]=n_wave,
    ;   [68]=last_slot_id, [72]=w_desc_va (or slot_state_va in n_wave==1),
    ;   [80]=last_tok_off, [84]=max_sub_k (u16), [86]=b_wave (u16)
    mov     dword [rsp + 60], 0             ; wave = 0..3 (sub_idx)
.pbg_fa_wv_lp:
    mov     eax, [rsp + 60]
    cmp     eax, 4
    jae     .pbg_fa_sl_dn
    shl     eax, 3                          ; wave_off = wave * 8 (0, 8, 16, 24)
    mov     [rsp + 56], eax

    ; w_desc_va = g_pbt_qmd_va[rank] + PBT_ATTN_DESC_OFF + ((fa_idx*4 + wave) << 10)
    mov     eax, [rsp + 44]                 ; fa_idx (0..15)
    shl     eax, 2
    add     eax, [rsp + 60]                 ; 0..63
    shl     rax, 10                         ; * 1024 B (16 x 64 B AttnSlotDesc)
    add     rax, PBT_ATTN_DESC_OFF
    lea     rcx, [rel g_pbt_qmd_va]
    add     rax, [rcx + r13*8]
    mov     [rsp + 72], rax

    mov     dword [rsp + 48], 0             ; row_base = 0
    mov     dword [rsp + 52], 0             ; s_idx = 0
    mov     dword [rsp + 64], 0             ; n_wave = 0
    mov     dword [rsp + 84], 0             ; max_sub_k = 0 (lo16), b_wave = 0 (hi16)
.pbg_fa_sc_lp:
    mov     ebx, [rsp + 52]
    cmp     ebx, [rsp + 16]
    jae     .pbg_fa_sc_dn
    mov     rax, [rsp + 8]                  ; k_per_slot
    mov     ecx, [rax + rbx*4]              ; K_s
    test    ecx, ecx
    jle     .pbg_fa_sc_nx                   ; skip zero-length slot cleanly
    mov     edx, [rsp + 48]                 ; row_base_s
    add     [rsp + 48], ecx                 ; advance row_base for subsequent slots
    sub     ecx, [rsp + 56]                 ; rem = K_s - wave*8
    jle     .pbg_fa_sc_nx                   ; slot finished in an earlier wave
    cmp     ecx, 8
    jbe     .pbg_fa_bsub_ok
    mov     ecx, 8
.pbg_fa_bsub_ok:
    add     edx, [rsp + 56]                 ; tok_off = row_base_s + wave*8
    mov     rax, [rsp + 0]                  ; slot_ids
    mov     ebp, [rax + rbx*4]              ; slot_id

    mov     r15d, [rsp + 64]
    cmp     r15d, PAR_MAX_BATCH
    jae     .pbg_fa_sc_nx
    inc     dword [rsp + 64]
    mov     [rsp + 68], ebp                 ; last_slot_id (for n_wave == 1)
    mov     [rsp + 80], edx                 ; last_tok_off (for n_wave == 1)
    cmp     cx, [rsp + 84]
    jbe     .pbg_fa_msk_ok
    mov     [rsp + 84], cx                  ; max_sub_k
.pbg_fa_msk_ok:
    movzx   eax, word [rsp + 86]            ; sk_tok_off for this slot
    add     word [rsp + 86], cx             ; b_wave += sub_k

    shl     r15, 6                          ; * PBT_ATTN_DESC_STRIDE (64 B)
    add     r15, [rsp + 72]                 ; &desc[wave_slot_idx] (BAR1 WC write-only!)

    ; Write 4-plane Q8 or K8V4 pointers at [r15 + 0x00..0x18] (exact 16B stack alignment)
    push    rax                             ; sk_tok_off
    push    rdx                             ; tok_off
    push    rcx                             ; sub_k
    push    rbp                             ; slot_id
    mov     edi, ebp                        ; slot_id
    mov     ebp, [rsp + 32 + 44]            ; fa_idx
    mov     rdx, r15                        ; desc entry ptr
    xor     esi, esi                        ; base_off = 0
    call    pbt_fill_slot_kv_q8
    mov     edi, r13d                       ; rank
    mov     esi, [rsp + 0]                  ; slot_id (keep 4 pushes = 32B aligned!)
    call    pbt_slot_st_va                  ; rax = slot ST slab base
    pop     rbp                             ; slot_id
    mov     r10d, [rsp + 24 + 60]           ; wave (= sub_idx)
    shl     r10, 6
    lea     r8, [rax + ST_SLOT_STATE_OFF]
    add     r8, r10
    mov     [r15 + 0x20], r8                ; state_va (+ wave*64)
    pop     rcx                             ; sub_k
    pop     rdx                             ; tok_off
    pop     rax                             ; sk_tok_off
    mov     [r15 + 0x28], edx               ; tok_off
    mov     [r15 + 0x2c], eax               ; sk_tok_off
    mov     dword [r15 + 0x30], 0           ; start_pos_imm (unused when state_va != 0)
    mov     [r15 + 0x34], ecx               ; b_slot_imm (hint 1..8)
    mov     qword [r15 + 0x38], 0           ; _reserved
.pbg_fa_sc_nx:
    inc     dword [rsp + 52]
    jmp     .pbg_fa_sc_lp

.pbg_fa_sc_dn:
    mov     ebx, [rsp + 64]                 ; n_wave
    test    ebx, ebx
    jz      .pbg_fa_sl_dn                   ; all slots finished in earlier waves
    cmp     ebx, 1
    je      .pbg_fa_emit_1

    ; --- Multi-slot batched wave (n_wave >= 2): 3 QMDs total (0 spinlocks, 0-ULP exact!) ---
    ; (a)+(b) Fused multi-slot Q-RMSNorm+RoPE64 + K-RMSNorm+RoPE64 + Q8_0_64 / K8V4 KV Write
    movzx   ecx, word [rsp + 84]            ; max_sub_k (1..8)
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pbg_fa_ms_qk_k8v4
    PBT_Q   k_qk_norm_rope_kv_write_q8_0_64_ms_sm70, 14, ecx, 128, 48, 0x400
    jmp     .pbg_fa_ms_qk_cb0
.pbg_fa_ms_qk_k8v4:
    PBT_Q   k_qk_norm_rope_kv_write_k8v4_ms_sm70, 14, ecx, 128, 48, 0x400
.pbg_fa_ms_qk_cb0:
    mov     [rax + 14*4], ebx               ; grid_z = n_wave
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8               ; k_in_base_va
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8               ; v_in_base_va
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8               ; qg_base_va
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8               ; q_out_base_va
    mov     r9, [rsp + 32]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8               ; q_norm_va
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x188], r8               ; k_norm_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x190], r8               ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x198], r8               ; rope_sin_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x1a0], r8               ; desc_va
    mov     [rdx + 0x1a8], ebx              ; n_slots = n_wave
    mov     dword [rdx + 0x1ac], 0
    cmp     dword [rel g_kv_k8v4], 0
    je      .pbg_fa_ms_qk_done
    mov     ebp, [rsp + 44]                 ; fa_idx
    call    get_kv_v_center_layer_va        ; rbp = fa_idx, r13d = rank -> r8
    mov     [rdx + 0x1b0], r8               ; v_center_va ([2, 256] f32 or 0)
.pbg_fa_ms_qk_done:

    ; Select tight sk_buf_va: ACT_SK_OFF (10 MiB) for b_wave <= 20, else ACT_BUFB_OFF+1 MiB (16 MiB free tail)
    movzx   r15d, word [rsp + 86]           ; b_wave (2..32)
    mov     rbp, ACT_SK_OFF
    cmp     r15d, PBT_ATTN_SK_ACT_MAX_B
    jbe     .pbg_fa_sk_ok
    mov     rbp, PBT_ATTN_SK_OVF_OFF
.pbg_fa_sk_ok:
    add     rbp, [r12 + G_ACT_VA]           ; sk_base_va

    ; (c) Multi-slot Single-Pass T14-Bc32 HMMA.884 FlashDecoding (grid=(2, active_sk, n_wave))
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pbg_fa_ms_fav_k8v4
    PBT_Q   k_fa_verify_hmma_q8_0_64_ms_sm70, 2, PBT_ATTN_SPLIT_K, 384, 96, 0xFB00
    jmp     .pbg_fa_ms_fav_cb0
.pbg_fa_ms_fav_k8v4:
    PBT_Q   k_fa_verify_hmma_k8v4_ms_sm70, 2, PBT_ATTN_SPLIT_K, 384, 96, 0xFB00
.pbg_fa_ms_fav_cb0:
    mov     [rax + 14*4], ebx               ; grid_z = n_wave
    mov     r8d, r13d
    shl     r8d, 2
    add     r8d, [rsp + 60]                 ; rw = rank*4 + wave
    lea     r9,  [rel g_pbt_fa_qmd_cnt]
    mov     r10d, [r9 + r8*4]
    cmp     r10d, 16
    jae     .pbg_fa_rec_ms_sk
    inc     dword [r9 + r8*4]
    shl     r8, 4
    add     r8, r10
    lea     r9,  [rel g_pbt_fa_qmd_ptrs]
    mov     [r9 + r8*8], rax
.pbg_fa_rec_ms_sk:
    mov     [rdx + 0x160], rbp              ; sk_buf_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8               ; q_base_f32_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x170], r8               ; desc_va
    mov     [rdx + 0x178], ebx              ; n_slots = n_wave
    mov     dword [rdx + 0x17c], PBT_ATTN_SPLIT_K
    mov     [rdx + 0x180], r15d             ; b_wave_stride
    mov     dword [rdx + 0x184], 0

    ; (d) Multi-slot Split-K LSE Reduce + Attention Gate + Optional V-Center -> ACT_XF16_OFF
    movzx   ecx, word [rsp + 84]            ; max_sub_k (1..8)
    PBT_Q   k_flash_decode_q8_0_64_red_ms_sm70, 12, ecx, 32, 48, 0
    mov     [rax + 14*4], ebx               ; grid_z = n_wave
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8               ; out_f16_base_va
    mov     [rdx + 0x168], rbp              ; sk_buf_va
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8               ; qg_base_f32_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x178], r8               ; desc_va
    mov     [rdx + 0x180], ebx              ; n_slots = n_wave
    mov     dword [rdx + 0x184], PBT_ATTN_SPLIT_K
    mov     [rdx + 0x188], r15d             ; b_wave_stride
    mov     dword [rdx + 0x18c], 0
    xor     r8d, r8d
    cmp     dword [rel g_kv_k8v4], 0
    je      .pbg_fa_ms_red_vc
    mov     ebp, [rsp + 44]                 ; fa_idx (rbp no longer needed)
    call    get_kv_v_center_layer_va        ; rbp = fa_idx, r13d = rank -> r8
.pbg_fa_ms_red_vc:
    mov     [rdx + 0x190], r8               ; v_center_va ([2, 256] f32 or 0)
    jmp     .pbg_fa_wv_nx

.pbg_fa_emit_1:
    cmp     dword [rel g_kv_k8v4], 0
    jne     .pbg_fa_emit_1_k8v4
    ; --- Single-slot wave fast path (n_wave == 1, Q8): 3 fused QMDs, zero descriptor indirection ---
    mov     ebp, [rsp + 68]                 ; slot_id
    mov     r15d, [rsp + 80]                ; tok_off
    mov     edi, r13d
    mov     esi, ebp
    call    pbt_slot_st_va
    mov     r10d, [rsp + 60]                ; wave
    shl     r10, 6
    lea     r8, [rax + ST_SLOT_STATE_OFF]
    add     r8, r10
    mov     [rsp + 72], r8                  ; slot_state_va (w_desc_va no longer needed)

    movzx   ecx, word [rsp + 84]            ; sub_k (1..8)
    PBT_Q   k_qk_norm_rope_kv_write_q8_0_64_sm70, 14, ecx, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    shl     r8, 11                          ; tok_off * 512 * 4
    add     r8, ACT_BUFC_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8               ; k_in_f32_va
    mov     r8, r15
    shl     r8, 11
    add     r8, ACT_BUFY_OFF
    add     r8, rcx
    mov     [rdx + 0x168], r8               ; v_in_f32_va
    mov     edi, [rsp + 68]
    mov     ebp, [rsp + 44]                 ; fa_idx
    mov     esi, 0x170
    call    pbt_fill_slot_kv_q8
    mov     r9, [rsp + 32]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8               ; k_norm_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8               ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8               ; rope_sin_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x1a8], r8               ; state_va
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    imul    r8, 24576                       ; tok_off * 6144 * 4
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x1b8], r8               ; qg_f32_va
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1c0], r8               ; q_out_f32_va
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1c8], r8               ; q_norm_va

    PBT_Q   k_fa_verify_hmma_q8_0_64_sm70, 2, PBT_ATTN_SPLIT_K, 384, 96, 0xFB00
    mov     r8d, r13d
    shl     r8d, 2
    add     r8d, [rsp + 60]
    lea     r9,  [rel g_pbt_fa_qmd_cnt]
    mov     r10d, [r9 + r8*4]
    cmp     r10d, 16
    jae     .pbg_fa_rec_1_sk
    inc     dword [r9 + r8*4]
    shl     r8, 4
    add     r8, r10
    lea     r9,  [rel g_pbt_fa_qmd_ptrs]
    mov     [r9 + r8*8], rax
.pbg_fa_rec_1_sk:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 68]
    mov     ebp, [rsp + 44]
    mov     esi, 0x170
    call    pbt_fill_slot_kv_q8
    mov     r8, [rsp + 72]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x198], PBT_ATTN_SPLIT_K
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 0

    movzx   ecx, word [rsp + 84]
    PBT_Q   k_flash_decode_q8_0_64_red_sm70, 12, ecx, 32, 48, 0
    mov     rcx, [r12 + G_ACT_VA]
    mov     r8, r15
    imul    r8, 6144
    add     r8, ACT_XF16_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, r15
    imul    r8, 24576
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x170], r8
    mov     r8, [rsp + 72]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], PBT_ATTN_SPLIT_K
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     qword [rdx + 0x190], 0
    jmp     .pbg_fa_wv_nx

.pbg_fa_emit_1_k8v4:
    ; --- Single-slot wave fast path (n_wave == 1, K8V4): 3 fused QMDs + dynamic active_sk trim ---
    ; (a)+(b) Fused QK norm+RoPE + K8V4 KV write using desc[0] at [rsp + 72] (n_slots = 1)
    movzx   ecx, word [rsp + 84]            ; sub_k (1..8)
    PBT_Q   k_qk_norm_rope_kv_write_k8v4_ms_sm70, 14, ecx, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8               ; k_in_base_va
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8               ; v_in_base_va
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8               ; qg_base_va
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8               ; q_out_base_va (writes at +tok_off*12288)
    mov     r9, [rsp + 32]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8               ; q_norm_va
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x188], r8               ; k_norm_va
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x190], r8               ; rope_cos_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x198], r8               ; rope_sin_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x1a0], r8               ; desc_va (desc[0] populated by .pbg_fa_sc_lp)
    mov     dword [rdx + 0x1a8], 1          ; n_slots = 1
    mov     dword [rdx + 0x1ac], 0
    mov     ebp, [rsp + 44]                 ; fa_idx
    call    get_kv_v_center_layer_va        ; rbp = fa_idx, r13d = rank -> r8
    mov     [rdx + 0x1b0], r8               ; v_center_va ([2, 256] f32 or 0)

    ; Resolve slot_state_va into [rsp + 72] (w_desc_va no longer needed)
    mov     edi, r13d
    mov     esi, [rsp + 68]                 ; slot_id
    call    pbt_slot_st_va
    mov     r10d, [rsp + 60]                ; wave
    shl     r10, 6
    lea     r8, [rax + ST_SLOT_STATE_OFF]
    add     r8, r10
    mov     [rsp + 72], r8                  ; slot_state_va

    ; (c) Single-slot T14-Bc32 HMMA.884 K8V4 FlashDecoding (recorded for dynamic active_sk trim!)
    PBT_Q   k_fa_verify_hmma_k8v4_sm70, 2, PBT_ATTN_SPLIT_K, 384, 96, 0xFB00
    mov     r8d, r13d
    shl     r8d, 2
    add     r8d, [rsp + 60]
    lea     r9,  [rel g_pbt_fa_qmd_cnt]
    mov     r10d, [r9 + r8*4]
    cmp     r10d, 16
    jae     .pbg_fa_rec_1k8_sk
    inc     dword [r9 + r8*4]
    shl     r8, 4
    add     r8, r10
    lea     r9,  [rel g_pbt_fa_qmd_ptrs]
    mov     [r9 + r8*8], rax
.pbg_fa_rec_1k8_sk:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8               ; sk_buf_va
    mov     r15d, [rsp + 80]                ; tok_off (zero-extended)
    imul    r8, r15, 12288                  ; tok_off * 12 * 256 * 4
    add     r8, ACT_BUFB_OFF
    add     r8, rcx
    mov     [rdx + 0x168], r8               ; q_f32_va = ACT_BUFB_OFF + tok_off*12288
    mov     edi, [rsp + 68]                 ; slot_id
    mov     ebp, [rsp + 44]                 ; fa_idx
    mov     esi, 0x170
    call    pbt_fill_slot_kv_q8
    mov     r8, [rsp + 72]
    mov     [rdx + 0x190], r8               ; state_va
    mov     dword [rdx + 0x198], PBT_ATTN_SPLIT_K
    mov     dword [rdx + 0x19c], 0          ; start_pos_imm
    mov     dword [rdx + 0x1a0], 0          ; B_imm

    ; (d) Single-slot Split-K LSE Reduce + Attention Gate + V-Center -> ACT_XF16_OFF + tok_off*6144
    movzx   ecx, word [rsp + 84]
    PBT_Q   k_flash_decode_q8_0_64_red_sm70, 12, ecx, 32, 48, 0
    mov     rcx, [r12 + G_ACT_VA]
    mov     r15d, [rsp + 80]                ; tok_off
    mov     r8, r15
    imul    r8, 6144
    add     r8, ACT_XF16_OFF
    add     r8, rcx
    mov     [rdx + 0x160], r8               ; out_f16_va
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8               ; sk_buf_va
    mov     r8, r15
    imul    r8, 24576
    add     r8, ACT_BUFA_OFF
    add     r8, rcx
    mov     [rdx + 0x170], r8               ; qg_f32_va
    mov     r8, [rsp + 72]
    mov     [rdx + 0x178], r8               ; state_va
    mov     dword [rdx + 0x180], PBT_ATTN_SPLIT_K
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     ebp, [rsp + 44]                 ; fa_idx
    call    get_kv_v_center_layer_va        ; rbp = fa_idx, r13d = rank -> r8
    mov     [rdx + 0x190], r8               ; v_center_va ([2, 256] f32 or 0)

.pbg_fa_wv_nx:
    inc     dword [rsp + 60]
    jmp     .pbg_fa_wv_lp
%endif

.pbg_fa_sl_dn:

    ; 5. att_o (M=5120, K=3072, out_flag=2 FP16 -> PEER_PART0_OFF)
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_ATT_O * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART0_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    mov     r9d, 2
    call    pbt_emit_bn_gemm
    add     rsp, 8
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR

    inc     dword [rsp + 44]

    ; ============== AR #1 + FFN (BN16/32) + AR #2 ==============
.pbg_after_seq:
    mov     ecx, [rsp + 20]                 ; B_tot
    PBT_Q   k_nvlink_ar_f16_res_rmsnorm_f16_v2_640, ecx, 1, 640, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART0_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 24]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART0_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [rsp + 32]
    mov     r8, [r8 + SL_POST_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 24]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    lea     ecx, [r14d*2 + 1]
    mov     [rdx + 0x1a8], ecx
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0
    mov     [rdx + 0x1c0], r13d

    ; Fused VFP6 gate+up+SiLU(gate)*up -> FP16 in ACT_BUFA_OFF (-128 QMDs, 0 FP32 FFN traffic!)
    mov     rdi, [rsp + 32]
    cmp     dword [rdi + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE], QT_VFP6_RD32
    jne     .pbg_ffn_unfused
    cmp     dword [rdi + SL_FFN_UP*GSLOT_SIZE + GSLOT_QTYPE], QT_VFP6_RD32
    jne     .pbg_ffn_unfused
    cmp     dword [rsp + 20], 16
    ja      .pbg_ffn_swi32
%ifndef BN16_LEGACY
%ifndef BN16_NO_FUSED_SWIGLU
%ifdef BN16_SWIGLU_R80
    PBT_Q   k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 80, 0x4000
%else
    PBT_Q   k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 64, 0x4000
%endif
    jmp     .pbg_ffn_swi_cb
%endif
%endif
    jmp     .pbg_ffn_unfused
.pbg_ffn_swi32:
%ifndef BN32_V2_LEGACY
%ifndef BN32_NO_FUSED_SWIGLU
    PBT_Q   k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 96, 0x8000
    jmp     .pbg_ffn_swi_cb
%endif
%endif
    jmp     .pbg_ffn_unfused
.pbg_ffn_swi_cb:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8               ; out_f16_va (disjoint from ACT_XF16_OFF!)
    mov     rdi, [rsp + 32]
    mov     r8, [rdi + SL_FFN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8               ; w0_va (gate_proj)
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8               ; x_f16_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8               ; state_va ([+16] = B_tot)
    mov     dword [rdx + 0x180], FFN_LOCAL  ; M = 8704
    mov     dword [rdx + 0x184], DIM        ; K = 5120
    mov     dword [rdx + 0x188], 0          ; swap_gu = 0
    mov     r8d, [rsp + 20]
    mov     [rdx + 0x198], r8d              ; B_imm = B_tot
    mov     r8, [rdi + SL_FFN_UP*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8               ; w1_va (up_proj)
    lea     rdx, [rcx + ACT_BUFA_OFF]       ; ffn_down reads fused FP16 from ACT_BUFA_OFF
    jmp     .pbg_ffn_down_emit
.pbg_ffn_unfused:
    ; FFN gate (M=8704, K=5120 -> ACT_BUFA_OFF)
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_FFN_GATE * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, FFN_LOCAL
    mov     r8d, DIM
    xor     r9d, r9d
    call    pbt_emit_bn_gemm
    add     rsp, 8

    ; FFN up (M=8704, K=5120 -> ACT_BUFB_OFF)
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_FFN_UP * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFB_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, FFN_LOCAL
    mov     r8d, DIM
    xor     r9d, r9d
    call    pbt_emit_bn_gemm
    add     rsp, 8

    ; SwiGLU -> ACT_XF16_OFF
    mov     ecx, [rsp + 20]
    imul    ecx, FFN_LOCAL
    add     ecx, 511
    shr     ecx, 9
    PBT_Q   k_swiglu_batch_f16_q38, ecx, 1, 128, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], FFN_LOCAL
    lea     rdx, [rcx + ACT_XF16_OFF]

.pbg_ffn_down_emit:
    ; FFN down (M=5120, K=8704 -> PEER_PART1_OFF; FP16 layers 0..62, FP32 layer 63)
    ; rdx = ACT_BUFA_OFF (fused BN=16 VFP6) or ACT_XF16_OFF (unfused BN=32 / fallback)
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, [rsp + 8 + 32]
    add     rdi, SL_FFN_DOWN * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART1_OFF
    mov     ecx, DIM
    mov     r8d, FFN_LOCAL
    mov     r9d, 2
    cmp     r14d, 63
    jne     .pbg_fd_go
    xor     r9d, r9d
.pbg_fd_go:
    call    pbt_emit_bn_gemm
    add     rsp, 8
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR

    cmp     r14d, 63
    je      .pbg_ar2_last
    mov     eax, [rel g_jspec_build_mode]
    or      eax, [rel g_pbt_tap_ar512]
    jz      .pbg_ar2_std
    mov     edi, r14d
    call    jspec_is_tap_layer
    test    eax, eax
    jz      .pbg_ar2_std
    mov     edi, [rsp + 20]
    mov     rsi, [rsp + 24]
    mov     rdx, [rsp + 32]
    call    pbt_emit_ar2_tap_qmd
    jmp     .pbg_l_nx
.pbg_ar2_std:
    mov     ecx, [rsp + 20]
    PBT_Q   k_nvlink_ar_f16_res_rmsnorm_f16_v2_640, ecx, 1, 640, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 24]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [rsp + 32]
    add     r8, 256
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 24]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    lea     ecx, [r14d*2 + 2]
    mov     [rdx + 0x1a8], ecx
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0
    mov     [rdx + 0x1c0], r13d
    jmp     .pbg_l_nx

.pbg_ar2_last:
    PBT_Q   k_nvlink_allreduce_batch_add_v2, 64, 1, 256, 40, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x168], r8
    mov     r9, [rsp + 24]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x170], r9
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x188], r8
    mov     r9, [rsp + 24]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x190], r9
    mov     dword [rdx + 0x198], 128

.pbg_l_nx:
    inc     r14d
    cmp     r14d, 64
    jl      .pbg_l_lp

    ; ============== TAIL: output_norm + BN16/32 lm_head + Batched Argmax ==============
    mov     ecx, [rsp + 20]
    PBT_Q   k_rmsnorm_batch_f16_q38, ecx, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r9, r13
    shl     r9, 4
    lea     r8, [rel q38_gpu_out_norm]
    mov     r8, [r8 + r9 + GSLOT_VA]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8

    ; lm_head via BN=16 / BN=32 INT8 g=64 -> writes [B_tot, 124160] FP32 into G_WF16_VA (<=15.2 MiB)!
    mov     eax, [rsp + 20]
    push    rax
    mov     rdi, r13
    shl     rdi, 4
    lea     rcx, [rel q38_gpu_lmhead]
    add     rdi, rcx
    mov     rsi, [r12 + G_WF16_VA]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, VOCAB_HALF
    mov     r8d, DIM
    xor     r9d, r9d                        ; FP32 logits
    call    pbt_emit_bn_gemm
    add     rsp, 8

    cmp     dword [rel g_pbt_want_t20], 0
    je      .pbg_tail_greedy

%ifdef LMHEAD_T20_LEGACY
    ; Legacy 1-CTA/row top-20 fallback (-DLMHEAD_T20_LEGACY): single QMD/GPU k_pr7_top20_merge_sm70
    mov     ecx, [rsp + 20]
    PBT_Q   k_pr7_top20_merge_sm70, ecx, 1, 256, 56, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    lea     r9, [r8 + CTRL_PBT_T20_VAL_OFF]
    mov     [rdx + 0x160], r9               ; out_val_va [B_tot, 20] f32
    lea     r9, [r8 + CTRL_PBT_T20_ID_OFF]
    mov     [rdx + 0x168], r9               ; out_id_va  [B_tot, 20] u32
    mov     r9, [r12 + G_WF16_VA]
    mov     [rdx + 0x170], r9               ; val_a_va [B_tot, VOCAB_HALF] f32
    mov     qword [rdx + 0x178], 0          ; id_a_va = 0 -> idx + vocab_off_a
    mov     qword [rdx + 0x180], 0          ; val_b_va = 0 -> N_b = 0
    mov     qword [rdx + 0x188], 0          ; id_b_va = 0
    mov     dword [rdx + 0x190], VOCAB_HALF ; N_a = 124160
    mov     dword [rdx + 0x194], 0          ; N_b = 0
    mov     dword [rdx + 0x198], 20         ; K = 20
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x19c], r8d              ; vocab_off_a = rank * 124160
    mov     dword [rdx + 0x1a0], 0          ; vocab_off_b = 0
    jmp     .pbg_tail_rel0
%else
    ; Sampled/mixed batch tail (Upgrade #10b): 2-stage parallel register-resident Top-20
    ;   Stage 1: grid=(80, B_tot, 1), block=256, regs=48, smem=0x100 -> ACT_SK_OFF (+0 B VRAM!)
    ;            VOCAB_HALF = 124,160 = 80 * 1,552 (exact 80-SM multiple; single-pass coalesced LDG)
    mov     ecx, [rsp + 20]
    PBT_Q   k_top20_batch_sm70, 80, ecx, 256, 48, 0x100
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8               ; out_val_va [B_tot, 1600] f32 (<= 200 KiB)
    add     r8, 0x100000
    mov     [rdx + 0x168], r8               ; out_id_va  [B_tot, 1600] u32 (<= 200 KiB)
    mov     r9, [r12 + G_WF16_VA]
    mov     [rdx + 0x170], r9               ; in_val_va  [B_tot, VOCAB_HALF] f32
    mov     qword [rdx + 0x178], 0          ; in_id_va = 0 -> implicit idx + vocab_off
    mov     dword [rdx + 0x180], VOCAB_HALF ; N = 124160
    mov     dword [rdx + 0x184], 20         ; K = 20
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x188], r8d              ; vocab_off = rank * 124160
    mov     dword [rdx + 0x18c], 80         ; grid_x = 80
    mov     dword [rdx + 0x190], 1552       ; chunk_size = 124160 / 80

    ;   Stage 2: grid=(1, B_tot, 1), block=256, regs=48, smem=0x100 -> G_CTRL_VA (+SYSMEMBAR)
    ;            Reduces L2-resident 80 * 20 = 1,600 candidates/row -> final [B_tot, 20]
    mov     ecx, [rsp + 20]
    PBT_Q   k_top20_batch_sm70, 1, ecx, 256, 48, 0x100
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    lea     r9, [r8 + CTRL_PBT_T20_VAL_OFF]
    mov     [rdx + 0x160], r9               ; out_val_va [B_tot, 20] f32
    lea     r9, [r8 + CTRL_PBT_T20_ID_OFF]
    mov     [rdx + 0x168], r9               ; out_id_va  [B_tot, 20] u32
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x170], r8               ; in_val_va  [B_tot, 1600] f32
    add     r8, 0x100000
    mov     [rdx + 0x178], r8               ; in_id_va   [B_tot, 1600] u32
    mov     dword [rdx + 0x180], 1600       ; N = 80 * 20
    mov     dword [rdx + 0x184], 20         ; K = 20
    mov     dword [rdx + 0x188], 0          ; vocab_off = 0 (unused since in_id_va != 0)
    mov     dword [rdx + 0x18c], 1          ; grid_x = 1
    mov     dword [rdx + 0x190], 1600       ; chunk_size = 1600
    jmp     .pbg_tail_rel0
%endif

.pbg_tail_greedy:
    ; Batched Stage-1 Argmax: grid = (256, B_tot, 1) -> ACT_SK_OFF
    mov     ecx, [rsp + 20]
    PBT_Q   k_argmax_p1_b8_sm70, 256, ecx, 256, 32, 0x100
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_WF16_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], VOCAB_HALF
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x17c], r8d
    mov     r8d, [rsp + 20]
    mov     [rdx + 0x180], r8d

    ; Batched Stage-2 Argmax Reduce: grid = (B_tot, 1, 1) -> CTRL_OUT_OFF[0..B_tot-1]
    mov     ecx, [rsp + 20]
    PBT_Q   k_argmax_b8_reduce_sm70, ecx, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], 256
    mov     r8d, [rsp + 20]
    mov     [rdx + 0x17c], r8d

    ; Optional FR-Spec perm_lut remap on all B_tot output IDs!
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    cmp     qword [r8 + rcx + GSLOT_VA], 0
    je      .pbg_tail_rel0
    PBT_Q   k_frspec_remap_top16_sm70, 1, 1, 128, 32, 0
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8d, [rsp + 20]
    mov     [rdx + 0x178], r8d              ; n_elems = B_tot
    mov     dword [rdx + 0x17c], 8
    mov     dword [rdx + 0x180], 4
    mov     dword [rdx + 0x184], VOCAB_SIZE

.pbg_tail_rel0:
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx

    ; Build static pushbuffer at CTRL_PB_PBT_OFF
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_PB_PBT_OFF
    lea     rcx, [rel g_pbt_first_qmd]
    mov     r9, [rcx + r13*8]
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
    mov     rax, r9
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    mfence
    lea     rcx, [rel g_pbt_last_qmd]
    mov     rcx, [rcx + r13*8]
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, 2
    jl      .pbg_rk_lp

    mov     dword [rel g_dec_inv_all], 1
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_batch_forward_ragged(rdi = slot_ids_u32, rsi = tok_ids_u32,
;                          rdx = k_per_slot_u32, ecx = n_active,
;                          r8 = out_toks_u32) -> eax = 0 OK / <0 err
;   Executes ONE continuous-batched / Sarathi / TETRIS step across n_active slots
;   (1 <= B_tot = sum(k_per_slot) <= 32), reading 27B weights ONCE with BN16/32!
;   Writes next_tok for each of the B_tot rows into out_toks_u32[0..B_tot-1]!
; ----------------------------------------------------------------------------
q38_batch_forward_ragged:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (56 B, 16B aligned): [0]=slot_ids, [8]=tok_ids, [16]=k_per_slot,
    ;   [24]=n_active, [28]=B_tot, [32]=out_toks, [40..55]=max_end_wave[0..3]
    sub     rsp, 56

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], ecx
    mov     [rsp + 32], r8

    ; Sum B_tot = sum(k_per_slot[0..n_active-1])
    xor     eax, eax
    xor     ebx, ebx
.bfr_sum:
    cmp     ebx, ecx
    jae     .bfr_sum_dn
    add     eax, [rdx + rbx*4]
    inc     ebx
    jmp     .bfr_sum
.bfr_sum_dn:
    test    eax, eax
    jz      .bfr_err
    cmp     eax, 32
    ja      .bfr_err
    mov     [rsp + 28], eax                 ; B_tot
    cmp     dword [rel g_jspec_build_mode], 0
    je      .bfr_js_ok
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 16]
    mov     edx, [rsp + 24]
    call    q38_jspec_validate_ragged
    test    eax, eax
    js      .bfr_err
    mov     rdi, [rsp + 0]
    mov     rdx, [rsp + 16]
    mov     ecx, [rsp + 24]
    mov     eax, [rsp + 28]
.bfr_js_ok:

    ; Check cached batched QMD graph match (avoids rebuilding graph on steady-state steps!)
    cmp     dword [rel g_pbt_cache_valid], 0
    je      .bfr_rebuild
    mov     r9d, [rel g_jspec_build_mode]
    cmp     r9d, [rel g_pbt_cache_jspec]
    jne     .bfr_rebuild
    mov     r9d, [rel g_pbt_want_t20]
    cmp     r9d, [rel g_pbt_cache_t20]
    jne     .bfr_rebuild
    mov     r9d, [rel g_pbt_tap_ar512]
    cmp     r9d, [rel g_pbt_cache_tap512]
    jne     .bfr_rebuild
    cmp     ecx, [rel g_pbt_cache_n]
    jne     .bfr_rebuild
    cmp     eax, [rel g_pbt_cache_btot]
    jne     .bfr_rebuild
    xor     ebx, ebx
.bfr_cmp:
    cmp     ebx, ecx
    jae     .bfr_cache_hit
    lea     r9, [rel g_pbt_cache_slots]
    mov     r10d, [rdi + rbx*4]
    cmp     r10d, [r9 + rbx*4]
    jne     .bfr_rebuild
    lea     r9, [rel g_pbt_cache_ks]
    mov     r10d, [rdx + rbx*4]
    cmp     r10d, [r9 + rbx*4]
    jne     .bfr_rebuild
    inc     ebx
    jmp     .bfr_cmp

.bfr_rebuild:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 16]
    mov     edx, [rsp + 24]
    mov     ecx, [rsp + 28]
    call    pbt_build_graph

    mov     ecx, [rsp + 24]
    mov     [rel g_pbt_cache_n], ecx
    mov     eax, [rsp + 28]
    mov     [rel g_pbt_cache_btot], eax
    mov     rdi, [rsp + 0]
    mov     rdx, [rsp + 16]
    xor     ebx, ebx
.bfr_csave:
    cmp     ebx, ecx
    jae     .bfr_cdone
    mov     eax, [rdi + rbx*4]
    lea     r9, [rel g_pbt_cache_slots]
    mov     [r9 + rbx*4], eax
    mov     eax, [rdx + rbx*4]
    lea     r9, [rel g_pbt_cache_ks]
    mov     [r9 + rbx*4], eax
    inc     ebx
    jmp     .bfr_csave
.bfr_cdone:
    mov     eax, [rel g_jspec_build_mode]
    mov     [rel g_pbt_cache_jspec], eax
    mov     eax, [rel g_pbt_want_t20]
    mov     [rel g_pbt_cache_t20], eax
    mov     eax, [rel g_pbt_tap_ar512]
    mov     [rel g_pbt_cache_tap512], eax
    mov     dword [rel g_pbt_cache_valid], 1

.bfr_cache_hit:
    ; Upload per-slot state_va records (pos, sub_k, cseq, cpar) on both GPUs via fast NVC3B5!
    ; Also copy B_tot tok_ids into CTRL_TOKS_OFF and patch QMD 0 call_seq + last QMD sem!
    xor     r13d, r13d
.bfr_rk_prep:
%ifndef ATTN_MULTISLOT_LEGACY
    mov     qword [rsp + 40], 0             ; max_end_wave[0..1]
    mov     qword [rsp + 48], 0             ; max_end_wave[2..3]
%endif
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    ; Copy B_tot token IDs to CTRL_TOKS_OFF
    cld
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, [rsp + 8]
    mov     ecx, [rsp + 28]
    rep     movsd

    ; Fill CTRL_PBT_STATES_OFF host buffer + build ONE NVC3B5 pushbuffer copying all slot states!
    mov     edi, r13d
    call    ace_ctx_ptr
    mov     rbp, rax
    mov     r14, [rbp + ACE_PB_VA]
    add     r14, PR4_ACE_PB_OFF
    push    r14                             ; save pb_start

    mov     r15, [r12 + G_CTRL_VA]
    add     r15, CTRL_PBT_STATES_OFF        ; host mirror ptr
    xor     ebx, ebx                        ; s_idx = 0..n_active-1
.bfr_st_lp:
    cmp     ebx, [rsp + 8 + 24]
    jae     .bfr_st_sub
    mov     rax, [rsp + 8 + 0]
    mov     r8d, [rax + rbx*4]              ; slot_id
    mov     rax, [rsp + 8 + 16]
    mov     r9d, [rax + rbx*4]              ; K_s

    lea     rcx, [rel g_pbt_slot_pos]
    mov     r10d, [rcx + r8*4]              ; pos_s
    lea     rcx, [rel g_pbt_slot_cseq]
    mov     r11d, [rcx + r8*4]              ; cseq_s
    lea     rcx, [rel g_pbt_slot_cpar]
    mov     edx, [rcx + r8*4]               ; cpar_s

    ; Fill 1 or 2 64B sub-chunk state records (chunked by <=8)
    xor     ecx, ecx                        ; sub_idx
    mov     rsi, r15                        ; slot host start
.bfr_sub_st:
    test    r9d, r9d
    jle     .bfr_sub_emit
    mov     eax, r9d
    cmp     eax, 8
    jbe     .bfr_sub_k_ok
    mov     eax, 8
.bfr_sub_k_ok:
    mov     dword [r15 + 0],  r10d          ; start_pos
    mov     dword [r15 + 4],  0
    mov     dword [r15 + 8],  0
    mov     dword [r15 + 12], 0
    mov     dword [r15 + 16], eax           ; B_sub (1..8)
    mov     dword [r15 + 20], r11d          ; call_seq (same per-step cseq across disjoint sub_idx sync banks!)
    mov     dword [r15 + 24], edx           ; conv_parity
    mov     dword [r15 + 28], 0
    mov     qword [r15 + 32], 0
    cmp     dword [rel g_jspec_build_mode], 0
    je      .bfr_sub_md_ok
    mov     edi, r8d
    shl     edi, 5
    push    rax
    lea     rax, [rel g_jspec_meta]
    mov     rax, [rax + rdi + 0]            ; lo32=prev_a, hi32=log_slot
    mov     [r15 + 32], rax
    pop     rax
.bfr_sub_md_ok:
    add     r10d, eax
%ifndef ATTN_MULTISLOT_LEGACY
    cmp     ecx, 4
    jae     .bfr_me_skip
    cmp     r10d, [rsp + 8 + 40 + rcx*4]
    jbe     .bfr_me_skip
    mov     [rsp + 8 + 40 + rcx*4], r10d    ; max_end_wave[sub_idx] = max(start_pos + B_sub)
.bfr_me_skip:
%endif
    xor     edx, 1
    sub     r9d, eax
    add     r15, 64
    inc     ecx
    jmp     .bfr_sub_st

.bfr_sub_emit:
    ; Emit 1D NVC3B5 DMA from host mirror (rsi) -> slot ST_SLOT_STATE_OFF (ecx * 64 B)
    push    rsi
    push    rcx
    mov     edi, r13d
    mov     esi, r8d
    call    pbt_slot_st_va
    lea     rdx, [rax + ST_SLOT_STATE_OFF]
    pop     rcx
    pop     rsi
    shl     ecx, 6
    mov     rdi, r14
    call    ace_pb_emit_dma_1d_bare
    mov     r14, rax

    inc     ebx
    jmp     .bfr_st_lp

.bfr_st_sub:
    sfence
    lea     r9, [rel g_pr4_ce_seq]
    inc     qword [r9 + r13*8]
    mov     r10, [r9 + r13*8]
    mov     rsi, [rbp + ACE_PB_VA]
    add     rsi, PR4_ACE_SEM_OFF
    mov     rdi, r14
    mov     rdx, r10
    call    ace_pb_emit_rel64_host
    pop     r14                             ; pb_start
    sub     rax, r14
    shr     rax, 2
    mov     edi, r13d
    mov     rsi, r14
    mov     edx, eax
    push    r10
    call    ace_submit
    pop     rsi
    mov     rdi, [rbp + ACE_PB_VA]
    add     rdi, PR4_ACE_SEM_OFF
    call    gpu_wait_u64
    test    rax, rax
    js      .bfr_err

    ; Patch QMD 0 call_seq & optional constant-cache flush + tail QMD sem payload
    lea     rcx, [rel g_pbt_first_qmd]
    mov     rbx, [rcx + r13*8]
    mov     eax, [rel g_call_seq]
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], eax
    cmp     dword [rel g_dec_inv_all], 0
    je      .bfr_no_inv
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
.bfr_no_inv:
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    lea     rcx, [rel g_pbt_last_qmd]
    mov     rbx, [rcx + r13*8]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax
%ifndef ATTN_MULTISLOT_LEGACY
    ; Dynamic 0-ULP Stage-1 FA grid_y trim: split_k=40 unchanged in cbuf0,
    ; grid_y = (max_end < 640) ? max(1, (max_end + 15) >> 4) : 40.
    ; Only writes BAR1 WC when active_sk[w] changes (0 writes on 15/16 decode steps).
    xor     ecx, ecx
.bfr_fagy_lp:
    mov     r8d, r13d
    shl     r8d, 2
    add     r8d, ecx                        ; rw = rank*4 + wave
    lea     r9,  [rel g_pbt_fa_qmd_cnt]
    mov     r10d, [r9 + r8*4]
    test    r10d, r10d
    jz      .bfr_fagy_nx
    mov     eax, [rsp + 40 + rcx*4]         ; max_end_wave[wave]
    mov     edx, 1
    test    eax, eax
    jz      .bfr_fagy_got
    mov     edx, PBT_ATTN_SPLIT_K
    cmp     eax, (PBT_ATTN_SPLIT_K * 16)
    jae     .bfr_fagy_got
    lea     edx, [rax + 15]
    shr     edx, 4
.bfr_fagy_got:
    lea     r9,  [rel g_pbt_fa_last_gy]
    cmp     edx, [r9 + r8*4]
    je      .bfr_fagy_nx
    mov     [r9 + r8*4], edx
    shl     r8, 4                           ; rw * 16
    lea     r9,  [rel g_pbt_fa_qmd_ptrs]
    xor     r11d, r11d
.bfr_fagy_wr:
    mov     rsi, [r9 + r8*8]
    mov     [rsi + 13*4], edx               ; QMD grid_y = active_sk
    inc     r8
    inc     r11d
    cmp     r11d, r10d
    jb      .bfr_fagy_wr
.bfr_fagy_nx:
    inc     ecx
    cmp     ecx, 4
    jb      .bfr_fagy_lp
%endif
    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, 2
    jl      .bfr_rk_prep

    mov     dword [rel g_dec_inv_all], 0
    inc     dword [rel g_call_seq]

    ; Advance per-slot pos, cseq, cpar
    mov     rdi, [rsp + 0]
    mov     rdx, [rsp + 16]
    mov     ecx, [rsp + 24]
    xor     ebx, ebx
.bfr_adv:
    cmp     ebx, ecx
    jae     .bfr_launch
    mov     r8d, [rdi + rbx*4]
    mov     r9d, [rdx + rbx*4]
    ; Always bump per-slot cseq by 1 (disjoint sub-chunk sync banks keep epochs monotonic!)
    lea     rax, [rel g_pbt_slot_cseq]
    inc     dword [rax + r8*4]
    ; Under joint speculative verify, defer pos advance until POST-verify commit (cpar stays 0!)
    cmp     dword [rel g_jspec_build_mode], 0
    jne     .bfr_adv_nx
    lea     rax, [rel g_pbt_slot_pos]
    add     [rax + r8*4], r9d
    ; Flip conv_parity by (ceil(K_s / 8) & 1)
    lea     r10d, [r9d + 7]
    shr     r10d, 3
    and     r10d, 1
    lea     rax, [rel g_pbt_slot_cpar]
    xor     [rax + r8*4], r10d
.bfr_adv_nx:
    inc     ebx
    jmp     .bfr_adv

.bfr_launch:
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_PB_PBT_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_PB_PBT_OFF
    mov     esi, 8
    call    gpu_submit_compute

    ; Wait both GPUs
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .bfr_err
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .bfr_err

    ; Reduce GPU 0 vs GPU 1 {f32 val, u32 tok_id} for ALL B_tot rows -> out_toks_u32!
    lfence
    cmp     dword [rel g_pbt_want_t20], 0
    jne     .bfr_red_t20
    mov     r8, [rel g_dev + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     r9, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r9, CTRL_OUT_OFF
    mov     rdi, [rsp + 32]
    mov     ecx, [rsp + 28]
    xor     ebx, ebx
.bfr_red:
    cmp     ebx, ecx
    jae     .bfr_ok
    movss   xmm0, [r8 + rbx*8]
    movss   xmm1, [r9 + rbx*8]
    mov     edx, [r8 + rbx*8 + 4]
    ucomiss xmm1, xmm0
    jbe     .bfr_g0
    mov     edx, [r9 + rbx*8 + 4]
.bfr_g0:
    mov     [rdi + rbx*4], edx
    inc     ebx
    jmp     .bfr_red

.bfr_red_t20:
    ; Host-side 20+20 Top-20 merge + canonical perm_lut remap (< 2.5 us for B_tot <= 16!)
    mov     r12, [rel g_dev + G_CTRL_VA]
    mov     r13, [rel g_dev + G_STRIDE + G_CTRL_VA]
    mov     r15d, [rsp + 28]                ; B_tot
    xor     ebx, ebx
.bfr_t20_lp:
    cmp     ebx, r15d
    jae     .bfr_t20_remap
    mov     r14d, ebx
    imul    r14d, 80                        ; row * 20 * 4 B
    lea     rdi, [r12 + CTRL_PBT_T20_VAL_OFF]
    add     rdi, r14
    lea     rsi, [r12 + CTRL_PBT_T20_ID_OFF]
    add     rsi, r14
    lea     rdx, [r13 + CTRL_PBT_T20_VAL_OFF]
    add     rdx, r14
    lea     rcx, [r13 + CTRL_PBT_T20_ID_OFF]
    add     rcx, r14
    lea     r8,  [rel g_pbt_merged_t20_val]
    add     r8,  r14
    lea     r9,  [rel g_pbt_merged_t20_id]
    add     r9,  r14
    call    jspec_merge_t20_pair
    inc     ebx
    jmp     .bfr_t20_lp
.bfr_t20_remap:
    lea     rdi, [rel g_pbt_merged_t20_id]
    mov     esi, r15d
    imul    esi, esi, 20
    xor     edx, edx
    cmp     dword [rel g_b8_perm_lut_ready], 0
    je      .bfr_t20_do_rm
    cmp     qword [rel st_gpu_perm_lut + GSLOT_VA], 0
    je      .bfr_t20_do_rm
    lea     rdx, [rel g_b8_perm_host_lut]
.bfr_t20_do_rm:
    call    jspec_remap_u32_lut
    mov     rdi, [rsp + 32]
    test    rdi, rdi
    jz      .bfr_ok
    lea     rsi, [rel g_pbt_merged_t20_id]
    xor     ebx, ebx
.bfr_t20_top0:
    cmp     ebx, r15d
    jae     .bfr_ok
    mov     eax, ebx
    imul    eax, 80
    mov     edx, [rsi + rax]
    mov     [rdi + rbx*4], edx
    inc     ebx
    jmp     .bfr_t20_top0

.bfr_ok:
    xor     eax, eax
    jmp     .bfr_ret
.bfr_err:
    mov     eax, -1
.bfr_ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_run_bench_batch() -> eax = 0 OK / <0 err
;   Live Gate S3 Benchmark on Dual-V100:
;     1. Reference B=1 trajectory (16 tokens) via baseline q38_forward_batch
;     2. Continuous batching B = 1, 2, 4, 8, 16 (16 steps each, verifying 16/16 BIT-EXACT!)
;     3. Sarathi chunked prefill + decode piggybacking (C=16 + B=8, B_tot=24, BN32)
;     4. TETRIS uneven verify (K={4,3,2,1}, B_tot=10, BN16)
;     5. ReplaySSM exact rollback (K=8 spec verify -> acc=3, rej=5 -> k_delta128_flush_tail)
; ----------------------------------------------------------------------------
q38_run_bench_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64                         ; [0]=t0, [8]=ref_next, [16]=bs_idx

    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    je      .rbb_go
    lea     rdi, [rel m_pbt_need_dia]
    call    sys_write_str
    mov     eax, -1
    jmp     .rbb_ret

.rbb_go:
    lea     rdi, [rel m_pbt_hdr]
    call    sys_write_str

    ; 1. Build 16-token real prompt ("The capital of France is") -> reference B=1 rollout (16 tokens)
    call    q38_engine_reset
    lea     rdi, [rel g_pbt_bench_toks]
    mov     dword [rdi + 0],  760           ; "The"
    mov     dword [rdi + 4],  6722          ; " capital"
    mov     dword [rdi + 8],  315           ; " of"
    mov     dword [rdi + 12], 9625          ; " France"
    mov     dword [rdi + 16], 374           ; " is"
    mov     dword [rdi + 20], 220           ; " "
    mov     dword [rdi + 24], 15            ; "0"
    mov     dword [rdi + 28], 13            ; "."
    mov     esi, 8
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .rbb_fail
    mov     [rsp + 8], eax                  ; first next_tok after 8-tok prefix!

    lea     r12, [rel g_pbt_ref_toks]
    mov     [r12 + 0], eax
    mov     r13d, 1                         ; step = 1..16 (17 ref tokens -> genuinely verify ALL 16 batch steps!)
    mov     r14d, 8                         ; pos = 8..23
.rbb_ref_lp:
    cmp     r13d, 17
    jae     .rbb_ref_dn
    lea     rdi, [r12 + r13*4 - 4]
    mov     esi, 1
    mov     edx, r14d
    call    q38_forward_batch
    test    eax, eax
    js      .rbb_fail
    mov     [r12 + r13*4], eax
    inc     r13d
    inc     r14d
    jmp     .rbb_ref_lp
.rbb_ref_dn:

    ; 2. Sweep B in {1, 2, 4, 8, 16} (16 decode steps each after cloning 8-tok prefix to all B slots!)
    mov     dword [rsp + 16], 1             ; B = 1, 2, 4, 8, 16
.rbb_bs_lp:
    mov     r15d, [rsp + 16]                ; B
    cmp     r15d, [rel g_batch_max]
    ja      .rbb_sarathi

    ; Prefill 8-tok prefix on Slot 0 cleanly (reload prompt tokens every B since decode overwrites g_pbt_bench_toks!)
    call    q38_engine_reset
    mov     dword [rel g_pbt_slot_pos], 0
    mov     dword [rel g_pbt_slot_cseq], 0
    mov     dword [rel g_pbt_slot_cpar], 0
    lea     rdi, [rel g_pbt_bench_toks]
    mov     dword [rdi + 0],  760
    mov     dword [rdi + 4],  6722
    mov     dword [rdi + 8],  315
    mov     dword [rdi + 12], 9625
    mov     dword [rdi + 16], 374
    mov     dword [rdi + 20], 220
    mov     dword [rdi + 24], 15
    mov     dword [rdi + 28], 13
    mov     esi, 8
    xor     edx, edx
    call    q38_forward_batch
    mov     dword [rel g_pbt_slot_pos], 8
    mov     eax, [rel g_conv_parity]
    mov     [rel g_pbt_slot_cpar], eax
    ; Zero slot 0 private sync_va once before batched rollout (g_pbt_slot_cseq[0] = 0)
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, 8192
    rep     stosq
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_ST_VA]
    add     rdi, ST_SLOT_SYNC_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 65536
    call    gpu_dma_copy
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_ST_VA]
    add     rdi, ST_SLOT_SYNC_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 65536
    call    gpu_dma_copy

    ; Clone slot 0 -> slots 1..B-1 via fast HBM2 D2D (< 0.25 ms each!)
    mov     ebx, 1
.rbb_cl_lp:
    cmp     ebx, r15d
    jae     .rbb_cl_dn
    xor     edi, edi
    mov     esi, ebx
    call    q38_batch_clone_slot_gpu
    inc     ebx
    jmp     .rbb_cl_lp
.rbb_cl_dn:
    ; Setup slots[0..B-1]=0..B-1, ks[0..B-1]=1, toks[0..B-1]=ref_toks[0]
    xor     ebx, ebx
    mov     ebp, [rsp + 8]                  ; ref_toks[0]
.rbb_prep:
    cmp     ebx, r15d
    jae     .rbb_run
    lea     rax, [rel g_pbt_bench_slots]
    mov     [rax + rbx*4], ebx
    lea     rax, [rel g_pbt_bench_ks]
    mov     dword [rax + rbx*4], 1
    lea     rax, [rel g_pbt_bench_toks]
    mov     [rax + rbx*4], ebp
    inc     ebx
    jmp     .rbb_prep

.rbb_run:
    ; Step 0 warmup (compiles cached BN16 graph for this B!) + check step 0 parity
    lea     rdi, [rel g_pbt_bench_slots]
    lea     rsi, [rel g_pbt_bench_toks]
    lea     rdx, [rel g_pbt_bench_ks]
    mov     ecx, r15d
    lea     r8,  [rel g_pbt_bench_out]
    call    q38_batch_forward_ragged
    test    eax, eax
    js      .rbb_fail

    ; Verify ALL B slots on step 0 against ref_toks[1] (genuine full-batch check!)
    xor     r13d, r13d                      ; parity match count (out of 16 real checked steps!)
    mov     ebp, [rel g_pbt_ref_toks + 4]
    lea     r8, [rel g_pbt_bench_out]
    xor     ebx, ebx
    mov     ecx, 1
.rbb_s0_chk:
    cmp     ebx, r15d
    jae     .rbb_s0_dn
    cmp     [r8 + rbx*4], ebp
    je      .rbb_s0_ok
    xor     ecx, ecx
.rbb_s0_ok:
    inc     ebx
    jmp     .rbb_s0_chk
.rbb_s0_dn:
    add     r13d, ecx
    ; Feed step 0 output to all B slots
    lea     r8, [rel g_pbt_bench_out]
    lea     r9, [rel g_pbt_bench_toks]
    xor     ebx, ebx
.rbb_f0:
    cmp     ebx, r15d
    jae     .rbb_timed
    mov     eax, [r8 + rbx*4]
    mov     [r9 + rbx*4], eax
    inc     ebx
    jmp     .rbb_f0

.rbb_timed:
    ; Time 15 steady-state steps (steps 1..15, cached graph -> <3 us host!)
    call    sys_clock_ns
    mov     [rsp + 0], rax
    mov     r14d, 1                         ; step 1..15
.rbb_st_lp:
    cmp     r14d, 16
    jae     .rbb_st_dn
    lea     rdi, [rel g_pbt_bench_slots]
    lea     rsi, [rel g_pbt_bench_toks]
    lea     rdx, [rel g_pbt_bench_ks]
    mov     ecx, r15d
    lea     r8,  [rel g_pbt_bench_out]
    call    q38_batch_forward_ragged
    test    eax, eax
    js      .rbb_fail
    ; Verify ALL B slots match ref_toks[step+1] for ALL 15 timed steps (steps 1..15 -> ref_toks[2..16])!
    lea     r8, [rel g_pbt_ref_toks]
    mov     ebp, [r8 + r14*4 + 4]
    lea     r8, [rel g_pbt_bench_out]
    xor     ebx, ebx
    mov     ecx, 1
.rbb_chk_all:
    cmp     ebx, r15d
    jae     .rbb_chk_dn
    cmp     [r8 + rbx*4], ebp
    je      .rbb_chk_ok
    xor     ecx, ecx
.rbb_chk_ok:
    inc     ebx
    jmp     .rbb_chk_all
.rbb_chk_dn:
    add     r13d, ecx
.rbb_st_adv:
    lea     r8, [rel g_pbt_bench_out]
    lea     r9, [rel g_pbt_bench_toks]
    xor     ebx, ebx
.rbb_cp_out:
    cmp     ebx, r15d
    jae     .rbb_st_nx
    mov     eax, [r8 + rbx*4]
    mov     [r9 + rbx*4], eax
    inc     ebx
    jmp     .rbb_cp_out
.rbb_st_nx:
    inc     r14d
    jmp     .rbb_st_lp

.rbb_st_dn:
    call    sys_clock_ns
    sub     rax, [rsp + 0]
.rbb_pr_row:
    ; Print row: B=N (tile=BN16): XX.XX ms/step -> XXX.XX tok/s agg (parity_vs_B1=16/16 BIT-EXACT)
    push    rax
    lea     rdi, [rel m_pbt_row1]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [rel m_pbt_row2]
    call    sys_write_str
    mov     edi, 16
    call    sys_print_u64
    lea     rdi, [rel m_pbt_row3]
    call    sys_write_str
    pop     rax
    push    rax
    cvtsi2sd xmm0, rax
    mov     ecx, 15
    cvtsi2sd xmm1, ecx
    divsd   xmm0, xmm1                      ; ns/step
    divsd   xmm0, [rel pr4_d_1e6]           ; ms/step
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pbt_row4]
    call    sys_write_str
    pop     rax
    ; agg tok/s = (15 * B) * 1e9 / total_ns
    mov     ecx, r15d
    imul    ecx, 15
    cvtsi2sd xmm0, ecx
    mulsd   xmm0, [rel pr4_d_1e9]
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pbt_row5]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel m_pbt_row6]
    call    sys_write_str

    shl     dword [rsp + 16], 1
    jmp     .rbb_bs_lp

    ; 3. Sarathi Chunked Prefill + Decode Piggybacking (C_prefill=16 on slot 8 + B_decode=8 on slots 0..7 -> B_tot=24, BN32!)
.rbb_sarathi:
    cmp     dword [rel g_batch_max], 9
    jb      .rbb_done_all
    ; Reset slot 0 (prefill 8 toks), clone to slots 1..7; reset slot 8 for 16-tok chunked prefill
    call    q38_engine_reset
    mov     dword [rel g_pbt_slot_pos], 0
    mov     dword [rel g_pbt_slot_cseq], 0
    mov     dword [rel g_pbt_slot_cpar], 0
    lea     rdi, [rel g_pbt_bench_toks]
    mov     dword [rdi + 0],  760
    mov     dword [rdi + 4],  6722
    mov     dword [rdi + 8],  315
    mov     dword [rdi + 12], 9625
    mov     dword [rdi + 16], 374
    mov     dword [rdi + 20], 220
    mov     dword [rdi + 24], 15
    mov     dword [rdi + 28], 13
    mov     esi, 8
    xor     edx, edx
    call    q38_forward_batch
    mov     dword [rel g_pbt_slot_pos], 8
    mov     eax, [rel g_conv_parity]
    mov     [rel g_pbt_slot_cpar], eax
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, 8192
    rep     stosq
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_ST_VA]
    add     rdi, ST_SLOT_SYNC_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 65536
    call    gpu_dma_copy
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_ST_VA]
    add     rdi, ST_SLOT_SYNC_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 65536
    call    gpu_dma_copy
    mov     ebx, 1
.rbb_sar_cl:
    cmp     ebx, 8
    jae     .rbb_sar_s8
    xor     edi, edi
    mov     esi, ebx
    call    q38_batch_clone_slot_gpu
    inc     ebx
    jmp     .rbb_sar_cl
.rbb_sar_s8:
    mov     edi, 8
    call    q38_batch_reset_slot

    ; Build ragged plan: slots={8, 0,1,2,3,4,5,6,7}, ks={16, 1,1,1,1,1,1,1,1} -> B_tot=24 (BN32!)
    mov     dword [rel g_pbt_bench_slots + 0], 8
    mov     dword [rel g_pbt_bench_ks + 0], 16
    lea     r8, [rel g_pbt_bench_toks]
    xor     ebx, ebx
.rbb_sar_tok16:
    cmp     ebx, 16
    jae     .rbb_sar_dec
    lea     eax, [ebx + 760]
    mov     [r8 + rbx*4], eax
    inc     ebx
    jmp     .rbb_sar_tok16
.rbb_sar_dec:
    mov     ebp, [rsp + 8]                  ; ref_toks[0]
    lea     r8,  [rel g_pbt_bench_slots]
    lea     r9,  [rel g_pbt_bench_ks]
    lea     r10, [rel g_pbt_bench_toks]
    xor     ebx, ebx
.rbb_sar_d_lp:
    cmp     ebx, 8
    jae     .rbb_sar_run
    mov     [r8 + rbx*4 + 4], ebx
    mov     dword [r9 + rbx*4 + 4], 1
    mov     [r10 + 64 + rbx*4], ebp
    inc     ebx
    jmp     .rbb_sar_d_lp
.rbb_sar_run:
    call    sys_clock_ns
    mov     [rsp + 0], rax
    lea     rdi, [rel g_pbt_bench_slots]
    lea     rsi, [rel g_pbt_bench_toks]
    lea     rdx, [rel g_pbt_bench_ks]
    mov     ecx, 9
    lea     r8,  [rel g_pbt_bench_out]
    call    q38_batch_forward_ragged
    test    eax, eax
    js      .rbb_fail
    call    sys_clock_ns
    sub     rax, [rsp + 0]
    push    rax

    ; Count how many of the 8 piggybacked decode slots match ref_toks[1] bit-exact!
    mov     ebp, [rel g_pbt_ref_toks + 4]
    lea     r8, [rel g_pbt_bench_out]
    xor     r13d, r13d
    xor     ebx, ebx
.rbb_sar_chk:
    cmp     ebx, 8
    jae     .rbb_sar_pf_chk
    cmp     [r8 + 64 + rbx*4], ebp
    jne     .rbb_sar_nx
    inc     r13d
.rbb_sar_nx:
    inc     ebx
    jmp     .rbb_sar_chk
.rbb_sar_pf_chk:
    ; Also verify the 16-token Sarathi chunked prefill output token (slot 8 tail = out[15]) vs baseline q38_forward_batch!
    mov     r14d, [rel g_pbt_bench_out + 15*4]
    sub     rsp, 8                          ; keep 16B stack alignment (1 push above)
    call    q38_engine_reset
    lea     rdi, [rel g_pbt_bench_toks]
    mov     esi, 16
    xor     edx, edx
    call    q38_forward_batch
    add     rsp, 8
    xor     r15d, r15d
    cmp     eax, r14d
    sete    r15b
.rbb_sar_pr:
    lea     rdi, [rel m_pbt_sar1]
    call    sys_write_str
    pop     rax
    push    rax
    cvtsi2sd xmm0, rax
    divsd   xmm0, [rel pr4_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pbt_sar2]
    call    sys_write_str
    pop     rax
    mov     ecx, 24
    cvtsi2sd xmm0, ecx
    mulsd   xmm0, [rel pr4_d_1e9]
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pbt_sar3]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel m_pbt_sar4]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [rel m_pbt_sar5]
    call    sys_write_str

    ; 4. TETRIS uneven verify (K={4,3,2,1} across slots 0..3 -> B_tot=10, BN16!)
    ;    Reset slot 0 to exact 8-tok prefix & clone to slots 1..3 so we verify REAL 4/4 bit-exact parity!
    call    q38_engine_reset
    mov     dword [rel g_pbt_slot_pos], 0
    mov     dword [rel g_pbt_slot_cseq], 0
    mov     dword [rel g_pbt_slot_cpar], 0
    lea     rdi, [rel g_pbt_bench_toks]
    mov     dword [rdi + 0],  760
    mov     dword [rdi + 4],  6722
    mov     dword [rdi + 8],  315
    mov     dword [rdi + 12], 9625
    mov     dword [rdi + 16], 374
    mov     dword [rdi + 20], 220
    mov     dword [rdi + 24], 15
    mov     dword [rdi + 28], 13
    mov     esi, 8
    xor     edx, edx
    call    q38_forward_batch
    mov     dword [rel g_pbt_slot_pos], 8
    mov     eax, [rel g_conv_parity]
    mov     [rel g_pbt_slot_cpar], eax
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, 8192
    rep     stosq
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_ST_VA]
    add     rdi, ST_SLOT_SYNC_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 65536
    call    gpu_dma_copy
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_ST_VA]
    add     rdi, ST_SLOT_SYNC_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 65536
    call    gpu_dma_copy
    mov     ebx, 1
.rbb_tet_cl:
    cmp     ebx, 4
    jae     .rbb_tet_go
    xor     edi, edi
    mov     esi, ebx
    call    q38_batch_clone_slot_gpu
    inc     ebx
    jmp     .rbb_tet_cl
.rbb_tet_go:
    mov     dword [rel g_pbt_bench_slots + 0], 0
    mov     dword [rel g_pbt_bench_slots + 4], 1
    mov     dword [rel g_pbt_bench_slots + 8], 2
    mov     dword [rel g_pbt_bench_slots + 12], 3
    mov     dword [rel g_pbt_bench_ks + 0], 4
    mov     dword [rel g_pbt_bench_ks + 4], 3
    mov     dword [rel g_pbt_bench_ks + 8], 2
    mov     dword [rel g_pbt_bench_ks + 12], 1
    ; Pack ref_toks[0..3], ref_toks[0..2], ref_toks[0..1], ref_toks[0] into g_pbt_bench_toks[0..9]!
    lea     r8, [rel g_pbt_ref_toks]
    lea     r9, [rel g_pbt_bench_toks]
    mov     eax, [r8 + 0]
    mov     [r9 + 0], eax
    mov     [r9 + 16], eax
    mov     [r9 + 28], eax
    mov     [r9 + 36], eax
    mov     eax, [r8 + 4]
    mov     [r9 + 4], eax
    mov     [r9 + 20], eax
    mov     [r9 + 32], eax
    mov     eax, [r8 + 8]
    mov     [r9 + 8], eax
    mov     [r9 + 24], eax
    mov     eax, [r8 + 12]
    mov     [r9 + 12], eax

    call    sys_clock_ns
    mov     [rsp + 0], rax
    lea     rdi, [rel g_pbt_bench_slots]
    lea     rsi, [rel g_pbt_bench_toks]
    lea     rdx, [rel g_pbt_bench_ks]
    mov     ecx, 4
    lea     r8,  [rel g_pbt_bench_out]
    call    q38_batch_forward_ragged
    test    eax, eax
    js      .rbb_fail
    call    sys_clock_ns
    sub     rax, [rsp + 0]
    push    rax
    ; Dynamically verify ALL 4 uneven slot endpoints against ref_toks!
    xor     r13d, r13d
    lea     r8, [rel g_pbt_ref_toks]
    lea     r9, [rel g_pbt_bench_out]
    mov     eax, [r9 + 3*4]                 ; slot 0 tail (after 4 toks) == ref_toks[4]
    cmp     eax, [r8 + 4*4]
    jne     .rbb_t1
    inc     r13d
.rbb_t1:
    mov     eax, [r9 + 6*4]                 ; slot 1 tail (after 3 toks) == ref_toks[3]
    cmp     eax, [r8 + 3*4]
    jne     .rbb_t2
    inc     r13d
.rbb_t2:
    mov     eax, [r9 + 8*4]                 ; slot 2 tail (after 2 toks) == ref_toks[2]
    cmp     eax, [r8 + 2*4]
    jne     .rbb_t3
    inc     r13d
.rbb_t3:
    mov     eax, [r9 + 9*4]                 ; slot 3 tail (after 1 tok)  == ref_toks[1]
    cmp     eax, [r8 + 1*4]
    jne     .rbb_tpr
    inc     r13d
.rbb_tpr:
    lea     rdi, [rel m_pbt_tet1]
    call    sys_write_str
    pop     rax
    cvtsi2sd xmm0, rax
    divsd   xmm0, [rel pr4_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pbt_tet2]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel m_pbt_tet3]
    call    sys_write_str

    ; 5. ReplaySSM Rollback Parity Test (if DFlash2 Mech-D graph is enabled, verify exact rollback!)
    cmp     dword [rel df2_enabled], 0
    je      .rbb_done_all
    ; Test ReplaySSM: reset -> prefill 8 toks -> DFlash2 K=8 spec verify -> accept 3, reject 5 -> flush_tail!
    call    q38_engine_reset
    lea     rdi, [rel g_pbt_bench_toks]
    mov     dword [rdi + 0],  760
    mov     dword [rdi + 4],  6722
    mov     dword [rdi + 8],  315
    mov     dword [rdi + 12], 9625
    mov     dword [rdi + 16], 374
    mov     dword [rdi + 20], 220
    mov     dword [rdi + 24], 15
    mov     dword [rdi + 28], 13
    mov     esi, 8
    xor     edx, edx
    call    q38_forward_batch
    mov     r12d, eax                       ; anchor = ref_toks[0]
    xor     edi, edi
    mov     esi, 8
    xor     edx, edx
    call    q38_df2_ingest_tap_slice
    ; Exact ABI: q38_df2_begin_decode(edi = pos, esi = anchor_tok)
    mov     edi, 8
    mov     esi, r12d
    call    q38_df2_begin_decode
    mov     edi, 8
    mov     esi, 8
    lea     rdx, [rel g_pbt_bench_out]      ; verify_ids[0..7]
    lea     rcx, [rel g_pbt_bench_toks + 64] ; target_toks[0..7]
    call    q38_df2_step
    ; Commit ONLY a=3 tokens (forcing rollback of 5 rejected tokens!) via ReplaySSM q38_df2_flush!
    mov     edi, 3
    mov     esi, 8
    mov     edx, [rel g_pbt_bench_toks + 64 + 8] ; target_toks[2]
    call    q38_df2_commit_meta
    call    sys_clock_ns
    mov     [rsp + 0], rax
    call    q38_df2_flush
    call    sys_clock_ns
    sub     rax, [rsp + 0]
    push    rax
    ; Advance 1 token (target_toks[2]) at pos=11 after ReplaySSM rollback!
    lea     rdi, [rel g_pbt_bench_toks + 64 + 8]
    mov     esi, 1
    mov     edx, 11
    call    q38_forward_batch
    mov     r15d, eax

    ; Ground truth: reset -> prefill 8 toks -> commit verify_ids[0..2] + target_toks[2] sequentially!
    call    q38_engine_reset
    lea     rdi, [rel g_pbt_bench_toks]
    mov     esi, 8
    xor     edx, edx
    call    q38_forward_batch
    lea     rdi, [rel g_pbt_bench_out]
    mov     esi, 3
    mov     edx, 8
    call    q38_forward_batch
    lea     rdi, [rel g_pbt_bench_toks + 64 + 8]
    mov     esi, 1
    mov     edx, 11
    call    q38_forward_batch
    mov     r14d, eax                       ; exact ground truth at pos=12!

    lea     rdi, [rel m_pbt_rpl1]
    call    sys_write_str
    pop     rax
    cvtsi2sd xmm0, rax
    divsd   xmm0, [rel pr4_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pbt_rpl2]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [rel m_pbt_rpl3]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_u64
    lea     rdi, [rel m_pbt_rpl4]
    call    sys_write_str
    xor     edi, edi
    cmp     r15d, r14d
    sete    dil
    call    sys_print_u64
    lea     rdi, [rel m_pbt_rpl5]
    call    sys_write_str

.rbb_done_all:
    xor     eax, eax
    jmp     .rbb_ret
.rbb_fail:
    mov     rax, -1
.rbb_ret:
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 5. 72-Thread AVX2 HGCA-Exact Persistent Worker Pool + Live GPU Parity Bench
; ============================================================================

; HgcaMtJob struct (96 bytes):
;   +0  u64 q_ptr        [12, 256] f32 (12 Q-heads = 2 KV heads x 6 GQA!)
;   +8  u64 k_q8_ptr     [L, 2, 256] s8 (stride=512 B/tok)
;   +16 u64 k_sc_ptr     [L, 2, 4]   f32 (stride=32 B/tok)
;   +24 u64 v_q8_ptr     [L, 2, 256] s8 (stride=512 B/tok)
;   +32 u64 v_sc_ptr     [L, 2, 4]   f32 (stride=32 B/tok)
;   +40 u64 o_out_ptr    [12, 256] f32
;   +48 u32 L            total KV tokens
;   +52 u32 n_threads    active threads to use for this job (1..g_hgca_n_threads)
;   +56 u32 kv_q8_stride byte stride between tokens (default 512)
;   +60 u32 kv_sc_stride byte stride between tokens (default 32)
%define HJOB_Q          0
%define HJOB_KQ8        8
%define HJOB_KSC        16
%define HJOB_VQ8        24
%define HJOB_VSC        32
%define HJOB_O          40
%define HJOB_L          48
%define HJOB_NT         52
%define HJOB_Q8_STR     56
%define HJOB_SC_STR     60
%define HJOB_SIZE       64

; Per-worker partial layout inside g_hgca_part_buf (16384 B per worker):
;   +0x0000: float O_part[12][256] = 12288 B
;   +0x3000: float m_part[12]      = 48 B
;   +0x3040: float l_part[12]      = 48 B
%define HPART_STRIDE    16384
%define HPART_M_OFF     0x3000
%define HPART_L_OFF     0x3040

q38_hgca_init_pool:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 8

    cmp     dword [rel g_hgca_pool_inited], 0
    jne     .hip_ok

    ; Auto-detect online CPU count via SYS_sched_getaffinity(0, 128, &mask)
    xor     edi, edi
    mov     esi, 128
    lea     rdx, [rel g_hgca_cpu_mask]
    mov     eax, SYS_sched_getaffinity
    syscall
    xor     ecx, ecx                        ; popcount
    test    rax, rax
    jle     .hip_def_t
    lea     r8, [rel g_hgca_cpu_mask]
    xor     ebx, ebx
.hip_cnt_q:
    cmp     ebx, 16
    jae     .hip_cnt_dn
    mov     rax, [r8 + rbx*8]
.hip_pop:
    test    rax, rax
    jz      .hip_cnt_nx
    lea     rdx, [rax - 1]
    and     rax, rdx
    inc     ecx
    jmp     .hip_pop
.hip_cnt_nx:
    inc     ebx
    jmp     .hip_cnt_q
.hip_def_t:
    mov     ecx, 1
.hip_cnt_dn:
    mov     eax, [rel g_hgca_threads]
    test    eax, eax
    jz      .hip_use_det
    cmp     eax, ecx
    cmova   eax, ecx
    mov     ecx, eax
.hip_use_det:
    cmp     ecx, HGCA_MAX_WORKERS
    jbe     .hip_cap_ok
    mov     ecx, HGCA_MAX_WORKERS
.hip_cap_ok:
    test    ecx, ecx
    jnz     .hip_nz
    mov     ecx, 1
.hip_nz:
    mov     [rel g_hgca_n_threads], ecx
    mov     r12d, ecx

    ; Allocate partial LSE buffer (72 * 16 KiB = 1.125 MiB)
    mov     rdi, (HGCA_MAX_WORKERS * HPART_STRIDE)
    call    sys_mmap_anon
    test    rax, rax
    js      .hip_fail
    mov     [rel g_hgca_part_buf], rax

    mov     dword [rel g_hgca_futex_gen], 0
    mov     dword [rel g_hgca_shutdown], 0
    mov     dword [rel g_hgca_pending], 0
    mov     dword [rel g_hgca_alive], 0

    ; Spawn (n_threads - 1) persistent workers via raw SYS_clone!
    mov     r13d, 1                         ; tid = 1 .. n_threads - 1
.hip_sp_lp:
    cmp     r13d, r12d
    jae     .hip_sp_dn
    mov     rdi, HGCA_WORKER_STACK_SZ
    call    sys_mmap_anon
    test    rax, rax
    js      .hip_fail
    lea     rcx, [rel g_hgca_stacks]
    mov     [rcx + r13*8], rax
    ; Prepare child stack top (16B-aligned) with worker tid at [child_rsp]
    lea     rsi, [rax + HGCA_WORKER_STACK_SZ - 16]
    mov     [rsi], r13                      ; worker tid for child!
    lock inc dword [rel g_hgca_alive]

    mov     edi, CLONE_THREAD_FLAGS
    ; rsi = child stack
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall
    test    rax, rax
    jz      hgca_worker_entry               ; child thread jumps directly to worker loop!
    js      .hip_fail
    inc     r13d
    jmp     .hip_sp_lp
.hip_sp_dn:
    mov     dword [rel g_hgca_pool_inited], 1
    lea     rdi, [rel m_hgca_init1]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel m_hgca_init2]
    call    sys_write_str
.hip_ok:
    xor     eax, eax
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbx
    ret
.hip_fail:
    mov     rax, -1
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbx
    ret

q38_hgca_destroy_pool:
    cmp     dword [rel g_hgca_pool_inited], 0
    je      .hdp_ret
    mov     dword [rel g_hgca_shutdown], 1
    lock inc dword [rel g_hgca_futex_gen]
    lea     rdi, [rel g_hgca_futex_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, 0x7fffffff
    mov     eax, SYS_futex
    syscall
.hdp_wait:
    cmp     dword [rel g_hgca_alive], 0
    je      .hdp_free
    pause
    jmp     .hdp_wait
.hdp_free:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, [rel g_hgca_n_threads]
    mov     ebx, 1
.hdp_unmap_st:
    cmp     ebx, r12d
    jae     .hdp_unmap_pb
    lea     rcx, [rel g_hgca_stacks]
    mov     rdi, [rcx + rbx*8]
    test    rdi, rdi
    jz      .hdp_unmap_nx
    mov     qword [rcx + rbx*8], 0
    mov     rsi, HGCA_WORKER_STACK_SZ
    call    sys_munmap
.hdp_unmap_nx:
    inc     ebx
    jmp     .hdp_unmap_st
.hdp_unmap_pb:
    mov     rdi, [rel g_hgca_part_buf]
    test    rdi, rdi
    jz      .hdp_done_free
    mov     qword [rel g_hgca_part_buf], 0
    mov     rsi, (HGCA_MAX_WORKERS * HPART_STRIDE)
    call    sys_munmap
.hdp_done_free:
    mov     dword [rel g_hgca_pool_inited], 0
    add     rsp, 8
    pop     r12
    pop     rbx
.hdp_ret:
    ret

; Child thread entry (zero-libc, no return; exits via SYS_exit)
hgca_worker_entry:
    pop     r12                             ; r12d = worker tid (1..71)
    sub     rsp, 8                          ; restore 16B stack alignment before System V calls!
    xor     r13d, r13d                      ; last_seen_gen = 0
.hwe_lp:
    mov     eax, [rel g_hgca_futex_gen]
    cmp     eax, r13d
    jne     .hwe_wake
    cmp     dword [rel g_hgca_shutdown], 0
    jne     .hwe_exit
    lea     rdi, [rel g_hgca_futex_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    mov     eax, SYS_futex
    syscall
    jmp     .hwe_lp
.hwe_wake:
    mov     r13d, eax
    cmp     dword [rel g_hgca_shutdown], 0
    jne     .hwe_exit
    mov     rdi, [rel g_hgca_job_ptr]
    mov     esi, r12d
    call    hgca_exec_shard
    lock dec dword [rel g_hgca_pending]
    jmp     .hwe_lp
.hwe_exit:
    lock dec dword [rel g_hgca_alive]
    xor     edi, edi
    mov     eax, SYS_exit
    syscall

; Internal: hgca_exec_shard(rdi = HgcaMtJob*, esi = tid)
;   Processes KV token shard [t0 .. t1) for ALL 12 Q-heads (2 KV heads x B=6 GQA!) via hgca_attn_q8_0_64_avx2!
hgca_exec_shard:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, (HGCA_P_SIZE + 24)         ; 120 B (aligned!)

    mov     rbx, rdi                        ; job
    mov     r12d, esi                       ; tid
    mov     r13d, [rbx + HJOB_NT]
    cmp     r12d, r13d
    jae     .hes_ret                        ; inactive worker for this job

    ; Compute shard [t0, t1) = [tid*L/nt, (tid+1)*L/nt) using strict zero-extended u32 HJOB_L!
    mov     ecx, [rbx + HJOB_L]
    mov     rax, rcx
    imul    rax, r12
    xor     edx, edx
    div     r13
    mov     r14d, eax                       ; t0
    lea     eax, [r12d + 1]
    imul    rax, rcx
    xor     edx, edx
    div     r13
    mov     r15d, eax
    sub     r15d, r14d                      ; shard_L = t1 - t0

    ; Destination partial buffer for worker tid
    mov     rbp, r12
    imul    rbp, HPART_STRIDE
    add     rbp, [rel g_hgca_part_buf]

    ; Zero m=-inf, l=0 if shard_L == 0
    test    r15d, r15d
    jnz     .hes_run
    xor     ecx, ecx
    mov     eax, 0xff800000
.hes_z:
    cmp     ecx, 12
    jae     .hes_ret
    mov     [rbp + HPART_M_OFF + rcx*4], eax
    mov     dword [rbp + HPART_L_OFF + rcx*4], 0
    inc     ecx
    jmp     .hes_z

.hes_run:
    ; Run kh = 0 (Q heads 0..5, B=6) and kh = 1 (Q heads 6..11, B=6) via hgca_attn_q8_0_64_avx2!
    xor     ecx, ecx                        ; kh = 0, 1
.hes_kh:
    cmp     ecx, 2
    jae     .hes_ret
    push    rcx

    ; Q_ptr = job.q_ptr + kh * 6 * 1024
    mov     rax, rcx
    imul    rax, (6 * 1024)
    add     rax, [rbx + HJOB_Q]
    mov     [rsp + 8 + HGCA_P_Q_PTR], rax

    ; K_q8 / V_q8 = base + t0 * q8_str + kh * 256
    mov     edx, [rbx + HJOB_Q8_STR]
    mov     rax, r14
    imul    rax, rdx
    mov     r8, rcx
    shl     r8, 8
    add     rax, r8
    mov     r9, [rbx + HJOB_KQ8]
    add     r9, rax
    mov     [rsp + 8 + HGCA_P_K_Q8_PTR], r9
    mov     r9, [rbx + HJOB_VQ8]
    add     r9, rax
    mov     [rsp + 8 + HGCA_P_V_Q8_PTR], r9

    ; K_sc / V_sc = base + t0 * sc_str + kh * 16
    mov     edx, [rbx + HJOB_SC_STR]
    mov     rax, r14
    imul    rax, rdx
    mov     r8, rcx
    shl     r8, 4
    add     rax, r8
    mov     r9, [rbx + HJOB_KSC]
    add     r9, rax
    mov     [rsp + 8 + HGCA_P_K_SC_PTR], r9
    mov     r9, [rbx + HJOB_VSC]
    add     r9, rax
    mov     [rsp + 8 + HGCA_P_V_SC_PTR], r9

    ; O_out, m_out, l_out for kh (6 rows)
    mov     rax, rcx
    imul    rax, (6 * 1024)
    add     rax, rbp
    mov     [rsp + 8 + HGCA_P_O_OUT_PTR], rax
    mov     rax, rcx
    imul    rax, 24                         ; 6 * 4 B
    lea     r8, [rbp + HPART_M_OFF + rax]
    mov     [rsp + 8 + HGCA_P_M_OUT_PTR], r8
    lea     r8, [rbp + HPART_L_OFF + rax]
    mov     [rsp + 8 + HGCA_P_L_OUT_PTR], r8

    mov     dword [rsp + 8 + HGCA_P_B], 6
    mov     [rsp + 8 + HGCA_P_L], r15d
    mov     dword [rsp + 8 + HGCA_P_Q_STRIDE], 1024
    mov     dword [rsp + 8 + HGCA_P_O_STRIDE], 1024
    mov     eax, [rbx + HJOB_Q8_STR]
    mov     [rsp + 8 + HGCA_P_KV_Q8_STRIDE], eax
    mov     eax, [rbx + HJOB_SC_STR]
    mov     [rsp + 8 + HGCA_P_KV_SC_STRIDE], eax
    mov     eax, [rel pr4_f_00625]
    mov     [rsp + 8 + HGCA_P_ATTN_SCALE], eax
    mov     dword [rsp + 8 + HGCA_P_FLAGS], 0

    lea     rdi, [rsp + 8]
    call    hgca_attn_q8_0_64_avx2

    pop     rcx
    inc     ecx
    jmp     .hes_kh

.hes_ret:
    add     rsp, (HGCA_P_SIZE + 24)
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Public: q38_hgca_attention_mt(rdi = HgcaMtJob*)
;   Runs all `job.n_threads` AVX2 workers in parallel + exact LSE merge -> job.o_out_ptr[12, 256]!
q38_hgca_attention_mt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 24

    mov     rbx, rdi
    mov     r12d, [rbx + HJOB_NT]
    cmp     r12d, [rel g_hgca_n_threads]
    jbe     .ham_nt_ok
    mov     r12d, [rel g_hgca_n_threads]
    mov     [rbx + HJOB_NT], r12d
.ham_nt_ok:
    mov     [rel g_hgca_job_ptr], rbx
    mov     eax, [rel g_hgca_n_threads]
    dec     eax                             ; total sleeping workers
    mov     [rel g_hgca_pending], eax
    sfence
    test    eax, eax
    jz      .ham_main_sh
    lock inc dword [rel g_hgca_futex_gen]
    lea     rdi, [rel g_hgca_futex_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, 0x7fffffff
    mov     eax, SYS_futex
    syscall

.ham_main_sh:
    ; Main thread executes shard 0!
    mov     rdi, rbx
    xor     esi, esi
    call    hgca_exec_shard

    ; Spin-wait for all workers to complete
.ham_spin:
    cmp     dword [rel g_hgca_pending], 0
    je      .ham_merge
    pause
    jmp     .ham_spin

.ham_merge:
    lfence
    ; Merge shards 1 .. n_threads-1 into shard 0 via exact hgca_lse_merge_avx2!
    mov     rbp, [rel g_hgca_part_buf]      ; shard 0 base
    mov     r13d, 1
.ham_m_lp:
    cmp     r13d, r12d
    jae     .ham_copy_out
    mov     rax, r13
    imul    rax, HPART_STRIDE
    add     rax, rbp                        ; shard r13 base
    sub     rsp, 8                          ; keep 16B stack alignment before call (7th arg at [rsp+8] inside callee)
    push    qword 12                        ; B = 12 Q-heads!
    mov     rdi, rbp                        ; o_dst
    lea     rsi, [rbp + HPART_M_OFF]        ; m_dst
    lea     rdx, [rbp + HPART_L_OFF]        ; l_dst
    mov     rcx, rax                        ; o_src
    lea     r8,  [rax + HPART_M_OFF]        ; m_src
    lea     r9,  [rax + HPART_L_OFF]        ; l_src
    call    hgca_lse_merge_avx2
    add     rsp, 16
    inc     r13d
    jmp     .ham_m_lp

.ham_copy_out:
    cld
    mov     rdi, [rbx + HJOB_O]
    mov     rsi, rbp
    mov     rcx, (12 * 256)
    rep     movsd

    add     rsp, 24
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_run_bench_hgca() -> eax = 0 OK / <0 err
;   Live Dual-V100 Gate S3 Verification:
;     1. Prefills 256 real tokens + 1 decode step -> captures REAL GPU Layer-63 Q[12,256]
;        and REAL GPU Layer-63 Q8_0_64 KV (L=257) + runs standalone split_k=1 GPU
;        k_flash_decode_q8_0_64_idp4a_sm70 -> compares 72T AVX2 HGCA-Exact FP32 output
;        directly against live GPU FlashDecoding output (max_abs_err, mean_abs_err, ||Q||)!
;     2. Benchmarks real-KV-tiled 128K host-RAM AVX2 bandwidth (GB/s) across T = 1, 18, 36, 72!
; ----------------------------------------------------------------------------
q38_run_bench_hgca:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (160 B): [0..63]=HgcaMtJob, [64]=host_buf, [72]=q_host, [80]=o_cpu, [88]=o_gpu,
    ;                [96]=max_err(f64), [104]=sum_err(f64), [112]=q_norm(f64), [120]=t0
    sub     rsp, 160

    cmp     dword [rel g_kv_q8], 0
    jne     .rbh_go
    lea     rdi, [rel m_hgca_need_q8]
    call    sys_write_str
    mov     eax, -1
    jmp     .rbh_ret

.rbh_go:
    lea     rdi, [rel m_hgca_hdr]
    call    sys_write_str

    ; 1. Allocate 32 MiB host scratch for live GPU tensor copy + 128K DDR4 BW test
    mov     rdi, (32 << 20)
    call    sys_mmap_anon
    test    rax, rax
    js      .rbh_fail
    mov     [rsp + 64], rax

    ; 2. Run REAL 256-token prefill + 1 decode step -> Layer 63 (fa=15) Q in ACT_BUFB_OFF & KV in G_KV_Q8_VA!
    call    q38_engine_reset
    mov     rdi, [rsp + 64]
    xor     ecx, ecx
.rbh_mkp:
    cmp     ecx, 256
    jae     .rbh_pf
    lea     eax, [ecx + 760]
    mov     [rdi + rcx*4], eax
    inc     ecx
    jmp     .rbh_mkp
.rbh_pf:
    mov     esi, 256
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .rbh_fail
    mov     rdi, [rsp + 64]
    mov     [rdi], eax
    mov     esi, 1
    mov     edx, 256
    call    q38_forward_batch
    test    eax, eax
    js      .rbh_fail

    ; 3. Read real Layer-63 GPU activation at ACT_BUFB_OFF, RMS-normalize each of the 12 heads to
    ;    unit RMS (exact QK-norm operating scale so neither INT8 IDP4A nor FP32 softmax saturates!),
    ;    write back to GPU 0 ACT_BUFB_OFF, then launch standalone split_k=1 GPU FlashDecoding!
    xor     edi, edi
    call    gpu_set_active
    mov     r14, [rsp + 64]
    mov     rdi, [rel g_zero_stage]
    mov     rsi, [rel g_dev + G_ACT_VA]
    add     rsi, ACT_BUFB_OFF
    mov     rdx, 12288
    call    gpu_dma_copy
    lfence
    cld
    mov     rdi, r14
    mov     rsi, [rel g_zero_stage]
    mov     rcx, 3072
    rep     movsd
    ; Per-head RMSNorm (12 heads x 256 dims -> RMS = 1.0, exact QK-norm operating scale)
    xor     ebx, ebx
.rbh_qn_h:
    cmp     ebx, 12
    jae     .rbh_qn_dn
    mov     rax, rbx
    shl     rax, 10
    lea     rdi, [r14 + rax]
    pxor    xmm1, xmm1
    xor     ecx, ecx
.rbh_qn_s:
    cmp     ecx, 256
    jae     .rbh_qn_d
    cvtss2sd xmm0, [rdi + rcx*4]
    mulsd   xmm0, xmm0
    addsd   xmm1, xmm0
    inc     ecx
    jmp     .rbh_qn_s
.rbh_qn_d:
    mov     eax, 256
    cvtsi2sd xmm2, eax
    divsd   xmm1, xmm2
    sqrtsd  xmm1, xmm1
    mov     eax, 1
    cvtsi2sd xmm2, eax
    divsd   xmm2, xmm1                      ; 1.0 / rms
    cvtsd2ss xmm2, xmm2
    xor     ecx, ecx
.rbh_qn_w:
    cmp     ecx, 256
    jae     .rbh_qn_nx
    movss   xmm0, [rdi + rcx*4]
    mulss   xmm0, xmm2
    movss   [rdi + rcx*4], xmm0
    inc     ecx
    jmp     .rbh_qn_w
.rbh_qn_nx:
    inc     ebx
    jmp     .rbh_qn_h
.rbh_qn_dn:
    ; Upload RMS-normalized real Q back to GPU 0 ACT_BUFB_OFF so GPU IDP4A and CPU AVX2 see IDENTICAL Q!
    mov     rdi, [rel g_zero_stage]
    mov     rsi, r14
    mov     rcx, 3072
    rep     movsd
    sfence
    mov     rdi, [rel g_dev + G_ACT_VA]
    add     rdi, ACT_BUFB_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 12288
    call    gpu_dma_copy

    ; Allocate 4 KiB scratch QMD in BAR1 WC
    mov     rdi, 4096
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .rbh_fail
    mov     r12, rax                        ; qmd_ptr

    lea     rsi, [rel k_fa_verify_hmma_q8_0_64_sm70]
    mov     r8d, 96
    mov     r9d, 0xFB00
    cmp     dword [rel g_kv_fp16q], 0
    je      .rbh_k_ok
    lea     rsi, [rel k_pr7_flash_decode_fp16q_q8kv_sm70]
    mov     r8d, 64
    mov     r9d, 0x9F00
.rbh_k_ok:
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [rel g_dev + G_PROG_VA]
    mov     rdi, r12
    mov     rdx, 4096
    lea     rcx, [r12 + QSLOT_CBUF_OFF]
    call    gpu_fill_qmd_base
    mov     eax, [r12 + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [r12 + 17*4], eax
    mov     eax, [r12 + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [r12 + 20*4], eax
    mov     eax, 2                          ; grid_x = kh = 2 (T14-Bc32 HMMA)
    mov     edx, 1                          ; grid_y = split_k = 1
    mov     ecx, ((384 << 16) | QMD_VERSION_V02_02)
    cmp     dword [rel g_kv_fp16q], 0
    je      .rbh_g_ok
    mov     eax, 4                          ; grid_x = 4 (fp16q)
    mov     edx, 1                          ; grid_y = split_k = 1 (fp16q)
    mov     ecx, ((128 << 16) | QMD_VERSION_V02_02)
.rbh_g_ok:
    mov     [r12 + 12*4], eax               ; grid_x = 2 (hmma) or 4 (fp16q)
    mov     [r12 + 13*4], edx               ; grid_y = split_k = 1
    mov     dword [r12 + 14*4], 1           ; grid_z = 1
    mov     [r12 + 18*4], ecx
    or      dword [r12 + 5*4], QMD_DW5_INV_CONST
    or      dword [r12 + 33*4], QMD_DW33_CBUF0_INV

    lea     rdx, [r12 + QSLOT_CBUF_OFF]
    mov     rcx, [rel g_dev + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    ; Layer 15 Q8_0_64 KV pointers on GPU 0
    push    r12
    lea     r12, [rel g_dev]
    mov     ebp, 15
    mov     esi, 0x170
    call    fill_kv_q8_ptrs
    pop     r12
    mov     qword [rdx + 0x190], 0          ; state_va = 0 -> use imm
    mov     dword [rdx + 0x198], 1          ; split_k = 1
    mov     dword [rdx + 0x19c], 256        ; start_pos = 256 -> attends 0..256 (L=257!)
    mov     dword [rdx + 0x1a0], 1          ; B_imm = 1

    ; Attach RELEASE0 -> CTRL_SEM_OFF
    inc     qword [rel g_dev + G_SEM_SEQ]
    mov     r10, [rel g_dev + G_SEM_SEQ]
    mov     rcx, [rel g_dev + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [r12 + 4*4], QMD_DW4_REL0_EN
    mov     [r12 + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [r12 + QMD_REL0_ADDR_HI_OFF], ecx
    mov     [r12 + QMD_REL0_PAYLOAD_OFF], r10d
    mfence
    mov     eax, [r12 + QMD_REL0_PAYLOAD_OFF]
    lfence

    ; Submit QMD via CTRL_PB_ONE_OFF
    mov     r8, [rel g_dev + G_CTRL_VA]
    add     r8, CTRL_PB_ONE_OFF
    mov     dword [r8 + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, r12
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    sfence
    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, r10
    call    gpu_wait_u64
    test    rax, rax
    js      .rbh_fail

    ; 4. Readback LIVE GPU tensors to host_buf:
    ;    +0x00000: Q[12, 256] f32 (12288 B)
    ;    +0x04000: O_gpu_part[12, 256] f32 (12288 B) + ml_gpu[12] {m, l} at +0x08000
    ;    +0x10000: O_cpu[12, 256] f32 (12288 B)
    ;    +0x20000: K_q8[257, 512] (131584 B), +0x50000: K_sc[257, 32], +0x60000: V_q8[257, 512], +0x90000: V_sc[257, 32]
    mov     r14, [rsp + 64]
    mov     rdi, [rel g_zero_stage]
    mov     rsi, [rel g_dev + G_ACT_VA]
    add     rsi, ACT_BUFB_OFF
    mov     rdx, 12288
    call    gpu_dma_copy
    lfence
    cld
    mov     rdi, r14
    mov     rsi, [rel g_zero_stage]
    mov     rcx, 3072
    rep     movsd

    ; Readback O_gpu_part (12288 B) and ml_gpu (96 B at ACT_SK_OFF + 98304)
    mov     rdi, [rel g_zero_stage]
    mov     rsi, [rel g_dev + G_ACT_VA]
    add     rsi, ACT_SK_OFF
    mov     rdx, (98304 + 256)
    call    gpu_dma_copy
    lfence
    lea     rdi, [r14 + 0x4000]
    mov     rsi, [rel g_zero_stage]
    mov     rcx, 3072
    rep     movsd
    lea     rdi, [r14 + 0x8000]
    mov     rsi, [rel g_zero_stage]
    add     rsi, 98304
    mov     rcx, 24                         ; 12 * 2 f32
    rep     movsd

    ; Normalize O_gpu[h, d] /= l_gpu[h] (k_flash_decode stores unnormalized O & l!)
    xor     ebx, ebx
.rbh_ng:
    cmp     ebx, 12
    jae     .rbh_kv_rb
    movss   xmm1, [r14 + 0x8000 + rbx*8 + 4] ; l_gpu[h]
    mov     rax, rbx
    shl     rax, 10
    lea     rdi, [r14 + 0x4000 + rax]
    xor     ecx, ecx
.rbh_ng_d:
    cmp     ecx, 256
    jae     .rbh_ng_nx
    movss   xmm0, [rdi + rcx*4]
    divss   xmm0, xmm1
    movss   [rdi + rcx*4], xmm0
    inc     ecx
    jmp     .rbh_ng_d
.rbh_ng_nx:
    inc     ebx
    jmp     .rbh_ng

.rbh_kv_rb:
    ; Readback Layer 15 K_q8, K_sc, V_q8, V_sc (L = 257 tokens) from G_KV_Q8_VA
    mov     r15, 15
    imul    r15, [rel g_kv_q8_layer_bytes]
    add     r15, [rel g_dev + G_KV_Q8_VA]
    mov     ebx, [rel g_max_seq]
    mov     r12, rbx
    shl     r12, 9                          ; plane_q8
    mov     r13, rbx
    shl     r13, 5                          ; plane_sc

    ; K_q8 (257 * 512 = 131584 B)
    mov     rdi, [rel g_zero_stage]
    mov     rsi, r15
    mov     rdx, (257 * 512)
    call    gpu_dma_copy
    lfence
    lea     rdi, [r14 + 0x20000]
    mov     rsi, [rel g_zero_stage]
    mov     rcx, (257 * 128)
    rep     movsd
    add     r15, r12

    ; K_sc (257 * 32 = 8224 B)
    mov     rdi, [rel g_zero_stage]
    mov     rsi, r15
    mov     rdx, (257 * 32)
    call    gpu_dma_copy
    lfence
    lea     rdi, [r14 + 0x50000]
    mov     rsi, [rel g_zero_stage]
    mov     rcx, (257 * 8)
    rep     movsd
    add     r15, r13

    ; V_q8 (257 * 512)
    mov     rdi, [rel g_zero_stage]
    mov     rsi, r15
    mov     rdx, (257 * 512)
    call    gpu_dma_copy
    lfence
    lea     rdi, [r14 + 0x60000]
    mov     rsi, [rel g_zero_stage]
    mov     rcx, (257 * 128)
    rep     movsd
    add     r15, r12

    ; V_sc (257 * 32)
    mov     rdi, [rel g_zero_stage]
    mov     rsi, r15
    mov     rdx, (257 * 32)
    call    gpu_dma_copy
    lfence
    lea     rdi, [r14 + 0x90000]
    mov     rsi, [rel g_zero_stage]
    mov     rcx, (257 * 8)
    rep     movsd

    ; 5. Run 72T AVX2 HGCA-Exact on the EXACT SAME LIVE Layer-63 Q & Q8_0_64 KV (L=257)!
    mov     [rsp + HJOB_Q], r14
    lea     rax, [r14 + 0x20000]
    mov     [rsp + HJOB_KQ8], rax
    lea     rax, [r14 + 0x50000]
    mov     [rsp + HJOB_KSC], rax
    lea     rax, [r14 + 0x60000]
    mov     [rsp + HJOB_VQ8], rax
    lea     rax, [r14 + 0x90000]
    mov     [rsp + HJOB_VSC], rax
    lea     rax, [r14 + 0x10000]
    mov     [rsp + HJOB_O], rax
    mov     dword [rsp + HJOB_L], 257
    mov     eax, [rel g_hgca_n_threads]
    mov     [rsp + HJOB_NT], eax
    mov     dword [rsp + HJOB_Q8_STR], 512
    mov     dword [rsp + HJOB_SC_STR], 32
    mov     rdi, rsp
    call    q38_hgca_attention_mt

    ; 6. Compute max_abs_err, mean_abs_err vs GPU FlashDecoding AND ||Q||_2 (proving non-zero real tensors!)
    pxor    xmm2, xmm2                      ; max_err
    pxor    xmm3, xmm3                      ; sum_err
    pxor    xmm4, xmm4                      ; sum_q2
    xor     ecx, ecx
.rbh_err_lp:
    cmp     ecx, (12 * 256)
    jae     .rbh_err_dn
    cvtss2sd xmm0, [r14 + 0x10000 + rcx*4]  ; O_cpu
    cvtss2sd xmm1, [r14 + 0x4000 + rcx*4]   ; O_gpu
    subsd   xmm0, xmm1
    ; abs(xmm0)
    movq    rax, xmm0
    btr     rax, 63
    movq    xmm0, rax
    maxsd   xmm2, xmm0
    addsd   xmm3, xmm0
    cvtss2sd xmm5, [r14 + rcx*4]            ; Q[i]
    mulsd   xmm5, xmm5
    addsd   xmm4, xmm5
    inc     ecx
    jmp     .rbh_err_lp
.rbh_err_dn:
    mov     eax, (12 * 256)
    cvtsi2sd xmm0, eax
    divsd   xmm3, xmm0                      ; mean_err
    sqrtsd  xmm4, xmm4                      ; ||Q||_2
    movsd   [rsp + 96], xmm2
    movsd   [rsp + 104], xmm3
    movsd   [rsp + 112], xmm4

    ; Print parity result (scaled by 1e4 so write_f64_2dp shows 4 decimal places clearly, or direct f64 * 1000? Let's print direct!)
    lea     rdi, [rel m_hgca_par1]
    call    sys_write_str
    mov     edi, 257
    call    sys_print_u64
    lea     rdi, [rel m_hgca_par2]
    call    sys_write_str
    ; Print max_abs_err * 10000 in 1e-4 units? Better: print exact 0.00xxxx -> use helper!
    movsd   xmm0, [rsp + 96]
    call    pr4_print_f64_6dp
    lea     rdi, [rel m_hgca_par3]
    call    sys_write_str
    movsd   xmm0, [rsp + 104]
    call    pr4_print_f64_6dp
    lea     rdi, [rel m_hgca_par4]
    call    sys_write_str
    movsd   xmm0, [rsp + 112]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_hgca_par5]
    call    sys_write_str

    ; 7. Real-KV-tiled DDR4 Bandwidth Sweep across T = 1, 18, 36, 72 on 16K tokens x 16 layers (272 MiB > L3!)
    ;    Tile the real 256-tok GPU KV slab 64x into a 16K-token (17 MiB) buffer and run 16 layers!
    mov     rbx, 16384                      ; L_bw = 16384 tokens (~17 MiB per layer x 16 iters = 278.5 MiB!)
    ; Layout in r14 + 0x100000: K_q8 (8 MiB), +0x900000: K_sc (512 KiB), +0xA00000: V_q8 (8 MiB), +0x1200000: V_sc (512 KiB)
    xor     ebp, ebp
.rbh_tile:
    cmp     ebp, 64
    jae     .rbh_bw_sweep
    mov     rax, rbp
    imul    rax, (256 * 512)
    lea     rdi, [r14 + 0x100000 + rax]
    lea     rsi, [r14 + 0x20000]
    mov     rcx, (256 * 128)
    rep     movsd
    lea     rdi, [r14 + 0xA00000 + rax]
    lea     rsi, [r14 + 0x60000]
    mov     rcx, (256 * 128)
    rep     movsd
    mov     rax, rbp
    imul    rax, (256 * 32)
    lea     rdi, [r14 + 0x900000 + rax]
    lea     rsi, [r14 + 0x50000]
    mov     rcx, (256 * 8)
    rep     movsd
    lea     rdi, [r14 + 0x1200000 + rax]
    lea     rsi, [r14 + 0x90000]
    mov     rcx, (256 * 8)
    rep     movsd
    inc     ebp
    jmp     .rbh_tile

.rbh_bw_sweep:
    lea     rax, [r14 + 0x100000]
    mov     [rsp + HJOB_KQ8], rax
    lea     rax, [r14 + 0x900000]
    mov     [rsp + HJOB_KSC], rax
    lea     rax, [r14 + 0xA00000]
    mov     [rsp + HJOB_VQ8], rax
    lea     rax, [r14 + 0x1200000]
    mov     [rsp + HJOB_VSC], rax
    mov     dword [rsp + HJOB_L], 16384

    ; Sweep T in {1, 18, 36, 72} (capped to g_hgca_n_threads)
    mov     r12d, 1
.rbh_t_lp:
    cmp     r12d, [rel g_hgca_n_threads]
    ja      .rbh_done
    mov     [rsp + HJOB_NT], r12d
    ; Warmup 1x
    mov     rdi, rsp
    call    q38_hgca_attention_mt
    ; Timed 16 layers (= full 16 Full-Attention layers @ 16K context!)
    call    sys_clock_ns
    mov     [rsp + 120], rax
    mov     ebp, 16
.rbh_16l:
    mov     rdi, rsp
    call    q38_hgca_attention_mt
    dec     ebp
    jnz     .rbh_16l
    call    sys_clock_ns
    sub     rax, [rsp + 120]
    push    rax

    lea     rdi, [rel m_hgca_bw1]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel m_hgca_bw2]
    call    sys_write_str
    mov     edi, 16384
    call    sys_print_u64
    lea     rdi, [rel m_hgca_bw3]
    call    sys_write_str
    pop     rax
    push    rax
    cvtsi2sd xmm0, rax
    divsd   xmm0, [rel pr4_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_hgca_bw4]
    call    sys_write_str
    pop     rax
    ; Bytes read = 16 layers * 16384 tok * 1088 B = 285,212,672 B -> GB/s = 285212672.0 / ns
    mov     rcx, 285212672
    cvtsi2sd xmm0, rcx
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_hgca_bw5]
    call    sys_write_str

    ; Next T: 1 -> 18 -> 36 -> 72
    cmp     r12d, 1
    jne     .rbh_t18
    mov     r12d, 18
    jmp     .rbh_t_lp
.rbh_t18:
    cmp     r12d, 18
    jne     .rbh_t36
    mov     r12d, 36
    jmp     .rbh_t_lp
.rbh_t36:
    cmp     r12d, 36
    jne     .rbh_done
    mov     r12d, 72
    jmp     .rbh_t_lp

.rbh_done:
    mov     rdi, [rsp + 64]
    mov     rsi, (32 << 20)
    call    sys_munmap
    xor     eax, eax
    jmp     .rbh_ret
.rbh_fail:
    mov     eax, -1
.rbh_ret:
    add     rsp, 160
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Helper: print non-negative f64 in xmm0 to stdout with 6 decimal places (e.g. 0.000142)
pr4_print_f64_6dp:
    push    rbx
    sub     rsp, 32
    mulsd   xmm0, [rel pr4_d_1e6]
    cvttsd2si rbx, xmm0                     ; scaled by 1e6
    mov     rax, rbx
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx                             ; rax = int part, rdx = frac (0..999999)
    push    rdx
    mov     rdi, rax
    call    sys_print_u64
    pop     rax
    mov     byte [rsp + 0], '.'
    mov     ecx, 6
.p6_lp:
    xor     edx, edx
    mov     r8, 10
    div     r8
    add     dl, '0'
    mov     [rsp + rcx], dl
    dec     ecx
    jnz     .p6_lp
    mov     byte [rsp + 7], 0
    mov     rdi, rsp
    call    sys_write_str
    add     rsp, 32
    pop     rbx
    ret

%include "joint_spec_runtime.inc"

%endif ; PR4_SCALE_RUNTIME_INC
