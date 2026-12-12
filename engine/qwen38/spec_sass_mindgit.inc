; SPDX-License-Identifier: MIT
; ============================================================================
; spec_sass_mindgit.inc - Pure x86-64 NASM Mind-Git Rollback Vault (TP=1 & TP=2)
;
; Zero libc. Zero libcuda.so. Zero Python. Uses dedicated Volta NVC3B5 5-PCE
; Async Copy Engines (async_ce_nvrm.inc) with 0% SM usage:
;
;   - TP=1 (--single-card): peer-GPU NVLink 2.0 vault via UVM unified peer VAs
;     (GPU_ALLOC_PEER) on the idle peer V100 (~125-140 GB/s P2P):
;       * Save pushes GPU 0 -> GPU 1 via rank 0 Async CE; restore pushes
;         GPU 1 -> GPU 0 via rank 1 Async CE + rank 0 L1D invalidation.
;   - TP=2 (default Dual-V100): rank-parallel local HBM2 D2D vault on BOTH
;     rank 0 and rank 1 (local GPU VRAM, zero GPU_ALLOC_PEER pressure):
;       * Each rank owns its local half of the 48 GDN layers (77.8125 MiB DMA,
;         78 MiB/GPU slot stride) + optional 16 FA KV layers (2D pitch DMA).
;       * Save & restore fire BOTH rank 0 and rank 1 Async CEs concurrently
;         (~0.15-0.22 ms GDN_ONLY, ~1.0-1.3 TB/s aggregate local HBM2 BW),
;         followed by L1D shader cache invalidation on BOTH rank 0 and rank 1.
;       * Pending DFlash2 Mechanism-D deltas (df2_enabled && g_df2_prev_a != 0)
;         are flushed cleanly via q38_df2_flush before snapshotting G_ST_VA.
;
;   1. GDN_ONLY (default): O(1) constant-time snapshot of all 48 GDN layers
;      (conv0 + ssm + conv1 = 0x4DD0000 B / 77.8125 MiB per head-half,
;      155.625 MiB aggregate across both halves). Causal KV behind `pos` is
;      append-only during decode; ancestor rollback rewinds `pos` in 0 B.
;   2. FULL_VAULT (--nvlink-vault-full): also snapshots active [0..pos) KV
;      for all 16 full-attention layers via strict NON_PIPELINED NVC3B5 2D
;      pitch DMA (0x00000382):
;        - Q8_0_64 / K8V4 : 4 x 2D DMAs per head-half (16 lines each)
;        - FP4-NoPE       : 6 x 2D DMAs per head-half (16 lines each)
;        - FP16           : 2 x 2D DMAs per head-half (16 lines each)
;   3. Each 128-byte MgSlot records pos, step, next_tok, g_conv_parity,
;      Pr7RngState (s0, s1), byte counts, ns timings, slot VAs, and SHA-256.
; ============================================================================
%ifndef SPEC_SASS_MINDGIT_INC
%define SPEC_SASS_MINDGIT_INC

%define MG_MAX_SLOTS            64
%define MG_DEFAULT_SLOTS        8
%define MG_SLOT_SIZE            128

; Contiguous GDN active slice inside each 80 MiB (0x5000000) G_ST_VA slab:
;   conv0 [0x0000000..0x02D0000), ssm [0x0300000..0x4B00000), conv1 [0x4B00000..0x4DD0000)
%define MG_HALF_GDN_DMA         0x04DD0000          ; 81,592,320 B (77.8125 MiB)
%define MG_HALF_GDN_STRIDE      0x04E00000          ; 81,788,928 B (78 MiB, 2 MiB aligned)
%define MG_PEER_RESERVE_BYTES   (512 << 20)         ; reserve 512 MiB on peer GPU (TP=1 judge/evolver/RM)
%define MG_TP2_RESERVE_BYTES    (512 << 20)         ; reserve 512 MiB per GPU in TP=2 (NVRM/runtime safety)

; Dedicated non-overlapping offsets inside ACE_PB_VA (64 KiB WC sysmem per rank)
%define MG_ACE_PB_OFF           0x005000            ; 8 KiB pushbuffer (0x5000..0x6FFF)
%define MG_ACE_SEM_OFF          0x008200            ; dedicated u64 completion semaphore

; Strict NON_PIPELINED 2D pitch copy without intermediate semaphore (terminate with NONE+FLUSH+REL1W)
%define NVC3B5_DMA_2D_NP_BARE   0x00000382          ; PITCH_BOTH|MULTI_LINE|NON_PIPELINED

; KV mode enum stored in g_mg_kv_mode / MgSlot.kv_mode
%define MG_KVM_FP16             0
%define MG_KVM_Q8               1
%define MG_KVM_K8V4             2
%define MG_KVM_FP4              3

; MgSlot field offsets (128 B)
%define MGS_VALID               0                   ; u32 (0=empty, 1=GDN_ONLY, 2=FULL_VAULT)
%define MGS_POS                 4                   ; u32 (active KV length saved)
%define MGS_STEP                8                   ; u32
%define MGS_CONV_PARITY         12                  ; u32
%define MGS_NEXT_TOK            16                  ; u32
%define MGS_KV_MODE             20                  ; u32
%define MGS_RNG_S0              24                  ; u64
%define MGS_RNG_S1              32                  ; u64
%define MGS_GDN_BYTES           40                  ; u64 (aggregate across both head-halves)
%define MGS_KV_BYTES            48                  ; u64 (aggregate across both head-halves)
%define MGS_SAVE_NS             56                  ; u64
%define MGS_RESTORE_NS          64                  ; u64
%define MGS_SLOT_VA             72                  ; u64 (TP=1: peer slot VA; TP=2: rank 0 local slot VA)
%define MGS_TOK_SHA256          80                  ; u8[32] (bytes 80..111)
%define MGS_SLOT_VA1            112                 ; u64 (TP=2: rank 1 local slot VA; 0 in TP=1)

global g_nvl_vault_slots, g_nvl_vault_full, g_bench_nvl_vault
global g_mg_mode_tp2, g_mg_kv_mode, g_mg_vault_ready
global g_mg_vault_va, g_mg_vault_va_r, g_mg_vault_hmem_r
global g_mg_slot_stride, g_mg_kv_half_stride, g_mg_per_gpu_bytes, g_mg_total_bytes
global mg_state_alloc_flags, mg_compute_slot_layout, mg_compute_tp2_avail_vram
global mg_inv_rank_l1d, mg_inv_gpu0_l1d
global mg_vault_init, mg_vault_save, mg_vault_restore, mg_vault_get_slot
global q38_run_bench_nvlink_vault

section .bss
alignb 64
g_nvl_vault_slots:      resd 1          ; 0=disabled, 1..64=active slots
g_nvl_vault_full:       resd 1          ; 0=GDN_ONLY, 1=FULL_VAULT (+ active KV [0..pos))
g_bench_nvl_vault:      resd 1          ; 1=run --bench-nvlink-vault self-test
g_mg_mode_tp2:          resd 1          ; 0=TP=1 peer-GPU NVLink vault, 1=TP=2 rank-parallel local HBM2
g_mg_kv_mode:           resd 1          ; MG_KVM_*
g_mg_vault_ready:       resd 1          ; 1 after mg_vault_init succeeds
g_mg_vault_hmem:        resd 1          ; RM memory handle (TP=1 peer GPU; mirrored rank 0 in TP=2)
g_mg_vault_hmem_r:      resd 2          ; RM memory handles for TP=2 rank 0 / rank 1 local vault slabs
alignb 8
g_mg_vault_va:          resq 1          ; TP=1 peer vault VA (mirrored rank 0 VA in TP=2)
g_mg_vault_va_r:        resq 2          ; TP=2 rank-local HBM2 vault slab base VAs [rank 0, rank 1]
g_mg_slot_stride:       resq 1          ; bytes per slot per vault slab (TP=1: 156 MiB+; TP=2: 78 MiB+/GPU)
g_mg_kv_half_stride:    resq 1          ; bytes per KV head-half inside slot (0 if GDN_ONLY, 2 MiB aligned)
g_mg_per_gpu_bytes:     resq 1          ; bytes allocated per GPU (== g_mg_total_bytes in TP=1; /2 in TP=2)
g_mg_total_bytes:       resq 1          ; total vault VRAM allocated across vault GPU(s)
g_mg_ce_seq0:           resq 1          ; monotonic completion seq on rank 0 Async CE
g_mg_ce_seq1:           resq 1          ; monotonic completion seq on rank 1 Async CE
alignb 64
g_mg_slots:             resb (MG_MAX_SLOTS * MG_SLOT_SIZE)
alignb 16
g_mg_bench_ref:         resd 32
g_mg_bench_rep:         resd 32
g_mg_bench_sha_ref:     resb 32
g_mg_bench_sha_rep:     resb 32

section .rodata
msg_mg_ok1:      db "[OK] NVLink Mind-Git vault ready (peer GPU ", 0
msg_mg_ok2:      db ", slots=", 0
msg_mg_ok3:      db ", mode=", 0
msg_mg_mgdn:     db "GDN_ONLY", 0
msg_mg_mfull:    db "FULL_VAULT", 0
msg_mg_ok4:      db ", slot=", 0
msg_mg_ok5:      db " MiB, total=", 0
msg_mg_ok6:      db " MiB / ", 0
msg_mg_ok7:      db " MiB peer HBM2)", 10, 0

msg_mg_tp2_ok1:  db "[OK] TP=2 Local-HBM2 Mind-Git vault ready (ranks=0+1, slots=", 0
msg_mg_tp2_ok2:  db ", mode=", 0
msg_mg_tp2_ok3:  db ", slot=", 0
msg_mg_tp2_ok4:  db " MiB/GPU, total=", 0
msg_mg_tp2_ok5:  db " MiB/GPU / ", 0
msg_mg_tp2_ok6:  db " MiB avail)", 10, 0

msg_mg_err_p2p:  db "[ERR] --nvlink-vault requires an NVLink peer GPU (peer mapping inactive)", 10, 0
msg_mg_err_ace:  db "[ERR] --nvlink-vault TP=2 requires initialized Async Copy Engines on ranks 0 & 1", 10, 0
msg_mg_err_oom:  db "[ERR] --nvlink-vault exceeds peer GPU HBM2 budget (need ", 0
msg_mg_err_oom2: db " MiB, avail ", 0
msg_mg_err_oom3: db " MiB after 512 MiB reserve)", 10, 0
msg_mg_err_t2o1: db "[ERR] --nvlink-vault exceeds TP=2 per-GPU HBM2 budget (need ", 0
msg_mg_err_t2o2: db " MiB/GPU, avail ", 0
msg_mg_err_t2o3: db " MiB/GPU after 512 MiB reserve; max ", 0
msg_mg_err_t2o4: db " slots)", 10, 0
msg_mg_err_alc:  db "[ERR] --nvlink-vault peer gpu_alloc failed", 10, 0
msg_mg_err_alc2: db "[ERR] --nvlink-vault TP=2 local HBM2 gpu_alloc failed", 10, 0
msg_mg_err_dma:  db "[ERR] NVLink Mind-Git DMA wait timed out or poisoned", 10, 0

msg_mgb_hdr:     db "[NVLINK-VAULT] Running live TP=1 Mind-Git rollback self-test...", 10, 0
msg_mgb_hdr_tp2: db "[NVLINK-VAULT] Running live TP=2 Local-HBM2 Mind-Git rollback self-test (aggregate BW across GPU 0+1)...", 10, 0
msg_mgb_gdn:    db "[NVLINK-VAULT] GDN_ONLY  (bytes=", 0
msg_mgb_full:   db "[NVLINK-VAULT] FULL_VAULT(pos=", 0
msg_mgb_bsep:   db ", bytes=", 0
msg_mgb_sav:    db "): save=", 0
msg_mgb_rst:    db " us, restore=", 0
msg_mgb_bw:     db " us, bw_save=", 0
msg_mgb_bwr:    db " GB/s, bw_rst=", 0
msg_mgb_gbs:    db " GB/s", 10, 0
msg_mgb_sha:    db "  token_sha256_ref=", 0
msg_mgb_sha2:   db " rep=", 0
msg_mgb_match:  db " (16/16 EXACT)", 10, 0
msg_mgb_fail:   db "[NVLINK-VAULT] FAIL: replay mismatch after rollback!", 10, 0
msg_mgb_pass:   db "[NVLINK-VAULT] PASS (all rollback checks bit-exact)", 10, 0
msg_mgb_dot:    db ".", 0

align 4
mg_bench_prompt_toks:
    ; 16 deterministic Qwen3.8 token IDs for reproducible self-test prefill
    dd 7985, 264, 356, 729, 311, 10818, 279, 5810, 1472, 315, 264, 2117, 13, 198, 198, 32

mg_fp4_tok_bytes:
    ; Exact bytes/token for the 6 FP4-NoPE SoA sub-arrays (matches qwen38_engine.asm:3277-3305)
    dd 128, 8, 192, 24, 256, 32

section .text

; ----------------------------------------------------------------------------
; mg_state_alloc_flags() -> esi = GPU_ALLOC_PEER iff TP=1 vault enabled, else 0
; Preserves rax, rdi, rdx, rcx, r8-r15.
; ----------------------------------------------------------------------------
mg_state_alloc_flags:
    xor     esi, esi
    cmp     dword [rel g_tp1_mode], 0
    je      .msaf_ret
    cmp     dword [rel g_nvl_vault_slots], 0
    je      .msaf_ret
    mov     esi, GPU_ALLOC_PEER
.msaf_ret:
    ret

; ----------------------------------------------------------------------------
; Internal: mg_pb_emit_dma_2d_bare(rdi=pb, rsi=src_va, rdx=dst_va,
;                                  ecx=pitch_bytes, r8d=line_len, r9d=line_cnt)
;   -> rax = pb + 44 (11 dwords). Strict NON_PIPELINED 0x00000382 (Law 9).
; ----------------------------------------------------------------------------
mg_pb_emit_dma_2d_bare:
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 8)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax               ; OFFSET_IN_UPPER
    mov     [rdi + 8],        esi               ; OFFSET_IN_LOWER
    mov     rax, rdx
    shr     rax, 32
    mov     [rdi + 12],       eax               ; OFFSET_OUT_UPPER
    mov     [rdi + 16],       edx               ; OFFSET_OUT_LOWER
    mov     [rdi + 20],       ecx               ; PITCH_IN
    mov     [rdi + 24],       ecx               ; PITCH_OUT
    mov     [rdi + 28],       r8d               ; LINE_LENGTH_IN
    mov     [rdi + 32],       r9d               ; LINE_COUNT
    mov     dword [rdi + 36], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 40], NVC3B5_DMA_2D_NP_BARE
    lea     rax, [rdi + 44]
    ret

; ----------------------------------------------------------------------------
; Internal: mg_emit_kv_half_2d(rdi=pb, rsi=src_kv_base, rdx=dst_kv_base,
;                              ecx=pos) -> rax=next_pb, rdx=bytes_transferred
; Copies active [0..pos) across all 16 full-attention layers for one head-half.
; ----------------------------------------------------------------------------
mg_emit_kv_half_2d:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                            ; pb
    mov     r13, rsi                            ; src base
    mov     r14, rdx                            ; dst base
    mov     r15d, ecx                           ; pos
    xor     ebp, ebp                            ; total bytes accumulator (64-bit rbp)
    test    r15d, r15d
    jz      .mkv_done

    mov     eax, [rel g_mg_kv_mode]
    cmp     eax, MG_KVM_FP16
    je      .mkv_fp16
    cmp     eax, MG_KVM_FP4
    je      .mkv_fp4

    ; --- Q8_0_64 (1) or K8V4 (2): 4 SoA sub-arrays per layer, pitch = g_kv_q8_layer_bytes ---
    mov     ebx, [rel g_max_seq]                ; max_seq
    ; sub0: k_q8 (off=0, 512 B/tok)
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, [rel g_kv_q8_layer_bytes]
    mov     r8d, r15d
    shl     r8d, 9                              ; pos * 512
    mov     r9d, 16
    call    mg_pb_emit_dma_2d_bare
    mov     r12, rax
    mov     eax, r15d
    shl     rax, 13                             ; * 512 * 16
    add     rbp, rax

    ; advance base by max_seq * 512
    mov     rax, rbx
    shl     rax, 9
    add     r13, rax
    add     r14, rax

    ; sub1: k_sc (32 B/tok)
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, [rel g_kv_q8_layer_bytes]
    mov     r8d, r15d
    shl     r8d, 5                              ; pos * 32
    mov     r9d, 16
    call    mg_pb_emit_dma_2d_bare
    mov     r12, rax
    mov     eax, r15d
    shl     rax, 9                              ; * 32 * 16
    add     rbp, rax

    ; advance base by max_seq * 32
    mov     rax, rbx
    shl     rax, 5
    add     r13, rax
    add     r14, rax

    ; sub2: v_q8 (512 B/tok) or v_fp4 (256 B/tok if K8V4)
    mov     r8d, r15d
    shl     r8d, 9
    mov     rax, rbx
    shl     rax, 9
    cmp     dword [rel g_mg_kv_mode], MG_KVM_K8V4
    jne     .mkv_v_emit
    shr     r8d, 1                              ; pos * 256
    shr     rax, 1                              ; max_seq * 256
.mkv_v_emit:
    mov     [rsp + 0], rax
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, [rel g_kv_q8_layer_bytes]
    mov     r9d, 16
    mov     eax, r8d
    shl     rax, 4                              ; * 16 layers
    add     rbp, rax
    call    mg_pb_emit_dma_2d_bare
    mov     r12, rax

    mov     rax, [rsp + 0]
    add     r13, rax
    add     r14, rax

    ; sub3: v_sc (32 B/tok)
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, [rel g_kv_q8_layer_bytes]
    mov     r8d, r15d
    shl     r8d, 5
    mov     r9d, 16
    call    mg_pb_emit_dma_2d_bare
    mov     r12, rax
    mov     eax, r15d
    shl     rax, 9                              ; * 32 * 16
    add     rbp, rax
    jmp     .mkv_done

.mkv_fp4:
    ; --- FP4-NoPE: 6 SoA sub-arrays (g_kv_fp4_sub_off[0..5]), pitch = g_kv_fp4_layer_bytes ---
    xor     ebx, ebx
.mkv_fp4_lp:
    lea     rax, [rel g_kv_fp4_sub_off]
    mov     r10, [rax + rbx*8]
    lea     rax, [rel mg_fp4_tok_bytes]
    mov     r8d, [rax + rbx*4]
    imul    r8d, r15d                           ; pos * tok_bytes[i]
    mov     eax, r8d
    shl     rax, 4                              ; * 16 layers
    add     rbp, rax
    mov     rdi, r12
    lea     rsi, [r13 + r10]
    lea     rdx, [r14 + r10]
    mov     ecx, [rel g_kv_fp4_layer_bytes]
    mov     r9d, 16
    call    mg_pb_emit_dma_2d_bare
    mov     r12, rax
    inc     ebx
    cmp     ebx, 6
    jl      .mkv_fp4_lp
    jmp     .mkv_done

.mkv_fp16:
    ; --- FP16: K slab at +0, V slab at +KV_V_OFF (0x4000000), pitch = KV_LAYER_BYTES ---
    mov     r8d, r15d
    shl     r8d, 10                             ; pos * 1024 B/tok (2 heads * 256 * 2B)
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, KV_LAYER_BYTES
    mov     r9d, 16
    call    mg_pb_emit_dma_2d_bare
    mov     r12, rax
    mov     rdi, r12
    lea     rsi, [r13 + KV_V_OFF]
    lea     rdx, [r14 + KV_V_OFF]
    mov     ecx, KV_LAYER_BYTES
    mov     r8d, r15d
    shl     r8d, 10
    mov     r9d, 16
    call    mg_pb_emit_dma_2d_bare
    mov     r12, rax
    mov     eax, r15d
    shl     rax, 15                             ; 2 * 16 * 1024 = 32768 B/tok
    add     rbp, rax

.mkv_done:
    mov     rax, r12
    mov     rdx, rbp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: mg_inv_rank_l1d(edi = rank [0|1]) -> rax = 0 OK, -1 err
; Flushes rank's shader global data cache (L1D) after Async CE restore using
; dedicated CTRL_PB_MG_OFF (0x0A80) so static CTRL_PB_OFF (+0) is never clobbered.
; Always restores g_active_gpu to rank 0 before returning.
; ----------------------------------------------------------------------------
mg_inv_rank_l1d:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi                            ; rank (0 or 1)
    call    gpu_set_active
    mov     eax, ebx
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax                            ; &g_dev[rank]
    mov     r8, [r12 + G_CTRL_VA]
    lea     r9, [r8 + CTRL_SEM_OFF]
    add     r8, CTRL_PB_MG_OFF                  ; dedicated PB slot; never clobber CTRL_PB_OFF (+0)!
    inc     qword [r12 + G_SEM_SEQ]
    mov     r10, [r12 + G_SEM_SEQ]

    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_GLOBAL_DATA_VAL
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
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .mil_err
    xor     eax, eax
    jmp     .mil_out
.mil_err:
    mov     rax, -1
.mil_out:
    mov     rbx, rax
    xor     edi, edi
    call    gpu_set_active                      ; always restore active GPU to rank 0
    mov     rax, rbx
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: mg_inv_gpu0_l1d() -> rax = 0 OK, -1 err
; Compatibility wrapper for TP=1 callers (invalidates rank 0 L1D via CTRL_PB_MG_OFF).
; ----------------------------------------------------------------------------
mg_inv_gpu0_l1d:
    xor     edi, edi
    jmp     mg_inv_rank_l1d

; ----------------------------------------------------------------------------
; mg_compute_slot_layout() -> rax = g_mg_slot_stride, rdx = g_mg_per_gpu_bytes
; Pure layout calculation for both TP=1 (peer vault, 2 halves/slot) and TP=2
; (rank-parallel local HBM2 vault, 1 half/slot/GPU = 78 MiB/GPU GDN_ONLY).
; Sets g_mg_mode_tp2, g_mg_kv_mode, g_mg_kv_half_stride, g_mg_slot_stride,
; g_mg_per_gpu_bytes, and g_mg_total_bytes.
; ----------------------------------------------------------------------------
mg_compute_slot_layout:
    xor     eax, eax
    cmp     dword [rel g_tp1_mode], 0
    sete    al
    mov     [rel g_mg_mode_tp2], eax

    ; Determine KV mode and per-head-half KV slab size
    xor     rcx, rcx                            ; kv_half_bytes
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .mcsl_chk_q8
    mov     dword [rel g_mg_kv_mode], MG_KVM_FP4
    mov     rcx, [rel g_kv_fp4_layer_bytes]
    shl     rcx, 4
    jmp     .mcsl_kv_known
.mcsl_chk_q8:
    cmp     dword [rel g_kv_q8], 0
    je      .mcsl_is_fp16
    mov     dword [rel g_mg_kv_mode], MG_KVM_Q8
    cmp     dword [rel g_kv_k8v4], 0
    je      .mcsl_q8_sz
    mov     dword [rel g_mg_kv_mode], MG_KVM_K8V4
.mcsl_q8_sz:
    mov     rcx, [rel g_kv_q8_layer_bytes]
    shl     rcx, 4
    jmp     .mcsl_kv_known
.mcsl_is_fp16:
    mov     dword [rel g_mg_kv_mode], MG_KVM_FP16
    mov     rcx, KV_TOTAL_BYTES
.mcsl_kv_known:
    ; Align kv_half_stride up to 2 MiB (0x200000) if FULL_VAULT, else 0
    cmp     dword [rel g_nvl_vault_full], 0
    jne     .mcsl_align_kv
    xor     ecx, ecx
    jmp     .mcsl_stride
.mcsl_align_kv:
    add     rcx, 0x1FFFFF
    and     rcx, ~0x1FFFFF
.mcsl_stride:
    mov     [rel g_mg_kv_half_stride], rcx
    cmp     dword [rel g_mg_mode_tp2], 0
    jne     .mcsl_tp2
    ; TP=1: single peer GPU holds BOTH head-halves per slot (156 MiB + 2 * kv_half_stride)
    mov     rax, (2 * MG_HALF_GDN_STRIDE)
    lea     rax, [rax + rcx*2]
    mov     [rel g_mg_slot_stride], rax
    mov     edx, [rel g_nvl_vault_slots]
    imul    rdx, rax
    mov     [rel g_mg_per_gpu_bytes], rdx
    mov     [rel g_mg_total_bytes], rdx
    ret
.mcsl_tp2:
    ; TP=2: each rank holds 1 local head-half per slot (78 MiB/GPU + kv_half_stride)
    mov     rax, MG_HALF_GDN_STRIDE
    add     rax, rcx
    mov     [rel g_mg_slot_stride], rax
    mov     edx, [rel g_nvl_vault_slots]
    imul    rdx, rax                            ; per-GPU bytes
    mov     [rel g_mg_per_gpu_bytes], rdx
    lea     rcx, [rdx + rdx]                    ; aggregate bytes across rank 0 + rank 1
    mov     [rel g_mg_total_bytes], rcx
    ret

; ----------------------------------------------------------------------------
; mg_compute_tp2_avail_vram(rdi = fb_min_bytes, rsi = used_bytes) -> rax = avail_bytes
; Overflow-safe TP=2 per-GPU headroom after reserving MG_TP2_RESERVE_BYTES (512 MiB).
; Returns 0 if fb_min_bytes <= used_bytes + MG_TP2_RESERVE_BYTES.
; ----------------------------------------------------------------------------
mg_compute_tp2_avail_vram:
    mov     rax, rsi
    add     rax, MG_TP2_RESERVE_BYTES
    jc      .mctav_zero
    cmp     rdi, rax
    jbe     .mctav_zero
    mov     rax, rdi
    sub     rax, rsi
    sub     rax, MG_TP2_RESERVE_BYTES
    ret
.mctav_zero:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: mg_estimate_tp2_used_vram() -> rax = estimated per-GPU VRAM bytes used
; Conservative per-GPU sum of weights + KV + runtime + DFlash2 + optional batch slabs.
; ----------------------------------------------------------------------------
mg_estimate_tp2_used_vram:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 24                             ; [rsp+0] = embd_bytes (16B aligned)
    mov     qword [rsp + 0], 0

    cmp     qword [rel g_vfp6_dir], 0
    je      .metu_gguf
    mov     edi, 2
    lea     rsi, [rsp + 0]
    call    st_vfp6_estimate_vram_tp2
    jmp     .metu_got_w
.metu_gguf:
    lea     rdi, [rsp + 0]
    call    q38_gguf_estimate_vram_tp2
.metu_got_w:
    test    rax, rax
    jns     .metu_w_ok
    xor     eax, eax
.metu_w_ok:
    mov     r12, rax                            ; weights_bytes
    cmp     dword [rel g_embed_host], 0
    je      .metu_w_done
    mov     rcx, [rsp + 0]
    cmp     r12, rcx
    jae     .metu_sub_e
    xor     r12d, r12d
    jmp     .metu_w_done
.metu_sub_e:
    sub     r12, rcx
.metu_w_done:

    ; Effective batch_max (accounts for --bench-batch raising to 16)
    mov     r13d, [rel g_batch_max]
    cmp     dword [rel g_bench_batch], 0
    je      .metu_bm_ok
    cmp     r13d, 16
    jae     .metu_bm_ok
    mov     r13d, 16
.metu_bm_ok:
    cmp     r13d, 1
    jae     .metu_bm_ge1
    mov     r13d, 1
.metu_bm_ge1:

    ; KV slabs per GPU (G_KV_VA always allocated in TP=2 + optional Q8/K8V4/FP4 + extra batch slots)
    mov     rbx, KV_TOTAL_BYTES
    mov     rcx, KV_TOTAL_BYTES
    cmp     dword [rel g_kv_q8], 0
    je      .metu_chk_fp4
    mov     rcx, [rel g_kv_q8_layer_bytes]
    shl     rcx, 4
    add     rcx, 0x1FFFFF
    and     rcx, ~0x1FFFFF
    add     rbx, rcx
    jmp     .metu_kv_bat
.metu_chk_fp4:
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .metu_kv_bat
    mov     rcx, [rel g_kv_fp4_layer_bytes]
    shl     rcx, 4
    add     rcx, 0x1FFFFF
    and     rcx, ~0x1FFFFF
    add     rbx, rcx
.metu_kv_bat:
    mov     edx, r13d
    dec     edx
    jz      .metu_kv_done
    imul    rcx, rdx
    add     rbx, rcx
.metu_kv_done:
    add     r12, rbx

    ; Fixed runtime slabs + NVRM (3 MiB GPFIFO + 16 MiB LMEM + 1 MiB ACE GPFIFO) + RoPE + WF16
    mov     rax, (PROG_ARENA_BYTES + QMD_ARENA_BYTES + ACT_TOTAL_BYTES + ST_TOTAL_BYTES + PEER_TOTAL_BYTES + (20 << 20))
    add     rax, [rel g_rope_invf_off]
    add     rax, 0x1000
    mov     ecx, [rel g_decode_raw]
    or      ecx, [rel g_decode_compact]
    or      ecx, [rel g_vis_n_images]
    cmp     qword [rel g_vis_mmproj_path], 0
    je      .metu_w16_d
    or      ecx, 1
.metu_w16_d:
    cmp     qword [rel g_vfp6_dir], 0
    je      .metu_w16_c
    or      ecx, 1
.metu_w16_c:
    mov     rdx, (1 << 20)
    mov     rsi, (176 << 20)
    test    ecx, ecx
    cmovnz  rdx, rsi
    add     rax, rdx

    ; Optional DFlash2 weights, aux, retrieve archive, and 1-bit shortlist index
    cmp     dword [rel df2_enabled], 0
    je      .metu_chk_bat
    add     rax, (DF2_AUX_TOTAL_BYTES + 0x40E00000)
    mov     ecx, [rel g_df2_ret_cap]
    cmp     ecx, 16384
    jne     .metu_chk_df2r32
    add     rax, (88 << 20)
    jmp     .metu_chk_1bit
.metu_chk_df2r32:
    cmp     ecx, 32768
    jne     .metu_chk_1bit
    add     rax, (174 << 20)
.metu_chk_1bit:
    cmp     dword [rel g_lmh_1bit_kg], 0
    je      .metu_chk_bat
    add     rax, LMH1B_ALLOC_BYTES

.metu_chk_bat:
    ; Optional multi-slot batch & joint-spec slabs allocated later in q38_pr4_init
    mov     edx, r13d
    dec     edx
    jz      .metu_chk_js
    imul    rcx, rdx, ST_TOTAL_BYTES
    add     rax, rcx
    add     rax, PBT_QMD_ARENA_BYTES
.metu_chk_js:
    mov     edx, [rel g_bench_jspec]
    cmp     edx, 2
    jb      .metu_done
    dec     edx
    imul    rcx, rdx, JSPEC_EXTRA_SLOT_BYTES
    add     rcx, 0x1FFFFF
    and     rcx, ~0x1FFFFF
    add     rax, rcx

.metu_done:
    add     rax, r12
    add     rsp, 24
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; mg_vault_init() -> rax = 0 OK (or disabled no-op), -1 on fail-closed error
; Supports both TP=1 (idle peer GPU 1 over NVLink) and TP=2 (rank-parallel
; local HBM2 on BOTH rank 0 and rank 1 with MG_TP2_RESERVE_BYTES headroom).
; ----------------------------------------------------------------------------
mg_vault_init:
    mov     dword [rel g_mg_vault_ready], 0
    mov     dword [rel g_mg_mode_tp2], 0
    mov     qword [rel g_mg_vault_va], 0
    mov     qword [rel g_mg_vault_va_r], 0
    mov     qword [rel g_mg_vault_va_r + 8], 0
    mov     dword [rel g_mg_vault_hmem], 0
    mov     dword [rel g_mg_vault_hmem_r], 0
    mov     dword [rel g_mg_vault_hmem_r + 4], 0
    mov     qword [rel g_mg_per_gpu_bytes], 0
    mov     qword [rel g_mg_total_bytes], 0
    cmp     dword [rel g_nvl_vault_slots], 0
    jne     .mvi_have_slots
    cmp     dword [rel g_bench_nvl_vault], 0
    je      .mvi_noop
    mov     dword [rel g_nvl_vault_slots], MG_DEFAULT_SLOTS
.mvi_have_slots:
    cmp     dword [rel g_nvl_vault_slots], 1
    jb      .mvi_bad_arg
    cmp     dword [rel g_nvl_vault_slots], MG_MAX_SLOTS
    ja      .mvi_bad_arg

    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8

    call    mg_compute_slot_layout              ; rax = slot_stride, rdx = per_gpu_bytes
    mov     r13, rdx                            ; r13 = per-GPU allocation size

    cmp     dword [rel g_mg_mode_tp2], 0
    jne     .mvi_tp2_init

    ; ==================== TP=1 Peer-GPU NVLink Vault ====================
    cmp     dword [rel g_peer_enabled], 0
    jne     .mvi_peer_ok
    lea     rdi, [rel msg_mg_err_p2p]
    call    sys_write_str
    jmp     .mvi_fail
.mvi_peer_ok:
    ; Admission check against peer GPU (rank 1) FB size minus 512 MiB reserve
    mov     edi, 1
    call    gpu_get_fb_size
    mov     rbp, rax                            ; total peer FB
    cmp     rax, MG_PEER_RESERVE_BYTES
    jbe     .mvi_oom_zero
    sub     rax, MG_PEER_RESERVE_BYTES
    cmp     r13, rax
    jbe     .mvi_alloc_tp1
    jmp     .mvi_oom
.mvi_oom_zero:
    xor     eax, eax
.mvi_oom:
    mov     r12, rax
    lea     rdi, [rel msg_mg_err_oom]
    call    sys_write_str
    mov     rdi, r13
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_err_oom2]
    call    sys_write_str
    mov     rdi, r12
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_err_oom3]
    call    sys_write_str
    jmp     .mvi_fail

.mvi_alloc_tp1:
    ; Allocate unified peer-mapped slab physically on peer GPU (rank 1)
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, r13
    mov     esi, GPU_ALLOC_PEER
    call    gpu_alloc
    mov     r12, rax
    mov     ebx, edx
    xor     edi, edi
    call    gpu_set_active
    test    r12, r12
    jnz     .mvi_alloc_tp1_ok
    lea     rdi, [rel msg_mg_err_alc]
    call    sys_write_str
    jmp     .mvi_fail
.mvi_alloc_tp1_ok:
    mov     [rel g_mg_vault_va], r12
    mov     [rel g_mg_vault_hmem], ebx

    ; Zero dedicated host completion semaphores on both rank 0 and rank 1 Async CEs
    xor     edi, edi
    call    ace_ctx_ptr
    mov     rax, [rax + ACE_PB_VA]
    mov     qword [rax + MG_ACE_SEM_OFF], 0
    mov     edi, 1
    call    ace_ctx_ptr
    mov     rax, [rax + ACE_PB_VA]
    mov     qword [rax + MG_ACE_SEM_OFF], 0
    mov     qword [rel g_mg_ce_seq0], 0
    mov     qword [rel g_mg_ce_seq1], 0

    ; Zero all MgSlot descriptors and stamp slot_va (MGS_SLOT_VA1 = 0 in TP=1)
    lea     rdi, [rel g_mg_slots]
    xor     eax, eax
    mov     ecx, (MG_MAX_SLOTS * MG_SLOT_SIZE) / 8
    rep     stosq

    xor     ecx, ecx
    mov     r8d, [rel g_nvl_vault_slots]
    mov     r9, [rel g_mg_slot_stride]
    mov     r10, r12
    lea     rdi, [rel g_mg_slots]
.mvi_init_sl:
    mov     [rdi + MGS_SLOT_VA], r10
    add     r10, r9
    add     rdi, MG_SLOT_SIZE
    inc     ecx
    cmp     ecx, r8d
    jl      .mvi_init_sl

    mov     dword [rel g_mg_vault_ready], 1

    ; Print clean TP=1 startup confirmation banner
    lea     rdi, [rel msg_mg_ok1]
    call    sys_write_str
    mov     edi, [rel g_gpu_index]
    xor     edi, 1
    call    sys_print_u64
    lea     rdi, [rel msg_mg_ok2]
    call    sys_write_str
    mov     edi, [rel g_nvl_vault_slots]
    call    sys_print_u64
    lea     rdi, [rel msg_mg_ok3]
    call    sys_write_str
    lea     rdi, [rel msg_mg_mgdn]
    cmp     dword [rel g_nvl_vault_full], 0
    je      .mvi_pm
    lea     rdi, [rel msg_mg_mfull]
.mvi_pm:
    call    sys_write_str
    lea     rdi, [rel msg_mg_ok4]
    call    sys_write_str
    mov     rdi, [rel g_mg_slot_stride]
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_ok5]
    call    sys_write_str
    mov     rdi, r13
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_ok6]
    call    sys_write_str
    mov     rdi, rbp
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_ok7]
    call    sys_write_str
    jmp     .mvi_ok

    ; ==================== TP=2 Rank-Parallel Local HBM2 Vault ====================
.mvi_tp2_init:
    ; Verify dedicated Async Copy Engines are live on BOTH rank 0 and rank 1
    xor     edi, edi
    call    ace_ctx_ptr
    cmp     dword [rax + ACE_INITIALIZED], 0
    je      .mvi_ace_err
    cmp     qword [rax + ACE_PB_VA], 0
    je      .mvi_ace_err
    mov     edi, 1
    call    ace_ctx_ptr
    cmp     dword [rax + ACE_INITIALIZED], 0
    je      .mvi_ace_err
    cmp     qword [rax + ACE_PB_VA], 0
    jne     .mvi_ace_ok
.mvi_ace_err:
    lea     rdi, [rel msg_mg_err_ace]
    call    sys_write_str
    jmp     .mvi_fail
.mvi_ace_ok:

    ; Compute per-GPU VRAM headroom: min(fb0, fb1) - used_per_gpu - MG_TP2_RESERVE_BYTES
    xor     edi, edi
    call    gpu_get_fb_size
    mov     r12, rax
    mov     edi, 1
    call    gpu_get_fb_size
    cmp     rax, r12
    cmovb   r12, rax                            ; r12 = min(fb0, fb1)
    call    mg_estimate_tp2_used_vram           ; rax = est used VRAM bytes/GPU
    mov     rdi, r12
    mov     rsi, rax
    call    mg_compute_tp2_avail_vram
    mov     rbp, rax                            ; rbp = avail_per_gpu_bytes after 512 MiB reserve
    cmp     r13, rbp
    jbe     .mvi_alloc_tp2

    ; Fail closed with clear per-GPU budget message and max fitting slot count
    lea     rdi, [rel msg_mg_err_t2o1]
    call    sys_write_str
    mov     rdi, r13
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_err_t2o2]
    call    sys_write_str
    mov     rdi, rbp
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_err_t2o3]
    call    sys_write_str
    mov     rax, rbp
    xor     edx, edx
    mov     rcx, [rel g_mg_slot_stride]
    test    rcx, rcx
    jz      .mvi_t2o_z
    div     rcx
    jmp     .mvi_t2o_p
.mvi_t2o_z:
    xor     eax, eax
.mvi_t2o_p:
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_mg_err_t2o4]
    call    sys_write_str
    jmp     .mvi_fail

.mvi_alloc_tp2:
    ; Allocate local HBM2 slab on rank 0 (flags = 0, ZERO GPU_ALLOC_PEER overhead!)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, r13
    xor     esi, esi
    call    gpu_alloc
    mov     r12, rax                            ; va0
    mov     ebx, edx                            ; hmem0
    test    r12, r12
    jz      .mvi_alc2_err
    mov     [rel g_mg_vault_va_r], r12
    mov     [rel g_mg_vault_hmem_r], ebx

    ; Allocate local HBM2 slab on rank 1 (flags = 0); free rank 0 on partial failure!
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, r13
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jnz     .mvi_alc2_r1_ok
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, ebx
    call    gpu_free
    mov     qword [rel g_mg_vault_va_r], 0
    mov     dword [rel g_mg_vault_hmem_r], 0
    jmp     .mvi_alc2_err
.mvi_alc2_r1_ok:
    mov     [rel g_mg_vault_va_r + 8], rax
    mov     [rel g_mg_vault_hmem_r + 4], edx
    mov     [rel g_mg_vault_va], r12
    mov     [rel g_mg_vault_hmem], ebx
    xor     edi, edi
    call    gpu_set_active
    jmp     .mvi_tp2_slabs_ok
.mvi_alc2_err:
    xor     edi, edi
    call    gpu_set_active
    lea     rdi, [rel msg_mg_err_alc2]
    call    sys_write_str
    jmp     .mvi_fail

.mvi_tp2_slabs_ok:
    ; Zero dedicated host completion semaphores on both rank 0 and rank 1 Async CEs
    xor     edi, edi
    call    ace_ctx_ptr
    mov     rax, [rax + ACE_PB_VA]
    mov     qword [rax + MG_ACE_SEM_OFF], 0
    mov     edi, 1
    call    ace_ctx_ptr
    mov     rax, [rax + ACE_PB_VA]
    mov     qword [rax + MG_ACE_SEM_OFF], 0
    mov     qword [rel g_mg_ce_seq0], 0
    mov     qword [rel g_mg_ce_seq1], 0

    ; Zero all MgSlot descriptors and stamp BOTH rank 0 (MGS_SLOT_VA) and rank 1 (MGS_SLOT_VA1)
    lea     rdi, [rel g_mg_slots]
    xor     eax, eax
    mov     ecx, (MG_MAX_SLOTS * MG_SLOT_SIZE) / 8
    rep     stosq

    xor     ecx, ecx
    mov     r8d, [rel g_nvl_vault_slots]
    mov     r9, [rel g_mg_slot_stride]
    mov     r10, [rel g_mg_vault_va_r]
    mov     r11, [rel g_mg_vault_va_r + 8]
    lea     rdi, [rel g_mg_slots]
.mvi_init_sl_tp2:
    mov     [rdi + MGS_SLOT_VA], r10
    mov     [rdi + MGS_SLOT_VA1], r11
    add     r10, r9
    add     r11, r9
    add     rdi, MG_SLOT_SIZE
    inc     ecx
    cmp     ecx, r8d
    jl      .mvi_init_sl_tp2

    mov     dword [rel g_mg_vault_ready], 1

    ; Print clean TP=2 startup confirmation banner
    lea     rdi, [rel msg_mg_tp2_ok1]
    call    sys_write_str
    mov     edi, [rel g_nvl_vault_slots]
    call    sys_print_u64
    lea     rdi, [rel msg_mg_tp2_ok2]
    call    sys_write_str
    lea     rdi, [rel msg_mg_mgdn]
    cmp     dword [rel g_nvl_vault_full], 0
    je      .mvi_pm2
    lea     rdi, [rel msg_mg_mfull]
.mvi_pm2:
    call    sys_write_str
    lea     rdi, [rel msg_mg_tp2_ok3]
    call    sys_write_str
    mov     rdi, [rel g_mg_slot_stride]
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_tp2_ok4]
    call    sys_write_str
    mov     rdi, r13
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_tp2_ok5]
    call    sys_write_str
    mov     rdi, rbp
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mg_tp2_ok6]
    call    sys_write_str

.mvi_ok:
    xor     eax, eax
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mvi_fail:
    mov     rax, -1
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mvi_bad_arg:
    mov     rax, -1
    ret
.mvi_noop:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; mg_vault_get_slot(edi = slot_idx) -> rax = MgSlot* or 0 if out of range
; ----------------------------------------------------------------------------
mg_vault_get_slot:
    cmp     edi, [rel g_nvl_vault_slots]
    jae     .mgs_bad
    mov     eax, edi
    shl     rax, 7                              ; * 128 (MG_SLOT_SIZE)
    lea     rcx, [rel g_mg_slots]
    add     rax, rcx
    ret
.mgs_bad:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: mg_get_kv_bases() -> rax = half0/rank0 kv_va, rdx = half1/rank1 kv_va
; ----------------------------------------------------------------------------
mg_get_kv_bases:
    mov     ecx, [rel g_mg_kv_mode]
    cmp     ecx, MG_KVM_FP16
    je      .mgkb_fp16
    cmp     ecx, MG_KVM_FP4
    je      .mgkb_fp4
    lea     rcx, [rel g_dev]
    mov     rax, [rcx + G_KV_Q8_VA]
    cmp     dword [rel g_mg_mode_tp2], 0
    jne     .mgkb_q8_tp2
    mov     rdx, [rel g_tp1_kv_q8_va]
    ret
.mgkb_q8_tp2:
    mov     rdx, [rcx + G_STRIDE + G_KV_Q8_VA]
    ret
.mgkb_fp4:
    mov     rax, [rel g_kv_fp4_va]
    mov     rdx, [rel g_kv_fp4_va + 8]
    ret
.mgkb_fp16:
    lea     rcx, [rel g_dev]
    mov     rax, [rcx + G_KV_VA]
    cmp     dword [rel g_mg_mode_tp2], 0
    jne     .mgkb_f16_tp2
    mov     rdx, [rel g_tp1_kv_va]
    ret
.mgkb_f16_tp2:
    mov     rdx, [rcx + G_STRIDE + G_KV_VA]
    ret

; ----------------------------------------------------------------------------
; mg_vault_save(edi=slot_idx, esi=pos, edx=step, ecx=next_tok,
;               r8d=full_kv [0|1], r9=rng_ptr_or_0) -> rax = elapsed_ns or -1
;   - Flushes pending DFlash2 Mechanism-D delta via q38_df2_flush when
;     df2_enabled != 0 && g_df2_prev_a != 0 so G_ST_VA is 100% materialized.
;   - TP=1: pushes GPU 0 -> peer GPU 1 via rank 0 Async CE.
;   - TP=2: fires rank 0 & rank 1 local HBM2 Async CEs concurrently (0% SM).
; ----------------------------------------------------------------------------
mg_vault_save:
    cmp     dword [rel g_mg_vault_ready], 0
    je      .mvs_err0
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .mvs_err0
    cmp     edi, [rel g_nvl_vault_slots]
    jae     .mvs_err0
    cmp     esi, [rel g_max_seq]
    ja      .mvs_err0
    test    r8d, r8d
    jz      .mvs_mode_ok
    cmp     dword [rel g_nvl_vault_full], 0
    je      .mvs_err0                           ; fail closed: FULL save on GDN_ONLY vault
.mvs_mode_ok:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; [rsp+0]=t0_ns, [rsp+8]=pos, [rsp+12]=step, [rsp+16]=next_tok, [rsp+20]=full_kv,
    ; [rsp+24]=kv_bytes, [rsp+32]=rng_s0, [rsp+40]=rng_s1, [rsp+48]=kv_va_r1
    mov     [rsp + 8], esi
    mov     [rsp + 12], edx
    mov     [rsp + 16], ecx
    mov     [rsp + 20], r8d
    mov     qword [rsp + 24], 0

    mov     eax, edi
    shl     rax, 7
    lea     r12, [rel g_mg_slots]
    add     r12, rax                            ; r12 = MgSlot*
    mov     r13, [r12 + MGS_SLOT_VA]            ; r13 = slot VA (TP=1 peer; TP=2 rank 0)

    ; Snapshot RNG state onto stack (commit atomically only after DMA succeeds)
    xor     eax, eax
    xor     edx, edx
    test    r9, r9
    jz      .mvs_no_rng
    mov     rax, [r9 + 0]
    mov     rdx, [r9 + 8]
.mvs_no_rng:
    mov     [rsp + 32], rax
    mov     [rsp + 40], rdx

    ; Flush pending DFlash2 lazy GDN delta so G_ST_VA is 100% consistent before DMA
    cmp     dword [rel df2_enabled], 0
    je      .mvs_no_df2_fl
    cmp     dword [rel g_df2_prev_a], 0
    je      .mvs_no_df2_fl
    call    q38_df2_flush
    test    rax, rax
    js      .mvs_dma_err
.mvs_no_df2_fl:

    call    sys_clock_ns
    mov     [rsp + 0], rax

    cmp     dword [rel g_mg_mode_tp2], 0
    jne     .mvs_tp2

    ; --- TP=1: single batched NVC3B5 pushbuffer on rank 0 Async CE (GPU 0 -> GPU 1 write) ---
    xor     edi, edi
    call    ace_ctx_ptr
    mov     r14, [rax + ACE_PB_VA]
    lea     r15, [r14 + MG_ACE_PB_OFF]          ; pb_start
    mov     rbx, r15                            ; pb_cur

    ; GDN half 0 (conv0 + ssm + conv1 = MG_HALF_GDN_DMA)
    lea     rax, [rel g_dev]
    mov     rdi, rbx
    mov     rsi, [rax + G_ST_VA]
    mov     rdx, r13
    mov     ecx, MG_HALF_GDN_DMA
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    ; GDN half 1
    mov     rdi, rbx
    mov     rsi, [rel g_tp1_st_va]
    lea     rdx, [r13 + MG_HALF_GDN_STRIDE]
    mov     ecx, MG_HALF_GDN_DMA
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    ; Optional active-prefix KV [0..pos) via 2D NVC3B5 pitch DMA
    cmp     dword [rsp + 20], 0
    je      .mvs_flush_tp1
    call    mg_get_kv_bases                     ; rax=kv0, rdx=kv1
    mov     rbp, rdx                            ; stash kv1
    mov     rdi, rbx
    mov     rsi, rax                            ; src = GPU 0 kv half 0
    lea     rdx, [r13 + (2 * MG_HALF_GDN_STRIDE)]
    mov     ecx, [rsp + 8]                      ; pos
    call    mg_emit_kv_half_2d                  ; rax=pb, rdx=bytes0
    mov     rbx, rax
    mov     [rsp + 24], rdx

    mov     r10, [rel g_mg_kv_half_stride]
    mov     rdi, rbx
    mov     rsi, rbp                            ; src = GPU 0 kv half 1
    lea     rdx, [r13 + (2 * MG_HALF_GDN_STRIDE)]
    add     rdx, r10
    mov     ecx, [rsp + 8]
    call    mg_emit_kv_half_2d
    mov     rbx, rax
    add     [rsp + 24], rdx

.mvs_flush_tp1:
    inc     qword [rel g_mg_ce_seq0]
    mov     rdi, rbx
    lea     rsi, [r14 + MG_ACE_SEM_OFF]
    mov     edx, [rel g_mg_ce_seq0]
    call    ace_pb_emit_flush_rel_overwrite
    mov     rbx, rax
    sfence

    sub     rbx, r15
    shr     rbx, 2
    xor     edi, edi                            ; rank 0
    mov     rsi, r15
    mov     edx, ebx
    call    ace_submit

    lea     rdi, [r14 + MG_ACE_SEM_OFF]
    mov     rsi, [rel g_mg_ce_seq0]
    call    gpu_wait_u64
    test    rax, rax
    js      .mvs_dma_err
    jmp     .mvs_commit

    ; --- TP=2: concurrent rank 0 + rank 1 local HBM2 Async CE saves ---
.mvs_tp2:
    xor     ebp, ebp                            ; kv_va_r0 (if full_kv)
    cmp     dword [rsp + 20], 0
    je      .mvs_tp2_r0
    call    mg_get_kv_bases                     ; rax = kv_r0, rdx = kv_r1
    mov     rbp, rax
    mov     [rsp + 48], rdx
.mvs_tp2_r0:
    ; Build & submit rank 0 Async CE pushbuffer (local HBM2 D2D on GPU 0)
    xor     edi, edi
    call    ace_ctx_ptr
    mov     r14, [rax + ACE_PB_VA]
    lea     r15, [r14 + MG_ACE_PB_OFF]
    mov     rbx, r15

    lea     rax, [rel g_dev]
    mov     rdi, rbx
    mov     rsi, [rax + G_ST_VA]
    mov     rdx, r13                            ; rank 0 vault slot VA
    mov     ecx, MG_HALF_GDN_DMA
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    cmp     dword [rsp + 20], 0
    je      .mvs_tp2_r0_fl
    mov     rdi, rbx
    mov     rsi, rbp                            ; rank 0 live KV base
    lea     rdx, [r13 + MG_HALF_GDN_STRIDE]     ; rank 0 vault KV base
    mov     ecx, [rsp + 8]                      ; pos
    call    mg_emit_kv_half_2d                  ; rax=pb, rdx=kv_bytes_r0
    mov     rbx, rax
    mov     [rsp + 24], rdx
.mvs_tp2_r0_fl:
    inc     qword [rel g_mg_ce_seq0]
    mov     rdi, rbx
    lea     rsi, [r14 + MG_ACE_SEM_OFF]
    mov     edx, [rel g_mg_ce_seq0]
    call    ace_pb_emit_flush_rel_overwrite
    mov     rbx, rax
    sfence

    sub     rbx, r15
    shr     rbx, 2
    xor     edi, edi                            ; submit rank 0 immediately
    mov     rsi, r15
    mov     edx, ebx
    call    ace_submit

    ; Build & submit rank 1 Async CE pushbuffer concurrently (local HBM2 D2D on GPU 1)
    mov     edi, 1
    call    ace_ctx_ptr
    mov     rbp, [rax + ACE_PB_VA]
    lea     r15, [rbp + MG_ACE_PB_OFF]
    mov     rbx, r15
    mov     r13, [r12 + MGS_SLOT_VA1]           ; rank 1 vault slot VA

    lea     rax, [rel g_dev]
    mov     rdi, rbx
    mov     rsi, [rax + G_STRIDE + G_ST_VA]
    mov     rdx, r13
    mov     ecx, MG_HALF_GDN_DMA
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    cmp     dword [rsp + 20], 0
    je      .mvs_tp2_r1_fl
    mov     rdi, rbx
    mov     rsi, [rsp + 48]                     ; rank 1 live KV base
    lea     rdx, [r13 + MG_HALF_GDN_STRIDE]     ; rank 1 vault KV base
    mov     ecx, [rsp + 8]                      ; pos
    call    mg_emit_kv_half_2d                  ; rax=pb, rdx=kv_bytes_r1
    mov     rbx, rax
    add     [rsp + 24], rdx                     ; aggregate KV bytes across both ranks
.mvs_tp2_r1_fl:
    inc     qword [rel g_mg_ce_seq1]
    mov     rdi, rbx
    lea     rsi, [rbp + MG_ACE_SEM_OFF]
    mov     edx, [rel g_mg_ce_seq1]
    call    ace_pb_emit_flush_rel_overwrite
    mov     rbx, rax
    sfence

    sub     rbx, r15
    shr     rbx, 2
    mov     edi, 1                              ; submit rank 1 concurrently
    mov     rsi, r15
    mov     edx, ebx
    call    ace_submit

    ; Wait on BOTH rank 0 and rank 1 completion semaphores
    lea     rdi, [r14 + MG_ACE_SEM_OFF]
    mov     rsi, [rel g_mg_ce_seq0]
    call    gpu_wait_u64
    test    rax, rax
    js      .mvs_dma_err
    lea     rdi, [rbp + MG_ACE_SEM_OFF]
    mov     rsi, [rel g_mg_ce_seq1]
    call    gpu_wait_u64
    test    rax, rax
    js      .mvs_dma_err

.mvs_commit:
    call    sys_clock_ns
    sub     rax, [rsp + 0]

    ; Commit metadata atomically only after DMA completion succeeds
    mov     rcx, [rsp + 32]
    mov     [r12 + MGS_RNG_S0], rcx
    mov     rcx, [rsp + 40]
    mov     [r12 + MGS_RNG_S1], rcx
    mov     ecx, 1
    cmp     dword [rsp + 20], 0
    je      .mvs_v1
    mov     ecx, 2
.mvs_v1:
    mov     [r12 + MGS_VALID], ecx
    mov     ecx, [rsp + 8]
    mov     [r12 + MGS_POS], ecx
    mov     ecx, [rsp + 12]
    mov     [r12 + MGS_STEP], ecx
    mov     ecx, [rel g_conv_parity]
    mov     [r12 + MGS_CONV_PARITY], ecx
    mov     ecx, [rsp + 16]
    mov     [r12 + MGS_NEXT_TOK], ecx
    mov     ecx, [rel g_mg_kv_mode]
    mov     [r12 + MGS_KV_MODE], ecx
    mov     qword [r12 + MGS_GDN_BYTES], (2 * MG_HALF_GDN_DMA)
    mov     rcx, [rsp + 24]
    mov     [r12 + MGS_KV_BYTES], rcx
    mov     [r12 + MGS_SAVE_NS], rax

    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mvs_dma_err:
    lea     rdi, [rel msg_mg_err_dma]
    call    sys_write_str
    mov     rax, -1
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mvs_err0:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; mg_vault_restore(edi=slot_idx, esi=restore_kv [0|1], rdx=rng_out_or_0)
;   -> rax = elapsed_ns or -1
;   - TP=1: pushes GPU 1 -> GPU 0 via rank 1 Async CE, then flushes rank 0 L1D.
;   - TP=2: fires rank 0 & rank 1 local HBM2 Async CEs concurrently, waits on
;           both semaphores, and flushes L1D on BOTH rank 0 and rank 1.
;   - Restores g_conv_parity, DFlash2 delta state (when enabled), and rng_s0/s1;
;     caller reads restored pos / step / next_tok from mg_vault_get_slot().
; ----------------------------------------------------------------------------
mg_vault_restore:
    cmp     dword [rel g_mg_vault_ready], 0
    je      .mvr_err0
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .mvr_err0
    cmp     edi, [rel g_nvl_vault_slots]
    jae     .mvr_err0
    mov     eax, edi
    shl     rax, 7
    lea     rcx, [rel g_mg_slots]
    add     rcx, rax
    cmp     dword [rcx + MGS_VALID], 0
    je      .mvr_err0
    test    esi, esi
    jz      .mvr_ok
    cmp     dword [rcx + MGS_VALID], 2
    jne     .mvr_err0                           ; cannot restore KV from GDN_ONLY slot
.mvr_ok:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; [rsp+0]=t0_ns, [rsp+8]=restore_kv, [rsp+16]=rng_out, [rsp+24]=kv_va_r1
    mov     r12, rcx                            ; MgSlot*
    mov     r13, [r12 + MGS_SLOT_VA]            ; src slot VA (TP=1 peer; TP=2 rank 0)
    mov     [rsp + 8], esi
    mov     [rsp + 16], rdx

    call    sys_clock_ns
    mov     [rsp + 0], rax

    cmp     dword [rel g_mg_mode_tp2], 0
    jne     .mvr_tp2

    ; --- TP=1: rank 1 Async CE (peer GPU writes straight into serving GPU HBM2 over NVLink) ---
    mov     edi, 1
    call    ace_ctx_ptr
    mov     r14, [rax + ACE_PB_VA]
    lea     r15, [r14 + MG_ACE_PB_OFF]
    mov     rbx, r15

    ; GDN half 0
    lea     rax, [rel g_dev]
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, [rax + G_ST_VA]
    mov     ecx, MG_HALF_GDN_DMA
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    ; GDN half 1
    mov     rdi, rbx
    lea     rsi, [r13 + MG_HALF_GDN_STRIDE]
    mov     rdx, [rel g_tp1_st_va]
    mov     ecx, MG_HALF_GDN_DMA
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    ; Optional active-prefix KV restore [0..slot.pos)
    cmp     dword [rsp + 8], 0
    je      .mvr_flush_tp1
    call    mg_get_kv_bases                     ; rax=kv0, rdx=kv1
    mov     rbp, rdx
    mov     rdi, rbx
    lea     rsi, [r13 + (2 * MG_HALF_GDN_STRIDE)]
    mov     rdx, rax
    mov     ecx, [r12 + MGS_POS]
    call    mg_emit_kv_half_2d
    mov     rbx, rax

    mov     r10, [rel g_mg_kv_half_stride]
    mov     rdi, rbx
    lea     rsi, [r13 + (2 * MG_HALF_GDN_STRIDE)]
    add     rsi, r10
    mov     rdx, rbp
    mov     ecx, [r12 + MGS_POS]
    call    mg_emit_kv_half_2d
    mov     rbx, rax

.mvr_flush_tp1:
    inc     qword [rel g_mg_ce_seq1]
    mov     rdi, rbx
    lea     rsi, [r14 + MG_ACE_SEM_OFF]
    mov     edx, [rel g_mg_ce_seq1]
    call    ace_pb_emit_flush_rel_overwrite
    mov     rbx, rax
    sfence

    sub     rbx, r15
    shr     rbx, 2
    mov     edi, 1                              ; rank 1 push -> rank 0!
    mov     rsi, r15
    mov     edx, ebx
    call    ace_submit

    lea     rdi, [r14 + MG_ACE_SEM_OFF]
    mov     rsi, [rel g_mg_ce_seq1]
    call    gpu_wait_u64
    test    rax, rax
    js      .mvr_dma_err

    ; Invalidate GPU 0 shader global data cache (L1D) for strict coherency
    call    mg_inv_gpu0_l1d
    test    rax, rax
    js      .mvr_dma_err
    jmp     .mvr_restore_meta

    ; --- TP=2: concurrent rank 0 + rank 1 local HBM2 restores + dual-rank L1D flush ---
.mvr_tp2:
    xor     ebp, ebp                            ; kv_va_r0 (if restore_kv)
    cmp     dword [rsp + 8], 0
    je      .mvr_tp2_r0
    call    mg_get_kv_bases                     ; rax = kv_r0, rdx = kv_r1
    mov     rbp, rax
    mov     [rsp + 24], rdx
.mvr_tp2_r0:
    ; Build & submit rank 0 Async CE restore PB
    xor     edi, edi
    call    ace_ctx_ptr
    mov     r14, [rax + ACE_PB_VA]
    lea     r15, [r14 + MG_ACE_PB_OFF]
    mov     rbx, r15

    lea     rax, [rel g_dev]
    mov     rdi, rbx
    mov     rsi, r13                            ; rank 0 vault slot VA
    mov     rdx, [rax + G_ST_VA]
    mov     ecx, MG_HALF_GDN_DMA
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    cmp     dword [rsp + 8], 0
    je      .mvr_tp2_r0_fl
    mov     rdi, rbx
    lea     rsi, [r13 + MG_HALF_GDN_STRIDE]     ; rank 0 vault KV base
    mov     rdx, rbp                            ; rank 0 live KV base
    mov     ecx, [r12 + MGS_POS]
    call    mg_emit_kv_half_2d
    mov     rbx, rax
.mvr_tp2_r0_fl:
    inc     qword [rel g_mg_ce_seq0]
    mov     rdi, rbx
    lea     rsi, [r14 + MG_ACE_SEM_OFF]
    mov     edx, [rel g_mg_ce_seq0]
    call    ace_pb_emit_flush_rel_overwrite
    mov     rbx, rax
    sfence

    sub     rbx, r15
    shr     rbx, 2
    xor     edi, edi                            ; submit rank 0 restore immediately
    mov     rsi, r15
    mov     edx, ebx
    call    ace_submit

    ; Build & submit rank 1 Async CE restore PB concurrently
    mov     edi, 1
    call    ace_ctx_ptr
    mov     rbp, [rax + ACE_PB_VA]
    lea     r15, [rbp + MG_ACE_PB_OFF]
    mov     rbx, r15
    mov     r13, [r12 + MGS_SLOT_VA1]

    lea     rax, [rel g_dev]
    mov     rdi, rbx
    mov     rsi, r13                            ; rank 1 vault slot VA
    mov     rdx, [rax + G_STRIDE + G_ST_VA]
    mov     ecx, MG_HALF_GDN_DMA
    call    ace_pb_emit_dma_1d_bare
    mov     rbx, rax

    cmp     dword [rsp + 8], 0
    je      .mvr_tp2_r1_fl
    mov     rdi, rbx
    lea     rsi, [r13 + MG_HALF_GDN_STRIDE]     ; rank 1 vault KV base
    mov     rdx, [rsp + 24]                     ; rank 1 live KV base
    mov     ecx, [r12 + MGS_POS]
    call    mg_emit_kv_half_2d
    mov     rbx, rax
.mvr_tp2_r1_fl:
    inc     qword [rel g_mg_ce_seq1]
    mov     rdi, rbx
    lea     rsi, [rbp + MG_ACE_SEM_OFF]
    mov     edx, [rel g_mg_ce_seq1]
    call    ace_pb_emit_flush_rel_overwrite
    mov     rbx, rax
    sfence

    sub     rbx, r15
    shr     rbx, 2
    mov     edi, 1                              ; submit rank 1 restore concurrently
    mov     rsi, r15
    mov     edx, ebx
    call    ace_submit

    ; Wait BOTH rank 0 and rank 1 completion semaphores
    lea     rdi, [r14 + MG_ACE_SEM_OFF]
    mov     rsi, [rel g_mg_ce_seq0]
    call    gpu_wait_u64
    test    rax, rax
    js      .mvr_dma_err
    lea     rdi, [rbp + MG_ACE_SEM_OFF]
    mov     rsi, [rel g_mg_ce_seq1]
    call    gpu_wait_u64
    test    rax, rax
    js      .mvr_dma_err

    ; Invalidate L1D shader global data caches on BOTH rank 0 AND rank 1
    xor     edi, edi
    call    mg_inv_rank_l1d
    test    rax, rax
    js      .mvr_dma_err
    mov     edi, 1
    call    mg_inv_rank_l1d
    test    rax, rax
    js      .mvr_dma_err

.mvr_restore_meta:
    ; Restore GDN ping-pong parity, clamp FP16 KV watermark, reset DFlash2 pending tail, restore RNG
    mov     eax, [r12 + MGS_CONV_PARITY]
    mov     [rel g_conv_parity], eax
    mov     eax, [r12 + MGS_POS]
    cmp     [rel g_kv_fp16_valid_end], eax
    jbe     .mvr_wm_ok
    mov     [rel g_kv_fp16_valid_end], eax
.mvr_wm_ok:
    cmp     dword [rel df2_enabled], 0
    je      .mvr_no_df2_rst
    mov     dword [rel g_df2_prev_a], 0
    mov     dword [rel g_df2_log_slot], 0
    mov     dword [rel g_df2_n_ctx], 0
    mov     eax, [r12 + MGS_POS]
    mov     [rel g_df2_ctx_len], eax
    mov     eax, [r12 + MGS_NEXT_TOK]
    mov     [rel g_df2_anchor_tok], eax
.mvr_no_df2_rst:
    mov     rdx, [rsp + 16]
    test    rdx, rdx
    jz      .mvr_no_rng
    mov     rax, [r12 + MGS_RNG_S0]
    mov     [rdx + 0], rax
    mov     rax, [r12 + MGS_RNG_S1]
    mov     [rdx + 8], rax
.mvr_no_rng:

    call    sys_clock_ns
    sub     rax, [rsp + 0]
    mov     [r12 + MGS_RESTORE_NS], rax

    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mvr_dma_err:
    lea     rdi, [rel msg_mg_err_dma]
    call    sys_write_str
    mov     rax, -1
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mvr_err0:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; Internal: mg_print_bw_1dp(rdi = bytes, rsi = ns)
; Prints decimal GB/s with 1 decimal place (10^9 B/s = bytes * 10 / ns).
; ----------------------------------------------------------------------------
mg_print_bw_1dp:
    push    rbx
    test    rsi, rsi
    jnz     .mpb_ok
    mov     rsi, 1
.mpb_ok:
    mov     rax, rdi
    mov     rcx, 10
    mul     rcx                                 ; rdx:rax = bytes * 10
    div     rsi                                 ; rax = tenths of GB/s
    xor     edx, edx
    mov     rcx, 10
    div     rcx                                 ; rax = whole, rdx = frac
    mov     rbx, rdx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_dot]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_u64
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_run_bench_nvlink_vault() -> eax = 0 on PASS, -1 on FAIL
; Live TP=1 (peer GPU) & TP=2 (rank-parallel local HBM2) silicon verification:
;   1. GDN_ONLY commit/corrupt/restore + 16-token greedy replay SHA-256 check
;   2. FULL_VAULT commit/corrupt(GDN+KV)/restore + 16-token SHA-256 check (if --nvlink-vault-full)
;   3. High-pos 2D DMA bandwidth sweep at pos=512 and pos=4096 (if --nvlink-vault-full)
; ----------------------------------------------------------------------------
q38_run_bench_nvlink_vault:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; [rsp+0]=tok_tmp(u32), [rsp+4]=ckpt_tok(u32), [rsp+8]=ckpt_pos(u32)
    ; [rsp+16]=save_ns, [rsp+24]=rst_ns, [rsp+32]=rng_buf(16B)

    lea     rdi, [rel msg_mgb_hdr]
    cmp     dword [rel g_mg_mode_tp2], 0
    je      .mgb_pr_hdr
    lea     rdi, [rel msg_mgb_hdr_tp2]
.mgb_pr_hdr:
    call    sys_write_str

    cmp     dword [rel g_max_seq], 40
    jb      .mgb_fail

    call    q38_engine_reset
    ; Prefill 16 deterministic tokens (pos 0..15) -> next_tok at pos 16
    lea     rdi, [rel mg_bench_prompt_toks]
    mov     esi, 16
    xor     edx, edx
    call    q38_forward_batch
    mov     [rsp + 0], eax

    ; Decode 4 warmup steps (pos 16..19) so both conv0 & conv1 and SSM + KV are populated
    mov     r12d, 16
.mgb_warm:
    lea     rdi, [rsp + 0]
    mov     esi, 1
    mov     edx, r12d
    call    q38_forward_batch
    mov     [rsp + 0], eax
    inc     r12d
    cmp     r12d, 20
    jl      .mgb_warm

    mov     eax, [rsp + 0]
    mov     [rsp + 4], eax                      ; ckpt_tok
    mov     dword [rsp + 8], 20                 ; ckpt_pos = 20

    ; Seed deterministic test RNG marker to verify rng_s0/s1 round-trip
    mov     rax, 0x123456789ABCDEF0
    mov     [rsp + 32], rax
    mov     rax, 0x0FEDCBA987654321
    mov     [rsp + 40], rax

    ; --- Test 1: GDN_ONLY save (1 warmup + 1 timed) ---
    xor     edi, edi
    mov     esi, 20
    mov     edx, 4
    mov     ecx, [rsp + 4]
    xor     r8d, r8d
    lea     r9, [rsp + 32]
    call    mg_vault_save
    test    rax, rax
    js      .mgb_fail
    xor     edi, edi
    mov     esi, 20
    mov     edx, 4
    mov     ecx, [rsp + 4]
    xor     r8d, r8d
    lea     r9, [rsp + 32]
    call    mg_vault_save
    test    rax, rax
    js      .mgb_fail
    mov     [rsp + 16], rax                     ; gdn save_ns

    ; If FULL_VAULT is enabled, also save slot 1 right here at pos=20 BEFORE advancing!
    cmp     dword [rel g_nvl_vault_full], 0
    je      .mgb_no_s1
    cmp     dword [rel g_nvl_vault_slots], 2
    jb      .mgb_no_s1
    mov     edi, 1
    mov     esi, 20
    mov     edx, 4
    mov     ecx, [rsp + 4]
    mov     r8d, 1
    lea     r9, [rsp + 32]
    call    mg_vault_save
    test    rax, rax
    js      .mgb_fail
.mgb_no_s1:

    ; Generate 16 golden reference tokens starting at pos=20
    mov     eax, [rsp + 4]
    mov     [rsp + 0], eax
    xor     r12d, r12d
    lea     r13, [rel g_mg_bench_ref]
.mgb_ref_lp:
    lea     rdi, [rsp + 0]
    mov     esi, 1
    lea     edx, [r12d + 20]
    call    q38_forward_batch
    mov     [r13 + r12*4], eax
    mov     [rsp + 0], eax
    inc     r12d
    cmp     r12d, 16
    jl      .mgb_ref_lp

    lea     rdi, [rel g_mg_bench_ref]
    mov     esi, 64
    lea     rdx, [rel g_mg_bench_sha_ref]
    call    vis_sha256

    ; Deliberately corrupt GDN states on BOTH halves + flip g_conv_parity + clobber rng
    xor     edi, edi
    call    gpu_set_active
    lea     rax, [rel g_dev]
    mov     rdi, [rax + G_ST_VA]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    cmp     dword [rel g_mg_mode_tp2], 0
    jne     .mgb_corrupt_r1
    mov     rdi, [rel g_tp1_st_va]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    jmp     .mgb_corrupt_meta
.mgb_corrupt_r1:
    mov     edi, 1
    call    gpu_set_active
    lea     rax, [rel g_dev]
    mov     rdi, [rax + G_STRIDE + G_ST_VA]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    xor     edi, edi
    call    gpu_set_active
.mgb_corrupt_meta:
    xor     dword [rel g_conv_parity], 1
    mov     qword [rsp + 32], 0
    mov     qword [rsp + 40], 0

    ; Restore slot 0 (GDN_ONLY) from vault (peer GPU in TP=1, rank-parallel local HBM2 in TP=2)
    xor     edi, edi
    xor     esi, esi
    lea     rdx, [rsp + 32]
    call    mg_vault_restore
    test    rax, rax
    js      .mgb_fail
    mov     [rsp + 24], rax                     ; gdn restore_ns

    ; Verify slot metadata (pos, step, next_tok) and RNG state restored bit-exact
    xor     edi, edi
    call    mg_vault_get_slot
    test    rax, rax
    jz      .mgb_fail
    cmp     dword [rax + MGS_POS], 20
    jne     .mgb_fail
    cmp     dword [rax + MGS_STEP], 4
    jne     .mgb_fail
    mov     ecx, [rsp + 4]
    cmp     dword [rax + MGS_NEXT_TOK], ecx
    jne     .mgb_fail
    mov     rax, 0x123456789ABCDEF0
    cmp     [rsp + 32], rax
    jne     .mgb_fail
    mov     rax, 0x0FEDCBA987654321
    cmp     [rsp + 40], rax
    jne     .mgb_fail

    ; Replay 16 tokens from pos=20
    mov     eax, [rsp + 4]
    mov     [rsp + 0], eax
    xor     r12d, r12d
    lea     r13, [rel g_mg_bench_rep]
.mgb_rep1_lp:
    lea     rdi, [rsp + 0]
    mov     esi, 1
    lea     edx, [r12d + 20]
    call    q38_forward_batch
    mov     [r13 + r12*4], eax
    mov     [rsp + 0], eax
    inc     r12d
    cmp     r12d, 16
    jl      .mgb_rep1_lp

    lea     rdi, [rel g_mg_bench_rep]
    mov     esi, 64
    lea     rdx, [rel g_mg_bench_sha_rep]
    call    vis_sha256

    ; Print GDN_ONLY metrics
    lea     rdi, [rel msg_mgb_gdn]
    call    sys_write_str
    mov     rdi, (2 * MG_HALF_GDN_DMA)
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_sav]
    call    sys_write_str
    mov     rdi, [rsp + 16]
    mov     rax, rdi
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_rst]
    call    sys_write_str
    mov     rax, [rsp + 24]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_bw]
    call    sys_write_str
    mov     rdi, (2 * MG_HALF_GDN_DMA)
    mov     rsi, [rsp + 16]
    call    mg_print_bw_1dp
    lea     rdi, [rel msg_mgb_bwr]
    call    sys_write_str
    mov     rdi, (2 * MG_HALF_GDN_DMA)
    mov     rsi, [rsp + 24]
    call    mg_print_bw_1dp
    lea     rdi, [rel msg_mgb_gbs]
    call    sys_write_str

    ; Compare 32-byte SHA-256 and all 16 tokens
    lea     r8, [rel g_mg_bench_ref]
    lea     r9, [rel g_mg_bench_rep]
    xor     ecx, ecx
.mgb_cmp1:
    mov     eax, [r8 + rcx*4]
    cmp     eax, [r9 + rcx*4]
    jne     .mgb_fail
    inc     ecx
    cmp     ecx, 16
    jl      .mgb_cmp1
    lea     r8, [rel g_mg_bench_sha_ref]
    lea     r9, [rel g_mg_bench_sha_rep]
    xor     ecx, ecx
.mgb_shac1:
    mov     rax, [r8 + rcx*8]
    cmp     rax, [r9 + rcx*8]
    jne     .mgb_fail
    inc     ecx
    cmp     ecx, 4
    jl      .mgb_shac1

    lea     rdi, [rel msg_mgb_sha]
    call    sys_write_str
    mov     rdi, [rel g_mg_bench_sha_ref]
    call    sys_print_hex64
    lea     rdi, [rel msg_mgb_sha2]
    call    sys_write_str
    mov     rdi, [rel g_mg_bench_sha_rep]
    call    sys_print_hex64
    lea     rdi, [rel msg_mgb_match]
    call    sys_write_str

    ; --- Test 2: FULL_VAULT corrupt(GDN + KV!) + 2D pitch restore ---
    cmp     dword [rel g_nvl_vault_full], 0
    je      .mgb_done_pass
    cmp     dword [rel g_nvl_vault_slots], 2
    jb      .mgb_done_pass

    ; Zero GDN + active KV head-0/1 layer-0 keys (20 * 512 = 10240 B, safe for any max_seq >= 40)
    call    q38_engine_reset
    call    mg_get_kv_bases                     ; rax=kv0, rdx=kv1
    mov     r14, rdx
    mov     r15, rax
    xor     edi, edi
    call    gpu_set_active                      ; q38_engine_reset leaves active=1 in TP=2!
    mov     rdi, r15
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (20 * 512)
    call    gpu_dma_copy
    cmp     dword [rel g_mg_mode_tp2], 0
    je      .mgb_ckv1_go
    mov     edi, 1
    call    gpu_set_active
.mgb_ckv1_go:
    mov     rdi, r14
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (20 * 512)
    call    gpu_dma_copy
    xor     edi, edi
    call    gpu_set_active

    mov     edi, 1
    mov     esi, 1                              ; restore_kv = 1
    lea     rdx, [rsp + 32]
    call    mg_vault_restore
    test    rax, rax
    js      .mgb_fail
    mov     [rsp + 24], rax

    ; Replay 16 tokens from pos=20
    mov     eax, [rsp + 4]
    mov     [rsp + 0], eax
    xor     r12d, r12d
    lea     r13, [rel g_mg_bench_rep]
.mgb_rep2_lp:
    lea     rdi, [rsp + 0]
    mov     esi, 1
    lea     edx, [r12d + 20]
    call    q38_forward_batch
    mov     [r13 + r12*4], eax
    mov     [rsp + 0], eax
    inc     r12d
    cmp     r12d, 16
    jl      .mgb_rep2_lp

    lea     rdi, [rel g_mg_bench_rep]
    mov     esi, 64
    lea     rdx, [rel g_mg_bench_sha_rep]
    call    vis_sha256

    mov     edi, 1
    call    mg_vault_get_slot
    mov     r14, [rax + MGS_GDN_BYTES]
    add     r14, [rax + MGS_KV_BYTES]
    mov     r15, [rax + MGS_SAVE_NS]

    lea     rdi, [rel msg_mgb_full]
    call    sys_write_str
    mov     edi, 20
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_bsep]
    call    sys_write_str
    mov     rdi, r14
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_sav]
    call    sys_write_str
    mov     rax, r15
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_rst]
    call    sys_write_str
    mov     rax, [rsp + 24]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_bw]
    call    sys_write_str
    mov     rdi, r14
    mov     rsi, r15
    call    mg_print_bw_1dp
    lea     rdi, [rel msg_mgb_bwr]
    call    sys_write_str
    mov     rdi, r14
    mov     rsi, [rsp + 24]
    call    mg_print_bw_1dp
    lea     rdi, [rel msg_mgb_gbs]
    call    sys_write_str

    lea     r8, [rel g_mg_bench_ref]
    lea     r9, [rel g_mg_bench_rep]
    xor     ecx, ecx
.mgb_cmp2:
    mov     eax, [r8 + rcx*4]
    cmp     eax, [r9 + rcx*4]
    jne     .mgb_fail
    inc     ecx
    cmp     ecx, 16
    jl      .mgb_cmp2
    lea     r8, [rel g_mg_bench_sha_ref]
    lea     r9, [rel g_mg_bench_sha_rep]
    xor     ecx, ecx
.mgb_shac2:
    mov     rax, [r8 + rcx*8]
    cmp     rax, [r9 + rcx*8]
    jne     .mgb_fail
    inc     ecx
    cmp     ecx, 4
    jl      .mgb_shac2

    lea     rdi, [rel msg_mgb_sha]
    call    sys_write_str
    mov     rdi, [rel g_mg_bench_sha_ref]
    call    sys_print_hex64
    lea     rdi, [rel msg_mgb_sha2]
    call    sys_write_str
    mov     rdi, [rel g_mg_bench_sha_rep]
    call    sys_print_hex64
    lea     rdi, [rel msg_mgb_match]
    call    sys_write_str

    ; --- Test 3: Measure 2D active-prefix NVLink BW at pos=512 and pos=4096 ---
    mov     r12d, 512
.mgb_pos_lp:
    cmp     r12d, [rel g_max_seq]
    ja      .mgb_done_pass
    mov     edi, 1
    mov     esi, r12d
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, 1
    xor     r9d, r9d
    call    mg_vault_save
    test    rax, rax
    js      .mgb_fail
    mov     r15, rax
    mov     edi, 1
    mov     esi, 1
    xor     edx, edx
    call    mg_vault_restore
    test    rax, rax
    js      .mgb_fail
    mov     [rsp + 24], rax
    mov     edi, 1
    call    mg_vault_get_slot
    mov     r14, [rax + MGS_GDN_BYTES]
    add     r14, [rax + MGS_KV_BYTES]

    lea     rdi, [rel msg_mgb_full]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_bsep]
    call    sys_write_str
    mov     rdi, r14
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_sav]
    call    sys_write_str
    mov     rax, r15
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_rst]
    call    sys_write_str
    mov     rax, [rsp + 24]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_mgb_bw]
    call    sys_write_str
    mov     rdi, r14
    mov     rsi, r15
    call    mg_print_bw_1dp
    lea     rdi, [rel msg_mgb_bwr]
    call    sys_write_str
    mov     rdi, r14
    mov     rsi, [rsp + 24]
    call    mg_print_bw_1dp
    lea     rdi, [rel msg_mgb_gbs]
    call    sys_write_str

    shl     r12d, 3                             ; 512 -> 4096
    cmp     r12d, 4096
    jle     .mgb_pos_lp

.mgb_done_pass:
    lea     rdi, [rel msg_mgb_pass]
    call    sys_write_str
    xor     eax, eax
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.mgb_fail:
    lea     rdi, [rel msg_mgb_fail]
    call    sys_write_str
    mov     eax, -1
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; SPEC_SASS_MINDGIT_INC
