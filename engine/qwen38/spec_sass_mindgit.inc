; SPDX-License-Identifier: MIT
; ============================================================================
; spec_sass_mindgit.inc - Pure x86-64 NASM NVLink 2.0 Mind-Git Rollback Vault
;
; Zero libc. Zero libcuda.so. Zero Python. Uses dedicated Volta NVC3B5 5-PCE
; Async NVLink Copy Engines (async_ce_nvrm.inc) and UVM unified peer VAs
; (GPU_ALLOC_PEER) to snapshot and restore Qwen3.8-27B TP=1 state on the
; idle peer V100-SXM2-16GB over NVLink 2.0 (~125-140 GB/s P2P, 0% SM usage):
;
;   1. GDN_ONLY (default): O(1) constant-time snapshot of all 48 GDN layers
;      (conv0 + ssm + conv1 = 0x4DD0000 B / 77.81 MiB per head-half,
;      155.625 MiB total for TP=1). Causal KV behind `pos` is read-only
;      during pure GEMV/GEMM decode; rollback rewinds `pos` in 0 B.
;   2. FULL_VAULT (--nvlink-vault-full): also snapshots active [0..pos) KV
;      for all 16 full-attention layers via strict NON_PIPELINED NVC3B5 2D
;      pitch DMA (0x00000382):
;        - Q8_0_64 / K8V4 : 4 x 2D DMAs per head-half (16 lines each)
;        - FP4-NoPE       : 6 x 2D DMAs per head-half (16 lines each)
;        - FP16           : 2 x 2D DMAs per head-half (16 lines each)
;   3. Save pushes from rank 0 (serving GPU -> peer GPU); restore pushes from
;      rank 1 (peer GPU -> serving GPU) so BOTH directions run as native
;      NVLink writes, followed by NVC3C0_INV_SHADER_CACHES_NO_WFI (L1D flush).
;   4. Each 128-byte MgSlot records pos, step, next_tok, g_conv_parity,
;      Pr7RngState (s0, s1), byte counts, ns timings, and vis_sha256 token hash.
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
%define MG_PEER_RESERVE_BYTES   (512 << 20)         ; reserve 512 MiB on peer GPU (judge/evolver/RM)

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
%define MGS_GDN_BYTES           40                  ; u64
%define MGS_KV_BYTES            48                  ; u64
%define MGS_SAVE_NS             56                  ; u64
%define MGS_RESTORE_NS          64                  ; u64
%define MGS_SLOT_VA             72                  ; u64
%define MGS_TOK_SHA256          80                  ; u8[32]

global g_nvl_vault_slots, g_nvl_vault_full, g_bench_nvl_vault
global g_mg_vault_va, g_mg_slot_stride, g_mg_total_bytes
global mg_vault_init, mg_vault_save, mg_vault_restore, mg_vault_get_slot
global q38_run_bench_nvlink_vault

section .bss
alignb 64
g_nvl_vault_slots:      resd 1          ; 0=disabled, 1..64=active slots on peer GPU
g_nvl_vault_full:       resd 1          ; 0=GDN_ONLY, 1=FULL_VAULT (+ active KV [0..pos))
g_bench_nvl_vault:      resd 1          ; 1=run --bench-nvlink-vault self-test
g_mg_kv_mode:           resd 1          ; MG_KVM_*
g_mg_vault_ready:       resd 1          ; 1 after mg_vault_init succeeds
g_mg_vault_hmem:        resd 1          ; RM memory handle on peer GPU
g_mg_vault_va:          resq 1          ; UVM peer-mapped vault slab base VA on peer GPU
g_mg_slot_stride:       resq 1          ; bytes per slot (2 MiB aligned)
g_mg_kv_half_stride:    resq 1          ; bytes per KV head-half inside slot (0 if GDN_ONLY)
g_mg_total_bytes:       resq 1          ; total peer VRAM allocated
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
msg_mg_ok1:     db "[OK] NVLink Mind-Git vault ready (peer GPU ", 0
msg_mg_ok2:     db ", slots=", 0
msg_mg_ok3:     db ", mode=", 0
msg_mg_mgdn:    db "GDN_ONLY", 0
msg_mg_mfull:   db "FULL_VAULT", 0
msg_mg_ok4:     db ", slot=", 0
msg_mg_ok5:     db " MiB, total=", 0
msg_mg_ok6:     db " MiB / ", 0
msg_mg_ok7:     db " MiB peer HBM2)", 10, 0

msg_mg_err_p2p: db "[ERR] --nvlink-vault requires an NVLink peer GPU (peer mapping inactive)", 10, 0
msg_mg_err_oom: db "[ERR] --nvlink-vault exceeds peer GPU HBM2 budget (need ", 0
msg_mg_err_oom2: db " MiB, avail ", 0
msg_mg_err_oom3: db " MiB after 512 MiB reserve)", 10, 0
msg_mg_err_alc: db "[ERR] --nvlink-vault peer gpu_alloc failed", 10, 0
msg_mg_err_dma: db "[ERR] NVLink Mind-Git DMA wait timed out or poisoned", 10, 0

msg_mgb_hdr:    db "[NVLINK-VAULT] Running live TP=1 Mind-Git rollback self-test...", 10, 0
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
; Internal: mg_inv_gpu0_l1d() -> rax = 0 OK, -1 err
; Flushes GPU 0 shader global data cache (L1D) after peer NVLink write restore.
; ----------------------------------------------------------------------------
mg_inv_gpu0_l1d:
    push    rbx
    push    r12
    sub     rsp, 8
    xor     edi, edi
    call    gpu_set_active
    lea     r12, [rel g_dev]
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
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; mg_vault_init() -> rax = 0 OK (or disabled no-op), -1 on fail-closed error
; ----------------------------------------------------------------------------
mg_vault_init:
    mov     dword [rel g_mg_vault_ready], 0
    mov     qword [rel g_mg_vault_va], 0
    cmp     dword [rel g_nvl_vault_slots], 0
    je      .mvi_noop

    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8

    ; Verify NVLink peer mapping is live
    cmp     dword [rel g_peer_enabled], 0
    jne     .mvi_peer_ok
    lea     rdi, [rel msg_mg_err_p2p]
    call    sys_write_str
    jmp     .mvi_fail
.mvi_peer_ok:

    ; Determine KV mode and per-head-half KV slab size
    xor     r12, r12                            ; kv_half_bytes
    cmp     dword [rel g_kv_fp4_nope], 0
    je      .mvi_chk_q8
    mov     dword [rel g_mg_kv_mode], MG_KVM_FP4
    mov     r12, [rel g_kv_fp4_layer_bytes]
    shl     r12, 4
    jmp     .mvi_kv_known
.mvi_chk_q8:
    cmp     dword [rel g_kv_q8], 0
    je      .mvi_is_fp16
    mov     dword [rel g_mg_kv_mode], MG_KVM_Q8
    cmp     dword [rel g_kv_k8v4], 0
    je      .mvi_q8_sz
    mov     dword [rel g_mg_kv_mode], MG_KVM_K8V4
.mvi_q8_sz:
    mov     r12, [rel g_kv_q8_layer_bytes]
    shl     r12, 4
    jmp     .mvi_kv_known
.mvi_is_fp16:
    mov     dword [rel g_mg_kv_mode], MG_KVM_FP16
    mov     r12, KV_TOTAL_BYTES
.mvi_kv_known:
    ; Align kv_half_stride up to 2 MiB (0x200000) if FULL_VAULT, else 0
    cmp     dword [rel g_nvl_vault_full], 0
    jne     .mvi_align_kv
    xor     r12, r12
    jmp     .mvi_stride
.mvi_align_kv:
    add     r12, 0x1FFFFF
    and     r12, ~0x1FFFFF
.mvi_stride:
    mov     [rel g_mg_kv_half_stride], r12
    mov     rax, (2 * MG_HALF_GDN_STRIDE)
    lea     rax, [rax + r12*2]
    mov     [rel g_mg_slot_stride], rax
    mov     ebx, [rel g_nvl_vault_slots]
    mov     r13, rax
    imul    r13, rbx                            ; total_bytes = slot_stride * n_slots
    mov     [rel g_mg_total_bytes], r13

    ; Admission check against peer GPU (rank 1) FB size minus 512 MiB reserve
    mov     edi, 1
    call    gpu_get_fb_size
    mov     rbp, rax                            ; total peer FB
    cmp     rax, MG_PEER_RESERVE_BYTES
    jbe     .mvi_oom_zero
    sub     rax, MG_PEER_RESERVE_BYTES
    cmp     r13, rax
    jbe     .mvi_alloc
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

.mvi_alloc:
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
    jnz     .mvi_alloc_ok
    lea     rdi, [rel msg_mg_err_alc]
    call    sys_write_str
    jmp     .mvi_fail
.mvi_alloc_ok:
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

    ; Zero all MgSlot descriptors and stamp slot_va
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

    ; Print clean startup confirmation banner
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
; Internal: mg_get_kv_bases() -> rax = half0_kv_va, rdx = half1_kv_va
; ----------------------------------------------------------------------------
mg_get_kv_bases:
    mov     ecx, [rel g_mg_kv_mode]
    cmp     ecx, MG_KVM_FP16
    je      .mgkb_fp16
    cmp     ecx, MG_KVM_FP4
    je      .mgkb_fp4
    lea     rcx, [rel g_dev]
    mov     rax, [rcx + G_KV_Q8_VA]
    mov     rdx, [rel g_tp1_kv_q8_va]
    ret
.mgkb_fp4:
    mov     rax, [rel g_kv_fp4_va]
    mov     rdx, [rel g_kv_fp4_va + 8]
    ret
.mgkb_fp16:
    lea     rcx, [rel g_dev]
    mov     rax, [rcx + G_KV_VA]
    mov     rdx, [rel g_tp1_kv_va]
    ret

; ----------------------------------------------------------------------------
; mg_vault_save(edi=slot_idx, esi=pos, edx=step, ecx=next_tok,
;               r8d=full_kv [0|1], r9=rng_ptr_or_0) -> rax = elapsed_ns or -1
; Pushes GPU 0 -> GPU 1 via rank 0 dedicated NVC3B5 NVLink Copy Engine.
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
    sub     rsp, 40
    ; [rsp+0]=t0_ns, [rsp+8]=pos, [rsp+12]=step, [rsp+16]=next_tok, [rsp+20]=full_kv, [rsp+24]=kv_bytes
    mov     [rsp + 8], esi
    mov     [rsp + 12], edx
    mov     [rsp + 16], ecx
    mov     [rsp + 20], r8d
    mov     qword [rsp + 24], 0

    mov     eax, edi
    shl     rax, 7
    lea     r12, [rel g_mg_slots]
    add     r12, rax                            ; r12 = MgSlot*
    mov     r13, [r12 + MGS_SLOT_VA]            ; r13 = dst slot base VA on GPU 1

    ; Snapshot RNG state if supplied
    xor     eax, eax
    xor     edx, edx
    test    r9, r9
    jz      .mvs_no_rng
    mov     rax, [r9 + 0]
    mov     rdx, [r9 + 8]
.mvs_no_rng:
    mov     [r12 + MGS_RNG_S0], rax
    mov     [r12 + MGS_RNG_S1], rdx

    call    sys_clock_ns
    mov     [rsp + 0], rax

    ; Build single batched NVC3B5 pushbuffer on rank 0 Async CE (GPU 0 -> GPU 1 write)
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
    je      .mvs_flush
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

.mvs_flush:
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

    call    sys_clock_ns
    sub     rax, [rsp + 0]

    ; Commit metadata atomically only after DMA completion succeeds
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

    add     rsp, 40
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
    add     rsp, 40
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
; Pushes GPU 1 -> GPU 0 via rank 1 dedicated NVC3B5 NVLink Copy Engine (native
; NVLink write!), then invalidates GPU 0 L1D cache (NVC3C0 0x1698 = 0x10).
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
    sub     rsp, 24
    ; [rsp+0]=t0_ns, [rsp+8]=restore_kv, [rsp+16]=rng_out
    mov     r12, rcx                            ; MgSlot*
    mov     r13, [r12 + MGS_SLOT_VA]            ; src slot base VA on GPU 1
    mov     [rsp + 8], esi
    mov     [rsp + 16], rdx

    call    sys_clock_ns
    mov     [rsp + 0], rax

    ; Use rank 1 Async CE (peer GPU writes straight into serving GPU HBM2 over NVLink!)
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
    je      .mvr_flush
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

.mvr_flush:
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

    ; Restore GDN ping-pong parity and optional RNG state
    mov     eax, [r12 + MGS_CONV_PARITY]
    mov     [rel g_conv_parity], eax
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

    add     rsp, 24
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
    add     rsp, 24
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
; Live TP=1 silicon verification:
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

    ; Deliberately corrupt G_ST_VA + g_tp1_st_va + flip g_conv_parity + clobber rng
    xor     edi, edi
    call    gpu_set_active
    lea     rax, [rel g_dev]
    mov     rdi, [rax + G_ST_VA]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    mov     rdi, [rel g_tp1_st_va]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    xor     dword [rel g_conv_parity], 1
    mov     qword [rsp + 32], 0
    mov     qword [rsp + 40], 0

    ; Restore slot 0 (GDN_ONLY) from peer GPU over NVLink
    xor     edi, edi
    xor     esi, esi
    lea     rdx, [rsp + 32]
    call    mg_vault_restore
    test    rax, rax
    js      .mgb_fail
    mov     [rsp + 24], rax                     ; gdn restore_ns

    ; Verify RNG state restored bit-exact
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
    mov     rdi, rax
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (20 * 512)
    call    gpu_dma_copy
    mov     rdi, r14
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (20 * 512)
    call    gpu_dma_copy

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
