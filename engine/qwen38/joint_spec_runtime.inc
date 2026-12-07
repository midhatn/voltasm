; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; joint_spec_runtime.inc - Multi-Slot Joint Speculative Verify (Phase-1)
;   U in {2, 3, 4} x R in {8, 5, 4} on existing BN=16 HMMA.884 tile (0 new SASS!)
;   - Independent per-slot Mechanism-D logs (22.5 MiB/extra-slot/GPU) + flush
;   - Independent per-slot 5L DFlash2 W=2048 KV rings (20.0 MiB/extra-slot/GPU)
;   - Shared 25 MiB DF2_TAP_OFF via k_nvlink_ar_f16_res_rmsnorm_b8_sm70 on [5,19,33,47,61]
;   - Post-verify position advance (g_pbt_slot_pos[s] += a_s) & fail-closed VRAM gate
;   - Per-slot k_rope64_mod_fp64_sm70 helper fixing pbt_build_graph for L > 4096
;   - Supports %define JSPEC_PURE_ONLY for zero-GPU native x86-64 unit testing
; ============================================================================
%ifndef JOINT_SPEC_RUNTIME_INC
%define JOINT_SPEC_RUNTIME_INC

%define JSPEC_MIN_SLOTS             2
%define JSPEC_MAX_SLOTS             4
%define JSPEC_MAX_DRAFT_R           8
%define JSPEC_MAX_BTOT              16
%define JSPEC_RING_BYTES            0x1400000           ; 20.0 MiB (5L K+V, W=2048)
%define JSPEC_MECHD_BYTES           0x1680000           ; 22.5 MiB (48 * 0x78000)
%define JSPEC_EXTRA_SLOT_BYTES      0x2A80000           ; 42.5 MiB/extra-slot/GPU
%define JSPEC_TAP_STRIDE_B          51200               ; 12800 * 4 B/row
%define JSPEC_TAP_SLAB_BYTES        0x1900000           ; 25.0 MiB shared tap slab
%define JSPEC_BASE_DF2_NO_KV_MIB    12599               ; 12668 - 68 KV(4K) - 1 RoPE(4K)
%define JSPEC_EMBED_HOST_SAVE_B     1309032448          ; 155200*8448 - 2 MiB UVM PTE
%define JSPEC_KV_Q8_B_PER_TOK       17408               ; 16 * 1088 B/tok/slot/GPU
%define JSPEC_ROPE_B_PER_TOK        256                 ; 2 * 32 * 4 B/tok/GPU
%define JSPEC_MAX_SEQ_CAP           1048576             ; overflow guard
%define JSPEC_SAFE_VRAM_MIB_ECC_OFF 15767               ; 16384 - 617 MiB safe margin
%define JSPEC_SAFE_VRAM_MIB_ECC_ON  14743               ; 15360 - 617 MiB safe margin
%define JSPEC_HUGEPAGE_2M_MASK      0x1FFFFF
%define JSPEC_META_SIZE             32                  ; shift 5
%define JSPEC_META_PREV_A           0
%define JSPEC_META_LOG_SLOT         4
%define JSPEC_META_N_CTX            8
%define JSPEC_META_CTX_POS0         12
%define JSPEC_META_CTX_LEN          16
%define JSPEC_META_ANCHOR           20
%define JSPEC_META_ROW_OFF          24
%define JSPEC_META_ACTIVE           28
%define JSPEC_MAX_DRF_PATCHES       32
%define JSPEC_MAX_ING_PATCHES       16
%define JSPEC_MIN_DRF_PATCHES       12                  ; 2 (P2A) + 5*2 (5L SWA)
%define JSPEC_MIN_ING_PATCHES       2                   ; K + V ring write
%define JSPEC_BENCH_MAX_TOK         255                 ; +1 post-flush parity tok
%define JSPEC_BENCH_MAX_PLEN        64
%define JSPEC_BENCH_DEF_TOK         32

%ifdef JSPEC_PURE_ONLY
%ifndef ST_TOTAL_BYTES
%define ST_TOTAL_BYTES              0x5000000
%endif
%ifndef PBT_QMD_ARENA_BYTES
%define PBT_QMD_ARENA_BYTES         0x400000
%endif
%ifndef DF2_TAP_OFF
%define DF2_TAP_OFF                 0x1400000
%endif
%ifndef DF2_MECHD_OFF
%define DF2_MECHD_OFF               0x2D00000
%endif
%ifndef MECHD_LAYER_STRIDE
%define MECHD_LAYER_STRIDE          0x78000
%endif
%ifndef QSLOT_STRIDE
%define QSLOT_STRIDE                0x400
%endif
%ifndef QSLOT_CBUF_OFF
%define QSLOT_CBUF_OFF              0x100
%endif
%ifndef QMD_DW5_INV_CONST
%define QMD_DW5_INV_CONST           0x80000000
%endif
%ifndef QMD_DW33_CBUF0_INV
%define QMD_DW33_CBUF0_INV          0x00040000
%endif
%endif ; JSPEC_PURE_ONLY

global jspec_default_width, jspec_is_tap_layer
global jspec_slot_ring_offset, jspec_slot_mechd_offset
global jspec_check_vram_admission, jspec_pack_slot_plan
global jspec_greedy_accept_u32, jspec_commit_slot_meta
global jspec_scan_qmd_ring_refs

%ifndef JSPEC_PURE_ONLY
global g_bench_jspec, g_jspec_inited, g_jspec_max_slots, g_jspec_build_mode
global q38_jspec_preflight_init, q38_jspec_init, q38_jspec_shutdown
global q38_jspec_bind_df2_slot, q38_jspec_begin_slot, q38_jspec_flush_slot
global q38_jspec_step, q38_run_bench_joint_spec
global q38_jspec_get_slot_pos, q38_jspec_drain_all_taps, q38_jspec_deactivate_slot
global q38_jspec_zero_slot_ring, q38_jspec_copy_ring_from_slot0
global q38_jspec_finish_stage0_slot, q38_jspec_init_ragged_slot
global q38_jspec_prefill_ragged_chunk
extern gg_encode_prompt, gpu_free
%endif

section .text

; ----------------------------------------------------------------------------
; Pure x86-64 helpers (also runnable standalone under JSPEC_PURE_ONLY)
; ----------------------------------------------------------------------------

; jspec_default_width(edi = u_slots) -> eax = R (2->8, 3->5, 4->4, else 0)
jspec_default_width:
    cmp     edi, 2
    jne     .jdw_3
    mov     eax, 8
    ret
.jdw_3:
    cmp     edi, 3
    jne     .jdw_4
    mov     eax, 5
    ret
.jdw_4:
    cmp     edi, 4
    jne     .jdw_bad
    mov     eax, 4
    ret
.jdw_bad:
    xor     eax, eax
    ret

; jspec_is_tap_layer(edi = layer_idx) -> eax = 1 if in {5, 19, 33, 47, 61} else 0
jspec_is_tap_layer:
    cmp     edi, 5
    je      .jtl_yes
    cmp     edi, 19
    je      .jtl_yes
    cmp     edi, 33
    je      .jtl_yes
    cmp     edi, 47
    je      .jtl_yes
    cmp     edi, 61
    je      .jtl_yes
    xor     eax, eax
    ret
.jtl_yes:
    mov     eax, 1
    ret

; jspec_slot_ring_offset(edi = slot_id) -> rax = byte offset within slot base slab
;   slot 0: relative to G_DF2_AUX_VA (0)
;   slot s >= 1: relative to g_jspec_slab_va ((s - 1) * JSPEC_EXTRA_SLOT_BYTES)
jspec_slot_ring_offset:
    test    edi, edi
    jnz     .jro_gt0
    xor     eax, eax
    ret
.jro_gt0:
    mov     eax, edi
    dec     rax
    imul    rax, JSPEC_EXTRA_SLOT_BYTES
    ret

; jspec_slot_mechd_offset(edi = slot_id, esi = gdn_idx) -> rax = byte offset within base slab
;   slot 0: relative to G_DF2_AUX_VA (DF2_MECHD_OFF + gdn_idx * MECHD_LAYER_STRIDE)
;   slot s >= 1: relative to g_jspec_slab_va ((s-1)*EXTRA + RING + gdn_idx * MECHD_LAYER_STRIDE)
jspec_slot_mechd_offset:
    mov     ecx, esi
    imul    rcx, MECHD_LAYER_STRIDE
    test    edi, edi
    jnz     .jmo_gt0
    lea     rax, [rcx + DF2_MECHD_OFF]
    ret
.jmo_gt0:
    mov     eax, edi
    dec     rax
    imul    rax, JSPEC_EXTRA_SLOT_BYTES
    add     rax, JSPEC_RING_BYTES
    add     rax, rcx
    ret

; jspec_check_vram_admission(edi = u_spec, esi = b_max, edx = max_seq,
;                            ecx = embed_host, r8d = safe_ceiling_mib,
;                            r9 = out_est_mib_u64_or_0) -> eax = 0 OK / -1 reject
jspec_check_vram_admission:
    cmp     edi, JSPEC_MIN_SLOTS
    jb      .jva_rej
    cmp     edi, JSPEC_MAX_SLOTS
    ja      .jva_rej
    cmp     esi, edi
    jb      .jva_rej
    cmp     esi, 16
    ja      .jva_rej
    test    edx, edx
    jz      .jva_rej
    cmp     edx, JSPEC_MAX_SEQ_CAP
    ja      .jva_rej
    test    r8d, r8d
    jz      .jva_rej

    ; Base Diamond + DFlash2 excl. Slot-0 KV & RoPE (12,599 MiB)
    mov     rax, JSPEC_BASE_DF2_NO_KV_MIB
    shl     rax, 20
    test    ecx, ecx
    jz      .jva_no_eh
    mov     r10, JSPEC_EMBED_HOST_SAVE_B
    sub     rax, r10
.jva_no_eh:
    add     rax, PBT_QMD_ARENA_BYTES

    ; (b_max - 1) * ST_TOTAL_BYTES (80 MiB/slot)
    mov     r10d, esi
    dec     r10
    imul    r10, ST_TOTAL_BYTES
    add     rax, r10

    ; round_up_2m((u_spec - 1) * 42.5 MiB) matching nvrm 2 MiB huge pages
    mov     r10d, edi
    dec     r10
    imul    r10, JSPEC_EXTRA_SLOT_BYTES
    add     r10, JSPEC_HUGEPAGE_2M_MASK
    and     r10, ~JSPEC_HUGEPAGE_2M_MASK
    add     rax, r10

    ; b_max * max_seq * 17,408 B (Q8_0_64 KV across all slots)
    mov     r10d, esi
    mov     r11d, edx
    imul    r10, r11
    imul    r10, JSPEC_KV_Q8_B_PER_TOK
    add     rax, r10

    ; Shared G_ROPE_VA: max_seq * 256 B + 256 B inv_freq_f64
    shl     r11, 8
    add     r11, 256
    add     rax, r11

    ; Output ceil(total / 1 MiB) if caller provided pointer
    test    r9, r9
    jz      .jva_no_out
    lea     r10, [rax + 0xFFFFF]
    shr     r10, 20
    mov     [r9], r10
.jva_no_out:
    mov     r10d, r8d
    shl     r10, 20
    cmp     rax, r10
    ja      .jva_rej
    xor     eax, eax
    ret
.jva_rej:
    mov     eax, -1
    ret

; jspec_pack_slot_plan(rdi = slot_ids_u32, rsi = r_per_slot_u32, edx = n_active,
;                      ecx = max_slots, r8 = out_row_offs_u32_or_0) -> eax = B_tot / -1
jspec_pack_slot_plan:
    test    edx, edx
    jz      .jpp_bad
    cmp     edx, JSPEC_MAX_SLOTS
    ja      .jpp_bad
    cmp     ecx, JSPEC_MAX_SLOTS
    ja      .jpp_bad
    xor     eax, eax                        ; b_tot
    xor     r9d, r9d                        ; seen_mask
    xor     r10d, r10d                      ; i
.jpp_lp:
    cmp     r10d, edx
    jae     .jpp_done
    mov     r11d, [rdi + r10*4]             ; slot_id
    cmp     r11d, ecx
    jae     .jpp_bad
    bts     r9d, r11d
    jc      .jpp_bad                        ; duplicate slot_id!
    mov     r11d, [rsi + r10*4]             ; r_s
    test    r11d, r11d
    jz      .jpp_bad
    cmp     r11d, JSPEC_MAX_DRAFT_R
    ja      .jpp_bad
    test    r8, r8
    jz      .jpp_no_off
    mov     [r8 + r10*4], eax
.jpp_no_off:
    add     eax, r11d
    cmp     eax, JSPEC_MAX_BTOT
    ja      .jpp_bad
    inc     r10d
    jmp     .jpp_lp
.jpp_done:
    ret
.jpp_bad:
    mov     eax, -1
    ret

; jspec_greedy_accept_u32(rdi = verify_ids, rsi = target_toks, edx = r_s,
;                         ecx = max_commit) -> eax = a_s (0..min(r_s, max_commit))
jspec_greedy_accept_u32:
    mov     eax, edx
    cmp     eax, ecx
    jle     .jga_lim
    mov     eax, ecx
.jga_lim:
    test    eax, eax
    jle     .jga_zero
    xor     r8d, r8d                        ; j = 0
.jga_lp:
    lea     r9d, [r8d + 1]                  ; a = j + 1
    cmp     r9d, eax
    jge     .jga_ret_a
    mov     r10d, [rsi + r8*4]              ; target_toks[j]
    cmp     r10d, [rdi + r9*4]              ; == verify_ids[j + 1]?
    jne     .jga_ret_a
    mov     r8d, r9d
    jmp     .jga_lp
.jga_ret_a:
    mov     eax, r9d
    ret
.jga_zero:
    xor     eax, eax
    ret

; jspec_commit_slot_meta(rdi = JSpecSlotMeta*, rsi = u32* slot_pos, edx = a_s,
;                        ecx = new_anchor, r8d = row_off) -> eax = new_pos
;   Strictly POST-verify position advance & Mechanism-D ping-pong toggle!
jspec_commit_slot_meta:
    mov     r9d, [rsi]                      ; pos0
    lea     eax, [r9d + edx]                ; new_pos = pos0 + a_s
    mov     [rsi], eax
    mov     [rdi + JSPEC_META_PREV_A], edx
    xor     dword [rdi + JSPEC_META_LOG_SLOT], 1
    mov     [rdi + JSPEC_META_N_CTX], edx
    mov     [rdi + JSPEC_META_CTX_POS0], r9d
    mov     [rdi + JSPEC_META_CTX_LEN], eax
    mov     [rdi + JSPEC_META_ANCHOR], ecx
    mov     [rdi + JSPEC_META_ROW_OFF], r8d
    ret

; jspec_scan_qmd_ring_refs(rdi = first_qmd, rsi = last_qmd, rdx = aux0_va,
;                          rcx = out_patches_16b, r8d = max_patches,
;                          r9d = mark_inv_const) -> eax = count / -1
jspec_scan_qmd_ring_refs:
    test    rdi, rdi
    jz      .jsq_bad
    cmp     rsi, rdi
    jb      .jsq_bad
    mov     rax, rsi
    sub     rax, rdi
    test    rax, (QSLOT_STRIDE - 1)
    jnz     .jsq_bad
    push    rbx
    push    rbp
    xor     eax, eax                        ; count
.jsq_qlp:
    cmp     rdi, rsi
    ja      .jsq_ok
    mov     r10d, 0x160
    xor     ebp, ebp                        ; touched flag
.jsq_flp:
    cmp     r10d, 0x200
    jae     .jsq_qnx
    lea     r11, [rdi + QSLOT_CBUF_OFF + r10]
    mov     rbx, [r11]
    sub     rbx, rdx
    cmp     rbx, JSPEC_RING_BYTES
    jae     .jsq_fnx
    cmp     eax, r8d
    jae     .jsq_bad_pop
    mov     rbp, rax
    shl     rbp, 4
    mov     [rcx + rbp + 0], r11            ; field_va
    mov     [rcx + rbp + 8], rbx            ; rel_off in [0, 20 MiB)
    inc     eax
    mov     ebp, 1
.jsq_fnx:
    add     r10d, 8
    jmp     .jsq_flp
.jsq_qnx:
    test    ebp, ebp
    jz      .jsq_step
    test    r9d, r9d
    jz      .jsq_step
    or      dword [rdi + 5*4],  QMD_DW5_INV_CONST
    or      dword [rdi + 33*4], QMD_DW33_CBUF0_INV
.jsq_step:
    add     rdi, QSLOT_STRIDE
    jmp     .jsq_qlp
.jsq_ok:
    pop     rbp
    pop     rbx
    ret
.jsq_bad_pop:
    pop     rbp
    pop     rbx
.jsq_bad:
    mov     eax, -1
    ret

%ifndef JSPEC_PURE_ONLY

section .rodata
align 8
js_d_1e6:       dq 1.0e6
js_d_1e9:       dq 1.0e9
m_js_need_df2:  db "[ERR] --bench-joint-spec requires --dflash2 <df2_dir|gguf>", 10, 0
m_js_no_df2r:   db "[ERR] Joint speculative verify is incompatible with --df2-retrieve (Phase-1 uses single shared far-KV ring)", 10, 0
m_js_vram_err1: db "[ERR] Joint speculative verify VRAM admission failed: est ", 0
m_js_vram_err2: db " MiB/GPU > safe ceiling ", 0
m_js_vram_err3: db " MiB/GPU (use --embed-host or lower --max-seq)", 10, 0
m_js_scan_err:  db "[ERR] JointSpec: unexpected DFlash2 graph ring/tap layout", 10, 0
m_js_oom_err:   db "[ERR] JointSpec: gpu_alloc failed for extra slot ring+MechD slab", 10, 0
m_js_init1:     db "[JointSpec] init U=", 0
m_js_init2:     db " R=", 0
m_js_init3:     db " slab=", 0
m_js_init4:     db " MiB/GPU (est=", 0
m_js_init5:     db "/", 0
m_js_init6:     db " MiB) ring_refs ing=", 0
m_js_init7:     db " drf=", 0
m_js_init8:     db "+1", 10, 0
m_js_hdr1:      db "[JointSpec] Bench U=", 0
m_js_hdr2:      db " R=", 0
m_js_hdr3:      db " B_tot=", 0
m_js_hdr4:      db " n_gen=", 0
m_js_hdr5:      db "/slot max_seq=", 0
m_js_hdr6:      db " rope_fp64=", 0
m_js_nl:        db 10, 0
m_js_sl1:       db "  slot ", 0
m_js_sl2:       db ": parity=", 0
m_js_sl3:       db " plen=", 0
m_js_sl4:       db " steps=", 0
m_js_sl5:       db " mean_tau=", 0
m_js_sl6:       db " tok/s=", 0
m_js_mm1:       db "  [MISMATCH] slot=", 0
m_js_mm2:       db " idx=", 0
m_js_mm3:       db " got=", 0
m_js_mm4:       db " exp=", 0
m_js_agg1:      db "[JointSpec] AGG: ", 0
m_js_agg2:      db " toks in ", 0
m_js_agg3:      db " ms = ", 0
m_js_agg4:      db " tok/s (", 0
m_js_agg5:      db " tok/s/slot) | steps=", 0
m_js_agg6:      db " mean_tau=", 0
m_js_agg7:      db " | draft=", 0
m_js_agg8:      db " ms/step verify=", 0
m_js_agg9:      db " ms/step | ref_b1=", 0
m_js_agg10:     db " tok/s | parity=", 0
m_js_agg11:     db " flush=", 0
m_js_pass:      db " [PASS]", 10, 0
m_js_fail:      db " [FAIL]", 10, 0

m_js_p0:        db "The capital city of France is Paris, which is famous for", 0
m_js_p1:        db "def fibonacci(n):", 10, "    if n <= 1:", 10, "        return n", 10, "    return", 0
m_js_p2:        db "To prove that the square root of 2 is irrational, suppose", 0
m_js_p3:        db "In parallel GPU decoding, high-bandwidth memory improves throughput because", 0
align 8
js_prompt_strs: dq m_js_p0, m_js_p1, m_js_p2, m_js_p3

; Fallback distinct 8-token IDs if no tokenizer is loaded
align 4
js_fallback_toks:
    dd 760, 6722, 315, 9625, 374, 220, 15, 13
    dd 750, 420, 320, 77, 8, 25, 198, 262
    dd 1249, 10296, 429, 279, 8991, 3578, 315, 220
    dd 641, 12194, 498, 646, 1477, 279, 5022, 1606

section .bss
alignb 64
g_bench_jspec:          resd 1              ; 0=off, 2..4=U slots
g_jspec_inited:         resd 1
g_jspec_max_slots:      resd 1
g_jspec_build_mode:     resd 1              ; 1 during joint-spec ragged verify
g_jspec_est_mib:        resq 1
g_jspec_slab_bytes:     resq 1
g_jspec_slab_va:        resq 2              ; per-rank (U-1)*42.5 MiB (2M-aligned)
g_jspec_slab_hmem:      resd 2
g_jspec_ing_cnt:        resd 2
g_jspec_drf_cnt:        resd 2
g_jspec_tap_cbuf_off:   resd 1              ; 0x170 (df2_mode=0) or 0x168 (df2_mode!=0)
alignb 64
g_jspec_ing_patches:    resb (2 * JSPEC_MAX_ING_PATCHES * 16)
g_jspec_drf_patches:    resb (2 * JSPEC_MAX_DRF_PATCHES * 16)
alignb 64
g_jspec_meta:           resb (JSPEC_MAX_SLOTS * JSPEC_META_SIZE)
g_jspec_steps:          resq 1
g_jspec_acc_total:      resq 1
g_jspec_draft_ns:       resq 1
g_jspec_verify_ns:      resq 1
g_jspec_packed_toks:    resd JSPEC_MAX_BTOT
g_jspec_target_toks:    resd JSPEC_MAX_BTOT
alignb 64
g_jspec_b_prompts:      resd (JSPEC_MAX_SLOTS * JSPEC_BENCH_MAX_PLEN)
g_jspec_b_plens:        resd JSPEC_MAX_SLOTS
g_jspec_b_ref:          resd (JSPEC_MAX_SLOTS * (JSPEC_BENCH_MAX_TOK + 1))
g_jspec_b_gen:          resd (JSPEC_MAX_SLOTS * (JSPEC_BENCH_MAX_TOK + 1))
g_jspec_b_gcnt:         resd JSPEC_MAX_SLOTS
g_jspec_b_ssteps:       resd JSPEC_MAX_SLOTS
g_jspec_b_sacc:         resd JSPEC_MAX_SLOTS
g_jspec_b_acctoks:      resd (JSPEC_MAX_SLOTS * JSPEC_MAX_DRAFT_R)

section .text

; jspec_slot_ring_va(edi = rank, esi = slot_id) -> rax
jspec_slot_ring_va:
    push    rcx
    test    esi, esi
    jnz     .jsrv_gt0
    mov     eax, edi
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    mov     rax, [rcx + rax + G_DF2_AUX_VA]
    pop     rcx
    ret
.jsrv_gt0:
    mov     eax, esi
    dec     rax
    imul    rax, JSPEC_EXTRA_SLOT_BYTES
    lea     rcx, [rel g_jspec_slab_va]
    add     rax, [rcx + rdi*8]
    pop     rcx
    ret

; jspec_slot_mechd_va(edi = rank, esi = slot_id, edx = gdn_idx) -> rax
jspec_slot_mechd_va:
    push    rcx
    push    r8
    mov     r8d, edx
    imul    r8, MECHD_LAYER_STRIDE
    test    esi, esi
    jnz     .jsmv_gt0
    mov     eax, edi
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    mov     rax, [rcx + rax + G_DF2_AUX_VA]
    add     rax, DF2_MECHD_OFF
    add     rax, r8
    pop     r8
    pop     rcx
    ret
.jsmv_gt0:
    mov     eax, esi
    dec     rax
    imul    rax, JSPEC_EXTRA_SLOT_BYTES
    add     rax, JSPEC_RING_BYTES
    add     rax, r8
    lea     rcx, [rel g_jspec_slab_va]
    add     rax, [rcx + rdi*8]
    pop     r8
    pop     rcx
    ret

; pbt_emit_rope_fp64_slots(rdi = slot_ids, rsi = k_per_slot, edx = n_active)
;   Expects r12 = dev_ptr, r13d = rank (from pbt_build_graph). Emits Mode-B
;   k_rope64_mod_fp64_sm70 (flags=1) once per (slot, sub_chunk <= 8) for L > 4096.
pbt_emit_rope_fp64_slots:
    push    rbx
    push    rbp
    push    r14
    push    r15
    sub     rsp, 40                         ; 4*8 + 8 + 40 = 80 (16B aligned)
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    mov     dword [rsp + 20], 0             ; s_idx
.prfs_sl:
    mov     ebx, [rsp + 20]
    cmp     ebx, [rsp + 16]
    jae     .prfs_dn
    mov     rax, [rsp + 0]
    mov     r15d, [rax + rbx*4]             ; slot_id
    mov     rax, [rsp + 8]
    mov     eax, [rax + rbx*4]              ; rem_k
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0             ; sub_idx
.prfs_sub:
    mov     ebp, [rsp + 24]
    test    ebp, ebp
    jle     .prfs_nx
    cmp     ebp, 8
    jbe     .prfs_ck
    mov     ebp, 8
.prfs_ck:
    mov     edi, r13d
    mov     esi, r15d
    call    pbt_slot_st_va
    mov     r14d, [rsp + 28]
    shl     r14, 6
    lea     r14, [rax + ST_SLOT_STATE_OFF + r14]
    PBT_Q   k_rope64_mod_fp64_sm70, 1, ebp, 32, 32, 0
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     r8, [r12 + G_ROPE_VA]
    mov     r9, r8
    add     r9, [rel g_rope_invf_off]
    mov     [rdx + 0x170], r9               ; inv_freq_f64_va
    mov     [rdx + 0x178], r8               ; cos_out_va
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x180], r8               ; sin_out_va
    mov     [rdx + 0x188], r14              ; slot sub-chunk state_va
    mov     dword [rdx + 0x190], 0
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 1
    mov     dword [rdx + 0x19c], 256
    mov     dword [rdx + 0x1a0], 0
    mov     dword [rdx + 0x1a4], 1          ; flags = 1 (absolute pos in G_ROPE_VA)
    sub     [rsp + 24], ebp
    inc     dword [rsp + 28]
    jmp     .prfs_sub
.prfs_nx:
    inc     dword [rsp + 20]
    jmp     .prfs_sl
.prfs_dn:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret

; pbt_emit_ar2_tap_qmd(edi = B_tot, rsi = peer_dev, rdx = layer_slots)
;   Expects r12 = dev_ptr, r13d = rank, r14d = layer (in {5, 19, 33, 47, 61}).
;   Emits k_nvlink_ar_f16_res_rmsnorm_b8_sm70 on BOTH ranks for FP32 symmetry.
pbt_emit_ar2_tap_qmd:
    push    rbx
    push    rbp
    push    r15
    sub     rsp, 32                         ; 3*8 + 8 + 32 = 64 (16B aligned)
    mov     ebx, edi
    mov     rbp, rsi
    mov     r15, rdx
    PBT_Q   k_nvlink_ar_f16_res_rmsnorm_b8_sm70, ebx, 1, 512, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rbp + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [r15 + 256 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rbp + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    lea     ecx, [r14d*2 + 2]
    mov     [rdx + 0x1a8], ecx
    mov     [rsp + 0], rdx
    mov     edi, r14d
    mov     esi, r13d
    call    df2_tap_info
    mov     r8, rax
    mov     r9d, edx
    mov     rdx, [rsp + 0]
    mov     [rdx + 0x1b0], r8
    mov     [rdx + 0x1b8], r9d
    xor     ecx, ecx
    test    r9d, r9d
    jz      .pat_st0
    mov     ecx, JSPEC_TAP_STRIDE_B
.pat_st0:
    mov     [rdx + 0x1bc], ecx
    add     rsp, 32
    pop     r15
    pop     rbp
    pop     rbx
    ret

; q38_jspec_validate_ragged(rdi = slot_ids, rsi = k_per_slot, edx = n_active) -> eax = 0 / -1
q38_jspec_validate_ragged:
    cmp     dword [rel g_jspec_inited], 0
    je      .jvr_bad
    mov     ecx, [rel g_jspec_max_slots]
    xor     r8d, r8d
    call    jspec_pack_slot_plan
    test    eax, eax
    js      .jvr_bad
    xor     eax, eax
    ret
.jvr_bad:
    mov     eax, -1
    ret

; q38_jspec_preflight_init() -> eax = 0 OK / -1 reject (BEFORE q38_batch_init_engine!)
q38_jspec_preflight_init:
    push    rbx
    cmp     dword [rel df2_enabled], 0
    jne     .jpi_df2_ok
    lea     rdi, [rel m_js_need_df2]
    call    sys_write_str
    jmp     .jpi_bad
.jpi_df2_ok:
    cmp     dword [rel g_df2_ret_cap], 0
    je      .jpi_ret_ok
    lea     rdi, [rel m_js_no_df2r]
    call    sys_write_str
    jmp     .jpi_bad
.jpi_ret_ok:
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .jpi_need_dia
    cmp     dword [rel g_kv_q8], 0
    jne     .jpi_dia_ok
.jpi_need_dia:
    lea     rdi, [rel m_pbt_need_dia]
    call    sys_write_str
    jmp     .jpi_bad
.jpi_dia_ok:
    mov     edi, [rel g_bench_jspec]
    mov     esi, [rel g_batch_max]
    cmp     esi, edi
    jae     .jpi_bm_ok
    mov     esi, edi
    mov     [rel g_batch_max], esi
.jpi_bm_ok:
    mov     edx, [rel g_max_seq]
    mov     ecx, [rel g_embed_host]
    mov     r8d, JSPEC_SAFE_VRAM_MIB_ECC_OFF
    lea     r9,  [rel g_jspec_est_mib]
    call    jspec_check_vram_admission
    test    eax, eax
    jns     .jpi_ok
    lea     rdi, [rel m_js_vram_err1]
    call    sys_write_str
    mov     rdi, [rel g_jspec_est_mib]
    call    sys_print_u64
    lea     rdi, [rel m_js_vram_err2]
    call    sys_write_str
    mov     edi, JSPEC_SAFE_VRAM_MIB_ECC_OFF
    call    sys_print_u64
    lea     rdi, [rel m_js_vram_err3]
    call    sys_write_str
.jpi_bad:
    mov     eax, -1
    pop     rbx
    ret
.jpi_ok:
    xor     eax, eax
    pop     rbx
    ret

; q38_jspec_init(edi = u_slots) -> eax = 0 OK / -1 err
q38_jspec_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16                         ; 5*8 + 8 + 16 = 64 (16B aligned)
    mov     r13d, edi

    cmp     dword [rel g_jspec_inited], 0
    je      .jsi_go
    cmp     r13d, [rel g_jspec_max_slots]
    jbe     .jsi_ok
    jmp     .jsi_fail
.jsi_go:
    cmp     dword [rel df2_enabled], 0
    je      .jsi_need_df2
    cmp     dword [rel g_df2_ret_cap], 0
    jne     .jsi_no_df2r
    cmp     dword [rel g_pbt_inited], 0
    je      .jsi_fail

    mov     edi, r13d
    mov     esi, [rel g_batch_max]
    mov     edx, [rel g_max_seq]
    mov     ecx, [rel g_embed_host]
    mov     r8d, JSPEC_SAFE_VRAM_MIB_ECC_OFF
    lea     r9,  [rel g_jspec_est_mib]
    call    jspec_check_vram_admission
    test    eax, eax
    js      .jsi_vram_fail

    ; Determine df2_draft_graph QMD 0 tap src_f32_va cbuf0 offset
    mov     eax, 0x170
    cmp     dword [rel df2_mode], 0
    je      .jsi_toff_ok
    mov     eax, 0x168
.jsi_toff_ok:
    mov     [rel g_jspec_tap_cbuf_off], eax

    ; Scan df2_ingest_graph & df2_draft_graph ring ptrs once and mark INV_CONST
    xor     r12d, r12d
.jsi_sc_lp:
    mov     rax, r12
    imul    rax, G_STRIDE
    lea     rbp, [rel g_dev]
    add     rbp, rax
    mov     rbx, [rbp + G_DF2_AUX_VA]

    ; Verify G_DF2_DRF_FIRST tap ptr == aux0 + DF2_TAP_OFF
    mov     rdi, [rbp + G_DF2_DRF_FIRST]
    test    rdi, rdi
    jz      .jsi_scan_fail
    mov     ecx, [rel g_jspec_tap_cbuf_off]
    lea     rax, [rbx + DF2_TAP_OFF]
    cmp     [rdi + QSLOT_CBUF_OFF + rcx], rax
    jne     .jsi_scan_fail
    or      dword [rdi + 5*4],  QMD_DW5_INV_CONST
    or      dword [rdi + 33*4], QMD_DW33_CBUF0_INV

    ; Scan df2_ingest_graph
    mov     rdi, [rbp + G_DF2_ING_FIRST]
    mov     rsi, [rbp + G_DF2_ING_LAST]
    mov     rdx, rbx
    mov     rax, r12
    imul    rax, (JSPEC_MAX_ING_PATCHES * 16)
    lea     rcx, [rel g_jspec_ing_patches]
    add     rcx, rax
    mov     r8d, JSPEC_MAX_ING_PATCHES
    mov     r9d, 1
    call    jspec_scan_qmd_ring_refs
    cmp     eax, JSPEC_MIN_ING_PATCHES
    jl      .jsi_scan_fail
    lea     rcx, [rel g_jspec_ing_cnt]
    mov     [rcx + r12*4], eax

    ; Scan df2_draft_graph
    mov     rdi, [rbp + G_DF2_DRF_FIRST]
    mov     rsi, [rbp + G_DF2_DRF_LAST]
    mov     rdx, rbx
    mov     rax, r12
    imul    rax, (JSPEC_MAX_DRF_PATCHES * 16)
    lea     rcx, [rel g_jspec_drf_patches]
    add     rcx, rax
    mov     r8d, JSPEC_MAX_DRF_PATCHES
    mov     r9d, 1
    call    jspec_scan_qmd_ring_refs
    cmp     eax, JSPEC_MIN_DRF_PATCHES
    jl      .jsi_scan_fail
    lea     rcx, [rel g_jspec_drf_cnt]
    mov     [rcx + r12*4], eax

    ; Mark all 48 q38_gdn_flush_graph QMDs INV_CONST once
    mov     rdi, [rbp + G_DF2_FLS_FIRST]
    test    rdi, rdi
    jz      .jsi_scan_fail
    xor     ecx, ecx
.jsi_fls_inv:
    or      dword [rdi + 5*4],  QMD_DW5_INV_CONST
    or      dword [rdi + 33*4], QMD_DW33_CBUF0_INV
    add     rdi, QSLOT_STRIDE
    inc     ecx
    cmp     ecx, 48
    jl      .jsi_fls_inv

    inc     r12d
    cmp     r12d, 2
    jl      .jsi_sc_lp

    ; Zero 16 MiB staging once before zeroing allocated slabs
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (16 << 20) / 8
    rep     stosq
    sfence

    ; Compute 2 MiB-aligned slab size: round_up_2m((U - 1) * 42.5 MiB)
    lea     r14, [r13 - 1]
    imul    r14, JSPEC_EXTRA_SLOT_BYTES
    add     r14, JSPEC_HUGEPAGE_2M_MASK
    and     r14, ~JSPEC_HUGEPAGE_2M_MASK
    mov     [rel g_jspec_slab_bytes], r14

    xor     r12d, r12d
.jsi_al_lp:
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, r14
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .jsi_oom
    lea     rcx, [rel g_jspec_slab_va]
    mov     [rcx + r12*8], rax
    lea     rcx, [rel g_jspec_slab_hmem]
    mov     [rcx + r12*4], edx

    ; Zero slab in <= 16 MiB chunks
    mov     rbx, rax
    mov     rbp, r14
.jsi_z_lp:
    test    rbp, rbp
    jz      .jsi_z_dn
    mov     rdx, rbp
    cmp     rdx, (16 << 20)
    jbe     .jsi_z_ck
    mov     rdx, (16 << 20)
.jsi_z_ck:
    mov     [rsp + 0], rdx
    mov     rdi, rbx
    mov     rsi, [rel g_zero_stage]
    call    gpu_dma_copy
    mov     rdx, [rsp + 0]
    add     rbx, rdx
    sub     rbp, rdx
    jmp     .jsi_z_lp
.jsi_z_dn:
    inc     r12d
    cmp     r12d, 2
    jl      .jsi_al_lp

    ; Zero metadata table
    cld
    lea     rdi, [rel g_jspec_meta]
    xor     eax, eax
    mov     rcx, (JSPEC_MAX_SLOTS * JSPEC_META_SIZE) / 8
    rep     stosq
    mov     [rel g_jspec_max_slots], r13d
    mov     dword [rel g_jspec_inited], 1

    lea     rdi, [rel m_js_init1]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel m_js_init2]
    call    sys_write_str
    mov     edi, r13d
    call    jspec_default_width
    mov     edi, eax
    call    sys_print_u64
    lea     rdi, [rel m_js_init3]
    call    sys_write_str
    mov     rdi, r14
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel m_js_init4]
    call    sys_write_str
    mov     rdi, [rel g_jspec_est_mib]
    call    sys_print_u64
    lea     rdi, [rel m_js_init5]
    call    sys_write_str
    mov     edi, JSPEC_SAFE_VRAM_MIB_ECC_OFF
    call    sys_print_u64
    lea     rdi, [rel m_js_init6]
    call    sys_write_str
    mov     edi, [rel g_jspec_ing_cnt]
    call    sys_print_u64
    lea     rdi, [rel m_js_init7]
    call    sys_write_str
    mov     edi, [rel g_jspec_drf_cnt]
    call    sys_print_u64
    lea     rdi, [rel m_js_init8]
    call    sys_write_str
.jsi_ok:
    xor     eax, eax
    jmp     .jsi_ret
.jsi_need_df2:
    lea     rdi, [rel m_js_need_df2]
    call    sys_write_str
    jmp     .jsi_fail
.jsi_no_df2r:
    lea     rdi, [rel m_js_no_df2r]
    call    sys_write_str
    jmp     .jsi_fail
.jsi_vram_fail:
    lea     rdi, [rel m_js_vram_err1]
    call    sys_write_str
    mov     rdi, [rel g_jspec_est_mib]
    call    sys_print_u64
    lea     rdi, [rel m_js_vram_err2]
    call    sys_write_str
    mov     edi, JSPEC_SAFE_VRAM_MIB_ECC_OFF
    call    sys_print_u64
    lea     rdi, [rel m_js_vram_err3]
    call    sys_write_str
    jmp     .jsi_fail
.jsi_scan_fail:
    lea     rdi, [rel m_js_scan_err]
    call    sys_write_str
    jmp     .jsi_fail
.jsi_oom:
    call    q38_jspec_shutdown
    lea     rdi, [rel m_js_oom_err]
    call    sys_write_str
.jsi_fail:
    mov     eax, -1
.jsi_ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_jspec_shutdown(): free extra per-rank slabs cleanly (idempotent)
q38_jspec_shutdown:
    push    rbx
    mov     rsi, [rel g_jspec_slab_bytes]
    test    rsi, rsi
    jz      .jss_done
    xor     ebx, ebx
.jss_lp:
    lea     rcx, [rel g_jspec_slab_va]
    mov     rax, [rcx + rbx*8]
    test    rax, rax
    jz      .jss_nx
    mov     edi, ebx
    call    gpu_set_active
    lea     rcx, [rel g_jspec_slab_va]
    mov     rdi, [rcx + rbx*8]
    mov     qword [rcx + rbx*8], 0
    mov     rsi, [rel g_jspec_slab_bytes]
    lea     rcx, [rel g_jspec_slab_hmem]
    mov     edx, [rcx + rbx*4]
    mov     dword [rcx + rbx*4], 0
    call    gpu_free
.jss_nx:
    inc     ebx
    cmp     ebx, 2
    jl      .jss_lp
.jss_done:
    mov     dword [rel g_jspec_inited], 0
    mov     dword [rel g_jspec_max_slots], 0
    mov     qword [rel g_jspec_slab_bytes], 0
    pop     rbx
    ret

; q38_jspec_bind_df2_slot(edi = slot_id, esi = tap_row_off)
;   Write-only posted BAR1 WC patch of the 13 u64 cbuf0 ptrs in df2_draft_graph
;   + 2 u64 ring ptrs in df2_ingest_graph on BOTH GPUs.
q38_jspec_bind_df2_slot:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                          ; 4*8 + 8 + 8 = 48 (16B aligned)
    mov     r13d, edi                       ; slot_id
    mov     r14d, esi                       ; tap_row_off
    imul    r14, JSPEC_TAP_STRIDE_B
    xor     r12d, r12d
.jbs_rk:
    mov     edi, r12d
    mov     esi, r13d
    call    jspec_slot_ring_va
    mov     rbx, rax                        ; slot ring base VA

    ; Patch df2_ingest_graph ring refs
    lea     rcx, [rel g_jspec_ing_cnt]
    mov     ecx, [rcx + r12*4]
    mov     rax, r12
    imul    rax, (JSPEC_MAX_ING_PATCHES * 16)
    lea     rdx, [rel g_jspec_ing_patches]
    add     rdx, rax
.jbs_ilp:
    test    ecx, ecx
    jz      .jbs_drf
    mov     r8, [rdx + 0]
    mov     r9, [rdx + 8]
    add     r9, rbx
    mov     [r8], r9
    add     rdx, 16
    dec     ecx
    jmp     .jbs_ilp

.jbs_drf:
    ; Patch df2_draft_graph ring refs
    lea     rcx, [rel g_jspec_drf_cnt]
    mov     ecx, [rcx + r12*4]
    mov     rax, r12
    imul    rax, (JSPEC_MAX_DRF_PATCHES * 16)
    lea     rdx, [rel g_jspec_drf_patches]
    add     rdx, rax
.jbs_dlp:
    test    ecx, ecx
    jz      .jbs_tap
    mov     r8, [rdx + 0]
    mov     r9, [rdx + 8]
    add     r9, rbx
    mov     [r8], r9
    add     rdx, 16
    dec     ecx
    jmp     .jbs_dlp

.jbs_tap:
    ; Patch df2_draft_graph QMD 0 tap src_f32_va = aux0 + DF2_TAP_OFF + row_off * 51200
    mov     rax, r12
    imul    rax, G_STRIDE
    lea     rdx, [rel g_dev]
    add     rdx, rax
    mov     r8, [rdx + G_DF2_DRF_FIRST]
    mov     r9, [rdx + G_DF2_AUX_VA]
    add     r9, DF2_TAP_OFF
    add     r9, r14
    mov     ecx, [rel g_jspec_tap_cbuf_off]
    mov     [r8 + QSLOT_CBUF_OFF + rcx], r9

    inc     r12d
    cmp     r12d, 2
    jl      .jbs_rk
    sfence
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: jspec_patch_flush_graph(edi = slot_id)
jspec_patch_flush_graph:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r13d, edi
    xor     r12d, r12d
.jpfg_rk:
    mov     edi, r12d
    mov     esi, r13d
    call    pbt_slot_st_va
    mov     rbx, rax                        ; st_va
    mov     edi, r12d
    mov     esi, r13d
    xor     edx, edx
    call    jspec_slot_mechd_va
    mov     rbp, rax                        ; mechd_base (layer 0)

    mov     rax, r12
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    mov     rcx, [rcx + rax + G_DF2_FLS_FIRST]
    xor     r14d, r14d
.jpfg_lp:
    lea     rdx, [rcx + QSLOT_CBUF_OFF]
    mov     r8, r14
    imul    r8, ST_SSM_LAYER
    lea     r8, [rbx + r8 + ST_SSM_OFF]
    mov     [rdx + 0x160], r8
    mov     r9, r14
    imul    r9, MECHD_LAYER_STRIDE
    add     r9, rbp
    lea     r8, [r9 + MECHD_KVPOST_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [r9 + MECHD_GBLOG_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, r14
    imul    r8, ST_CONV_LAYER
    add     r8, rbx
    mov     [rdx + 0x178], r8
    lea     r8, [r9 + MECHD_CONVH_OFF]
    mov     [rdx + 0x180], r8
    add     rcx, QSLOT_STRIDE
    inc     r14d
    cmp     r14d, 48
    jl      .jpfg_lp
    inc     r12d
    cmp     r12d, 2
    jl      .jpfg_rk
    sfence
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_jspec_begin_slot(edi = slot_id, esi = pos, edx = anchor_tok)
;   Normalizes conv_parity -> conv_st0 so Mechanism-D starts clean (prev_a = 0).
q38_jspec_begin_slot:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx

    lea     rax, [rel g_pbt_slot_cpar]
    cmp     dword [rax + r12*4], 0
    je      .jbg_cp_ok
    xor     ebx, ebx
.jbg_cp:
    mov     edi, ebx
    call    gpu_set_active
    mov     edi, ebx
    mov     esi, r12d
    call    pbt_slot_st_va
    mov     rdi, rax
    lea     rsi, [rax + ST_CONV1_OFF]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    gpu_dma_copy
    inc     ebx
    cmp     ebx, 2
    jl      .jbg_cp
    lea     rax, [rel g_pbt_slot_cpar]
    mov     dword [rax + r12*4], 0
.jbg_cp_ok:
    lea     rax, [rel g_pbt_slot_pos]
    mov     [rax + r12*4], r13d
    mov     eax, r12d
    shl     eax, 5
    lea     rcx, [rel g_jspec_meta]
    add     rcx, rax
    mov     dword [rcx + JSPEC_META_PREV_A], 0
    mov     dword [rcx + JSPEC_META_LOG_SLOT], 0
    mov     dword [rcx + JSPEC_META_N_CTX], 0
    mov     [rcx + JSPEC_META_CTX_POS0], r13d
    mov     [rcx + JSPEC_META_CTX_LEN], r13d
    mov     [rcx + JSPEC_META_ANCHOR], r14d
    mov     dword [rcx + JSPEC_META_ROW_OFF], 0
    mov     dword [rcx + JSPEC_META_ACTIVE], 1
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; q38_jspec_flush_slot(edi = slot_id) -> eax = 0 OK / -1 err
;   Commits pending Mechanism-D tail + pending tap slice, then restores Slot 0.
q38_jspec_flush_slot:
    push    rbx
    push    r12
    sub     rsp, 24                         ; 2*8 + 8 + 24 = 48 (16B aligned)
    mov     ebx, edi
    mov     eax, ebx
    shl     eax, 5
    lea     r12, [rel g_jspec_meta]
    add     r12, rax

    mov     eax, [r12 + JSPEC_META_PREV_A]
    test    eax, eax
    jz      .jfl_ing
    mov     edi, ebx
    call    jspec_patch_flush_graph
    mov     eax, [r12 + JSPEC_META_PREV_A]
    mov     edx, [r12 + JSPEC_META_LOG_SLOT]
    xor     edx, 1                          ; prev written slot
    mov     r8, [rel g_dev + G_CTRL_VA]
    mov     [r8 + CTRL_DF2_STATE_OFF + 32], eax
    mov     [r8 + CTRL_DF2_STATE_OFF + 36], edx
    mov     r8, [rel g_dev + G_STRIDE + G_CTRL_VA]
    mov     [r8 + CTRL_DF2_STATE_OFF + 32], eax
    mov     [r8 + CTRL_DF2_STATE_OFF + 36], edx
    mov     edi, 64
    call    sync_df2_state_to_vram
    mov     edi, CTRL_PB_DF2_FLS_OFF
    mov     esi, G_DF2_FLS_LAST
    call    submit_and_wait_dual
    mov     [rsp + 0], rax
    xor     edi, edi
    call    jspec_patch_flush_graph         ; always restore Slot 0
    mov     rax, [rsp + 0]
    test    rax, rax
    js      .jfl_err
    mov     dword [r12 + JSPEC_META_PREV_A], 0
    lea     rax, [rel g_pbt_slot_cpar]
    mov     dword [rax + rbx*4], 0

.jfl_ing:
    mov     esi, [r12 + JSPEC_META_N_CTX]
    test    esi, esi
    jz      .jfl_ok
    mov     edi, ebx
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    mov     edi, [r12 + JSPEC_META_ROW_OFF]
    mov     esi, [r12 + JSPEC_META_N_CTX]
    mov     edx, [r12 + JSPEC_META_CTX_POS0]
    call    q38_df2_ingest_tap_slice
    mov     [rsp + 0], rax
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot         ; always restore Slot 0
    mov     rax, [rsp + 0]
    test    rax, rax
    js      .jfl_err
    mov     dword [r12 + JSPEC_META_N_CTX], 0
.jfl_ok:
    xor     eax, eax
    jmp     .jfl_ret
.jfl_err:
    mov     eax, -1
.jfl_ret:
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

; q38_jspec_step(rdi = slot_ids_u32, rsi = r_per_slot_u32, edx = n_active,
;                rcx = out_acc_toks_u32[n*8], r8 = out_acc_cnts_u32[n])
;   -> eax = total_accepted (>= n_active) or -1 err
q38_jspec_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120                        ; 6*8 + 8 + 120 = 176 (16B aligned)

    cmp     dword [rel g_jspec_inited], 0
    je      .jst_err
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    mov     [rsp + 24], rcx
    mov     [rsp + 32], r8

    mov     ecx, [rel g_jspec_max_slots]
    lea     r8, [rsp + 48]                  ; row_offs[4]
    call    jspec_pack_slot_plan
    test    eax, eax
    js      .jst_err
    mov     [rsp + 20], eax                 ; b_tot

    ; Phase A: Serial DFlash2 draft across active slots (reads previous step taps)
    call    sys_clock_ns
    mov     [rsp + 40], rax
    xor     ebx, ebx
.jst_drf_lp:
    cmp     ebx, [rsp + 16]
    jae     .jst_drf_dn
    mov     rax, [rsp + 0]
    mov     r12d, [rax + rbx*4]             ; slot_id
    mov     rax, [rsp + 8]
    mov     r13d, [rax + rbx*4]             ; r_s (1..8)
    mov     r14d, [rsp + 48 + rbx*4]        ; row_off
    mov     eax, r12d
    shl     eax, 5
    lea     r15, [rel g_jspec_meta]
    add     r15, rax

    cmp     r13d, 1
    jg      .jst_full_drf
    ; r_s == 1: skip 5L draft; ingest any pending taps to keep slot ring exact
    mov     esi, [r15 + JSPEC_META_N_CTX]
    test    esi, esi
    jz      .jst_r1_tok
    mov     edi, r12d
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    mov     edi, [r15 + JSPEC_META_ROW_OFF]
    mov     esi, [r15 + JSPEC_META_N_CTX]
    mov     edx, [r15 + JSPEC_META_CTX_POS0]
    call    q38_df2_ingest_tap_slice
    test    rax, rax
    js      .jst_err_unbind
    mov     dword [r15 + JSPEC_META_N_CTX], 0
.jst_r1_tok:
    mov     eax, [r15 + JSPEC_META_ANCHOR]
    lea     rcx, [rel g_jspec_packed_toks]
    mov     [rcx + r14*4], eax
    jmp     .jst_drf_nx

.jst_full_drf:
    mov     edi, r12d
    mov     esi, [r15 + JSPEC_META_ROW_OFF]
    call    q38_jspec_bind_df2_slot

    mov     ecx, [r15 + JSPEC_META_N_CTX]
    test    ecx, ecx
    jz      .jst_skip_cr
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_DF2_RCOS_CTX_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_RCOS_CTX_OFF
    mov     edx, [r15 + JSPEC_META_CTX_POS0]
    call    fill_df2_rope
.jst_skip_cr:
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_DF2_RCOS_BLK_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_RCOS_BLK_OFF
    mov     edx, [r15 + JSPEC_META_CTX_LEN]
    mov     ecx, 8
    call    fill_df2_rope

    mov     eax, [rel g_df2_call_seq]
    inc     dword [rel g_df2_call_seq]
    mov     r8d,  [r15 + JSPEC_META_CTX_LEN]
    mov     r9d,  [r15 + JSPEC_META_N_CTX]
    mov     r10d, [r15 + JSPEC_META_CTX_POS0]
    mov     r11d, [r15 + JSPEC_META_ANCHOR]
    xor     ecx, ecx
.jst_st_lp:
    mov     rdx, rcx
    imul    rdx, G_STRIDE
    lea     rbp, [rel g_dev]
    mov     rbp, [rbp + rdx + G_CTRL_VA]
    mov     dword [rbp + CTRL_DF2_STATE_OFF + 16], 7
    mov     edx, [r15 + JSPEC_META_PREV_A]
    mov     [rbp + CTRL_DF2_STATE_OFF + 32], edx
    mov     edx, [r15 + JSPEC_META_LOG_SLOT]
    mov     [rbp + CTRL_DF2_STATE_OFF + 36], edx
    mov     [rbp + CTRL_DF2_STATE_OFF + 40], eax
    mov     [rbp + CTRL_DF2_STATE_OFF + 44], r8d
    mov     [rbp + CTRL_DF2_STATE_OFF + 48], r9d
    mov     [rbp + CTRL_DF2_STATE_OFF + 52], r10d
    mov     [rbp + CTRL_DF2_STATE_OFF + 56], r11d
    mov     [rbp + CTRL_DF2_TOKS_OFF], r11d
    inc     ecx
    cmp     ecx, 2
    jl      .jst_st_lp

    call    df2_supp_sync_ctrl
    mov     edi, 0x2100
    call    sync_df2_state_to_vram
    mov     edi, CTRL_PB_DF2_DRF_OFF
    mov     esi, G_DF2_DRF_LAST
    call    submit_and_wait_dual
    test    rax, rax
    js      .jst_err_unbind

    cld
    mov     rsi, [rel g_dev + G_CTRL_VA]
    add     rsi, CTRL_DF2_VERIFY_OFF
    lea     rdi, [rel g_jspec_packed_toks]
    lea     rdi, [rdi + r14*4]
    mov     ecx, r13d
    rep     movsd
    mov     dword [r15 + JSPEC_META_N_CTX], 0

.jst_drf_nx:
    inc     ebx
    jmp     .jst_drf_lp

.jst_drf_dn:
    ; Drain any dormant/paused slot's pending accepted taps BEFORE Phase B overwrites shared DF2_TAP_OFF!
    ; Zero GPU cost on steady-state steps (all drafted slots already cleared n_ctx = 0 in Phase A).
    xor     ebx, ebx
.jst_drn_lp:
    cmp     ebx, [rel g_jspec_max_slots]
    jae     .jst_drn_dn
    mov     eax, ebx
    shl     eax, 5
    lea     r15, [rel g_jspec_meta]
    add     r15, rax
    cmp     dword [r15 + JSPEC_META_ACTIVE], 0
    je      .jst_drn_nx
    mov     esi, [r15 + JSPEC_META_N_CTX]
    test    esi, esi
    jz      .jst_drn_nx
    mov     edi, ebx
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    mov     edi, [r15 + JSPEC_META_ROW_OFF]
    mov     esi, [r15 + JSPEC_META_N_CTX]
    mov     edx, [r15 + JSPEC_META_CTX_POS0]
    call    q38_df2_ingest_tap_slice
    test    rax, rax
    js      .jst_err_unbind
    mov     dword [r15 + JSPEC_META_N_CTX], 0
.jst_drn_nx:
    inc     ebx
    jmp     .jst_drn_lp
.jst_drn_dn:
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    call    sys_clock_ns
    mov     rcx, rax
    sub     rcx, [rsp + 40]
    add     [rel g_jspec_draft_ns], rcx
    mov     [rsp + 40], rax

    ; Phase B: Single joint BN=16 speculative verify pass (reads 27B weights ONCE)
    mov     dword [rel g_jspec_build_mode], 1
    mov     rdi, [rsp + 0]
    lea     rsi, [rel g_jspec_packed_toks]
    mov     rdx, [rsp + 8]
    mov     ecx, [rsp + 16]
    lea     r8,  [rel g_jspec_target_toks]
    call    q38_batch_forward_ragged
    mov     dword [rel g_jspec_build_mode], 0
    test    eax, eax
    js      .jst_err

    call    sys_clock_ns
    sub     rax, [rsp + 40]
    add     [rel g_jspec_verify_ns], rax

    ; Phase C: Independent per-slot greedy acceptance + post-verify commit
    mov     dword [rsp + 64], 0
    xor     ebx, ebx
.jst_acc_lp:
    cmp     ebx, [rsp + 16]
    jae     .jst_acc_dn
    mov     rax, [rsp + 0]
    mov     r12d, [rax + rbx*4]             ; slot_id
    mov     rax, [rsp + 8]
    mov     r13d, [rax + rbx*4]             ; r_s
    mov     r14d, [rsp + 48 + rbx*4]        ; row_off

    lea     rdi, [rel g_jspec_packed_toks]
    lea     rdi, [rdi + r14*4]
    lea     rsi, [rel g_jspec_target_toks]
    lea     rsi, [rsi + r14*4]
    mov     edx, r13d
    mov     ecx, r13d
    call    jspec_greedy_accept_u32
    mov     ebp, eax                        ; a_s (1..r_s)

    mov     rax, [rsp + 32]
    mov     [rax + rbx*4], ebp
    cld
    lea     rsi, [rel g_jspec_target_toks]
    lea     rsi, [rsi + r14*4]
    mov     rdi, [rsp + 24]
    mov     eax, ebx
    shl     eax, 5                          ; i * 8 * 4 B
    add     rdi, rax
    mov     ecx, ebp
    rep     movsd

    mov     eax, r12d
    shl     eax, 5
    lea     rdi, [rel g_jspec_meta]
    add     rdi, rax
    lea     rsi, [rel g_pbt_slot_pos]
    lea     rsi, [rsi + r12*4]
    mov     edx, ebp
    lea     rax, [rel g_jspec_target_toks]
    lea     ecx, [r14d + ebp - 1]
    mov     ecx, [rax + rcx*4]              ; new anchor = target_toks[row_off + a_s - 1]
    mov     r8d, r14d
    call    jspec_commit_slot_meta

    add     [rsp + 64], ebp
    inc     ebx
    jmp     .jst_acc_lp

.jst_acc_dn:
    inc     qword [rel g_jspec_steps]
    mov     eax, [rsp + 64]
    add     [rel g_jspec_acc_total], rax
    jmp     .jst_ret

.jst_err_unbind:
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
.jst_err:
    mov     eax, -1
.jst_ret:
    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: jspec_prefill_chunked(rdi = toks, esi = plen, edx = ring_slot_or_neg1) -> eax = anchor / -1
jspec_prefill_chunked:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16                         ; 5*8 + 8 + 16 = 64 (16B aligned)
    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, edx
    xor     ebx, ebx                        ; pos
    mov     ebp, -1                         ; last next_tok
.jpc_lp:
    cmp     ebx, r13d
    jge     .jpc_ok
    mov     eax, r13d
    sub     eax, ebx
    cmp     eax, 8
    jbe     .jpc_ck
    mov     eax, 8
.jpc_ck:
    mov     [rsp + 0], eax                  ; ck
    lea     rdi, [r12 + rbx*4]
    mov     esi, eax
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .jpc_err
    mov     ebp, eax
    test    r14d, r14d
    js      .jpc_adv
    mov     edi, r14d
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    xor     edi, edi
    mov     esi, [rsp + 0]
    mov     edx, ebx
    call    q38_df2_ingest_tap_slice
    mov     [rsp + 8], rax
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    cmp     qword [rsp + 8], 0
    jl      .jpc_err
.jpc_adv:
    add     ebx, [rsp + 0]
    jmp     .jpc_lp
.jpc_ok:
    mov     eax, ebp
    jmp     .jpc_ret
.jpc_err:
    mov     eax, -1
.jpc_ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: jspec_clone_slot_safe(edi = dst_slot) -> eax = 0 / -1 (handles >32K max_seq!)
jspec_clone_slot_safe:
    cmp     dword [rel g_max_seq], 32768
    ja      .jcs_big
    mov     esi, edi
    xor     edi, edi
    jmp     q38_batch_clone_slot_gpu
.jcs_big:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16                         ; 5*8 + 8 + 16 = 64 (16B aligned)
    mov     r12d, edi
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, 8192
    rep     stosq
    sfence
    xor     r13d, r13d
.jcs_rk:
    mov     edi, r13d
    call    gpu_set_active
    ; Copy GDN (0x4DD0000) in <= 16 MiB chunks
    mov     edi, r13d
    xor     esi, esi
    call    pbt_slot_st_va
    mov     rbx, rax
    mov     edi, r13d
    mov     esi, r12d
    call    pbt_slot_st_va
    mov     rbp, rax
    mov     r14, 0x4DD0000
.jcs_st:
    test    r14, r14
    jz      .jcs_kv_go
    mov     rdx, r14
    cmp     rdx, 0x1000000
    jbe     .jcs_st_ck
    mov     rdx, 0x1000000
.jcs_st_ck:
    mov     [rsp + 0], rdx
    mov     rdi, rbp
    mov     rsi, rbx
    call    gpu_dma_copy
    mov     rdx, [rsp + 0]
    add     rbx, rdx
    add     rbp, rdx
    sub     r14, rdx
    jmp     .jcs_st
.jcs_kv_go:
    mov     edi, r13d
    xor     esi, esi
    call    pbt_slot_kv_va
    mov     rbx, rax
    mov     edi, r13d
    mov     esi, r12d
    call    pbt_slot_kv_va
    mov     rbp, rax
    mov     r14, [rel g_pbt_kv_slot_bytes]
.jcs_kv:
    test    r14, r14
    jz      .jcs_syn
    mov     rdx, r14
    cmp     rdx, 0x1000000
    jbe     .jcs_kv_ck
    mov     rdx, 0x1000000
.jcs_kv_ck:
    mov     [rsp + 0], rdx
    mov     rdi, rbp
    mov     rsi, rbx
    call    gpu_dma_copy
    mov     rdx, [rsp + 0]
    add     rbx, rdx
    add     rbp, rdx
    sub     r14, rdx
    jmp     .jcs_kv
.jcs_syn:
    mov     edi, r13d
    mov     esi, r12d
    call    pbt_slot_st_va
    lea     rdi, [rax + ST_SLOT_SYNC_OFF]
    mov     rsi, [rel g_zero_stage]
    mov     edx, 65536
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .jcs_rk
    mov     eax, [rel g_pbt_slot_pos]
    lea     rcx, [rel g_pbt_slot_pos]
    mov     [rcx + r12*4], eax
    mov     eax, [rel g_pbt_slot_cpar]
    lea     rcx, [rel g_pbt_slot_cpar]
    mov     [rcx + r12*4], eax
    lea     rcx, [rel g_pbt_slot_cseq]
    mov     dword [rcx + r12*4], 0
    xor     eax, eax
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_run_bench_joint_spec(edi = n_gen_req, rsi = has_tok) -> eax = 0 PASS / -1 FAIL
q38_run_bench_joint_spec:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120                        ; 6*8 + 8 + 120 = 176 (16B aligned)

    cmp     dword [rel g_jspec_inited], 0
    je      .rbj_fail
    mov     eax, [rel g_bench_jspec]
    mov     [rsp + 0], eax                  ; U
    mov     [rsp + 12], esi                 ; has_tok
    mov     esi, edi
    test    esi, esi
    jnz     .rbj_ng_nz
    mov     esi, JSPEC_BENCH_DEF_TOK
.rbj_ng_nz:
    cmp     esi, JSPEC_BENCH_MAX_TOK
    jbe     .rbj_ng_ok
    mov     esi, JSPEC_BENCH_MAX_TOK
.rbj_ng_ok:
    mov     [rsp + 8], esi                  ; n_gen
    mov     edi, eax
    call    jspec_default_width
    test    eax, eax
    jz      .rbj_fail
    mov     [rsp + 4], eax                  ; R

    lea     rdi, [rel m_js_hdr1]
    call    sys_write_str
    mov     edi, [rsp + 0]
    call    sys_print_u64
    lea     rdi, [rel m_js_hdr2]
    call    sys_write_str
    mov     edi, [rsp + 4]
    call    sys_print_u64
    lea     rdi, [rel m_js_hdr3]
    call    sys_write_str
    mov     edi, [rsp + 0]
    imul    edi, [rsp + 4]
    call    sys_print_u64
    lea     rdi, [rel m_js_hdr4]
    call    sys_write_str
    mov     edi, [rsp + 8]
    call    sys_print_u64
    lea     rdi, [rel m_js_hdr5]
    call    sys_write_str
    mov     edi, [rel g_max_seq]
    call    sys_print_u64
    lea     rdi, [rel m_js_hdr6]
    call    sys_write_str
    mov     edi, [rel g_rope_fp64]
    call    sys_print_u64
    lea     rdi, [rel m_js_nl]
    call    sys_write_str

    ; 1. Prepare U distinct prompts (tokenizer if loaded, else fallback IDs)
    xor     ebx, ebx
.rbj_enc_lp:
    cmp     ebx, [rsp + 0]
    jae     .rbj_ref_go
    mov     eax, ebx
    shl     eax, 8                          ; * 64 * 4 B
    lea     r12, [rel g_jspec_b_prompts]
    add     r12, rax
    cmp     dword [rsp + 12], 0
    je      .rbj_enc_fb
    lea     rax, [rel js_prompt_strs]
    mov     rdi, [rax + rbx*8]
    mov     rsi, r12
    mov     edx, JSPEC_BENCH_MAX_PLEN
    mov     ecx, 1                          ; raw=1
    xor     r8d, r8d
    xor     r9d, r9d
    call    gg_encode_prompt
    test    rax, rax
    jg      .rbj_enc_set
.rbj_enc_fb:
    cld
    mov     eax, ebx
    shl     eax, 5                          ; * 8 * 4 B
    lea     rsi, [rel js_fallback_toks]
    add     rsi, rax
    mov     rdi, r12
    mov     ecx, 8
    rep     movsd
    mov     eax, 8
.rbj_enc_set:
    lea     edx, [eax + 1]
    add     edx, [rsp + 8]
    cmp     edx, [rel g_max_seq]
    ja      .rbj_fail
    lea     rcx, [rel g_jspec_b_plens]
    mov     [rcx + rbx*4], eax
    inc     ebx
    jmp     .rbj_enc_lp

    ; 2. Sequential single-slot B=1 greedy reference (ref[s][0..n_gen])
.rbj_ref_go:
    mov     qword [rsp + 96], 0
    xor     ebx, ebx
.rbj_ref_sl:
    cmp     ebx, [rsp + 0]
    jae     .rbj_pref_go
    call    q38_engine_reset
    mov     eax, ebx
    shl     eax, 8
    lea     rdi, [rel g_jspec_b_prompts]
    add     rdi, rax
    lea     rcx, [rel g_jspec_b_plens]
    mov     esi, [rcx + rbx*4]
    mov     r14d, esi                       ; pos = plen
    mov     edx, -1                         ; no ring ingest for B=1 ref
    call    jspec_prefill_chunked
    test    eax, eax
    js      .rbj_fail
    mov     r12d, ebx
    shl     r12d, 10                        ; * 256 * 4 B
    lea     r13, [rel g_jspec_b_ref]
    add     r13, r12
    mov     [r13 + 0], eax

    call    sys_clock_ns
    mov     [rsp + 16], rax
    mov     ebp, 1                          ; k = 1..n_gen (incl. post-flush check!)
.rbj_ref_tk:
    cmp     ebp, [rsp + 8]
    ja      .rbj_ref_tdn
    lea     rdi, [r13 + rbp*4 - 4]
    mov     esi, 1
    mov     edx, r14d
    call    q38_forward_batch
    test    eax, eax
    js      .rbj_fail
    mov     [r13 + rbp*4], eax
    inc     ebp
    inc     r14d
    jmp     .rbj_ref_tk
.rbj_ref_tdn:
    call    sys_clock_ns
    sub     rax, [rsp + 16]
    add     [rsp + 96], rax
    inc     ebx
    jmp     .rbj_ref_sl

    ; 3. Prefill slots in reverse order s = U-1 .. 0 (Slot 0 stages prefill)
.rbj_pref_go:
    call    df2_supp_reset
    mov     ebx, [rsp + 0]
    dec     ebx
.rbj_pf_lp:
    test    ebx, ebx
    js      .rbj_warm
    call    q38_engine_reset
    mov     eax, ebx
    shl     eax, 8
    lea     rdi, [rel g_jspec_b_prompts]
    add     rdi, rax
    lea     rcx, [rel g_jspec_b_plens]
    mov     r13d, [rcx + rbx*4]
    mov     esi, r13d
    mov     edx, ebx                        ; ingest prefill taps into slot ebx's ring!
    call    jspec_prefill_chunked
    test    eax, eax
    js      .rbj_fail
    mov     r14d, eax                       ; anchor_0
    mov     [rel g_pbt_slot_pos], r13d
    mov     eax, [rel g_conv_parity]
    mov     [rel g_pbt_slot_cpar], eax
    mov     dword [rel g_pbt_slot_cseq], 0
    test    ebx, ebx
    jz      .rbj_pf_beg
    mov     edi, ebx
    call    jspec_clone_slot_safe
    test    eax, eax
    js      .rbj_fail
.rbj_pf_beg:
    mov     edi, ebx
    mov     esi, r13d
    mov     edx, r14d
    call    q38_jspec_begin_slot
    mov     eax, ebx
    shl     eax, 10
    lea     rcx, [rel g_jspec_b_gen]
    mov     [rcx + rax], r14d
    lea     rcx, [rel g_jspec_b_gcnt]
    mov     dword [rcx + rbx*4], 1
    lea     rcx, [rel g_jspec_b_ssteps]
    mov     dword [rcx + rbx*4], 0
    lea     rcx, [rel g_jspec_b_sacc]
    mov     dword [rcx + rbx*4], 0
    dec     ebx
    jmp     .rbj_pf_lp

    ; Pre-compile steady-state (U, R) joint-spec graph before timing
.rbj_warm:
    xor     ebx, ebx
    mov     ecx, [rsp + 0]
    mov     edx, [rsp + 4]
.rbj_w_lp:
    cmp     ebx, ecx
    jae     .rbj_w_go
    mov     [rsp + 32 + rbx*4], ebx
    mov     [rsp + 48 + rbx*4], edx
    lea     rax, [rel g_pbt_cache_slots]
    mov     [rax + rbx*4], ebx
    lea     rax, [rel g_pbt_cache_ks]
    mov     [rax + rbx*4], edx
    inc     ebx
    jmp     .rbj_w_lp
.rbj_w_go:
    mov     dword [rel g_jspec_build_mode], 1
    lea     rdi, [rsp + 32]
    lea     rsi, [rsp + 48]
    mov     edx, [rsp + 0]
    mov     ecx, edx
    imul    ecx, [rsp + 4]
    call    pbt_build_graph
    mov     dword [rel g_jspec_build_mode], 0
    mov     eax, [rsp + 0]
    mov     [rel g_pbt_cache_n], eax
    imul    eax, [rsp + 4]
    mov     [rel g_pbt_cache_btot], eax
    mov     dword [rel g_pbt_cache_jspec], 1
    mov     dword [rel g_pbt_cache_valid], 1

    ; 4. Timed joint speculative decode loop until all U slots reach n_gen
    mov     qword [rel g_jspec_steps], 0
    mov     qword [rel g_jspec_acc_total], 0
    mov     qword [rel g_jspec_draft_ns], 0
    mov     qword [rel g_jspec_verify_ns], 0
    call    sys_clock_ns
    mov     [rsp + 16], rax

.rbj_dec_lp:
    xor     r12d, r12d                      ; n_act
    xor     ebx, ebx
.rbj_act_lp:
    cmp     ebx, [rsp + 0]
    jae     .rbj_act_dn
    lea     rcx, [rel g_jspec_b_gcnt]
    mov     eax, [rsp + 8]
    sub     eax, [rcx + rbx*4]              ; rem
    jle     .rbj_act_nx
    cmp     eax, [rsp + 4]
    jbe     .rbj_act_r
    mov     eax, [rsp + 4]
.rbj_act_r:
    mov     [rsp + 32 + r12*4], ebx
    mov     [rsp + 48 + r12*4], eax
    inc     r12d
.rbj_act_nx:
    inc     ebx
    jmp     .rbj_act_lp
.rbj_act_dn:
    test    r12d, r12d
    jz      .rbj_dec_dn
    mov     [rsp + 92], r12d

    lea     rdi, [rsp + 32]
    lea     rsi, [rsp + 48]
    mov     edx, r12d
    lea     rcx, [rel g_jspec_b_acctoks]
    lea     r8,  [rsp + 64]
    call    q38_jspec_step
    test    eax, eax
    js      .rbj_fail

    xor     ebx, ebx
.rbj_cp_lp:
    cmp     ebx, [rsp + 92]
    jae     .rbj_dec_lp
    mov     r13d, [rsp + 32 + rbx*4]        ; slot_id
    mov     r14d, [rsp + 64 + rbx*4]        ; a_s
    lea     rcx, [rel g_jspec_b_gcnt]
    mov     ebp, [rcx + r13*4]              ; cur gen_cnt
    cld
    mov     eax, ebx
    shl     eax, 5
    lea     rsi, [rel g_jspec_b_acctoks]
    add     rsi, rax
    mov     eax, r13d
    shl     eax, 10
    lea     rdi, [rel g_jspec_b_gen]
    add     rdi, rax
    lea     rdi, [rdi + rbp*4]
    mov     ecx, r14d
    rep     movsd
    lea     rcx, [rel g_jspec_b_gcnt]
    add     [rcx + r13*4], r14d
    lea     rcx, [rel g_jspec_b_ssteps]
    inc     dword [rcx + r13*4]
    lea     rcx, [rel g_jspec_b_sacc]
    add     [rcx + r13*4], r14d
    inc     ebx
    jmp     .rbj_cp_lp

.rbj_dec_dn:
    call    sys_clock_ns
    sub     rax, [rsp + 16]
    test    rax, rax
    jg      .rbj_wns_ok
    mov     eax, 1
.rbj_wns_ok:
    mov     [rsp + 24], rax                 ; wall_ns (>= 1 ns)

    ; 5. Flush every slot's pending Mech-D tail & verify 1 plain spec_mode=0 token!
    xor     ebx, ebx
.rbj_fl_lp:
    cmp     ebx, [rsp + 0]
    jae     .rbj_fl_ver
    mov     edi, ebx
    call    q38_jspec_flush_slot
    test    eax, eax
    js      .rbj_fail
    mov     [rsp + 32 + rbx*4], ebx
    mov     dword [rsp + 48 + rbx*4], 1
    mov     eax, ebx
    shl     eax, 10
    mov     ecx, [rsp + 8]
    dec     ecx
    lea     rdx, [rel g_jspec_b_gen]
    add     rdx, rax
    mov     eax, [rdx + rcx*4]
    lea     rdx, [rel g_jspec_packed_toks]
    mov     [rdx + rbx*4], eax
    inc     ebx
    jmp     .rbj_fl_lp
.rbj_fl_ver:
    mov     dword [rel g_jspec_build_mode], 0
    lea     rdi, [rsp + 32]
    lea     rsi, [rel g_jspec_packed_toks]
    lea     rdx, [rsp + 48]
    mov     ecx, [rsp + 0]
    lea     r8,  [rel g_jspec_target_toks]
    call    q38_batch_forward_ragged
    test    eax, eax
    js      .rbj_fail
    mov     dword [rsp + 88], 0
    xor     ebx, ebx
.rbj_fl_chk:
    cmp     ebx, [rsp + 0]
    jae     .rbj_report
    mov     eax, ebx
    shl     eax, 10
    mov     ecx, [rsp + 8]
    lea     rdx, [rel g_jspec_b_ref]
    add     rdx, rax
    mov     r8d, [rdx + rcx*4]
    lea     rdx, [rel g_jspec_target_toks]
    cmp     [rdx + rbx*4], r8d
    jne     .rbj_fl_nx
    inc     dword [rsp + 88]
.rbj_fl_nx:
    inc     ebx
    jmp     .rbj_fl_chk

    ; 6. Parity audit & summary report
.rbj_report:
    mov     dword [rsp + 80], 0
    mov     dword [rsp + 84], 0
    xor     ebx, ebx
.rbj_rp_sl:
    cmp     ebx, [rsp + 0]
    jae     .rbj_rp_agg
    mov     eax, ebx
    shl     eax, 10
    lea     r12, [rel g_jspec_b_gen]
    add     r12, rax
    lea     r13, [rel g_jspec_b_ref]
    add     r13, rax
    xor     r14d, r14d                      ; match
    mov     r15d, -1                        ; first mismatch idx
    xor     ebp, ebp
.rbj_cmp_lp:
    cmp     ebp, [rsp + 8]
    jae     .rbj_cmp_dn
    mov     eax, [r12 + rbp*4]
    cmp     eax, [r13 + rbp*4]
    jne     .rbj_cmp_mm
    inc     r14d
    jmp     .rbj_cmp_nx
.rbj_cmp_mm:
    test    r15d, r15d
    jns     .rbj_cmp_nx
    mov     r15d, ebp
.rbj_cmp_nx:
    inc     ebp
    jmp     .rbj_cmp_lp
.rbj_cmp_dn:
    add     [rsp + 80], r14d
    mov     eax, [rsp + 8]
    add     [rsp + 84], eax

    lea     rdi, [rel m_js_sl1]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [rel m_js_sl2]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_u64
    lea     rdi, [rel m_js_init5]
    call    sys_write_str
    mov     edi, [rsp + 8]
    call    sys_print_u64
    lea     rdi, [rel m_js_sl3]
    call    sys_write_str
    lea     rcx, [rel g_jspec_b_plens]
    mov     edi, [rcx + rbx*4]
    call    sys_print_u64
    lea     rdi, [rel m_js_sl4]
    call    sys_write_str
    lea     rcx, [rel g_jspec_b_ssteps]
    mov     edi, [rcx + rbx*4]
    call    sys_print_u64
    lea     rdi, [rel m_js_sl5]
    call    sys_write_str
    lea     rcx, [rel g_jspec_b_sacc]
    mov     eax, [rcx + rbx*4]
    cvtsi2sd xmm0, eax
    lea     rcx, [rel g_jspec_b_ssteps]
    mov     eax, [rcx + rbx*4]
    test    eax, eax
    jnz     .rbj_st_nz
    mov     eax, 1
.rbj_st_nz:
    cvtsi2sd xmm1, eax
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_sl6]
    call    sys_write_str
    lea     rcx, [rel g_jspec_b_sacc]
    mov     eax, [rcx + rbx*4]
    cvtsi2sd xmm0, eax
    mulsd   xmm0, [rel js_d_1e9]
    cvtsi2sd xmm1, qword [rsp + 24]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_nl]
    call    sys_write_str

    test    r15d, r15d
    js      .rbj_rp_nx
    lea     rdi, [rel m_js_mm1]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [rel m_js_mm2]
    call    sys_write_str
    mov     edi, r15d
    call    sys_print_u64
    lea     rdi, [rel m_js_mm3]
    call    sys_write_str
    mov     edi, [r12 + r15*4]
    call    sys_print_u64
    lea     rdi, [rel m_js_mm4]
    call    sys_write_str
    mov     edi, [r13 + r15*4]
    call    sys_print_u64
    lea     rdi, [rel m_js_nl]
    call    sys_write_str
.rbj_rp_nx:
    inc     ebx
    jmp     .rbj_rp_sl

.rbj_rp_agg:
    lea     rdi, [rel m_js_agg1]
    call    sys_write_str
    mov     rdi, [rel g_jspec_acc_total]
    call    sys_print_u64
    lea     rdi, [rel m_js_agg2]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 24]
    divsd   xmm0, [rel js_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_agg3]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_jspec_acc_total]
    mulsd   xmm0, [rel js_d_1e9]
    cvtsi2sd xmm1, qword [rsp + 24]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_agg4]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_jspec_acc_total]
    mulsd   xmm0, [rel js_d_1e9]
    cvtsi2sd xmm1, qword [rsp + 24]
    divsd   xmm0, xmm1
    cvtsi2sd xmm1, dword [rsp + 0]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_agg5]
    call    sys_write_str
    mov     rdi, [rel g_jspec_steps]
    call    sys_print_u64
    lea     rdi, [rel m_js_agg6]
    call    sys_write_str
    ; True per-slot mean_tau = sum(sacc) / sum(ssteps)
    xor     eax, eax
    xor     edx, edx
    xor     ecx, ecx
.rbj_tau_lp:
    cmp     ecx, [rsp + 0]
    jae     .rbj_tau_pr
    lea     r8, [rel g_jspec_b_sacc]
    add     eax, [r8 + rcx*4]
    lea     r8, [rel g_jspec_b_ssteps]
    add     edx, [r8 + rcx*4]
    inc     ecx
    jmp     .rbj_tau_lp
.rbj_tau_pr:
    test    edx, edx
    jnz     .rbj_tau_nz
    mov     edx, 1
.rbj_tau_nz:
    cvtsi2sd xmm0, eax
    cvtsi2sd xmm1, edx
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_agg7]
    call    sys_write_str
    mov     rax, [rel g_jspec_steps]
    test    rax, rax
    jnz     .rbj_ds_nz
    mov     eax, 1
.rbj_ds_nz:
    cvtsi2sd xmm1, rax
    cvtsi2sd xmm0, qword [rel g_jspec_draft_ns]
    divsd   xmm0, [rel js_d_1e6]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_agg8]
    call    sys_write_str
    mov     rax, [rel g_jspec_steps]
    test    rax, rax
    jnz     .rbj_vs_nz
    mov     eax, 1
.rbj_vs_nz:
    cvtsi2sd xmm1, rax
    cvtsi2sd xmm0, qword [rel g_jspec_verify_ns]
    divsd   xmm0, [rel js_d_1e6]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_agg9]
    call    sys_write_str
    mov     eax, [rsp + 0]
    imul    eax, [rsp + 8]
    cvtsi2sd xmm0, eax
    mulsd   xmm0, [rel js_d_1e9]
    mov     rax, [rsp + 96]
    test    rax, rax
    jg      .rbj_rns_ok
    mov     eax, 1
.rbj_rns_ok:
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_js_agg10]
    call    sys_write_str
    mov     edi, [rsp + 80]
    call    sys_print_u64
    lea     rdi, [rel m_js_init5]
    call    sys_write_str
    mov     edi, [rsp + 84]
    call    sys_print_u64
    lea     rdi, [rel m_js_agg11]
    call    sys_write_str
    mov     edi, [rsp + 88]
    call    sys_print_u64
    lea     rdi, [rel m_js_init5]
    call    sys_write_str
    mov     edi, [rsp + 0]
    call    sys_print_u64

    mov     eax, [rsp + 80]
    cmp     eax, [rsp + 84]
    jne     .rbj_pf_bad
    mov     eax, [rsp + 88]
    cmp     eax, [rsp + 0]
    jne     .rbj_pf_bad
    lea     rdi, [rel m_js_pass]
    call    sys_write_str
    xor     eax, eax
    jmp     .rbj_ret
.rbj_pf_bad:
    lea     rdi, [rel m_js_fail]
    call    sys_write_str
.rbj_fail:
    mov     eax, -1
.rbj_ret:
    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Concurrent --serve-slots (U = 2..4) Engine-Side Slot Lifecycle Helpers
; ----------------------------------------------------------------------------

; q38_jspec_get_slot_pos(edi = slot_id) -> eax = g_pbt_slot_pos[slot_id] (or 0 if OOB)
q38_jspec_get_slot_pos:
    cmp     edi, JSPEC_MAX_SLOTS
    jae     .jgsp_zero
    mov     eax, edi
    lea     rcx, [rel g_pbt_slot_pos]
    mov     eax, [rcx + rax*4]
    ret
.jgsp_zero:
    xor     eax, eax
    ret

; q38_jspec_drain_all_taps() -> eax = 0 OK / -1 err
;   Ingests any pending accepted taps (JSPEC_META_N_CTX > 0) for active slots into
;   each slot's private 5L DFlash2 KV ring BEFORE overwriting shared DF2_TAP_OFF.
;   Zero GPU work when all active slots already have n_ctx == 0.
q38_jspec_drain_all_taps:
    push    rbx
    push    r12
    push    r13                             ; 3*8 + 8 = 32 (16B aligned)
    cmp     dword [rel g_jspec_inited], 0
    je      .jdat_ok
    xor     r13d, r13d                      ; did_bind = 0
    xor     ebx, ebx
.jdat_lp:
    cmp     ebx, [rel g_jspec_max_slots]
    jae     .jdat_done
    mov     eax, ebx
    shl     eax, 5
    lea     r12, [rel g_jspec_meta]
    add     r12, rax
    cmp     dword [r12 + JSPEC_META_ACTIVE], 0
    je      .jdat_nx
    mov     esi, [r12 + JSPEC_META_N_CTX]
    test    esi, esi
    jz      .jdat_nx
    mov     edi, ebx
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    mov     r13d, 1
    mov     edi, [r12 + JSPEC_META_ROW_OFF]
    mov     esi, [r12 + JSPEC_META_N_CTX]
    mov     edx, [r12 + JSPEC_META_CTX_POS0]
    call    q38_df2_ingest_tap_slice
    test    rax, rax
    js      .jdat_err
    mov     dword [r12 + JSPEC_META_N_CTX], 0
.jdat_nx:
    inc     ebx
    jmp     .jdat_lp
.jdat_done:
    test    r13d, r13d
    jz      .jdat_ok
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
.jdat_ok:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.jdat_err:
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; q38_jspec_deactivate_slot(edi = slot_id) -> eax = 0 OK / -1 err
;   Flushes pending Mechanism-D tail + tap slice (unless GPU poisoned) and clears meta.
q38_jspec_deactivate_slot:
    push    rbx
    push    r12
    push    r13                             ; 3*8 + 8 = 32 (16B aligned)
    cmp     edi, JSPEC_MAX_SLOTS
    jae     .jdas_bad
    mov     ebx, edi
    xor     r13d, r13d
    mov     eax, ebx
    shl     eax, 5
    lea     r12, [rel g_jspec_meta]
    add     r12, rax
    cmp     dword [rel g_jspec_inited], 0
    je      .jdas_clr
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .jdas_clr
    cmp     dword [r12 + JSPEC_META_ACTIVE], 0
    je      .jdas_clr
    mov     edi, ebx
    call    q38_jspec_flush_slot
    mov     r13d, eax
.jdas_clr:
    xor     eax, eax
    mov     [r12 + 0], rax
    mov     [r12 + 8], rax
    mov     [r12 + 16], rax
    mov     [r12 + 24], rax
    mov     eax, r13d
    pop     r13
    pop     r12
    pop     rbx
    ret
.jdas_bad:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; q38_jspec_zero_slot_ring(edi = slot_id)
;   Zeroes slot_id's private 20 MiB 5L DFlash2 KV ring on BOTH ranks.
q38_jspec_zero_slot_ring:
    push    rbx
    push    r12
    push    r13                             ; 3*8 + 8 = 32 (16B aligned)
    cmp     dword [rel g_jspec_inited], 0
    je      .jzsr_ret
    cmp     edi, [rel g_jspec_max_slots]
    jae     .jzsr_ret
    mov     ebx, edi
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (16 << 20) / 8
    rep     stosq
    sfence
    xor     r12d, r12d
.jzsr_rk:
    mov     edi, r12d
    call    gpu_set_active
    mov     edi, r12d
    mov     esi, ebx
    call    jspec_slot_ring_va
    mov     r13, rax
    mov     rdi, r13
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    lea     rdi, [r13 + (16 << 20)]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (4 << 20)
    call    gpu_dma_copy
    inc     r12d
    cmp     r12d, 2
    jl      .jzsr_rk
.jzsr_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; q38_jspec_copy_ring_from_slot0(edi = dst_slot)
;   Copies Slot 0's restored 20 MiB 5L DFlash2 KV ring D2D into dst_slot (s >= 1) on BOTH ranks.
q38_jspec_copy_ring_from_slot0:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                          ; 4*8 + 8 + 8 = 48 (16B aligned)
    cmp     dword [rel g_jspec_inited], 0
    je      .jcr0_ret
    test    edi, edi
    jz      .jcr0_ret
    cmp     edi, [rel g_jspec_max_slots]
    jae     .jcr0_ret
    mov     ebx, edi
    xor     r12d, r12d
.jcr0_rk:
    mov     edi, r12d
    call    gpu_set_active
    mov     edi, r12d
    xor     esi, esi
    call    jspec_slot_ring_va
    mov     r13, rax                        ; src (slot 0)
    mov     edi, r12d
    mov     esi, ebx
    call    jspec_slot_ring_va
    mov     r14, rax                        ; dst (slot ebx)
    mov     rdi, r14
    mov     rsi, r13
    mov     rdx, (16 << 20)
    call    gpu_dma_copy
    lea     rdi, [r14 + (16 << 20)]
    lea     rsi, [r13 + (16 << 20)]
    mov     rdx, (4 << 20)
    call    gpu_dma_copy
    inc     r12d
    cmp     r12d, 2
    jl      .jcr0_rk
.jcr0_ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; q38_jspec_finish_stage0_slot(edi = slot_id, esi = pos, edx = anchor_tok) -> eax = 0 / -1
;   Publishes a Slot-0-staged prefill (cold or warm-URC) into slot_id and begins joint-spec decode.
q38_jspec_finish_stage0_slot:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                          ; 4*8 + 8 + 8 = 48 (16B aligned)
    cmp     dword [rel g_jspec_inited], 0
    je      .jfs0_err
    cmp     edi, [rel g_jspec_max_slots]
    jae     .jfs0_err
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx
    mov     [rel g_pbt_slot_pos], r13d
    mov     eax, [rel g_conv_parity]
    mov     [rel g_pbt_slot_cpar], eax
    mov     dword [rel g_pbt_slot_cseq], 0
    test    r12d, r12d
    jnz     .jfs0_clone
    ; Zero Slot 0's 64 KiB private sync bank on both ranks (required after warm-URC restore!)
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, 8192
    rep     stosq
    sfence
    xor     ebx, ebx
.jfs0_z0:
    mov     edi, ebx
    call    gpu_set_active
    mov     edi, ebx
    xor     esi, esi
    call    pbt_slot_st_va
    lea     rdi, [rax + ST_SLOT_SYNC_OFF]
    mov     rsi, [rel g_zero_stage]
    mov     edx, 65536
    call    gpu_dma_copy
    inc     ebx
    cmp     ebx, 2
    jl      .jfs0_z0
    jmp     .jfs0_beg
.jfs0_clone:
    mov     edi, r12d
    call    jspec_clone_slot_safe
    test    eax, eax
    js      .jfs0_err
.jfs0_beg:
    mov     edi, r12d
    mov     esi, r13d
    mov     edx, r14d
    call    q38_jspec_begin_slot
    xor     eax, eax
    jmp     .jfs0_ret
.jfs0_err:
    mov     eax, -1
.jfs0_ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; q38_jspec_init_ragged_slot(edi = slot_id) -> eax = 0 / -1
;   Prepares slot_id for in-place ragged prefill without touching Slot 0 GDN/KV/ring.
q38_jspec_init_ragged_slot:
    push    rbx                             ; 1*8 + 8 = 16 (16B aligned)
    cmp     dword [rel g_jspec_inited], 0
    je      .jirs_err
    cmp     edi, [rel g_jspec_max_slots]
    jae     .jirs_err
    mov     ebx, edi
    call    q38_batch_reset_slot
    mov     edi, ebx
    call    q38_jspec_zero_slot_ring
    mov     eax, ebx
    shl     eax, 5
    lea     rcx, [rel g_jspec_meta]
    add     rcx, rax
    xor     eax, eax
    mov     [rcx + 0], rax
    mov     [rcx + 8], rax
    mov     [rcx + 16], rax
    mov     [rcx + 24], rax
    mov     dword [rcx + JSPEC_META_ACTIVE], 1
    pop     rbx
    ret
.jirs_err:
    mov     eax, -1
    pop     rbx
    ret

; q38_jspec_prefill_ragged_chunk(edi = slot_id, rsi = toks_ptr, edx = chunk_len_1_to_8,
;                                ecx = ingest_ring) -> eax = last_next_tok / -1
;   Advances slot_id in-place by chunk_len (1..8) tokens without disturbing Slot 0.
;   Caller must have drained other active slots' pending taps via q38_jspec_drain_all_taps().
q38_jspec_prefill_ragged_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                         ; 6*8 + 8 + 56 = 112 (16B aligned)
    cmp     dword [rel g_jspec_inited], 0
    je      .jprc_err
    cmp     edi, [rel g_jspec_max_slots]
    jae     .jprc_err
    test    rsi, rsi
    jz      .jprc_err
    test    edx, edx
    jle     .jprc_err
    cmp     edx, JSPEC_MAX_DRAFT_R
    ja      .jprc_err

    mov     r12d, edi                       ; slot_id
    mov     r13, rsi                        ; toks_ptr
    mov     r14d, edx                       ; chunk_len (1..8)
    mov     r15d, ecx                       ; ingest_ring
    mov     [rsp + 0], r12d
    mov     [rsp + 4], r14d
    lea     rax, [rel g_pbt_slot_pos]
    mov     ebp, [rax + r12*4]              ; old_pos
    mov     [rsp + 8], ebp

    mov     dword [rel g_jspec_build_mode], 1
    lea     rdi, [rsp + 0]
    mov     rsi, r13
    lea     rdx, [rsp + 4]
    mov     ecx, 1
    lea     r8,  [rsp + 16]
    call    q38_batch_forward_ragged
    mov     dword [rel g_jspec_build_mode], 0
    test    eax, eax
    js      .jprc_err

    lea     eax, [r14d - 1]
    mov     ebx, [rsp + 16 + rax*4]         ; last_next_tok
    mov     [rsp + 12], ebx

    mov     eax, r12d
    shl     eax, 5
    lea     rdi, [rel g_jspec_meta]
    add     rdi, rax
    lea     rsi, [rel g_pbt_slot_pos]
    lea     rsi, [rsi + r12*4]
    mov     edx, r14d
    mov     ecx, ebx
    xor     r8d, r8d
    call    jspec_commit_slot_meta

    test    r15d, r15d
    jz      .jprc_clr
    mov     edi, r12d
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    xor     edi, edi
    mov     esi, r14d
    mov     edx, [rsp + 8]
    call    q38_df2_ingest_tap_slice
    mov     rbx, rax
    xor     edi, edi
    xor     esi, esi
    call    q38_jspec_bind_df2_slot
    test    rbx, rbx
    js      .jprc_err
.jprc_clr:
    mov     eax, r12d
    shl     eax, 5
    lea     rcx, [rel g_jspec_meta]
    mov     dword [rcx + rax + JSPEC_META_N_CTX], 0
    mov     eax, [rsp + 12]
    jmp     .jprc_ret
.jprc_err:
    mov     eax, -1
.jprc_ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; !JSPEC_PURE_ONLY
%endif ; JOINT_SPEC_RUNTIME_INC
