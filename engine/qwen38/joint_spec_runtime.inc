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
%define JSPEC_KV_K8V4_B_PER_TOK     13312               ; 16 * 832 B/tok/slot/GPU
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

; Batched multi-slot DFlash2 draft arena inside existing 4 MiB BAR1 WC g_pbt_qmd_va (+0 B VRAM!)
;   [0x000000..0x3A0000) verify QMDs (3,712 slots)
;   [0x3A0000..0x3B0000) PBT_ATTN_DESC_OFF (64 KiB)
;   [0x3B0000..0x3C8000) PBT_DF2_MS_QMD_OFF (96 KiB = 96 QMD slots; max used 92)
;   [0x3C8000..0x3D0000) PBT_DF2_MS_META_OFF (32 KiB; 0x6800 B staged via rep movsq)
;   [0x3D0000..0x400000) PBT_GDN_DESC_OFF (192 KiB)
%define PBT_DF2_MS_QMD_OFF          0x3B0000
%define PBT_DF2_MS_MAX_QMDS         96
%define PBT_DF2_MS_META_OFF         0x3C8000
%define PBT_DF2_MS_META_BYTES       0x6800
%define DF2MS_STATE_OFF             0x0000              ; [+16]=n_mask, [+40]=seq, [+48]=B_ctx, [+64]=n_supp
%define DF2MS_DUMMY_ST_OFF          0x0100              ; [+16]=B_blk (k_embed / k_swiglu_batch_f16_q38)
%define DF2MS_TOKS_OFF              0x0200              ; [32] u32 ([anchor_u, mask x 7])
%define DF2MS_SLOT_DESC_OFF         0x0300              ; [4] x 64 B Df2SlotDesc
%define DF2MS_CTX_DESC_OFF          0x0400              ; [16] x 32 B Df2CtxTokDesc
%define DF2MS_MASK_MAP_OFF          0x0600              ; [16] u32 (u*8 + 1 + k)
%define DF2MS_RCOS_CTX_OFF          0x0800              ; [16, 64] f32 = 4 KiB
%define DF2MS_RSIN_CTX_OFF          0x1800              ; [16, 64] f32 = 4 KiB
%define DF2MS_RCOS_BLK_OFF          0x2800              ; [32, 64] f32 = 8 KiB
%define DF2MS_RSIN_BLK_OFF          0x4800              ; [32, 64] f32 = 8 KiB (ends 0x6800)
%define DF2MS_SWA_SK_STRIDE         0x110000            ; 1.0625 MiB/slot (4 slots = 4.25 MiB <= 10 MiB ACT_SK)
%define DF2MS_SWA_SPLIT_K           16
%define DF2MS_MAX_CTX_TOKS          16
%define DF2MS_MAX_MASK_TOKS         16
%ifndef CTRL_PB_DF2_MS_OFF
%define CTRL_PB_DF2_MS_OFF          0x0600
%endif
%ifndef CTRL_PBT_DF2_T16_VAL_OFF
%define CTRL_PBT_DF2_T16_VAL_OFF    0xC800
%endif
%ifndef CTRL_PBT_DF2_T16_ID_OFF
%define CTRL_PBT_DF2_T16_ID_OFF     0xCC00
%endif
%ifndef VOCAB_SIZE
%define VOCAB_SIZE                  248320
%endif

; Per-slot probabilistic sampling block constants & arg structs (0 B GPU VRAM!)
%define JSPEC_PRES_BYTES            31040               ; 3880 * 8 B (248,320 bits)
%define JSPEC_DRAFT_SLOT_ELEMS      140                 ; 7 * 20 elements/slot
%define JSPEC_DRAFT_SLOT_BYTES      560                 ; 7 * 20 * 4 B/slot

%define JSDA_T16_VAL                0                   ; const f32* [n_steps, 16]
%define JSDA_T16_ID                 8                   ; const u32* [n_steps, 16]
%define JSDA_CFG                    16                  ; const Pr7SamplerCfg*
%define JSDA_RNG                    24                  ; Pr7RngState*
%define JSDA_PRES                   32                  ; Pr7PresenceSet*
%define JSDA_OUT_VIDS               40                  ; u32* [1 + n_steps]
%define JSDA_OUT_PROBS              48                  ; f32* [n_steps, 20]
%define JSDA_OUT_IDS                56                  ; u32* [n_steps, 20]
%define JSDA_N_STEPS                64                  ; u32 (1..7)
%define JSDA_ANCHOR                 68                  ; u32
%define JSDA_SIZE                   72

%define JSVA_VERIFY_IDS             0                   ; const u32* [r_s]
%define JSVA_DRAFT_PROBS            8                   ; const f32* [(r_s-1)*20]
%define JSVA_DRAFT_IDS              16                  ; const u32* [(r_s-1)*20]
%define JSVA_TARGET_VALS            24                  ; const f32* [r_s*20]
%define JSVA_TARGET_IDS             32                  ; const u32* [r_s*20]
%define JSVA_CFG                    40                  ; const Pr7SamplerCfg*
%define JSVA_RNG                    48                  ; Pr7RngState*
%define JSVA_PRES                   56                  ; Pr7PresenceSet*
%define JSVA_OUT_COMMITTED          64                  ; u32* [r_s]
%define JSVA_R_S                    72                  ; u32 (1..8)
%define JSVA_MARK_COMMIT            76                  ; u32 (0/1)
%define JSVA_SIZE                   80

; Reusable G_ACT_VA scratch offsets during Phase A draft (0 overlap with live buffers!)
%define DF2MS_RES_F32_OFF           ACT_X_OFF
%define DF2MS_XF16_OFF              ACT_XF16_OFF
%define DF2MS_NORM_F32_OFF          (ACT_BUFA_OFF + 0x000000)   ; [32, 5120] f32 = 640 KiB
%define DF2MS_DYN_FIN_OFF           (ACT_BUFA_OFF + 0x100000)   ; [32, 640]  f32 =  80 KiB
%define DF2MS_Q_BLK_OFF             (ACT_BUFA_OFF + 0x140000)   ; [32, 2048] f32 = 256 KiB
%define DF2MS_K_BLK_OFF             (ACT_BUFA_OFF + 0x180000)   ; [32, 512]  f16 =  32 KiB
%define DF2MS_V_BLK_OFF             (ACT_BUFA_OFF + 0x190000)   ; [32, 512]  f16 =  32 KiB
%define DF2MS_MASK_XF16_OFF         (ACT_BUFA_OFF + 0x1A0000)   ; [16, 5120] f16 = 160 KiB
%define DF2MS_UNARY_OFF             (ACT_BUFA_OFF + 0x1E0000)   ; [16, 16]   f32 =   1 KiB
%define DF2MS_CAND_ID_OFF           (ACT_BUFA_OFF + 0x1E1000)   ; [16, 16]   u32 =   1 KiB
%define DF2MS_MLP_F16_OFF           (ACT_BUFB_OFF + 0x000000)   ; U=2 fused SwiGLU [16, 8704] f16 = 272 KiB
%define DF2MS_GATE_F32_OFF          (ACT_BUFB_OFF + 0x000000)   ; U=3..4 [32, 8704] f32 = 1.06 MiB
%define DF2MS_UP_F32_OFF            (ACT_BUFB_OFF + 0x200000)   ; U=3..4 [32, 8704] f32 = 1.06 MiB
%define DF2MS_CTX_5LKV_OFF          ACT_BUFC_OFF                ; [16, 5120] f32 = 320 KiB
%define DF2MS_QKV_F32_OFF           ACT_BUFC_OFF                ; [32, 3072] f32 = 384 KiB
%define DF2MS_SUPP_LOGITS_OFF       0x1000000                   ; inside 176 MiB G_WF16_VA (after <=7.6 MiB base)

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
global g_kv_k8v4
section .bss
alignb 4
g_kv_k8v4:      resd 1
%endif ; JSPEC_PURE_ONLY

global jspec_default_width, jspec_is_tap_layer
global jspec_slot_ring_offset, jspec_slot_mechd_offset
global jspec_check_vram_admission, jspec_pack_slot_plan
global jspec_greedy_accept_u32, jspec_commit_slot_meta
global jspec_scan_qmd_ring_refs, jspec_df2_active_sk
global jspec_merge_t20_pair, jspec_remap_u32_lut
%ifdef SAMPLER_X86_INC
global jspec_sample_draft_block, jspec_verify_reject_slot
%endif

%ifndef JSPEC_PURE_ONLY
global g_bench_jspec, g_jspec_inited, g_jspec_max_slots, g_jspec_build_mode
global q38_jspec_preflight_init, q38_jspec_init, q38_jspec_shutdown
global q38_jspec_bind_df2_slot, q38_jspec_begin_slot, q38_jspec_flush_slot
global q38_jspec_step, q38_run_bench_joint_spec
global q38_jspec_get_slot_pos, q38_jspec_drain_all_taps, q38_jspec_deactivate_slot
global q38_jspec_zero_slot_ring, q38_jspec_copy_ring_from_slot0
global q38_jspec_finish_stage0_slot, q38_jspec_init_ragged_slot
global q38_jspec_prefill_ragged_chunk
global q38_jspec_config_slot_sampler, q38_jspec_stage0_prep_sampler
global q38_jspec_stage0_finish_sampler, q38_jspec_note_slot_token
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

    ; b_max * max_seq * (13,312 B K8V4 or 17,408 B Q8_0_64) KV across all slots
    mov     r10d, esi
    mov     r11d, edx
    imul    r10, r11
    mov     rcx, JSPEC_KV_Q8_B_PER_TOK
    cmp     dword [rel g_kv_k8v4], 0
    je      .jva_kv_bpt
    mov     rcx, JSPEC_KV_K8V4_B_PER_TOK
.jva_kv_bpt:
    imul    r10, rcx
    add     rax, r10

    ; Shared G_ROPE_VA: max_seq * 256 B + 256 B inv_freq_f64
    shl     r11, 8
    add     r11, 256
    add     rax, r11

%ifndef JSPEC_PURE_ONLY
    ; Optional --frspec 1bit / 1bit-1k persistent index (+78 MiB/GPU 2 MiB-aligned)
    cmp     dword [rel g_lmh_1bit_kg], 0
    je      .jva_no_1bit
    add     rax, LMH1B_ALLOC_BYTES
.jva_no_1bit:
%endif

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

; jspec_df2_active_sk(edi = max_ctx_len) -> eax = active Split-K count in [1, 16]
;   Matches k_df2_swa_attn_b8_hmma_ms_sm70 (W=2048, split_k=16):
;   Split 0 is always active (draft block); for s in 1..255, chunk=16 -> ceil(s/16);
;   for s >= 256, n_ctx = min(s, 2047) >= 256 -> all 16 splits active (15*chunk < n_ctx).
jspec_df2_active_sk:
    test    edi, edi
    jnz     .jdas_nz
    mov     eax, 1
    ret
.jdas_nz:
    cmp     edi, (DF2MS_SWA_SPLIT_K * 16)
    jb      .jdas_trim
    mov     eax, DF2MS_SWA_SPLIT_K
    ret
.jdas_trim:
    lea     eax, [edi + 15]
    shr     eax, 4
    ret

; jspec_merge_t20_pair(rdi = const f32 *val_a, rsi = const u32 *id_a,
;                      rdx = const f32 *val_b, rcx = const u32 *id_b,
;                      r8  = f32 *out_val,     r9  = u32 *out_id) -> eax = out_id[0]
;   Exact NaN-safe 20+20 -> Top-20 merger using strict total order (val DESC, id ASC).
;   Matches k_pr7_top20_merge_sm70 & greedy argmax tie-break identically!
jspec_merge_t20_pair:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    test    r8, r8
    jz      .jmt_null
    test    r9, r9
    jz      .jmt_null
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx

    mov     eax, 0xFF800000
    mov     edx, 0xFFFFFFFF
    xor     ecx, ecx
.jmt_init:
    mov     [r8 + rcx*4], eax
    mov     [r9 + rcx*4], edx
    inc     ecx
    cmp     ecx, 20
    jb      .jmt_init

    xor     ebp, ebp                        ; pass 0 = A, pass 1 = B
.jmt_pass:
    mov     rdi, r12
    mov     rsi, r13
    test    ebp, ebp
    jz      .jmt_src_ok
    mov     rdi, r14
    mov     rsi, r15
.jmt_src_ok:
    test    rdi, rdi
    jz      .jmt_pass_nx
    test    rsi, rsi
    jz      .jmt_pass_nx

    xor     ebx, ebx
.jmt_cand_lp:
    cmp     ebx, 20
    jae     .jmt_pass_nx
    mov     edx, [rsi + rbx*4]
    cmp     edx, 0xFFFFFFFF
    je      .jmt_cand_nx
    movss   xmm0, [rdi + rbx*4]
    ucomiss xmm0, xmm0
    jp      .jmt_cand_nx

    cmp     dword [r9 + 19*4], 0xFFFFFFFF
    je      .jmt_ins_start
    movss   xmm1, [r8 + 19*4]
    ucomiss xmm0, xmm1
    jb      .jmt_cand_nx
    ja      .jmt_ins_start
    cmp     edx, [r9 + 19*4]
    jae     .jmt_cand_nx

.jmt_ins_start:
    mov     ecx, 19
.jmt_ins_lp:
    test    ecx, ecx
    jz      .jmt_place
    lea     eax, [ecx - 1]
    cmp     dword [r9 + rax*4], 0xFFFFFFFF
    je      .jmt_shift
    movss   xmm1, [r8 + rax*4]
    ucomiss xmm0, xmm1
    ja      .jmt_shift
    jb      .jmt_place
    cmp     edx, [r9 + rax*4]
    jae     .jmt_place
.jmt_shift:
    mov     r10d, [r8 + rax*4]
    mov     [r8 + rcx*4], r10d
    mov     r11d, [r9 + rax*4]
    mov     [r9 + rcx*4], r11d
    mov     ecx, eax
    jmp     .jmt_ins_lp
.jmt_place:
    movss   [r8 + rcx*4], xmm0
    mov     [r9 + rcx*4], edx
.jmt_cand_nx:
    inc     ebx
    jmp     .jmt_cand_lp

.jmt_pass_nx:
    inc     ebp
    cmp     ebp, 2
    jb      .jmt_pass

    mov     eax, [r9]
    jmp     .jmt_ret
.jmt_null:
    mov     eax, 0xFFFFFFFF
.jmt_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; jspec_remap_u32_lut(rdi = u32 *ids, esi = count, rdx = const u32 *perm_lut_or_null)
;   In-place canonical perm_lut remap with VOCAB_SIZE OOB guard (0xFFFFFFFF preserved).
jspec_remap_u32_lut:
    test    rdi, rdi
    jz      .jrl_ret
    test    rdx, rdx
    jz      .jrl_ret
    xor     ecx, ecx
.jrl_lp:
    cmp     ecx, esi
    jae     .jrl_ret
    mov     eax, [rdi + rcx*4]
    cmp     eax, VOCAB_SIZE
    jae     .jrl_nx
    mov     eax, [rdx + rax*4]
    mov     [rdi + rcx*4], eax
.jrl_nx:
    inc     ecx
    jmp     .jrl_lp
.jrl_ret:
    ret

%ifdef SAMPLER_X86_INC
; jspec_sample_draft_block(rdi = const JSpecDraftArgs *a)
;   Samples n_steps (1..7) draft tokens from merged canonical Top-16 logits/IDs,
;   records draft_probs/draft_ids (padded 16..19 = {0.0f, 0xFFFFFFFF}), and
;   tentatively marks/restores presence bits without leaking rejected drafts.
jspec_sample_draft_block:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame: 6*8 + 8 + 40 = 96 B (16B aligned).
    ;   [rsp+0]     outgoing 7th arg (out_probs) for pr7_sample_top20
    ;   [rsp+8..15] u8 orig_pres[8]
    ;   [rsp+16]    u32 n_steps
    sub     rsp, 40
    test    rdi, rdi
    jz      .jsdb_ret
    mov     r12, rdi
    mov     r13, [r12 + JSDA_OUT_VIDS]
    test    r13, r13
    jz      .jsdb_ret
    mov     eax, [r12 + JSDA_ANCHOR]
    mov     [r13], eax
    mov     eax, [r12 + JSDA_N_STEPS]
    test    eax, eax
    jle     .jsdb_ret
    cmp     eax, 7
    ja      .jsdb_ret
    mov     [rsp + 16], eax

    xor     ebx, ebx
.jsdb_lp:
    cmp     ebx, [rsp + 16]
    jge     .jsdb_restore
    mov     r14d, ebx
    shl     r14d, 6                         ; j * 16 * 4
    mov     r15d, ebx
    imul    r15d, 80                        ; j * 20 * 4
    mov     rax, [r12 + JSDA_OUT_PROBS]
    add     rax, r15
    mov     [rsp + 0], rax                  ; 7th arg out_probs
    mov     rdi, [r12 + JSDA_T16_VAL]
    add     rdi, r14
    mov     rsi, [r12 + JSDA_T16_ID]
    add     rsi, r14
    mov     edx, 16
    mov     rcx, [r12 + JSDA_CFG]
    mov     r8,  [r12 + JSDA_RNG]
    mov     r9,  [r12 + JSDA_PRES]
    call    pr7_sample_top20
    mov     ebp, eax
    mov     [r13 + rbx*4 + 4], ebp

    ; Copy 16 IDs -> out_ids[j*20..+15] and pad slots 16..19 with {0.0f, 0xFFFFFFFF}
    cld
    mov     rsi, [r12 + JSDA_T16_ID]
    add     rsi, r14
    mov     rdi, [r12 + JSDA_OUT_IDS]
    add     rdi, r15
    mov     ecx, 16
    rep     movsd
    mov     dword [rdi + 0],  0xFFFFFFFF
    mov     dword [rdi + 4],  0xFFFFFFFF
    mov     dword [rdi + 8],  0xFFFFFFFF
    mov     dword [rdi + 12], 0xFFFFFFFF
    mov     rdi, [r12 + JSDA_OUT_PROBS]
    add     rdi, r15
    xor     eax, eax
    mov     [rdi + 64], eax
    mov     [rdi + 68], eax
    mov     [rdi + 72], eax
    mov     [rdi + 76], eax

    ; Tentatively mark sampled draft token in pres (saving prior bit for reverse restore)
    mov     rdi, [r12 + JSDA_PRES]
    test    rdi, rdi
    jz      .jsdb_nx
    mov     esi, ebp
    call    pr7_presence_has
    mov     [rsp + 8 + rbx], al
    mov     rdi, [r12 + JSDA_PRES]
    mov     esi, ebp
    call    pr7_presence_mark
.jsdb_nx:
    inc     ebx
    jmp     .jsdb_lp

.jsdb_restore:
    mov     r8, [r12 + JSDA_PRES]
    test    r8, r8
    jz      .jsdb_ret
    mov     ebx, [rsp + 16]
.jsdb_rlp:
    dec     ebx
    js      .jsdb_ret
    cmp     byte [rsp + 8 + rbx], 0
    jne     .jsdb_rlp
    mov     eax, [r13 + rbx*4 + 4]
    cmp     eax, PR7_VOCAB_MAX
    jae     .jsdb_rlp
    mov     ecx, eax
    shr     eax, 6
    and     ecx, 63
    btr     [r8 + rax*8], rcx
    jmp     .jsdb_rlp

.jsdb_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; jspec_verify_reject_slot(rdi = const JSpecVerifyArgs *a) -> eax = a_s (1..r_s) or -1
;   Materializes target_probs[0..r_s-1][0..19] with tentative presence bits, restores
;   tentative bits cleanly, executes lossless pr7_df2_reject_sample, and optionally
;   marks ONLY the a_s committed tokens in pres!
jspec_verify_reject_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame: 6*8 + 8 + 760 = 816 B (16B aligned).
    ;   [rsp+0]      outgoing 7th arg (out_probs) for pr7_sample_top20
    ;   [rsp+8..15]  u8 orig_pres[8]
    ;   [rsp+16..95] Pr7Df2RejectArgs (80 B)
    ;   [rsp+96..735] f32 target_probs[8 * 20] (640 B)
    ;   [rsp+736]    u32 r_s
    ;   [rsp+740]    u32 a_s
    sub     rsp, 760
    test    rdi, rdi
    jz      .jsvr_err
    mov     r12, rdi
    mov     eax, [r12 + JSVA_R_S]
    cmp     eax, 1
    jb      .jsvr_err
    cmp     eax, 8
    ja      .jsvr_err
    mov     [rsp + 736], eax
    cmp     qword [r12 + JSVA_TARGET_VALS], 0
    je      .jsvr_err
    cmp     qword [r12 + JSVA_TARGET_IDS], 0
    je      .jsvr_err
    cmp     qword [r12 + JSVA_CFG], 0
    je      .jsvr_err
    cmp     qword [r12 + JSVA_OUT_COMMITTED], 0
    je      .jsvr_err

    ; 1. Materialize exact target_probs[0..r_s-1][0..19] with matching tentative presence bits
    xor     ebx, ebx
.jsvr_plp:
    cmp     ebx, [rsp + 736]
    jge     .jsvr_prestore
    test    ebx, ebx
    jz      .jsvr_no_mark
    mov     r8, [r12 + JSVA_PRES]
    test    r8, r8
    jz      .jsvr_no_mark
    mov     r9, [r12 + JSVA_VERIFY_IDS]
    mov     ebp, [r9 + rbx*4]
    mov     rdi, r8
    mov     esi, ebp
    call    pr7_presence_has
    mov     [rsp + 8 + rbx - 1], al
    mov     rdi, [r12 + JSVA_PRES]
    mov     esi, ebp
    call    pr7_presence_mark
.jsvr_no_mark:
    mov     r15d, ebx
    imul    r15d, 80
    lea     rax, [rsp + 96 + r15]
    mov     [rsp + 0], rax                  ; 7th arg out_probs
    mov     rdi, [r12 + JSVA_TARGET_VALS]
    add     rdi, r15
    mov     rsi, [r12 + JSVA_TARGET_IDS]
    add     rsi, r15
    mov     edx, 20
    mov     rcx, [r12 + JSVA_CFG]
    xor     r8d, r8d                        ; rng = NULL (compute probs only, 0 RNG draws!)
    mov     r9,  [r12 + JSVA_PRES]
    call    pr7_sample_top20
    inc     ebx
    jmp     .jsvr_plp

.jsvr_prestore:
    mov     r8, [r12 + JSVA_PRES]
    test    r8, r8
    jz      .jsvr_reject
    mov     r9, [r12 + JSVA_VERIFY_IDS]
    mov     ebx, [rsp + 736]
    dec     ebx
.jsvr_rlp:
    dec     ebx
    js      .jsvr_reject
    cmp     byte [rsp + 8 + rbx], 0
    jne     .jsvr_rlp
    mov     eax, [r9 + rbx*4 + 4]
    cmp     eax, PR7_VOCAB_MAX
    jae     .jsvr_rlp
    mov     ecx, eax
    shr     eax, 6
    and     ecx, 63
    btr     [r8 + rax*8], rcx
    jmp     .jsvr_rlp

.jsvr_reject:
    mov     rax, [r12 + JSVA_VERIFY_IDS]
    mov     [rsp + 16 + DF2R_VERIFY_IDS], rax
    mov     rax, [r12 + JSVA_DRAFT_PROBS]
    mov     [rsp + 16 + DF2R_DRAFT_PROBS], rax
    mov     rax, [r12 + JSVA_DRAFT_IDS]
    mov     [rsp + 16 + DF2R_DRAFT_IDS], rax
    lea     rax, [rsp + 96]
    mov     [rsp + 16 + DF2R_TARGET_PROBS], rax
    mov     rax, [r12 + JSVA_TARGET_IDS]
    mov     [rsp + 16 + DF2R_TARGET_IDS], rax
    mov     rax, [r12 + JSVA_RNG]
    mov     [rsp + 16 + DF2R_RNG], rax
    mov     rax, [r12 + JSVA_OUT_COMMITTED]
    mov     [rsp + 16 + DF2R_OUT_COMMITTED], rax
    mov     eax, [rsp + 736]
    mov     [rsp + 16 + DF2R_B], eax
    mov     dword [rsp + 16 + DF2R_K], 20
    mov     rcx, [r12 + JSVA_CFG]
    movss   xmm0, [rcx + SCFG_TEMPERATURE]
    xorps   xmm1, xmm1
    mov     eax, 1
    ucomiss xmm0, xmm1
    jbe     .jsvr_gset
    xor     eax, eax
.jsvr_gset:
    mov     [rsp + 16 + DF2R_GREEDY_FLAG], eax
    mov     dword [rsp + 16 + DF2R_PAD], 0
    mov     qword [rsp + 16 + DF2R_RESERVED], 0
    lea     rdi, [rsp + 16]
    call    pr7_df2_reject_sample
    test    eax, eax
    jle     .jsvr_err
    mov     [rsp + 740], eax

    ; Mark ONLY the a_s committed tokens in pres when requested
    cmp     dword [r12 + JSVA_MARK_COMMIT], 0
    je      .jsvr_ok
    cmp     qword [r12 + JSVA_PRES], 0
    je      .jsvr_ok
    xor     ebx, ebx
.jsvr_mk_lp:
    cmp     ebx, [rsp + 740]
    jge     .jsvr_ok
    mov     rax, [r12 + JSVA_OUT_COMMITTED]
    mov     esi, [rax + rbx*4]
    mov     rdi, [r12 + JSVA_PRES]
    call    pr7_presence_mark
    inc     ebx
    jmp     .jsvr_mk_lp

.jsvr_ok:
    mov     eax, [rsp + 740]
    jmp     .jsvr_ret
.jsvr_err:
    mov     eax, -1
.jsvr_ret:
    add     rsp, 760
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif ; SAMPLER_X86_INC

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
alignb 64
g_df2_ms_cache_key:     resq 1              ; 0 = unbuilt; packed (u_draft, has_ctx, has_lut, n_mask, m_base)
g_df2_ms_nqmd:          resd 2
g_df2_ms_ovf:           resd 1              ; set if QMD count > PBT_DF2_MS_MAX_QMDS
g_df2_ms_last_bctx:     resd 1
g_df2_ms_last_ask:      resd 1
g_df2_ms_first_qmd:     resq 2
g_df2_ms_last_qmd:      resq 2
g_df2_ms_p2a_gath_qmd:  resq 2
g_df2_ms_p2a_ar_qmd:    resq 2
g_df2_ms_p2a_ring_qmd:  resq 2
g_df2_ms_swa_s1_qmd:    resq (2 * 5)        ; [rank * 5 + layer]
alignb 64
g_df2_ms_stage:         resb PBT_DF2_MS_META_BYTES ; 26 KiB CPU-cached staging blasted to BAR1 WC
alignb 64
g_jspec_samp_active:    resd JSPEC_MAX_SLOTS       ; 0 = greedy fast path, 1 = per-slot sampling active
alignb 64
g_jspec_samp_cfg:       resb (JSPEC_MAX_SLOTS * 32) ; 4 x 32 B Pr7SamplerCfg
alignb 64
g_jspec_samp_rng:       resb (JSPEC_MAX_SLOTS * 16) ; 4 x 16 B Pr7RngState
alignb 64
g_jspec_draft_probs:    resd (JSPEC_MAX_SLOTS * JSPEC_DRAFT_SLOT_ELEMS) ; 4 x 7 x 20 f32 = 2240 B
alignb 64
g_jspec_draft_ids:      resd (JSPEC_MAX_SLOTS * JSPEC_DRAFT_SLOT_ELEMS) ; 4 x 7 x 20 u32 = 2240 B
alignb 64
g_jspec_samp_pres:      resb (JSPEC_MAX_SLOTS * JSPEC_PRES_BYTES)       ; 4 x 31,040 B = 124,160 B host RAM (0 B VRAM!)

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
    xor     r8d, r8d
    xor     r9d, r9d
    cmp     dword [rel g_jspec_build_mode], 0
    je      .pat_wr_tap
    mov     [rsp + 0], rdx
    mov     edi, r14d
    mov     esi, r13d
    call    df2_tap_info
    mov     r8, rax
    mov     r9d, edx
    mov     rdx, [rsp + 0]
.pat_wr_tap:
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

    ; Zero metadata table & per-slot sampler flags
    cld
    lea     rdi, [rel g_jspec_meta]
    xor     eax, eax
    mov     rcx, (JSPEC_MAX_SLOTS * JSPEC_META_SIZE) / 8
    rep     stosq
    mov     qword [rel g_jspec_samp_active + 0], 0
    mov     qword [rel g_jspec_samp_active + 8], 0
    mov     [rel g_jspec_max_slots], r13d
    mov     qword [rel g_df2_ms_cache_key], 0
    mov     dword [rel g_df2_ms_last_bctx], 0
    mov     dword [rel g_df2_ms_last_ask], 0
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
    mov     qword [rel g_jspec_samp_active + 0], 0
    mov     qword [rel g_jspec_samp_active + 8], 0
    mov     qword [rel g_jspec_slab_bytes], 0
    mov     qword [rel g_df2_ms_cache_key], 0
    mov     dword [rel g_df2_ms_last_bctx], 0
    mov     dword [rel g_df2_ms_last_ask], 0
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
    sub     rsp, 232                        ; 6*8 + 8 + 232 = 288 (16B aligned)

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

    ; Determine whether ANY active slot in this batch requires probabilistic sampling / presence_penalty
    xor     ecx, ecx                        ; any_samp = 0
    xor     ebx, ebx
    mov     r8, [rsp + 0]
    lea     r9, [rel g_jspec_samp_active]
.jst_chk_samp:
    cmp     ebx, [rsp + 16]
    jae     .jst_chk_samp_dn
    mov     eax, [r8 + rbx*4]
    or      ecx, [r9 + rax*4]
    inc     ebx
    jmp     .jst_chk_samp
.jst_chk_samp_dn:
    xor     eax, eax
    test    ecx, ecx
    setnz   al
    mov     [rsp + 68], eax                 ; any_samp (0 = all-greedy fast path, 1 = Top-20 merge)

    ; Phase A: DFlash2 draft across active slots (reads previous step taps)
    call    sys_clock_ns
    mov     [rsp + 40], rax
%ifndef DF2_MULTISLOT_LEGACY
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     edx, [rsp + 16]
    lea     rcx, [rsp + 48]                 ; row_offs[4]
    call    jspec_try_batched_draft
    test    eax, eax
    jz      .jst_drf_dn                     ; 0 = batched dual-GPU draft done!
    js      .jst_err                        ; -1 = GPU timeout/error
%endif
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
    test    rax, rax
    js      .jst_err_unbind
    mov     edi, CTRL_PB_DF2_DRF_OFF
    mov     esi, G_DF2_DRF_LAST
    call    submit_and_wait_dual
    test    rax, rax
    js      .jst_err_unbind

    lea     rcx, [rel g_jspec_samp_active]
    cmp     dword [rcx + r12*4], 0
    jne     .jst_full_samp_drf
    cld
    mov     rsi, [rel g_dev + G_CTRL_VA]
    add     rsi, CTRL_DF2_VERIFY_OFF
    lea     rdi, [rel g_jspec_packed_toks]
    lea     rdi, [rdi + r14*4]
    mov     ecx, r13d
    rep     movsd
    jmp     .jst_full_clr_ctx

.jst_full_samp_drf:
    ; Single-slot serial fallback with sampling: GPU 0 k_df2_top16_merge_sm70 (and optional
    ; k_frspec_remap_top16_sm70) already wrote merged canonical [7, 16] Top-16 logits & IDs
    ; directly to CPU-cached G_CTRL_VA[0] + CTRL_DF2_T16_{VAL,ID}_OFF with QMD_DW11_SYSMEMBAR!
    lfence
    mov     rax, [rel g_dev + G_CTRL_VA]
    lea     rcx, [rax + CTRL_DF2_T16_VAL_OFF]
    mov     [rsp + 72 + JSDA_T16_VAL], rcx
    lea     rcx, [rax + CTRL_DF2_T16_ID_OFF]
    mov     [rsp + 72 + JSDA_T16_ID], rcx
    mov     eax, r12d
    shl     eax, 5
    lea     rcx, [rel g_jspec_samp_cfg]
    add     rcx, rax
    mov     [rsp + 72 + JSDA_CFG], rcx
    mov     eax, r12d
    shl     eax, 4
    lea     rcx, [rel g_jspec_samp_rng]
    add     rcx, rax
    mov     [rsp + 72 + JSDA_RNG], rcx
    mov     rax, r12
    imul    rax, JSPEC_PRES_BYTES
    lea     rcx, [rel g_jspec_samp_pres]
    add     rcx, rax
    mov     [rsp + 72 + JSDA_PRES], rcx
    lea     rcx, [rel g_jspec_packed_toks]
    lea     rcx, [rcx + r14*4]
    mov     [rsp + 72 + JSDA_OUT_VIDS], rcx
    mov     rax, r12
    imul    rax, JSPEC_DRAFT_SLOT_BYTES
    lea     rcx, [rel g_jspec_draft_probs]
    add     rcx, rax
    mov     [rsp + 72 + JSDA_OUT_PROBS], rcx
    lea     rcx, [rel g_jspec_draft_ids]
    add     rcx, rax
    mov     [rsp + 72 + JSDA_OUT_IDS], rcx
    lea     eax, [r13d - 1]
    mov     [rsp + 72 + JSDA_N_STEPS], eax
    mov     eax, [r15 + JSPEC_META_ANCHOR]
    mov     [rsp + 72 + JSDA_ANCHOR], eax
    lea     rdi, [rsp + 72]
    call    jspec_sample_draft_block

.jst_full_clr_ctx:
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
    mov     eax, [rsp + 68]
    mov     [rel g_pbt_want_t20], eax
    mov     dword [rel g_jspec_build_mode], 1
    mov     rdi, [rsp + 0]
    lea     rsi, [rel g_jspec_packed_toks]
    mov     rdx, [rsp + 8]
    mov     ecx, [rsp + 16]
    lea     r8,  [rel g_jspec_target_toks]
    call    q38_batch_forward_ragged
    mov     dword [rel g_jspec_build_mode], 0
    mov     dword [rel g_pbt_want_t20], 0
    test    eax, eax
    js      .jst_err

    call    sys_clock_ns
    sub     rax, [rsp + 40]
    add     [rel g_jspec_verify_ns], rax

    ; Phase C: Independent per-slot greedy OR probabilistic rejection acceptance + commit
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

    ; Compute out_dst = out_acc_toks + ebx * 8 * 4 B -> r15
    mov     r15, [rsp + 24]
    mov     eax, ebx
    shl     eax, 5
    add     r15, rax

    lea     rcx, [rel g_jspec_samp_active]
    cmp     dword [rcx + r12*4], 0
    jne     .jst_acc_samp

    ; Greedy slot fast path (100% bit-exact!)
    lea     rdi, [rel g_jspec_packed_toks]
    lea     rdi, [rdi + r14*4]
    lea     rsi, [rel g_jspec_target_toks]
    lea     rsi, [rsi + r14*4]
    mov     edx, r13d
    mov     ecx, r13d
    call    jspec_greedy_accept_u32
    mov     ebp, eax                        ; a_s (1..r_s)

    cld
    lea     rsi, [rel g_jspec_target_toks]
    lea     rsi, [rsi + r14*4]
    mov     rdi, r15
    mov     ecx, ebp
    rep     movsd
    jmp     .jst_acc_commit

.jst_acc_samp:
    ; Sampled slot lossless Leviathan/Chen rejection sampling (+ presence_penalty)
    lea     rax, [rel g_jspec_packed_toks]
    lea     rax, [rax + r14*4]
    mov     [rsp + 144 + JSVA_VERIFY_IDS], rax
    mov     rax, r12
    imul    rax, JSPEC_DRAFT_SLOT_BYTES
    lea     rcx, [rel g_jspec_draft_probs]
    add     rcx, rax
    mov     [rsp + 144 + JSVA_DRAFT_PROBS], rcx
    lea     rcx, [rel g_jspec_draft_ids]
    add     rcx, rax
    mov     [rsp + 144 + JSVA_DRAFT_IDS], rcx
    mov     eax, r14d
    imul    eax, 80                         ; row_off * 20 * 4 B
    lea     rcx, [rel g_pbt_merged_t20_val]
    add     rcx, rax
    mov     [rsp + 144 + JSVA_TARGET_VALS], rcx
    lea     rcx, [rel g_pbt_merged_t20_id]
    add     rcx, rax
    mov     [rsp + 144 + JSVA_TARGET_IDS], rcx
    mov     eax, r12d
    shl     eax, 5
    lea     rcx, [rel g_jspec_samp_cfg]
    add     rcx, rax
    mov     [rsp + 144 + JSVA_CFG], rcx
    mov     eax, r12d
    shl     eax, 4
    lea     rcx, [rel g_jspec_samp_rng]
    add     rcx, rax
    mov     [rsp + 144 + JSVA_RNG], rcx
    mov     rax, r12
    imul    rax, JSPEC_PRES_BYTES
    lea     rcx, [rel g_jspec_samp_pres]
    add     rcx, rax
    mov     [rsp + 144 + JSVA_PRES], rcx
    mov     [rsp + 144 + JSVA_OUT_COMMITTED], r15
    mov     [rsp + 144 + JSVA_R_S], r13d
    mov     dword [rsp + 144 + JSVA_MARK_COMMIT], 1
    lea     rdi, [rsp + 144]
    call    jspec_verify_reject_slot
    test    eax, eax
    jle     .jst_err
    mov     ebp, eax                        ; a_s (1..r_s)

.jst_acc_commit:
    mov     rax, [rsp + 32]
    mov     [rax + rbx*4], ebp

    mov     eax, r12d
    shl     eax, 5
    lea     rdi, [rel g_jspec_meta]
    add     rdi, rax
    lea     rsi, [rel g_pbt_slot_pos]
    lea     rsi, [rsi + r12*4]
    mov     edx, ebp
    lea     eax, [ebp - 1]
    mov     ecx, [r15 + rax*4]              ; new anchor = out_acc_toks[i][a_s - 1]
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
    add     rsp, 232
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
    ;    Under --kv-k8v4, generate the unspeculated B=1 reference through single-slot
    ;    q38_batch_forward_ragged (slot=[0], ks=[1], n_active=1, g_jspec_build_mode=0,
    ;    g_pbt_tap_ar512=1) so ref, JointSpec, and post-flush verification share the exact
    ;    BN16 8-warp I8G64 K-reduction order AND the exact 5-tap AR512 RMSNorm trees on
    ;    layers [5,19,33,47,61] (zero cross-graph reduction-tree drift).
    ;    Default Q8_0_64 keeps the legacy cross-graph q38_forward_batch ref_b1 untouched.
.rbj_ref_go:
    mov     qword [rsp + 96], 0
    cmp     dword [rel g_kv_k8v4], 0
    je      .rbj_ref_start
    mov     dword [rel g_jspec_build_mode], 0
    mov     dword [rel g_pbt_want_t20], 0
    mov     dword [rel g_pbt_tap_ar512], 1
    mov     dword [rsp + 32], 0             ; slot_ids[0] = 0
    mov     dword [rsp + 48], 1             ; ks[0] = 1
.rbj_ref_start:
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
    cmp     dword [rel g_kv_k8v4], 0
    je      .rbj_ref_clk
    mov     [rel g_pbt_slot_pos], r14d
    mov     eax, [rel g_conv_parity]
    mov     [rel g_pbt_slot_cpar], eax
    mov     dword [rel g_pbt_slot_cseq], 0
.rbj_ref_clk:
    call    sys_clock_ns
    mov     [rsp + 16], rax
    mov     ebp, 1                          ; k = 1..n_gen (incl. post-flush check!)
.rbj_ref_tk:
    cmp     ebp, [rsp + 8]
    ja      .rbj_ref_tdn
    cmp     dword [rel g_kv_k8v4], 0
    jne     .rbj_ref_tk_k8v4
    lea     rdi, [r13 + rbp*4 - 4]
    mov     esi, 1
    mov     edx, r14d
    call    q38_forward_batch
    test    eax, eax
    js      .rbj_fail
    mov     [r13 + rbp*4], eax
    jmp     .rbj_ref_tk_nx
.rbj_ref_tk_k8v4:
    lea     rdi, [rsp + 32]                 ; slot_ids = {0}
    lea     rsi, [r13 + rbp*4 - 4]          ; tok_ids = &ref[s][k-1]
    lea     rdx, [rsp + 48]                 ; k_per_slot = {1}
    mov     ecx, 1                          ; n_active = 1
    lea     r8,  [r13 + rbp*4]              ; out_toks = &ref[s][k]
    call    q38_batch_forward_ragged
    test    eax, eax
    js      .rbj_fail
.rbj_ref_tk_nx:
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
    mov     dword [rel g_pbt_tap_ar512], 0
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
    mov     dword [rel g_pbt_cache_t20], 0
    mov     dword [rel g_pbt_cache_tap512], 0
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
    mov     eax, [rel g_kv_k8v4]
    mov     [rel g_pbt_tap_ar512], eax
    lea     rdi, [rsp + 32]
    lea     rsi, [rel g_jspec_packed_toks]
    lea     rdx, [rsp + 48]
    mov     ecx, [rsp + 0]
    lea     r8,  [rel g_jspec_target_toks]
    call    q38_batch_forward_ragged
    mov     dword [rel g_pbt_tap_ar512], 0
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
    mov     dword [rel g_pbt_tap_ar512], 0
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

; ============================================================================
; Batched Multi-Slot DFlash2 Draft (U = 2..4, B_blk = 8*U <= 32, +0 B VRAM)
;   Compiles out when -DDF2_MULTISLOT_LEGACY is defined for A/B verification.
; ============================================================================
%ifndef DF2_MULTISLOT_LEGACY

; jspec_fill_df2_rope_buf(rdi = cos_dst, rsi = sin_dst, edx = pos0, ecx = n_tok)
;   Writes [n_tok, 64] f32 NeoX RoPE cos & sin into separate dst buffers (CPU-cached).
jspec_fill_df2_rope_buf:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 24                         ; 5*8 + 8 + 24 = 72 (no calls inside)
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx
    mov     ebx, ecx
    xor     ebp, ebp
.jfr_tlp:
    cmp     ebp, ebx
    jge     .jfr_dn
    lea     eax, [r14d + ebp]
    cmp     dword [rel g_vis_active], 0
    je      .jfr_pok
    cmp     eax, [rel g_vis_prompt_len]
    jae     .jfr_pdec
    mov     rcx, rax
    imul    rcx, 12
    mov     rdx, [rel g_vis_thw_host]
    mov     eax, [rdx + rcx]
    jmp     .jfr_pok
.jfr_pdec:
    add     eax, [rel g_vis_rope_delta]
    jns     .jfr_pok
    xor     eax, eax
.jfr_pok:
    cvtsi2sd xmm1, eax
    movsd   [rsp + 8], xmm1
    xor     ecx, ecx
    lea     rdx, [rel g_df2_inv_freq]
.jfr_ilp:
    movsd   xmm0, [rsp + 8]
    mulsd   xmm0, [rdx + rcx*8]
    movsd   [rsp + 0], xmm0
    fld     qword [rsp + 0]
    fsincos
    mov     eax, ebp
    shl     eax, 6
    add     eax, ecx
    fstp    dword [rsp + 16]
    fstp    dword [rsp + 20]
    mov     r8d, [rsp + 16]
    mov     r9d, [rsp + 20]
    mov     [r12 + rax*4], r8d
    mov     [r13 + rax*4], r9d
    inc     ecx
    cmp     ecx, 64
    jl      .jfr_ilp
    inc     ebp
    jmp     .jfr_tlp
.jfr_dn:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; jspec_df2_ms_emit_qmd(r13 = rank, rsi = kern_sym, edx = gx, ecx = gy,
;                       r8d = bx, r9d = regs, [rsp+8] = smem) -> rax = qmd, rdx = cbuf0
;   Emits QMDv02_02 into g_pbt_qmd_va[rank] + PBT_DF2_MS_QMD_OFF with uniform
;   0x11 carveout, DEP0 chain, and NVLink watchdog trailer. Fail-closed on overflow.
jspec_df2_ms_emit_qmd:
    push    rbx
    push    rbp
    push    r12
    push    r14
    push    r15
    sub     rsp, 8                          ; caller pushed 8B smem -> 8+8+40+8 = 64 (16B aligned!)
    ; [rsp+48]=ret, [rsp+56]=smem
    mov     r14d, edx                       ; gx
    mov     r15d, ecx                       ; gy
    mov     r12d, r8d                       ; bx
    mov     ebp, r9d                        ; regs

    lea     rcx, [rel g_df2_ms_nqmd]
    mov     eax, [rcx + r13*4]
    cmp     eax, PBT_DF2_MS_MAX_QMDS
    jb      .jme_cap_ok
    mov     dword [rel g_df2_ms_ovf], 1
    ; Clamp slot index to last slot so caller's cbuf0 writes stay strictly in-bounds
    mov     eax, (PBT_DF2_MS_MAX_QMDS - 1)
    mov     ebx, eax
    shl     rbx, 10
    lea     rcx, [rel g_pbt_qmd_va]
    add     rbx, [rcx + r13*8]
    add     rbx, PBT_DF2_MS_QMD_OFF
    mov     rax, rbx
    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    jmp     .jme_ret
.jme_cap_ok:
    mov     ebx, eax
    inc     dword [rcx + r13*4]
    shl     rbx, 10
    lea     rcx, [rel g_pbt_qmd_va]
    add     rbx, [rcx + r13*8]
    add     rbx, PBT_DF2_MS_QMD_OFF

    test    eax, eax
    jnz     .jme_chain
    lea     rcx, [rel g_df2_ms_first_qmd]
    mov     [rcx + r13*8], rbx
    jmp     .jme_upd
.jme_chain:
    lea     rcx, [rbx - QSLOT_STRIDE]
    mov     rax, rbx
    shr     rax, 8
    mov     [rcx + QMD_DEP0_PTR_OFF], eax
    or      dword [rcx + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK
.jme_upd:
    lea     rcx, [rel g_df2_ms_last_qmd]
    mov     [rcx + r13*8], rbx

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
    mov     r9d, [rsp + 56]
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
    mov     rcx, r13
    imul    rcx, G_STRIDE
    lea     rsi, [rel g_dev]
    mov     rcx, [rsi + rcx + G_CTRL_VA]
    test    rcx, rcx
    jz      .jme_no_ab
    add     rcx, CTRL_NVL_ABORT_OFF
.jme_no_ab:
    mov     [rdx + NVL_WD_ABORT_C0], rcx
    mov     qword [rdx + NVL_WD_TIMEOUT_C0], 0
%ifndef DIA_I8G64_V2_C0
%define DIA_I8G64_V2_C0         0x2e8
%endif
    mov     ecx, [rel g_vfp6_i8g64_v2]
    mov     [rdx + DIA_I8G64_V2_C0], ecx
.jme_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r12
    pop     rbp
    pop     rbx
    ret

%macro DF2MS_Q 6
    push    qword %6
    lea     rsi, [rel %1]
    mov     edx, %2
    mov     ecx, %3
    mov     r8d, %4
    mov     r9d, %5
    call    jspec_df2_ms_emit_qmd
    add     rsp, 8
%endmacro

; jspec_df2_ms_emit_vfp6_gemm(r13=rank, eax=split_k, rdi=out_va, rsi=w_va,
;                             rdx=x_f16_va, rcx=state_va, r8d=M, r9d=K,
;                             [rsp+8]=B_imm, [rsp+16]=sysmembar)
;   Dispatches k_gemv_bn16_hmma_vfp6_pipe_sm70 (B<=16) or k_gemv_bn32_hmma_vfp6_v2_sm70 (B>16).
jspec_df2_ms_emit_vfp6_gemm:
    push    rbx
    sub     rsp, 48                         ; 1*8 + 8 + 48 = 64 (16B aligned)
    ; Caller args at [rsp + 64] = B_imm, [rsp + 72] = sysmembar
    mov     [rsp + 0],  rdi                 ; out_va
    mov     [rsp + 8],  rsi                 ; w_va
    mov     [rsp + 16], rdx                 ; x_f16_va
    mov     [rsp + 24], rcx                 ; state_va
    mov     [rsp + 32], r8d                 ; M
    mov     [rsp + 36], r9d                 ; K
    mov     [rsp + 40], eax                 ; split_k

    mov     ebx, [rsp + 64]                 ; B_imm
    lea     rsi, [rel k_gemv_bn16_hmma_vfp6_pipe_sm70]
    mov     r9d, 80                         ; regs = 80 (pipe BN16 / legacy BN32)
    mov     r10d, 0x4000                    ; smem = 16 KiB
    cmp     ebx, 16
    jbe     .jmg_k_ok
%ifdef BN32_V2_LEGACY
    lea     rsi, [rel k_gemv_bn32_hmma_vfp6_sm70]
%else
    lea     rsi, [rel k_gemv_bn32_hmma_vfp6_v2_sm70]
    mov     r9d, 96                         ; regs = 96 (MaxR=R93, 2 CTAs/SM = 160/wave)
    mov     r10d, 0x8000                    ; smem = 32 KiB double-buffered X
%endif
.jmg_k_ok:
    mov     edx, r8d
    shr     edx, 5                          ; grid_x = M / 32
    mov     ecx, eax                        ; grid_y = split_k
    mov     r8d, 256
    push    r10                             ; smem
    call    jspec_df2_ms_emit_qmd
    add     rsp, 8

    cmp     dword [rsp + 72], 0
    je      .jmg_nosmb
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
.jmg_nosmb:
    mov     rcx, [rsp + 0]
    mov     [rdx + 0x160], rcx              ; out_va
    mov     rcx, [rsp + 8]
    mov     [rdx + 0x168], rcx              ; w_va
    mov     rcx, [rsp + 16]
    mov     [rdx + 0x170], rcx              ; x_f16_va
    mov     rcx, [rsp + 24]
    mov     [rdx + 0x178], rcx              ; state_va
    mov     ecx, [rsp + 32]
    mov     [rdx + 0x180], ecx              ; M
    mov     [rdx + 0x188], ecx              ; out_stride = M
    mov     ecx, [rsp + 36]
    mov     [rdx + 0x184], ecx              ; K
    mov     dword [rdx + 0x18c], 0          ; out_flag = FP32
    mov     ecx, [rsp + 40]
    mov     [rdx + 0x190], ecx              ; split_k
    mov     dword [rdx + 0x194], 0          ; M_active = M
    mov     [rdx + 0x198], ebx              ; B_imm
    add     rsp, 48
    pop     rbx
    ret

; jspec_df2_ms_build_graph(edi = u_draft, esi = has_ctx, edx = n_mask, ecx = m_base,
;                          r8d = any_samp) -> eax = 0 / -1
;   Builds BOTH ranks' batched multi-slot DFlash2 draft graphs into PBT_DF2_MS_QMD_OFF.
jspec_df2_ms_build_graph:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; 6*8 + 8 + 40 = 96 (16B aligned)
    mov     [rsp + 0],  edi                 ; u_draft (2..4)
    mov     [rsp + 4],  esi                 ; has_ctx (0/1)
    mov     [rsp + 8],  edx                 ; n_mask  (1..16)
    mov     [rsp + 12], ecx                 ; m_base  (16384 / 32768 / 124160)
    mov     [rsp + 20], r8d                 ; any_samp (0/1 -> mirror GPU 0 Top-16 to G_CTRL_VA)
    shl     edi, 3
    mov     [rsp + 16], edi                 ; B_blk = 8 * u_draft (16 / 24 / 32)
    mov     dword [rel g_df2_ms_ovf], 0

    xor     r13d, r13d                      ; rank = 0..1
.jmb_rk:
    lea     rcx, [rel g_df2_ms_nqmd]
    mov     dword [rcx + r13*4], 0
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax                        ; r12 = self dev_ptr
    mov     eax, r13d
    xor     eax, 1
    imul    rax, G_STRIDE
    lea     rbp, [rel g_dev]
    add     rbp, rax                        ; rbp = peer dev_ptr
    lea     rcx, [rel g_pbt_qmd_va]
    mov     rbx, [rcx + r13*8]
    add     rbx, PBT_DF2_MS_META_OFF
    mov     [rsp + 24], rbx                 ; [rsp+24] = meta_va[rank]

    ; ---------------- Phase 2A (5 QMDs, omitted when has_ctx == 0) ----------------
    cmp     dword [rsp + 4], 0
    je      .jmb_p2b_init

    ; 2A.1 Non-contiguous F32 tap gather -> clamped FP16 [B_ctx, 12800]
    DF2MS_Q k_df2_ms_gather_f16_sm70, 25, DF2MS_MAX_CTX_TOKS, 128, 32, 0
    lea     rcx, [rel g_df2_ms_p2a_gath_qmd]
    mov     [rcx + r13*8], rax
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_XF16_OFF
    mov     [rdx + 0x160], r8               ; dst_f16_va
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF
    mov     [rdx + 0x168], r8               ; src_va (shared DF2_TAP_OFF)
    mov     r9, [rsp + 24]
    lea     r8, [r9 + DF2MS_CTX_DESC_OFF]
    mov     [rdx + 0x170], r8               ; map_va = ctx_desc
    lea     r8, [r9 + DF2MS_STATE_OFF]
    mov     [rdx + 0x178], r8               ; state_va ([+48] = B_ctx)
    mov     dword [rdx + 0x180], 12800      ; cols
    mov     dword [rdx + 0x184], 0          ; mode = 0 (F32 -> clamped F16)
    mov     dword [rdx + 0x188], DF2MS_MAX_CTX_TOKS

    ; 2A.2 fc ([5120, 12800] VFP6 BN=16 pipe -> PEER_PART0_OFF, SYSMEMBAR)
    push    qword 1                         ; sysmembar
    push    qword DF2MS_MAX_CTX_TOKS        ; B_imm = 16
    mov     rdi, [r12 + G_PEER_VA]
    add     rdi, PEER_PART0_OFF
    lea     rcx, [rel df2_gpu_fc]
    mov     rsi, [rcx + r13*8]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF
    mov     rcx, [rsp + 16 + 24]
    add     rcx, (DF2MS_STATE_OFF + 32)     ; [+16] == state[+48] == B_ctx!
    mov     r8d, 5120
    mov     r9d, 12800
    mov     eax, 1
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    ; 2A.3 AR + enc.output_norm -> direct clamped FP16 [B_ctx, 5120] (SYSMEMBAR)
    DF2MS_Q k_df2_ar_conv_res_norm_f32_sm70, DF2MS_MAX_CTX_TOKS, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    lea     rcx, [rel g_df2_ms_p2a_ar_qmd]
    mov     [rcx + r13*8], rax
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    mov     qword [rdx + 0x178], 0
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART0_OFF
    mov     [rdx + 0x180], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_PART0_OFF
    mov     [rdx + 0x188], r8
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    lea     rcx, [rel df2_gpu_enc_norm]
    mov     r8, [rcx + r13*8]
    mov     [rdx + 0x1a0], r8
    mov     r8, [rsp + 24]
    add     r8, DF2MS_STATE_OFF
    mov     [rdx + 0x1a8], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b0], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b8], r8
    mov     dword [rdx + 0x1c0], 1          ; ar_slot_id = 1
    mov     dword [rdx + 0x1c4], 2          ; flags: bit 1 -> B from state[+48]
    mov     dword [rdx + 0x1c8], DF2MS_MAX_CTX_TOKS
    mov     dword [rdx + 0x1cc], 0
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_XF16_OFF
    mov     [rdx + 0x1d0], r8               ; direct clamped FP16

    ; 2A.4 5l_kv ([5120, 5120] VFP6 BN=16 pipe -> DF2MS_CTX_5LKV_OFF)
    push    qword 0
    push    qword DF2MS_MAX_CTX_TOKS
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, DF2MS_CTX_5LKV_OFF
    lea     rcx, [rel df2_gpu_5l_kv]
    mov     rsi, [rcx + r13*8]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF
    mov     rcx, [rsp + 16 + 24]
    add     rcx, (DF2MS_STATE_OFF + 32)
    mov     r8d, 5120
    mov     r9d, 5120
    mov     eax, 1
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    ; 2A.5 Batched multi-slot 5L K-RMSNorm + NeoX RoPE + per-token slot ring write
    DF2MS_Q k_df2_qk_norm_rope_ring_ms_sm70, 20, DF2MS_MAX_CTX_TOKS, 32, 48, 0
    lea     rcx, [rel g_df2_ms_p2a_ring_qmd]
    mov     [rcx + r13*8], rax
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_CTX_5LKV_OFF
    mov     [rdx + 0x160], r8               ; fused_in_va
    lea     rcx, [rel df2_gpu_knorm_5l]
    mov     r8, [rcx + r13*8]
    mov     [rdx + 0x168], r8               ; k_norm_va
    mov     r9, [rsp + 24]
    lea     r8, [r9 + DF2MS_RCOS_CTX_OFF]
    mov     [rdx + 0x170], r8               ; rope_cos_va
    lea     r8, [r9 + DF2MS_RSIN_CTX_OFF]
    mov     [rdx + 0x178], r8               ; rope_sin_va
    lea     r8, [r9 + DF2MS_CTX_DESC_OFF]
    mov     [rdx + 0x180], r8               ; ctx_desc_va
    lea     r8, [r9 + DF2MS_STATE_OFF]
    mov     [rdx + 0x188], r8               ; state_va ([+48] = B_ctx)
    mov     dword [rdx + 0x190], DF2MS_MAX_CTX_TOKS

    ; ---------------- Phase 2B Init (2 QMDs) ----------------
.jmb_p2b_init:
    mov     eax, [rel q38_gpu_embd + GSLOT_QTYPE]
    lea     rsi, [rel k_embed_q4_k_batch_q38]
    cmp     eax, QT_I8G64_RD32
    jne     .jmb_emb_i4
    lea     rsi, [rel k_embed_i8g64_batch_q38]
    jmp     .jmb_emb_go
.jmb_emb_i4:
    cmp     eax, QT_I4G64_RD32
    jne     .jmb_emb_f16
    lea     rsi, [rel k_embed_i4g64_batch_q38]
    jmp     .jmb_emb_go
.jmb_emb_f16:
    cmp     eax, QT_F16
    jne     .jmb_emb_go
    lea     rsi, [rel k_embed_f16_batch_q38]
.jmb_emb_go:
    mov     edx, 5
    mov     ecx, [rsp + 16]                 ; B_blk = 8 * u_draft
    mov     r8d, 128
    mov     r9d, 48
    push    qword 0x400
    call    jspec_df2_ms_emit_qmd
    add     rsp, 8
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_RES_F32_OFF
    mov     [rdx + 0x160], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r9, [rel q38_gpu_embd]
    mov     r8, [r9 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r9, [rsp + 24]
    lea     r8, [r9 + DF2MS_TOKS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9 + DF2MS_DUMMY_ST_OFF]
    mov     [rdx + 0x178], r8               ; writes [+16] = B_blk
    mov     eax, [rsp + 16]
    mov     [rdx + 0x180], eax
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0

    ; Layer 0 attn_norm (norm-only: no peer AR, no conv, no residual)
    mov     eax, [rsp + 16]
    DF2MS_Q k_df2_ar_conv_res_norm_f32_sm70, eax, 1, 640, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + DF2MS_NORM_F32_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    lea     r8, [rcx + DF2MS_RES_F32_OFF]
    mov     [rdx + 0x180], r8
    mov     qword [rdx + 0x188], 0
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    mov     eax, r13d
    imul    eax, 5
    shl     eax, 7
    lea     r9, [rel df2_gpu_layers]
    mov     r8, [r9 + rax + DF2_G_ATTN_NORM*8]
    mov     [rdx + 0x1a0], r8
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     qword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1c0], 0
    mov     dword [rdx + 0x1c4], 0
    mov     eax, [rsp + 16]
    mov     [rdx + 0x1c8], eax
    mov     dword [rdx + 0x1cc], 0
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x1d0], r8

    ; ---------------- Phase 2B Layers l = 0..4 ----------------
    xor     r14d, r14d
.jmb_llp:
    mov     eax, r13d
    imul    eax, 5
    add     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax

    ; L.1 attn_cproj (M=1280, K=5120, sk=DF2_CPROJ_SK -> ACT_SK_OFF)
    mov     eax, [rsp + 16]
    push    qword 0
    push    rax
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_SK_OFF
    mov     rsi, [r15 + DF2_G_ATTN_CPROJ*8]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF
    xor     ecx, ecx
    mov     r8d, 1280
    mov     r9d, 5120
    mov     eax, DF2_CPROJ_SK
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    ; L.2 attn_conv.prepare ((t & 7) >= 1 isolates every 8-tok slot cleanly!)
    mov     eax, [rsp + 16]
    DF2MS_Q k_df2_conv_prepare_q8_sm70, eax, 1, 640, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + DF2MS_NORM_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_ATTN_CBASE*8]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + DF2MS_DYN_FIN_OFF]
    mov     [rdx + 0x190], r8
    mov     qword [rdx + 0x198], 0
    mov     eax, [rsp + 16]
    mov     [rdx + 0x1a0], eax
    mov     dword [rdx + 0x1a4], DF2_CPROJ_SK
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x1a8], r8

    ; L.3 qkv_fused (M=3072, K=5120 -> DF2MS_QKV_F32_OFF)
    mov     eax, [rsp + 16]
    push    qword 0
    push    rax
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, DF2MS_QKV_F32_OFF
    mov     rsi, [r15 + DF2_G_QKV*8]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF
    xor     ecx, ecx
    mov     r8d, 3072
    mov     r9d, 5120
    mov     eax, 1
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    ; L.4 Block QK-norm + NeoX RoPE Mode 3 (state_va=0 so n_tok = B_blk = 8*U!)
    mov     eax, [rsp + 16]
    DF2MS_Q k_df2_qk_norm_rope_ring_sm70, 20, eax, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2MS_QKV_F32_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2MS_Q_BLK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2MS_K_BLK_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2MS_V_BLK_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_QNORM*8]
    mov     [rdx + 0x180], r8
    mov     r8, [r15 + DF2_G_KNORM*8]
    mov     [rdx + 0x188], r8
    mov     r9, [rsp + 24]
    lea     r8, [r9 + DF2MS_RCOS_BLK_OFF]
    mov     [rdx + 0x190], r8
    lea     r8, [r9 + DF2MS_RSIN_BLK_OFF]
    mov     [rdx + 0x198], r8
    mov     qword [rdx + 0x1a0], 0          ; state_va = 0 -> n_tok = n_tok_imm!
    mov     dword [rdx + 0x1a8], 3          ; mode 3: block + dynamic RoPE[t]
    mov     eax, [rsp + 16]
    mov     [rdx + 0x1ac], eax              ; n_tok_imm = B_blk
    mov     dword [rdx + 0x1b0], 0

    ; L.5a Batched multi-slot SWA HMMA.884 Split-K Stage 1 (grid.z = u_draft!)
    DF2MS_Q k_df2_swa_attn_b8_hmma_ms_sm70, 4, DF2MS_SWA_SPLIT_K, 128, 96, 0x4900
    mov     ecx, [rsp + 0]
    mov     [rax + 14*4], ecx               ; grid_z = u_draft
    mov     ecx, r13d
    imul    ecx, 5
    add     ecx, r14d
    lea     r8, [rel g_df2_ms_swa_s1_qmd]
    mov     [r8 + rcx*8], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8               ; sk_buf_va
    lea     r8, [rcx + DF2MS_Q_BLK_OFF]
    mov     [rdx + 0x168], r8               ; q_blk_f32_va
    lea     r8, [rcx + DF2MS_K_BLK_OFF]
    mov     [rdx + 0x170], r8               ; k_blk_f16_va
    lea     r8, [rcx + DF2MS_V_BLK_OFF]
    mov     [rdx + 0x178], r8               ; v_blk_f16_va
    mov     r8, [rsp + 24]
    add     r8, DF2MS_SLOT_DESC_OFF
    mov     [rdx + 0x180], r8               ; slot_desc_va
    mov     eax, [rsp + 0]
    mov     [rdx + 0x188], eax              ; n_slots = u_draft
    mov     [rdx + 0x18c], r14d             ; layer_idx (0..4)
    mov     dword [rdx + 0x190], 0          ; ring_cap = 0 -> 2048
    mov     dword [rdx + 0x194], DF2MS_SWA_SPLIT_K
    mov     dword [rdx + 0x198], DF2MS_SWA_SK_STRIDE
    mov     dword [rdx + 0x19c], 0          ; bidirectional draft block

    ; L.5b Batched multi-slot SWA Split-K=16 LSE reduce -> direct clamped FP16
    DF2MS_Q k_df2_swa_attn_b8_splitk_red_ms_sm70, 16, 8, 32, 48, 0
    mov     ecx, [rsp + 0]
    mov     [rax + 14*4], ecx               ; grid_z = u_draft
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0          ; out_f32_va = 0
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x168], r8               ; out_f16_va ([B_blk, 2048] f16)
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x170], r8               ; sk_buf_va
    mov     r8, [rsp + 24]
    add     r8, DF2MS_SLOT_DESC_OFF
    mov     [rdx + 0x178], r8               ; slot_desc_va
    mov     eax, [rsp + 0]
    mov     [rdx + 0x180], eax              ; n_slots = u_draft
    mov     dword [rdx + 0x184], DF2MS_SWA_SK_STRIDE

    ; L.6 o_proj (M=5120, K=2048 -> PEER_PART1_OFF, SYSMEMBAR)
    mov     eax, [rsp + 16]
    push    qword 1
    push    rax
    mov     rdi, [r12 + G_PEER_VA]
    add     rdi, PEER_PART1_OFF
    mov     rsi, [r15 + DF2_G_O*8]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF
    xor     ecx, ecx
    mov     r8d, 5120
    mov     r9d, 2048
    mov     eax, 1
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    ; L.7 AR + attn_conv.finish + res + ffn_norm (ar_slot = 2 + 2*l, flags = 5)
    mov     eax, [rsp + 16]
    DF2MS_Q k_df2_ar_conv_res_norm_f32_sm70, eax, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + DF2MS_NORM_F32_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2MS_RES_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x180], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x188], r8
    mov     r8, [r15 + DF2_G_ATTN_CBASE*8]
    mov     [rdx + 0x190], r8
    lea     r8, [rcx + DF2MS_DYN_FIN_OFF]
    mov     [rdx + 0x198], r8
    mov     r8, [r15 + DF2_G_FFN_NORM*8]
    mov     [rdx + 0x1a0], r8
    mov     r8, [rsp + 24]
    add     r8, DF2MS_STATE_OFF
    mov     [rdx + 0x1a8], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b0], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b8], r8
    lea     eax, [r14d*2 + 2]
    mov     [rdx + 0x1c0], eax
    mov     dword [rdx + 0x1c4], 5          ; side1_only | force B = B_imm
    mov     eax, [rsp + 16]
    mov     [rdx + 0x1c8], eax
    mov     dword [rdx + 0x1cc], 0
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x1d0], r8

    ; L.8 ffn_cproj (M=1280, K=5120, sk=DF2_CPROJ_SK -> ACT_SK_OFF)
    mov     eax, [rsp + 16]
    push    qword 0
    push    rax
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_SK_OFF
    mov     rsi, [r15 + DF2_G_FFN_CPROJ*8]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF
    xor     ecx, ecx
    mov     r8d, 1280
    mov     r9d, 5120
    mov     eax, DF2_CPROJ_SK
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    ; L.9 ffn_conv.prepare
    mov     eax, [rsp + 16]
    DF2MS_Q k_df2_conv_prepare_q8_sm70, eax, 1, 640, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + DF2MS_NORM_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_FFN_CBASE*8]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + DF2MS_DYN_FIN_OFF]
    mov     [rdx + 0x190], r8
    mov     qword [rdx + 0x198], 0
    mov     eax, [rsp + 16]
    mov     [rdx + 0x1a0], eax
    mov     dword [rdx + 0x1a4], DF2_CPROJ_SK
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x1a8], r8

    ; L.10 FFN gate + up + SwiGLU (fused 1-QMD BN=16 for U=2; fused 1-QMD BN=32 for U=3..4!)
    cmp     dword [rsp + 16], 16
    ja      .jmb_ffn_bn32
%ifdef BN16_SWIGLU_R80
    DF2MS_Q k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 80, 0x4000
%else
    DF2MS_Q k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 64, 0x4000
%endif
    jmp     .jmb_ffn_fused_cb

.jmb_ffn_bn32:
%ifndef BN32_V2_LEGACY
%ifndef BN32_NO_FUSED_SWIGLU
    DF2MS_Q k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 96, 0x8000
    jmp     .jmb_ffn_fused_cb
%endif
%endif
    jmp     .jmb_ffn_bn32_unfused

.jmb_ffn_fused_cb:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2MS_MLP_F16_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_GATE*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], FFN_LOCAL
    mov     dword [rdx + 0x184], DIM
    mov     dword [rdx + 0x188], 0
    mov     eax, [rsp + 16]
    mov     [rdx + 0x198], eax
    mov     r8, [r15 + DF2_G_UP*8]
    mov     [rdx + 0x1a0], r8
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_MLP_F16_OFF
    jmp     .jmb_ffn_down

.jmb_ffn_bn32_unfused:
    mov     eax, [rsp + 16]
    push    qword 0
    push    rax
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, DF2MS_GATE_F32_OFF
    mov     rsi, [r15 + DF2_G_GATE*8]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF
    xor     ecx, ecx
    mov     r8d, FFN_LOCAL
    mov     r9d, DIM
    mov     eax, 1
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    mov     eax, [rsp + 16]
    push    qword 0
    push    rax
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, DF2MS_UP_F32_OFF
    mov     rsi, [r15 + DF2_G_UP*8]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF
    xor     ecx, ecx
    mov     r8d, FFN_LOCAL
    mov     r9d, DIM
    mov     eax, 1
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    mov     eax, [rsp + 16]
    imul    eax, FFN_LOCAL
    add     eax, 511
    shr     eax, 9                          ; 408 (B=24) or 544 (B=32)
    DF2MS_Q k_swiglu_batch_f16_q38, eax, 1, 128, 40, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2MS_GATE_F32_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2MS_UP_F32_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rsp + 24]
    add     r8, DF2MS_DUMMY_ST_OFF          ; [+16] = B_blk
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], FFN_LOCAL
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_XF16_OFF

.jmb_ffn_down:
    ; L.11 ffn_down (M=5120, K=8704 -> PEER_PART0_OFF, SYSMEMBAR; rdx = x_f16_va)
    mov     eax, [rsp + 16]
    push    qword 1
    push    rax
    mov     rdi, [r12 + G_PEER_VA]
    add     rdi, PEER_PART0_OFF
    mov     rsi, [r15 + DF2_G_DOWN*8]
    xor     ecx, ecx
    mov     r8d, DIM
    mov     r9d, FFN_LOCAL
    mov     eax, 1
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

    ; L.12 AR + ffn_conv.finish + res + next_norm / out_norm (ar_slot = 3 + 2*l, flags = 5)
    mov     eax, [rsp + 16]
    DF2MS_Q k_df2_ar_conv_res_norm_f32_sm70, eax, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + DF2MS_NORM_F32_OFF]
    cmp     r14d, 4
    jb      .jmb_ar2_n32
    xor     r8d, r8d                        ; l == 4: Phase 2C reads DF2MS_XF16_OFF only
.jmb_ar2_n32:
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2MS_RES_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART0_OFF
    mov     [rdx + 0x180], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_PART0_OFF
    mov     [rdx + 0x188], r8
    mov     r8, [r15 + DF2_G_FFN_CBASE*8]
    mov     [rdx + 0x190], r8
    lea     r8, [rcx + DF2MS_DYN_FIN_OFF]
    mov     [rdx + 0x198], r8
    cmp     r14d, 4
    je      .jmb_out_n
    mov     r8, [r15 + 128 + DF2_G_ATTN_NORM*8]
    jmp     .jmb_got_n
.jmb_out_n:
    lea     r9, [rel df2_gpu_out_norm]
    mov     r8, [r9 + r13*8]
.jmb_got_n:
    mov     [rdx + 0x1a0], r8
    mov     r8, [rsp + 24]
    add     r8, DF2MS_STATE_OFF
    mov     [rdx + 0x1a8], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b0], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b8], r8
    lea     eax, [r14d*2 + 3]
    mov     [rdx + 0x1c0], eax
    mov     dword [rdx + 0x1c4], 5
    mov     eax, [rsp + 16]
    mov     [rdx + 0x1c8], eax
    mov     dword [rdx + 0x1cc], 0
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x1d0], r8

    inc     r14d
    cmp     r14d, 5
    jl      .jmb_llp

    ; ---------------- Phase 2C: Compact N_mask <= 16 + Shared LM-Head + Selector ----------------
    ; 2C.1 Gather active mask rows [u*8+1 .. u*8+r_u-1] -> [n_mask, 5120] FP16
    mov     eax, [rsp + 8]                  ; n_mask
    DF2MS_Q k_df2_ms_gather_f16_sm70, 10, eax, 128, 32, 0
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2MS_MASK_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2MS_XF16_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, [rsp + 24]
    add     r8, DF2MS_MASK_MAP_OFF
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0          ; state_va = 0 -> B_imm = n_mask
    mov     dword [rdx + 0x180], DIM
    mov     dword [rdx + 0x184], 1          ; mode = 1 (FP16 -> FP16)
    mov     eax, [rsp + 8]
    mov     [rdx + 0x188], eax

    ; 2C.2 GPU 0 only: sel_hidden (M=256, K=5120, sk=DF2_SELH_SK=10 -> ACT_SK_OFF)
    test    r13d, r13d
    jnz     .jmb_lmh
    mov     eax, [rsp + 8]
    push    qword 0
    push    rax
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_SK_OFF
    mov     rsi, [rel df2_gpu_sel_hid]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, DF2MS_MASK_XF16_OFF
    xor     ecx, ecx
    mov     r8d, 256
    mov     r9d, DIM
    mov     eax, DF2_SELH_SK
    call    jspec_df2_ms_emit_vfp6_gemm
    add     rsp, 16

.jmb_lmh:
    ; Optional multilingual 1-bit shortlist (--frspec 1bit / 1bit-1k; 6 QMDs, <= 95/96 arena cap!)
    cmp     dword [rel g_lmh_1bit_active], 0
    jne     .jmb_lmh_1bit
    ; 2C.3 lm_head (INT8 g=64 BN=16 HMMA.884 -> G_WF16_VA [n_mask, m_base] f32)
    mov     r14d, [rsp + 12]                ; m_base
    mov     eax, r14d
    shr     eax, 5                          ; m_base / 32
    DF2MS_Q k_gemv_bn16_hmma_i8g64_sm70, eax, 1, 256, 64, 0x4000
    mov     r8, [r12 + G_WF16_VA]
    mov     [rdx + 0x160], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r9, [rel q38_gpu_lmhead]
    mov     r8, [r9 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_MASK_XF16_OFF
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], VOCAB_HALF
    mov     dword [rdx + 0x184], DIM
    mov     [rdx + 0x188], r14d             ; out_stride = m_base
    mov     dword [rdx + 0x18c], 0          ; out_flag = FP32
    mov     dword [rdx + 0x190], 1          ; split_k = 1
    mov     [rdx + 0x194], r14d             ; M_active = m_base
    mov     eax, [rsp + 8]
    mov     [rdx + 0x198], eax              ; B_imm = n_mask

    ; 2C.4 Dynamic 512-token supplement scoring (only when FR-Spec m_base < VOCAB_HALF)
    cmp     r14d, VOCAB_HALF
    jae     .jmb_nosupp
    mov     eax, [rsp + 8]
    DF2MS_Q k_dflash_supp_score_i8g64_sm70, 32, eax, 128, 64, 0
    mov     r8, [r12 + G_WF16_VA]
    add     r8, DF2MS_SUPP_LOGITS_OFF
    mov     [rdx + 0x160], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r9, [rel q38_gpu_lmhead]
    mov     r8, [r9 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_MASK_XF16_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_SUPP_ROWS_OFF
    mov     [rdx + 0x178], r8
    mov     r8, [rsp + 24]
    add     r8, DF2MS_STATE_OFF             ; [+16]=n_mask, [+64]=n_supp
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], DIM
    mov     dword [rdx + 0x18c], 0
    mov     eax, [rsp + 8]
    mov     [rdx + 0x190], eax
    mov     dword [rdx + 0x194], 512
    mov     dword [rdx + 0x198], VOCAB_HALF
.jmb_nosupp:

    ; 2C.5 Bitonic Top-16 merge -> PEER_DF2_Q19_T16_VAL/ID [n_mask, 16] (canonical IDs!)
    mov     eax, [rsp + 8]
    DF2MS_Q k_warp_bitonic_top16_merge_sm70, eax, 1, 256, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_VAL_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_ID_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_WF16_VA]
    mov     [rdx + 0x170], r8
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d                      ; state_va = 0 when full vocab (n_supp = 0 safe!)
    cmp     r14d, VOCAB_HALF
    jae     .jmb_bt_set
    mov     r8, [r12 + G_WF16_VA]
    add     r8, DF2MS_SUPP_LOGITS_OFF
    mov     r9, [r12 + G_CTRL_VA]
    add     r9, CTRL_DF2_SUPP_IDS_OFF
    mov     r10, [rsp + 24]
    add     r10, DF2MS_STATE_OFF            ; [+16]=n_mask, [+64]=n_supp
.jmb_bt_set:
    mov     [rdx + 0x178], r8
    mov     [rdx + 0x180], r9
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x188], r8               ; perm_lut_va (0 = identity + vocab_off)
    mov     [rdx + 0x190], r10              ; state_va
    mov     [rdx + 0x198], r14d             ; M_base
    mov     dword [rdx + 0x19c], 0          ; n_supp_imm
    mov     eax, [rsp + 8]
    mov     [rdx + 0x1a0], eax              ; B_imm = n_mask
    mov     eax, r13d
    imul    eax, VOCAB_HALF
    mov     [rdx + 0x1a4], eax              ; vocab_off
    mov     [rdx + 0x1a8], r14d             ; base_stride = m_base
    mov     dword [rdx + 0x1ac], 512        ; supp_stride = 512
    jmp     .jmb_bar1

.jmb_lmh_1bit:
    ; 2C.3-1bit: 6-QMD batched multi-slot 1-bit shortlist chain (n_mask <= 16, 1 QMD scan via grid.y!)
    mov     r14d, [rel g_lmh_1bit_kg]       ; 256 or 512
    mov     eax, [rsp + 8]                  ; n_mask (1..16)
    DF2MS_Q k_lmh_1bit_quant_q_sm70, eax, 1, 256, 48, 0x5100
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_QBIN_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_MASK_XF16_OFF
    mov     [rdx + 0x168], r8
    mov     dword [rdx + 0x170], DIM
    mov     eax, [rsp + 8]
    mov     [rdx + 0x174], eax
    mov     dword [rdx + 0x178], 0

    ; scan_q2: grid_x = 485, grid_y = ceil(n_mask / 7) in {1, 2, 3} -> ALWAYS 1 QMD!
    mov     eax, [rsp + 8]
    mov     ecx, 1
    cmp     eax, 7
    jbe     .jmb_1b_gy_ok
    mov     ecx, 2
    cmp     eax, 14
    jbe     .jmb_1b_gy_ok
    mov     ecx, 3
.jmb_1b_gy_ok:
    mov     edx, LMH1B_SCAN_GRID_X
    mov     r8d, 256
    mov     r9d, 64
    push    qword 0x2400
    lea     rsi, [rel k_lmh_1bit_scan_q2_sm70]
    call    jspec_df2_ms_emit_qmd
    add     rsp, 8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_ORD15_OFF
    mov     [rdx + 0x160], r8
    lea     r9, [rel g_lmh_1bit_va]
    mov     r8, [r9 + r13*8]
    mov     [rdx + 0x168], r8
    add     r8, LMH1B_RN_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_QBIN_OFF
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], LMH1B_M_TILES
    mov     dword [rdx + 0x184], LMH1B_K_CHUNKS
    mov     eax, [rsp + 8]
    mov     [rdx + 0x188], eax

    ; part_topk: grid = (80, n_mask)
    mov     eax, [rsp + 8]
    DF2MS_Q k_lmh_1bit_part_topk_sm70, LMH1B_PART_GRID_X, eax, 256, 48, 0
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_PCAND_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_ORD15_OFF
    mov     [rdx + 0x168], r8
    mov     dword [rdx + 0x170], VOCAB_HALF
    mov     dword [rdx + 0x174], LMH1B_PART_GRID_X
    mov     eax, [rsp + 8]
    mov     [rdx + 0x178], eax

    ; bsearch_sel: grid = (n_mask, 1)
    mov     eax, [rsp + 8]
    DF2MS_Q k_lmh_1bit_bsearch_sel_sm70, eax, 1, 256, 48, 0x100
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_PCAND_OFF
    mov     [rdx + 0x168], r8
    mov     dword [rdx + 0x170], LMH1B_PART_NCAND
    mov     [rdx + 0x174], r14d
    mov     eax, [rsp + 8]
    mov     [rdx + 0x178], eax

    ; rerank_i8g64: grid = (ceil(kg/4), n_mask), blk = 32, regs = 64, smem = 0
    mov     edx, r14d
    add     edx, 3
    shr     edx, 2
    mov     ecx, [rsp + 8]
    mov     r8d, 32
    mov     r9d, 64
    push    qword 0
    lea     rsi, [rel k_lmh_1bit_rerank_i8g64_sm70]
    call    jspec_df2_ms_emit_qmd
    add     rsp, 8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_LOGITS_OFF
    mov     [rdx + 0x160], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r9, [rel q38_gpu_lmhead]
    mov     r8, [r9 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_MASK_XF16_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM
    mov     [rdx + 0x184], r14d
    mov     eax, [rsp + 8]
    mov     [rdx + 0x188], eax
    mov     dword [rdx + 0x18c], VOCAB_HALF

    ; top16: grid = (n_mask, 1) -> PEER_DF2_Q19_T16_{VAL,ID}_OFF (canonical IDs!)
    mov     eax, [rsp + 8]
    DF2MS_Q k_lmh_1bit_top16_sm70, eax, 1, 256, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_VAL_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_ID_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_LOGITS_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x178], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     [rdx + 0x188], r14d
    mov     eax, [rsp + 8]
    mov     [rdx + 0x18c], eax
    mov     eax, r13d
    imul    eax, VOCAB_HALF
    mov     [rdx + 0x190], eax
    mov     dword [rdx + 0x194], VOCAB_HALF

.jmb_bar1:
    ; 2C.6 NVLink barrier #1 (reuses monotonic PEER_DF2_SEL_SYNC_OFF / STEP_OFF)
    DF2MS_Q k_nvlink_barrier_only, 1, 1, 32, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SEL_SYNC_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SEL_SYNC_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SEL_STEP_OFF
    mov     [rdx + 0x170], r8

    ; 2C.7 Cross-GPU Top-16 merge on BOTH GPUs (A=GPU0, B=GPU1, canonical IDs -> off=0)
    mov     eax, [rsp + 8]
    DF2MS_Q k_df2_top16_merge_sm70, eax, 1, 256, 48, 0x8400
    mov     r9,  [r12 + G_PEER_VA]
    mov     r10, [rbp + G_PEER_VA]
    test    r13d, r13d
    jz      .jmb_ord_ok
    xchg    r9, r10
.jmb_ord_ok:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2MS_UNARY_OFF]
    lea     r11, [rcx + DF2MS_CAND_ID_OFF]
    test    r13d, r13d
    jnz     .jmb_t16_out_ok
    cmp     dword [rsp + 20], 0
    je      .jmb_t16_out_ok
    ; Sampled/mixed batch on GPU 0: write merged Top-16 directly to host-coherent G_CTRL_VA (0 extra DMA!)
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_CTRL_VA]
    lea     r8, [rcx + CTRL_PBT_DF2_T16_VAL_OFF]
    lea     r11, [rcx + CTRL_PBT_DF2_T16_ID_OFF]
.jmb_t16_out_ok:
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r11
    lea     r8, [r9  + PEER_DF2_Q19_T16_VAL_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9  + PEER_DF2_Q19_T16_ID_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [r10 + PEER_DF2_Q19_T16_VAL_OFF]
    mov     [rdx + 0x180], r8
    lea     r8, [r10 + PEER_DF2_Q19_T16_ID_OFF]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], 16         ; N_a
    mov     dword [rdx + 0x194], 16         ; N_b
    mov     dword [rdx + 0x198], 3
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 0          ; IDs already canonical

    ; 2C.8 GPU 1 only: gather n_mask*16 candidate successor rows in <=112-row chunks
    test    r13d, r13d
    jz      .jmb_bar2
    mov     r14d, [rsp + 8]
    shl     r14d, 4                         ; remaining n_cand = n_mask * 16 (<= 256)
    xor     r15d, r15d                      ; base row offset
.jmb_gath_lp:
    test    r14d, r14d
    jz      .jmb_bar2
    mov     ebx, r14d
    cmp     ebx, 112
    jbe     .jmb_gath_ck
    mov     ebx, 112
.jmb_gath_ck:
    DF2MS_Q k_df2_sel_gather_succ_sm70, ebx, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rax, r15
    shl     rax, 10                         ; base * 256 * 4 B
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_Q19_SUCC_EMB_OFF
    add     r8, rax
    mov     [rdx + 0x160], r8
    mov     rax, r15
    shl     rax, 2                          ; base * 4 B
    mov     r8, [r12 + G_ACT_VA]
    add     r8, DF2MS_CAND_ID_OFF
    add     r8, rax
    mov     [rdx + 0x168], r8
    mov     r8, [rel df2_gpu_sel_succ]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], VOCAB_SIZE
    add     r15d, ebx
    sub     r14d, ebx
    jmp     .jmb_gath_lp

.jmb_bar2:
    ; 2C.9 NVLink barrier #2
    DF2MS_Q k_nvlink_barrier_only, 1, 1, 32, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SEL_SYNC_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SEL_SYNC_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SEL_STEP_OFF
    mov     [rdx + 0x170], r8

    ; 2C.10 GPU 0 only: parallel multi-slot forward Markov selector walk
    test    r13d, r13d
    jnz     .jmb_fin_pb
    mov     eax, [rsp + 0]                  ; u_draft CTAs
    DF2MS_Q k_df2_selector_walk_ms_sm70, eax, 1, 256, 48, 0x1000
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_VERIFY_OFF
    mov     [rdx + 0x160], r8               ; [u_draft * 8] u32 (<= 128 B <= 256 B free)
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2MS_UNARY_OFF]
    lea     r9, [rcx + DF2MS_CAND_ID_OFF]
    cmp     dword [rsp + 20], 0
    je      .jmb_sw_src_ok
    mov     r10, [r12 + G_CTRL_VA]
    lea     r8, [r10 + CTRL_PBT_DF2_T16_VAL_OFF]
    lea     r9, [r10 + CTRL_PBT_DF2_T16_ID_OFF]
.jmb_sw_src_ok:
    mov     [rdx + 0x168], r8
    mov     [rdx + 0x170], r9
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x178], r8               ; [DF2_SELH_SK, n_mask, 256] f32
    mov     r8, [rel df2_gpu_sel_pred]
    mov     [rdx + 0x180], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_SUCC_EMB_OFF
    mov     [rdx + 0x188], r8
    mov     r8, [rsp + 24]
    add     r8, DF2MS_SLOT_DESC_OFF
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x198], VOCAB_SIZE
    mov     eax, [rsp + 0]
    mov     [rdx + 0x19c], eax              ; n_slots = u_draft
    mov     dword [rdx + 0x1a0], DF2_SELH_SK
    mov     eax, [rsp + 8]
    mov     [rdx + 0x1a4], eax              ; n_mask

.jmb_fin_pb:
    ; Fail closed if QMD arena overflowed
    cmp     dword [rel g_df2_ms_ovf], 0
    jne     .jmb_err

    ; Arm 1W release semaphore on last QMD & write static 8-dword PB at CTRL_PB_DF2_MS_OFF
    lea     rcx, [rel g_df2_ms_last_qmd]
    mov     rsi, [rcx + r13*8]
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rsi + 4*4], QMD_DW4_REL0_EN
    mov     [rsi + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [rsi + QMD_REL0_ADDR_HI_OFF], ecx

    lea     rcx, [rel g_df2_ms_first_qmd]
    mov     rdi, [rcx + r13*8]
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_PB_DF2_MS_OFF
    mov     dword [r8 + 0*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 1*4], NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 2*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 3*4], 0
    mov     dword [r8 + 4*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, rdi
    shr     rax, 8
    mov     [r8 + 5*4], eax
    mov     dword [r8 + 6*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 7*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    mfence
    mov     eax, [rsi + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, 2
    jl      .jmb_rk

    mov     dword [rel g_df2_ms_last_bctx], 0
    mov     dword [rel g_df2_ms_last_ask], 0
    xor     eax, eax
    jmp     .jmb_ret
.jmb_err:
    mov     qword [rel g_df2_ms_cache_key], 0
    mov     eax, -1
.jmb_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; jspec_try_batched_draft(rdi = slot_ids_u32, rsi = r_per_slot_u32,
;                         edx = n_active, rcx = row_offs_u32) -> eax = 0 OK / 1 fallback / -1 err
jspec_try_batched_draft:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 216                        ; 6*8 + 8 + 216 = 272 (16B aligned)
    ; Stack layout:
    ;   [rsp+0]   slot_ids ptr      [rsp+8]   r_per_slot ptr
    ;   [rsp+16]  row_offs ptr      [rsp+24]  n_active (u32)
    ;   [rsp+28]  u_draft (u32)     [rsp+32]  n_mask (u32)
    ;   [rsp+36]  b_ctx (u32)       [rsp+40]  m_base (u32)
    ;   [rsp+44]  max_ctx_len (u32) [rsp+48]  ingested_mask (u32)
    ;   [rsp+52]  has_lut (u32)     [rsp+56]  draft_sids[4] (16 B)
    ;   [rsp+72]  draft_rs[4] (16 B)[rsp+88]  draft_roffs[4] (16 B)
    ;   [rsp+104] ctx_sids[16] (16 B u8)
    ;   [rsp+120] any_samp (u32)    [rsp+124] cur_mask_off (u32)
    ;   [rsp+128..199] JSpecDraftArgs (72 B)
    mov     [rsp + 0],  rdi
    mov     [rsp + 8],  rsi
    mov     [rsp + 16], rcx
    mov     [rsp + 24], edx

    ; Eligibility checks (keep U=1 solo, GGUF/FP8, Far-KV retrieval untouched!)
    cmp     dword [rel df2_mode], 1
    jne     .jtb_fb
    cmp     dword [rel g_df2_ret_cap], 0
    jne     .jtb_fb
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .jtb_fb
    cmp     qword [rel g_pbt_qmd_va], 0
    je      .jtb_fb
    cmp     qword [rel g_pbt_qmd_va + 8], 0
    je      .jtb_fb

    ; Determine m_base & perm_lut presence (must be multiple of 32)
    mov     eax, VOCAB_HALF
    xor     r8d, r8d
    cmp     qword [rel st_gpu_perm_lut + GSLOT_VA], 0
    je      .jtb_chk_1bit
    mov     r8d, 1
    mov     r9d, [rel g_frspec_m]
    cmp     r9d, 0
    jle     .jtb_chk_1bit
    cmp     r9d, VOCAB_HALF
    jae     .jtb_chk_1bit
    mov     eax, r9d
.jtb_chk_1bit:
    cmp     dword [rel g_lmh_1bit_active], 0
    je      .jtb_m_ok
    mov     eax, [rel g_lmh_1bit_kg]
.jtb_m_ok:
    test    eax, 31
    jnz     .jtb_fb
    mov     [rsp + 40], eax
    mov     [rsp + 52], r8d

    ; Scan active slots: collect draft slots (r_s >= 2), n_mask, active B_ctx, max_ctx_len
    xor     r9d, r9d                        ; u_draft
    xor     r10d, r10d                      ; n_mask
    xor     r11d, r11d                      ; b_ctx
    xor     r12d, r12d                      ; max_ctx_len
    xor     r13d, r13d                      ; ingested_mask
    mov     dword [rsp + 120], 0            ; any_samp = 0
    xor     ebx, ebx
.jtb_scan:
    cmp     ebx, [rsp + 24]
    jae     .jtb_scan_dn
    mov     rax, [rsp + 0]
    mov     ebp, [rax + rbx*4]              ; sid
    mov     rax, [rsp + 8]
    mov     r14d, [rax + rbx*4]             ; r_s
    mov     eax, ebp
    shl     eax, 5
    lea     r15, [rel g_jspec_meta]
    add     r15, rax

    mov     eax, [r15 + JSPEC_META_N_CTX]
    test    eax, eax
    jz      .jtb_sc_r
    add     r11d, eax
    cmp     r11d, DF2MS_MAX_CTX_TOKS
    ja      .jtb_fb                         ; B_ctx > 16 -> safe serial fallback
    bts     r13d, ebp
.jtb_sc_r:
    cmp     r14d, 2
    jb      .jtb_sc_nx
    cmp     r9d, JSPEC_MAX_SLOTS
    jae     .jtb_fb
    mov     [rsp + 56 + r9*4], ebp          ; draft_sids[u]
    mov     [rsp + 72 + r9*4], r14d         ; draft_rs[u]
    mov     rax, [rsp + 16]
    mov     eax, [rax + rbx*4]
    mov     [rsp + 88 + r9*4], eax          ; draft_roffs[u]
    lea     rax, [rel g_jspec_samp_active]
    cmp     dword [rax + rbp*4], 0
    je      .jtb_sc_nosamp
    mov     dword [rsp + 120], 1
.jtb_sc_nosamp:
    lea     eax, [r14d - 1]
    add     r10d, eax
    mov     eax, [r15 + JSPEC_META_CTX_LEN]
    cmp     eax, r12d
    jbe     .jtb_sc_uinc
    mov     r12d, eax
.jtb_sc_uinc:
    inc     r9d
.jtb_sc_nx:
    inc     ebx
    jmp     .jtb_scan

.jtb_scan_dn:
    cmp     r9d, JSPEC_MIN_SLOTS
    jb      .jtb_fb                         ; need U >= 2 draft slots!
    test    r10d, r10d
    jz      .jtb_fb
    cmp     r10d, DF2MS_MAX_MASK_TOKS
    ja      .jtb_fb
    mov     [rsp + 28], r9d                 ; u_draft
    mov     [rsp + 32], r10d                ; n_mask
    mov     [rsp + 44], r12d                ; max_ctx_len

    ; Piggyback any dormant slot's pending n_ctx if it fits within B_ctx <= 16
    xor     ebx, ebx
.jtb_dorm:
    cmp     ebx, [rel g_jspec_max_slots]
    jae     .jtb_dorm_dn
    bt      r13d, ebx
    jc      .jtb_dorm_nx
    mov     eax, ebx
    shl     eax, 5
    lea     r15, [rel g_jspec_meta]
    add     r15, rax
    cmp     dword [r15 + JSPEC_META_ACTIVE], 0
    je      .jtb_dorm_nx
    mov     eax, [r15 + JSPEC_META_N_CTX]
    test    eax, eax
    jz      .jtb_dorm_nx
    lea     ecx, [r11d + eax]
    cmp     ecx, DF2MS_MAX_CTX_TOKS
    ja      .jtb_dorm_nx                    ; overflow dormant slot drained by .jst_drn_lp
    mov     r11d, ecx
    bts     r13d, ebx
.jtb_dorm_nx:
    inc     ebx
    jmp     .jtb_dorm
.jtb_dorm_dn:
    mov     [rsp + 36], r11d                ; final b_ctx (0..16)
    mov     [rsp + 48], r13d                ; ingested_mask

    ; Check cached graph key = (u_draft) | (has_ctx<<4) | (has_lut<<5) | (n_mask<<8) | (m_base<<16) | (1<<63)
    xor     esi, esi
    test    r11d, r11d
    setnz   sil                             ; has_ctx in {0, 1}
    mov     eax, [rsp + 28]
    mov     ecx, esi
    shl     ecx, 4
    or      eax, ecx
    mov     ecx, [rsp + 52]
    shl     ecx, 5
    or      eax, ecx
    cmp     dword [rel g_lmh_1bit_active], 0
    je      .jtb_ck_no1b
    or      eax, (1 << 6)
.jtb_ck_no1b:
    cmp     dword [rsp + 120], 0
    je      .jtb_ck_nosamp
    or      eax, (1 << 7)
.jtb_ck_nosamp:
    mov     ecx, [rsp + 32]
    shl     ecx, 8
    or      eax, ecx
    mov     ecx, [rsp + 40]
    shl     rcx, 16
    or      rax, rcx
    mov     rcx, 0x8000000000000000
    or      rax, rcx
    cmp     rax, [rel g_df2_ms_cache_key]
    je      .jtb_graph_ok

    mov     rbx, rax                        ; preserve candidate cache key
    mov     edi, [rsp + 28]
    ; esi already = has_ctx
    mov     edx, [rsp + 32]
    mov     ecx, [rsp + 40]
    mov     r8d, [rsp + 120]                ; any_samp
    call    jspec_df2_ms_build_graph
    test    eax, eax
    js      .jtb_fb                         ; fail-closed fallback on overflow
    mov     [rel g_df2_ms_cache_key], rbx

.jtb_graph_ok:
    ; Sync shared dynamic FR-Spec supplement into CTRL_DF2_SUPP_{ROWS,IDS}_OFF
    call    df2_supp_sync_ctrl

    ; Zero header region of g_df2_ms_stage (0x0000..0x0800 = 2 KiB)
    cld
    lea     rdi, [rel g_df2_ms_stage]
    xor     eax, eax
    mov     rcx, (DF2MS_RCOS_CTX_OFF / 8)
    rep     stosq

    ; Populate DF2MS_STATE_OFF & DF2MS_DUMMY_ST_OFF
    lea     r12, [rel g_df2_ms_stage]
    mov     eax, [rsp + 32]
    mov     [r12 + DF2MS_STATE_OFF + 16], eax           ; n_mask
    mov     eax, [rel g_df2_call_seq]
    inc     dword [rel g_df2_call_seq]
    mov     [r12 + DF2MS_STATE_OFF + 40], eax           ; monotonic df2_call_seq
    mov     eax, [rsp + 36]
    mov     [r12 + DF2MS_STATE_OFF + 48], eax           ; B_ctx
    mov     eax, [rel g_supp_cnt]
    mov     [r12 + DF2MS_STATE_OFF + 64], eax           ; n_supp
    mov     eax, [rsp + 28]
    shl     eax, 3
    mov     [r12 + DF2MS_DUMMY_ST_OFF + 16], eax        ; B_blk = 8 * u_draft

    ; Populate Phase 2A ctx_desc[0..b_ctx-1] (pos, src_tap_row) + RoPE ctx tables
    xor     r14d, r14d                      ; t_ctx = 0
    cmp     dword [rsp + 36], 0
    je      .jtb_fill_blk
    xor     ebx, ebx                        ; sid = 0..max_slots-1
.jtb_ctx_sl:
    cmp     ebx, [rel g_jspec_max_slots]
    jae     .jtb_fill_blk
    bt      [rsp + 48], ebx
    jnc     .jtb_ctx_nx
    mov     eax, ebx
    shl     eax, 5
    lea     r15, [rel g_jspec_meta]
    add     r15, rax
    mov     ebp, [r15 + JSPEC_META_N_CTX]
    mov     r8d, [r15 + JSPEC_META_CTX_POS0]
    mov     r9d, [r15 + JSPEC_META_ROW_OFF]
    ; Fill RoPE ctx rows [t_ctx .. t_ctx + n_ctx - 1]
    mov     eax, r14d
    shl     eax, 8                          ; t_ctx * 64 * 4 B
    lea     rdi, [r12 + DF2MS_RCOS_CTX_OFF + rax]
    lea     rsi, [r12 + DF2MS_RSIN_CTX_OFF + rax]
    mov     edx, r8d
    mov     ecx, ebp
    call    jspec_fill_df2_rope_buf
    ; Fill ctx_desc entries (ring VAs filled per rank right before WC blast!)
    mov     r8d, [r15 + JSPEC_META_CTX_POS0]
    mov     r9d, [r15 + JSPEC_META_ROW_OFF]
    xor     ecx, ecx
.jtb_ctx_tok:
    cmp     ecx, ebp
    jae     .jtb_ctx_nx
    mov     eax, r14d
    shl     eax, 5                          ; t_ctx * 32 B
    lea     rdx, [r12 + DF2MS_CTX_DESC_OFF + rax]
    lea     eax, [r8d + ecx]
    mov     [rdx + 0x10], eax               ; pos
    lea     eax, [r9d + ecx]
    mov     [rdx + 0x14], eax               ; src_tap_row
    mov     [rsp + 104 + r14], bl           ; ctx_sids[t_ctx] = sid
    inc     r14d
    inc     ecx
    jmp     .jtb_ctx_tok
.jtb_ctx_nx:
    inc     ebx
    jmp     .jtb_ctx_sl

.jtb_fill_blk:
    ; Populate Phase 2B toks, slot_desc, mask_map, and RoPE block tables
    xor     r14d, r14d                      ; cur_mask_off
    xor     ebx, ebx                        ; u = 0..u_draft-1
.jtb_blk_lp:
    cmp     ebx, [rsp + 28]
    jae     .jtb_blast
    mov     ebp, [rsp + 56 + rbx*4]         ; sid
    mov     eax, ebp
    shl     eax, 5
    lea     r15, [rel g_jspec_meta]
    add     r15, rax

    ; toks[u*8 + 0..7] = [anchor, mask x 7]
    mov     eax, ebx
    shl     eax, 5                          ; u * 8 * 4 B
    lea     rdi, [r12 + DF2MS_TOKS_OFF + rax]
    mov     edx, [r15 + JSPEC_META_ANCHOR]
    mov     [rdi], edx
    mov     r8d, [rel df2_mask_tok]
    mov     ecx, 1
.jtb_mk_lp:
    mov     [rdi + rcx*4], r8d
    inc     ecx
    cmp     ecx, 8
    jl      .jtb_mk_lp

    ; slot_desc[u] (ring VAs filled per rank right before WC blast!)
    mov     eax, ebx
    shl     eax, 6                          ; u * 64 B
    lea     rdi, [r12 + DF2MS_SLOT_DESC_OFF + rax]
    mov     r8d, [r15 + JSPEC_META_CTX_LEN]
    mov     [rdi + 0x10], r8d               ; ctx_len
    mov     dword [rdi + 0x14], 8           ; b_blk = 8
    mov     [rdi + 0x18], edx               ; anchor_tok
    mov     r9d, [rsp + 72 + rbx*4]
    dec     r9d                             ; n_steps = r_u - 1 (1..7)
    mov     [rdi + 0x1c], r9d
    mov     [rdi + 0x20], r14d              ; mask_off
    mov     eax, ebx
    shl     eax, 3                          ; out_off = u * 8
    mov     [rdi + 0x24], eax

    ; mask_map[cur_mask_off + k] = u*8 + 1 + k
    xor     ecx, ecx
.jtb_mm_lp:
    cmp     ecx, r9d
    jae     .jtb_blk_rope
    lea     edx, [eax + ecx + 1]
    mov     [r12 + DF2MS_MASK_MAP_OFF + r14*4], edx
    inc     r14d
    inc     ecx
    jmp     .jtb_mm_lp

.jtb_blk_rope:
    mov     eax, ebx
    shl     eax, 11                         ; u * 8 * 64 * 4 B = u * 2048 B
    lea     rdi, [r12 + DF2MS_RCOS_BLK_OFF + rax]
    lea     rsi, [r12 + DF2MS_RSIN_BLK_OFF + rax]
    mov     edx, r8d                        ; pos0 = ctx_len
    mov     ecx, 8
    call    jspec_fill_df2_rope_buf

    inc     ebx
    jmp     .jtb_blk_lp

.jtb_blast:
    ; Compute trimmed active_sk = jspec_df2_active_sk(max_ctx_len)
    mov     edi, [rsp + 44]
    call    jspec_df2_active_sk
    mov     r15d, eax                       ; r15d = active_sk (1..16)

    ; Per-rank: stamp rank-local ring VAs, blast 26 KiB WC metadata, patch grids & sem
    xor     r13d, r13d                      ; rank = 0..1
.jtb_rk:
    ; Stamp slot_desc[0..u_draft-1].kv_ring_{k,v}_va for this rank
    xor     ebx, ebx
.jtb_sr_lp:
    cmp     ebx, [rsp + 28]
    jae     .jtb_cr_init
    mov     edi, r13d
    mov     esi, [rsp + 56 + rbx*4]
    call    jspec_slot_ring_va
    mov     ecx, ebx
    shl     ecx, 6
    mov     [r12 + DF2MS_SLOT_DESC_OFF + rcx + 0x00], rax
    add     rax, DF2_RING_V_OFF
    mov     [r12 + DF2MS_SLOT_DESC_OFF + rcx + 0x08], rax
    inc     ebx
    jmp     .jtb_sr_lp

.jtb_cr_init:
    ; Stamp ctx_desc[0..b_ctx-1].kv_ring_{k,v}_va for this rank
    xor     ebx, ebx
.jtb_cr_lp:
    cmp     ebx, [rsp + 36]
    jae     .jtb_wc_cp
    mov     edi, r13d
    movzx   esi, byte [rsp + 104 + rbx]
    call    jspec_slot_ring_va
    mov     ecx, ebx
    shl     ecx, 5
    mov     [r12 + DF2MS_CTX_DESC_OFF + rcx + 0x00], rax
    add     rax, DF2_RING_V_OFF
    mov     [r12 + DF2MS_CTX_DESC_OFF + rcx + 0x08], rax
    inc     ebx
    jmp     .jtb_cr_lp

.jtb_wc_cp:
    cld
    lea     rcx, [rel g_pbt_qmd_va]
    mov     rdi, [rcx + r13*8]
    add     rdi, PBT_DF2_MS_META_OFF
    mov     rsi, r12
    mov     rcx, (PBT_DF2_MS_META_BYTES / 8)
    rep     movsq

    ; Patch dynamic Phase 2A B_ctx grids if changed (and has_ctx != 0)
    mov     edx, [rsp + 36]
    test    edx, edx
    jz      .jtb_pt_ask
    cmp     edx, [rel g_df2_ms_last_bctx]
    je      .jtb_pt_ask
    lea     rcx, [rel g_df2_ms_p2a_gath_qmd]
    mov     rax, [rcx + r13*8]
    mov     [rax + 13*4], edx               ; gather grid_y = B_ctx
    lea     rcx, [rel g_df2_ms_p2a_ar_qmd]
    mov     rax, [rcx + r13*8]
    mov     [rax + 12*4], edx               ; AR grid_x = B_ctx
    lea     rcx, [rel g_df2_ms_p2a_ring_qmd]
    mov     rax, [rcx + r13*8]
    mov     [rax + 13*4], edx               ; ring write grid_y = B_ctx

.jtb_pt_ask:
    ; Patch 5x SWA Stage-1 grid_y = active_sk if changed
    cmp     r15d, [rel g_df2_ms_last_ask]
    je      .jtb_pt_sem
    mov     eax, r13d
    imul    eax, 5
    lea     r8, [rel g_df2_ms_swa_s1_qmd]
    xor     ecx, ecx
.jtb_ask_lp:
    mov     rdx, [r8 + rax*8]
    mov     [rdx + 13*4], r15d
    inc     eax
    inc     ecx
    cmp     ecx, 5
    jb      .jtb_ask_lp

.jtb_pt_sem:
    ; Arm monotonic release semaphore & flush posted BAR1 WC writes via readback!
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     rbx, [rel g_dev]
    add     rbx, rax
    inc     qword [rbx + G_SEM_SEQ]
    mov     rax, [rbx + G_SEM_SEQ]
    lea     rcx, [rel g_df2_ms_last_qmd]
    mov     rcx, [rcx + r13*8]
    mov     [rcx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, 2
    jl      .jtb_rk

    mov     eax, [rsp + 36]
    test    eax, eax
    jz      .jtb_upd_ask
    mov     [rel g_df2_ms_last_bctx], eax
.jtb_upd_ask:
    mov     [rel g_df2_ms_last_ask], r15d

    ; Submit BOTH GPUs concurrently and wait
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_PB_DF2_MS_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_PB_DF2_MS_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .jtb_w0_ok
    lea     rdi, [rel msg_tout0]
    call    sys_write_str
    jmp     .jtb_err
.jtb_w0_ok:
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .jtb_w1_ok
    lea     rdi, [rel msg_tout1]
    call    sys_write_str
    jmp     .jtb_err
.jtb_w1_ok:
    lfence

    ; Populate g_jspec_packed_toks[row_off_u] per drafted slot:
    ;   greedy slot  -> exact copy from CTRL_DF2_VERIFY_OFF[u*8 .. +r_u-1]
    ;   sampled slot -> pr7_sample_top20 per step from CTRL_PBT_DF2_T16_{VAL,ID}_OFF
    mov     dword [rsp + 124], 0            ; cur_mask_off = 0
    xor     ebx, ebx
.jtb_cp_lp:
    cmp     ebx, [rsp + 28]
    jae     .jtb_r1_lp_init
    mov     r12d, [rsp + 56 + rbx*4]        ; sid
    mov     r13d, [rsp + 72 + rbx*4]        ; r_u
    mov     r14d, [rsp + 88 + rbx*4]        ; row_off_u
    lea     rax, [rel g_jspec_samp_active]
    cmp     dword [rax + r12*4], 0
    jne     .jtb_cp_samp

    cld
    mov     r8, [rel g_dev + G_CTRL_VA]
    add     r8, CTRL_DF2_VERIFY_OFF
    mov     eax, ebx
    shl     eax, 5                          ; u * 8 * 4 B
    lea     rsi, [r8 + rax]
    lea     r9, [rel g_jspec_packed_toks]
    lea     rdi, [r9 + r14*4]
    mov     ecx, r13d
    rep     movsd
    jmp     .jtb_cp_nx

.jtb_cp_samp:
    mov     r15d, [rsp + 124]
    shl     r15d, 6                         ; cur_mask_off * 16 * 4 B
    mov     rax, [rel g_dev + G_CTRL_VA]
    lea     rcx, [rax + CTRL_PBT_DF2_T16_VAL_OFF]
    add     rcx, r15
    mov     [rsp + 128 + JSDA_T16_VAL], rcx
    lea     rcx, [rax + CTRL_PBT_DF2_T16_ID_OFF]
    add     rcx, r15
    mov     [rsp + 128 + JSDA_T16_ID], rcx
    mov     eax, r12d
    shl     eax, 5
    lea     rcx, [rel g_jspec_samp_cfg]
    add     rcx, rax
    mov     [rsp + 128 + JSDA_CFG], rcx
    mov     eax, r12d
    shl     eax, 4
    lea     rcx, [rel g_jspec_samp_rng]
    add     rcx, rax
    mov     [rsp + 128 + JSDA_RNG], rcx
    mov     rax, r12
    imul    rax, JSPEC_PRES_BYTES
    lea     rcx, [rel g_jspec_samp_pres]
    add     rcx, rax
    mov     [rsp + 128 + JSDA_PRES], rcx
    lea     rcx, [rel g_jspec_packed_toks]
    lea     rcx, [rcx + r14*4]
    mov     [rsp + 128 + JSDA_OUT_VIDS], rcx
    mov     rax, r12
    imul    rax, JSPEC_DRAFT_SLOT_BYTES
    lea     rcx, [rel g_jspec_draft_probs]
    add     rcx, rax
    mov     [rsp + 128 + JSDA_OUT_PROBS], rcx
    lea     rcx, [rel g_jspec_draft_ids]
    add     rcx, rax
    mov     [rsp + 128 + JSDA_OUT_IDS], rcx
    lea     eax, [r13d - 1]
    mov     [rsp + 128 + JSDA_N_STEPS], eax
    mov     eax, r12d
    shl     eax, 5
    lea     rcx, [rel g_jspec_meta]
    mov     eax, [rcx + rax + JSPEC_META_ANCHOR]
    mov     [rsp + 128 + JSDA_ANCHOR], eax
    lea     rdi, [rsp + 128]
    call    jspec_sample_draft_block

.jtb_cp_nx:
    lea     eax, [r13d - 1]
    add     [rsp + 124], eax
    inc     ebx
    jmp     .jtb_cp_lp

.jtb_r1_lp_init:
    ; Fill anchor token for any active slot with r_s == 1
    lea     r9, [rel g_jspec_packed_toks]
    xor     ebx, ebx
.jtb_r1_lp:
    cmp     ebx, [rsp + 24]
    jae     .jtb_clr_ctx
    mov     rax, [rsp + 8]
    cmp     dword [rax + rbx*4], 1
    jne     .jtb_r1_nx
    mov     rax, [rsp + 0]
    mov     eax, [rax + rbx*4]
    shl     eax, 5
    lea     rcx, [rel g_jspec_meta]
    mov     edx, [rcx + rax + JSPEC_META_ANCHOR]
    mov     rax, [rsp + 16]
    mov     eax, [rax + rbx*4]
    mov     [r9 + rax*4], edx
.jtb_r1_nx:
    inc     ebx
    jmp     .jtb_r1_lp

.jtb_clr_ctx:
    ; Clear pending n_ctx = 0 for every slot ingested in Phase 2A
    xor     ebx, ebx
.jtb_cc_lp:
    cmp     ebx, [rel g_jspec_max_slots]
    jae     .jtb_ok
    bt      [rsp + 48], ebx
    jnc     .jtb_cc_nx
    mov     eax, ebx
    shl     eax, 5
    lea     rcx, [rel g_jspec_meta]
    mov     dword [rcx + rax + JSPEC_META_N_CTX], 0
.jtb_cc_nx:
    inc     ebx
    jmp     .jtb_cc_lp

.jtb_ok:
    xor     eax, eax
    jmp     .jtb_ret
.jtb_fb:
    mov     eax, 1
    jmp     .jtb_ret
.jtb_err:
    mov     eax, -1
.jtb_ret:
    add     rsp, 216
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; !DF2_MULTISLOT_LEGACY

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
    lea     rcx, [rel g_jspec_samp_active]
    mov     edx, [rcx + rbx*4]
    mov     dword [rcx + rbx*4], 0
    mov     ecx, ebx
    shl     ecx, 5
    lea     rdi, [rel g_jspec_samp_cfg]
    mov     [rdi + rcx + 0], rax
    mov     [rdi + rcx + 8], rax
    mov     [rdi + rcx + 16], rax
    mov     [rdi + rcx + 24], rax
    mov     ecx, ebx
    shl     ecx, 4
    lea     rdi, [rel g_jspec_samp_rng]
    mov     [rdi + rcx + 0], rax
    mov     [rdi + rcx + 8], rax
    test    edx, edx
    jz      .jdas_done
    mov     rax, rbx
    imul    rax, JSPEC_PRES_BYTES
    lea     rdi, [rel g_jspec_samp_pres]
    add     rdi, rax
    call    pr7_presence_reset
.jdas_done:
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
;                                ecx = ingest_ring, r8d = is_final_chunk) -> eax = last_next_tok / -1
;   Advances slot_id in-place by chunk_len (1..8) tokens without disturbing Slot 0.
;   When is_final_chunk != 0 and slot_id has sampling active, runs Top-20 merge tail
;   and samples Token 1 via pr7_sample_top20 using slot_id's exact config/RNG/presence.
;   Caller must have drained other active slots' pending taps via q38_jspec_drain_all_taps().
q38_jspec_prefill_ragged_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame: 6*8 + 8 + 72 = 128 B (16B aligned).
    ;   [rsp+0]      outgoing 7th arg (out_probs=NULL) for pr7_sample_top20
    ;   [rsp+8]      u32 slot_id
    ;   [rsp+12]     u32 chunk_len
    ;   [rsp+16]     u32 old_pos
    ;   [rsp+20]     u32 last_next_tok
    ;   [rsp+24]     u32 want_samp
    ;   [rsp+32..63] u32 tmp_toks[8]
    sub     rsp, 72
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
    mov     [rsp + 8], r12d
    mov     [rsp + 12], r14d
    lea     rax, [rel g_pbt_slot_pos]
    mov     ebp, [rax + r12*4]              ; old_pos
    mov     [rsp + 16], ebp

    xor     eax, eax
    test    r8d, r8d
    jz      .jprc_ws_st
    lea     r9, [rel g_jspec_samp_active]
    cmp     dword [r9 + r12*4], 0
    je      .jprc_ws_st
    mov     eax, 1
.jprc_ws_st:
    mov     [rsp + 24], eax
    mov     [rel g_pbt_want_t20], eax
    mov     dword [rel g_jspec_build_mode], 1
    lea     rdi, [rsp + 8]
    mov     rsi, r13
    lea     rdx, [rsp + 12]
    mov     ecx, 1
    lea     r8,  [rsp + 32]
    call    q38_batch_forward_ragged
    mov     dword [rel g_jspec_build_mode], 0
    mov     dword [rel g_pbt_want_t20], 0
    test    eax, eax
    js      .jprc_err

    cmp     dword [rsp + 24], 0
    jne     .jprc_samp_t1
    lea     eax, [r14d - 1]
    mov     ebx, [rsp + 32 + rax*4]         ; greedy last_next_tok
    jmp     .jprc_t1_ok

.jprc_samp_t1:
    lea     eax, [r14d - 1]
    imul    eax, eax, 80                    ; (chunk_len - 1) * 20 * 4 B
    lea     rdi, [rel g_pbt_merged_t20_val]
    add     rdi, rax
    lea     rsi, [rel g_pbt_merged_t20_id]
    add     rsi, rax
    mov     edx, 20
    mov     ecx, r12d
    shl     ecx, 5
    lea     r10, [rel g_jspec_samp_cfg]
    lea     rcx, [r10 + rcx]
    mov     r8d, r12d
    shl     r8d, 4
    lea     r10, [rel g_jspec_samp_rng]
    lea     r8,  [r10 + r8]
    mov     r9, r12
    imul    r9, JSPEC_PRES_BYTES
    lea     r10, [rel g_jspec_samp_pres]
    add     r9, r10
    mov     qword [rsp + 0], 0              ; 7th arg out_probs = NULL
    call    pr7_sample_top20
    test    eax, eax
    js      .jprc_err
    mov     ebx, eax

.jprc_t1_ok:
    mov     [rsp + 20], ebx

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
    mov     edx, [rsp + 16]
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
    mov     eax, [rsp + 20]
    jmp     .jprc_ret
.jprc_err:
    mov     eax, -1
.jprc_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_jspec_config_slot_sampler(edi = slot_id, rsi = const Pr7SamplerCfg *cfg, edx = wants_samp)
;   Binds per-slot sampling configuration, seeds independent slot RNG, and zeroes
;   slot presence bitset (no-op on 31 KiB bitset when wants_samp == 0!).
q38_jspec_config_slot_sampler:
    push    rbx
    push    r12
    push    r13                             ; 3*8 + 8 = 32 (16B aligned)
    cmp     edi, JSPEC_MAX_SLOTS
    jae     .jcss_ret
    mov     ebx, edi
    mov     r12, rsi
    xor     r13d, r13d
    test    edx, edx
    setnz   r13b
    lea     rax, [rel g_jspec_samp_active]
    mov     [rax + rbx*4], r13d
    test    r12, r12
    jz      .jcss_chk_on
    mov     ecx, ebx
    shl     ecx, 5
    lea     rdi, [rel g_jspec_samp_cfg]
    add     rdi, rcx
    mov     rax, [r12 + 0]
    mov     [rdi + 0], rax
    mov     rax, [r12 + 8]
    mov     [rdi + 8], rax
    mov     rax, [r12 + 16]
    mov     [rdi + 16], rax
    mov     rax, [r12 + 24]
    mov     [rdi + 24], rax
.jcss_chk_on:
    test    r13d, r13d
    jz      .jcss_ret
    mov     eax, ebx
    shl     eax, 4
    lea     rdi, [rel g_jspec_samp_rng]
    add     rdi, rax
    xor     esi, esi
    test    r12, r12
    jz      .jcss_do_seed
    mov     rsi, [r12 + SCFG_SEED]
.jcss_do_seed:
    call    pr7_rng_seed
    mov     rax, rbx
    imul    rax, JSPEC_PRES_BYTES
    lea     rdi, [rel g_jspec_samp_pres]
    add     rdi, rax
    call    pr7_presence_reset
.jcss_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; q38_jspec_stage0_prep_sampler(edi = slot_id) -> eax (0 = greedy, 1 = sampling armed)
;   Prepares global g_sampling_active / g_sampler_cfg / g_req_rng / g_presence_bitset
;   for the final STAGE0 prefill chunk producing Token 1 via q38_forward_batch.
q38_jspec_stage0_prep_sampler:
    push    rbx                             ; 1*8 + 8 = 16 (16B aligned)
    cmp     edi, JSPEC_MAX_SLOTS
    jae     .jsp_off
    mov     ebx, edi
    lea     rax, [rel g_jspec_samp_active]
    cmp     dword [rax + rbx*4], 0
    je      .jsp_off
    mov     ecx, ebx
    shl     ecx, 5
    lea     rsi, [rel g_jspec_samp_cfg]
    add     rsi, rcx
    lea     rdi, [rel g_sampler_cfg]
    mov     rax, [rsi + 0]
    mov     [rdi + 0], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 8], rax
    mov     rax, [rsi + 16]
    mov     [rdi + 16], rax
    mov     rax, [rsi + 24]
    mov     [rdi + 24], rax
    mov     ecx, ebx
    shl     ecx, 4
    lea     rsi, [rel g_jspec_samp_rng]
    add     rsi, rcx
    mov     rax, [rsi + 0]
    mov     [rel g_req_rng + 0], rax
    mov     rax, [rsi + 8]
    mov     [rel g_req_rng + 8], rax
    lea     rdi, [rel g_presence_bitset]
    call    pr7_presence_reset
    mov     dword [rel g_sampling_active], 1
    mov     eax, 1
    pop     rbx
    ret
.jsp_off:
    mov     dword [rel g_sampling_active], 0
    xor     eax, eax
    pop     rbx
    ret

; q38_jspec_stage0_finish_sampler(edi = slot_id)
;   Disables global g_sampling_active and saves updated g_req_rng back to slot_id.
q38_jspec_stage0_finish_sampler:
    mov     dword [rel g_sampling_active], 0
    cmp     edi, JSPEC_MAX_SLOTS
    jae     .jsf_ret
    lea     rax, [rel g_jspec_samp_active]
    cmp     dword [rax + rdi*4], 0
    je      .jsf_ret
    mov     ecx, edi
    shl     ecx, 4
    lea     rdx, [rel g_jspec_samp_rng]
    mov     rax, [rel g_req_rng + 0]
    mov     [rdx + rcx + 0], rax
    mov     rax, [rel g_req_rng + 8]
    mov     [rdx + rcx + 8], rax
.jsf_ret:
    ret

; q38_jspec_note_slot_token(edi = slot_id, esi = tok_id)
;   Marks one committed output token (e.g. Token 1 after prefill) in slot_id's presence bitset.
q38_jspec_note_slot_token:
    sub     rsp, 8                          ; 8 + 8 = 16 (16B aligned)
    cmp     edi, JSPEC_MAX_SLOTS
    jae     .jnt_ret
    lea     rax, [rel g_jspec_samp_active]
    cmp     dword [rax + rdi*4], 0
    je      .jnt_ret
    mov     eax, edi
    imul    rax, JSPEC_PRES_BYTES
    lea     rdi, [rel g_jspec_samp_pres]
    add     rdi, rax
    call    pr7_presence_mark
.jnt_ret:
    add     rsp, 8
    ret

%endif ; !JSPEC_PURE_ONLY
%endif ; JOINT_SPEC_RUNTIME_INC
