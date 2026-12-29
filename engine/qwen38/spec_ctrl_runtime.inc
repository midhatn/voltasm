; ============================================================================
; spec_ctrl_runtime.inc - PR #3 Diamond + Top-7 Runtime Controllers (Pure x86-64 NASM)
;   Included by qwen38_engine.asm (zero libc, zero heap except sam_cpu_x86 mmap).
;
; Contains:
;   1. Shared PR #3 runtime config flags & telemetry counters
;   2. M8-SAM Phase-A (sam_cpu_x86.inc) + Top7LmsCtrl SSE2 FP64 NLMS &
;      4-bucket Beta-Binomial controller (STRICT invariant: DFlash2 stays k=7!)
;   3. dflash_supp_ids[512] O(1) epoch-stamped ring buffer for 32K+512 FR-Spec
; ============================================================================
%ifndef TOP7_RUNTIME_INC
%define TOP7_RUNTIME_INC

%define CTRL_DF2_SUPP_ROWS_OFF  0x8000  ; [512] u32 local row indices (2 KiB)
%define CTRL_DF2_SUPP_IDS_OFF   0x8800  ; [512] u32 canonical vocab IDs (2 KiB)
%define DF2_SUPP_CAP            512
%define DF2_SUPP_MASK           511
%ifndef VOCAB_SIZE
%define VOCAB_SIZE              248320
%endif
%ifndef SAM_CTX_SIZE
%define SAM_CTX_SIZE            256
%endif

; Offsets inside Top7LmsCtrl (128 bytes, 64-byte aligned, pure SSE2 scalar FP64):
%define LMS_THETA0              0x00    ; f64 b (base verify ms, init 11.5)
%define LMS_THETA1              0x08    ; f64 b*gamma (ms/tok, init 0.45)
%define LMS_THETA2              0x10    ; f64 c (cpu mult, init 1.0)
%define LMS_T_DF2_EMA           0x18    ; f64 DFlash2 draft EMA (ms, init 2.0)
%define LMS_TAU_DF2_EMA         0x20    ; f64 DFlash2 tok/round EMA (init 4.5)
%define LMS_SAM_ALPHA           0x28    ; f64[4] Beta-Binomial alpha
%define LMS_SAM_BETA            0x48    ; f64[4] Beta-Binomial beta
%define LMS_PROBE_CTR           0x68    ; u32 exploration counter
%define LMS_LAST_MODE           0x6c    ; u32 0=plain, 1=SAM, 2=DFlash2(k=7)
%define LMS_LAST_BUCKET         0x70    ; u32 SAM bucket 0..3
%define LMS_LAST_K              0x74    ; u32 last draft width (7 when mode==2)
%define LMS_CTRL_SIZE           128

; Export PR #3 runtime config flags & helpers to main.asm / gguf_qwen38 / safetensors_vfp6
extern st_frspec_pre_sharded
global g_vfp6_dir, g_tok_gguf_path, g_prompt_ids_str
global g_kv_q8, g_kv_fp16_force, g_max_seq, g_rope_fp64
global g_frspec_m, g_lmh_1bit_kg, g_sam_enabled, g_sam_min_len, g_spec_auto
global g_embed_host, g_df2_fp8, g_gdn_rank1
global g_rope_sin_off, g_rope_invf_off, g_kv_q8_layer_bytes, g_kv_fp16_valid_end
global g_sam_steps, g_sam_acc_total, g_sam_draft_toks, g_plain_steps
global g_df2_last_verify_b, g_df2_last_mode, g_df2_last_k
global g_df2_last_draft_ns, g_df2_last_verify_ns
global q38_sam_init, q38_sam_reset, q38_sam_feed_prompt
global q38_sam_step_anchor, q38_sam_decide, q38_sam_on_step_done, q38_sam_record_commit
global df2_supp_build_inv, df2_supp_reset, df2_supp_note_tokens, df2_supp_sync_ctrl
global g_kv_fp16q, g_kv_fp4_nope, g_kv_k8v4, g_kv_fp4_layer_bytes, g_kv_fp4_sub_off, g_bench_pr7
global g_kv_v_center_path, g_no_kv_v_center, g_kv_v_center_hash
global g_sampling_active, g_sampler_cfg, g_req_rng, g_presence_bitset
global g_cli_temp, g_cli_top_p, g_cli_top_k, g_cli_pres_pen, g_cli_seed, g_cli_has_seed
global g_pfx_last_df2_restored, g_df2_ring_synced, g_df2_last_prob_n_comm

section .rodata
align 8
d_lms_init_th0:     dq 11.5
d_lms_init_th1:     dq 0.45
d_lms_init_th2:     dq 1.0
d_lms_init_tdf2:    dq 2.0
d_lms_init_taudf2:  dq 4.5
d_lms_init_a0:      dq 2.0, 4.0, 9.0, 19.0
d_lms_init_b0:      dq 2.0, 1.0, 1.0, 1.0
d_lms_zero:         dq 0.0
d_lms_one:          dq 1.0
d_lms_09:           dq 0.9
d_lms_01:           dq 0.1
d_lms_mu:           dq 0.25
d_lms_eps:          dq 0.000001
d_lms_tcpu:         dq 0.02             ; ~20 us host dispatch overhead
d_lms_th0_min:      dq 2.0
d_lms_th0_max:      dq 80.0
d_lms_g_min:        dq 0.005
d_lms_g_max:        dq 0.25
d_lms_th2_min:      dq 0.5
d_lms_th2_max:      dq 2.0
d_lms_p_hi:         dq 0.9999
d_lms_inv_1e6:      dq 0.000001         ; ns -> ms
d_lms_tdf2_min:     dq 0.1

section .bss
alignb 64
g_vfp6_dir:         resq 1              ; non-zero ptr -> Diamond safetensors path
g_tok_gguf_path:    resq 1              ; optional --tokenizer <file.gguf>
g_prompt_ids_str:   resq 1              ; optional --prompt-ids "1,2,3"
g_kv_q8:            resd 1              ; 1 = Q8_0_64 KV + IDP4A FlashDecoding
g_kv_fp16_force:    resd 1              ; 1 = user explicitly passed --kv-fp16
g_max_seq:          resd 1              ; default 4096, up to 262144 with --kv-q8
g_rope_fp64:        resd 1              ; 1 = k_rope64_mod_fp64_sm70 Mode B
g_frspec_m:         resd 1              ; 0=auto, 16384=32k, 32768=64k, -1=off
g_lmh_1bit_kg:      resd 1              ; 0=off, 256=--frspec 1bit (512 tot), 512=--frspec 1bit-1k (1024 tot)
g_sam_enabled:      resd 1              ; 1 = M8-SAM Phase-A enabled
g_sam_min_len:      resd 1              ; default 10 (--sam-min-len N)
g_spec_auto:        resd 1              ; 1 = Top7LmsCtrl NLMS + SAM + DFlash2(k=7)
g_embed_host:       resd 1              ; 1 = Experiment G4 NUMA Node-0 pinned-host embed
g_df2_fp8:          resd 1              ; 1 = DFlash2 FP8-E4M3 / VFP6 drafter path
g_gdn_rank1:        resd 1              ; 1 = opt-in k_gdn_conv_rank1_decode_sm70
g_sam_inited:       resd 1
g_kv_fp16_valid_end: resd 1             ; end pos up to which G_KV_VA (FP16) matches G_KV_Q8_VA

alignb 8
g_rope_sin_off:     resq 1              ; byte offset of rope_sin inside G_ROPE_VA
g_rope_invf_off:    resq 1              ; byte offset of inv_freq_f64[32] inside G_ROPE_VA
g_kv_q8_layer_bytes: resq 1             ; g_max_seq * 1088 (K_q8+K_sc+V_q8+V_sc)

; Telemetry counters
g_sam_steps:        resq 1
g_sam_acc_total:    resq 1
g_sam_draft_toks:   resq 1
g_plain_steps:      resq 1
g_df2_last_draft_ns:  resq 1
g_df2_last_verify_ns: resq 1
g_df2_last_verify_b:  resd 1
g_df2_last_mode:      resd 1
g_df2_last_k:         resd 1
g_sam_pending_cnt:    resd 1
g_sam_pending_mlen:   resd 1
g_sam_pending_draft:  resd 8

alignb 64
g_sam_ctx:          resb SAM_CTX_SIZE
alignb 64
g_lms_ctrl:         resb LMS_CTRL_SIZE

; dflash_supp_ids[512] O(1) epoch-stamped ring buffer (1.92 MiB BSS, 0 heap)
alignb 64
g_vocab_to_perm:    resd VOCAB_SIZE     ; built once from st_perm_host_ptr
g_supp_stamp:       resd VOCAB_SIZE     ; epoch stamp for O(1) dedup
g_supp_inv_ready:   resd 1              ; 1 if g_vocab_to_perm initialized
g_supp_epoch:       resd 1              ; incremented on reset
g_supp_head:        resd 1              ; ring cursor
g_supp_cnt:         resd 1              ; active count 0..512
g_supp_dirty:       resd 1              ; 1 -> sync rows/ids to CTRL_VA
g_supp_base_v:      resd 1              ; 2 * g_frspec_m (32768 or 65536)
alignb 64
g_supp_vocab_ids:   resd DF2_SUPP_CAP
g_supp_row_r0:      resd DF2_SUPP_CAP
g_supp_row_r1:      resd DF2_SUPP_CAP

; PR #7 runtime flags, sampling state & KV-FP4 layout
alignb 8
g_kv_fp16q:             resd 1
g_kv_fp4_nope:          resd 1
g_kv_k8v4:              resd 1
g_no_kv_v_center:       resd 1
g_bench_pr7:            resd 1
g_sampling_active:      resd 1
g_pfx_last_df2_restored: resd 1
g_df2_ring_synced:      resd 1
g_df2_last_prob_n_comm: resd 1
g_cli_temp:             resd 1
g_cli_top_p:            resd 1
g_cli_top_k:            resd 1
g_cli_pres_pen:         resd 1
g_cli_has_seed:         resd 1
alignb 8
g_cli_seed:             resq 1
g_kv_fp4_layer_bytes:   resq 1
g_kv_fp4_sub_off:       resq 6
g_kv_v_center_path:     resq 1
g_kv_v_center_hash:     resq 1
alignb 64
g_sampler_cfg:          resb 32
g_req_rng:              resb 16
alignb 64
g_presence_bitset:      resb 31040

section .text
%include "sam_cpu_x86.inc"

; ----------------------------------------------------------------------------
; _lms_reset_ctrl() - initialize Top7LmsCtrl defaults (SSE2 FP64)
; ----------------------------------------------------------------------------
_lms_reset_ctrl:
    lea     rax, [rel g_lms_ctrl]
    movsd   xmm0, [rel d_lms_init_th0]
    movsd   [rax + LMS_THETA0], xmm0
    movsd   xmm0, [rel d_lms_init_th1]
    movsd   [rax + LMS_THETA1], xmm0
    movsd   xmm0, [rel d_lms_init_th2]
    movsd   [rax + LMS_THETA2], xmm0
    movsd   xmm0, [rel d_lms_init_tdf2]
    movsd   [rax + LMS_T_DF2_EMA], xmm0
    movsd   xmm0, [rel d_lms_init_taudf2]
    movsd   [rax + LMS_TAU_DF2_EMA], xmm0
    lea     rdx, [rel d_lms_init_a0]
    lea     r8,  [rel d_lms_init_b0]
    xor     ecx, ecx
.lrc_lp:
    movsd   xmm0, [rdx + rcx*8]
    movsd   xmm1, [r8  + rcx*8]
    movsd   [rax + LMS_SAM_ALPHA + rcx*8], xmm0
    movsd   [rax + LMS_SAM_BETA  + rcx*8], xmm1
    inc     ecx
    cmp     ecx, 4
    jl      .lrc_lp
    mov     dword [rax + LMS_PROBE_CTR], 0
    mov     dword [rax + LMS_LAST_MODE], 2
    mov     dword [rax + LMS_LAST_BUCKET], 0
    mov     dword [rax + LMS_LAST_K], 7
    ret

; ----------------------------------------------------------------------------
; int64 q38_sam_init() - lazily allocates 32 MiB SAM arena & resets controller
; ----------------------------------------------------------------------------
q38_sam_init:
    cmp     dword [rel g_sam_inited], 0
    jne     .si_already
    mov     ecx, [rel g_sam_min_len]
    test    ecx, ecx
    jnz     .si_ml_ok
    mov     ecx, SAM_DEFAULT_MIN_LEN
.si_ml_ok:
    cmp     dword [rel g_spec_auto], 0
    je      .si_go
    mov     ecx, 4                      ; Top7LmsCtrl buckets start at len 4!
.si_go:
    lea     rdi, [rel g_sam_ctx]
    xor     esi, esi
    xor     edx, edx
    call    sam_init
    test    rax, rax
    js      .si_ret
    mov     dword [rel g_sam_inited], 1
.si_already:
    call    _lms_reset_ctrl
    xor     eax, eax
.si_ret:
    ret

; ----------------------------------------------------------------------------
; void q38_sam_reset() - O(1) reset for new sequence / repeat run
; ----------------------------------------------------------------------------
q38_sam_reset:
    mov     qword [rel g_sam_steps], 0
    mov     qword [rel g_sam_acc_total], 0
    mov     qword [rel g_sam_draft_toks], 0
    mov     qword [rel g_plain_steps], 0
    mov     dword [rel g_sam_pending_cnt], 0
    mov     dword [rel g_sam_pending_mlen], 0
    call    df2_supp_reset
    cmp     dword [rel g_sam_inited], 0
    je      .sr_done
    lea     rdi, [rel g_sam_ctx]
    call    sam_reset
    mov     esi, [rel g_sam_min_len]
    test    esi, esi
    jnz     .sr_ml
    mov     esi, SAM_DEFAULT_MIN_LEN
.sr_ml:
    cmp     dword [rel g_spec_auto], 0
    je      .sr_set
    mov     esi, 4
.sr_set:
    lea     rdi, [rel g_sam_ctx]
    call    sam_set_min_len
    call    _lms_reset_ctrl
.sr_done:
    ret

; ----------------------------------------------------------------------------
; void q38_sam_feed_prompt(rdi = tok_ptr, esi = count)
; ----------------------------------------------------------------------------
q38_sam_feed_prompt:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12d, esi
    call    df2_supp_note_tokens
    mov     eax, [rel g_sam_enabled]
    or      eax, [rel g_spec_auto]
    jz      .sfp_done
    cmp     dword [rel g_sam_inited], 0
    jne     .sfp_inited
    call    q38_sam_init
    test    rax, rax
    js      .sfp_done
.sfp_inited:
    lea     rdi, [rel g_sam_ctx]
    mov     rsi, rbx
    mov     edx, r12d
    call    sam_feed_prompt
.sfp_done:
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void q38_sam_step_anchor(edi = tok_id)
;   Advances SAM with a single committed token and caches its pre-extend draft!
; ----------------------------------------------------------------------------
q38_sam_step_anchor:
    push    rbx
    mov     ebx, edi
    ; Also register rare token in dflash_supp_ids[512] if FR-Spec active!
    sub     rsp, 16
    mov     [rsp], ebx
    mov     rdi, rsp
    mov     esi, 1
    call    df2_supp_note_tokens
    add     rsp, 16

    mov     eax, [rel g_sam_enabled]
    or      eax, [rel g_spec_auto]
    jz      .ssa_done
    cmp     dword [rel g_sam_inited], 0
    je      .ssa_done
    ; Capture pre-extend match_len AFTER sam_advance_query inside sam_step_token:
    ; Note sam_step_token calls sam_advance_query -> sam_propose -> sam_extend,
    ; and sam_extend does NOT overwrite SAM_CTX_M_LEN!
    lea     rdi, [rel g_sam_ctx]
    mov     esi, ebx
    lea     rdx, [rel g_sam_pending_draft]
    call    sam_step_token
    mov     [rel g_sam_pending_cnt], eax
    lea     rcx, [rel g_sam_ctx]
    mov     ecx, [rcx + SAM_CTX_M_LEN]
    mov     [rel g_sam_pending_mlen], ecx
.ssa_done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void q38_sam_record_commit(rdi = tok_ptr, esi = count)
;   Feeds all committed tokens [0..count-1] in chronological order; the last
;   token leaves g_sam_pending_draft/cnt/mlen ready for the next verify step!
; ----------------------------------------------------------------------------
q38_sam_record_commit:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12d, esi
    xor     r13d, r13d
.src_lp:
    cmp     r13d, r12d
    jge     .src_done
    mov     edi, [rbx + r13*4]
    call    q38_sam_step_anchor
    inc     r13d
    jmp     .src_lp
.src_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; (eax = mode, edx = k_draft) q38_sam_decide(edi = max_k, rsi = out_draft_ptr)
;   mode: 0 = plain (k=0), 1 = M8-SAM (k in 1..max_k), 2 = DFlash2 (k=max_k, strictly 7 when max_k==7!)
; ----------------------------------------------------------------------------
q38_sam_decide:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi                   ; max_k (0..7)
    mov     r13, rsi                    ; out_draft_ptr

    mov     eax, [rel g_sam_enabled]
    or      eax, [rel g_spec_auto]
    jz      .sd_df2
    cmp     dword [rel g_sam_inited], 0
    je      .sd_df2
    test    r12d, r12d
    jle     .sd_plain

    mov     ecx, [rel g_sam_pending_cnt]
    cmp     ecx, r12d
    jbe     .sd_cnt_ok
    mov     ecx, r12d
.sd_cnt_ok:
    mov     ebx, ecx                    ; n_sam (0..max_k)

    ; Pure --sam mode (without --spec auto): deterministic M8-SAM if n_sam > 0, else DFlash2!
    cmp     dword [rel g_spec_auto], 0
    jne     .sd_auto
    test    ebx, ebx
    jz      .sd_df2
    ; Copy ebx draft tokens to out_draft_ptr
    xor     eax, eax
.sd_cp1:
    cmp     eax, ebx
    jge     .sd_ret_sam
    lea     rdx, [rel g_sam_pending_draft]
    mov     edx, [rdx + rax*4]
    mov     [r13 + rax*4], edx
    inc     eax
    jmp     .sd_cp1
.sd_ret_sam:
    lea     rcx, [rel g_lms_ctrl]
    mov     dword [rcx + LMS_LAST_MODE], 1
    mov     [rcx + LMS_LAST_K], ebx
    mov     eax, 1
    mov     edx, ebx
    jmp     .sd_exit

.sd_auto:
    ; Top7LmsCtrl SSE2 FP64 online cost model (STRICT invariant: DFlash2 evaluated at full max_k!)
    lea     rax, [rel g_lms_ctrl]
    movsd   xmm8,  [rax + LMS_THETA0]   ; th0
    movsd   xmm9,  [rax + LMS_THETA1]   ; th1
    movsd   xmm10, [rax + LMS_THETA2]   ; th2
    mulsd   xmm10, [rel d_lms_tcpu]     ; th2 * t_cpu
    addsd   xmm8,  xmm10                ; base = th0 + th2*t_cpu

    ; 1. R_plain = 1.0 / (base + th1 * 1.0)
    movsd   xmm0, xmm8
    addsd   xmm0, xmm9                  ; L(1)
    movsd   xmm1, [rel d_lms_one]
    divsd   xmm1, xmm0                  ; xmm1 = R_plain

    ; 2. R_df2 = tau_df2_ema / (t_df2_ema + L(1 + max_k))  [STRICT k = max_k (7)!]
    lea     edx, [r12d + 1]
    cvtsi2sd xmm0, edx
    mulsd   xmm0, xmm9
    addsd   xmm0, xmm8                  ; L(1 + max_k)
    addsd   xmm0, [rax + LMS_T_DF2_EMA]
    movsd   xmm2, [rax + LMS_TAU_DF2_EMA]
    divsd   xmm2, xmm0                  ; xmm2 = R_df2

    ; 3. Best M8-SAM proposal (if n_sam > 0)
    movsd   xmm3, [rel d_lms_zero]      ; best R_sam = 0.0
    xor     r8d, r8d                    ; best k* = 0
    xor     r9d, r9d                    ; bucket w = 0
    test    ebx, ebx
    jz      .sd_pick

    mov     edx, [rel g_sam_pending_mlen]
    cmp     edx, 8
    jl      .sd_bkt_ok
    mov     r9d, 1
    cmp     edx, 12
    jl      .sd_bkt_ok
    mov     r9d, 2
    cmp     edx, 20
    jl      .sd_bkt_ok
    mov     r9d, 3
.sd_bkt_ok:
    movsd   xmm4, [rax + LMS_SAM_ALPHA + r9*8]
    movsd   xmm5, xmm4
    addsd   xmm5, [rax + LMS_SAM_BETA  + r9*8]
    divsd   xmm4, xmm5                  ; xmm4 = p_w

    ; Loop k = 1..n_sam: E_tok(k) = 1 + sum_{j=1..k} p_w^j
    movsd   xmm5, [rel d_lms_one]       ; p_pow = 1.0
    movsd   xmm6, [rel d_lms_one]       ; E_tok = 1.0
    mov     ecx, 1
.sd_sam_lp:
    cmp     ecx, ebx
    jg      .sd_pick
    mulsd   xmm5, xmm4                  ; p_w^k
    addsd   xmm6, xmm5                  ; E_tok(k)
    lea     edx, [ecx + 1]              ; T = 1 + k
    cvtsi2sd xmm0, edx
    mulsd   xmm0, xmm9
    addsd   xmm0, xmm8                  ; L(1 + k)
    movsd   xmm7, xmm6
    divsd   xmm7, xmm0                  ; R_sam(k)
    ucomisd xmm7, xmm3
    jbe     .sd_sam_nxt
    movsd   xmm3, xmm7
    mov     r8d, ecx                    ; k* = k
.sd_sam_nxt:
    inc     ecx
    jmp     .sd_sam_lp

.sd_pick:
    ; Prefer SAM if r8d > 0 && R_sam >= R_df2 && R_sam >= R_plain
    test    r8d, r8d
    jz      .sd_chk_df2
    ucomisd xmm3, xmm2
    jb      .sd_chk_df2
    ucomisd xmm3, xmm1
    jb      .sd_chk_df2
    ; Selected SAM (k = r8d, bucket = r9d)!
    mov     dword [rax + LMS_LAST_MODE], 1
    mov     [rax + LMS_LAST_BUCKET], r9d
    mov     [rax + LMS_LAST_K], r8d
    xor     ecx, ecx
.sd_cp2:
    cmp     ecx, r8d
    jge     .sd_ret_sam2
    lea     rdx, [rel g_sam_pending_draft]
    mov     edx, [rdx + rcx*4]
    mov     [r13 + rcx*4], edx
    inc     ecx
    jmp     .sd_cp2
.sd_ret_sam2:
    mov     eax, 1
    mov     edx, r8d
    jmp     .sd_exit

.sd_chk_df2:
    ucomisd xmm2, xmm1
    jae     .sd_df2
    ; Plain decode wins — periodic 1-in-16 exploration probe to recover DFlash2!
    inc     dword [rax + LMS_PROBE_CTR]
    test    dword [rax + LMS_PROBE_CTR], 15
    jz      .sd_df2
.sd_plain:
    lea     rcx, [rel g_lms_ctrl]
    mov     dword [rcx + LMS_LAST_MODE], 0
    mov     dword [rcx + LMS_LAST_K], 0
    xor     eax, eax
    xor     edx, edx
    jmp     .sd_exit

.sd_df2:
    lea     rcx, [rel g_lms_ctrl]
    mov     dword [rcx + LMS_LAST_MODE], 2
    mov     [rcx + LMS_LAST_K], r12d
    mov     eax, 2
    mov     edx, r12d
.sd_exit:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void q38_sam_on_step_done(edi=mode, esi=k_draft, edx=a_committed,
;                           rcx=draft_ns, r8=verify_ns)
;   Updates telemetry + Top7LmsCtrl NLMS & Beta-Binomial / DFlash2 EMAs!
; ----------------------------------------------------------------------------
q38_sam_on_step_done:
    lea     rax, [rel g_lms_ctrl]
    ; 1. Telemetry counters
    cmp     edi, 1
    jne     .osd_t_plain
    inc     qword [rel g_sam_steps]
    mov     r9d, edx
    add     [rel g_sam_acc_total], r9
    mov     r9d, esi
    add     [rel g_sam_draft_toks], r9
    jmp     .osd_lms
.osd_t_plain:
    test    edi, edi
    jnz     .osd_lms
    inc     qword [rel g_plain_steps]

.osd_lms:
    cmp     dword [rel g_spec_auto], 0
    je      .osd_ret

    ; 2. Normalized-LMS update on verify latency: x = [1.0, T, t_cpu]
    lea     r9d, [esi + 1]              ; T = 1 + k_draft
    movsd   xmm0, [rel d_lms_one]       ; x0 = 1.0
    cvtsi2sd xmm1, r9d                  ; x1 = T
    movsd   xmm2, [rel d_lms_tcpu]      ; x2 = t_cpu
    cvtsi2sd xmm3, r8                   ; verify_ns
    mulsd   xmm3, [rel d_lms_inv_1e6]   ; L_obs (ms)

    ; L_hat = th0*x0 + th1*x1 + th2*x2
    movsd   xmm4, [rax + LMS_THETA0]
    movsd   xmm5, [rax + LMS_THETA1]
    mulsd   xmm5, xmm1
    addsd   xmm4, xmm5
    movsd   xmm5, [rax + LMS_THETA2]
    mulsd   xmm5, xmm2
    addsd   xmm4, xmm5                  ; L_hat
    subsd   xmm3, xmm4                  ; e = L_obs - L_hat

    ; denom = 1.0 + T^2 + t_cpu^2 + eps
    movsd   xmm5, xmm1
    mulsd   xmm5, xmm1
    addsd   xmm5, xmm0
    movsd   xmm6, xmm2
    mulsd   xmm6, xmm2
    addsd   xmm5, xmm6
    addsd   xmm5, [rel d_lms_eps]

    ; step = mu * e / denom
    mulsd   xmm3, [rel d_lms_mu]
    divsd   xmm3, xmm5

    ; theta0 += step * 1.0, clamp [2.0, 80.0]
    movsd   xmm4, [rax + LMS_THETA0]
    addsd   xmm4, xmm3
    maxsd   xmm4, [rel d_lms_th0_min]
    minsd   xmm4, [rel d_lms_th0_max]
    movsd   [rax + LMS_THETA0], xmm4

    ; theta1 += step * T, clamp [0.005*th0, 0.25*th0]
    movsd   xmm5, [rax + LMS_THETA1]
    movsd   xmm6, xmm3
    mulsd   xmm6, xmm1
    addsd   xmm5, xmm6
    movsd   xmm6, xmm4
    mulsd   xmm6, [rel d_lms_g_min]
    movsd   xmm7, xmm4
    mulsd   xmm7, [rel d_lms_g_max]
    maxsd   xmm5, xmm6
    minsd   xmm5, xmm7
    movsd   [rax + LMS_THETA1], xmm5

    ; theta2 += step * t_cpu, clamp [0.5, 2.0]
    movsd   xmm5, [rax + LMS_THETA2]
    movsd   xmm6, xmm3
    mulsd   xmm6, xmm2
    addsd   xmm5, xmm6
    maxsd   xmm5, [rel d_lms_th2_min]
    minsd   xmm5, [rel d_lms_th2_max]
    movsd   [rax + LMS_THETA2], xmm5

    ; 3. Mode-specific EMA / Beta-Binomial update
    cmp     edi, 1
    je      .osd_upd_sam
    cmp     edi, 2
    jne     .osd_ret

    ; DFlash2 EMA update
    cvtsi2sd xmm0, rcx
    mulsd   xmm0, [rel d_lms_inv_1e6]   ; t_df2 (ms)
    maxsd   xmm0, [rel d_lms_tdf2_min]
    movsd   xmm1, [rax + LMS_T_DF2_EMA]
    mulsd   xmm1, [rel d_lms_09]
    mulsd   xmm0, [rel d_lms_01]
    addsd   xmm1, xmm0
    movsd   [rax + LMS_T_DF2_EMA], xmm1

    cvtsi2sd xmm0, edx                  ; a_committed (1..8)
    maxsd   xmm0, [rel d_lms_one]
    movsd   xmm1, [rax + LMS_TAU_DF2_EMA]
    mulsd   xmm1, [rel d_lms_09]
    mulsd   xmm0, [rel d_lms_01]
    addsd   xmm1, xmm0
    movsd   [rax + LMS_TAU_DF2_EMA], xmm1
    ret

.osd_upd_sam:
    ; Beta-Binomial conjugate update on bucket w:
    ;   accepted_drafts = a_committed - 1 (clamped 0..k_draft)
    ;   rejected_drafts = k_draft - accepted_drafts
    mov     r9d, [rax + LMS_LAST_BUCKET]
    and     r9d, 3
    mov     r10d, edx
    dec     r10d
    jns     .osd_ac_ge0
    xor     r10d, r10d
.osd_ac_ge0:
    cmp     r10d, esi
    jle     .osd_ac_ok
    mov     r10d, esi
.osd_ac_ok:
    mov     r11d, esi
    sub     r11d, r10d                  ; rejected
    movsd   xmm0, [rax + LMS_SAM_ALPHA + r9*8]
    mulsd   xmm0, [rel d_lms_09]
    cvtsi2sd xmm2, r10d
    addsd   xmm0, xmm2
    movsd   [rax + LMS_SAM_ALPHA + r9*8], xmm0

    movsd   xmm1, [rax + LMS_SAM_BETA + r9*8]
    mulsd   xmm1, [rel d_lms_09]
    cvtsi2sd xmm2, r11d
    addsd   xmm1, xmm2
    movsd   [rax + LMS_SAM_BETA + r9*8], xmm1
.osd_ret:
    ret

; ============================================================================
; dflash_supp_ids[512] O(1) Epoch-Stamped Ring Buffer (32K+512 FR-Spec)
; ============================================================================

; void df2_supp_build_inv(rdi = perm_to_vocab_host_ptr, esi = vocab_size, edx = base_v)
df2_supp_build_inv:
    mov     dword [rel g_supp_inv_ready], 0
    test    rdi, rdi
    jz      .sbi_ret
    cmp     esi, VOCAB_SIZE
    jbe     .sbi_vok
    mov     esi, VOCAB_SIZE
.sbi_vok:
    mov     [rel g_supp_base_v], edx
    lea     r8, [rel g_vocab_to_perm]
    xor     ecx, ecx
.sbi_lp:
    cmp     ecx, esi
    jae     .sbi_done
    mov     eax, [rdi + rcx*4]          ; canonical vocab ID v = perm_to_vocab[p]
    cmp     eax, VOCAB_SIZE
    jae     .sbi_nxt
    mov     [r8 + rax*4], ecx           ; g_vocab_to_perm[v] = p
.sbi_nxt:
    inc     ecx
    jmp     .sbi_lp
.sbi_done:
    mov     dword [rel g_supp_inv_ready], 1
    call    df2_supp_reset
.sbi_ret:
    ret

; void df2_supp_reset() - O(1) clear via epoch increment!
df2_supp_reset:
    inc     dword [rel g_supp_epoch]
    jnz     .dsr_ok
    ; Wrap-around guard (once per 4 billion resets): zero g_supp_stamp
    push    rdi
    push    rcx
    cld
    lea     rdi, [rel g_supp_stamp]
    xor     eax, eax
    mov     ecx, VOCAB_SIZE
    rep     stosd
    mov     dword [rel g_supp_epoch], 1
    pop     rcx
    pop     rdi
.dsr_ok:
    mov     dword [rel g_supp_head], 0
    mov     dword [rel g_supp_cnt], 0
    mov     dword [rel g_supp_dirty], 1
    lea     rdi, [rel df2_qwen38_pinned_specials]
    mov     esi, PR7_QWEN38_SPECIAL_COUNT
    jmp     df2_supp_note_tokens

; void df2_supp_note_tokens(rdi = tok_ptr, esi = count)
df2_supp_note_tokens:
    cmp     dword [rel g_supp_inv_ready], 0
    je      .dsn_ret
    test    esi, esi
    jle     .dsn_ret
    push    rbx
    push    r12
    push    r13
    lea     r8,  [rel g_vocab_to_perm]
    lea     r9,  [rel g_supp_stamp]
    mov     r10d, [rel g_supp_epoch]
    mov     r11d, [rel g_supp_base_v]   ; 32768 or 65536
    xor     ecx, ecx
.dsn_lp:
    cmp     ecx, esi
    jge     .dsn_done
    mov     eax, [rdi + rcx*4]          ; canonical vocab id v
    cmp     eax, VOCAB_SIZE
    jae     .dsn_nxt
    mov     edx, [r8 + rax*4]           ; perm_id = g_vocab_to_perm[v]
    ; Map perm_id -> (r13d = owner_rank [0|1], r12d = local_row [0..124159])
    cmp     dword [rel st_frspec_pre_sharded], 0
    jne     .dsn_pre_sharded
    ; Rank-ordered SH_FRSPEC_EO: owner_rank = (perm>>5)&1, local_row = ((perm>>6)<<5)|(perm&31)
    mov     r12d, edx
    shr     r12d, 5
    mov     r13d, r12d
    and     r13d, 1
    shr     r12d, 1
    shl     r12d, 5
    and     edx, 31
    or      r12d, edx
    jmp     .dsn_chk_base
.dsn_pre_sharded:
    ; HF interleaved_even_odd: [0..124159] = GPU 0, [124160..248319] = GPU 1
    xor     r13d, r13d
    mov     r12d, edx
    cmp     r12d, VOCAB_HALF
    jb      .dsn_chk_base
    mov     r13d, 1
    sub     r12d, VOCAB_HALF
.dsn_chk_base:
    ; Skip if local_row < M_base_local (= g_supp_base_v / 2 = 16384 or 32768)!
    mov     ebx, r11d
    shr     ebx, 1
    cmp     r12d, ebx
    jb      .dsn_nxt
    cmp     [r9 + rax*4], r10d
    je      .dsn_nxt                    ; already in ring this epoch!

    mov     ebx, [rel g_supp_head]
    and     ebx, DF2_SUPP_MASK
    ; If ring full, clear evicted token's epoch stamp so it can be re-added later!
    cmp     dword [rel g_supp_cnt], DF2_SUPP_CAP
    jb      .dsn_no_evict
    push    r12
    lea     r12, [rel g_supp_vocab_ids]
    mov     r12d, [r12 + rbx*4]
    cmp     r12d, VOCAB_SIZE
    jae     .dsn_ev_done
    mov     dword [r9 + r12*4], 0
.dsn_ev_done:
    pop     r12
.dsn_no_evict:
    mov     [r9 + rax*4], r10d          ; stamp[v] = epoch
    push    r12
    lea     r12, [rel g_supp_vocab_ids]
    mov     [r12 + rbx*4], eax          ; canonical vocab ID
    pop     r12

    mov     eax, 0xffffffff
    mov     edx, eax
    test    r13d, r13d
    jnz     .dsn_r1
    mov     eax, r12d                   ; rank 0 owns
    jmp     .dsn_wr_rows
.dsn_r1:
    mov     edx, r12d                   ; rank 1 owns
.dsn_wr_rows:
    lea     r12, [rel g_supp_row_r0]
    mov     [r12 + rbx*4], eax
    lea     r12, [rel g_supp_row_r1]
    mov     [r12 + rbx*4], edx

    inc     ebx
    and     ebx, DF2_SUPP_MASK
    mov     [rel g_supp_head], ebx
    mov     eax, [rel g_supp_cnt]
    cmp     eax, DF2_SUPP_CAP
    jae     .dsn_cnt_max
    inc     eax
    mov     [rel g_supp_cnt], eax
.dsn_cnt_max:
    mov     dword [rel g_supp_dirty], 1
.dsn_nxt:
    inc     ecx
    jmp     .dsn_lp
.dsn_done:
    pop     r13
    pop     r12
    pop     rbx
.dsn_ret:
    ret

; void df2_supp_sync_ctrl()
;   Writes g_supp_cnt -> CTRL_DF2_STATE_OFF[+64], and copies 2 KiB row/id
;   arrays into CTRL_DF2_SUPP_ROWS_OFF / CTRL_DF2_SUPP_IDS_OFF (and in TP=1,
;   half-1 rows into CTRL_DF2_SUPP_ROWS_TP1_OFF on GPU 0) when dirty!
df2_supp_sync_ctrl:
    mov     eax, [rel g_supp_cnt]
    mov     r8, [rel g_dev + G_CTRL_VA]
    mov     [r8 + CTRL_DF2_STATE_OFF + 64], eax
    cmp     dword [rel g_tp1_mode], 0
    jne     .dsc_cnt_ok
    mov     r9, [rel g_dev + G_STRIDE + G_CTRL_VA]
    mov     [r9 + CTRL_DF2_STATE_OFF + 64], eax
.dsc_cnt_ok:
    cmp     dword [rel g_supp_dirty], 0
    je      .dsc_ret
    mov     dword [rel g_supp_dirty], 0
    test    eax, eax
    jz      .dsc_ret
    push    rsi
    push    rdi
    push    rcx
    cld
    ; GPU 0 / half 0 local rows
    lea     rdi, [r8 + CTRL_DF2_SUPP_ROWS_OFF]
    lea     rsi, [rel g_supp_row_r0]
    mov     ecx, DF2_SUPP_CAP
    rep     movsd
    ; Canonical vocab IDs on GPU 0
    lea     rdi, [r8 + CTRL_DF2_SUPP_IDS_OFF]
    lea     rsi, [rel g_supp_vocab_ids]
    mov     ecx, DF2_SUPP_CAP
    rep     movsd
    cmp     dword [rel g_tp1_mode], 0
    jne     .dsc_tp1_r1
    mov     r9, [rel g_dev + G_STRIDE + G_CTRL_VA]
    ; GPU 1 local rows
    lea     rdi, [r9 + CTRL_DF2_SUPP_ROWS_OFF]
    lea     rsi, [rel g_supp_row_r1]
    mov     ecx, DF2_SUPP_CAP
    rep     movsd
    ; GPU 1 canonical vocab IDs
    lea     rdi, [r9 + CTRL_DF2_SUPP_IDS_OFF]
    lea     rsi, [rel g_supp_vocab_ids]
    mov     ecx, DF2_SUPP_CAP
    rep     movsd
    jmp     .dsc_done
.dsc_tp1_r1:
    ; TP=1 half 1 local rows inside GPU 0 G_CTRL_VA + CTRL_DF2_SUPP_ROWS_TP1_OFF
    lea     rdi, [r8 + CTRL_DF2_SUPP_ROWS_TP1_OFF]
    lea     rsi, [rel g_supp_row_r1]
    mov     ecx, DF2_SUPP_CAP
    rep     movsd
.dsc_done:
    sfence
    pop     rcx
    pop     rdi
    pop     rsi
.dsc_ret:
    ret

%endif
