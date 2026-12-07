; SPDX-License-Identifier: MIT
; ============================================================================
; ev_tau_runtime.inc - Context-Aware Lossless EV-tau Dynamic Draft Length
;                      Selector for Q8_0_64 IDP4A DFlash2 Speculative Decode
;
; Zero libc. Zero libm. Zero malloc. Zero extra GPU VRAM. Zero new SASS.
; System V AMD64 ABI (16-byte stack alignment preserved before every call).
;
; Rationale:
;   Under --kv-q8 (k_flash_decode_q8_0_64_idp4a_sm70), the 12 warps iterate
;   over k_cnt = ceil(B / 2) sequential token passes, creating a sharp
;   even->odd verify latency staircase at long context (~+1.5 ms per jump
;   at 10.6K tokens, 0.750 ms/row avg; vs flat 0.179 ms/row on --kv-fp16q).
;   Therefore EV-tau activates ONLY on Q8_0_64 IDP4A KV and evaluates even
;   candidate widths B in {2, 4, 6, 8} (plus odd max_b only on tail steps).
;
; Mathematical losslessness (exact Leviathan/Chen sampling at T > 0):
;   Inspecting the sampled draw x_j to decide whether k* >= j biases verified
;   tokens toward mode draws when stopping emits a target bonus token y_j ~ p_j.
;   Instead, EV-tau computes the zero-parameter distribution-only expectation:
;     u_j[m] = exp(z_j[m] - max z_j) / sum_r exp(z_j[r] - max z_j)  (T = 1.0)
;     p_j    = sum_{m=0..15} q_j[m] * u_j[m]                        (T > 0, no pres. pen.)
;     p_j    = max_m u_j[m] = 1 / sum_r exp(z_j[r] - max z_j)       (T = 0 or pres. pen. != 0)
;   Because (z_j, q_j) are strictly independent of the sampled draws x_0..x_6
;   (falling back to u_top1 when presence_penalty != 0 so tentative bitset
;   marking never couples B* to draws), the chosen width B* is strictly
;   independent of x_0..x_{B*-2}, preserving exact target token distribution.
;
; Steady-state Dual-V100 --kv-q8 verify latency fit (single-pass T14-Bc32
; HMMA.884, 0xFB00 SMEM, regs=96, static split_k=40, uniform 0x11 carveout;
; OLS-refit across 32 points B=1..8 x L=160..65,000, MAE=0.066 ms):
;   Single-pass Br=48 eliminates the ceil(B/2) staircase (c_kcnt0=c_kcnt_lk=0).
;   t_ver(B, L) = 12.97 + 0.046 * L_K + 0.162 * (B - 1)
;                 + (0.113 if B >= 2 else 0)
;                 + (0.0 + 0.0 * L_K) * (ceil(B / 2) - 1)
;   t_draft(L)  = 1.69 (L < 1024) else 1.93 (+0.35 when --df2-retrieve active)
;   t_post      = 0.28 (flags & EV_TAU_FLAG_SAMPLING) else 0.0
;   t_switch    = 0.020 (1 <= prev_b <= 8 and B != prev_b) else 0.0
;
; Phase 1 (T > 0): 0 B extra DMA (reuses CTRL_DF2_T16_VAL_OFF + g_df2_draft_probs).
; Phase 2 (T = 0): gated to pos >= 2048; single 448 B D2H DMA of DF2_LOGITS_OFF,
;                  unscaled u_top1 (scale = 1.0), bit-exact greedy parity.
; ============================================================================
%ifndef EV_TAU_RUNTIME_INC
%define EV_TAU_RUNTIME_INC

bits 64
default rel

%define EV_TAU_TOP_K            16
%define EV_TAU_MAX_B            8
%define EV_TAU_T16_STRIDE       64          ; 16 * sizeof(float)
%define EV_TAU_DPROB_STRIDE     80          ; 20 * sizeof(float)
%define EV_TAU_DRAFT_SHORT_LIM  1024
%define EV_TAU_T0_MIN_POS       2048
%define EV_TAU_FAR_KV_MIN_POS   2048        ; --df2-retrieve activates for pos > 2048
%define EV_TAU_MODE_DFLASH2     2
%define EV_TAU_FLAG_SAMPLING    1           ; bit 0: stochastic T>0 / reject overhead (+0.28 ms)
%define EV_TAU_FLAG_FAR_KV      2           ; bit 1: --df2-retrieve Far-KV draft cost (+0.35 ms)

global g_ev_tau_enabled
global g_ev_tau_steps
global g_ev_tau_b_sum
global g_ev_tau_hist

global ev_tau_reset_stats
global ev_tau_record_b
global ev_tau_gate_check
global ev_tau_step_cost_ms
global ev_tau_slot_prob_f64
global ev_tau_select_b
global ev_tau_decide_from_logits

section .rodata
align 8
_ev_d_zero:         dq 0.0
_ev_d_one:          dq 1.0
_ev_d_neg_one:      dq -1.0
_ev_d_1em3:         dq 0.001
_ev_d_c0:           dq 12.97
_ev_d_c_lk:         dq 0.046
_ev_d_c_row:        dq 0.162
_ev_d_c_b2:         dq 0.113
_ev_d_c_kcnt0:      dq 0.0
_ev_d_c_kcnt_lk:    dq 0.0
_ev_d_drf_short:    dq 1.69
_ev_d_drf_long:     dq 1.93
_ev_d_drf_farkv:    dq 0.35
_ev_d_post:         dq 0.28
_ev_d_switch:       dq 0.020

section .data
align 4
g_ev_tau_enabled:   dd 1                    ; ON by default for --kv-q8 (--no-ev-tau disables)

section .bss
alignb 8
g_ev_tau_steps:     resq 1
g_ev_tau_b_sum:     resq 1
g_ev_tau_hist:      resq 4                  ; buckets: [B<=2, B=3..4, B=5..6, B=7..8]

section .text

; ----------------------------------------------------------------------------
; void ev_tau_reset_stats(void)
; ----------------------------------------------------------------------------
ev_tau_reset_stats:
    xor     eax, eax
    mov     [rel g_ev_tau_steps], rax
    mov     [rel g_ev_tau_b_sum], rax
    lea     rdx, [rel g_ev_tau_hist]
    mov     [rdx + 0], rax
    mov     [rdx + 8], rax
    mov     [rdx + 16], rax
    mov     [rdx + 24], rax
    ret

; ----------------------------------------------------------------------------
; void ev_tau_record_b(edi = u32 B)
; ----------------------------------------------------------------------------
ev_tau_record_b:
    mov     eax, edi
    test    eax, eax
    jnz     .rb_nz
    mov     eax, 1
.rb_nz:
    cmp     eax, EV_TAU_MAX_B
    jbe     .rb_ok
    mov     eax, EV_TAU_MAX_B
.rb_ok:
    inc     qword [rel g_ev_tau_steps]
    mov     edx, eax                        ; zero-extended to rdx
    add     [rel g_ev_tau_b_sum], rdx
    lea     ecx, [eax - 1]
    shr     ecx, 1                          ; (B - 1) >> 1 in 0..3
    lea     rdx, [rel g_ev_tau_hist]
    inc     qword [rdx + rcx*8]
    ret

; ----------------------------------------------------------------------------
; u32 ev_tau_gate_check(edi = u32 ev_enabled,
;                       esi = u32 kv_is_q8_idp4a,
;                       edx = u32 df2_mode,
;                       ecx = u32 sampling_active,
;                       r8d = u32 pos,
;                       r9d = u32 max_b) -> eax (1=apply, 0=bypass)
; ----------------------------------------------------------------------------
ev_tau_gate_check:
    xor     eax, eax
    test    edi, edi
    jz      .gc_ret
    test    esi, esi
    jz      .gc_ret
    cmp     edx, EV_TAU_MODE_DFLASH2
    jne     .gc_ret
    cmp     r9d, 2
    jle     .gc_ret
    test    ecx, ecx
    jnz     .gc_ok
    cmp     r8d, EV_TAU_T0_MIN_POS
    jb      .gc_ret
.gc_ok:
    mov     eax, 1
.gc_ret:
    ret

; ----------------------------------------------------------------------------
; double ev_tau_step_cost_ms(edi = u32 B,
;                            esi = u32 pos,
;                            edx = u32 cost_flags,   ; bit0=sampling, bit1=far_kv
;                            ecx = u32 prev_b) -> xmm0 (ms)
; ----------------------------------------------------------------------------
ev_tau_step_cost_ms:
    mov     eax, edi
    cmp     eax, 1
    jge     .sc_lo_ok
    mov     eax, 1
.sc_lo_ok:
    cmp     eax, EV_TAU_MAX_B
    jle     .sc_hi_ok
    mov     eax, EV_TAU_MAX_B
.sc_hi_ok:
    mov     esi, esi                        ; zero-extend unsigned u32 pos -> i64 rsi
    cvtsi2sd xmm1, rsi
    mulsd   xmm1, [rel _ev_d_1em3]          ; xmm1 = L_K = pos / 1000.0

    movsd   xmm0, [rel _ev_d_c0]            ; 13.00
    movsd   xmm2, xmm1
    mulsd   xmm2, [rel _ev_d_c_lk]          ; 0.145 * L_K
    addsd   xmm0, xmm2

    lea     r8d, [eax - 1]                  ; B - 1 in 0..7
    cvtsi2sd xmm2, r8d
    mulsd   xmm2, [rel _ev_d_c_row]         ; 0.135 * (B - 1)
    addsd   xmm0, xmm2

    cmp     eax, 2
    jl      .sc_no_b2
    addsd   xmm0, [rel _ev_d_c_b2]          ; +0.125 for B >= 2
.sc_no_b2:
    shr     r8d, 1                          ; k_cnt - 1 = (B - 1) >> 1 in 0..3
    cvtsi2sd xmm2, r8d
    movsd   xmm3, xmm1
    mulsd   xmm3, [rel _ev_d_c_kcnt_lk]     ; 0.118 * L_K
    addsd   xmm3, [rel _ev_d_c_kcnt0]       ; + 0.140
    mulsd   xmm2, xmm3
    addsd   xmm0, xmm2

    cmp     esi, EV_TAU_DRAFT_SHORT_LIM
    jae     .sc_drf_long
    addsd   xmm0, [rel _ev_d_drf_short]     ; 1.69 ms (pos < 1024)
    jmp     .sc_drf_done
.sc_drf_long:
    addsd   xmm0, [rel _ev_d_drf_long]      ; 1.93 ms (pos >= 1024)
.sc_drf_done:
    test    edx, EV_TAU_FLAG_SAMPLING
    jz      .sc_no_post
    addsd   xmm0, [rel _ev_d_post]          ; +0.28 ms target merge/reject overhead
.sc_no_post:
    test    edx, EV_TAU_FLAG_FAR_KV
    jz      .sc_no_farkv
    addsd   xmm0, [rel _ev_d_drf_farkv]     ; +0.35 ms --df2-retrieve Far-KV draft cost
.sc_no_farkv:
    cmp     ecx, 1
    jl      .sc_ret
    cmp     ecx, EV_TAU_MAX_B
    jg      .sc_ret
    cmp     eax, ecx
    je      .sc_ret
    addsd   xmm0, [rel _ev_d_switch]        ; +0.020 ms BAR1 QMD patch hysteresis
.sc_ret:
    ret

; ----------------------------------------------------------------------------
; double ev_tau_slot_prob_f64(rdi = const float *logits16,
;                             rsi = const float *draft_probs_opt) -> xmm0 in [0, 1]
;
; Computes untempered (T=1.0) Top-16 softmax u_m, then:
;   - draft_probs_opt == NULL -> u_top1 = max_m u_m
;   - draft_probs_opt != NULL -> sum_{m=0..15} max(0, q_m) * u_m (fallback u_top1 if sum q == 0)
; Handles NaN, +inf, -inf, subnormals, and all-invalid logits safely (fallback 1.0).
; Requires pr7_exp_f64 from sampler_x86.inc in the same translation unit.
; ----------------------------------------------------------------------------
ev_tau_slot_prob_f64:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    ; Frame = 144 B (5*8 + 8 + 144 = 192 = 16 * 12 -> 16B aligned before call!)
    ;   [rsp+0..127]  double w[16]
    ;   [rsp+128]     double z_max
    ;   [rsp+136]     double z_sum
    sub     rsp, 144

    test    rdi, rdi
    jz      .sp_fallback_one
    mov     r12, rdi                        ; logits16
    mov     r13, rsi                        ; draft_probs_opt (may be NULL)

    ; Pass 1: find finite max logit and count +inf entries via raw IEEE-754 bits
    xor     ebx, ebx                        ; m = 0..15
    xor     ebp, ebp                        ; has_finite = 0
    xor     r14d, r14d                      ; n_pos_inf = 0
.sp_p1:
    mov     eax, [r12 + rbx*4]
    mov     ecx, eax
    and     ecx, 0x7FFFFFFF
    cmp     ecx, 0x7F800000
    ja      .sp_p1_nxt                      ; NaN -> skip
    je      .sp_p1_inf                      ; +/-inf
    movd    xmm0, eax
    cvtss2sd xmm0, xmm0
    test    ebp, ebp
    jnz     .sp_p1_cmp
    movsd   [rsp + 128], xmm0
    mov     ebp, 1
    jmp     .sp_p1_nxt
.sp_p1_cmp:
    ucomisd xmm0, [rsp + 128]
    jbe     .sp_p1_nxt
    movsd   [rsp + 128], xmm0
    jmp     .sp_p1_nxt
.sp_p1_inf:
    test    eax, eax
    js      .sp_p1_nxt                      ; -inf -> skip
    inc     r14d                            ; +inf
.sp_p1_nxt:
    inc     ebx
    cmp     ebx, EV_TAU_TOP_K
    jl      .sp_p1

    ; Handle +inf slots (uniform mass across +inf candidates, 0 elsewhere)
    test    r14d, r14d
    jz      .sp_chk_finite
    movsd   xmm1, [rel _ev_d_one]
    xor     ebx, ebx
.sp_inf_w:
    cmp     dword [r12 + rbx*4], 0x7F800000
    jne     .sp_inf_z
    movsd   [rsp + rbx*8], xmm1
    jmp     .sp_inf_n
.sp_inf_z:
    mov     qword [rsp + rbx*8], 0
.sp_inf_n:
    inc     ebx
    cmp     ebx, EV_TAU_TOP_K
    jl      .sp_inf_w
    cvtsi2sd xmm0, r14d
    movsd   [rsp + 136], xmm0
    jmp     .sp_p3

.sp_chk_finite:
    test    ebp, ebp
    jz      .sp_fallback_one                ; all 16 entries NaN or -inf

    ; Pass 2: w[m] = exp(z[m] - z_max), z_sum = sum_m w[m]
    mov     qword [rsp + 136], 0            ; z_sum = 0.0
    xor     ebx, ebx
.sp_p2:
    mov     eax, [r12 + rbx*4]
    mov     ecx, eax
    and     ecx, 0x7FFFFFFF
    cmp     ecx, 0x7F800000
    jae     .sp_p2_zero                     ; NaN or -inf -> 0.0
    movd    xmm0, eax
    cvtss2sd xmm0, xmm0
    subsd   xmm0, [rsp + 128]
    call    pr7_exp_f64
    movsd   [rsp + rbx*8], xmm0
    addsd   xmm0, [rsp + 136]
    movsd   [rsp + 136], xmm0
    jmp     .sp_p2_nxt
.sp_p2_zero:
    mov     qword [rsp + rbx*8], 0
.sp_p2_nxt:
    inc     ebx
    cmp     ebx, EV_TAU_TOP_K
    jl      .sp_p2

    movsd   xmm1, [rsp + 136]
    ucomisd xmm1, [rel _ev_d_zero]
    jp      .sp_fallback_one
    jbe     .sp_fallback_one

    ; Pass 3: expected prob sum_m q[m]*u[m] (or u_top1 = 1/z_sum if q == NULL)
.sp_p3:
    test    r13, r13
    jz      .sp_utop1
    xorpd   xmm2, xmm2                      ; dot = sum q_m * w_m
    xorpd   xmm3, xmm3                      ; q_sum = sum q_m
    xor     ebx, ebx
.sp_p3_lp:
    mov     eax, [r13 + rbx*4]
    test    eax, eax
    js      .sp_p3_nxt                      ; negative or -0.0 -> skip
    cmp     eax, 0x7F800000
    jae     .sp_p3_nxt                      ; +inf or NaN -> skip
    movd    xmm0, eax
    cvtss2sd xmm0, xmm0
    addsd   xmm3, xmm0
    mulsd   xmm0, [rsp + rbx*8]
    addsd   xmm2, xmm0
.sp_p3_nxt:
    inc     ebx
    cmp     ebx, EV_TAU_TOP_K
    jl      .sp_p3_lp

    ucomisd xmm3, [rel _ev_d_zero]
    jp      .sp_utop1
    jbe     .sp_utop1
    movsd   xmm0, xmm2
    divsd   xmm0, [rsp + 136]
    jmp     .sp_clamp

.sp_utop1:
    movsd   xmm0, [rel _ev_d_one]
    divsd   xmm0, [rsp + 136]

.sp_clamp:
    ucomisd xmm0, xmm0
    jp      .sp_fallback_one
    maxsd   xmm0, [rel _ev_d_zero]
    minsd   xmm0, [rel _ev_d_one]
    jmp     .sp_ret

.sp_fallback_one:
    movsd   xmm0, [rel _ev_d_one]
.sp_ret:
    add     rsp, 144
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u32 ev_tau_select_b(rdi = const double *probs,
;                     esi = u32 max_b,
;                     edx = u32 pos,
;                     ecx = u32 sampling_active,
;                     r8d = u32 prev_b) -> eax = B* in [1, max_b]
;
; Selects B in {2, 4, 6, 8} <= max_b (plus odd max_b on tail steps) maximizing
;   E[tok(B - 1)] / ev_tau_step_cost_ms(B, pos, sampling_active, prev_b)
; Ties prefer the larger B (conservative). NaN probs default to 1.0.
; ----------------------------------------------------------------------------
ev_tau_select_b:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame = 104 B (6*8 + 8 + 104 = 160 = 16 * 10 -> 16B aligned before call!)
    ;   [rsp+0..63]   double etok[8]
    ;   [rsp+64]      double best_rate
    ;   [rsp+72..91]  u32 cand[5]
    ;   [rsp+92]      u32 best_b
    sub     rsp, 104

    cmp     esi, 1
    jge     .sb_lo_ok
    mov     eax, 1
    jmp     .sb_ret
.sb_lo_ok:
    cmp     esi, EV_TAU_MAX_B
    jle     .sb_hi_ok
    mov     esi, EV_TAU_MAX_B
.sb_hi_ok:
    cmp     esi, 2
    jle     .sb_pass
    test    rdi, rdi
    jz      .sb_pass

    mov     r12d, esi                       ; max_b in 3..8
    mov     r13d, edx                       ; pos
    mov     r14d, ecx                       ; sampling_active
    mov     r15d, r8d                       ; prev_b

    ; Build etok[k] = 1 + sum_{i=1..k} prod_{j=0..i-1} p_j
    movsd   xmm0, [rel _ev_d_one]           ; tot = 1.0
    movsd   xmm1, xmm0                      ; surv = 1.0
    movsd   [rsp + 0], xmm0
    xor     ebx, ebx
    lea     ebp, [r12d - 1]                 ; k_max in 2..7
.sb_et_lp:
    movsd   xmm2, [rdi + rbx*8]
    ucomisd xmm2, xmm2
    jp      .sb_p_one
    maxsd   xmm2, [rel _ev_d_zero]
    minsd   xmm2, [rel _ev_d_one]
    jmp     .sb_p_ok
.sb_p_one:
    movsd   xmm2, [rel _ev_d_one]
.sb_p_ok:
    mulsd   xmm1, xmm2
    addsd   xmm0, xmm1
    movsd   [rsp + rbx*8 + 8], xmm0
    inc     ebx
    cmp     ebx, ebp
    jl      .sb_et_lp

    ; Populate ascending candidates: even B in {2,4,6,8} <= max_b, plus odd max_b
    xor     ebp, ebp                        ; n_cand = 0
    mov     ebx, 2
.sb_c_lp:
    cmp     ebx, r12d
    jg      .sb_c_odd
    mov     [rsp + 72 + rbp*4], ebx
    inc     ebp
    add     ebx, 2
    jmp     .sb_c_lp
.sb_c_odd:
    test    r12d, 1
    jz      .sb_eval_init
    mov     [rsp + 72 + rbp*4], r12d
    inc     ebp

.sb_eval_init:
    movsd   xmm0, [rel _ev_d_neg_one]
    movsd   [rsp + 64], xmm0
    mov     [rsp + 92], r12d
    xor     ebx, ebx
.sb_eval_lp:
    mov     edi, [rsp + 72 + rbx*4]
    mov     esi, r13d
    mov     edx, r14d
    mov     ecx, r15d
    call    ev_tau_step_cost_ms             ; xmm0 = W(b) > 0
    mov     eax, [rsp + 72 + rbx*4]
    dec     eax                             ; k = b - 1 (zero-extended)
    movsd   xmm1, [rsp + rax*8]             ; etok[k]
    divsd   xmm1, xmm0                      ; rate
    ucomisd xmm1, [rsp + 64]
    jp      .sb_eval_nxt
    jb      .sb_eval_nxt                    ; ties pick larger b
    movsd   [rsp + 64], xmm1
    inc     eax
    mov     [rsp + 92], eax
.sb_eval_nxt:
    inc     ebx
    cmp     ebx, ebp
    jl      .sb_eval_lp

    mov     eax, [rsp + 92]
    jmp     .sb_ret

.sb_pass:
    mov     eax, esi
.sb_ret:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; u32 ev_tau_decide_from_logits(rdi = const float *t16_logits,     stride 64B (16 f32)
;                               rsi = const float *draft_probs_20, stride 80B (20 f32) or NULL
;                               edx = u32 max_b,
;                               ecx = u32 pos,
;                               r8d = u32 sampling_active,
;                               r9d = u32 prev_b) -> eax = B* in [1, max_b]
; ----------------------------------------------------------------------------
ev_tau_decide_from_logits:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame = 88 B (6*8 + 8 + 88 = 144 = 16 * 9 -> 16B aligned before call!)
    ;   [rsp+0..63]   double probs[8]
    ;   [rsp+64]      u32 max_b
    ;   [rsp+68]      u32 pos
    ;   [rsp+72]      u32 sampling_active
    ;   [rsp+76]      u32 prev_b
    sub     rsp, 88

    cmp     edx, 1
    jge     .dl_lo_ok
    mov     eax, 1
    jmp     .dl_ret
.dl_lo_ok:
    cmp     edx, EV_TAU_MAX_B
    jle     .dl_hi_ok
    mov     edx, EV_TAU_MAX_B
.dl_hi_ok:
    cmp     edx, 2
    jle     .dl_pass
    test    rdi, rdi
    jz      .dl_pass

    mov     r12, rdi
    mov     r13, rsi
    mov     [rsp + 64], edx
    mov     [rsp + 68], ecx
    mov     [rsp + 72], r8d
    mov     [rsp + 76], r9d

    lea     r14d, [edx - 1]                 ; k_max in 2..7
    xor     ebx, ebx
.dl_lp:
    mov     eax, ebx
    shl     eax, 6                          ; j * EV_TAU_T16_STRIDE (64 B)
    lea     rdi, [r12 + rax]
    xor     esi, esi
    test    r13, r13
    jz      .dl_call
    mov     eax, ebx
    imul    eax, EV_TAU_DPROB_STRIDE        ; j * 80 B
    lea     rsi, [r13 + rax]
.dl_call:
    call    ev_tau_slot_prob_f64
    movsd   [rsp + rbx*8], xmm0
    inc     ebx
    cmp     ebx, r14d
    jl      .dl_lp

    mov     rdi, rsp
    mov     esi, [rsp + 64]
    mov     edx, [rsp + 68]
    mov     ecx, [rsp + 72]
    mov     r8d, [rsp + 76]
    call    ev_tau_select_b
    jmp     .dl_ret

.dl_pass:
    mov     eax, edx
.dl_ret:
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; EV_TAU_RUNTIME_INC
