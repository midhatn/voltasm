; SPDX-License-Identifier: MIT
; ============================================================================
; sampler_x86.inc - Pure Zero-Libc x86-64 NASM T>0 Sampler & Lossless
;                   Probabilistic DFlash2 Rejection Sampling (PR #7)
;
; Zero libc. Zero libm. Zero malloc. System V AMD64 ABI (16B stack-aligned).
;
; Capabilities:
;   1. Deterministic SplitMix64-seeded xorshift128+ PRNG (pr7_rng_seed,
;      pr7_rng_next_u64, pr7_rng_next_f64).
;   2. Compact 31 KiB 248,320-token presence bitset (pr7_presence_reset,
;      pr7_presence_mark, pr7_presence_has) for O(1) presence_penalty.
;   3. Pure x87 extended-precision exp(x) (pr7_exp_f64, <1e-15 rel err, 0 libm).
;   4. Top-20 Sampler (pr7_sample_top20):
;      - Bit-exact greedy fast-path when temperature <= 0.0f (0% regression!).
;      - Exact presence_penalty, top_k, temperature scaling, top_p nucleus
;        filtering with renormalization, lowest-ID tie-breaking, NaN guard.
;   5. Lossless Leviathan/Chen Probabilistic DFlash2 Rejection Sampler
;      (pr7_df2_reject_sample):
;      - Accept draft x_j if u < min(1, p_target(x_j) / q_draft(x_j)).
;      - On first rejection: resample from exact residual (p_target - q_draft)_+.
;      - On all-accept: sample bonus token from p_target[B-1].
;      - Bit-exact greedy fast-path when greedy_flag != 0.
; ============================================================================
%ifndef SAMPLER_X86_INC
%define SAMPLER_X86_INC

bits 64
default rel

%define PR7_VOCAB_MAX           248320
%define PR7_PRES_WORDS          3880        ; 3880 * 64 = 248,320 bits (31,040 B)
%define PR7_TOP_K_MAX           20

; --- Pr7RngState Struct (16 bytes) ---
%define RNG_S0                  0           ; u64
%define RNG_S1                  8           ; u64
%define RNG_SIZE                16

; --- Pr7SamplerCfg Struct (32 bytes) ---
%define SCFG_TEMPERATURE        0           ; f32 (<= 0.0f -> greedy fast-path)
%define SCFG_TOP_P              4           ; f32 (<= 0 or >= 1 -> 1.0)
%define SCFG_TOP_K              8           ; i32 (<= 0 -> full n)
%define SCFG_PRESENCE_PENALTY   12          ; f32 (0.0f -> off)
%define SCFG_SEED               16          ; u64
%define SCFG_FLAGS              24          ; u32
%define SCFG_PAD                28          ; u32
%define SCFG_SIZE               32

; --- Pr7Df2RejectArgs Struct (80 bytes) ---
%define DF2R_VERIFY_IDS         0           ; const u32[B] ([0]=anchor, [1..B-1]=drafts)
%define DF2R_DRAFT_PROBS        8           ; const f32[(B-1)*K]
%define DF2R_DRAFT_IDS          16          ; const u32[(B-1)*K]
%define DF2R_TARGET_PROBS       24          ; const f32[B*K]
%define DF2R_TARGET_IDS         32          ; const u32[B*K]
%define DF2R_RNG                40          ; Pr7RngState*
%define DF2R_OUT_COMMITTED      48          ; u32[B]
%define DF2R_B                  56          ; u32 (1..8)
%define DF2R_K                  60          ; u32 (1..20)
%define DF2R_GREEDY_FLAG        64          ; u32 (1=greedy, 0=probabilistic)
%define DF2R_PAD                68          ; u32
%define DF2R_RESERVED           72          ; u64
%define DF2R_SIZE               80

%define PR7_SM64_GOLD           0x9e3779b97f4a7c15
%define PR7_SM64_M1             0xbf58476d1ce4e5b9
%define PR7_SM64_M2             0x94d049bb133111eb

global pr7_rng_seed
global pr7_rng_next_u64
global pr7_rng_next_f64
global pr7_presence_reset
global pr7_presence_mark
global pr7_presence_has
global pr7_exp_f64
global pr7_sample_top20
global pr7_df2_reject_sample

section .rodata
align 8
_pr7_inv_2p53:      dq 0x3ca0000000000000   ; 2^-53
_pr7_d_zero:        dq 0.0
_pr7_d_one:         dq 1.0
_pr7_d_eps:         dq 1.0e-12
_pr7_d_exp_lo:      dq -708.0
_pr7_d_exp_hi:      dq 709.0
_pr7_d_pos_inf:     dq 0x7ff0000000000000
_pr7_d_neg_inf:     dq 0xfff0000000000000
_pr7_f_zero:        dd 0.0
_pr7_f_one:         dd 1.0

section .text

; ----------------------------------------------------------------------------
; Internal: SplitMix64 step on rax -> rax (clobbers rdx)
; ----------------------------------------------------------------------------
_pr7_splitmix64:
    mov     rdx, PR7_SM64_GOLD
    add     rax, rdx
    mov     rcx, rax                        ; updated state in rcx
    mov     rdx, rax
    shr     rdx, 30
    xor     rax, rdx
    mov     rdx, PR7_SM64_M1
    imul    rax, rdx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     rdx, PR7_SM64_M2
    imul    rax, rdx
    mov     rdx, rax
    shr     rdx, 31
    xor     rax, rdx
    ret

; ----------------------------------------------------------------------------
; void pr7_rng_seed(rdi = Pr7RngState *st, rsi = u64 seed)
; ----------------------------------------------------------------------------
pr7_rng_seed:
    test    rdi, rdi
    jz      .rs_ret
    mov     rax, rsi
    call    _pr7_splitmix64
    mov     [rdi + RNG_S0], rax
    mov     rax, rcx
    call    _pr7_splitmix64
    mov     [rdi + RNG_S1], rax
    mov     rdx, [rdi + RNG_S0]
    or      rdx, rax
    jnz     .rs_ret
    mov     rax, PR7_SM64_GOLD
    mov     [rdi + RNG_S0], rax
.rs_ret:
    ret

; ----------------------------------------------------------------------------
; u64 pr7_rng_next_u64(rdi = Pr7RngState *st) -> rax
;   Vigna xorshift128+
; ----------------------------------------------------------------------------
pr7_rng_next_u64:
    test    rdi, rdi
    jz      .rnu_null
    mov     rax, [rdi + RNG_S0]             ; s1 = st->s0
    mov     rdx, [rdi + RNG_S1]             ; s0 = st->s1
    mov     [rdi + RNG_S0], rdx             ; st->s0 = s0
    mov     rcx, rax
    shl     rcx, 23
    xor     rax, rcx                        ; s1 ^= s1 << 23
    mov     rcx, rax
    shr     rcx, 17
    xor     rax, rcx                        ; s1 ^= s1 >> 17
    xor     rax, rdx                        ; s1 ^= s0
    mov     rcx, rdx
    shr     rcx, 26
    xor     rax, rcx                        ; s1 ^= s0 >> 26
    mov     [rdi + RNG_S1], rax             ; st->s1 = s1
    add     rax, rdx                        ; return s1 + s0
    ret
.rnu_null:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; double pr7_rng_next_f64(rdi = Pr7RngState *st) -> xmm0 in [0.0, 1.0)
; ----------------------------------------------------------------------------
pr7_rng_next_f64:
    test    rdi, rdi
    jz      .rnf_null
    call    pr7_rng_next_u64
    shr     rax, 11                         ; 53-bit unsigned integer
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rel _pr7_inv_2p53]
    ret
.rnf_null:
    xorpd   xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; Presence Bitset (248,320 tokens = 31,040 bytes)
; ----------------------------------------------------------------------------
pr7_presence_reset:
    test    rdi, rdi
    jz      .pr_ret
    cld
    xor     eax, eax
    mov     ecx, PR7_PRES_WORDS
    rep     stosq
.pr_ret:
    ret

pr7_presence_mark:
    test    rdi, rdi
    jz      .pm_ret
    cmp     esi, PR7_VOCAB_MAX
    jae     .pm_ret
    mov     eax, esi
    shr     eax, 6
    and     esi, 63
    bts     qword [rdi + rax*8], rsi
.pm_ret:
    ret

pr7_presence_has:
    xor     eax, eax
    test    rdi, rdi
    jz      .ph_ret
    cmp     esi, PR7_VOCAB_MAX
    jae     .ph_ret
    mov     ecx, esi
    shr     ecx, 6
    and     esi, 63
    bt      qword [rdi + rcx*8], rsi
    setc    al
.ph_ret:
    ret

; ----------------------------------------------------------------------------
; double pr7_exp_f64(xmm0 = double x) -> xmm0 = exp(x)
;   Pure zero-libc x87 extended-precision exp(x) with NaN / underflow / overflow guards.
; ----------------------------------------------------------------------------
pr7_exp_f64:
    ucomisd xmm0, xmm0
    jp      .exp_zero                       ; NaN -> 0.0
    ucomisd xmm0, [rel _pr7_d_exp_lo]
    jbe     .exp_zero
    ucomisd xmm0, [rel _pr7_d_exp_hi]
    jae     .exp_inf

    sub     rsp, 16
    movsd   [rsp], xmm0
    fld     qword [rsp]                     ; st0 = x
    fldl2e                                  ; st0 = log2(e), st1 = x
    fmulp   st1, st0                        ; st0 = y = x * log2(e)
    fld     st0                             ; st0 = y, st1 = y
    frndint                                 ; st0 = n, st1 = y
    fsub    st1, st0                        ; st1 = f = y - n in [-1, 1], st0 = n
    fxch    st1                             ; st0 = f, st1 = n
    f2xm1                                   ; st0 = 2^f - 1, st1 = n
    fld1                                    ; st0 = 1, st1 = 2^f - 1, st2 = n
    faddp   st1, st0                        ; st0 = 2^f, st1 = n
    fscale                                  ; st0 = 2^f * 2^n = e^x, st1 = n
    fstp    st1                             ; st0 = e^x (cleanly pops n!)
    fstp    qword [rsp]
    movsd   xmm0, [rsp]
    add     rsp, 16
    ret
.exp_zero:
    xorpd   xmm0, xmm0
    ret
.exp_inf:
    movsd   xmm0, [rel _pr7_d_pos_inf]
    ret

; ----------------------------------------------------------------------------
; i32 pr7_sample_top20(rdi = const float *logits,
;                      rsi = const u32 *ids,
;                      edx = int n,
;                      rcx = const Pr7SamplerCfg *cfg,
;                      r8  = Pr7RngState *rng,
;                      r9  = const Pr7PresenceSet *pres,
;                      [rsp+8] = float *out_probs) -> eax = sampled token_id (or -1)
; ----------------------------------------------------------------------------
pr7_sample_top20:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame = 552 B (552 + 48 + 8 = 608 = 16 * 38 -> 16B aligned!):
    ;   [rsp+0..159]   double s_logit[20]
    ;   [rsp+160..239] u32    s_id[20]
    ;   [rsp+240..319] u32    s_orig[20]
    ;   [rsp+320..479] double s_prob[20]
    ;   [rsp+480]      cfg
    ;   [rsp+488]      rng
    ;   [rsp+496]      pres
    ;   [rsp+504]      out_probs (loaded from [rsp+608]!)
    ;   [rsp+512]      n (clamped 1..20)
    ;   [rsp+516]      k_eff
    ;   [rsp+520]      m_kept
    ;   [rsp+528]      double temp_f64
    ;   [rsp+536]      double top_p_f64
    ;   [rsp+544]      double pen_f64
    sub     rsp, 552

    test    rdi, rdi
    jz      .st_err
    test    rsi, rsi
    jz      .st_err
    test    edx, edx
    jle     .st_err
    test    rcx, rcx
    jz      .st_err

    cmp     edx, PR7_TOP_K_MAX
    jle     .st_n_ok
    mov     edx, PR7_TOP_K_MAX
.st_n_ok:
    mov     r12, rdi                        ; logits
    mov     r13, rsi                        ; ids
    mov     [rsp + 512], edx                ; n
    mov     [rsp + 480], rcx                ; cfg
    mov     [rsp + 488], r8                 ; rng
    mov     [rsp + 496], r9                 ; pres
    mov     rax, [rsp + 608]                ; 7th arg out_probs
    mov     [rsp + 504], rax

    ; Unpack cfg floats as doubles
    cvtss2sd xmm0, [rcx + SCFG_TEMPERATURE]
    movsd   [rsp + 528], xmm0
    cvtss2sd xmm1, [rcx + SCFG_TOP_P]
    movsd   [rsp + 536], xmm1
    cvtss2sd xmm2, [rcx + SCFG_PRESENCE_PENALTY]
    movsd   [rsp + 544], xmm2

    ; Zero out_probs[0..n-1] if non-NULL
    mov     rdi, [rsp + 504]
    test    rdi, rdi
    jz      .st_load_init
    xor     ecx, ecx
    mov     edx, [rsp + 512]
    xor     eax, eax
.st_zp_lp:
    cmp     ecx, edx
    jge     .st_load_init
    mov     [rdi + rcx*4], eax
    inc     ecx
    jmp     .st_zp_lp

.st_load_init:
    ; Load (adj_logit, id, orig_idx) for i = 0..n-1, applying presence_penalty & NaN guard
    xor     r14d, r14d                      ; i = 0
    mov     r15d, [rsp + 512]               ; n
.st_load_lp:
    cmp     r14d, r15d
    jge     .st_sort
    movss   xmm0, [r12 + r14*4]
    cvtss2sd xmm0, xmm0
    ucomisd xmm0, xmm0
    jnp     .st_not_nan
    movsd   xmm0, [rel _pr7_d_neg_inf]
.st_not_nan:
    mov     ebx, [r13 + r14*4]              ; tok_id
    ; Optional presence_penalty
    movsd   xmm1, [rsp + 544]
    ucomisd xmm1, [rel _pr7_d_zero]
    jp      .st_no_pen
    je      .st_no_pen
    mov     rdi, [rsp + 496]
    test    rdi, rdi
    jz      .st_no_pen
    mov     esi, ebx
    sub     rsp, 16
    movsd   [rsp], xmm0
    call    pr7_presence_has
    movsd   xmm0, [rsp]
    add     rsp, 16
    test    eax, eax
    jz      .st_no_pen
    subsd   xmm0, [rsp + 544]
.st_no_pen:
    movsd   [rsp + r14*8], xmm0             ; s_logit[i]
    mov     [rsp + 160 + r14*4], ebx        ; s_id[i]
    mov     [rsp + 240 + r14*4], r14d       ; s_orig[i]
    inc     r14d
    jmp     .st_load_lp

.st_sort:
    ; Exact insertion sort descending by (s_logit, -s_id) for n <= 20
    mov     r14d, 1
.st_ins_outer:
    cmp     r14d, r15d
    jge     .st_chk_greedy
    movsd   xmm0, [rsp + r14*8]             ; key_logit
    mov     ebx,  [rsp + 160 + r14*4]       ; key_id
    mov     ebp,  [rsp + 240 + r14*4]       ; key_orig
    lea     ecx,  [r14d - 1]                ; j = i - 1
.st_ins_inner:
    test    ecx, ecx
    js      .st_ins_place
    movsd   xmm1, [rsp + rcx*8]             ; s_logit[j]
    ucomisd xmm0, xmm1
    ja      .st_ins_shift                   ; key_logit > s_logit[j] -> shift right
    jb      .st_ins_place
    ; Tie on logit: lower token_id comes FIRST!
    cmp     ebx, [rsp + 160 + rcx*4]
    jae     .st_ins_place
.st_ins_shift:
    lea     edx, [ecx + 1]
    movsd   [rsp + rdx*8], xmm1
    mov     eax, [rsp + 160 + rcx*4]
    mov     [rsp + 160 + rdx*4], eax
    mov     eax, [rsp + 240 + rcx*4]
    mov     [rsp + 240 + rdx*4], eax
    dec     ecx
    jmp     .st_ins_inner
.st_ins_place:
    lea     edx, [ecx + 1]
    movsd   [rsp + rdx*8], xmm0
    mov     [rsp + 160 + rdx*4], ebx
    mov     [rsp + 240 + rdx*4], ebp
    inc     r14d
    jmp     .st_ins_outer

.st_chk_greedy:
    ; Bit-exact greedy fast-path when temperature <= 0.0 (does NOT advance rng!)
    movsd   xmm0, [rsp + 528]
    ucomisd xmm0, [rel _pr7_d_zero]
    jp      .st_greedy
    jbe     .st_greedy

    ; --- T > 0 Path: apply top_k -> stable softmax -> top_p nucleus -> sample ---
    mov     rcx, [rsp + 480]
    mov     eax, [rcx + SCFG_TOP_K]
    test    eax, eax
    jle     .st_tk_all
    cmp     eax, r15d
    jl      .st_tk_set
.st_tk_all:
    mov     eax, r15d
.st_tk_set:
    mov     [rsp + 516], eax                ; k_eff (1..n)

    ; Compute exp((s_logit[i] - s_logit[0]) / temp) and sum_w
    movsd   xmm7, [rsp + 0]                 ; max_logit = s_logit[0]
    ucomisd xmm7, [rel _pr7_d_neg_inf]
    jp      .st_greedy
    je      .st_greedy                      ; all logits -Inf/NaN -> greedy fallback
    xorpd   xmm6, xmm6                      ; sum_w = 0.0
    xor     r14d, r14d
    mov     r15d, [rsp + 516]               ; k_eff
    ucomisd xmm7, [rel _pr7_d_pos_inf]
    je      .st_exp_pinf                    ; +Inf logits -> uniform over +Inf ties!
.st_exp_lp:
    cmp     r14d, r15d
    jge     .st_norm1
    movsd   xmm0, [rsp + r14*8]
    subsd   xmm0, xmm7
    divsd   xmm0, [rsp + 528]               ; / temp
    sub     rsp, 16
    movsd   [rsp + 0], xmm6
    movsd   [rsp + 8], xmm7
    call    pr7_exp_f64
    movsd   xmm6, [rsp + 0]
    movsd   xmm7, [rsp + 8]
    add     rsp, 16
    movsd   [rsp + 320 + r14*8], xmm0       ; s_prob[i]
    addsd   xmm6, xmm0
    inc     r14d
    jmp     .st_exp_lp
.st_exp_pinf:
    cmp     r14d, r15d
    jge     .st_norm1
    xorpd   xmm0, xmm0
    movsd   xmm1, [rsp + r14*8]
    ucomisd xmm1, [rel _pr7_d_pos_inf]
    jne     .st_ep_st
    movsd   xmm0, [rel _pr7_d_one]
.st_ep_st:
    movsd   [rsp + 320 + r14*8], xmm0
    addsd   xmm6, xmm0
    inc     r14d
    jmp     .st_exp_pinf

.st_norm1:
    ; Normalize s_prob[0..k_eff-1] by sum_w (fallback to greedy if sum_w <= 0)
    ucomisd xmm6, [rel _pr7_d_zero]
    jbe     .st_greedy
    xor     r14d, r14d
.st_n1_lp:
    cmp     r14d, r15d
    jge     .st_top_p
    movsd   xmm0, [rsp + 320 + r14*8]
    divsd   xmm0, xmm6
    movsd   [rsp + 320 + r14*8], xmm0
    inc     r14d
    jmp     .st_n1_lp

.st_top_p:
    ; Nucleus top_p truncation (if 0.0 < top_p < 1.0)
    mov     [rsp + 520], r15d               ; default m_kept = k_eff
    movsd   xmm1, [rsp + 536]               ; top_p
    ucomisd xmm1, [rel _pr7_d_zero]
    jbe     .st_emit_probs
    ucomisd xmm1, [rel _pr7_d_one]
    jae     .st_emit_probs

    xorpd   xmm2, xmm2                      ; cum_p = 0.0
    xor     r14d, r14d
.st_tp_lp:
    cmp     r14d, r15d
    jge     .st_tp_renorm
    addsd   xmm2, [rsp + 320 + r14*8]
    inc     r14d                            ; kept count = r14d (>= 1)
    ucomisd xmm2, xmm1
    jae     .st_tp_renorm
    jmp     .st_tp_lp

.st_tp_renorm:
    mov     [rsp + 520], r14d               ; m_kept
    ; Renormalize kept [0..m_kept-1] by cum_p (xmm2)
    xor     ecx, ecx
.st_tp_n:
    cmp     ecx, r14d
    jge     .st_emit_probs
    movsd   xmm0, [rsp + 320 + rcx*8]
    divsd   xmm0, xmm2
    movsd   [rsp + 320 + rcx*8], xmm0
    inc     ecx
    jmp     .st_tp_n

.st_emit_probs:
    ; Write normalized probabilities back to out_probs[orig_idx] if non-NULL
    mov     rdi, [rsp + 504]
    test    rdi, rdi
    jz      .st_draw
    xor     ecx, ecx
    mov     edx, [rsp + 520]                ; m_kept
.st_ep_lp:
    cmp     ecx, edx
    jge     .st_draw
    mov     eax, [rsp + 240 + rcx*4]        ; orig_idx
    cvtsd2ss xmm0, [rsp + 320 + rcx*8]
    movss   [rdi + rax*4], xmm0
    inc     ecx
    jmp     .st_ep_lp

.st_draw:
    ; If rng == NULL -> fall back to top-1 (safe deterministic behavior)
    mov     rdi, [rsp + 488]
    test    rdi, rdi
    jz      .st_ret_top0
    call    pr7_rng_next_f64                ; xmm0 = u in [0.0, 1.0)
    xorpd   xmm1, xmm1                      ; cdf = 0.0
    xor     ecx, ecx
    xor     esi, esi                        ; last_pos_idx = 0 (never pick 0-prob!)
    mov     edx, [rsp + 520]                ; m_kept (>= 1)
.st_dr_lp:
    cmp     ecx, edx
    jge     .st_dr_last
    movsd   xmm2, [rsp + 320 + rcx*8]
    ucomisd xmm2, [rel _pr7_d_zero]
    jp      .st_dr_nxt
    jbe     .st_dr_nxt
    mov     esi, ecx
    addsd   xmm1, xmm2
    ucomisd xmm0, xmm1
    jp      .st_dr_nxt
    jb      .st_dr_hit
.st_dr_nxt:
    inc     ecx
    jmp     .st_dr_lp
.st_dr_last:
    mov     ecx, esi
.st_dr_hit:
    mov     eax, [rsp + 160 + rcx*4]        ; s_id[chosen]
    jmp     .st_ret

.st_greedy:
    mov     rdi, [rsp + 504]
    test    rdi, rdi
    jz      .st_ret_top0
    mov     eax, [rsp + 240]                ; s_orig[0]
    movss   xmm0, [rel _pr7_f_one]
    movss   [rdi + rax*4], xmm0
.st_ret_top0:
    mov     eax, [rsp + 160]                ; s_id[0]
    jmp     .st_ret

.st_err:
    mov     eax, -1
.st_ret:
    add     rsp, 552
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: lookup probability of tok_id (edx) inside (probs=rdi, ids=rsi, K=ecx)
;   -> xmm0 = double prob (0.0 if absent)
; ----------------------------------------------------------------------------
_pr7_lookup_prob:
    xorpd   xmm0, xmm0
    test    rdi, rdi
    jz      .lp_ret
    test    rsi, rsi
    jz      .lp_ret
    xor     r8d, r8d
.lp_scan:
    cmp     r8d, ecx
    jge     .lp_ret
    cmp     [rsi + r8*4], edx
    je      .lp_hit
    inc     r8d
    jmp     .lp_scan
.lp_hit:
    cvtss2sd xmm0, [rdi + r8*4]
    ucomisd xmm0, [rel _pr7_d_zero]
    jp      .lp_zero
    ja      .lp_ret
.lp_zero:
    xorpd   xmm0, xmm0
.lp_ret:
    ret

; ----------------------------------------------------------------------------
; Internal helper: sample token from FP32 distribution (probs=rdi, ids=rsi, K=edx, rng=rcx)
;   -> eax = chosen token_id (falls back to argmax if rng == NULL)
; ----------------------------------------------------------------------------
_pr7_sample_from_f32_dist:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24                         ; 4 pushes(32)+8+24 = 64 -> 16B aligned!
    mov     r12, rdi                        ; probs
    mov     r13, rsi                        ; ids
    mov     r14d, edx                       ; K

    test    rcx, rcx
    jz      .sf_argmax
    ; Sum positive finite probabilities & track last_pos_idx so FP32 rounding
    ; can NEVER spill into a 0.0-probability excluded token!
    xorpd   xmm3, xmm3                      ; sum_p
    mov     esi, -1                         ; last_pos_idx
    xor     ebx, ebx
.sf_sum_lp:
    cmp     ebx, r14d
    jge     .sf_sum_dn
    cvtss2sd xmm2, [r12 + rbx*4]
    ucomisd xmm2, [rel _pr7_d_zero]
    jp      .sf_sum_nx
    jbe     .sf_sum_nx
    addsd   xmm3, xmm2
    mov     esi, ebx
.sf_sum_nx:
    inc     ebx
    jmp     .sf_sum_lp
.sf_sum_dn:
    test    esi, esi
    js      .sf_argmax
    movsd   [rsp + 0], xmm3                 ; save sum_p
    mov     [rsp + 8], esi                  ; save last_pos_idx
    mov     rdi, rcx
    call    pr7_rng_next_f64                ; xmm0 = u in [0, 1)
    mulsd   xmm0, [rsp + 0]                 ; target_u = u * sum_p
    xorpd   xmm1, xmm1                      ; cdf
    xor     ebx, ebx
.sf_lp:
    cmp     ebx, r14d
    jge     .sf_last
    cvtss2sd xmm2, [r12 + rbx*4]
    ucomisd xmm2, [rel _pr7_d_zero]
    jp      .sf_nx
    jbe     .sf_nx
    addsd   xmm1, xmm2
    ucomisd xmm0, xmm1
    jp      .sf_nx
    jb      .sf_hit
.sf_nx:
    inc     ebx
    jmp     .sf_lp
.sf_last:
    mov     ebx, [rsp + 8]                  ; guaranteed prob > 0!
.sf_hit:
    mov     eax, [r13 + rbx*4]
    jmp     .sf_ret

.sf_argmax:
    ; Exact argmax with lowest-ID tie-break (NaN treated as -Inf)
    movsd   xmm0, [rel _pr7_d_neg_inf]
    mov     eax, [r13]
    xor     ebx, ebx
.sf_am_lp:
    cmp     ebx, r14d
    jge     .sf_ret
    cvtss2sd xmm1, [r12 + rbx*4]
    ucomisd xmm1, xmm1
    jnp     .sf_am_cmp
    movsd   xmm1, [rel _pr7_d_neg_inf]
.sf_am_cmp:
    ucomisd xmm1, xmm0
    ja      .sf_am_take
    jb      .sf_am_nxt
    cmp     [r13 + rbx*4], eax
    jae     .sf_am_nxt
.sf_am_take:
    movsd   xmm0, xmm1
    mov     eax, [r13 + rbx*4]
.sf_am_nxt:
    inc     ebx
    jmp     .sf_am_lp
.sf_ret:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int pr7_df2_reject_sample(rdi = const Pr7Df2RejectArgs *args)
;   -> eax = n_committed in [1..B] (or -1 on invalid args)
;
;   Lossless Leviathan/Chen Probabilistic Speculative Rejection Sampling:
;     - greedy_flag != 0: bit-exact greedy match (verify_ids[j+1] == argmax(p_j))
;     - greedy_flag == 0: for j = 0..B-2, accept x = verify_ids[j+1] iff
;         u * q_j(x) < p_j(x); on first rejection sample from exact normalized
;         residual r(v) = max(0, p_j(v) - q_j(v)) and return j+1; if all B-1
;         accepted, sample bonus token from p_{B-1} and return B!
; ----------------------------------------------------------------------------
pr7_df2_reject_sample:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame = 200 B (200 + 48 + 8 = 256 = 16*16 -> 16B aligned!):
    ;   [rsp+0..159]   double res_prob[20]
    ;   [rsp+160]      double p_x
    ;   [rsp+168]      double q_x
    ;   [rsp+176]      double sum_res
    ;   [rsp+184]      B (u32)
    ;   [rsp+188]      K (u32)
    sub     rsp, 200

    test    rdi, rdi
    jz      .dr_err
    mov     r12, rdi                        ; args
    mov     eax, [r12 + DF2R_B]
    cmp     eax, 1
    jb      .dr_err
    cmp     eax, 8
    ja      .dr_err
    mov     [rsp + 184], eax                ; B
    mov     ecx, [r12 + DF2R_K]
    cmp     ecx, 1
    jb      .dr_err
    cmp     ecx, PR7_TOP_K_MAX
    ja      .dr_err
    mov     [rsp + 188], ecx                ; K

    mov     r13, [r12 + DF2R_OUT_COMMITTED]
    test    r13, r13
    jz      .dr_err
    cmp     qword [r12 + DF2R_TARGET_PROBS], 0
    je      .dr_err
    cmp     qword [r12 + DF2R_TARGET_IDS], 0
    je      .dr_err
    cmp     dword [rsp + 184], 1
    jbe     .dr_ptr_ok
    cmp     qword [r12 + DF2R_VERIFY_IDS], 0
    je      .dr_err
.dr_ptr_ok:

    ; --- Greedy fast-path (greedy_flag != 0): 100% bit-exact parity! ---
    cmp     dword [r12 + DF2R_GREEDY_FLAG], 0
    je      .dr_prob

    xor     r14d, r14d                      ; j = 0
.dr_g_lp:
    cmp     r14d, [rsp + 184]
    jge     .dr_g_done
    mov     eax, r14d
    imul    eax, [rsp + 188]
    shl     eax, 2                          ; byte offset j * K * 4
    mov     rdi, [r12 + DF2R_TARGET_PROBS]
    add     rdi, rax
    mov     rsi, [r12 + DF2R_TARGET_IDS]
    add     rsi, rax
    mov     edx, [rsp + 188]
    xor     ecx, ecx                        ; rng=NULL -> exact argmax!
    call    _pr7_sample_from_f32_dist
    mov     [r13 + r14*4], eax              ; out_committed[j] = t_new
    lea     ebx, [r14d + 1]                 ; a = j + 1
    cmp     ebx, [rsp + 184]
    jge     .dr_g_ret_a
    mov     rdx, [r12 + DF2R_VERIFY_IDS]
    cmp     eax, [rdx + rbx*4]              ; t_new == verify_ids[j+1]?
    jne     .dr_g_ret_a
    inc     r14d
    jmp     .dr_g_lp
.dr_g_done:
    mov     ebx, [rsp + 184]
.dr_g_ret_a:
    mov     eax, ebx
    jmp     .dr_ret

    ; --- Probabilistic Lossless Rejection Sampling ---
.dr_prob:
    cmp     qword [r12 + DF2R_RNG], 0
    je      .dr_err
    mov     r15d, [rsp + 184]
    dec     r15d                            ; k_draft = B - 1 (0..7)
    xor     r14d, r14d                      ; j = 0..k_draft-1
.dr_p_lp:
    cmp     r14d, r15d
    jge     .dr_p_bonus

    ; x = verify_ids[j + 1]
    mov     rax, [r12 + DF2R_VERIFY_IDS]
    lea     edx, [r14d + 1]
    mov     ebx, [rax + rdx*4]              ; ebx = draft token x

    ; Compute row byte offset = j * K * 4 -> rbp
    mov     ebp, r14d
    imul    ebp, [rsp + 188]
    shl     ebp, 2

    ; p_x = target_probs[j](x)
    mov     rdi, [r12 + DF2R_TARGET_PROBS]
    add     rdi, rbp
    mov     rsi, [r12 + DF2R_TARGET_IDS]
    add     rsi, rbp
    mov     edx, ebx
    mov     ecx, [rsp + 188]
    call    _pr7_lookup_prob
    movsd   [rsp + 160], xmm0               ; p_x

    ; q_x = draft_probs[j](x)
    mov     rdi, [r12 + DF2R_DRAFT_PROBS]
    add     rdi, rbp
    mov     rsi, [r12 + DF2R_DRAFT_IDS]
    add     rsi, rbp
    mov     edx, ebx
    mov     ecx, [rsp + 188]
    call    _pr7_lookup_prob
    movsd   [rsp + 168], xmm0               ; q_x

    ; Draw u ~ Uniform[0, 1)
    mov     rdi, [r12 + DF2R_RNG]
    call    pr7_rng_next_f64                ; xmm0 = u

    ; Accept iff (q_x > 0 && u * q_x < p_x) OR (q_x <= 0 && p_x > 0) (NaN never accepted!)
    movsd   xmm1, [rsp + 168]               ; q_x
    movsd   xmm2, [rsp + 160]               ; p_x
    ucomisd xmm2, xmm2
    jp      .dr_reject
    ucomisd xmm1, [rel _pr7_d_zero]
    jp      .dr_chk_p_pos
    jbe     .dr_chk_p_pos
    mulsd   xmm0, xmm1                      ; u * q_x
    ucomisd xmm0, xmm2                      ; u * q_x < p_x?
    jp      .dr_reject
    jb      .dr_accept
    jmp     .dr_reject
.dr_chk_p_pos:
    ucomisd xmm2, [rel _pr7_d_zero]
    jp      .dr_reject
    ja      .dr_accept

.dr_reject:
    ; Construct exact residual r[i] = max(0, p_target[j][i] - q_draft[j](target_ids[j][i]))
    xorpd   xmm6, xmm6                      ; sum_res = 0.0
    xor     ebx, ebx                        ; i = 0..K-1
.dr_res_lp:
    cmp     ebx, [rsp + 188]
    jge     .dr_res_sample
    mov     rax, [r12 + DF2R_TARGET_IDS]
    add     rax, rbp
    mov     edx, [rax + rbx*4]              ; tok_i = target_ids[j][i]
    mov     rdi, [r12 + DF2R_DRAFT_PROBS]
    add     rdi, rbp
    mov     rsi, [r12 + DF2R_DRAFT_IDS]
    add     rsi, rbp
    mov     ecx, [rsp + 188]
    sub     rsp, 16
    movsd   [rsp], xmm6
    call    _pr7_lookup_prob                ; xmm0 = q_j(tok_i)
    movsd   xmm6, [rsp]
    add     rsp, 16
    mov     rax, [r12 + DF2R_TARGET_PROBS]
    add     rax, rbp
    cvtss2sd xmm1, [rax + rbx*4]            ; p_j(tok_i)
    ucomisd xmm1, xmm1
    jnp     .dr_res_sub
    xorpd   xmm1, xmm1
.dr_res_sub:
    subsd   xmm1, xmm0                      ; p - q
    maxsd   xmm1, [rel _pr7_d_zero]         ; max(0, p - q)
    movsd   [rsp + rbx*8], xmm1
    addsd   xmm6, xmm1
    inc     ebx
    jmp     .dr_res_lp

.dr_res_sample:
    movsd   [rsp + 176], xmm6
    ucomisd xmm6, [rel _pr7_d_eps]
    jbe     .dr_res_fallback
    mov     rdi, [r12 + DF2R_RNG]
    call    pr7_rng_next_f64                ; u in [0, 1)
    mulsd   xmm0, [rsp + 176]               ; target_u = u * sum_res (avoids K divides!)
    xorpd   xmm1, xmm1                      ; cdf
    xor     ebx, ebx
    xor     esi, esi                        ; last_pos_idx (guaranteed res > 0!)
    mov     ecx, [rsp + 188]
.dr_rs_lp:
    cmp     ebx, ecx
    jge     .dr_rs_last
    movsd   xmm2, [rsp + rbx*8]
    ucomisd xmm2, [rel _pr7_d_zero]
    jp      .dr_rs_nx
    jbe     .dr_rs_nx
    mov     esi, ebx
    addsd   xmm1, xmm2
    ucomisd xmm0, xmm1
    jp      .dr_rs_nx
    jb      .dr_rs_hit
.dr_rs_nx:
    inc     ebx
    jmp     .dr_rs_lp
.dr_rs_last:
    mov     ebx, esi
.dr_rs_hit:
    mov     rax, [r12 + DF2R_TARGET_IDS]
    add     rax, rbp
    mov     eax, [rax + rbx*4]
    mov     [r13 + r14*4], eax              ; out_committed[j] = corrected token
    lea     eax, [r14d + 1]                 ; return j + 1
    jmp     .dr_ret

.dr_res_fallback:
    mov     rdi, [r12 + DF2R_TARGET_PROBS]
    add     rdi, rbp
    mov     rsi, [r12 + DF2R_TARGET_IDS]
    add     rsi, rbp
    mov     edx, [rsp + 188]
    mov     rcx, [r12 + DF2R_RNG]
    call    _pr7_sample_from_f32_dist
    mov     [r13 + r14*4], eax
    lea     eax, [r14d + 1]
    jmp     .dr_ret

.dr_accept:
    mov     [r13 + r14*4], ebx              ; out_committed[j] = accepted draft x
    inc     r14d
    jmp     .dr_p_lp

.dr_p_bonus:
    ; All B-1 drafts accepted: sample bonus token from row B-1 (r15d)!
    mov     ebp, r15d
    imul    ebp, [rsp + 188]
    shl     ebp, 2
    mov     rdi, [r12 + DF2R_TARGET_PROBS]
    add     rdi, rbp
    mov     rsi, [r12 + DF2R_TARGET_IDS]
    add     rsi, rbp
    mov     edx, [rsp + 188]
    mov     rcx, [r12 + DF2R_RNG]
    call    _pr7_sample_from_f32_dist
    mov     [r13 + r15*4], eax              ; out_committed[B-1] = bonus token
    mov     eax, [rsp + 184]                ; return B!
    jmp     .dr_ret

.dr_err:
    mov     eax, -1
.dr_ret:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif
