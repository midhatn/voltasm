; ============================================================================
; main.asm - CLI Driver for Pure-NASM + Volta SM70 SASS Qwen3.8-27B --tp 2
;
; Usage:
;   asm-llm-qwen38 <model.gguf> [-p "prompt"] [-n gen_toks] [--raw] [--tokens]
;                               [--bench-pp B] [--bench-iters N] [--bench-warm W]
;
; Zero libc. Zero libcuda.so. Static ELF binary built only with nasm + ld.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx, gg_encode_prompt, tok_write_stdout
extern q38_gguf_load, q38_engine_init, q38_engine_reset, q38_forward_batch
extern df2_gguf_load, q38_df2_ingest_tap_slice, q38_df2_begin_decode
extern q38_df2_step, q38_df2_commit_meta, q38_df2_flush
extern g_df2_steps, g_df2_acc_total, g_df2_draft_ns, g_df2_verify_ns
%ifdef PROFILE_QMD
extern q38_print_profile
%endif
extern sys_clock_ns, sys_exit_group
extern sys_write_str, sys_print_u64
extern str_eq, parse_u64, write_f64_2dp
%ifdef DUMP_DF2_TAPS
extern g_tap_dump_va, sys_openat_wr, sys_write_all, sys_close
%endif
%ifdef DUMP_GDN_STATE
extern q38_dump_gdn_state
%endif

section .rodata
m_usage:    db "Usage: asm-llm-qwen38 <model.gguf> [-p prompt] [-n N] [--raw] [--tokens] [--dflash2 df2.gguf] [--bench-pp B]", 10, 0
m_def_p:    db "The capital of France is", 0
m_fl_p:     db "-p", 0
m_fl_n:     db "-n", 0
m_fl_raw:   db "--raw", 0
m_fl_toks:  db "--tokens", 0
m_fl_bpp:   db "--bench-pp", 0
m_fl_bit:   db "--bench-iters", 0
m_fl_bwm:   db "--bench-warm", 0
m_fl_df2:   db "--dflash2", 0
m_fl_flat:  db "--df2-flush-at", 0
m_fl_rep:   db "--repeat", 0
m_fl_t2:    db "--turn2", 0
m_fl_draw:  db "--decode-raw", 0
m_fl_dcmp:  db "--decode-compact", 0
%ifdef DUMP_DF2_TAPS
m_fl_dump:  db "--dump-taps", 0
%endif
%ifdef DUMP_GDN_STATE
m_fl_dst:   db "--dump-state", 0
%endif
m_ptok:     db "Prompt tokens (", 0
m_ptok2:    db "): ", 0
m_gtok:     db "Gen tokens: ", 0
m_sp:       db " ", 0
m_nl:       db 10, 0
m_pp_hdr:   db "Prefill (", 0
m_pp_mid:   db " tok): ", 0
m_pp_ms:    db " ms (", 0
m_pp_ts:    db " tok/s)", 10, 0
m_tg_hdr:   db "Decode  (", 0
m_df2_h1:   db "DFlash2: accepted=", 0
m_df2_h2:   db " steps=", 0
m_df2_h3:   db " tau=", 0
m_df2_h4:   db " draft=", 0
m_df2_h5:   db " ms/step verify=", 0
m_df2_h6:   db " ms/step", 10, 0
m_b_sample: db "BENCH_PP ", 0
m_b_ns:     db " ns=", 0
m_b_tok:    db " next_tok=", 0

align 8
d_1e6:      dq 1000000.0
d_1e9:      dq 1000000000.0

section .bss
alignb 16
cfg_model:      resq 1
cfg_prompt:     resq 1
cfg_n_gen:      resq 1
cfg_raw:        resq 1
cfg_tokens:     resq 1
cfg_bench_pp:   resq 1
cfg_bench_it:   resq 1
cfg_bench_wm:   resq 1
cfg_df2_path:   resq 1
cfg_flush_at:   resq 1
cfg_repeat:     resq 1
cur_rep_idx:    resq 1
cfg_turn2:      resq 1
cur_turn_idx:   resq 1
global g_decode_raw
g_decode_raw:   resd 1
global g_decode_compact
g_decode_compact: resd 1
%ifdef DUMP_DF2_TAPS
cfg_dump_path:  resq 1
cfg_dump_fd:    resq 1
%endif
%ifdef DUMP_GDN_STATE
cfg_dst_path:   resq 1
%endif

alignb 16
prompt_buf:     resd 4096
gen_buf:        resd 4096
one_tok:        resd 4
df2_vids:       resd 8
df2_ttoks:      resd 8

section .text
global _start

_start:
    ; Defaults
    lea     rax, [rel m_def_p]
    mov     [rel cfg_prompt], rax
    mov     qword [rel cfg_n_gen], 16
    mov     qword [rel cfg_raw], 0
    mov     qword [rel cfg_tokens], 0
    mov     qword [rel cfg_bench_pp], 0
    mov     qword [rel cfg_bench_it], 6
    mov     qword [rel cfg_bench_wm], 2
    mov     qword [rel cfg_df2_path], 0
    mov     qword [rel cfg_flush_at], 0
    mov     qword [rel cfg_repeat], 1
    mov     qword [rel cfg_turn2], 0
    mov     dword [rel g_decode_raw], 0
    mov     dword [rel g_decode_compact], 0
%ifdef DUMP_GDN_STATE
    mov     qword [rel cfg_dst_path], 0
%endif
%ifdef DUMP_DF2_TAPS
    mov     qword [rel cfg_dump_path], 0
    mov     qword [rel cfg_dump_fd], -1
%endif

    ; Parse argc/argv from initial stack: [rsp]=argc, [rsp+8]=argv[0], [rsp+16]=argv[1]...
    mov     r12, [rsp]                          ; argc
    lea     r13, [rsp + 8]                      ; argv
    cmp     r12, 2
    jl      .usage
    mov     rax, [r13 + 8]
    mov     [rel cfg_model], rax
    mov     rbx, 2

.arg_lp:
    cmp     rbx, r12
    jge     .args_done
    mov     r14, [r13 + rbx*8]

    mov     rdi, r14
    lea     rsi, [rel m_fl_p]
    call    str_eq
    test    rax, rax
    jz      .chk_n
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_prompt], rax
    jmp     .arg_next
.chk_n:
    mov     rdi, r14
    lea     rsi, [rel m_fl_n]
    call    str_eq
    test    rax, rax
    jz      .chk_raw
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_n_gen], rax
    jmp     .arg_next
.chk_raw:
    mov     rdi, r14
    lea     rsi, [rel m_fl_raw]
    call    str_eq
    test    rax, rax
    jz      .chk_toks
    mov     qword [rel cfg_raw], 1
    jmp     .arg_next
.chk_toks:
    mov     rdi, r14
    lea     rsi, [rel m_fl_toks]
    call    str_eq
    test    rax, rax
    jz      .chk_bpp
    mov     qword [rel cfg_tokens], 1
    jmp     .arg_next
.chk_bpp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bpp]
    call    str_eq
    test    rax, rax
    jz      .chk_bit
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_pp], rax
    jmp     .arg_next
.chk_bit:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bit]
    call    str_eq
    test    rax, rax
    jz      .chk_bwm
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_it], rax
    jmp     .arg_next
.chk_bwm:
    mov     rdi, r14
    lea     rsi, [rel m_fl_bwm]
    call    str_eq
    test    rax, rax
    jz      .chk_df2
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_wm], rax
    jmp     .arg_next
.chk_df2:
    mov     rdi, r14
    lea     rsi, [rel m_fl_df2]
    call    str_eq
    test    rax, rax
    jz      .chk_flat
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_df2_path], rax
    jmp     .arg_next
.chk_flat:
    mov     rdi, r14
    lea     rsi, [rel m_fl_flat]
    call    str_eq
    test    rax, rax
    jz      .chk_rep
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_flush_at], rax
    jmp     .arg_next
.chk_rep:
    mov     rdi, r14
    lea     rsi, [rel m_fl_rep]
    call    str_eq
    test    rax, rax
    jz      .chk_t2
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_repeat], rax
    jmp     .arg_next
.chk_t2:
    mov     rdi, r14
    lea     rsi, [rel m_fl_t2]
    call    str_eq
    test    rax, rax
    jz      .chk_draw
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_turn2], rax
    jmp     .arg_next
.chk_draw:
    mov     rdi, r14
    lea     rsi, [rel m_fl_draw]
    call    str_eq
    test    rax, rax
    jz      .chk_dcmp
    mov     dword [rel g_decode_raw], 1
    jmp     .arg_next
.chk_dcmp:
    mov     rdi, r14
    lea     rsi, [rel m_fl_dcmp]
    call    str_eq
    test    rax, rax
    jz      .chk_extra_fl
    mov     dword [rel g_decode_compact], 1
    jmp     .arg_next
.chk_extra_fl:
%ifdef DUMP_DF2_TAPS
    mov     rdi, r14
    lea     rsi, [rel m_fl_dump]
    call    str_eq
    test    rax, rax
    jz      .chk_dst
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_dump_path], rax
    jmp     .arg_next
.chk_dst:
%endif
%ifdef DUMP_GDN_STATE
    mov     rdi, r14
    lea     rsi, [rel m_fl_dst]
    call    str_eq
    test    rax, rax
    jz      .arg_next
    inc     rbx
    cmp     rbx, r12
    jge     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_dst_path], rax
%endif
.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    ; 1. Load GGUF + Tokenizer
    mov     rdi, [rel cfg_model]
    call    q38_gguf_load
    test    rax, rax
    js      .die

    ; 1b. Optional DFlash2 GGUF load BEFORE engine init
    mov     rdi, [rel cfg_df2_path]
    test    rdi, rdi
    jz      .no_df2_load
    call    df2_gguf_load
    test    rax, rax
    js      .die
.no_df2_load:

    ; 2. Initialize Dual-V100 TP=2 Engine + Upload Weights + Compile 64-Layer Graph
    call    q38_engine_init
    test    rax, rax
    js      .die

    ; Branch: --bench-pp B mode vs normal prompt generation mode!
    mov     r15, [rel cfg_bench_pp]
    test    r15, r15
    jnz     .do_bench_pp

    ; --- Normal Prompt + Generation Mode ---
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, 4096
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d                            ; think = 0
    mov     r9d, 1                              ; is_first_turn = 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    mov     r12, rax                            ; n_prompt

    cmp     qword [rel cfg_tokens], 0
    je      .no_ptok
    lea     rdi, [rel m_ptok]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_ptok2]
    call    sys_write_str
    xor     ebx, ebx
.pt_pr:
    cmp     rbx, r12
    jge     .pt_pr_done
    mov     edi, [prompt_buf + rbx*4]
    call    sys_print_u64
    lea     rdi, [rel m_sp]
    call    sys_write_str
    inc     rbx
    jmp     .pt_pr
.pt_pr_done:
    lea     rdi, [rel m_nl]
    call    sys_write_str
.no_ptok:

%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_path]
    test    rdi, rdi
    jz      .no_dump_open
    call    sys_openat_wr
    test    rax, rax
    js      .die
    mov     [rel cfg_dump_fd], rax
.no_dump_open:
%endif
    mov     qword [rel cur_rep_idx], 0
.rep_lp:
    cmp     qword [rel cur_rep_idx], 0
    je      .rep_no_rst
    call    q38_engine_reset
    cmp     qword [rel cfg_turn2], 0
    je      .rep_no_rst
    mov     rdi, [rel cfg_prompt]
    lea     rsi, [rel prompt_buf]
    mov     edx, 4096
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d
    mov     r9d, 1
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    mov     r12, rax
.rep_no_rst:
    mov     qword [rel cur_turn_idx], 0
    xor     ebx, ebx                            ; global pos = 0
.turn_entry:
    call    sys_clock_ns
    mov     r13, rax                            ; t0_pp
    xor     ebp, ebp                            ; local offset in prompt_buf = 0
    xor     r14d, r14d                          ; last next_tok
.pp_chk:
    mov     rax, r12
    sub     rax, rbp
    jle     .pp_done
    cmp     rax, 512
    jbe     .pp_sz_ok
    mov     rax, 512
.pp_sz_ok:
    mov     rdx, 4096
    sub     rdx, rbx
    jle     .pp_done
    cmp     rax, rdx
    jbe     .pp_sz2
    mov     rax, rdx
.pp_sz2:
    push    rax
    lea     rdi, [prompt_buf + rbp*4]
    mov     esi, eax
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    pop     rax
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .pp_no_dump
    push    rax
    mov     rsi, [rel g_tap_dump_va]
    imul    rdx, rax, 307200
    call    sys_write_all
    test    rax, rax
    js      .die
    pop     rax
.pp_no_dump:
%endif
    ; DFlash2 W=2048 sliding-window prefill ingest: ONLY ingest final <= 2048 prompt tokens!
    cmp     qword [rel cfg_df2_path], 0
    je      .pp_nodf2
    push    rax
    mov     rcx, r12
    sub     rcx, 2048                           ; win_lo = L - 2048
    jns     .wlo_ok
    xor     ecx, ecx
.wlo_ok:
    lea     rdx, [rbp + rax]                    ; local chunk_end = l0 + B_chunk
    cmp     rdx, rcx
    jle     .pp_df2_skip
    mov     rdi, rcx
    sub     rdi, rbp                            ; t_skip = win_lo - l0
    jns     .tskip_ok
    xor     edi, edi
.tskip_ok:
    mov     rsi, rax
    sub     rsi, rdi                            ; count = B_chunk - t_skip
    lea     rdx, [rbx + rdi]                    ; global_pos0 = global_c0 + t_skip
    call    q38_df2_ingest_tap_slice
    test    rax, rax
    js      .die
.pp_df2_skip:
    pop     rax
.pp_nodf2:
    add     rbp, rax
    add     rbx, rax
    jmp     .pp_chk
.pp_done:
    call    sys_clock_ns
    sub     rax, r13                            ; pp_ns
    mov     r13, rax

    ; Decode cfg_n_gen tokens (first token already in r14d!)
    xor     ebp, ebp                            ; gen_count = 0
    mov     rax, [rel cfg_n_gen]
    test    rax, rax
    jz      .gen_done
    call    sys_clock_ns
    push    rax                                 ; [rsp] = t0_tg
    mov     r15, [rel cfg_n_gen]

    cmp     qword [rel cfg_df2_path], 0
    je      .gen_lp

    ; --- DFlash2 100%-Lossless Speculative Decode Loop ---
    mov     [gen_buf + rbp*4], r14d
    mov     edi, r14d
    call    tok_write_stdout
    inc     rbp
    cmp     rbp, r15
    jge     .gen_lp_end
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end

    mov     edi, ebx
    mov     esi, r14d
    call    q38_df2_begin_decode

.df2_lp:
    ; Compute target token count limit (cfg_n_gen, or cfg_flush_at if active)
    mov     rcx, r15
    mov     rax, [rel cfg_flush_at]
    test    rax, rax
    jz      .df2_lim_ok
    cmp     rax, rcx
    jae     .df2_lim_ok
    mov     rcx, rax
.df2_lim_ok:
    mov     rax, rcx
    sub     rax, rbp                            ; rem = limit - gen_cnt
    jle     .df2_lp_end
    mov     rdx, 4096
    sub     rdx, rbx                            ; max_seq_rem = 4096 - pos
    jle     .df2_lp_end
    cmp     rax, rdx
    jbe     .df2_m1
    mov     rax, rdx
.df2_m1:
    cmp     rax, 8
    jbe     .df2_m2
    mov     rax, 8
.df2_m2:
    push    rcx                                 ; [rsp + 8] = limit
    push    rax                                 ; [rsp + 0] = max_b

    mov     edi, ebx
    mov     esi, eax
    lea     rdx, [rel df2_vids]
    lea     rcx, [rel df2_ttoks]
    call    q38_df2_step
    test    rax, rax
    js      .die

    pop     r9                                  ; max_b (1..8)
    pop     r10                                 ; limit

    ; Exact lossless greedy acceptance loop (j = 0..max_b-1)
    xor     ecx, ecx                            ; j = 0
    xor     r8d, r8d                            ; a = 0
.df2_acc_lp:
    cmp     rcx, r9
    jge     .df2_acc_done
    lea     rax, [rel df2_ttoks]
    mov     r14d, [rax + rcx*4]                 ; t_new = target_tok[j]
    mov     [gen_buf + rbp*4], r14d
    push    rcx
    push    r8
    push    r9
    push    r10
    mov     edi, r14d
    call    tok_write_stdout
    pop     r10
    pop     r9
    pop     r8
    pop     rcx
    inc     rbp
    lea     r8d, [ecx + 1]                      ; a = j + 1
    cmp     rbp, r10
    jge     .df2_acc_done
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .df2_acc_done
    lea     rax, [rcx + 1]
    cmp     rax, r9
    jge     .df2_acc_done
    lea     rdx, [rel df2_vids]
    cmp     r14d, [rdx + rax*4]                 ; target_tok[j] == verify_ids[j+1]?
    jne     .df2_acc_done
    inc     rcx
    jmp     .df2_acc_lp

.df2_acc_done:
    push    r8
    push    r10
    mov     edi, r8d                            ; a
    mov     esi, ebx                            ; old_pos
    mov     edx, r14d                           ; next_anchor
    call    q38_df2_commit_meta
    pop     r10
    pop     r8
    add     rbx, r8                             ; pos += a

    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .df2_lp_end
    cmp     rbp, r10
    jl      .df2_lp

.df2_lp_end:
    call    q38_df2_flush
    test    rax, rax
    js      .die

    ; If --df2-flush-at stopped early, continue remaining tokens seamlessly in pure B=1!
    cmp     rbp, r15
    jge     .gen_lp_end
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end
    cmp     rbx, 4096
    jge     .gen_lp_end
    mov     [rel one_tok], r14d
    lea     rdi, [rel one_tok]
    mov     esi, 1
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    inc     rbx

.gen_lp:
    mov     [gen_buf + rbp*4], r14d
    mov     edi, r14d
    call    tok_write_stdout
    inc     rbp
    cmp     rbp, r15
    jge     .gen_lp_end
    ; Check EOS & MAX_SEQ=4096 guard
    lea     rax, [rel g_ctx]
    cmp     r14, [rax + CTX_EOS_1]
    je      .gen_lp_end
    cmp     rbx, 4096
    jge     .gen_lp_end
    ; Forward next 1 token at pos = rbx
    mov     [rel one_tok], r14d
    lea     rdi, [rel one_tok]
    mov     esi, 1
    mov     edx, ebx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .tg_no_dump
    mov     rsi, [rel g_tap_dump_va]
    mov     rdx, 307200
    call    sys_write_all
    test    rax, rax
    js      .die
.tg_no_dump:
%endif
    inc     rbx
    jmp     .gen_lp
.gen_lp_end:
    call    sys_clock_ns
    pop     rcx
    sub     rax, rcx                            ; tg_ns
    push    rax

    lea     rdi, [rel m_nl]
    call    sys_write_str

    cmp     qword [rel cfg_tokens], 0
    je      .no_gtok
    lea     rdi, [rel m_gtok]
    call    sys_write_str
    xor     ecx, ecx
.gt_pr:
    cmp     rcx, rbp
    jge     .gt_done
    push    rcx
    mov     edi, [gen_buf + rcx*4]
    call    sys_print_u64
    lea     rdi, [rel m_sp]
    call    sys_write_str
    pop     rcx
    inc     rcx
    jmp     .gt_pr
.gt_done:
    lea     rdi, [rel m_nl]
    call    sys_write_str
.no_gtok:
    pop     r15                                 ; tg_ns

    ; Print prefill timing
    lea     rdi, [rel m_pp_hdr]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_pp_mid]
    call    sys_write_str
    cvtsi2sd xmm0, r13
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ms]
    call    sys_write_str
    cvtsi2sd xmm0, r12
    mulsd   xmm0, [rel d_1e9]
    cvtsi2sd xmm1, r13
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ts]
    call    sys_write_str

    ; Print decode timing if > 1 token generated
    cmp     rbp, 2
    jl      .gen_done
    dec     rbp                                 ; decode steps = gen_count - 1
    lea     rdi, [rel m_tg_hdr]
    call    sys_write_str
    mov     rdi, rbp
    call    sys_print_u64
    lea     rdi, [rel m_pp_mid]
    call    sys_write_str
    cvtsi2sd xmm0, r15
    divsd   xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ms]
    call    sys_write_str
    cvtsi2sd xmm0, rbp
    mulsd   xmm0, [rel d_1e9]
    cvtsi2sd xmm1, r15
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_pp_ts]
    call    sys_write_str

    ; Print transparent DFlash2 telemetry if active and steps > 0
    cmp     qword [rel cfg_df2_path], 0
    je      .gen_done
    mov     rax, [rel g_df2_steps]
    test    rax, rax
    jz      .gen_done
    lea     rdi, [rel m_df2_h1]
    call    sys_write_str
    mov     rdi, [rel g_df2_acc_total]
    call    sys_print_u64
    lea     rdi, [rel m_df2_h2]
    call    sys_write_str
    mov     rdi, [rel g_df2_steps]
    call    sys_print_u64
    lea     rdi, [rel m_df2_h3]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_acc_total]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h4]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_draft_ns]
    divsd   xmm0, [rel d_1e6]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h5]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_df2_verify_ns]
    divsd   xmm0, [rel d_1e6]
    cvtsi2sd xmm1, qword [rel g_df2_steps]
    divsd   xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel m_df2_h6]
    call    sys_write_str

.gen_done:
    cmp     qword [rel cur_turn_idx], 0
    jne     .turn_all_done
    mov     rdi, [rel cfg_turn2]
    test    rdi, rdi
    jz      .turn_all_done
    cmp     rbx, 4094
    jge     .turn_all_done
    mov     qword [rel cur_turn_idx], 1
    mov     [rel prompt_buf], r14d
    lea     rsi, [rel prompt_buf + 4]
    mov     edx, 4095
    mov     rcx, [rel cfg_raw]
    xor     r8d, r8d
    xor     r9d, r9d
    call    gg_encode_prompt
    test    rax, rax
    jle     .die
    lea     r12, [rax + 1]
    jmp     .turn_entry
.turn_all_done:
%ifdef DUMP_GDN_STATE
    mov     rdi, [rel cfg_dst_path]
    test    rdi, rdi
    jz      .no_dst_dump
    call    q38_dump_gdn_state
    test    rax, rax
    js      .die
.no_dst_dump:
%endif
    inc     qword [rel cur_rep_idx]
    mov     rax, [rel cur_rep_idx]
    cmp     rax, [rel cfg_repeat]
    jl      .rep_lp
%ifdef DUMP_DF2_TAPS
    mov     rdi, [rel cfg_dump_fd]
    test    rdi, rdi
    js      .no_dump_close
    call    sys_close
.no_dump_close:
%endif
%ifdef PROFILE_QMD
    call    q38_print_profile
%endif
    xor     edi, edi
    call    sys_exit_group

; --- Pure Prefill Benchmark Mode (--bench-pp B --bench-warm W --bench-iters N) ---
.do_bench_pp:
    ; Fill prompt_buf[0..B-1] with deterministic valid token sequence
    ; ("The capital of France is" repeated: [760, 6511, 314, 9338, 369])
    xor     ecx, ecx
.fill_bp:
    cmp     rcx, r15
    jge     .fill_done
    mov     rax, rcx
    xor     edx, edx
    mov     r8, 5
    div     r8
    mov     eax, 760
    cmp     edx, 1
    jne     .f1
    mov     eax, 6511
.f1: cmp    edx, 2
    jne     .f2
    mov     eax, 314
.f2: cmp    edx, 3
    jne     .f3
    mov     eax, 9338
.f3: cmp    edx, 4
    jne     .f4
    mov     eax, 369
.f4:
    mov     [prompt_buf + rcx*4], eax
    inc     rcx
    jmp     .fill_bp
.fill_done:

    ; Warmup runs
    mov     rbx, [rel cfg_bench_wm]
.wm_lp:
    test    rbx, rbx
    jz      .wm_done
    call    q38_engine_reset
    lea     rdi, [rel prompt_buf]
    mov     esi, r15d
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    dec     rbx
    jmp     .wm_lp
.wm_done:

    ; Timed runs
    xor     ebx, ebx
    mov     rbp, [rel cfg_bench_it]
.it_lp:
    cmp     rbx, rbp
    jge     .it_done
    call    q38_engine_reset
    call    sys_clock_ns
    mov     r13, rax
    lea     rdi, [rel prompt_buf]
    mov     esi, r15d
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .die
    mov     r14d, eax
    call    sys_clock_ns
    sub     rax, r13
    mov     r12, rax                            ; elapsed ns

    lea     rdi, [rel m_b_sample]
    call    sys_write_str
    mov     rdi, rbx
    call    sys_print_u64
    lea     rdi, [rel m_b_ns]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_u64
    lea     rdi, [rel m_b_tok]
    call    sys_write_str
    mov     edi, r14d
    call    sys_print_u64
    lea     rdi, [rel m_nl]
    call    sys_write_str

    inc     rbx
    jmp     .it_lp
.it_done:
%ifdef PROFILE_QMD
    call    q38_print_profile
%endif
    xor     edi, edi
    call    sys_exit_group

.usage:
    lea     rdi, [rel m_usage]
    call    sys_write_str
.die:
    mov     edi, 1
    call    sys_exit_group
