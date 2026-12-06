; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc).
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_bpe
global tok_build_chat_prompt
global tok_write_stdout
global tok_decode_to_buf
%ifndef BARE_METAL
global g_tok_pretok
extern pretok_next
extern sys_mmap_anon
%endif

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
; Default: the whole text is one piece. With --pretok (g_tok_pretok != 0) the
; text is first cut into the pieces of the reference tokenizer's regex
; pre-tokenizer (pretok.asm) and each piece is encoded by itself, so merges do
; not cross a piece. The bare-metal kernel has no pre-tokenizer.
; ----------------------------------------------------------------------------
tok_encode_bpe:
%ifndef BARE_METAL
    cmp     qword [rel g_tok_pretok], 0
    je      tok_bpe_piece
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; text
    mov     rbp, rsi                    ; bytes left
    mov     r12, rdx                    ; out_toks
    mov     r13, rcx                    ; max_toks
    xor     r14d, r14d                  ; tokens so far
.pt_lp:
    test    rbp, rbp
    jz      .pt_done
    cmp     r14, r13
    jae     .pt_done
    mov     rdi, rbx
    mov     rsi, rbp
    call    pretok_next
    mov     r15, rax                    ; bytes of the piece
    mov     rdi, rbx
    mov     rsi, r15
    lea     rdx, [r12 + r14*4]
    mov     rcx, r13
    sub     rcx, r14
    call    tok_bpe_piece
    add     r14, rax
    add     rbx, r15
    sub     rbp, r15
    jmp     .pt_lp
.pt_done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; Byte-level BPE of one piece: same arguments and result as tok_encode_bpe.
tok_bpe_piece:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%ifndef BARE_METAL
    sub     rsp, 40
    mov     qword [rsp + 16], 0         ; scratch_ptr = NULL (fast zero-alloc path)
    test    rsi, rsi
    jz      .ret_zero
    test    rcx, rcx
    jz      .ret_zero
    cmp     rsi, rcx
    jbe     .len_ok
    ; rsi > rcx: run full BPE merges on all rsi bytes in temporary mmap scratch
    ; so raw UTF-8 bytes are never truncated prior to merging!
    mov     rax, 0x3fffffff
    cmp     rsi, rax
    jbe     .cap_ok
    mov     rsi, rax
.cap_ok:
    mov     [rsp + 0], rdx              ; orig_out_toks
    mov     [rsp + 8], rcx              ; orig_max_toks
    mov     [rsp + 32], rdi             ; text
    mov     r12, rsi                    ; full byte len
    mov     rdi, rsi
    shl     rdi, 2                      ; scratch_bytes = len * 4
    mov     [rsp + 24], rdi
    call    sys_mmap_anon
    cmp     rax, -4095
    jae     .mmap_fallback
    mov     [rsp + 16], rax             ; scratch_ptr
    mov     rdi, [rsp + 32]             ; restore text
    mov     rsi, r12                    ; full byte len
    mov     rdx, rax                    ; run BPE inside scratch buffer
    jmp     .len_ok
.mmap_fallback:
    mov     rdi, [rsp + 32]
    mov     rdx, [rsp + 0]
    mov     rsi, [rsp + 8]              ; OOM fallback: clamp to max_toks
%else
    cmp     rsi, rcx
    jbe     .len_ok
    mov     rsi, rcx
%endif
.len_ok:
    test    rsi, rsi
    jz      .ret_zero

    lea     r12, [rel g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[524288]
    mov     r14, [r12 + CTX_HT_MASK]    ; 524287
    mov     r15, rdx                    ; out_toks
    mov     rbx, rsi                    ; n = len

    ; Step 1: map each raw UTF-8 byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx*4]
    mov     [r15 + rax*4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
    cmp     rbx, 2
    jb      .done

    mov     ebp, HT_EMPTY_RANK          ; best_rank = 0xFFFFFFFF
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     r11, [rbx - 1]              ; limit = n - 1
    xor     ecx, ecx                    ; i = 0
    mov     rsi, FIB_MULT_64            ; Fibonacci multiplier
.scan_lp:
    cmp     rcx, r11
    jae     .scan_done

    ; key = ((uint64)toks[i] << 32) | toks[i + 1]
    mov     eax, [r15 + rcx*4]
    shl     rax, 32
    mov     edx, [r15 + rcx*4 + 4]
    or      rax, rdx                    ; rax = key

    ; slot = (key * FIB_MULT_64) >> 45
    mov     rdx, rax
    imul    rdx, rsi
    shr     rdx, HT_SHIFT

.probe_lp:
    mov     rdi, rdx
    shl     rdi, 4                      ; slot * 16 bytes
    mov     r8d, [r13 + rdi + HT_RANK]
    cmp     r8d, HT_EMPTY_RANK
    je      .scan_next                  ; empty slot -> pair not in merge table
    cmp     [r13 + rdi + HT_KEY], rax
    je      .found_pair
    inc     rdx
    and     rdx, r14                    ; (slot + 1) & ht_mask
    jmp     .probe_lp

.found_pair:
    cmp     r8d, ebp                    ; rank < best_rank?
    jae     .scan_next
    mov     ebp, r8d
    mov     r9, rcx
    mov     r10d, [r13 + rdi + HT_MERGED]

.scan_next:
    inc     rcx
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found!

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9*4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx*4 + 4]
    mov     [r15 + rcx*4], eax
    inc     rcx
    jmp     .shift_lp
.shift_done:
    dec     rbx
    jmp     .bpe_loop

.ret_zero:
    xor     eax, eax
    jmp     .exit
.done:
%ifndef BARE_METAL
    mov     r12, [rsp + 16]
    test    r12, r12
    jz      .done_fast
    mov     rax, [rsp + 8]              ; orig_max_toks
    cmp     rbx, rax
    cmova   rbx, rax                    ; n_copy = min(merged_tokens, orig_max_toks)
    cld
    mov     rdi, [rsp + 0]              ; orig_out_toks
    mov     rsi, r12                    ; scratch_ptr
    mov     rcx, rbx
    rep     movsd
    mov     rdi, r12
    mov     rsi, [rsp + 24]             ; scratch_bytes
    mov     eax, SYS_munmap
    syscall
.done_fast:
%endif
    mov     rax, rbx
.exit:
%ifndef BARE_METAL
    add     rsp, 40
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; Returns total number of tokens written to out_toks.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     rbx, r8                     ; think_mode

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_bpe
    jmp     .done

.chat_mode:
%ifdef QWEN35
    ; Template ids come from g_ctx (header-driven; Qwen3 legacy ids when the header fields are 0)
    lea     r15, [rel g_ctx]            ; raw_mode no longer needed
%endif
    ; Prefix: <|im_start|> user \n  (3 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + 0], edx
    mov     edx, [r15 + CTX_TOK_USER]
    mov     [r13 + 4], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + 8], edx
%else
    mov     dword [r13 + 0], TOK_IM_START
    mov     dword [r13 + 4], TOK_USER
    mov     dword [r13 + 8], TOK_NL
%endif

    ; Encode user message into out_toks + 3
    mov     rdi, r12
    mov     rsi, rax
    lea     rdx, [r13 + 12]
    lea     rcx, [r14 - 16]
    call    tok_encode_bpe
    lea     rcx, [rax + 3]              ; current count

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_END]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_ASSISTANT]
    mov     [r13 + rcx*4 + 12], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 16], edx
%else
    mov     dword [r13 + rcx*4 + 0],  TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  TOK_NL
    mov     dword [r13 + rcx*4 + 8],  TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], TOK_NL
%endif
    add     rcx, 5

%ifdef QWEN35
    ; think_mode == 0: empty think block <think>\n\n</think>\n\n (4 tokens), both families.
    ; think_mode == 1: Qwen3.5 appends "<think>\n" (2 tokens); Qwen3 appends nothing.
%else
    ; If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
%endif
    test    rbx, rbx
%ifdef QWEN35
    jnz     .think_on
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_THINK_END]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 12], edx
%else
    jnz     .ret_cnt
    mov     dword [r13 + rcx*4 + 0],  TOK_THINK_START
    mov     dword [r13 + rcx*4 + 4],  TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  TOK_THINK_END
    mov     dword [r13 + rcx*4 + 12], TOK_NL2
%endif
    add     rcx, 4
%ifdef QWEN35
    jmp     .ret_cnt
.think_on:
    cmp     qword [r15 + CTX_TPL_THINK_NL], 0
    je      .ret_cnt
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    add     rcx, 2
%endif

.ret_cnt:
    mov     rax, rcx
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    sub     r8, rdx                     ; byte length
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

; ----------------------------------------------------------------------------
; uint32 tok_decode_to_buf(uint32 token_id [edi], uint8 *dst [rsi], uint32 dst_cap [edx])
;   Copies raw UTF-8 token bytes into dst (clamped to dst_cap).
;   Returns eax = bytes copied (0 if token_id >= vocab_size or empty).
;   ABI-compatible with http_openai.inc HCFG_ON_DETOKENIZE (ignores rcx user_data).
; ----------------------------------------------------------------------------
tok_decode_to_buf:
    mov     eax, edi                    ; zero-extend u32 token_id
    lea     r9, [rel g_ctx]
    cmp     rax, [r9 + CTX_VOCAB_SIZE]
    jae     .tdb_zero
    test    rsi, rsi
    jz      .tdb_zero
    test    edx, edx
    jz      .tdb_zero
    mov     r10, [r9 + CTX_TOK_OFFS_PTR]
    test    r10, r10
    jz      .tdb_zero
    mov     r8d, [r10 + rax*4]          ; start offset
    mov     ecx, [r10 + rax*4 + 4]      ; end offset
    sub     ecx, r8d                    ; byte length
    jbe     .tdb_zero
    cmp     ecx, edx
    jbe     .tdb_len_ok
    mov     ecx, edx
.tdb_len_ok:
    mov     eax, ecx                    ; return value = copied bytes
    mov     r10, [r9 + CTX_TOK_BYTES_PTR]
    add     r10, r8
    xor     r8d, r8d
.tdb_cp:
    cmp     r8d, ecx
    jae     .tdb_done
    movzx   r9d, byte [r10 + r8]
    mov     [rsi + r8], r9b
    inc     r8d
    jmp     .tdb_cp
.tdb_done:
    ret
.tdb_zero:
    xor     eax, eax
    ret

%ifndef BARE_METAL
section .bss
alignb 8
g_tok_pretok:   resq 1                  ; 1 = --pretok (default 0)
%endif
