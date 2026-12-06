; Build the shared byte-BPE decoder and ranked merge table from GGUF strings.
bits 64
default rel
%include "constants.inc"
extern gg_add_bos, gg_bos
extern gg_tokens, gg_types, gg_merges, gg_arch, g_ctx
extern sys_mmap_anon, tok_encode_bpe, str_len
global gg_tokenizer_init, gg_encode_prompt, gg_im_end, gg_newline
global gg_im_start, gg_tok_think_open, gg_tok_think_close, gg_tok_tool_open, gg_tok_tool_close
global gg_lookup_token
section .bss
word_index: resd 524288
word_ptr: resq 262144
byte_ids: resd 256
byte_unicode: resw 512
merge_scratch: resb 65536
merge_table: resq 1
special_ids: resd 1024
special_count: resd 1
special_initial: resb 256
gg_im_end: resd 1
gg_newline: resd 1
gg_im_start: resd 1
gg_tok_think_open: resd 1
gg_tok_think_close: resd 1
gg_tok_tool_open: resd 1
gg_tok_tool_close: resd 1
section .rodata
eot: db "<|endoftext|>"
llama_end: db "<|eot_id|>"
llama_prefix: db "<|start_header_id|>user<|end_header_id|>",10,10,0
llama_suffix: db "<|eot_id|><|start_header_id|>assistant<|end_header_id|>",10,10,0
im_end: db "<|im_end|>"
im_start_tok: db "<|im_start|>"
tok_think_open_s: db "<think>"
tok_think_close_s: db "</think>"
tok_tool_open_s: db "<tool_call>"
tok_tool_close_s: db "</tool_call>"
prefix: db "<|im_start|>user",10,0
suffix: db "<|im_end|>",10,"<|im_start|>assistant",10,0
think: db "<think>",10,10,"</think>",10,10,0
section .text
; Lookup a raw tokenizer spelling. Returns its ID or -1 plus the empty
; hash slot in r8. Entries in the index hold id + 1.
word_find:
    mov r9, rsi
    mov r10, rcx
    mov eax, 2166136261
.hash:
    test rcx, rcx
    jz .probe
    movzx edx, byte [rsi]
    xor eax, edx
    imul eax, 16777619
    inc rsi
    dec rcx
    jmp .hash
.probe:
    and eax, 524287
    lea r8, [word_index+rax*4]
    mov edx, [r8]
    test edx, edx
    jz .miss
    dec edx
    mov rdi, [word_ptr+rdx*8]
    cmp [rdi], r10
    jne .next
    add rdi, 8
    mov rsi, r9
    mov rcx, r10
    repe cmpsb
    je .hit
.next:
    inc eax
    jmp .probe
.hit:
    mov eax, edx
    ret
.miss:
    mov eax, -1
    ret

; int32_t gg_lookup_token(const char *str [rdi], uint64_t len [rsi]) -> eax (token_id or -1)
gg_lookup_token:
    mov rcx, rsi
    mov rsi, rdi
    jmp word_find

gg_tokenizer_init:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    lea rbp, [g_ctx]
    mov edi, 524288*16
    call sys_mmap_anon
    test rax, rax
    js .fail
    mov [merge_table], rax
    mov [rbp+CTX_HT_PTR], rax
    mov qword [rbp+CTX_HT_MASK], 524287
    mov rdi, rax
    mov rax, -1
    mov ecx, 524288*2
    rep stosq
    lea rdi, [byte_unicode]
    mov eax, -1
    mov ecx, 256
    rep stosd
    lea rdi, [byte_ids]
    mov ecx, 256
    rep stosd
    xor ecx, ecx
    mov edx, 256
.alphabet:
    mov eax, ecx
    cmp ecx, 33
    jb .remap
    cmp ecx, 126
    jbe .mapped
    cmp ecx, 161
    jb .remap
    cmp ecx, 172
    jbe .mapped
    cmp ecx, 174
    jb .remap
    jmp .mapped
.remap:
    mov eax, edx
    inc edx
.mapped:
    mov [byte_unicode+rax*2], cx
    inc ecx
    cmp ecx, 256
    jb .alphabet
    lea rax, [byte_ids]
    mov [rbp+CTX_B2T_PTR], rax
    mov r13, [gg_tokens]
    mov r14, [r13]
    add r13, 8
    mov r12, r13
    xor ebx, ebx
.index:
    cmp rbx, r14
    jae .allocate
    mov rcx, [r12]
    cmp rcx, 65535
    ja .fail
    mov [word_ptr+rbx*8], r12
    lea rsi, [r12+8]
    call word_find
    test eax, eax
    jns .duplicate
    lea eax, [ebx+1]
    mov [r8], eax
.duplicate:
    mov rax, [r12]
    lea r12, [r12+rax+8]
    inc rbx
    jmp .index
.allocate:
    mov rdi, r12
    sub rdi, r13
    mov eax, 0xffffffff
    cmp rdi, rax
    ja .fail
    lea rdi, [rdi+r14*4+4]
    call sys_mmap_anon
    test rax, rax
    js .fail
    mov [rbp+CTX_TOK_OFFS_PTR], rax
    lea r15, [rax+r14*4+4]
    mov [rbp+CTX_TOK_BYTES_PTR], r15
    xor ebx, ebx
.decode:
    mov rax, r15
    sub rax, [rbp+CTX_TOK_BYTES_PTR]
    mov rdi, [rbp+CTX_TOK_OFFS_PTR]
    mov [rdi+rbx*4], eax
    cmp rbx, r14
    jae .merge_init
    mov rsi, [word_ptr+rbx*8]
    mov rcx, [rsi]
    add rsi, 8
    mov rdi, [gg_types]
    cmp dword [rdi+8+rbx*4], 1
    je .normal
    cmp dword [rdi+8+rbx*4], 3
    je .special
    cmp dword [rdi+8+rbx*4], 4
    jne .literal
.special:
    test rcx, rcx
    jz .fail
    movzx eax, byte [rsi]
    mov byte [special_initial+rax], 1
    mov eax, [special_count]
    cmp eax, 1024
    jae .fail
    mov [special_ids+rax*4], ebx
    inc dword [special_count]
.literal:
    mov rdi, r15
    rep movsb
    mov r15, rdi
    jmp .next_token
.normal:
    mov r12, r15
    lea r8, [rsi+rcx]
.byte:
    cmp rsi, r8
    jae .decoded
    lodsb
    movzx eax, al
    cmp eax, 128
    jb .codepoint
    cmp eax, 0xc2
    jb .fail
    cmp eax, 0xc7
    ja .fail
    cmp rsi, r8
    jae .fail
    and eax, 31
    shl eax, 6
    movzx edx, byte [rsi]
    inc rsi
    sub edx, 128
    cmp edx, 63
    ja .fail
    or eax, edx
.codepoint:
    movzx edx, word [byte_unicode+rax*2]
    cmp edx, 255
    ja .fail
    mov [r15], dl
    inc r15
    jmp .byte
.decoded:
    lea rax, [r12+1]
    cmp rax, r15
    jne .next_token
    movzx eax, byte [r12]
    mov [byte_ids+rax*4], ebx
.next_token:
    inc rbx
    jmp .decode
.merge_init:
    lea rdi, [byte_ids]
    mov ecx, 256
    mov eax, -1
    repne scasd
    je .fail
    mov eax, [byte_ids+4*10]
    mov [gg_newline], eax
    lea rsi, [eot]
    mov ecx, 13
    call word_find
    test eax, eax
    js .end_id
    mov [rbp+CTX_EOS_2], rax
.end_id:
    lea rsi, [im_end]
    cmp qword [gg_arch], 1
    lea rax, [llama_end]
    cmove rsi, rax
    mov ecx, 10
    call word_find
    mov [gg_im_end], eax
    test eax, eax
    js .sp_extra
    mov [rbp+CTX_EOS_1], rax
.sp_extra:
    lea rsi, [im_start_tok]
    mov ecx, 12
    call word_find
    mov [gg_im_start], eax
    lea rsi, [tok_think_open_s]
    mov ecx, 7
    call word_find
    mov [gg_tok_think_open], eax
    lea rsi, [tok_think_close_s]
    mov ecx, 8
    call word_find
    mov [gg_tok_think_close], eax
    lea rsi, [tok_tool_open_s]
    mov ecx, 11
    call word_find
    mov [gg_tok_tool_open], eax
    lea rsi, [tok_tool_close_s]
    mov ecx, 12
    call word_find
    mov [gg_tok_tool_close], eax
    mov r12, [gg_merges]
    mov r14, [r12]
    add r12, 8
    xor ebx, ebx
.merge:
    cmp rbx, r14
    jae .success
    mov rcx, [r12]
    cmp rcx, 65535
    ja .fail
    lea rsi, [r12+8]
    lea r12, [rsi+rcx]
    mov rdi, rsi
    mov al,' '
    repne scasb
    jne .fail
    mov r13, rdi
    sub rdi, rsi
    lea rcx, [rdi-1]
    call word_find
    test eax, eax
    js .fail
    mov r15d, eax
    mov rsi, r13
    mov rcx, r12
    sub rcx, rsi
    call word_find
    test eax, eax
    js .fail
    mov edx, eax
    mov rdi, [word_ptr+r15*8]
    mov rcx, [rdi]
    lea rsi, [rdi+8]
    lea rdi, [merge_scratch]
    rep movsb
    mov rsi, r13
    mov rcx, r12
    sub rcx, rsi
    rep movsb
    shl r15, 32
    or r15, rdx
    lea rsi, [merge_scratch]
    mov rcx, rdi
    sub rcx, rsi
    call word_find
    test eax, eax
    js .fail
    mov rdx, FIB_MULT_64
    imul rdx, r15
    shr rdx, HT_SHIFT
    mov rdi, [merge_table]
.insert:
    mov rcx, rdx
    shl rcx, 4
    cmp dword [rdi+rcx+HT_RANK], HT_EMPTY_RANK
    je .store
    inc edx
    and edx, 524287
    jmp .insert
.store:
    mov [rdi+rcx+HT_KEY], r15
    mov [rdi+rcx+HT_MERGED], eax
    mov [rdi+rcx+HT_RANK], ebx
    inc rbx
    jmp .merge
.success:
    xor eax, eax
    jmp .ret
.fail:
    mov eax, -1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; Same argument order as tok_build_chat_prompt. A negative result indicates
; insufficient capacity. Split at registered special tokens before byte BPE.
gg_encode_prompt:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi
    mov r12, rsi
    mov r13, rdx
    mov r14, r8
    mov r15, rcx
    mov rbp, r12
    test r9, r9
    jz .format
    cmp dword [gg_add_bos], 0
    je .format
    test r13, r13
    jz .full
    mov eax, [gg_bos]
    mov [r12], eax
    add r12, 4
    dec r13
.format:
    test rcx, rcx
    jnz .user
    lea rdi, [prefix]
    lea rax, [llama_prefix]
    cmp qword [gg_arch], 1
    cmove rdi, rax
    call encode_segments
    jc .full
.user:
    mov rdi, rbx
    call encode_segments
    jc .full
    test r15, r15
    jnz .done
    lea rdi, [suffix]
    lea rax, [llama_suffix]
    cmp qword [gg_arch], 1
    cmove rdi, rax
    call encode_segments
    jc .full
    test r14, r14
    jnz .done
    cmp qword [gg_arch], 3
    jne .done
    lea rdi, [think]
    call encode_segments
    jc .full
.done:
    mov rax, r12
    sub rax, rbp
    shr rax, 2
    jmp .exit
.full:
    mov rax, -1
.exit:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

encode_segments:
    push rbx
    push rbp
    push r14
    push r15
    mov rbx, rdi
    call str_len
    lea rbp, [rbx+rax]
    mov r14, rbx
.scan:
    cmp rbx, rbp
    jae .tail
    movzx eax, byte [rbx]
    cmp byte [special_initial+rax], 1
    jne .advance
    xor r15d, r15d
.special:
    cmp r15d, [special_count]
    jae .advance
    mov eax, [special_ids+r15*4]
    mov rsi, [word_ptr+rax*8]
    mov rcx, [rsi]
    test rcx, rcx
    jz .next
    lea rdi, [rbx+rcx]
    cmp rdi, rbp
    ja .next
    add rsi, 8
    mov rdi, rbx
    repe cmpsb
    je .matched
.next:
    inc r15d
    jmp .special
.matched:
    call .plain
    jc .ret
    test r13, r13
    jz .overflow
    mov eax, [special_ids+r15*4]
    mov [r12], eax
    add r12, 4
    dec r13
    mov rsi, [word_ptr+rax*8]
    add rbx, [rsi]
    mov r14, rbx
    jmp .scan
.advance:
    inc rbx
    jmp .scan
.overflow:
    stc
    jmp .ret
.tail:
    call .plain
.ret:
    pop r15
    pop r14
    pop rbp
    pop rbx
    ret
.plain:
    mov rsi, rbx
    sub rsi, r14
    jz .ok
    mov rdi, r14
    call gg_encode_plain
    test rax, rax
    js .full
    lea r12, [r12+rax*4]
    sub r13, rax
.ok:
    clc
    ret
.full:
    stc
    ret

%include "pretokenizer.inc"
