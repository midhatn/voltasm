; Qwen byte-level BPE pretokenizer. Unicode categories are stored as sorted
; runs, so a multi-byte letter or digit is classified as one code point.
section .rodata
align 4
unicode_runs:
%include "unicode_categories.inc"
unicode_end:
section .bss
piece_ids: resd 32768
section .text
; classify(rdi, rsi=end) -> eax class, rdx=next. Newline=4, white=3,
; number=2, letter=1, punctuation/other=0, end=5.
classify:
    mov rdx, rdi
    mov eax, 5
    cmp rdi, rsi
    jae .ret
    movzx eax, byte [rdx]
    inc rdx
    cmp eax, 128
    jb .search
    mov ecx, 1
    cmp eax, 224
    jb .two
    inc ecx
    cmp eax, 240
    jb .three
    inc ecx
    and eax, 7
    jmp .cont
.three:
    and eax, 15
    jmp .cont
.two:
    and eax, 31
.cont:
    cmp rdx, rsi
    jae .other
    movzx r8d, byte [rdx]
    sub r8d, 128
    cmp r8d, 63
    ja .other
    shl eax, 6
    or eax, r8d
    inc rdx
    dec ecx
    jnz .cont
.search:
    shl eax, 3
    or eax, 7
    xor ecx, ecx
    mov r8d,(unicode_end-unicode_runs)/4
.find:
    lea r9d, [ecx+r8d]
    shr r9d, 1
    cmp r9d, ecx
    je .found
    cmp eax, [unicode_runs+r9*4]
    jb .lower
    mov ecx, r9d
    jmp .find
.lower:
    mov r8d, r9d
    jmp .find
.found:
    mov eax, [unicode_runs+rcx*4]
    and eax, 7
    ret
.other:
    xor eax, eax
.ret:
    ret

; Inputs: rdi=text, rsi=length, r12=output, r13=capacity.
gg_encode_plain:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24
    mov rbp, rdi
    lea rbx, [rdi+rsi]
    mov [rsp], r12
    mov qword [rsp+16], 0
    cmp rsi, 32768
    ja .large
    lea rax, [piece_ids]
    jmp .scratch
.large:
    lea rdi, [rsi*4]
    mov [rsp+16], rdi
    call sys_mmap_anon
    test rax, rax
    js .no_memory
.scratch:
    mov [rsp+8], rax
.loop:
    cmp rbp, rbx
    jae .done
    mov rdi, rbp
    mov rsi, rbx
    cmp byte [rbp], 39
    jne .class
    lea rax, [rbp+2]
    cmp rax, rbx
    ja .class
    movzx ecx, byte [rbp+1]
    or cl, 32
    cmp cl,'s'
    je .contraction
    cmp cl,'m'
    je .contraction
    cmp cl,'t'
    je .contraction
    cmp cl,'d'
    je .contraction
    cmp rax, rbx
    jae .class
    movzx ecx, word [rbp+1]
    or ecx, 0x2020
    inc rax
    cmp cx,'ll'
    je .contraction
    cmp cx,'re'
    je .contraction
    cmp cx,'ve'
    jne .class
.contraction:
    mov r14, rax
    jmp .emit
.class:
    call classify
    mov r15d, eax
    mov r14, rdx
    cmp eax, 1
    je .letters
    cmp eax, 2
    je .numbers
    cmp eax, 4
    je .white
    mov rdi, r14
    call classify
    cmp eax, 1
    jne .not_letter
    mov r14, rdx
.letters:
    mov rdi, r14
    call classify
    cmp eax, 1
    jne .emit
    mov r14, rdx
    jmp .letters
.numbers:
    cmp qword [gg_arch], 1
    jne .emit
    mov r15d, 2
.more_num:
    mov rdi, r14
    call classify
    cmp eax, 2
    jne .emit
    mov r14, rdx
    dec r15d
    jnz .more_num
    jmp .emit
.not_letter:
    test r15d, r15d
    jz .punct
    cmp byte [rbp],' '
    jne .white
    test eax, eax
    jnz .white
    mov r14, rdx
.punct:
    mov rdi, r14
    call classify
    test eax, eax
    jnz .eol
    mov r14, rdx
    jmp .punct
.eol:
    cmp eax, 4
    jne .emit
    mov r14, rdx
    mov rdi, r14
    call classify
    jmp .eol
.white:
    xor r10d, r10d
    mov rdi, rbp
.white_loop:
    call classify
    cmp eax, 4
    jne .space
    mov r10, rdx
    jmp .consume
.space:
    cmp eax, 3
    jne .white_end
.consume:
    mov r11, rdi
    mov rdi, rdx
    jmp .white_loop
.white_end:
    mov r14, rdi
    test r10, r10
    cmovnz r14, r10
    jnz .emit
    cmp rdi, rbx
    je .emit
    cmp r11, rbp
    cmova r14, r11
.emit:
    mov rdi, rbp
    mov rsi, r14
    sub rsi, rbp
    mov rcx, rsi
    mov rdx, [rsp+8]
    call tok_encode_bpe
    cmp rax, r13
    ja .error
    sub r13, rax
    mov rsi, [rsp+8]
    mov rdi, r12
    mov rcx, rax
    rep movsd
    mov r12, rdi
    mov rbp, r14
    jmp .loop
.done:
    mov rbx, r12
    sub rbx, [rsp]
    shr rbx, 2
    jmp .release
.no_memory:
    mov qword [rsp+16], 0
.error:
    mov rbx, -1
.release:
    mov rsi, [rsp+16]
    test rsi, rsi
    jz .ret
    mov rdi, [rsp+8]
    mov eax, SYS_munmap
    syscall
.ret:
    mov rax, rbx
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
