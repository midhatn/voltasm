; ============================================================================
; pretok.asm — the pre-tokenizer of the Qwen tokenizers (--pretok)
;
; The reference tokenizer cuts the text into pieces before byte-level BPE,
; with the regular expression (tokenizer.json, "pre_tokenizer")
;
;   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
;   | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
;
; and merges never cross a piece. Without this step code, indentation and
; digits can get other token ids than the reference gives.
;
;   pretok_next(rdi text, rsi length > 0) -> rax = bytes of the first piece
;
; is that expression matched at the start of the text: the alternatives in
; order, each as far as a backtracking matcher takes it. Every position
; matches some alternative, so the pieces tile the text. Character classes
; are the tables of unicode.inc (the reference's own). Text is UTF-8; a byte
; that starts no valid sequence is a character of its own, in no class. The
; reference also normalizes to NFC and takes special tokens out of the text
; first; this does neither. Scalar code only (no SSE / AVX), so it is the
; same in the default, AVX1=1 and FAST_Q8=0 builds.
; ============================================================================

bits 64
default rel

%define C_OTHER     0
%define C_LETTER    1
%define C_NUMBER    2
%define C_SPACE     3                   ; whitespace other than CR, LF
%define C_NL        4                   ; CR, LF

section .text

global pretok_next

; ----------------------------------------------------------------------------
; pt_class(rdi p, rsi end; p < end) -> rax = class of the character at p,
; rdx = its bytes. Leaf; clobbers rcx, r8-r11.
; ----------------------------------------------------------------------------
pt_class:
    movzx   r9d, byte [rdi]
    mov     edx, 1                      ; bytes
    cmp     r9d, 0x80
    jb      .ascii
    mov     r8, rsi
    sub     r8, rdi                     ; bytes available
    mov     eax, r9d
    and     eax, 0xE0
    cmp     eax, 0xC0
    jne     .three
    cmp     r8, 2
    jb      .other
    movzx   ecx, byte [rdi + 1]
    mov     eax, ecx
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    and     r9d, 0x1F
    and     ecx, 0x3F
    shl     r9d, 6
    or      r9d, ecx
    cmp     r9d, 0x80                   ; overlong
    jb      .other
    mov     edx, 2
    jmp     .tables
.three:
    mov     eax, r9d
    and     eax, 0xF0
    cmp     eax, 0xE0
    jne     .four
    cmp     r8, 3
    jb      .other
    movzx   ecx, byte [rdi + 1]
    movzx   r10d, byte [rdi + 2]
    mov     eax, ecx
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    mov     eax, r10d
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    and     r9d, 0x0F
    and     ecx, 0x3F
    and     r10d, 0x3F
    shl     r9d, 6
    or      r9d, ecx
    shl     r9d, 6
    or      r9d, r10d
    cmp     r9d, 0x800
    jb      .other
    mov     edx, 3
    jmp     .tables
.four:
    mov     eax, r9d
    and     eax, 0xF8
    cmp     eax, 0xF0
    jne     .other
    cmp     r8, 4
    jb      .other
    movzx   ecx, byte [rdi + 1]
    movzx   r10d, byte [rdi + 2]
    movzx   r11d, byte [rdi + 3]
    mov     eax, ecx
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    mov     eax, r10d
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    mov     eax, r11d
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .other
    and     r9d, 0x07
    and     ecx, 0x3F
    and     r10d, 0x3F
    and     r11d, 0x3F
    shl     r9d, 6
    or      r9d, ecx
    shl     r9d, 6
    or      r9d, r10d
    shl     r9d, 6
    or      r9d, r11d
    cmp     r9d, 0x10000
    jb      .other
    mov     edx, 4
    jmp     .tables
.ascii:
    cmp     r9d, 10
    je      .nl
    cmp     r9d, 13
    je      .nl
    lea     eax, [r9 - 9]               ; \t \v \f (\n, \r are gone) and the space
    cmp     eax, 4
    jbe     .space
    cmp     r9d, ' '
    je      .space
    mov     eax, r9d
    or      eax, 0x20
    sub     eax, 'a'
    cmp     eax, 25
    jbe     .letter
    lea     eax, [r9 - '0']
    cmp     eax, 9
    jbe     .number
.other:
    xor     eax, eax                    ; C_OTHER
    ret
.nl:
    mov     eax, C_NL
    ret
.space:
    mov     eax, C_SPACE
    ret
.letter:
    mov     eax, C_LETTER
    ret
.number:
    mov     eax, C_NUMBER
    ret
.tables:                                ; r9d = code point >= 0x80, rdx = bytes
    lea     r10, [rel uc_letter]
    lea     r11, [rel uc_letter_end]
    call    pt_in
    jc      .letter
    lea     r10, [rel uc_number]
    lea     r11, [rel uc_number_end]
    call    pt_in
    jc      .number
    lea     r10, [rel uc_space]
    lea     r11, [rel uc_space_end]
    call    pt_in
    jc      .space
    jmp     .other

; pt_in(r9d code point, r10 table, r11 its end) -> CF = 1 if a range holds it.
; Binary search over {first, last} pairs. Clobbers rcx, r8, r11.
pt_in:
    sub     r11, r10
    shr     r11, 3                      ; ranges: [0, r11)
    xor     ecx, ecx                    ; lo
.lp:
    cmp     rcx, r11
    jae     .no
    lea     r8, [rcx + r11]
    shr     r8, 1
    cmp     r9d, [r10 + r8*8]
    jb      .left
    cmp     r9d, [r10 + r8*8 + 4]
    jbe     .yes
    lea     rcx, [r8 + 1]
    jmp     .lp
.left:
    mov     r11, r8
    jmp     .lp
.no:
    clc
    ret
.yes:
    stc
    ret

; ----------------------------------------------------------------------------
; uint64 pretok_next(const uint8 *text, uint64 len)
; rbx = text, rbp = end, r12 = class of the first character, r13 = its bytes,
; r14 = cursor, r15 = scratch position.
; ----------------------------------------------------------------------------
pretok_next:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    lea     rbp, [rdi + rsi]

    ; (?i:'s|'t|'re|'ve|'m|'ll|'d)
    cmp     byte [rbx], 0x27
    jne     .word
    cmp     rsi, 2
    jb      .word
    movzx   ecx, byte [rbx + 1]
    or      ecx, 0x20
    mov     eax, 2
    cmp     ecx, 's'
    je      .ret
    cmp     ecx, 't'
    je      .ret
    cmp     rsi, 3
    jb      .c_m
    movzx   edx, byte [rbx + 2]
    or      edx, 0x20
    mov     eax, 3
    cmp     ecx, 'r'
    jne     .c_v
    cmp     edx, 'e'
    je      .ret
.c_v:
    cmp     ecx, 'v'
    jne     .c_m
    cmp     edx, 'e'
    je      .ret
.c_m:
    mov     eax, 2
    cmp     ecx, 'm'
    je      .ret
    cmp     rsi, 3
    jb      .c_d
    mov     eax, 3
    cmp     ecx, 'l'
    jne     .c_d
    cmp     edx, 'l'
    je      .ret
.c_d:
    mov     eax, 2
    cmp     ecx, 'd'
    je      .ret

.word:
    mov     rdi, rbx
    mov     rsi, rbp
    call    pt_class
    mov     r12, rax
    mov     r13, rdx
    ; [^\r\n\p{L}\p{N}]?\p{L}+
    mov     r14, rbx
    cmp     r12, C_LETTER
    je      .letters
    cmp     r12, C_OTHER
    je      .lead
    cmp     r12, C_SPACE
    jne     .number
.lead:
    lea     r14, [rbx + r13]            ; one character that is no letter, number, CR or LF
    cmp     r14, rbp
    jae     .number
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, C_LETTER
    jne     .number
.letters:
    cmp     r14, rbp
    jae     .letters_done
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, C_LETTER
    jne     .letters_done
    add     r14, rdx
    jmp     .letters
.letters_done:
    mov     rax, r14
    sub     rax, rbx
    jmp     .ret

.number:                                ; \p{N}
    mov     rax, r13
    cmp     r12, C_NUMBER
    je      .ret

    ;  ?[^\s\p{L}\p{N}]+[\r\n]*
    mov     r14, rbx
    cmp     byte [rbx], ' '
    jne     .punct
    inc     r14
.punct:
    mov     r15, r14                    ; start of the run
.punct_lp:
    cmp     r14, rbp
    jae     .punct_end
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    test    rax, rax
    jnz     .punct_end
    add     r14, rdx
    jmp     .punct_lp
.punct_end:
    cmp     r14, r15
    je      .space                      ; no such character: not this alternative
.punct_nl:
    cmp     r14, rbp
    jae     .punct_done
    mov     al, [r14]
    cmp     al, 10
    je      .punct_nl1
    cmp     al, 13
    jne     .punct_done
.punct_nl1:
    inc     r14
    jmp     .punct_nl
.punct_done:
    mov     rax, r14
    sub     rax, rbx
    jmp     .ret

.space:
    ; The first character is whitespace. Over the whole run of it:
    ;   \s*[\r\n]+   up to the last CR / LF of the run, if it has one
    ;   \s+(?!\S)    else all of it at the end of the text, or all but
    ;                its last character when two or more
    ;   \s+          else the one character
    mov     r14, rbx
    xor     r15d, r15d                  ; end of the last CR / LF
    xor     r12d, r12d                  ; start of the last character
.space_lp:
    cmp     r14, rbp
    jae     .space_end
    mov     rdi, r14
    mov     rsi, rbp
    call    pt_class
    cmp     rax, C_SPACE
    jb      .space_end
    mov     r12, r14
    add     r14, rdx
    cmp     rax, C_NL
    jne     .space_lp
    mov     r15, r14
    jmp     .space_lp
.space_end:
    mov     rax, r15
    sub     rax, rbx
    test    r15, r15
    jnz     .ret
    mov     rax, r14
    sub     rax, rbx
    cmp     r14, rbp
    jae     .ret
    cmp     r12, rbx
    je      .ret
    mov     rax, r12
    sub     rax, rbx
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata

%include "unicode.inc"
