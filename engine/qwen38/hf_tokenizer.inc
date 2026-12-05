; ============================================================================
; hf_tokenizer.inc - Pure x86-64 NASM Hugging Face BPE Tokenizer Loader
;   Loads <dir>/vocab.json + <dir>/tokenizer_config.json + <dir>/merges.txt
;   directly into gg_tokens / gg_types / gg_merges and calls gg_tokenizer_init!
;   Zero libc. Zero heap. Raw Linux syscalls + sys_mmap_anon.
; ============================================================================

extern gg_tokens, gg_merges, gg_types, gg_bos, gg_add_bos, gg_arch, gg_tokenizer_init
extern sys_mmap_anon

%define HFT_VOCAB_N         248320
%define HFT_ARENA_BYTES     (16 << 20)
%define HFT_META_BYTES      (HFT_VOCAB_N * 8)          ; off(u32) + len(u32) per token
%define HFT_TMP_BYTES       (HFT_META_BYTES + HFT_ARENA_BYTES)

section .rodata
hft_s_vocab:    db "/vocab.json", 0
hft_s_tcfg:     db "/tokenizer_config.json", 0
hft_s_merges:   db "/merges.txt", 0
hft_s_atd:      db "added_tokens_decoder", 0
hft_s_content:  db "content", 0

section .bss
alignb 16
hft_path:       resb 1024
hft_stat:       resb 160
hft_key:        resb 256
hft_str_tmp:    resb 65536

section .text

; Internal: join dir [rsi] (stripping trailing '/') + rel [rdx] into hft_path
_hft_mkpath:
    lea     rdi, [rel hft_path]
    xor     ecx, ecx
.mp_d:
    mov     al, [rsi + rcx]
    test    al, al
    jz      .mp_trim
    cmp     ecx, 900
    jae     .mp_trim
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .mp_d
.mp_trim:
    cmp     ecx, 1
    jbe     .mp_r
    cmp     byte [rdi + rcx - 1], '/'
    jne     .mp_r
    dec     ecx
.mp_r:
    mov     al, [rdx]
    mov     [rdi + rcx], al
    test    al, al
    jz      .mp_done
    inc     rdx
    inc     ecx
    cmp     ecx, 1022
    jb      .mp_r
    mov     byte [rdi + rcx], 0
.mp_done:
    ret

; Internal: mmap RO hft_path -> rax=base (or -1), rdx=size, r8d=fd
_hft_mmap_ro:
    push    rbx
    mov     edi, -100                           ; AT_FDCWD
    lea     rsi, [rel hft_path]
    xor     edx, edx                            ; O_RDONLY
    xor     r10d, r10d
    mov     eax, 257                            ; SYS_openat
    syscall
    test    rax, rax
    js      .hm_err
    mov     ebx, eax
    mov     edi, ebx
    lea     rsi, [rel hft_stat]
    mov     eax, 5                              ; SYS_fstat
    syscall
    test    rax, rax
    js      .hm_cerr
    mov     rsi, [rel hft_stat + 48]            ; st_size
    test    rsi, rsi
    jz      .hm_cerr
    push    rsi
    xor     edi, edi
    mov     edx, 1                              ; PROT_READ
    mov     r10d, 2                             ; MAP_PRIVATE
    mov     r8d, ebx
    xor     r9d, r9d
    mov     eax, 9                              ; SYS_mmap
    syscall
    pop     rdx
    cmp     rax, -4095
    jae     .hm_cerr
    mov     r8d, ebx
    pop     rbx
    ret
.hm_cerr:
    mov     edi, ebx
    mov     eax, 3                              ; SYS_close
    syscall
.hm_err:
    mov     rax, -1
    pop     rbx
    ret

; Internal: decode 4 hex chars at [rbx..rbx+3] -> eax (0..0xFFFF) or -1
_hft_hex4:
    xor     eax, eax
    xor     ecx, ecx
.hx_lp:
    cmp     rbx, r15
    jae     .hx_err
    movzx   edx, byte [rbx]
    inc     rbx
    shl     eax, 4
    cmp     dl, '0'
    jb      .hx_err
    cmp     dl, '9'
    jbe     .hx_dig
    or      dl, 0x20
    cmp     dl, 'a'
    jb      .hx_err
    cmp     dl, 'f'
    ja      .hx_err
    sub     dl, 'a' - 10
    jmp     .hx_add
.hx_dig:
    sub     dl, '0'
.hx_add:
    or      eax, edx
    inc     ecx
    cmp     ecx, 4
    jb      .hx_lp
    ret
.hx_err:
    mov     eax, -1
    ret

; Internal: skip JSON whitespace (cursor=rbx, end=r15)
_hft_ws:
.ws:
    cmp     rbx, r15
    jae     .ws_d
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws_a
    cmp     al, 9
    je      .ws_a
    cmp     al, 10
    je      .ws_a
    cmp     al, 13
    je      .ws_a
    ret
.ws_a:
    inc     rbx
    jmp     .ws
.ws_d:
    ret

; Internal: parse JSON string (cursor=rbx, end=r15) into dst [rdi], cap [esi] -> rax=decoded_len (or -1)
; Decodes \", \\, \/, \b, \f, \n, \r, \t, and \uXXXX (including UTF-16 surrogate pairs) -> exact UTF-8!
_hft_jstr:
    call    _hft_ws
    cmp     rbx, r15
    jae     .js_err
    cmp     byte [rbx], '"'
    jne     .js_err
    inc     rbx
    xor     r9d, r9d                            ; out_len
.js_lp:
    cmp     rbx, r15
    jae     .js_err
    movzx   eax, byte [rbx]
    inc     rbx
    cmp     al, '"'
    je      .js_ok
    cmp     al, '\'
    jne     .js_put1
    cmp     rbx, r15
    jae     .js_err
    movzx   eax, byte [rbx]
    inc     rbx
    cmp     al, '"'
    je      .js_put1
    cmp     al, '\'
    je      .js_put1
    cmp     al, '/'
    je      .js_put1
    cmp     al, 'n'
    je      .js_nl
    cmp     al, 'r'
    je      .js_cr
    cmp     al, 't'
    je      .js_tab
    cmp     al, 'b'
    je      .js_bs
    cmp     al, 'f'
    je      .js_ff
    cmp     al, 'u'
    je      .js_u
    jmp     .js_put1
.js_nl: mov al, 10
    jmp     .js_put1
.js_cr: mov al, 13
    jmp     .js_put1
.js_tab: mov al, 9
    jmp     .js_put1
.js_bs: mov al, 8
    jmp     .js_put1
.js_ff: mov al, 12
    jmp     .js_put1
.js_u:
    call    _hft_hex4
    test    eax, eax
    js      .js_err
    ; Check high surrogate 0xD800..0xDBFF
    cmp     eax, 0xD800
    jb      .js_u_enc
    cmp     eax, 0xDBFF
    ja      .js_u_enc
    ; Check following \uXXXX low surrogate
    lea     rcx, [rbx + 6]
    cmp     rcx, r15
    ja      .js_u_enc
    cmp     byte [rbx], '\'
    jne     .js_u_enc
    cmp     byte [rbx + 1], 'u'
    jne     .js_u_enc
    push    rax
    add     rbx, 2
    call    _hft_hex4
    pop     rcx
    test    eax, eax
    js      .js_err
    sub     ecx, 0xD800
    shl     ecx, 10
    sub     eax, 0xDC00
    add     eax, ecx
    add     eax, 0x10000
.js_u_enc:
    cmp     eax, 0x80
    jb      .js_put1
    cmp     eax, 0x800
    jb      .js_u2
    cmp     eax, 0x10000
    jb      .js_u3
    ; 4-byte UTF-8
    lea     edx, [r9d + 4]
    cmp     edx, esi
    jae     .js_lp
    mov     ecx, eax
    shr     ecx, 18
    or      ecx, 0xF0
    mov     [rdi + r9], cl
    mov     ecx, eax
    shr     ecx, 12
    and     ecx, 0x3F
    or      ecx, 0x80
    mov     [rdi + r9 + 1], cl
    mov     ecx, eax
    shr     ecx, 6
    and     ecx, 0x3F
    or      ecx, 0x80
    mov     [rdi + r9 + 2], cl
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + r9 + 3], al
    add     r9d, 4
    jmp     .js_lp
.js_u2:
    lea     edx, [r9d + 2]
    cmp     edx, esi
    jae     .js_lp
    mov     ecx, eax
    shr     ecx, 6
    or      ecx, 0xC0
    mov     [rdi + r9], cl
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + r9 + 1], al
    add     r9d, 2
    jmp     .js_lp
.js_u3:
    lea     edx, [r9d + 3]
    cmp     edx, esi
    jae     .js_lp
    mov     ecx, eax
    shr     ecx, 12
    or      ecx, 0xE0
    mov     [rdi + r9], cl
    mov     ecx, eax
    shr     ecx, 6
    and     ecx, 0x3F
    or      ecx, 0x80
    mov     [rdi + r9 + 1], cl
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + r9 + 2], al
    add     r9d, 3
    jmp     .js_lp
.js_put1:
    lea     edx, [r9d + 1]
    cmp     edx, esi
    jae     .js_lp
    mov     [rdi + r9], al
    inc     r9d
    jmp     .js_lp
.js_ok:
    mov     byte [rdi + r9], 0
    mov     eax, r9d
    ret
.js_err:
    mov     rax, -1
    ret

; Internal: parse unsigned int at rbx -> rax, rdx=0 ok / -1 err
_hft_u64:
    call    _hft_ws
    cmp     rbx, r15
    jae     .hu_err
    movzx   ecx, byte [rbx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .hu_err
    xor     eax, eax
.hu_lp:
    cmp     rbx, r15
    jae     .hu_ok
    movzx   ecx, byte [rbx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .hu_ok
    imul    rax, rax, 10
    add     rax, rcx
    inc     rbx
    jmp     .hu_lp
.hu_ok:
    xor     edx, edx
    ret
.hu_err:
    mov     rdx, -1
    ret

; Internal: skip any JSON value at rbx..r15 -> 0 ok / -1 err
_hft_skip_val:
    call    _hft_ws
    cmp     rbx, r15
    jae     .sv_e
    movzx   eax, byte [rbx]
    cmp     al, '"'
    je      .sv_str
    cmp     al, '{'
    je      .sv_obj
    cmp     al, '['
    je      .sv_arr
.sv_prim:
    cmp     rbx, r15
    jae     .sv_ok
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .sv_ok
    cmp     al, '}'
    je      .sv_ok
    cmp     al, ']'
    je      .sv_ok
    cmp     al, ' '
    jbe     .sv_ok
    inc     rbx
    jmp     .sv_prim
.sv_str:
    inc     rbx
.sv_slp:
    cmp     rbx, r15
    jae     .sv_e
    movzx   eax, byte [rbx]
    inc     rbx
    cmp     al, '"'
    je      .sv_ok
    cmp     al, '\'
    jne     .sv_slp
    inc     rbx
    jmp     .sv_slp
.sv_obj:
    inc     rbx
    call    _hft_ws
    cmp     rbx, r15
    jae     .sv_e
    cmp     byte [rbx], '}'
    je      .sv_cl
.sv_olp:
    lea     rdi, [rel hft_str_tmp]
    mov     esi, 65535
    call    _hft_jstr
    test    rax, rax
    js      .sv_e
    call    _hft_ws
    cmp     rbx, r15
    jae     .sv_e
    cmp     byte [rbx], ':'
    jne     .sv_e
    inc     rbx
    call    _hft_skip_val
    test    rax, rax
    js      .sv_e
    call    _hft_ws
    cmp     rbx, r15
    jae     .sv_e
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .sv_on
    cmp     al, '}'
    je      .sv_cl
    jmp     .sv_e
.sv_on:
    inc     rbx
    jmp     .sv_olp
.sv_arr:
    inc     rbx
    call    _hft_ws
    cmp     rbx, r15
    jae     .sv_e
    cmp     byte [rbx], ']'
    je      .sv_cl
.sv_alp:
    call    _hft_skip_val
    test    rax, rax
    js      .sv_e
    call    _hft_ws
    cmp     rbx, r15
    jae     .sv_e
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .sv_an
    cmp     al, ']'
    je      .sv_cl
    jmp     .sv_e
.sv_an:
    inc     rbx
    jmp     .sv_alp
.sv_cl:
    inc     rbx
.sv_ok:
    xor     eax, eax
    ret
.sv_e:
    mov     rax, -1
    ret

; ============================================================================
; PUBLIC: int64 hf_load_tokenizer(const char *dir [rdi])
; Returns 0 on success, -1 if vocab.json/merges.txt absent or invalid.
; ============================================================================
hf_load_tokenizer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 80
    ; [rsp+0]=dir, [rsp+8]=tmp_base, [rsp+16]=types_buf, [rsp+24]=arena_off
    ; [rsp+32]=file_base, [rsp+40]=file_sz, [rsp+48]=file_fd, [rsp+56]=total_str_bytes
    ; [rsp+64]=tok_buf, [rsp+72]=tok_sz
    mov     [rsp + 0], rdi
    mov     qword [rsp + 8], 0
    mov     qword [rsp + 16], 0
    mov     qword [rsp + 24], 0
    mov     qword [rsp + 32], 0
    mov     qword [rsp + 56], 0
    mov     qword [rsp + 64], 0
    mov     qword [rsp + 72], 0

    ; 1. Open & mmap <dir>/vocab.json
    mov     rsi, rdi
    lea     rdx, [rel hft_s_vocab]
    call    _hft_mkpath
    call    _hft_mmap_ro
    test    rax, rax
    js      .hf_fail
    mov     [rsp + 32], rax
    mov     [rsp + 40], rdx
    mov     [rsp + 48], r8

    ; 2. Allocate temp meta+arena (18 MiB) & permanent gg_types buffer (993 KiB)
    mov     rdi, HFT_TMP_BYTES
    call    sys_mmap_anon
    test    rax, rax
    js      .hf_fail_unmap
    mov     [rsp + 8], rax

    mov     rdi, (8 + HFT_VOCAB_N * 4)
    call    sys_mmap_anon
    test    rax, rax
    js      .hf_fail_unmap
    mov     [rsp + 16], rax
    mov     qword [rax], HFT_VOCAB_N

    ; 3. Parse vocab.json: { "token_str": id, ... }
    mov     rbx, [rsp + 32]
    mov     r15, rbx
    add     r15, [rsp + 40]
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_fail_unmap
    cmp     byte [rbx], '{'
    jne     .hf_fail_unmap
    inc     rbx
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_fail_unmap
    cmp     byte [rbx], '}'
    je      .hf_vocab_done

.hf_vlp:
    lea     rdi, [rel hft_str_tmp]
    mov     esi, 65535
    call    _hft_jstr
    test    rax, rax
    js      .hf_fail_unmap
    mov     r12, rax                            ; len
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_fail_unmap
    cmp     byte [rbx], ':'
    jne     .hf_fail_unmap
    inc     rbx
    call    _hft_u64
    test    rdx, rdx
    js      .hf_fail_unmap
    cmp     rax, HFT_VOCAB_N
    jae     .hf_vsep

    ; Copy string into arena & record (off, len) + type=1
    mov     r13, [rsp + 24]                     ; arena_off
    lea     rcx, [r13 + r12]
    cmp     rcx, HFT_ARENA_BYTES
    ja      .hf_fail_unmap
    mov     r14, [rsp + 8]                      ; tmp_base
    mov     [r14 + rax*8 + 0], r13d             ; off
    mov     [r14 + rax*8 + 4], r12d             ; len
    mov     rdx, [rsp + 16]                     ; types_buf
    mov     dword [rdx + 8 + rax*4], 1          ; normal BPE token
    lea     rdi, [r14 + HFT_META_BYTES + r13]
    lea     rsi, [rel hft_str_tmp]
    mov     rcx, r12
    cld
    rep     movsb
    add     [rsp + 24], r12
    add     [rsp + 56], r12

.hf_vsep:
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_fail_unmap
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .hf_vnxt
    cmp     al, '}'
    je      .hf_vocab_done
    jmp     .hf_fail_unmap
.hf_vnxt:
    inc     rbx
    jmp     .hf_vlp

.hf_vocab_done:
    ; Unmap & close vocab.json
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    mov     eax, 11                             ; SYS_munmap
    syscall
    mov     edi, [rsp + 48]
    mov     eax, 3                              ; SYS_close
    syscall
    mov     qword [rsp + 32], 0

    ; 4. Optional <dir>/tokenizer_config.json -> added_tokens_decoder
    mov     rsi, [rsp + 0]
    lea     rdx, [rel hft_s_tcfg]
    call    _hft_mkpath
    call    _hft_mmap_ro
    test    rax, rax
    js      .hf_build_toks
    mov     [rsp + 32], rax
    mov     [rsp + 40], rdx
    mov     [rsp + 48], r8

    mov     rbx, rax
    lea     r15, [rax + rdx]
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], '{'
    jne     .hf_tcfg_close
    inc     rbx
.hf_tc_top:
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], '}'
    je      .hf_tcfg_close
    lea     rdi, [rel hft_key]
    mov     esi, 255
    call    _hft_jstr
    test    rax, rax
    js      .hf_tcfg_close
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], ':'
    jne     .hf_tcfg_close
    inc     rbx

    lea     rdi, [rel hft_key]
    lea     rsi, [rel hft_s_atd]
    call    str_eq
    test    rax, rax
    jnz     .hf_atd_obj
    call    _hft_skip_val
    test    rax, rax
    js      .hf_tcfg_close
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], ','
    jne     .hf_tcfg_close
    inc     rbx
    jmp     .hf_tc_top

.hf_atd_obj:
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], '{'
    jne     .hf_tcfg_close
    inc     rbx
.hf_atd_lp:
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], '}'
    je      .hf_tcfg_close
    lea     rdi, [rel hft_key]
    mov     esi, 255
    call    _hft_jstr
    test    rax, rax
    js      .hf_tcfg_close
    lea     rdi, [rel hft_key]
    call    parse_u64
    mov     r12, rax                            ; added token id
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], ':'
    jne     .hf_tcfg_close
    inc     rbx
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], '{'
    jne     .hf_tcfg_close
    inc     rbx
.hf_atd_fld:
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], '}'
    je      .hf_atd_end1
    lea     rdi, [rel hft_key]
    mov     esi, 255
    call    _hft_jstr
    test    rax, rax
    js      .hf_tcfg_close
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], ':'
    jne     .hf_tcfg_close
    inc     rbx
    lea     rdi, [rel hft_key]
    lea     rsi, [rel hft_s_content]
    call    str_eq
    test    rax, rax
    jz      .hf_atd_fskip
    lea     rdi, [rel hft_str_tmp]
    mov     esi, 65535
    call    _hft_jstr
    test    rax, rax
    js      .hf_tcfg_close
    cmp     r12, HFT_VOCAB_N
    jae     .hf_atd_fsep
    mov     r13, [rsp + 24]
    lea     rcx, [r13 + rax]
    cmp     rcx, HFT_ARENA_BYTES
    ja      .hf_tcfg_close
    mov     r14, [rsp + 8]
    ; Subtract old len if overwriting
    mov     edx, [r14 + r12*8 + 4]
    sub     [rsp + 56], rdx
    mov     [r14 + r12*8 + 0], r13d
    mov     [r14 + r12*8 + 4], eax
    mov     rdx, [rsp + 16]
    mov     dword [rdx + 8 + r12*4], 3          ; special token!
    lea     rdi, [r14 + HFT_META_BYTES + r13]
    lea     rsi, [rel hft_str_tmp]
    mov     rcx, rax
    cld
    rep     movsb
    add     [rsp + 24], rax
    add     [rsp + 56], rax
    jmp     .hf_atd_fsep
.hf_atd_fskip:
    call    _hft_skip_val
    test    rax, rax
    js      .hf_tcfg_close
.hf_atd_fsep:
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    movzx   eax, byte [rbx]
    cmp     al, ','
    je      .hf_atd_fnxt
    cmp     al, '}'
    je      .hf_atd_end1
    jmp     .hf_tcfg_close
.hf_atd_fnxt:
    inc     rbx
    jmp     .hf_atd_fld
.hf_atd_end1:
    inc     rbx
    call    _hft_ws
    cmp     rbx, r15
    jae     .hf_tcfg_close
    cmp     byte [rbx], ','
    jne     .hf_tcfg_close
    inc     rbx
    jmp     .hf_atd_lp

.hf_tcfg_close:
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    mov     eax, 11
    syscall
    mov     edi, [rsp + 48]
    mov     eax, 3
    syscall
    mov     qword [rsp + 32], 0

    ; 5. Pack permanent gg_tokens buffer: [u64 248320, (u64 len, bytes[len]) * 248320]
.hf_build_toks:
    mov     rdi, [rsp + 56]
    add     rdi, (8 + HFT_VOCAB_N * 8)
    mov     [rsp + 72], rdi
    call    sys_mmap_anon
    test    rax, rax
    js      .hf_fail_unmap
    mov     [rsp + 64], rax

    mov     qword [rax], HFT_VOCAB_N
    lea     rdi, [rax + 8]
    mov     r14, [rsp + 8]                      ; tmp_base
    xor     ebx, ebx
    cld
.hf_pk_lp:
    cmp     ebx, HFT_VOCAB_N
    jae     .hf_pk_done
    mov     r8d, [r14 + rbx*8 + 0]              ; off
    mov     ecx, [r14 + rbx*8 + 4]              ; len
    mov     [rdi], rcx
    add     rdi, 8
    test    ecx, ecx
    jz      .hf_pk_nxt
    lea     rsi, [r14 + HFT_META_BYTES + r8]
    rep     movsb
.hf_pk_nxt:
    inc     ebx
    jmp     .hf_pk_lp
.hf_pk_done:
    ; Release 18 MiB temp buffer
    mov     rdi, [rsp + 8]
    mov     rsi, HFT_TMP_BYTES
    mov     eax, 11
    syscall
    mov     qword [rsp + 8], 0

    ; 6. Open & mmap <dir>/merges.txt
    mov     rsi, [rsp + 0]
    lea     rdx, [rel hft_s_merges]
    call    _hft_mkpath
    call    _hft_mmap_ro
    test    rax, rax
    js      .hf_fail_unmap
    mov     [rsp + 32], rax
    mov     [rsp + 40], rdx
    mov     [rsp + 48], r8

    ; Pass 1: count valid merge lines & total bytes
    mov     rbx, rax
    lea     r15, [rax + rdx]
    xor     r12, r12                            ; n_merges
    xor     r13, r13                            ; total_bytes
.hf_m1:
    cmp     rbx, r15
    jae     .hf_m1_done
    mov     r14, rbx                            ; line start
.hf_m1_eol:
    cmp     rbx, r15
    jae     .hf_m1_got
    cmp     byte [rbx], 10
    je      .hf_m1_got
    inc     rbx
    jmp     .hf_m1_eol
.hf_m1_got:
    mov     rcx, rbx
    sub     rcx, r14                            ; line len
    cmp     rbx, r15
    jae     .hf_m1_chk
    inc     rbx                                 ; skip '\n'
.hf_m1_chk:
    test    rcx, rcx
    jz      .hf_m1
    cmp     byte [r14 + rcx - 1], 13
    jne     .hf_m1_ncr
    dec     rcx
    jz      .hf_m1
.hf_m1_ncr:
    test    r12, r12
    jnz     .hf_m1_cnt
    cmp     rcx, 8
    jb      .hf_m1_cnt
    cmp     dword [r14], 0x72657623
    jne     .hf_m1_cnt
    cmp     dword [r14 + 4], 0x6e6f6973
    je      .hf_m1                              ; skip #version header on line 1
.hf_m1_cnt:
    inc     r12
    add     r13, rcx
    jmp     .hf_m1
.hf_m1_done:
    ; Allocate gg_merges buffer: 8 + n_merges*8 + total_bytes
    lea     rdi, [r12*8 + 8]
    add     rdi, r13
    call    sys_mmap_anon
    test    rax, rax
    js      .hf_fail_unmap
    mov     [rel gg_merges], rax
    mov     [rax], r12
    lea     rdi, [rax + 8]

    ; Pass 2: copy lines
    mov     rbx, [rsp + 32]
    mov     r15, rbx
    add     r15, [rsp + 40]
    xor     r12, r12
    cld
.hf_m2:
    cmp     rbx, r15
    jae     .hf_m2_done
    mov     r14, rbx
.hf_m2_eol:
    cmp     rbx, r15
    jae     .hf_m2_got
    cmp     byte [rbx], 10
    je      .hf_m2_got
    inc     rbx
    jmp     .hf_m2_eol
.hf_m2_got:
    mov     rcx, rbx
    sub     rcx, r14
    cmp     rbx, r15
    jae     .hf_m2_chk
    inc     rbx
.hf_m2_chk:
    test    rcx, rcx
    jz      .hf_m2
    cmp     byte [r14 + rcx - 1], 13
    jne     .hf_m2_ncr
    dec     rcx
    jz      .hf_m2
.hf_m2_ncr:
    test    r12, r12
    jnz     .hf_m2_put
    cmp     rcx, 8
    jb      .hf_m2_put
    cmp     dword [r14], 0x72657623
    jne     .hf_m2_put
    cmp     dword [r14 + 4], 0x6e6f6973
    je      .hf_m2
.hf_m2_put:
    inc     r12
    mov     [rdi], rcx
    add     rdi, 8
    mov     rsi, r14
    rep     movsb
    jmp     .hf_m2
.hf_m2_done:
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    mov     eax, 11
    syscall
    mov     edi, [rsp + 48]
    mov     eax, 3
    syscall
    mov     qword [rsp + 32], 0

    ; 7. Publish gg_tokens / gg_types ONLY after all 3 files succeeded!
    mov     rax, [rsp + 64]
    mov     [rel gg_tokens], rax
    mov     rax, [rsp + 16]
    mov     [rel gg_types], rax
    mov     qword [rel gg_arch], 2
    mov     qword [rel gg_add_bos], 0
    mov     qword [rel gg_bos], 248044
    lea     rax, [rel g_ctx]
    mov     qword [rax + CTX_VOCAB_SIZE], HFT_VOCAB_N
    mov     qword [rax + CTX_EOS_1], 248046
    mov     qword [rax + CTX_EOS_2], 248044
    call    gg_tokenizer_init
    test    rax, rax
    js      .hf_fail_unmap
    xor     eax, eax
    jmp     .hf_ret

.hf_fail_unmap:
    cmp     qword [rsp + 32], 0
    je      .hf_fu2
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    mov     eax, 11
    syscall
    mov     edi, [rsp + 48]
    mov     eax, 3
    syscall
.hf_fu2:
    cmp     qword [rsp + 8], 0
    je      .hf_fu3
    mov     rdi, [rsp + 8]
    mov     rsi, HFT_TMP_BYTES
    mov     eax, 11
    syscall
.hf_fu3:
    cmp     qword [rsp + 64], 0
    je      .hf_fu4
    mov     rdi, [rsp + 64]
    mov     rsi, [rsp + 72]
    mov     eax, 11
    syscall
.hf_fu4:
    cmp     qword [rsp + 16], 0
    je      .hf_fail
    mov     rdi, [rsp + 16]
    mov     rsi, (8 + HFT_VOCAB_N * 4)
    mov     eax, 11
    syscall
.hf_fail:
    mov     qword [rel gg_tokens], 0
    mov     qword [rel gg_types], 0
    mov     qword [rel gg_merges], 0
    mov     rax, -1
.hf_ret:
    add     rsp, 80
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
