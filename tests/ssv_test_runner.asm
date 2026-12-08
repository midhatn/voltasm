; SPDX-License-Identifier: MIT
; ============================================================================
; ssv_test_runner.asm - Pure x86-64 NASM Static Linux Test Runner for
;                       spec_sass_legal.inc (Zero libc, Zero CUDA)
;
; Build:
;   nasm -Werror -f elf64 -I<dir> -o ssv_test_runner.o ssv_test_runner.asm
;   ld -static -nostdlib -z noexecstack -o ssv_test_runner ssv_test_runner.o
;
; Modes:
;   1. ssv_test_runner <kernel.bin>
;        Reads raw SM70 binary file, calls ssv_verify_kernel(buf, n_slots),
;        prints "<err_code> <slot>\n", exits with <err_code>.
;   2. ssv_test_runner --pair <golden.bin> <cand.bin> <mode_dec>
;        Reads both files (equal size, multiple of 16 B), calls
;        ssv_verify_pair(golden, cand, n_slots, mode), prints
;        "<err_code> <slot>\n", exits with <err_code>.
;   3. ssv_test_runner   (no args)
;        Reads raw SM70 kernel from stdin, calls ssv_verify_kernel,
;        prints "<err_code> <slot>\n", exits with <err_code>.
;   4. ssv_test_runner --batch
;        Streams packed 16-byte headers from stdin:
;          <u32 cmd, u32 n_slots, u32 mode_flags, u32 payload_slots>
;          cmd=0: read payload_slots*16 B -> ssv_verify_kernel(buf0, n_slots)
;          cmd=1: read payload_slots*16 B (buf0) + payload_slots*16 B (buf1)
;                 -> ssv_verify_pair(buf0, buf1, n_slots, mode_flags)
;          cmd=2: ssv_verify_kernel(NULL, n_slots)
;          cmd=3: ssv_verify_pair(NULL, buf1, n_slots, mode_flags)
;          cmd=4: ssv_verify_pair(buf0, NULL, n_slots, mode_flags)
;        Writes packed 8-byte responses <u32 err_code, u32 err_slot> to stdout.
;        Exits 0 on clean EOF (nonzero on framing/IO error).
; ============================================================================
bits 64
default rel

%define SYS_READ        0
%define SYS_WRITE       1
%define SYS_OPEN        2
%define SYS_CLOSE       3
%define SYS_EXIT        60
%define O_RDONLY        0

%define RUN_MAX_BYTES   ((SSV_MAX_SLOTS + 4) * 16)
%define RUN_OUT_CAP     65536
%define RUN_ERR_IO      99

%include "spec_sass_legal.inc"

global _start

section .bss
alignb 64
g_run_buf0:     resb RUN_MAX_BYTES
alignb 64
g_run_buf1:     resb RUN_MAX_BYTES
alignb 64
g_run_out:      resb RUN_OUT_CAP
g_run_out_len:  resd 1
alignb 16
g_run_hdr:      resd 4
g_run_txt:      resb 64

section .rodata
s_flag_pair:    db "--pair", 0
s_flag_batch:   db "--batch", 0

section .text

; ----------------------------------------------------------------------------
; run_streq(rdi=a, rsi=b) -> eax (1 if equal else 0)
; ----------------------------------------------------------------------------
run_streq:
.lp:
    movzx   eax, byte [rdi]
    movzx   ecx, byte [rsi]
    cmp     eax, ecx
    jne     .no
    test    eax, eax
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; run_parse_u32(rdi=cstr) -> eax (unsigned decimal value)
; ----------------------------------------------------------------------------
run_parse_u32:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .done
    imul    eax, eax, 10
    add     eax, ecx
    inc     rdi
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; run_write_all(edi=fd, rsi=buf, rdx=len) -> rax (0 OK, -1 err)
; ----------------------------------------------------------------------------
run_write_all:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.lp:
    test    r13, r13
    jz      .ok
    mov     eax, SYS_WRITE
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    cmp     rax, -4                             ; -EINTR
    je      .lp
    test    rax, rax
    jle     .err
    add     r12, rax
    sub     r13, rax
    jmp     .lp
.ok:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; run_read_exact(edi=fd, rsi=buf, rdx=len) -> rax (bytes read; <len only on EOF/err)
; ----------------------------------------------------------------------------
run_read_exact:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    xor     r14, r14
.lp:
    cmp     r14, r13
    jae     .done
    mov     eax, SYS_READ
    mov     edi, ebx
    lea     rsi, [r12 + r14]
    mov     rdx, r13
    sub     rdx, r14
    syscall
    cmp     rax, -4                             ; -EINTR
    je      .lp
    test    rax, rax
    jle     .done
    add     r14, rax
    jmp     .lp
.done:
    mov     rax, r14
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; run_read_fd_all(edi=fd, rsi=buf, rdx=cap) -> rax (bytes read, or -1 if > cap)
; Reads up to cap+1 bytes to detect overflow cleanly.
; ----------------------------------------------------------------------------
run_read_fd_all:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 16
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    xor     r14, r14
.lp:
    cmp     r14, r13
    jae     .chk_more
    mov     eax, SYS_READ
    mov     edi, ebx
    lea     rsi, [r12 + r14]
    mov     rdx, r13
    sub     rdx, r14
    syscall
    cmp     rax, -4
    je      .lp
    test    rax, rax
    js      .err
    jz      .ok
    add     r14, rax
    jmp     .lp
.chk_more:
    mov     eax, SYS_READ
    mov     edi, ebx
    lea     rsi, [rsp]
    mov     edx, 1
    syscall
    cmp     rax, -4
    je      .chk_more
    test    rax, rax
    jz      .ok
.err:
    mov     rax, -1
    jmp     .ret
.ok:
    mov     rax, r14
.ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; run_read_file(rdi=path, rsi=buf, rdx=cap) -> rax (bytes read, or -1 err)
; ----------------------------------------------------------------------------
run_read_file:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    mov     eax, SYS_OPEN
    xor     esi, esi                            ; O_RDONLY
    xor     edx, edx
    syscall
    test    rax, rax
    js      .fail
    mov     ebx, eax
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    call    run_read_fd_all
    push    rax
    mov     eax, SYS_CLOSE
    mov     edi, ebx
    syscall
    pop     rax
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; run_fmt_u32(eax=val, rdi=dst) -> rdi = updated ptr after digits
; ----------------------------------------------------------------------------
run_fmt_u32:
    sub     rsp, 16
    xor     ecx, ecx
    mov     r8d, 10
.div_lp:
    xor     edx, edx
    div     r8d
    add     dl, '0'
    mov     [rsp + rcx], dl
    inc     ecx
    test    eax, eax
    jnz     .div_lp
.rev_lp:
    dec     ecx
    mov     al, [rsp + rcx]
    mov     [rdi], al
    inc     rdi
    test    ecx, ecx
    jnz     .rev_lp
    add     rsp, 16
    ret

; ----------------------------------------------------------------------------
; run_print_pair_and_exit(edi=err_code, esi=err_slot)
; Prints "<err_code> <err_slot>\n" and exits with err_code.
; ----------------------------------------------------------------------------
run_print_pair_and_exit:
    mov     r12d, edi
    mov     r13d, esi
    lea     rdi, [rel g_run_txt]
    mov     eax, r12d
    call    run_fmt_u32
    mov     byte [rdi], ' '
    inc     rdi
    mov     eax, r13d
    call    run_fmt_u32
    mov     byte [rdi], 10
    inc     rdi
    lea     rsi, [rel g_run_txt]
    mov     rdx, rdi
    sub     rdx, rsi
    mov     edi, 1
    call    run_write_all
    mov     edi, r12d
    mov     eax, SYS_EXIT
    syscall

; ----------------------------------------------------------------------------
; run_out_flush() -> rax (0 OK, -1 err)
; ----------------------------------------------------------------------------
run_out_flush:
    mov     edx, [rel g_run_out_len]
    test    edx, edx
    jz      .ok
    mov     edi, 1
    lea     rsi, [rel g_run_out]
    call    run_write_all
    mov     dword [rel g_run_out_len], 0
    ret
.ok:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; run_out_push_pair(edi=err_code, esi=err_slot) -> rax (0 OK, -1 err)
; ----------------------------------------------------------------------------
run_out_push_pair:
    mov     eax, [rel g_run_out_len]
    cmp     eax, RUN_OUT_CAP - 8
    jbe     .put
    push    rdi
    push    rsi
    call    run_out_flush
    pop     rsi
    pop     rdi
    test    rax, rax
    js      .ret
    xor     eax, eax
.put:
    lea     rcx, [rel g_run_out]
    mov     [rcx + rax + 0], edi
    mov     [rcx + rax + 4], esi
    add     eax, 8
    mov     [rel g_run_out_len], eax
    xor     eax, eax
.ret:
    ret

; ----------------------------------------------------------------------------
; run_batch_mode() -> never returns (exits 0 on clean EOF)
; ----------------------------------------------------------------------------
run_batch_mode:
    mov     dword [rel g_run_out_len], 0
.lp:
    xor     edi, edi                            ; stdin
    lea     rsi, [rel g_run_hdr]
    mov     edx, 16
    call    run_read_exact
    test    rax, rax
    jz      .eof
    cmp     rax, 16
    jne     .io_err

    lea     rcx, [rel g_run_hdr]
    mov     r12d, [rcx + 0]                     ; cmd
    mov     r13d, [rcx + 4]                     ; n_slots
    mov     r14d, [rcx + 8]                     ; mode_flags
    mov     r15d, [rcx + 12]                    ; payload_slots

    cmp     r15d, (SSV_MAX_SLOTS + 4)
    ja      .io_err
    mov     rbx, r15
    shl     rbx, 4                              ; payload_bytes

    test    r12d, r12d
    jz      .cmd_kernel
    cmp     r12d, 1
    je      .cmd_pair
    cmp     r12d, 2
    je      .cmd_null_k
    cmp     r12d, 3
    je      .cmd_null_g
    cmp     r12d, 4
    je      .cmd_null_c
    jmp     .io_err

.cmd_kernel:
    test    rbx, rbx
    jz      .cmd_k_call
    xor     edi, edi
    lea     rsi, [rel g_run_buf0]
    mov     rdx, rbx
    call    run_read_exact
    cmp     rax, rbx
    jne     .io_err
.cmd_k_call:
    lea     rdi, [rel g_run_buf0]
    mov     esi, r13d
    call    ssv_verify_kernel
    jmp     .emit

.cmd_pair:
    test    rbx, rbx
    jz      .cmd_p_call
    xor     edi, edi
    lea     rsi, [rel g_run_buf0]
    mov     rdx, rbx
    call    run_read_exact
    cmp     rax, rbx
    jne     .io_err
    xor     edi, edi
    lea     rsi, [rel g_run_buf1]
    mov     rdx, rbx
    call    run_read_exact
    cmp     rax, rbx
    jne     .io_err
.cmd_p_call:
    lea     rdi, [rel g_run_buf0]
    lea     rsi, [rel g_run_buf1]
    mov     edx, r13d
    mov     ecx, r14d
    call    ssv_verify_pair
    jmp     .emit

.cmd_null_k:
    xor     edi, edi
    mov     esi, r13d
    call    ssv_verify_kernel
    jmp     .emit

.cmd_null_g:
    xor     edi, edi
    lea     rsi, [rel g_run_buf1]
    mov     edx, r13d
    mov     ecx, r14d
    call    ssv_verify_pair
    jmp     .emit

.cmd_null_c:
    lea     rdi, [rel g_run_buf0]
    xor     esi, esi
    mov     edx, r13d
    mov     ecx, r14d
    call    ssv_verify_pair

.emit:
    mov     edi, eax
    mov     esi, [rel g_ssv_err_slot]
    call    run_out_push_pair
    test    rax, rax
    js      .io_err
    jmp     .lp

.eof:
    call    run_out_flush
    test    rax, rax
    js      .io_err
    xor     edi, edi
    mov     eax, SYS_EXIT
    syscall

.io_err:
    mov     edi, RUN_ERR_IO
    mov     eax, SYS_EXIT
    syscall

; ----------------------------------------------------------------------------
; _start: argc = [rsp], argv = rsp + 8
; ----------------------------------------------------------------------------
_start:
    mov     rbp, [rsp]                          ; argc
    lea     r14, [rsp + 8]                      ; argv
    and     rsp, -16                            ; 16-byte align stack

    cmp     rbp, 1
    je      .mode_stdin

    mov     rdi, [r14 + 8]                      ; argv[1]
    lea     rsi, [rel s_flag_batch]
    call    run_streq
    test    eax, eax
    jnz     run_batch_mode

    mov     rdi, [r14 + 8]
    lea     rsi, [rel s_flag_pair]
    call    run_streq
    test    eax, eax
    jnz     .mode_pair

    ; Single file mode: argv[1] = kernel.bin
    cmp     rbp, 2
    jne     .bad_io
    mov     rdi, [r14 + 8]
    lea     rsi, [rel g_run_buf0]
    mov     edx, RUN_MAX_BYTES
    call    run_read_file
    test    rax, rax
    js      .err_len_file
    test    rax, 15
    jnz     .err_len_file
    shr     rax, 4
    lea     rdi, [rel g_run_buf0]
    mov     esi, eax
    call    ssv_verify_kernel
    mov     edi, eax
    mov     esi, [rel g_ssv_err_slot]
    jmp     run_print_pair_and_exit

.mode_stdin:
    xor     edi, edi
    lea     rsi, [rel g_run_buf0]
    mov     edx, RUN_MAX_BYTES
    call    run_read_fd_all
    test    rax, rax
    js      .err_len_file
    test    rax, 15
    jnz     .err_len_file
    shr     rax, 4
    lea     rdi, [rel g_run_buf0]
    mov     esi, eax
    call    ssv_verify_kernel
    mov     edi, eax
    mov     esi, [rel g_ssv_err_slot]
    jmp     run_print_pair_and_exit

.mode_pair:
    cmp     rbp, 5
    jne     .bad_io
    mov     rdi, [r14 + 16]                     ; golden.bin
    lea     rsi, [rel g_run_buf0]
    mov     edx, RUN_MAX_BYTES
    call    run_read_file
    test    rax, rax
    js      .err_len_file
    mov     r15, rax                            ; golden bytes
    mov     rdi, [r14 + 24]                     ; cand.bin
    lea     rsi, [rel g_run_buf1]
    mov     edx, RUN_MAX_BYTES
    call    run_read_file
    test    rax, rax
    js      .err_len_file
    cmp     rax, r15
    jne     .err_len_file
    test    rax, 15
    jnz     .err_len_file
    shr     rax, 4
    mov     r15d, eax                           ; n_slots
    mov     rdi, [r14 + 32]                     ; mode_dec
    call    run_parse_u32
    mov     ecx, eax
    lea     rdi, [rel g_run_buf0]
    lea     rsi, [rel g_run_buf1]
    mov     edx, r15d
    call    ssv_verify_pair
    mov     edi, eax
    mov     esi, [rel g_ssv_err_slot]
    jmp     run_print_pair_and_exit

.err_len_file:
    mov     edi, SSV_ERR_LEN
    xor     esi, esi
    jmp     run_print_pair_and_exit

.bad_io:
    mov     edi, RUN_ERR_IO
    mov     eax, SYS_EXIT
    syscall
