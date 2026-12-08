; SPDX-License-Identifier: MIT
; ============================================================================
; ssm_test_runner.asm - Tiny standalone pure-NASM Linux x86-64 test wrapper
;                       for spec_sass_mutate.inc (zero libc, zero CUDA).
;
; Build:
;   nasm -f elf64 -Werror -I <inc_dir> ssm_test_runner.asm -o ssm_test_runner.o
;   ld --oformat=elf64-x86-64 -s -o ssm_test_runner ssm_test_runner.o
;
; Commands (all multi-byte output values are little-endian):
;   rng        <seed> <count>
;     -> writes <count> raw u64 values from ssm_rng_next()
;   rng_replay <seed> <pre_steps> <post_steps>
;     -> advances pre_steps, saves state, emits post_steps u64s, restores
;        state, emits post_steps u64s
;   m1         <seed> <loop_start> <loop_end> <k_edits>
;     -> reads SM70 bytecode from stdin, writes 16 B hdr + mutated bytes
;   m2         <seed> <loop_start> <loop_end>
;     -> reads SM70 bytecode from stdin, writes 16 B hdr + mutated bytes
;   m3         <seed> <loop_start> <loop_end>
;     -> reads SM70 bytecode from stdin, writes 16 B hdr + mutated bytes
;   m4         <seed> <loop_start> <loop_end>
;     -> reads SM70 bytecode from stdin, writes 16 B hdr + mutated bytes
;   cand       <seed> <loop_start> <loop_end> <op_mask> [n_iters]
;     -> reads golden SM70 bytecode from stdin, repeats n_iters times:
;        calls ssm_mutate_candidate(golden, out, ...) and emits 16 B hdr + out
;   m5         <loop_start> <loop_end>
;     -> reads golden SM70 bytecode from stdin, calls ssm_inject_fault_m5,
;        emits 16 B hdr + out
;   abi_badargs
;     -> reads optional SM70 bytecode from stdin, exercises invalid args,
;        M5 rejection via op_mask=0x10, in==out aliasing, and callee-saved
;        register preservation across every exported symbol.
;        Writes 16 B hdr (ret == 0 means all checks passed; else fail bitmask).
;
; 16-byte binary header: <i32 ret, i32 g_ssm_last_op, i32 g_ssm_last_slot, i32 n_slots>
; ============================================================================
bits 64
default rel

%define SYS_READ    0
%define SYS_WRITE   1
%define SYS_EXIT    60
%define BUF_MAX     65536           ; 4096 * 16 B

%include "spec_sass_mutate.inc"

global _start

section .bss
alignb 64
r_golden_buf:   resb BUF_MAX
alignb 64
r_out_buf:      resb BUF_MAX
alignb 16
r_hdr:          resd 4
r_rng_saved:    resq 4
r_qword_tmp:    resq 1
r_argv:         resq 1
r_argc:         resq 1
r_n_bytes:      resd 1
r_n_slots:      resd 1

section .rodata
s_cmd_rng:          db "rng", 0
s_cmd_rng_replay:   db "rng_replay", 0
s_cmd_m1:           db "m1", 0
s_cmd_m2:           db "m2", 0
s_cmd_m3:           db "m3", 0
s_cmd_m4:           db "m4", 0
s_cmd_cand:         db "cand", 0
s_cmd_m5:           db "m5", 0
s_cmd_abi:          db "abi_badargs", 0

section .text

; write_all(rdi=ptr, rsi=len)
r_write_all:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.wa_lp:
    test    r12, r12
    jz      .wa_done
    mov     eax, SYS_WRITE
    mov     edi, 1
    mov     rsi, rbx
    mov     rdx, r12
    syscall
    cmp     rax, 0
    jle     .wa_fail
    add     rbx, rax
    sub     r12, rax
    jmp     .wa_lp
.wa_done:
    pop     r12
    pop     rbx
    ret
.wa_fail:
    mov     eax, SYS_EXIT
    mov     edi, 3
    syscall

; read_stdin_all() -> eax = total bytes read (<= BUF_MAX)
r_read_stdin:
    push    rbx
    push    r12
    lea     rbx, [rel r_golden_buf]
    xor     r12d, r12d
.rs_lp:
    mov     edx, BUF_MAX
    sub     edx, r12d
    jz      .rs_done
    mov     eax, SYS_READ
    xor     edi, edi
    lea     rsi, [rbx + r12]
    syscall
    cmp     rax, 0
    je      .rs_done
    jl      .rs_err
    add     r12d, eax
    jmp     .rs_lp
.rs_done:
    mov     [rel r_n_bytes], r12d
    mov     eax, r12d
    shr     eax, 4
    mov     [rel r_n_slots], eax
    mov     eax, r12d
    pop     r12
    pop     rbx
    ret
.rs_err:
    mov     eax, SYS_EXIT
    mov     edi, 4
    syscall

; streq(rdi=a, rsi=b) -> eax = 1 if equal, 0 otherwise
r_streq:
.se_lp:
    movzx   eax, byte [rdi]
    movzx   ecx, byte [rsi]
    cmp     eax, ecx
    jne     .se_no
    test    eax, eax
    jz      .se_yes
    inc     rdi
    inc     rsi
    jmp     .se_lp
.se_yes:
    mov     eax, 1
    ret
.se_no:
    xor     eax, eax
    ret

; parse_u64(rdi=cstr) -> rax (supports optional leading '-' and '0x' hex)
r_parse_u64:
    xor     eax, eax
    xor     r8d, r8d                ; neg flag
    movzx   ecx, byte [rdi]
    cmp     cl, '-'
    jne     .pu_chk_hex
    mov     r8d, 1
    inc     rdi
.pu_chk_hex:
    cmp     byte [rdi], '0'
    jne     .pu_dec
    movzx   ecx, byte [rdi + 1]
    or      cl, 0x20
    cmp     cl, 'x'
    jne     .pu_dec
    add     rdi, 2
.pu_hex:
    movzx   ecx, byte [rdi]
    test    cl, cl
    jz      .pu_done
    cmp     cl, '0'
    jb      .pu_done
    cmp     cl, '9'
    jbe     .pu_hd
    or      cl, 0x20
    cmp     cl, 'a'
    jb      .pu_done
    cmp     cl, 'f'
    ja      .pu_done
    sub     cl, 'a' - 10
    jmp     .pu_ha
.pu_hd:
    sub     cl, '0'
.pu_ha:
    shl     rax, 4
    or      rax, rcx
    inc     rdi
    jmp     .pu_hex
.pu_dec:
    movzx   ecx, byte [rdi]
    cmp     cl, '0'
    jb      .pu_done
    cmp     cl, '9'
    ja      .pu_done
    imul    rax, 10
    sub     cl, '0'
    add     rax, rcx
    inc     rdi
    jmp     .pu_dec
.pu_done:
    test    r8d, r8d
    jz      .pu_ret
    neg     rax
.pu_ret:
    ret

; emit_hdr_and_buf(edi=ret_val, rsi=buf_ptr, edx=n_bytes)
r_emit_hdr_buf:
    push    rsi
    push    rdx
    lea     rax, [rel r_hdr]
    mov     [rax + 0], edi
    mov     ecx, [rel g_ssm_last_op]
    mov     [rax + 4], ecx
    mov     ecx, [rel g_ssm_last_slot]
    mov     [rax + 8], ecx
    mov     ecx, [rel r_n_slots]
    mov     [rax + 12], ecx
    mov     rdi, rax
    mov     esi, 16
    call    r_write_all
    pop     rsi                     ; n_bytes
    pop     rdi                     ; buf_ptr
    test    rsi, rsi
    jz      .ehb_done
    call    r_write_all
.ehb_done:
    ret

; argv_u64(edi=index) -> rax
r_argv_u64:
    mov     rcx, [rel r_argv]
    mov     rdi, [rcx + rdi*8]
    jmp     r_parse_u64

_start:
    mov     rax, [rsp]              ; argc
    mov     [rel r_argc], rax
    lea     rcx, [rsp + 8]          ; argv
    mov     [rel r_argv], rcx
    and     rsp, -16                ; ensure 16-byte alignment

    cmp     rax, 2
    jl      .bad_usage
    mov     r12, [rcx + 8]          ; argv[1] = cmd

    ; --- cmd: rng <seed> <count> ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_rng]
    call    r_streq
    test    eax, eax
    jnz     .do_rng

    ; --- cmd: rng_replay <seed> <pre> <post> ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_rng_replay]
    call    r_streq
    test    eax, eax
    jnz     .do_rng_replay

    ; --- cmd: m1 <seed> <ls> <le> <k> ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_m1]
    call    r_streq
    test    eax, eax
    jnz     .do_m1

    ; --- cmd: m2 <seed> <ls> <le> ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_m2]
    call    r_streq
    test    eax, eax
    jnz     .do_m2

    ; --- cmd: m3 <seed> <ls> <le> ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_m3]
    call    r_streq
    test    eax, eax
    jnz     .do_m3

    ; --- cmd: m4 <seed> <ls> <le> ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_m4]
    call    r_streq
    test    eax, eax
    jnz     .do_m4

    ; --- cmd: cand <seed> <ls> <le> <mask> [iters] ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_cand]
    call    r_streq
    test    eax, eax
    jnz     .do_cand

    ; --- cmd: m5 <ls> <le> ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_m5]
    call    r_streq
    test    eax, eax
    jnz     .do_m5

    ; --- cmd: abi_badargs ---
    mov     rdi, r12
    lea     rsi, [rel s_cmd_abi]
    call    r_streq
    test    eax, eax
    jnz     .do_abi

.bad_usage:
    mov     eax, SYS_EXIT
    mov     edi, 2
    syscall

.do_rng:
    cmp     qword [rel r_argc], 4
    jl      .bad_usage
    mov     edi, 2
    call    r_argv_u64
    mov     rdi, rax
    call    ssm_rng_seed
    mov     edi, 3
    call    r_argv_u64
    mov     r13, rax
.dr_lp:
    test    r13, r13
    jz      .exit_ok
    call    ssm_rng_next
    mov     [rel r_qword_tmp], rax
    lea     rdi, [rel r_qword_tmp]
    mov     esi, 8
    call    r_write_all
    dec     r13
    jmp     .dr_lp

.do_rng_replay:
    cmp     qword [rel r_argc], 5
    jl      .bad_usage
    mov     edi, 2
    call    r_argv_u64
    mov     rdi, rax
    call    ssm_rng_seed
    mov     edi, 3
    call    r_argv_u64
    mov     r13, rax                ; pre
    mov     edi, 4
    call    r_argv_u64
    mov     r14, rax                ; post
.drr_pre:
    test    r13, r13
    jz      .drr_save
    call    ssm_rng_next
    dec     r13
    jmp     .drr_pre
.drr_save:
    lea     rdi, [rel r_rng_saved]
    call    ssm_rng_save
    mov     r15, r14
.drr_p1:
    test    r15, r15
    jz      .drr_load
    call    ssm_rng_next
    mov     [rel r_qword_tmp], rax
    lea     rdi, [rel r_qword_tmp]
    mov     esi, 8
    call    r_write_all
    dec     r15
    jmp     .drr_p1
.drr_load:
    lea     rdi, [rel r_rng_saved]
    call    ssm_rng_load
    mov     r15, r14
.drr_p2:
    test    r15, r15
    jz      .exit_ok
    call    ssm_rng_next
    mov     [rel r_qword_tmp], rax
    lea     rdi, [rel r_qword_tmp]
    mov     esi, 8
    call    r_write_all
    dec     r15
    jmp     .drr_p2

.do_m1:
    cmp     qword [rel r_argc], 6
    jl      .bad_usage
    call    r_read_stdin
    mov     edi, 2
    call    r_argv_u64
    mov     rdi, rax
    call    ssm_rng_seed
    mov     edi, 3
    call    r_argv_u64
    mov     r13d, eax               ; ls
    mov     edi, 4
    call    r_argv_u64
    mov     r14d, eax               ; le
    mov     edi, 5
    call    r_argv_u64
    mov     r8d, eax                ; k_edits
    mov     dword [rel g_ssm_last_op], 0
    mov     dword [rel g_ssm_last_slot], -1
    lea     rdi, [rel r_golden_buf]
    mov     esi, [rel r_n_slots]
    mov     edx, r13d
    mov     ecx, r14d
    call    ssm_mutate_m1_ctrl
    mov     edi, eax
    lea     rsi, [rel r_golden_buf]
    mov     edx, [rel r_n_bytes]
    call    r_emit_hdr_buf
    jmp     .exit_ok

.do_m2:
    cmp     qword [rel r_argc], 5
    jl      .bad_usage
    call    r_read_stdin
    mov     edi, 2
    call    r_argv_u64
    mov     rdi, rax
    call    ssm_rng_seed
    mov     edi, 3
    call    r_argv_u64
    mov     r13d, eax
    mov     edi, 4
    call    r_argv_u64
    mov     r14d, eax
    mov     dword [rel g_ssm_last_op], 0
    mov     dword [rel g_ssm_last_slot], -1
    lea     rdi, [rel r_golden_buf]
    mov     esi, [rel r_n_slots]
    mov     edx, r13d
    mov     ecx, r14d
    call    ssm_mutate_m2_bar
    mov     edi, eax
    lea     rsi, [rel r_golden_buf]
    mov     edx, [rel r_n_bytes]
    call    r_emit_hdr_buf
    jmp     .exit_ok

.do_m3:
    cmp     qword [rel r_argc], 5
    jl      .bad_usage
    call    r_read_stdin
    mov     edi, 2
    call    r_argv_u64
    mov     rdi, rax
    call    ssm_rng_seed
    mov     edi, 3
    call    r_argv_u64
    mov     r13d, eax
    mov     edi, 4
    call    r_argv_u64
    mov     r14d, eax
    mov     dword [rel g_ssm_last_op], 0
    mov     dword [rel g_ssm_last_slot], -1
    lea     rdi, [rel r_golden_buf]
    mov     esi, [rel r_n_slots]
    mov     edx, r13d
    mov     ecx, r14d
    call    ssm_mutate_m3_reorder
    mov     edi, eax
    lea     rsi, [rel r_golden_buf]
    mov     edx, [rel r_n_bytes]
    call    r_emit_hdr_buf
    jmp     .exit_ok

.do_m4:
    cmp     qword [rel r_argc], 5
    jl      .bad_usage
    call    r_read_stdin
    mov     edi, 2
    call    r_argv_u64
    mov     rdi, rax
    call    ssm_rng_seed
    mov     edi, 3
    call    r_argv_u64
    mov     r13d, eax
    mov     edi, 4
    call    r_argv_u64
    mov     r14d, eax
    mov     dword [rel g_ssm_last_op], 0
    mov     dword [rel g_ssm_last_slot], -1
    lea     rdi, [rel r_golden_buf]
    mov     esi, [rel r_n_slots]
    mov     edx, r13d
    mov     ecx, r14d
    call    ssm_mutate_m4_recolor
    mov     edi, eax
    lea     rsi, [rel r_golden_buf]
    mov     edx, [rel r_n_bytes]
    call    r_emit_hdr_buf
    jmp     .exit_ok

.do_cand:
    cmp     qword [rel r_argc], 6
    jl      .bad_usage
    call    r_read_stdin
    mov     edi, 2
    call    r_argv_u64
    mov     rdi, rax
    call    ssm_rng_seed
    mov     edi, 3
    call    r_argv_u64
    mov     r13d, eax               ; ls
    mov     edi, 4
    call    r_argv_u64
    mov     r14d, eax               ; le
    mov     edi, 5
    call    r_argv_u64
    mov     r15d, eax               ; op_mask
    mov     ebx, 1
    cmp     qword [rel r_argc], 7
    jl      .dc_lp
    mov     edi, 6
    call    r_argv_u64
    mov     ebx, eax                ; n_iters
.dc_lp:
    test    ebx, ebx
    jle     .exit_ok
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_slots]
    mov     ecx, r13d
    mov     r8d, r14d
    mov     r9d, r15d
    call    ssm_mutate_candidate
    mov     edi, eax
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_bytes]
    call    r_emit_hdr_buf
    dec     ebx
    jmp     .dc_lp

.do_m5:
    cmp     qword [rel r_argc], 4
    jl      .bad_usage
    call    r_read_stdin
    mov     edi, 2
    call    r_argv_u64
    mov     r13d, eax
    mov     edi, 3
    call    r_argv_u64
    mov     r14d, eax
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_slots]
    mov     ecx, r13d
    mov     r8d, r14d
    call    ssm_inject_fault_m5
    mov     edi, eax
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_bytes]
    call    r_emit_hdr_buf
    jmp     .exit_ok

; Verify invalid args + M5 bit rejection + System V callee-saved preservation
%macro LOAD_SENTINELS 0
    mov     rbx, 0x1122334455667788
    mov     rbp, 0x2233445566778899
    mov     r12, 0x33445566778899AA
    mov     r13, 0x445566778899AABB
    mov     r14, 0x5566778899AABBCC
    mov     r15, 0x66778899AABBCCDD
%endmacro

%macro CHECK_SENTINELS 1
    mov     r11, 0x1122334455667788
    cmp     rbx, r11
    jne     %%clob
    mov     r11, 0x2233445566778899
    cmp     rbp, r11
    jne     %%clob
    mov     r11, 0x33445566778899AA
    cmp     r12, r11
    jne     %%clob
    mov     r11, 0x445566778899AABB
    cmp     r13, r11
    jne     %%clob
    mov     r11, 0x5566778899AABBCC
    cmp     r14, r11
    jne     %%clob
    mov     r11, 0x66778899AABBCCDD
    cmp     r15, r11
    je      %%ok
%%clob:
    or      dword [rsp + 0], (1 << (%1))
%%ok:
%endmacro

.do_abi:
    call    r_read_stdin
    sub     rsp, 16
    mov     dword [rsp + 0], 0      ; fail bitmask

    ; 0: NULL buffers to ssm_mutate_candidate
    xor     edi, edi
    lea     rsi, [rel r_out_buf]
    mov     edx, 4
    xor     ecx, ecx
    mov     r8d, 3
    mov     r9d, SSM_OP_DEFAULT
    call    ssm_mutate_candidate
    cmp     eax, -1
    je      .ab_1
    or      dword [rsp + 0], (1 << 0)
.ab_1:
    ; 1: NULL out_buf
    lea     rdi, [rel r_golden_buf]
    xor     esi, esi
    mov     edx, 4
    xor     ecx, ecx
    mov     r8d, 3
    mov     r9d, SSM_OP_DEFAULT
    call    ssm_mutate_candidate
    cmp     eax, -1
    je      .ab_2
    or      dword [rsp + 0], (1 << 1)
.ab_2:
    ; 2: n_slots == 0 and n_slots == 4097
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    mov     r9d, SSM_OP_DEFAULT
    call    ssm_mutate_candidate
    cmp     eax, -1
    jne     .ab_2_f
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, 4097
    xor     ecx, ecx
    mov     r8d, 10
    mov     r9d, SSM_OP_DEFAULT
    call    ssm_mutate_candidate
    cmp     eax, -1
    je      .ab_3
.ab_2_f:
    or      dword [rsp + 0], (1 << 2)
.ab_3:
    ; 3: loop_start > loop_end
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_slots]
    mov     ecx, 2
    mov     r8d, 1
    mov     r9d, SSM_OP_DEFAULT
    call    ssm_mutate_candidate
    cmp     eax, -1
    je      .ab_4
    or      dword [rsp + 0], (1 << 3)
.ab_4:
    ; 4: op_mask == 0 and op_mask == SSM_OP_M5_FAULT (0x10) must fail (-1)
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_slots]
    xor     ecx, ecx
    lea     r8d, [edx - 1]
    xor     r9d, r9d
    call    ssm_mutate_candidate
    cmp     eax, -1
    jne     .ab_4_f
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_slots]
    xor     ecx, ecx
    lea     r8d, [edx - 1]
    mov     r9d, SSM_OP_M5_FAULT
    call    ssm_mutate_candidate
    cmp     eax, -1
    je      .ab_5
.ab_4_f:
    or      dword [rsp + 0], (1 << 4)
.ab_5:
    ; 5: ssm_inject_fault_m5 NULL & n_slots==0 rejection
    xor     edi, edi
    lea     rsi, [rel r_out_buf]
    mov     edx, 4
    xor     ecx, ecx
    mov     r8d, 3
    call    ssm_inject_fault_m5
    cmp     eax, -1
    jne     .ab_5_f
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    ssm_inject_fault_m5
    cmp     eax, -1
    je      .ab_6
.ab_5_f:
    or      dword [rsp + 0], (1 << 5)
.ab_6:
    ; 6: direct NULL checks on m1..m4 (must return 0)
    xor     edi, edi
    mov     esi, 4
    xor     edx, edx
    mov     ecx, 3
    mov     r8d, 1
    call    ssm_mutate_m1_ctrl
    test    eax, eax
    jnz     .ab_6_f
    xor     edi, edi
    mov     esi, 4
    xor     edx, edx
    mov     ecx, 3
    call    ssm_mutate_m2_bar
    test    eax, eax
    jnz     .ab_6_f
    xor     edi, edi
    mov     esi, 4
    xor     edx, edx
    mov     ecx, 3
    call    ssm_mutate_m3_reorder
    test    eax, eax
    jnz     .ab_6_f
    xor     edi, edi
    mov     esi, 4
    xor     edx, edx
    mov     ecx, 3
    call    ssm_mutate_m4_recolor
    test    eax, eax
    jz      .ab_7
.ab_6_f:
    or      dword [rsp + 0], (1 << 6)
.ab_7:
    ; 7..13: Callee-saved register checks on all exported APIs
    LOAD_SENTINELS
    mov     rdi, 0xCAFEBABE12345678
    call    ssm_rng_seed
    call    ssm_rng_next
    lea     rdi, [rel r_rng_saved]
    call    ssm_rng_save
    lea     rdi, [rel r_rng_saved]
    call    ssm_rng_load
    xor     edi, edi                ; NULL save/load no-op safety
    call    ssm_rng_save
    xor     edi, edi
    call    ssm_rng_load
    CHECK_SENTINELS 7

    cmp     dword [rel r_n_slots], 2
    jl      .ab_done

    ; Copy golden -> out and exercise M1, M2, M3, M4, candidate, M5
    LOAD_SENTINELS
    lea     rdi, [rel r_out_buf]
    lea     rsi, [rel r_golden_buf]
    mov     ecx, [rel r_n_bytes]
    shr     ecx, 3
    rep     movsq
    lea     rdi, [rel r_out_buf]
    mov     esi, [rel r_n_slots]
    xor     edx, edx
    lea     ecx, [esi - 1]
    mov     r8d, 2
    call    ssm_mutate_m1_ctrl
    CHECK_SENTINELS 8

    LOAD_SENTINELS
    lea     rdi, [rel r_out_buf]
    mov     esi, [rel r_n_slots]
    xor     edx, edx
    lea     ecx, [esi - 1]
    call    ssm_mutate_m2_bar
    CHECK_SENTINELS 9

    LOAD_SENTINELS
    lea     rdi, [rel r_out_buf]
    mov     esi, [rel r_n_slots]
    xor     edx, edx
    lea     ecx, [esi - 1]
    call    ssm_mutate_m3_reorder
    CHECK_SENTINELS 10

    LOAD_SENTINELS
    lea     rdi, [rel r_out_buf]
    mov     esi, [rel r_n_slots]
    xor     edx, edx
    lea     ecx, [esi - 1]
    call    ssm_mutate_m4_recolor
    CHECK_SENTINELS 11

    LOAD_SENTINELS
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_slots]
    xor     ecx, ecx
    lea     r8d, [edx - 1]
    mov     r9d, SSM_OP_DEFAULT
    call    ssm_mutate_candidate
    CHECK_SENTINELS 12

    LOAD_SENTINELS
    lea     rdi, [rel r_golden_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_slots]
    xor     ecx, ecx
    lea     r8d, [edx - 1]
    call    ssm_inject_fault_m5
    CHECK_SENTINELS 13

    ; 14: in-place aliasing (golden == out) for ssm_mutate_candidate
    lea     rdi, [rel r_out_buf]
    lea     rsi, [rel r_golden_buf]
    mov     ecx, [rel r_n_bytes]
    shr     ecx, 3
    rep     movsq
    lea     rdi, [rel r_out_buf]
    lea     rsi, [rel r_out_buf]
    mov     edx, [rel r_n_slots]
    xor     ecx, ecx
    lea     r8d, [edx - 1]
    mov     r9d, SSM_OP_M1_CTRL
    call    ssm_mutate_candidate
    cmp     eax, SSM_OPID_M1
    je      .ab_done
    or      dword [rsp + 0], (1 << 14)

.ab_done:
    mov     edi, [rsp + 0]
    xor     esi, esi
    xor     edx, edx
    call    r_emit_hdr_buf
    add     rsp, 16

.exit_ok:
    mov     eax, SYS_EXIT
    xor     edi, edi
    syscall
