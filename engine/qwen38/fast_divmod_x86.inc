; SPDX-License-Identifier: MIT
; ============================================================================
; fast_divmod_x86.inc - Host-Precomputed Exact FastDivmod (u32 d >= 1)
;   Pure x86-64 NASM (Zero libc. System V AMD64 ABI.)
;
; Precomputes exact Robison (2005) / Granlund-Montgomery 32-bit unsigned
; multiply-add-shift parameters for kernels_v100_ext_sm70.asm's
; FAST_DIVMOD_U32_DYN / FAST_DIVMOD_U32_IMM macros:
;   q = (((uint64_t)n * mul + add) >> 32) >> shift
;     = ((((uint64_t)n * mul + add) >> 32) * shift_mul + shift_add) >> 32
;   r = n - q * d
;
; Mathematically EXACT for EVERY u32 dividend n in [0..2^32-1] and EVERY
; u32 divisor d in [1..2^32-1] (including d=1, powers of 2, d=7, d=2^31+1,
; and d=2^32-1)!
; ============================================================================
%ifndef FAST_DIVMOD_X86_INC
%define FAST_DIVMOD_X86_INC

bits 64
default rel

; --- Pr7FastDivmod Struct (24 bytes, drops directly into QMD cbuf0!) ---
%define FDM_D               0           ; u32 divisor (>= 1)
%define FDM_MUL             4           ; u32 magic multiplier
%define FDM_ADD             8           ; u32 Robison addend (0 or mul)
%define FDM_SHIFT           12          ; u32 right shift l = floor(log2(d)) (0..31)
%define FDM_SHIFT_MUL       16          ; u32 (s>=1) ? (1<<(32-s)) : 0xFFFFFFFF
%define FDM_SHIFT_ADD       20          ; u32 (s>=1) ? 0 : 0xFFFFFFFF
%define FDM_SIZE            24

global pr7_fast_divmod_prepare

section .text

; ----------------------------------------------------------------------------
; int pr7_fast_divmod_prepare(edi = u32 d, rsi = Pr7FastDivmod *out)
;   Returns 0 on success, -1 if d == 0 or out == NULL.
; ----------------------------------------------------------------------------
pr7_fast_divmod_prepare:
    test    edi, edi
    jz      .fdm_err
    test    rsi, rsi
    jz      .fdm_err

    mov     [rsi + FDM_D], edi

    ; Special case 1: d == 1 -> mul=0xFFFFFFFF, add=0xFFFFFFFF, shift=0, smul=0xFFFFFFFF, sadd=0xFFFFFFFF
    cmp     edi, 1
    jne     .fdm_not1
    mov     dword [rsi + FDM_MUL],       0xFFFFFFFF
    mov     dword [rsi + FDM_ADD],       0xFFFFFFFF
    mov     dword [rsi + FDM_SHIFT],     0
    mov     dword [rsi + FDM_SHIFT_MUL], 0xFFFFFFFF
    mov     dword [rsi + FDM_SHIFT_ADD], 0xFFFFFFFF
    xor     eax, eax
    ret

.fdm_not1:
    ; l = floor(log2(d)) in [1..31]
    bsr     ecx, edi                        ; ecx = l (1..31)
    mov     [rsi + FDM_SHIFT], ecx

    ; shift_mul = 1 << (32 - l), shift_add = 0 (always fits u32 since l >= 1!)
    mov     r8d, 32
    sub     r8d, ecx                        ; 32 - l (1..31)
    mov     eax, 1
    push    rcx
    mov     ecx, r8d
    shl     eax, cl
    pop     rcx
    mov     [rsi + FDM_SHIFT_MUL], eax
    mov     dword [rsi + FDM_SHIFT_ADD], 0

    ; Special case 2: d is a power of 2 (d & (d - 1) == 0)
    lea     eax, [edi - 1]
    test    eax, edi
    jnz     .fdm_general
    ; ((u64)n * 0xFFFFFFFF + 0xFFFFFFFF) >> 32 == n, then >> l == n / 2^l!
    mov     dword [rsi + FDM_MUL], 0xFFFFFFFF
    mov     dword [rsi + FDM_ADD], 0xFFFFFFFF
    xor     eax, eax
    ret

.fdm_general:
    ; Compute 2^(32 + l) / d -> (q0, r0) using exact x86-64 128-by-64 `div`!
    ; 2^(32 + l) fits in (rdx:rax) where:
    ;   if l < 32: 2^(32 + l) has bit (32 + l) set -> rdx = 0, rax = 1 << (32 + l)
    ;   (since l <= 31, 32 + l <= 63, so 2^(32 + l) fits in a single 64-bit rax!)
    mov     r9d, edi                        ; zero-extended u64 d
    mov     eax, 1
    lea     r10d, [ecx + 32]                ; 33..63
    push    rcx
    mov     ecx, r10d
    shl     rax, cl                         ; rax = 2^(32 + l) (exact u64!)
    pop     rcx
    xor     edx, edx
    div     r9                              ; rax = q0, rdx = r0 (1 <= r0 < d)

    ; Test Robison Case A vs Case B:
    ;   if (d - r0 <= (1 << l)): Case A -> mul = q0 + 1, add = 0
    ;   else:                    Case B -> mul = q0,     add = q0
    mov     r10, r9
    sub     r10, rdx                        ; d - r0
    mov     r11d, 1
    shl     r11, cl                         ; 2^l (u64)
    cmp     r10, r11
    ja      .fdm_case_b
    ; Case A:
    inc     eax                             ; mul = q0 + 1 (< 2^32)
    mov     [rsi + FDM_MUL], eax
    mov     dword [rsi + FDM_ADD], 0
    xor     eax, eax
    ret

.fdm_case_b:
    ; Case B:
    mov     [rsi + FDM_MUL], eax            ; mul = q0
    mov     [rsi + FDM_ADD], eax            ; add = q0
    xor     eax, eax
    ret

.fdm_err:
    mov     eax, -1
    ret

%endif
