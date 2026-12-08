; SPDX-License-Identifier: MIT
; ============================================================================
; spec_sass_mutate.inc - Pure x86-64 NASM Volta SM70 (GV100) Binary SASS Mutator
;
; Zero libc. Zero CUDA. Zero libcuda.so. Deterministic SplitMix64 + xoshiro256**.
; Strict length-preserving in-place / buffer-to-buffer 128-bit SM70 instruction
; mutator for hot-loop scheduling exploration and rollback fault injection.
;
; Operators:
;   M1 (SSM_OP_M1_CTRL    = 0x01): stall / yield / safe .reuse control-word edits
;                                  (Law 1 enforced: stall >= 12 => no_yield = 0)
;   M2 (SSM_OP_M2_BAR     = 0x02): 6-scoreboard B0..B5 self-contained interval
;                                  remap (or whole-kernel bijective pair swap)
;   M3 (SSM_OP_M3_REORDER = 0x04): DAG-legal straight-line adjacent swap
;                                  (window capped <= 512, Law 6 HMMA.884 STEP
;                                  grouping, branch targets & waits respected)
;   M4 (SSM_OP_M4_RECOLOR = 0x08): bijective R%4 register-bank swizzle over
;                                  strictly loop-internal scalar temporaries
;                                  (bundles, RZ, live-in/out locked; MaxR fixed)
;   M5 (SSM_OP_M5_FAULT   = 0x10): OPT-IN ONLY silent-corruption fault injector
;                                  (strip LDS/LDG wait bit + lower stall to 1;
;                                  NEVER chosen by ssm_mutate_candidate)
;
; System V AMD64 ABI: preserves rbx, rbp, r12-r15; DF=0.
; ============================================================================
%ifndef SPEC_SASS_MUTATE_INC
%define SPEC_SASS_MUTATE_INC

%define SSM_MAX_SLOTS           4096    ; 64 KiB / 16 B (matches SSW_SLOT_BYTES)
%define SSM_M3_MAX_WINDOW       512     ; max straight-line window for M3 reorder

; Mutation operator bitmasks
%define SSM_OP_M1_CTRL          0x01
%define SSM_OP_M2_BAR           0x02
%define SSM_OP_M3_REORDER       0x04
%define SSM_OP_M4_RECOLOR       0x08
%define SSM_OP_M5_FAULT         0x10    ; OPT-IN ONLY via ssm_inject_fault_m5
%define SSM_OP_DEFAULT          (SSM_OP_M1_CTRL | SSM_OP_M2_BAR | SSM_OP_M3_REORDER | SSM_OP_M4_RECOLOR)

; Operator IDs returned by ssm_mutate_candidate / stored in g_ssm_last_op
%define SSM_OPID_NONE           0
%define SSM_OPID_M1             1
%define SSM_OPID_M2             2
%define SSM_OPID_M3             3
%define SSM_OPID_M4             4
%define SSM_OPID_M5             5

; Decoded instruction descriptor (72 B, alignb 8)
%define SSM_RW_WREGS            0       ; dq 4 (256-bit write GPR mask; RZ=255 clear)
%define SSM_RW_RREGS            32      ; dq 4 (256-bit read  GPR mask; RZ=255 clear)
%define SSM_RW_DCNT             64      ; db (0, 1, 2, 4) D = lo[23:16] write width
%define SSM_RW_ACNT             65      ; db (0, 1, 2, 4) A = lo[31:24] read width
%define SSM_RW_BCNT             66      ; db (0, 1, 2, 4) B = lo[39:32] read width
%define SSM_RW_CCNT             67      ; db (0, 1, 2, 4) C = hi[7:0]   read width
%define SSM_RW_WPREDS           68      ; db (bits 0..6 = P0..P6 written)
%define SSM_RW_RPREDS           69      ; db (bits 0..6 = P0..P6 read, incl guard)
%define SSM_RW_FLAGS            70      ; dw (SSM_F_*)
%define SSM_RW_SIZE             72

; Instruction classification flags
%define SSM_F_UNKNOWN           0x0001  ; unrecognized opcode (fail-closed)
%define SSM_F_BARRIER           0x0002  ; pinned op: never reordered by M3
%define SSM_F_HMMA              0x0004  ; HMMA.884 Tensor Core op (0x236)
%define SSM_F_PURE_ALU          0x0008  ; pure fixed-latency ALU/FMA/HFMA2/IMAD
%define SSM_F_LOAD              0x0010  ; LDG (0x381) / LDS (0x984)
%define SSM_F_CTRL_FLOW         0x0020  ; BRA / EXIT / BAR / WARPSYNC (BB break)

; Control-word masks on hi (64-bit upper half of 128-bit SM70 slot)
%define SSM_HI_CLEAR_TOP2       0x3FFFFFFFFFFFFFFF  ; hi[63:62] must remain 0
%define SSM_HI_REUSE_MASK       0x3C00000000000000  ; hi[61:58] reuse[3:0]
%define SSM_HI_STALL_MASK       0x00001E0000000000  ; hi[44:41] stall[3:0]
%define SSM_HI_WR_MASK          0x0001C00000000000  ; hi[48:46] wr[2:0]
%define SSM_HI_RD_MASK          0x000E000000000000  ; hi[51:49] rd[2:0]
%define SSM_HI_WAIT_MASK        0x03F0000000000000  ; hi[57:52] wait_mask[5:0]

global g_ssm_rng_state
global g_ssm_last_op, g_ssm_last_slot
global ssm_rng_seed, ssm_rng_next, ssm_rng_save, ssm_rng_load
global ssm_mutate_m1_ctrl, ssm_mutate_m2_bar
global ssm_mutate_m3_reorder, ssm_mutate_m4_recolor
global ssm_mutate_candidate, ssm_inject_fault_m5

section .bss
alignb 32
g_ssm_rng_state:        resq 4
g_ssm_last_op:          resd 1
g_ssm_last_slot:        resd 1
alignb 16
g_ssm_br_tgt:           resb SSM_MAX_SLOTS
alignb 16
g_ssm_cand_idx:         resw SSM_MAX_SLOTS
alignb 16
g_ssm_cand_aux:         resw SSM_MAX_SLOTS
alignb 16
g_ssm_cand_bar:         resb SSM_MAX_SLOTS
alignb 16
g_ssm_cand_bmask:       resb SSM_MAX_SLOTS
alignb 8
g_ssm_lock_mask:        resq 4
g_ssm_def_mask:         resq 4
g_ssm_free_regs:        resb 256
g_ssm_xbank_regs:       resb 256
alignb 8
g_ssm_rw0:              resb SSM_RW_SIZE
alignb 8
g_ssm_rw1:              resb SSM_RW_SIZE

section .rodata
align 8
ssm_stall_deltas:       db -3, -2, -1, 1, 2, 3
ssm_default_seed:       dq 0x5350454353415353

section .text

; ============================================================================
; PRNG: SplitMix64 seeding + xoshiro256** generator
; ============================================================================

; ----------------------------------------------------------------------------
; ssm_rng_seed(rdi = seed_u64)
; Seeds g_ssm_rng_state[0..3] via SplitMix64.
; ----------------------------------------------------------------------------
ssm_rng_seed:
    mov     rax, rdi
    lea     r8, [rel g_ssm_rng_state]
    mov     r9, 0x9E3779B97F4A7C15
    mov     r10, 0xBF58476D1CE4E5B9
    mov     r11, 0x94D049BB133111EB
    xor     ecx, ecx
.ssm_rs_lp:
    add     rax, r9
    mov     rdx, rax
    mov     rsi, rdx
    shr     rsi, 30
    xor     rdx, rsi
    imul    rdx, r10
    mov     rsi, rdx
    shr     rsi, 27
    xor     rdx, rsi
    imul    rdx, r11
    mov     rsi, rdx
    shr     rsi, 31
    xor     rdx, rsi
    mov     [r8 + rcx*8], rdx
    inc     ecx
    cmp     ecx, 4
    jb      .ssm_rs_lp
    ; Guard against all-zero state (defensive; unreachable for SplitMix64)
    mov     rax, [r8 + 0]
    or      rax, [r8 + 8]
    or      rax, [r8 + 16]
    or      rax, [r8 + 24]
    jnz     .ssm_rs_done
    mov     qword [r8 + 0], 1
.ssm_rs_done:
    ret

; ----------------------------------------------------------------------------
; ssm_rng_next() -> rax (u64)
; Canonical xoshiro256** step. Auto-seeds deterministically if state is all-0.
; ----------------------------------------------------------------------------
ssm_rng_next:
    lea     r8, [rel g_ssm_rng_state]
    mov     rax, [r8 + 0]
    mov     rcx, [r8 + 8]
    mov     rdx, [r8 + 16]
    mov     r9,  [r8 + 24]
    mov     r10, rax
    or      r10, rcx
    or      r10, rdx
    or      r10, r9
    jnz     .ssm_rn_ok
    mov     rdi, [rel ssm_default_seed]
    call    ssm_rng_seed
    lea     r8, [rel g_ssm_rng_state]
    mov     rax, [r8 + 0]
    mov     rcx, [r8 + 8]
    mov     rdx, [r8 + 16]
    mov     r9,  [r8 + 24]
.ssm_rn_ok:
    ; result = rotl(s[1] * 5, 7) * 9
    lea     r10, [rcx + rcx*4]
    rol     r10, 7
    lea     r10, [r10 + r10*8]
    ; t = s[1] << 17
    mov     r11, rcx
    shl     r11, 17
    ; state advance
    xor     rdx, rax            ; s[2] ^= s[0]
    xor     r9,  rcx            ; s[3] ^= s[1]
    xor     rcx, rdx            ; s[1] ^= s[2]
    xor     rax, r9             ; s[0] ^= s[3]
    xor     rdx, r11            ; s[2] ^= t
    rol     r9,  45             ; s[3] = rotl(s[3], 45)
    mov     [r8 + 0],  rax
    mov     [r8 + 8],  rcx
    mov     [r8 + 16], rdx
    mov     [r8 + 24], r9
    mov     rax, r10
    ret

; ----------------------------------------------------------------------------
; ssm_rng_save(rdi = dst32)
; Copies 32-byte xoshiro256** state to [rdi]. No-op if rdi == 0.
; ----------------------------------------------------------------------------
ssm_rng_save:
    test    rdi, rdi
    jz      .ssm_rsv_done
    lea     rsi, [rel g_ssm_rng_state]
    mov     rax, [rsi + 0]
    mov     [rdi + 0], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 8], rax
    mov     rax, [rsi + 16]
    mov     [rdi + 16], rax
    mov     rax, [rsi + 24]
    mov     [rdi + 24], rax
.ssm_rsv_done:
    ret

; ----------------------------------------------------------------------------
; ssm_rng_load(rdi = src32)
; Restores 32-byte xoshiro256** state from [rdi]. No-op if rdi == 0.
; ----------------------------------------------------------------------------
ssm_rng_load:
    test    rdi, rdi
    jz      .ssm_rld_done
    lea     rsi, [rel g_ssm_rng_state]
    mov     rax, [rdi + 0]
    mov     [rsi + 0], rax
    mov     rax, [rdi + 8]
    mov     [rsi + 8], rax
    mov     rax, [rdi + 16]
    mov     [rsi + 16], rax
    mov     rax, [rdi + 24]
    mov     [rsi + 24], rax
.ssm_rld_done:
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_rng_bound(edi = bound_u32) -> eax in [0, bound-1] (0 if <= 1)
; Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
ssm_rng_bound:
    cmp     edi, 1
    jbe     .ssm_rb_zero
    push    rbx
    mov     ebx, edi
    call    ssm_rng_next
    shr     rax, 32             ; use upper 32 bits of xoshiro256**
    imul    rax, rbx            ; unsigned u32 * u32 fits in 64 bits
    shr     rax, 32
    pop     rbx
    ret
.ssm_rb_zero:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_pick_set_bit(edi = mask_u32) -> eax = bit index or -1
; Uniformly selects one set bit in edi[5:0] (supports up to 8 bits).
; ----------------------------------------------------------------------------
ssm_pick_set_bit:
    and     edi, 0xFF
    jz      .ssm_psb_none
    push    rbx
    mov     ebx, edi
    ; count set bits
    xor     ecx, ecx
    xor     edx, edx
.ssm_psb_cnt:
    bt      ebx, ecx
    adc     edx, 0
    inc     ecx
    cmp     ecx, 8
    jb      .ssm_psb_cnt
    mov     edi, edx
    call    ssm_rng_bound       ; eax = k-th set bit (0..cnt-1)
    xor     ecx, ecx
.ssm_psb_find:
    bt      ebx, ecx
    jnc     .ssm_psb_nxt
    test    eax, eax
    jz      .ssm_psb_hit
    dec     eax
.ssm_psb_nxt:
    inc     ecx
    cmp     ecx, 8
    jb      .ssm_psb_find
.ssm_psb_hit:
    mov     eax, ecx
    pop     rbx
    ret
.ssm_psb_none:
    mov     eax, -1
    ret

; ============================================================================
; Internal SM70 Helpers: window validation, branch targets, opcode/RW decoder
; ============================================================================

; ----------------------------------------------------------------------------
; Internal: ssm_validate_win(rdi=buf, esi=n_slots, edx=loop_start, ecx=loop_end)
;   -> eax = 0 valid (ecx clamped to n_slots-1 if >= n_slots), -1 invalid.
; ----------------------------------------------------------------------------
ssm_validate_win:
    test    rdi, rdi
    jz      .ssm_vw_bad
    cmp     esi, 1
    jl      .ssm_vw_bad
    cmp     esi, SSM_MAX_SLOTS
    jg      .ssm_vw_bad
    cmp     edx, esi            ; unsigned: rejects loop_start < 0 or >= n_slots
    jae     .ssm_vw_bad
    test    ecx, ecx
    js      .ssm_vw_bad
    cmp     ecx, esi
    jb      .ssm_vw_c_ok
    lea     ecx, [esi - 1]
.ssm_vw_c_ok:
    cmp     edx, ecx
    ja      .ssm_vw_bad
    xor     eax, eax
    ret
.ssm_vw_bad:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_mark_branch_targets(rdi=buf, esi=n_slots)
; Clears g_ssm_br_tgt[0..n_slots-1] and marks every valid BRA (0x947) target.
; ----------------------------------------------------------------------------
ssm_mark_branch_targets:
    push    rbx
    mov     rbx, rdi
    lea     rdi, [rel g_ssm_br_tgt]
    xor     eax, eax
    mov     ecx, esi
    rep     stosb
    lea     r8, [rel g_ssm_br_tgt]
    xor     ecx, ecx
.ssm_mbt_lp:
    cmp     ecx, esi
    jge     .ssm_mbt_done
    mov     rax, rcx
    shl     rax, 4
    mov     r9,  [rbx + rax + 0]    ; lo
    mov     edx, r9d
    and     edx, 0xFFF
    cmp     edx, 0x947              ; BRA
    jne     .ssm_mbt_nxt
    mov     r10, [rbx + rax + 8]    ; hi
    ; 50-bit signed byte offset T = lo[63:32] | (hi[17:0] << 32)
    shr     r9, 32
    and     r10, 0x3FFFF
    shl     r10, 32
    or      r9, r10
    shl     r9, 14
    sar     r9, 14                  ; sign-extended byte offset
    ; target_byte = (slot + 1) * 16 + T
    lea     r11, [rax + 16]
    add     r11, r9
    test    r11, 15
    jnz     .ssm_mbt_nxt
    sar     r11, 4
    cmp     r11, 0
    jl      .ssm_mbt_nxt
    movsxd  rdx, esi
    cmp     r11, rdx
    jge     .ssm_mbt_nxt
    mov     byte [r8 + r11], 1
.ssm_mbt_nxt:
    inc     ecx
    jmp     .ssm_mbt_lp
.ssm_mbt_done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_set_reg_range(rdi=mask256_ptr, esi=base_reg, edx=count)
; Sets bits [base_reg .. base_reg+count-1] in 256-bit mask, skipping RZ (255).
; Clobbers rax, rcx, r8, r9.
; ----------------------------------------------------------------------------
ssm_set_reg_range:
    test    edx, edx
    jz      .ssm_srr_done
    cmp     esi, 255
    jae     .ssm_srr_done
    xor     r8d, r8d
.ssm_srr_lp:
    lea     ecx, [esi + r8d]
    cmp     ecx, 255
    jae     .ssm_srr_done
    mov     r9d, ecx
    shr     r9d, 6
    and     ecx, 63
    mov     eax, 1
    shl     rax, cl
    or      [rdi + r9*8], rax
    inc     r8d
    cmp     r8d, edx
    jb      .ssm_srr_lp
.ssm_srr_done:
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_mem_width(rsi=hi) -> al in {1, 2, 4}
; Extracts SM70 LDG/STG/LDS/STS bundle width from hi[11:9].
; ----------------------------------------------------------------------------
ssm_mem_width:
    mov     rax, rsi
    shr     rax, 9
    and     eax, 7
    cmp     eax, 6
    je      .ssm_mw_4
    cmp     eax, 5
    je      .ssm_mw_2
    mov     al, 1
    ret
.ssm_mw_2:
    mov     al, 2
    ret
.ssm_mw_4:
    mov     al, 4
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_decode_rw(rdi=lo, rsi=hi, rdx=out_rw)
; Decodes a 128-bit Volta SM70 instruction into SSM_RW_* struct (72 bytes).
; Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
ssm_decode_rw:
    push    rbx
    push    r12
    mov     rbx, rdi                ; lo
    mov     r12, rdx                ; out_rw

    ; Zero 72 bytes (9 qwords)
    xor     eax, eax
    mov     [r12 + 0],  rax
    mov     [r12 + 8],  rax
    mov     [r12 + 16], rax
    mov     [r12 + 24], rax
    mov     [r12 + 32], rax
    mov     [r12 + 40], rax
    mov     [r12 + 48], rax
    mov     [r12 + 56], rax
    mov     [r12 + 64], rax

    ; All-zero padding slot
    mov     rax, rbx
    or      rax, rsi
    jnz     .ssm_drw_nonzero
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_drw_ret

.ssm_drw_nonzero:
    test    rbx, rbx
    jz      .ssm_drw_unknown

    ; Guard predicate: lo[15:12] & 7 (< 7 => P0..P6)
    mov     ecx, ebx
    shr     ecx, 12
    and     ecx, 7
    cmp     ecx, 7
    je      .ssm_drw_noguard
    mov     eax, 1
    shl     eax, cl
    mov     [r12 + SSM_RW_RPREDS], al
.ssm_drw_noguard:

    ; Dispatch 12-bit opcode lo[11:0]
    mov     eax, ebx
    and     eax, 0xFFF

    ; --- 3-src reg-B pure ALU (D=1, A=1, B=1, C=1) ---
    cmp     eax, 0x210              ; IADD3 (reg) / IADD3.X
    je      .ssm_op_iadd3_r
    cmp     eax, 0x212              ; LOP3.LUT (reg)
    je      .ssm_op_alu3r
    cmp     eax, 0x216              ; PRMT (reg)
    je      .ssm_op_alu3r
    cmp     eax, 0x219              ; SHF (reg)
    je      .ssm_op_alu3r
    cmp     eax, 0x223              ; FFMA (reg)
    je      .ssm_op_alu3r
    cmp     eax, 0x224              ; IMAD (reg)
    je      .ssm_op_alu3r
    cmp     eax, 0x226              ; IDP.4A.S8.S8
    je      .ssm_op_alu3r
    cmp     eax, 0x231              ; HFMA2 (reg)
    je      .ssm_op_alu3r

    ; --- 3-src imm-B pure ALU (D=1, A=1, B=0, C=1) ---
    cmp     eax, 0x810              ; IADD3 (imm) / IADD3.X
    je      .ssm_op_iadd3_i
    cmp     eax, 0x812              ; LOP3.LUT (imm)
    je      .ssm_op_alu3i
    cmp     eax, 0x816              ; PRMT (imm)
    je      .ssm_op_alu3i
    cmp     eax, 0x819              ; SHF (imm)
    je      .ssm_op_alu3i
    cmp     eax, 0x823              ; FFMA (imm)
    je      .ssm_op_alu3i
    cmp     eax, 0x824              ; IMAD (imm)
    je      .ssm_op_alu3i
    cmp     eax, 0x424              ; IMAD.MOV (imm)
    je      .ssm_op_alu3i
    cmp     eax, 0x624              ; IMAD.MOV (cbuf)
    je      .ssm_op_alu3i

    ; --- 2-src reg-B pure ALU (D=1, A=1, B=1, C=0) ---
    cmp     eax, 0x220              ; FMUL (reg)
    je      .ssm_op_alu2r
    cmp     eax, 0x221              ; FADD / FSUB (reg)
    je      .ssm_op_alu2r
    cmp     eax, 0x232              ; HMUL2 (reg)
    je      .ssm_op_alu2r
    cmp     eax, 0x230              ; HADD2 / HADD2.F32
    je      .ssm_op_hadd2

    ; --- 2-src imm-B pure ALU (D=1, A=1, B=0, C=0) ---
    cmp     eax, 0x820              ; FMUL (imm)
    je      .ssm_op_alu2i
    cmp     eax, 0x421              ; FADD (imm)
    je      .ssm_op_alu2i

    ; --- Select / FMNMX (reads Q = hi[25:23]) ---
    cmp     eax, 0x207              ; SEL (reg)
    je      .ssm_op_sel_r
    cmp     eax, 0x208              ; FSEL (reg)
    je      .ssm_op_sel_r
    cmp     eax, 0x209              ; FMNMX (reg)
    je      .ssm_op_sel_r
    cmp     eax, 0x807              ; SEL (imm)
    je      .ssm_op_sel_i

    ; --- Predicate comparisons (ISETP / FSETP) ---
    cmp     eax, 0x20B              ; FSETP (reg)
    je      .ssm_op_setp_r
    cmp     eax, 0x20C              ; ISETP (reg)
    je      .ssm_op_setp_r
    cmp     eax, 0x80C              ; ISETP (imm)
    je      .ssm_op_setp_i

    ; --- IMAD.WIDE (64-bit D:D+1 and C:C+1 pairs!) ---
    cmp     eax, 0x225              ; IMAD.WIDE (reg)
    je      .ssm_op_imadw_r
    cmp     eax, 0x825              ; IMAD.WIDE (imm)
    je      .ssm_op_imadw_i

    ; --- Tensor Core HMMA.884 ---
    cmp     eax, 0x236
    je      .ssm_op_hmma

    ; --- Memory ops ---
    cmp     eax, 0x381              ; LDG.E.*
    je      .ssm_op_ldg
    cmp     eax, 0x386              ; STG.E.*
    je      .ssm_op_stg
    cmp     eax, 0x984              ; LDS.*
    je      .ssm_op_lds
    cmp     eax, 0x388              ; STS.*
    je      .ssm_op_sts
    cmp     eax, 0x3A8              ; ATOMG.*
    je      .ssm_op_atomg

    ; --- Variable-latency XU / SFU 32-bit (D=1, B=1) ---
    cmp     eax, 0x304              ; F2F.F16.F32
    je      .ssm_op_xu1
    cmp     eax, 0x305              ; F2I.*
    je      .ssm_op_xu1
    cmp     eax, 0x306              ; I2F
    je      .ssm_op_xu1
    cmp     eax, 0x308              ; MUFU.*
    je      .ssm_op_xu1
    cmp     eax, 0x309              ; POPC
    je      .ssm_op_xu1

    ; --- FP64 (2-reg bundles) ---
    cmp     eax, 0x228              ; DMUL
    je      .ssm_op_dmul
    cmp     eax, 0x229              ; DADD
    je      .ssm_op_dadd
    cmp     eax, 0x22B              ; DFMA
    je      .ssm_op_dfma
    cmp     eax, 0x310              ; F2F.F32.F64
    je      .ssm_op_f2f_32_64
    cmp     eax, 0x312              ; I2F.F64.U32
    je      .ssm_op_i2f_64_32
    cmp     eax, 0x313              ; FRND.F64
    je      .ssm_op_frnd_64

    ; --- Warp / predicate / special pinned ops ---
    cmp     eax, 0x589              ; SHFL.IDX (reg)
    je      .ssm_op_shfl_r
    cmp     eax, 0xF89              ; SHFL (imm)
    je      .ssm_op_shfl_i
    cmp     eax, 0x803              ; P2R
    je      .ssm_op_p2r
    cmp     eax, 0x804              ; R2P
    je      .ssm_op_r2p
    cmp     eax, 0x805              ; CS2R (64-bit pair D:D+1)
    je      .ssm_op_cs2r
    cmp     eax, 0x806              ; VOTE
    je      .ssm_op_vote
    cmp     eax, 0x919              ; S2R
    je      .ssm_op_s2r

    ; --- Control flow & barrier/no-reg ops ---
    cmp     eax, 0x918              ; NOP
    je      .ssm_op_pinned_noreg
    cmp     eax, 0x98F              ; CCTL
    je      .ssm_op_pinned_noreg
    cmp     eax, 0x992              ; MEMBAR
    je      .ssm_op_pinned_noreg
    cmp     eax, 0x9AB              ; ERRBAR
    je      .ssm_op_pinned_noreg
    cmp     eax, 0x947              ; BRA
    je      .ssm_op_ctrl_flow
    cmp     eax, 0x948              ; WARPSYNC
    je      .ssm_op_ctrl_flow
    cmp     eax, 0x94D              ; EXIT
    je      .ssm_op_ctrl_flow
    cmp     eax, 0xB1D              ; BAR.SYNC
    je      .ssm_op_ctrl_flow

.ssm_drw_unknown:
    mov     word [r12 + SSM_RW_FLAGS], (SSM_F_UNKNOWN | SSM_F_BARRIER)
    jmp     .ssm_drw_ret

.ssm_op_iadd3_r:
    mov     dword [r12 + SSM_RW_DCNT], 0x01010101   ; d=1,a=1,b=1,c=1
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_add_p_p2_q
.ssm_op_iadd3_i:
    mov     dword [r12 + SSM_RW_DCNT], 0x01000101   ; d=1,a=1,b=0,c=1
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_add_p_p2_q
.ssm_op_alu3r:
    mov     dword [r12 + SSM_RW_DCNT], 0x01010101
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_fill_masks
.ssm_op_alu3i:
    mov     dword [r12 + SSM_RW_DCNT], 0x01000101
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_fill_masks
.ssm_op_alu2r:
    mov     dword [r12 + SSM_RW_DCNT], 0x00010101
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_fill_masks
.ssm_op_hadd2:
    mov     dword [r12 + SSM_RW_DCNT], 0x00010101
    test    rsi, 0x4000             ; HADD2.F32 fixes B=RZ (255)
    jz      .ssm_hadd2_go
    mov     byte [r12 + SSM_RW_BCNT], 0
.ssm_hadd2_go:
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_fill_masks
.ssm_op_alu2i:
    mov     dword [r12 + SSM_RW_DCNT], 0x00000101
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_fill_masks
.ssm_op_sel_r:
    mov     dword [r12 + SSM_RW_DCNT], 0x00010101
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_add_q
.ssm_op_sel_i:
    mov     dword [r12 + SSM_RW_DCNT], 0x00000101
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_add_q
.ssm_op_setp_r:
    mov     dword [r12 + SSM_RW_DCNT], 0x00010100   ; d=0,a=1,b=1,c=0
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_add_p_p2_q
.ssm_op_setp_i:
    mov     dword [r12 + SSM_RW_DCNT], 0x00000100   ; d=0,a=1,b=0,c=0
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_add_p_p2_q
.ssm_op_imadw_r:
    mov     dword [r12 + SSM_RW_DCNT], 0x02010102   ; d=2,a=1,b=1,c=2
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_fill_masks
.ssm_op_imadw_i:
    mov     dword [r12 + SSM_RW_DCNT], 0x02000102   ; d=2,a=1,b=0,c=2
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_PURE_ALU
    jmp     .ssm_fill_masks
.ssm_op_hmma:
    mov     dword [r12 + SSM_RW_DCNT], 0x02020202   ; d=2,a=2,b=2,c=2
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_HMMA
    jmp     .ssm_fill_masks
.ssm_op_ldg:
    call    ssm_mem_width
    mov     [r12 + SSM_RW_DCNT], al
    mov     byte [r12 + SSM_RW_ACNT], 2             ; 64-bit addr pair Ra:Ra+1
    mov     ax, SSM_F_LOAD
    test    rsi, 0x10000                            ; .STRONG acquire/coherent
    jz      .ssm_ldg_fl
    or      ax, SSM_F_BARRIER
.ssm_ldg_fl:
    mov     [r12 + SSM_RW_FLAGS], ax
    jmp     .ssm_fill_masks
.ssm_op_stg:
    call    ssm_mem_width
    mov     byte [r12 + SSM_RW_ACNT], 2             ; 64-bit addr pair Ra:Ra+1
    mov     [r12 + SSM_RW_BCNT], al
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_fill_masks
.ssm_op_lds:
    call    ssm_mem_width
    mov     [r12 + SSM_RW_DCNT], al
    mov     byte [r12 + SSM_RW_ACNT], 1
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_LOAD
    jmp     .ssm_fill_masks
.ssm_op_sts:
    call    ssm_mem_width
    mov     byte [r12 + SSM_RW_ACNT], 1
    mov     [r12 + SSM_RW_BCNT], al
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_fill_masks
.ssm_op_atomg:
    mov     dword [r12 + SSM_RW_DCNT], 0x00010201   ; d=1,a=2,b=1,c=0
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_add_p
.ssm_op_xu1:
    mov     dword [r12 + SSM_RW_DCNT], 0x00010001   ; d=1,a=0,b=1,c=0
    jmp     .ssm_fill_masks
.ssm_op_dmul:
    mov     dword [r12 + SSM_RW_DCNT], 0x00020202   ; d=2,a=2,b=2,c=0
    jmp     .ssm_fill_masks
.ssm_op_dadd:
    mov     dword [r12 + SSM_RW_DCNT], 0x02000202   ; d=2,a=2,b=0,c=2
    jmp     .ssm_fill_masks
.ssm_op_dfma:
    mov     dword [r12 + SSM_RW_DCNT], 0x02020202   ; d=2,a=2,b=2,c=2
    jmp     .ssm_fill_masks
.ssm_op_f2f_32_64:
    mov     dword [r12 + SSM_RW_DCNT], 0x00020001   ; d=1,a=0,b=2,c=0
    jmp     .ssm_fill_masks
.ssm_op_i2f_64_32:
    mov     dword [r12 + SSM_RW_DCNT], 0x00010002   ; d=2,a=0,b=1,c=0
    jmp     .ssm_fill_masks
.ssm_op_frnd_64:
    mov     dword [r12 + SSM_RW_DCNT], 0x00020002   ; d=2,a=0,b=2,c=0
    jmp     .ssm_fill_masks
.ssm_op_shfl_r:
    mov     dword [r12 + SSM_RW_DCNT], 0x00010101   ; d=1,a=1,b=1,c=0
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_add_p
.ssm_op_shfl_i:
    mov     dword [r12 + SSM_RW_DCNT], 0x00000101   ; d=1,a=1,b=0,c=0
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_add_p
.ssm_op_p2r:
    mov     dword [r12 + SSM_RW_DCNT], 0x00000101   ; d=1,a=1,b=0,c=0
    or      byte [r12 + SSM_RW_RPREDS], 0x7F
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_fill_masks
.ssm_op_r2p:
    mov     dword [r12 + SSM_RW_DCNT], 0x00000100   ; d=0,a=1,b=0,c=0
    or      byte [r12 + SSM_RW_WPREDS], 0x7F
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_fill_masks
.ssm_op_cs2r:
    mov     byte [r12 + SSM_RW_DCNT], 2             ; 64-bit pair D:D+1
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_fill_masks
.ssm_op_vote:
    mov     byte [r12 + SSM_RW_DCNT], 1
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_add_p_q
.ssm_op_s2r:
    mov     byte [r12 + SSM_RW_DCNT], 1
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_fill_masks
.ssm_op_pinned_noreg:
    mov     word [r12 + SSM_RW_FLAGS], SSM_F_BARRIER
    jmp     .ssm_drw_ret
.ssm_op_ctrl_flow:
    mov     word [r12 + SSM_RW_FLAGS], (SSM_F_BARRIER | SSM_F_CTRL_FLOW)
    jmp     .ssm_drw_ret

; Predicate field helpers (P=hi[19:17], P2=hi[22:20], Q=hi[25:23])
.ssm_add_p_p2_q:
    mov     rax, rsi
    shr     rax, 20
    and     eax, 7
    cmp     eax, 7
    je      .ssm_add_p_q
    mov     ecx, eax
    mov     eax, 1
    shl     eax, cl
    or      [r12 + SSM_RW_WPREDS], al
.ssm_add_p_q:
    mov     rax, rsi
    shr     rax, 17
    and     eax, 7
    cmp     eax, 7
    je      .ssm_add_q
    mov     ecx, eax
    mov     eax, 1
    shl     eax, cl
    or      [r12 + SSM_RW_WPREDS], al
.ssm_add_q:
    mov     rax, rsi
    shr     rax, 23
    and     eax, 7
    cmp     eax, 7
    je      .ssm_fill_masks
    mov     ecx, eax
    mov     eax, 1
    shl     eax, cl
    or      [r12 + SSM_RW_RPREDS], al
    jmp     .ssm_fill_masks
.ssm_add_p:
    mov     rax, rsi
    shr     rax, 17
    and     eax, 7
    cmp     eax, 7
    je      .ssm_fill_masks
    mov     ecx, eax
    mov     eax, 1
    shl     eax, cl
    or      [r12 + SSM_RW_WPREDS], al

.ssm_fill_masks:
    ; D -> w_regs
    movzx   edx, byte [r12 + SSM_RW_DCNT]
    test    edx, edx
    jz      .ssm_fm_a
    mov     rax, rbx
    shr     rax, 16
    and     eax, 255
    lea     rdi, [r12 + SSM_RW_WREGS]
    mov     r10, rsi
    mov     esi, eax
    call    ssm_set_reg_range
    mov     rsi, r10
.ssm_fm_a:
    movzx   edx, byte [r12 + SSM_RW_ACNT]
    test    edx, edx
    jz      .ssm_fm_b
    mov     rax, rbx
    shr     rax, 24
    and     eax, 255
    lea     rdi, [r12 + SSM_RW_RREGS]
    mov     r10, rsi
    mov     esi, eax
    call    ssm_set_reg_range
    mov     rsi, r10
.ssm_fm_b:
    movzx   edx, byte [r12 + SSM_RW_BCNT]
    test    edx, edx
    jz      .ssm_fm_c
    mov     rax, rbx
    shr     rax, 32
    and     eax, 255
    lea     rdi, [r12 + SSM_RW_RREGS]
    mov     r10, rsi
    mov     esi, eax
    call    ssm_set_reg_range
    mov     rsi, r10
.ssm_fm_c:
    movzx   edx, byte [r12 + SSM_RW_CCNT]
    test    edx, edx
    jz      .ssm_drw_ret
    mov     eax, esi
    and     eax, 255
    lea     rdi, [r12 + SSM_RW_RREGS]
    mov     esi, eax
    call    ssm_set_reg_range
.ssm_drw_ret:
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_masks_overlap(rdi=m1, rsi=m2) -> eax = 1 if (m1 & m2) != 0
; ----------------------------------------------------------------------------
ssm_masks_overlap:
    mov     rax, [rdi + 0]
    and     rax, [rsi + 0]
    jnz     .ssm_mo_yes
    mov     rax, [rdi + 8]
    and     rax, [rsi + 8]
    jnz     .ssm_mo_yes
    mov     rax, [rdi + 16]
    and     rax, [rsi + 16]
    jnz     .ssm_mo_yes
    mov     rax, [rdi + 24]
    and     rax, [rsi + 24]
    jnz     .ssm_mo_yes
    xor     eax, eax
    ret
.ssm_mo_yes:
    mov     eax, 1
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_is_ctrl_flow_op(eax = lo & 0xfff) -> ZF=1 if BB break
; ----------------------------------------------------------------------------
ssm_is_ctrl_flow_op:
    cmp     eax, 0x947              ; BRA
    je      .ssm_icf_yes
    cmp     eax, 0x94D              ; EXIT
    je      .ssm_icf_yes
    cmp     eax, 0xB1D              ; BAR.SYNC
    je      .ssm_icf_yes
    cmp     eax, 0x948              ; WARPSYNC
.ssm_icf_yes:
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_slot_arm_mask(rsi = hi) -> eax = 6-bit mask of wr/rd in 0..5
; Clobbers ONLY rax and flags (preserves rcx, rdx, rsi, r8-r11).
; ----------------------------------------------------------------------------
ssm_slot_arm_mask:
    push    rcx
    push    rdx
    xor     eax, eax
    mov     rdx, rsi
    shr     rdx, 46
    mov     ecx, edx
    and     ecx, 7
    cmp     ecx, 6
    jae     .ssm_sam_rd
    bts     eax, ecx
.ssm_sam_rd:
    shr     edx, 3
    and     edx, 7
    cmp     edx, 6
    jae     .ssm_sam_done
    bts     eax, edx
.ssm_sam_done:
    pop     rdx
    pop     rcx
    ret

; ----------------------------------------------------------------------------
; Internal: ssm_bar_is_drained_before(rdi=buf, esi=slot_p, edx=bar) -> eax (0/1)
; Sound single-basic-block backward check proving barrier `bar` (0..5) is not
; live entering `slot_p` (before slot_p's wr/rd arm executes).
; Assumes g_ssm_br_tgt[] is already populated.
; ----------------------------------------------------------------------------
ssm_bar_is_drained_before:
    ; First check if slot_p itself is unpredicated and waits on `bar`
    mov     rax, rsi
    shl     rax, 4
    mov     r8, [rdi + rax + 0]     ; lo_p
    mov     r9, [rdi + rax + 8]     ; hi_p
    mov     ecx, r8d
    shr     ecx, 12
    and     ecx, 15
    cmp     ecx, 7                  ; PRED_PT
    jne     .ssm_bdb_back
    mov     r10, r9
    shr     r10, 52
    bt      r10d, edx
    jc      .ssm_bdb_yes
.ssm_bdb_back:
    lea     r11, [rel g_ssm_br_tgt]
    cmp     byte [r11 + rsi], 0     ; branch enters directly at slot_p
    jne     .ssm_bdb_no
    test    esi, esi
    jz      .ssm_bdb_yes            ; kernel entry: all scoreboards clear
    lea     ecx, [esi - 1]
.ssm_bdb_lp:
    mov     rax, rcx
    shl     rax, 4
    mov     r8, [rdi + rax + 0]
    mov     r9, [rdi + rax + 8]
    ; Stop on control-flow / CTA barrier instructions
    mov     eax, r8d
    and     eax, 0xFFF
    cmp     eax, 0x947              ; BRA
    je      .ssm_bdb_no
    cmp     eax, 0x94D              ; EXIT
    je      .ssm_bdb_no
    cmp     eax, 0xB1D              ; BAR.SYNC
    je      .ssm_bdb_no
    cmp     eax, 0x948              ; WARPSYNC
    je      .ssm_bdb_no
    ; Going backward: wr/rd runs AFTER wait on slot k, so check wr/rd first!
    mov     r10, r9
    shr     r10, 46
    mov     eax, r10d
    and     eax, 7
    cmp     eax, edx
    je      .ssm_bdb_no
    shr     r10d, 3
    mov     eax, r10d
    and     eax, 7
    cmp     eax, edx
    je      .ssm_bdb_no
    ; Now check unpredicated wait on `bar`
    mov     eax, r8d
    shr     eax, 12
    and     eax, 15
    cmp     eax, 7
    jne     .ssm_bdb_step
    mov     r10, r9
    shr     r10, 52
    bt      r10d, edx
    jc      .ssm_bdb_yes
.ssm_bdb_step:
    cmp     byte [r11 + rcx], 0     ; branch can enter at slot k, skipping k-1
    jne     .ssm_bdb_no
    test    ecx, ecx
    jz      .ssm_bdb_yes
    dec     ecx
    jmp     .ssm_bdb_lp
.ssm_bdb_yes:
    mov     eax, 1
    ret
.ssm_bdb_no:
    xor     eax, eax
    ret

; ============================================================================
; M1: ssm_mutate_m1_ctrl(rdi=buf, esi=n_slots, edx=loop_start, ecx=loop_end,
;                        r8d=k_edits) -> eax (count of mutated slots)
; ============================================================================
ssm_mutate_m1_ctrl:
    call    ssm_validate_win
    test    eax, eax
    jnz     .ssm_m1_zero

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     rbx, rdi                ; buf
    mov     r12d, esi               ; n_slots
    mov     r13d, r8d               ; k_edits
    cmp     r13d, 1
    jge     .ssm_m1_k_lo_ok
    mov     r13d, 1
.ssm_m1_k_lo_ok:
    cmp     r13d, 4
    jle     .ssm_m1_k_hi_ok
    mov     r13d, 4
.ssm_m1_k_hi_ok:

    ; Gather eligible slots in [loop_start..loop_end]
    ; Skip lo==0, NOP (0x918), EXIT (0x94d), BRA (0x947), BAR (0xb1d)
    lea     r14, [rel g_ssm_cand_idx]
    xor     r15d, r15d              ; n_cand
    mov     ebp, edx                ; slot = loop_start
.ssm_m1_scan:
    cmp     ebp, ecx
    jg      .ssm_m1_scan_done
    mov     rax, rbp
    shl     rax, 4
    mov     r9, [rbx + rax + 0]
    test    r9, r9
    jz      .ssm_m1_scan_nxt
    and     r9d, 0xFFF
    cmp     r9d, 0x918              ; NOP
    je      .ssm_m1_scan_nxt
    cmp     r9d, 0x94D              ; EXIT
    je      .ssm_m1_scan_nxt
    cmp     r9d, 0x947              ; BRA
    je      .ssm_m1_scan_nxt
    cmp     r9d, 0xB1D              ; BAR.SYNC
    je      .ssm_m1_scan_nxt
    mov     [r14 + r15*2], bp
    inc     r15d
.ssm_m1_scan_nxt:
    inc     ebp
    jmp     .ssm_m1_scan

.ssm_m1_scan_done:
    test    r15d, r15d
    jz      .ssm_m1_done_none

    xor     ebp, ebp                ; mutated_count = 0
.ssm_m1_edit_lp:
    cmp     ebp, r13d
    jge     .ssm_m1_done
    test    r15d, r15d
    jz      .ssm_m1_done

    ; Pop random distinct slot from g_ssm_cand_idx[0..r15d-1]
    mov     edi, r15d
    call    ssm_rng_bound
    movzx   edx, word [r14 + rax*2] ; slot index s
    dec     r15d
    movzx   ecx, word [r14 + r15*2]
    mov     [r14 + rax*2], cx
    mov     [rsp + 0], edx          ; save slot index s

    ; Pick sub-mutation: 0..59 stall delta, 60..79 no_yield toggle, 80..99 .reuse toggle
    mov     edi, 100
    call    ssm_rng_bound
    mov     edx, [rsp + 0]
    mov     rcx, rdx
    shl     rcx, 4
    mov     r8, [rbx + rcx + 0]     ; lo (read-only!)
    mov     r9, [rbx + rcx + 8]     ; hi
    mov     r10, r9                 ; orig_hi

    cmp     eax, 60
    jb      .ssm_m1_do_stall
    cmp     eax, 80
    jb      .ssm_m1_do_yield

    ; --- Sub-op: toggle safe .reuse bit (hi[58]=A, hi[59]=B, hi[60]=C) ---
    mov     eax, r8d
    and     eax, 0xFFF
    xor     r11d, r11d              ; field_allow: bit0=A, bit1=B, bit2=C
    cmp     eax, 0x210              ; IADD3 (reg)
    je      .ssm_m1_r_abc
    cmp     eax, 0x212              ; LOP3 (reg)
    je      .ssm_m1_r_abc
    cmp     eax, 0x223              ; FFMA (reg)
    je      .ssm_m1_r_abc
    cmp     eax, 0x224              ; IMAD (reg)
    je      .ssm_m1_r_abc
    cmp     eax, 0x231              ; HFMA2 (reg)
    je      .ssm_m1_r_abc
    cmp     eax, 0x810              ; IADD3 (imm: NEVER B!)
    je      .ssm_m1_r_ac
    cmp     eax, 0x812              ; LOP3 (imm: NEVER B!)
    je      .ssm_m1_r_ac
    cmp     eax, 0x220              ; FMUL (reg: A, B only)
    je      .ssm_m1_r_ab
    cmp     eax, 0x221              ; FADD (reg: A, B only)
    je      .ssm_m1_r_ab
    cmp     eax, 0x232              ; HMUL2 (reg: A, B only)
    je      .ssm_m1_r_ab
    cmp     eax, 0x230              ; HADD2 / HADD2.F32
    jne     .ssm_m1_do_stall
    mov     r11d, 0x03
    test    r9, 0x4000              ; HADD2.F32 fixes B=RZ
    jz      .ssm_m1_r_chk
    mov     r11d, 0x01
    jmp     .ssm_m1_r_chk
.ssm_m1_r_abc:
    mov     r11d, 0x07
    jmp     .ssm_m1_r_chk
.ssm_m1_r_ac:
    mov     r11d, 0x05
    jmp     .ssm_m1_r_chk
.ssm_m1_r_ab:
    mov     r11d, 0x03
.ssm_m1_r_chk:
    ; Filter out RZ (255) and avoid setting reuse on self-overwritten reg (op == D)
    mov     rcx, r8
    shr     rcx, 16
    and     ecx, 255                ; D
    xor     edi, edi                ; safe_mask
    ; Check A (lo[31:24], hi[58])
    test    r11d, 1
    jz      .ssm_m1_r_chk_b
    mov     rax, r8
    shr     rax, 24
    and     eax, 255
    cmp     eax, 255
    je      .ssm_m1_r_chk_b
    bt      r9, 58
    jc      .ssm_m1_r_ok_a          ; always allow clearing existing reuse
    cmp     eax, ecx
    je      .ssm_m1_r_chk_b
.ssm_m1_r_ok_a:
    or      edi, 1
.ssm_m1_r_chk_b:
    test    r11d, 2
    jz      .ssm_m1_r_chk_c
    mov     rax, r8
    shr     rax, 32
    and     eax, 255
    cmp     eax, 255
    je      .ssm_m1_r_chk_c
    bt      r9, 59
    jc      .ssm_m1_r_ok_b
    cmp     eax, ecx
    je      .ssm_m1_r_chk_c
.ssm_m1_r_ok_b:
    or      edi, 2
.ssm_m1_r_chk_c:
    test    r11d, 4
    jz      .ssm_m1_r_pick
    mov     eax, r9d
    and     eax, 255
    cmp     eax, 255
    je      .ssm_m1_r_pick
    bt      r9, 60
    jc      .ssm_m1_r_ok_c
    cmp     eax, ecx
    je      .ssm_m1_r_pick
.ssm_m1_r_ok_c:
    or      edi, 4
.ssm_m1_r_pick:
    test    edi, edi
    jz      .ssm_m1_do_stall
    call    ssm_pick_set_bit        ; eax in {0, 1, 2}
    mov     edx, [rsp + 0]
    mov     rcx, rdx
    shl     rcx, 4
    mov     r9, [rbx + rcx + 8]
    mov     r10, r9
    add     eax, 58
    btc     r9, rax
    jmp     .ssm_m1_commit

    ; --- Sub-op: toggle hi[45] (no_yield) when stall <= 11 ---
.ssm_m1_do_yield:
    mov     rax, r9
    shr     rax, 41
    and     eax, 15
    cmp     eax, 11
    ja      .ssm_m1_do_stall
    btc     r9, 45
    jmp     .ssm_m1_commit

    ; --- Sub-op: stall delta in {-3,-2,-1,+1,+2,+3}, clamped to [1..15] ---
.ssm_m1_do_stall:
    mov     edi, 6
    call    ssm_rng_bound
    lea     rcx, [rel ssm_stall_deltas]
    movsx   r11d, byte [rcx + rax]  ; delta in {-3,-2,-1,+1,+2,+3}
    mov     edx, [rsp + 0]
    mov     rcx, rdx
    shl     rcx, 4
    mov     r9, [rbx + rcx + 8]
    mov     r10, r9
    mov     rax, r9
    shr     rax, 41
    and     eax, 15                 ; old_stall

    ; Law 3 arm-window minimum: min_stall = 2 if slot s arms a barrier waited at s+1
    mov     edi, 1                  ; min_stall = 1
    lea     ecx, [edx + 1]
    cmp     ecx, r12d
    jge     .ssm_m1_min_ok
    push    rax
    mov     rsi, r9
    call    ssm_slot_arm_mask
    mov     r8d, eax
    pop     rax
    test    r8d, r8d
    jz      .ssm_m1_min_ok
    lea     ecx, [edx + 1]
    shl     rcx, 4
    mov     rsi, [rbx + rcx + 8]
    shr     rsi, 52
    and     esi, 0x3F
    test    r8d, esi
    jz      .ssm_m1_min_ok
    mov     edi, 2
.ssm_m1_min_ok:
    ; new_stall = clamp(old_stall + delta, min_stall, 15)
    lea     ecx, [eax + r11d]
    cmp     ecx, edi
    jge     .ssm_m1_st_hi
    mov     ecx, edi
.ssm_m1_st_hi:
    cmp     ecx, 15
    jle     .ssm_m1_st_diff
    mov     ecx, 15
.ssm_m1_st_diff:
    cmp     ecx, eax
    jne     .ssm_m1_st_set
    ; Clamping matched old_stall: flip delta direction
    neg     r11d
    lea     ecx, [eax + r11d]
    cmp     ecx, edi
    jge     .ssm_m1_st_hi2
    mov     ecx, edi
.ssm_m1_st_hi2:
    cmp     ecx, 15
    jle     .ssm_m1_st_set
    mov     ecx, 15
.ssm_m1_st_set:
    mov     rax, SSM_HI_STALL_MASK
    not     rax
    and     r9, rax
    mov     eax, ecx
    and     eax, 15
    shl     rax, 41
    or      r9, rax

.ssm_m1_commit:
    ; Enforce Law 1: stall >= 12 => no_yield (hi[45]) MUST be 0!
    mov     rax, r9
    shr     rax, 41
    and     eax, 15
    cmp     eax, 12
    jb      .ssm_m1_law1_ok
    btr     r9, 45
.ssm_m1_law1_ok:
    ; Enforce hi[63:62] == 0
    mov     rax, SSM_HI_CLEAR_TOP2
    and     r9, rax
    cmp     r9, r10
    je      .ssm_m1_edit_lp         ; unchanged (should not occur)
    mov     edx, [rsp + 0]
    mov     rcx, rdx
    shl     rcx, 4
    mov     [rbx + rcx + 8], r9
    mov     [rel g_ssm_last_slot], edx
    mov     dword [rel g_ssm_last_op], SSM_OPID_M1
    inc     ebp
    jmp     .ssm_m1_edit_lp

.ssm_m1_done:
    mov     eax, ebp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ssm_m1_done_none:
    xor     eax, eax
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ssm_m1_zero:
    xor     eax, eax
    ret

; ============================================================================
; M2: ssm_mutate_m2_bar(rdi=buf, esi=n_slots, edx=loop_start, ecx=loop_end)
;   -> eax = 1 if remapped, 0 if skipped.
; Strategy A: remap a self-contained straight-line [p..w] interval inside
;   [loop_start..loop_end] to a free/drained barrier b_new in 0..5.
; Strategy B: if no isolated interval + b_new exists, swap two distinct
;   barriers (b1, b2) in 0..5 uniformly across [0..n_slots-1] (with b1 used
;   in [loop_start..loop_end]).
; Never emits reserved barrier 6 or touches unused sentinel 7.
; ============================================================================
ssm_mutate_m2_bar:
    call    ssm_validate_win
    test    eax, eax
    jnz     .ssm_m2_zero

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; [rsp+0]=loop_start, [rsp+4]=loop_end, [rsp+8]=used_kernel, [rsp+12]=used_loop
    ; [rsp+16]=n_cand, [rsp+20]=cur_p, [rsp+24]=cur_b, [rsp+28]=cur_w
    mov     rbx, rdi                ; buf
    mov     r12d, esi               ; n_slots
    mov     [rsp + 32], esi         ; save n_slots
    mov     [rsp + 0], edx
    mov     [rsp + 4], ecx

    ; Mark branch targets across whole kernel
    mov     rdi, rbx
    mov     esi, r12d
    call    ssm_mark_branch_targets

    ; Compute used_kernel (all slots) and used_loop ([loop_start..loop_end])
    xor     r13d, r13d              ; used_kernel
    xor     r14d, r14d              ; used_loop
    xor     ebp, ebp
.ssm_m2_umask:
    cmp     ebp, r12d
    jge     .ssm_m2_umask_done
    mov     rax, rbp
    shl     rax, 4
    mov     rsi, [rbx + rax + 8]
    call    ssm_slot_arm_mask       ; eax = wr/rd bits (0..5)
    mov     rdx, rsi
    shr     rdx, 52
    and     edx, 0x3F
    or      eax, edx
    or      r13d, eax
    cmp     ebp, [rsp + 0]
    jl      .ssm_m2_um_nxt
    cmp     ebp, [rsp + 4]
    jg      .ssm_m2_um_nxt
    or      r14d, eax
.ssm_m2_um_nxt:
    inc     ebp
    jmp     .ssm_m2_umask

.ssm_m2_umask_done:
    mov     [rsp + 8], r13d
    mov     [rsp + 12], r14d
    test    r14d, r14d
    jz      .ssm_m2_fail            ; no barriers used in loop

    ; --- Strategy A: gather self-contained [p..w] intervals with safe b_new ---
    mov     dword [rsp + 16], 0     ; n_cand = 0
    mov     ebp, [rsp + 0]          ; p = loop_start
.ssm_m2_p_lp:
    cmp     ebp, [rsp + 4]
    jge     .ssm_m2_strat_a_pick    ; need w > p <= loop_end
    mov     rax, rbp
    shl     rax, 4
    mov     r8, [rbx + rax + 0]     ; lo_p
    mov     r9, [rbx + rax + 8]     ; hi_p
    test    r8, r8
    jz      .ssm_m2_p_nxt
    mov     eax, r8d
    and     eax, 0xFFF
    call    ssm_is_ctrl_flow_op
    je      .ssm_m2_p_nxt

    ; Extract arm mask of slot p (up to 2 bits: wr and rd in 0..5)
    mov     rsi, r9
    call    ssm_slot_arm_mask
    mov     r15d, eax               ; arm_p (6-bit)
    test    r15d, r15d
    jz      .ssm_m2_p_nxt

    mov     [rsp + 20], ebp
    xor     r13d, r13d              ; b = 0..5
.ssm_m2_b_lp:
    cmp     r13d, 6
    jge     .ssm_m2_p_nxt
    bt      r15d, r13d
    jnc     .ssm_m2_b_nxt

    ; Require b is definitely NOT live entering p
    mov     rdi, rbx
    mov     esi, ebp
    mov     edx, r13d
    call    ssm_bar_is_drained_before
    test    eax, eax
    jz      .ssm_m2_b_nxt

    ; Scan forward q = p+1 .. loop_end inside the same basic block
    mov     r14d, r15d              ; touched mask across [p..w) (start with arm_p)
    lea     ecx, [ebp + 1]
    lea     r11, [rel g_ssm_br_tgt]
.ssm_m2_q_lp:
    cmp     ecx, [rsp + 4]
    jg      .ssm_m2_b_nxt
    cmp     byte [r11 + rcx], 0     ; branch enters at q -> stop
    jne     .ssm_m2_b_nxt
    mov     rax, rcx
    shl     rax, 4
    mov     r8, [rbx + rax + 0]     ; lo_q
    mov     r9, [rbx + rax + 8]     ; hi_q
    mov     rdx, r9
    shr     rdx, 52
    and     edx, 0x3F               ; wait_q
    bt      edx, r13d
    jc      .ssm_m2_found_w

    ; Not waited at q: check no control flow break and no re-arm of b
    mov     eax, r8d
    and     eax, 0xFFF
    call    ssm_is_ctrl_flow_op
    je      .ssm_m2_b_nxt
    mov     rsi, r9
    push    rdx
    call    ssm_slot_arm_mask       ; eax = arm_q
    pop     rdx
    bt      eax, r13d
    jc      .ssm_m2_b_nxt           ; b re-armed without wait -> not self-contained
    or      r14d, eax
    or      r14d, edx
    inc     ecx
    jmp     .ssm_m2_q_lp

.ssm_m2_found_w:
    ; Require consumer w is unpredicated (PRED_PT = 7) so drain is guaranteed
    mov     eax, r8d
    shr     eax, 12
    and     eax, 15
    cmp     eax, 7
    jne     .ssm_m2_b_nxt
    ; Avoid merging into a barrier that w already waits on
    or      r14d, edx               ; exclude all bits already in wait_w
    mov     [rsp + 28], ecx         ; w

    ; Find all b_new in 0..5 not in r14d that are either globally unused or drained before p
    mov     eax, r14d
    not     eax
    and     eax, 0x3F               ; candidate b_new mask
    btr     eax, r13d
    test    eax, eax
    jz      .ssm_m2_b_nxt

    mov     [rsp + 24], r13d
    mov     r14d, eax               ; raw candidates
    xor     r13d, r13d              ; valid b_new mask
    xor     ecx, ecx                ; bn = 0..5
.ssm_m2_bn_lp:
    cmp     ecx, 6
    jge     .ssm_m2_bn_done
    bt      r14d, ecx
    jnc     .ssm_m2_bn_nxt
    mov     eax, [rsp + 8]          ; used_kernel
    bt      eax, ecx
    jnc     .ssm_m2_bn_ok           ; globally unused -> always safe!
    push    rcx
    mov     rdi, rbx
    mov     esi, [rsp + 28]         ; cur_p (shifted +8 by push rcx)
    mov     edx, ecx
    call    ssm_bar_is_drained_before
    pop     rcx
    test    eax, eax
    jz      .ssm_m2_bn_nxt
.ssm_m2_bn_ok:
    bts     r13d, ecx
.ssm_m2_bn_nxt:
    inc     ecx
    jmp     .ssm_m2_bn_lp

.ssm_m2_bn_done:
    mov     eax, r13d               ; valid b_new mask
    mov     r13d, [rsp + 24]        ; restore b
    test    eax, eax
    jz      .ssm_m2_b_nxt

    mov     edx, [rsp + 16]         ; n_cand
    cmp     edx, SSM_MAX_SLOTS
    jae     .ssm_m2_strat_a_pick
    lea     r8, [rel g_ssm_cand_idx]
    mov     [r8 + rdx*2], bp        ; p
    lea     r8, [rel g_ssm_cand_aux]
    mov     ecx, [rsp + 28]
    mov     [r8 + rdx*2], cx        ; w
    lea     r8, [rel g_ssm_cand_bar]
    mov     [r8 + rdx], r13b        ; b
    lea     r8, [rel g_ssm_cand_bmask]
    mov     [r8 + rdx], al          ; valid b_new mask
    inc     edx
    mov     [rsp + 16], edx

.ssm_m2_b_nxt:
    inc     r13d
    jmp     .ssm_m2_b_lp
.ssm_m2_p_nxt:
    inc     ebp
    jmp     .ssm_m2_p_lp

.ssm_m2_strat_a_pick:
    mov     edi, [rsp + 16]
    test    edi, edi
    jz      .ssm_m2_strat_b
    call    ssm_rng_bound           ; pick candidate index
    lea     r8, [rel g_ssm_cand_idx]
    movzx   ebp, word [r8 + rax*2]  ; p
    lea     r8, [rel g_ssm_cand_aux]
    movzx   r12d, word [r8 + rax*2] ; w
    lea     r8, [rel g_ssm_cand_bar]
    movzx   r13d, byte [r8 + rax]   ; b
    lea     r8, [rel g_ssm_cand_bmask]
    movzx   r14d, byte [r8 + rax]   ; b_new_mask

    ; Prefer globally unused b_new, then loop-unused b_new, else any drained b_new
    mov     eax, [rsp + 8]          ; used_kernel
    not     eax
    and     eax, r14d
    and     eax, 0x3F
    jnz     .ssm_m2_have_bm
    mov     eax, [rsp + 12]         ; used_loop
    not     eax
    and     eax, r14d
    and     eax, 0x3F
    jnz     .ssm_m2_have_bm
    mov     eax, r14d
.ssm_m2_have_bm:
    mov     edi, eax
    call    ssm_pick_set_bit        ; eax = b_new (0..5)
    test    eax, eax
    js      .ssm_m2_strat_b
    mov     r15d, eax               ; b_new

    ; Update producer p: replace wr==b and/or rd==b with b_new
    mov     rax, rbp
    shl     rax, 4
    mov     r9, [rbx + rax + 8]
    mov     rdx, r9
    shr     rdx, 46
    and     edx, 7
    cmp     edx, r13d
    jne     .ssm_m2_chk_prd
    mov     rcx, SSM_HI_WR_MASK
    not     rcx
    and     r9, rcx
    mov     rcx, r15
    shl     rcx, 46
    or      r9, rcx
.ssm_m2_chk_prd:
    mov     rdx, r9
    shr     rdx, 49
    and     edx, 7
    cmp     edx, r13d
    jne     .ssm_m2_store_p
    mov     rcx, SSM_HI_RD_MASK
    not     rcx
    and     r9, rcx
    mov     rcx, r15
    shl     rcx, 49
    or      r9, rcx
.ssm_m2_store_p:
    mov     rcx, SSM_HI_CLEAR_TOP2
    and     r9, rcx
    mov     [rbx + rax + 8], r9

    ; Update consumer w: wait_mask bit b -> b_new
    mov     rax, r12
    shl     rax, 4
    mov     r9, [rbx + rax + 8]
    lea     ecx, [r13d + 52]
    btr     r9, rcx
    lea     ecx, [r15d + 52]
    bts     r9, rcx
    mov     rcx, SSM_HI_CLEAR_TOP2
    and     r9, rcx
    mov     [rbx + rax + 8], r9

    mov     [rel g_ssm_last_slot], ebp
    mov     dword [rel g_ssm_last_op], SSM_OPID_M2
    mov     eax, 1
    jmp     .ssm_m2_ret

    ; --- Strategy B: uniform whole-kernel bijective swap (b1 <-> b2) ---
.ssm_m2_strat_b:
    mov     r12d, [rsp + 32]        ; restore n_slots
    mov     edi, [rsp + 12]         ; used_loop (nonzero)
    call    ssm_pick_set_bit
    test    eax, eax
    js      .ssm_m2_fail
    mov     r13d, eax               ; b1 in 0..5
    mov     edi, 5
    call    ssm_rng_bound
    lea     r14d, [r13d + eax + 1]
    cmp     r14d, 6
    jb      .ssm_m2_b2_ok
    sub     r14d, 6
.ssm_m2_b2_ok:
    mov     r15d, -1                ; first modified slot inside loop
    xor     ebp, ebp
.ssm_m2_sw_lp:
    cmp     ebp, r12d
    jge     .ssm_m2_sw_done
    mov     rax, rbp
    shl     rax, 4
    mov     r8, [rbx + rax + 0]
    mov     r9, [rbx + rax + 8]
    mov     rcx, r8
    or      rcx, r9
    jz      .ssm_m2_sw_nxt
    mov     r10, r9                 ; orig_hi

    ; Swap wr (hi[48:46])
    mov     rdx, r9
    shr     rdx, 46
    and     edx, 7
    cmp     edx, r13d
    je      .ssm_m2_wr_to_b2
    cmp     edx, r14d
    jne     .ssm_m2_sw_rd
    mov     edx, r13d
    jmp     .ssm_m2_wr_put
.ssm_m2_wr_to_b2:
    mov     edx, r14d
.ssm_m2_wr_put:
    mov     rcx, SSM_HI_WR_MASK
    not     rcx
    and     r9, rcx
    shl     rdx, 46
    or      r9, rdx

.ssm_m2_sw_rd:
    ; Swap rd (hi[51:49])
    mov     rdx, r9
    shr     rdx, 49
    and     edx, 7
    cmp     edx, r13d
    je      .ssm_m2_rd_to_b2
    cmp     edx, r14d
    jne     .ssm_m2_sw_wt
    mov     edx, r13d
    jmp     .ssm_m2_rd_put
.ssm_m2_rd_to_b2:
    mov     edx, r14d
.ssm_m2_rd_put:
    mov     rcx, SSM_HI_RD_MASK
    not     rcx
    and     r9, rcx
    shl     rdx, 49
    or      r9, rdx

.ssm_m2_sw_wt:
    ; Swap wait_mask bits (52+b1) <-> (52+b2)
    lea     ecx, [r13d + 52]
    bt      r9, rcx
    setc    dl
    lea     ecx, [r14d + 52]
    bt      r9, rcx
    setc    dh
    cmp     dl, dh
    je      .ssm_m2_sw_chk
    lea     ecx, [r13d + 52]
    btc     r9, rcx
    lea     ecx, [r14d + 52]
    btc     r9, rcx

.ssm_m2_sw_chk:
    mov     rcx, SSM_HI_CLEAR_TOP2
    and     r9, rcx
    cmp     r9, r10
    je      .ssm_m2_sw_nxt
    mov     [rbx + rax + 8], r9
    cmp     r15d, -1
    jne     .ssm_m2_sw_nxt
    cmp     ebp, [rsp + 0]
    jl      .ssm_m2_sw_nxt
    cmp     ebp, [rsp + 4]
    jg      .ssm_m2_sw_nxt
    mov     r15d, ebp
.ssm_m2_sw_nxt:
    inc     ebp
    jmp     .ssm_m2_sw_lp

.ssm_m2_sw_done:
    cmp     r15d, -1
    je      .ssm_m2_fail
    mov     [rel g_ssm_last_slot], r15d
    mov     dword [rel g_ssm_last_op], SSM_OPID_M2
    mov     eax, 1
    jmp     .ssm_m2_ret

.ssm_m2_fail:
    xor     eax, eax
.ssm_m2_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ssm_m2_zero:
    xor     eax, eax
    ret

; ============================================================================
; M3: ssm_mutate_m3_reorder(rdi=buf, esi=n_slots, edx=loop_start, ecx=loop_end)
;   -> eax = 1 if swapped an adjacent pair (i, i+1), 0 if none found.
; Caps window length to <= 512 slots; protects branch targets, pinned/sync ops,
; HMMA.884 STEP grouping (Law 6), RAW/WAW/WAR on regs + predicates, barrier
; ordering + Law 3 arm-window, and clears .reuse on both swapped slots.
; ============================================================================
ssm_mutate_m3_reorder:
    call    ssm_validate_win
    test    eax, eax
    jnz     .ssm_m3_zero

    ; Clamp window length to <= SSM_M3_MAX_WINDOW (512)
    mov     eax, ecx
    sub     eax, edx
    cmp     eax, SSM_M3_MAX_WINDOW - 1
    jbe     .ssm_m3_win_ok
    lea     ecx, [edx + SSM_M3_MAX_WINDOW - 1]
.ssm_m3_win_ok:
    cmp     edx, ecx
    jge     .ssm_m3_zero            ; need at least 2 slots

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    ; [rsp+0]=loop_end, [rsp+4]=n_slots, [rsp+8]=hi_i, [rsp+16]=hi_j
    mov     rbx, rdi                ; buf
    mov     [rsp + 4], esi
    mov     [rsp + 0], ecx
    mov     ebp, edx                ; i = loop_start

    ; Mark all branch targets in [0..n_slots-1]
    call    ssm_mark_branch_targets

    lea     r14, [rel g_ssm_rw0]
    lea     r15, [rel g_ssm_rw1]
    xor     r13d, r13d              ; n_cand = 0

.ssm_m3_lp:
    cmp     ebp, [rsp + 0]
    jge     .ssm_m3_pick            ; requires i+1 <= loop_end

    ; Slot i+1 must NEVER be a branch target!
    lea     rax, [rel g_ssm_br_tgt]
    cmp     byte [rax + rbp + 1], 0
    jne     .ssm_m3_nxt

    ; Decode slot i and slot i+1
    mov     rax, rbp
    shl     rax, 4
    mov     rdi, [rbx + rax + 0]
    mov     rsi, [rbx + rax + 8]
    mov     [rsp + 8], rsi
    mov     rdx, r14
    call    ssm_decode_rw

    movzx   r12d, word [r14 + SSM_RW_FLAGS]
    test    r12d, (SSM_F_UNKNOWN | SSM_F_BARRIER)
    jnz     .ssm_m3_nxt

    lea     rax, [rbp + 1]
    shl     rax, 4
    mov     rdi, [rbx + rax + 0]
    mov     rsi, [rbx + rax + 8]
    mov     [rsp + 16], rsi
    mov     rdx, r15
    call    ssm_decode_rw

    movzx   ecx, word [r15 + SSM_RW_FLAGS]
    test    ecx, (SSM_F_UNKNOWN | SSM_F_BARRIER)
    jnz     .ssm_m3_nxt

    ; HMMA.884 Law 6 grouping rules
    mov     eax, r12d
    and     eax, SSM_F_HMMA
    mov     edx, ecx
    and     edx, SSM_F_HMMA
    test    eax, eax
    jz      .ssm_m3_chk_j_hmma
    test    edx, edx
    jnz     .ssm_m3_nxt             ; NEVER swap two HMMA.884 instructions!
    ; i is HMMA, j must be pure ALU
    test    ecx, SSM_F_PURE_ALU
    jz      .ssm_m3_nxt
    mov     rsi, [rsp + 8]          ; hi_i
    jmp     .ssm_m3_chk_hmma_step

.ssm_m3_chk_j_hmma:
    test    edx, edx
    jz      .ssm_m3_hmma_ok
    ; j is HMMA, i must be pure ALU
    test    r12d, SSM_F_PURE_ALU
    jz      .ssm_m3_nxt
    mov     rsi, [rsp + 16]         ; hi_j

.ssm_m3_chk_hmma_step:
    ; F32.F32 ((hi & 0x5000) != 0): allow STEP0 or STEP2 ((step & 1) == 0)
    ; F16.F16 ((hi & 0x5000) == 0): allow STEP0 only (step == 0)
    mov     rax, rsi
    shr     rax, 15
    and     eax, 3                  ; step (0..3)
    test    rsi, 0x5000
    jnz     .ssm_m3_hmma_f32
    test    eax, eax
    jnz     .ssm_m3_nxt
    jmp     .ssm_m3_hmma_ok
.ssm_m3_hmma_f32:
    test    eax, 1
    jnz     .ssm_m3_nxt

.ssm_m3_hmma_ok:
    ; Predicate RAW / WAW / WAR
    movzx   eax, byte [r14 + SSM_RW_WPREDS]
    movzx   edx, byte [r14 + SSM_RW_RPREDS]
    movzx   ecx, byte [r15 + SSM_RW_WPREDS]
    movzx   esi, byte [r15 + SSM_RW_RPREDS]
    test    eax, esi                ; wp_i & rp_j (RAW)
    jnz     .ssm_m3_nxt
    test    eax, ecx                ; wp_i & wp_j (WAW)
    jnz     .ssm_m3_nxt
    test    edx, ecx                ; rp_i & wp_j (WAR)
    jnz     .ssm_m3_nxt

    ; Register RAW (w_i & r_j)
    lea     rdi, [r14 + SSM_RW_WREGS]
    lea     rsi, [r15 + SSM_RW_RREGS]
    call    ssm_masks_overlap
    test    eax, eax
    jnz     .ssm_m3_nxt
    ; Register WAW (w_i & w_j)
    lea     rdi, [r14 + SSM_RW_WREGS]
    lea     rsi, [r15 + SSM_RW_WREGS]
    call    ssm_masks_overlap
    test    eax, eax
    jnz     .ssm_m3_nxt
    ; Register WAR (r_i & w_j)
    lea     rdi, [r14 + SSM_RW_RREGS]
    lea     rsi, [r15 + SSM_RW_WREGS]
    call    ssm_masks_overlap
    test    eax, eax
    jnz     .ssm_m3_nxt

    ; Barrier independence
    mov     rsi, [rsp + 8]          ; hi_i
    mov     r8, rsi
    shr     r8, 52
    and     r8d, 0x3F               ; wait_i
    ; Do not move j ahead of slot i's scoreboard wait (protects indirect consumers/WAR)
    test    r8d, r8d
    jnz     .ssm_m3_nxt
    call    ssm_slot_arm_mask
    mov     r9d, eax                ; arm_i

    mov     rsi, [rsp + 16]         ; hi_j
    mov     r10, rsi
    shr     r10, 52
    and     r10d, 0x3F              ; wait_j
    call    ssm_slot_arm_mask
    mov     r11d, eax               ; arm_j

    test    r9d, r10d               ; arm_i & wait_j
    jnz     .ssm_m3_nxt
    test    r9d, r11d               ; arm_i & arm_j
    jnz     .ssm_m3_nxt

    ; Law 3 arm-window guard: if wait_j != 0 and i > 0, check slot i-1 stall >= 2
    test    r10d, r10d
    jz      .ssm_m3_arm_next
    test    ebp, ebp
    jz      .ssm_m3_arm_next
    lea     rax, [rbp - 1]
    shl     rax, 4
    mov     rsi, [rbx + rax + 8]
    call    ssm_slot_arm_mask
    test    eax, r10d
    jz      .ssm_m3_arm_next
    shr     rsi, 41
    and     esi, 15
    cmp     esi, 2
    jb      .ssm_m3_nxt

.ssm_m3_arm_next:
    ; Law 3 arm-window guard: if arm_i != 0 and i+2 < n_slots, check stall_i >= 2
    test    r9d, r9d
    jz      .ssm_m3_add
    lea     ecx, [ebp + 2]
    cmp     ecx, [rsp + 4]
    jge     .ssm_m3_add
    shl     rcx, 4
    mov     rsi, [rbx + rcx + 8]
    shr     rsi, 52
    and     esi, 0x3F
    test    r9d, esi
    jz      .ssm_m3_add
    mov     rsi, [rsp + 8]
    shr     rsi, 41
    and     esi, 15
    cmp     esi, 2
    jb      .ssm_m3_nxt

.ssm_m3_add:
    lea     rax, [rel g_ssm_cand_idx]
    mov     [rax + r13*2], bp
    inc     r13d

.ssm_m3_nxt:
    inc     ebp
    jmp     .ssm_m3_lp

.ssm_m3_pick:
    test    r13d, r13d
    jz      .ssm_m3_none
    mov     edi, r13d
    call    ssm_rng_bound
    lea     rcx, [rel g_ssm_cand_idx]
    movzx   ebp, word [rcx + rax*2] ; chosen slot i

    ; Swap (i, i+1) and clear .reuse bits hi[61:58] (plus keep hi[63:62] == 0)
    mov     rcx, ~(SSM_HI_REUSE_MASK)
    mov     rdx, SSM_HI_CLEAR_TOP2
    and     rcx, rdx
    mov     rax, rbp
    shl     rax, 4
    mov     r8,  [rbx + rax + 0]    ; lo_i
    mov     r9,  [rbx + rax + 8]    ; hi_i
    mov     r10, [rbx + rax + 16]   ; lo_j
    mov     r11, [rbx + rax + 24]   ; hi_j
    and     r9,  rcx
    and     r11, rcx
    mov     [rbx + rax + 0],  r10
    mov     [rbx + rax + 8],  r11
    mov     [rbx + rax + 16], r8
    mov     [rbx + rax + 24], r9

    mov     [rel g_ssm_last_slot], ebp
    mov     dword [rel g_ssm_last_op], SSM_OPID_M3
    mov     eax, 1
    jmp     .ssm_m3_ret

.ssm_m3_none:
    xor     eax, eax
.ssm_m3_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ssm_m3_zero:
    xor     eax, eax
    ret

; ============================================================================
; M4: ssm_mutate_m4_recolor(rdi=buf, esi=n_slots, edx=loop_start, ecx=loop_end)
;   -> eax = 1 if swapped two scalar regs (r1 <-> r2), 0 if no legal pair.
; Locks RZ (255), every multi-register bundle anywhere in the kernel, every
; register touched outside [loop_start..loop_end], and every register read
; before its first unconditional write inside [loop_start..loop_end].
; Preferentially chooses (r1, r2) with (r1 & 3) != (r2 & 3) (R%4 bank swizzle).
; Preserves exact MaxR (both r1 and r2 are already defined inside the loop).
; ============================================================================
ssm_mutate_m4_recolor:
    call    ssm_validate_win
    test    eax, eax
    jnz     .ssm_m4_zero

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    ; [rsp+0]=loop_start, [rsp+4]=loop_end, [rsp+8]=n_slots, [rsp+12]=r1, [rsp+16]=r2
    mov     rbx, rdi                ; buf
    mov     [rsp + 8], esi
    mov     [rsp + 0], edx
    mov     [rsp + 4], ecx

    ; Zero lock_mask and def_mask; lock RZ (bit 255)
    lea     r14, [rel g_ssm_lock_mask]
    lea     r15, [rel g_ssm_def_mask]
    xor     eax, eax
    mov     [r14 + 0],  rax
    mov     [r14 + 8],  rax
    mov     [r14 + 16], rax
    mov     rcx, 0x8000000000000000 ; bit 255 = RZ
    mov     [r14 + 24], rcx
    mov     [r15 + 0],  rax
    mov     [r15 + 8],  rax
    mov     [r15 + 16], rax
    mov     [r15 + 24], rax

    lea     r13, [rel g_ssm_rw0]

    ; Pass 1: scan all slots [0..n_slots-1] to lock bundles and outside-loop regs
    xor     ebp, ebp
.ssm_m4_p1:
    cmp     ebp, [rsp + 8]
    jge     .ssm_m4_p2_init
    mov     rax, rbp
    shl     rax, 4
    mov     rdi, [rbx + rax + 0]    ; lo
    mov     rsi, [rbx + rax + 8]    ; hi
    mov     r12, rdi
    mov     rdx, r13
    call    ssm_decode_rw

    ; Fail-closed on any unknown opcode anywhere in kernel
    test    word [r13 + SSM_RW_FLAGS], SSM_F_UNKNOWN
    jnz     .ssm_m4_none

    ; If slot is outside [loop_start..loop_end], lock all written + read regs
    cmp     ebp, [rsp + 0]
    jl      .ssm_m4_lock_all_slot
    cmp     ebp, [rsp + 4]
    jg      .ssm_m4_lock_all_slot

    ; Inside loop: lock any multi-reg bundle field (cnt >= 2)
    mov     rax, rbp
    shl     rax, 4
    mov     rsi, [rbx + rax + 8]    ; reload hi
    ; Lock LDS (0x984) / STS (0x388) 32-bit shared-memory base address A
    mov     eax, r12d
    and     eax, 0xFFF
    cmp     eax, 0x984
    je      .ssm_m4_lock_smem_a
    cmp     eax, 0x388
    jne     .ssm_m4_b_d
.ssm_m4_lock_smem_a:
    mov     rax, r12
    shr     rax, 24
    and     eax, 255
    mov     rdi, r14
    push    rsi
    mov     esi, eax
    mov     edx, 1
    call    ssm_set_reg_range
    pop     rsi
.ssm_m4_b_d:
    movzx   edx, byte [r13 + SSM_RW_DCNT]
    cmp     edx, 2
    jb      .ssm_m4_b_a
    mov     rax, r12
    shr     rax, 16
    and     eax, 255
    mov     rdi, r14
    push    rsi
    mov     esi, eax
    call    ssm_set_reg_range
    pop     rsi
.ssm_m4_b_a:
    movzx   edx, byte [r13 + SSM_RW_ACNT]
    cmp     edx, 2
    jb      .ssm_m4_b_b
    mov     rax, r12
    shr     rax, 24
    and     eax, 255
    mov     rdi, r14
    push    rsi
    mov     esi, eax
    call    ssm_set_reg_range
    pop     rsi
.ssm_m4_b_b:
    movzx   edx, byte [r13 + SSM_RW_BCNT]
    cmp     edx, 2
    jb      .ssm_m4_b_c
    mov     rax, r12
    shr     rax, 32
    and     eax, 255
    mov     rdi, r14
    push    rsi
    mov     esi, eax
    call    ssm_set_reg_range
    pop     rsi
.ssm_m4_b_c:
    movzx   edx, byte [r13 + SSM_RW_CCNT]
    cmp     edx, 2
    jb      .ssm_m4_p1_nxt
    mov     eax, esi
    and     eax, 255
    mov     rdi, r14
    mov     esi, eax
    call    ssm_set_reg_range
    jmp     .ssm_m4_p1_nxt

.ssm_m4_lock_all_slot:
    mov     rax, [r13 + SSM_RW_WREGS + 0]
    or      rax, [r13 + SSM_RW_RREGS + 0]
    or      [r14 + 0], rax
    mov     rax, [r13 + SSM_RW_WREGS + 8]
    or      rax, [r13 + SSM_RW_RREGS + 8]
    or      [r14 + 8], rax
    mov     rax, [r13 + SSM_RW_WREGS + 16]
    or      rax, [r13 + SSM_RW_RREGS + 16]
    or      [r14 + 16], rax
    mov     rax, [r13 + SSM_RW_WREGS + 24]
    or      rax, [r13 + SSM_RW_RREGS + 24]
    or      [r14 + 24], rax

.ssm_m4_p1_nxt:
    inc     ebp
    jmp     .ssm_m4_p1

    ; Pass 2: walk [loop_start..loop_end] to lock read-before-written regs
.ssm_m4_p2_init:
    mov     ebp, [rsp + 0]
.ssm_m4_p2:
    cmp     ebp, [rsp + 4]
    jg      .ssm_m4_collect
    mov     rax, rbp
    shl     rax, 4
    mov     rdi, [rbx + rax + 0]
    mov     rsi, [rbx + rax + 8]
    mov     r12, rdi
    mov     rdx, r13
    call    ssm_decode_rw

    ; Any read reg NOT yet in def_mask gets locked: lock |= r_regs & ~def_mask
    xor     ecx, ecx
.ssm_m4_rbw:
    mov     rax, [r15 + rcx*8]
    not     rax
    and     rax, [r13 + SSM_RW_RREGS + rcx*8]
    or      [r14 + rcx*8], rax
    inc     ecx
    cmp     ecx, 4
    jb      .ssm_m4_rbw

    ; Unpredicated scalar write defines register in def_mask
    mov     eax, r12d
    shr     eax, 12
    and     eax, 15
    cmp     eax, 7                  ; PRED_PT
    jne     .ssm_m4_p2_nxt
    cmp     byte [r13 + SSM_RW_DCNT], 1
    jne     .ssm_m4_p2_nxt
    mov     rax, [r13 + SSM_RW_WREGS + 0]
    or      [r15 + 0], rax
    mov     rax, [r13 + SSM_RW_WREGS + 8]
    or      [r15 + 8], rax
    mov     rax, [r13 + SSM_RW_WREGS + 16]
    or      [r15 + 16], rax
    mov     rax, [r13 + SSM_RW_WREGS + 24]
    or      [r15 + 24], rax

.ssm_m4_p2_nxt:
    inc     ebp
    jmp     .ssm_m4_p2

    ; Collect free regs = def_mask & ~lock_mask (0..254)
.ssm_m4_collect:
    lea     r12, [rel g_ssm_free_regs]
    xor     ebp, ebp                ; n_free
    xor     ecx, ecx                ; qword idx 0..3
.ssm_m4_cq:
    mov     rax, [r14 + rcx*8]
    not     rax
    and     rax, [r15 + rcx*8]
    xor     edx, edx                ; bit 0..63
.ssm_m4_cb:
    test    rax, rax
    jz      .ssm_m4_cq_nxt
    bsf     rdx, rax
    btr     rax, rdx
    mov     esi, ecx
    shl     esi, 6
    add     esi, edx
    cmp     esi, 255
    jae     .ssm_m4_cb
    mov     [r12 + rbp], sil
    inc     ebp
    jmp     .ssm_m4_cb
.ssm_m4_cq_nxt:
    inc     ecx
    cmp     ecx, 4
    jb      .ssm_m4_cq

    cmp     ebp, 2
    jb      .ssm_m4_none

    ; Pick r1 randomly; prefer r2 with (r2 & 3) != (r1 & 3)
    mov     edi, ebp
    call    ssm_rng_bound
    movzx   r14d, byte [r12 + rax]  ; r1
    mov     r15d, r14d
    and     r15d, 3                 ; bank(r1)

    lea     r8, [rel g_ssm_xbank_regs]
    xor     ecx, ecx                ; n_xbank
    xor     edx, edx
.ssm_m4_xb:
    cmp     edx, ebp
    jge     .ssm_m4_xb_done
    movzx   esi, byte [r12 + rdx]
    mov     eax, esi
    and     eax, 3
    cmp     eax, r15d
    je      .ssm_m4_xb_nxt
    mov     [r8 + rcx], sil
    inc     ecx
.ssm_m4_xb_nxt:
    inc     edx
    jmp     .ssm_m4_xb

.ssm_m4_xb_done:
    test    ecx, ecx
    jz      .ssm_m4_same_bank
    mov     edi, ecx
    call    ssm_rng_bound
    lea     r8, [rel g_ssm_xbank_regs]
    movzx   r15d, byte [r8 + rax]   ; r2 (different R%4 bank!)
    jmp     .ssm_m4_apply

.ssm_m4_same_bank:
    ; All free regs share one R%4 bank: pick any distinct r2 != r1
    lea     edi, [ebp - 1]
    call    ssm_rng_bound
    xor     edx, edx
    xor     ecx, ecx
.ssm_m4_sb_lp:
    movzx   esi, byte [r12 + rdx]
    cmp     esi, r14d
    je      .ssm_m4_sb_nxt
    cmp     ecx, eax
    je      .ssm_m4_sb_hit
    inc     ecx
.ssm_m4_sb_nxt:
    inc     edx
    jmp     .ssm_m4_sb_lp
.ssm_m4_sb_hit:
    mov     r15d, esi

.ssm_m4_apply:
    mov     [rsp + 12], r14d        ; r1
    mov     [rsp + 16], r15d        ; r2
    mov     r12d, -1                ; first modified slot
    mov     ebp, [rsp + 0]          ; k = loop_start
.ssm_m4_sw_lp:
    cmp     ebp, [rsp + 4]
    jg      .ssm_m4_done
    mov     rax, rbp
    shl     rax, 4
    mov     rdi, [rbx + rax + 0]
    mov     rsi, [rbx + rax + 8]
    mov     rdx, r13
    call    ssm_decode_rw

    mov     rax, rbp
    shl     rax, 4
    mov     r8, [rbx + rax + 0]     ; lo
    mov     r9, [rbx + rax + 8]     ; hi
    xor     ecx, ecx                ; modified flag

    ; D = lo[23:16] (only if d_cnt == 1)
    cmp     byte [r13 + SSM_RW_DCNT], 1
    jne     .ssm_m4_sw_a
    mov     rdx, r8
    shr     rdx, 16
    and     edx, 255
    cmp     edx, r14d
    je      .ssm_m4_d_r2
    cmp     edx, r15d
    jne     .ssm_m4_sw_a
    mov     edx, r14d
    jmp     .ssm_m4_d_put
.ssm_m4_d_r2:
    mov     edx, r15d
.ssm_m4_d_put:
    mov     r10, 0xFFFFFFFFFF00FFFF
    and     r8, r10
    shl     rdx, 16
    or      r8, rdx
    mov     ecx, 1

.ssm_m4_sw_a:
    ; A = lo[31:24] (only if a_cnt == 1)
    cmp     byte [r13 + SSM_RW_ACNT], 1
    jne     .ssm_m4_sw_b
    mov     rdx, r8
    shr     rdx, 24
    and     edx, 255
    cmp     edx, r14d
    je      .ssm_m4_a_r2
    cmp     edx, r15d
    jne     .ssm_m4_sw_b
    mov     edx, r14d
    jmp     .ssm_m4_a_put
.ssm_m4_a_r2:
    mov     edx, r15d
.ssm_m4_a_put:
    mov     r10, 0xFFFFFFFF00FFFFFF
    and     r8, r10
    shl     rdx, 24
    or      r8, rdx
    mov     ecx, 1

.ssm_m4_sw_b:
    ; B = lo[39:32] (only if b_cnt == 1)
    cmp     byte [r13 + SSM_RW_BCNT], 1
    jne     .ssm_m4_sw_c
    mov     rdx, r8
    shr     rdx, 32
    and     edx, 255
    cmp     edx, r14d
    je      .ssm_m4_b_r2
    cmp     edx, r15d
    jne     .ssm_m4_sw_c
    mov     edx, r14d
    jmp     .ssm_m4_b_put
.ssm_m4_b_r2:
    mov     edx, r15d
.ssm_m4_b_put:
    mov     r10, 0xFFFFFF00FFFFFFFF
    and     r8, r10
    shl     rdx, 32
    or      r8, rdx
    mov     ecx, 1

.ssm_m4_sw_c:
    ; C = hi[7:0] (only if c_cnt == 1)
    cmp     byte [r13 + SSM_RW_CCNT], 1
    jne     .ssm_m4_sw_st
    mov     edx, r9d
    and     edx, 255
    cmp     edx, r14d
    je      .ssm_m4_c_r2
    cmp     edx, r15d
    jne     .ssm_m4_sw_st
    mov     edx, r14d
    jmp     .ssm_m4_c_put
.ssm_m4_c_r2:
    mov     edx, r15d
.ssm_m4_c_put:
    mov     r10, 0xFFFFFFFFFFFFFF00
    and     r9, r10
    or      r9, rdx
    mov     ecx, 1

.ssm_m4_sw_st:
    test    ecx, ecx
    jz      .ssm_m4_sw_nxt
    ; Clear .reuse bits hi[61:58] on modified slot and keep hi[63:62] == 0
    mov     r10, (~SSM_HI_REUSE_MASK) & SSM_HI_CLEAR_TOP2
    and     r9, r10
    mov     [rbx + rax + 0], r8
    mov     [rbx + rax + 8], r9
    cmp     r12d, -1
    jne     .ssm_m4_sw_nxt
    mov     r12d, ebp

.ssm_m4_sw_nxt:
    inc     ebp
    jmp     .ssm_m4_sw_lp

.ssm_m4_done:
    cmp     r12d, -1
    je      .ssm_m4_none
    mov     [rel g_ssm_last_slot], r12d
    mov     dword [rel g_ssm_last_op], SSM_OPID_M4
    mov     eax, 1
    jmp     .ssm_m4_ret

.ssm_m4_none:
    xor     eax, eax
.ssm_m4_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ssm_m4_zero:
    xor     eax, eax
    ret

; ============================================================================
; ssm_mutate_candidate(rdi=golden_buf, rsi=out_buf, edx=n_slots,
;                      ecx=loop_start, r8d=loop_end, r9d=op_mask) -> eax
; Copies golden_buf -> out_buf (n_slots * 16 B), strips SSM_OP_M5_FAULT,
; picks one enabled operator with weights (M1=50, M2=15, M3=20, M4=15),
; retries up to 8 attempts falling back to M1 if enabled.
; Returns applied operator ID (1..4), or -1 on invalid args / failure.
; ============================================================================
ssm_mutate_candidate:
    mov     dword [rel g_ssm_last_op], SSM_OPID_NONE
    mov     dword [rel g_ssm_last_slot], -1
    test    rdi, rdi
    jz      .ssm_mc_err0
    test    rsi, rsi
    jz      .ssm_mc_err0
    cmp     edx, 1
    jl      .ssm_mc_err0
    cmp     edx, SSM_MAX_SLOTS
    jg      .ssm_mc_err0
    cmp     ecx, edx
    jae     .ssm_mc_err0
    test    r8d, r8d
    js      .ssm_mc_err0
    cmp     r8d, edx
    jb      .ssm_mc_le_ok
    lea     r8d, [edx - 1]
.ssm_mc_le_ok:
    cmp     ecx, r8d
    ja      .ssm_mc_err0

    ; Copy golden_buf -> out_buf (skip if aliased)
    cmp     rdi, rsi
    je      .ssm_mc_copied
    push    rsi
    push    rcx
    mov     rax, rdi
    mov     rdi, rsi
    mov     rsi, rax
    mov     ecx, edx
    shl     ecx, 1                  ; qwords = n_slots * 2
    rep     movsq
    pop     rcx
    pop     rsi
.ssm_mc_copied:
    ; NEVER allow SSM_OP_M5_FAULT through ssm_mutate_candidate!
    and     r9d, SSM_OP_DEFAULT
    jz      .ssm_mc_err0

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     rbx, rsi                ; out_buf
    mov     r12d, edx               ; n_slots
    mov     r13d, ecx               ; loop_start
    mov     r14d, r8d               ; loop_end
    mov     r15d, r9d               ; remaining enabled mask (M1..M4 only)
    mov     [rsp + 0], r9d          ; original masked op_mask
    xor     ebp, ebp                ; attempt counter (0..7)

.ssm_mc_try:
    cmp     ebp, 8
    jge     .ssm_mc_fallback
    test    r15d, r15d
    jz      .ssm_mc_fallback

    ; Sum weights of enabled operators in r15d: M1=50, M2=15, M3=20, M4=15
    xor     edi, edi
    test    r15d, SSM_OP_M1_CTRL
    jz      .ssm_mc_w2
    add     edi, 50
.ssm_mc_w2:
    test    r15d, SSM_OP_M2_BAR
    jz      .ssm_mc_w3
    add     edi, 15
.ssm_mc_w3:
    test    r15d, SSM_OP_M3_REORDER
    jz      .ssm_mc_w4
    add     edi, 20
.ssm_mc_w4:
    test    r15d, SSM_OP_M4_RECOLOR
    jz      .ssm_mc_roll
    add     edi, 15
.ssm_mc_roll:
    call    ssm_rng_bound           ; eax in [0, total_w - 1]

    test    r15d, SSM_OP_M1_CTRL
    jz      .ssm_mc_sel2
    cmp     eax, 50
    jb      .ssm_mc_run_m1
    sub     eax, 50
.ssm_mc_sel2:
    test    r15d, SSM_OP_M2_BAR
    jz      .ssm_mc_sel3
    cmp     eax, 15
    jb      .ssm_mc_run_m2
    sub     eax, 15
.ssm_mc_sel3:
    test    r15d, SSM_OP_M3_REORDER
    jz      .ssm_mc_run_m4
    cmp     eax, 20
    jb      .ssm_mc_run_m3
    jmp     .ssm_mc_run_m4

.ssm_mc_run_m1:
    mov     edi, 4
    call    ssm_rng_bound
    lea     r8d, [eax + 1]          ; k_edits in 1..4
    mov     rdi, rbx
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    call    ssm_mutate_m1_ctrl
    test    eax, eax
    jg      .ssm_mc_ret_m1
    and     r15d, ~SSM_OP_M1_CTRL
    inc     ebp
    jmp     .ssm_mc_try

.ssm_mc_run_m2:
    mov     rdi, rbx
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    call    ssm_mutate_m2_bar
    test    eax, eax
    jg      .ssm_mc_ret_m2
    and     r15d, ~SSM_OP_M2_BAR
    inc     ebp
    jmp     .ssm_mc_try

.ssm_mc_run_m3:
    mov     rdi, rbx
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    call    ssm_mutate_m3_reorder
    test    eax, eax
    jg      .ssm_mc_ret_m3
    and     r15d, ~SSM_OP_M3_REORDER
    inc     ebp
    jmp     .ssm_mc_try

.ssm_mc_run_m4:
    mov     rdi, rbx
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    call    ssm_mutate_m4_recolor
    test    eax, eax
    jg      .ssm_mc_ret_m4
    and     r15d, ~SSM_OP_M4_RECOLOR
    inc     ebp
    jmp     .ssm_mc_try

.ssm_mc_fallback:
    ; Explicit fallback to M1 when M1 was enabled in op_mask and not yet exhausted
    test    dword [rsp + 0], SSM_OP_M1_CTRL
    jz      .ssm_mc_fail
    test    r15d, SSM_OP_M1_CTRL
    jz      .ssm_mc_fail
    mov     rdi, rbx
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8d, 1
    call    ssm_mutate_m1_ctrl
    test    eax, eax
    jg      .ssm_mc_ret_m1

.ssm_mc_fail:
    mov     dword [rel g_ssm_last_op], SSM_OPID_NONE
    mov     dword [rel g_ssm_last_slot], -1
    mov     eax, -1
    jmp     .ssm_mc_ret
.ssm_mc_ret_m1:
    mov     dword [rel g_ssm_last_op], SSM_OPID_M1
    mov     eax, SSM_OPID_M1
    jmp     .ssm_mc_ret
.ssm_mc_ret_m2:
    mov     dword [rel g_ssm_last_op], SSM_OPID_M2
    mov     eax, SSM_OPID_M2
    jmp     .ssm_mc_ret
.ssm_mc_ret_m3:
    mov     dword [rel g_ssm_last_op], SSM_OPID_M3
    mov     eax, SSM_OPID_M3
    jmp     .ssm_mc_ret
.ssm_mc_ret_m4:
    mov     dword [rel g_ssm_last_op], SSM_OPID_M4
    mov     eax, SSM_OPID_M4
.ssm_mc_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ssm_mc_err0:
    mov     eax, -1
    ret

; ============================================================================
; Internal: ssm_m5_strip_pass(rdi=buf, esi=n_slots, edx=start, ecx=end,
;                             r8d=target_opcode) -> eax = consumer slot or -1
; Finds first target_opcode (LDS=0x984 or LDG=0x381) in [start..end] setting
; wr=b (0..5) with a subsequent slot waiting on (1<<b). Clears wait bit b on
; that consumer and sets producer stall = 1 (still Law 1 legal).
; ============================================================================
ssm_m5_strip_pass:
    cmp     edx, ecx
    jg      .ssm_m5p_none
    mov     r9d, edx                ; p = start
.ssm_m5p_plp:
    cmp     r9d, ecx
    jg      .ssm_m5p_none
    mov     rax, r9
    shl     rax, 4
    mov     r10, [rdi + rax + 0]    ; lo_p
    and     r10d, 0xFFF
    cmp     r10d, r8d
    jne     .ssm_m5p_pnxt
    mov     r11, [rdi + rax + 8]    ; hi_p
    mov     rdx, r11
    shr     rdx, 46
    and     edx, 7                  ; b = wr
    cmp     edx, 6
    jae     .ssm_m5p_pnxt

    ; Scan forward w = p+1 .. n_slots-1 for first wait_mask & (1 << b)
    lea     r10d, [r9d + 1]
.ssm_m5p_wlp:
    cmp     r10d, esi
    jge     .ssm_m5p_pnxt
    push    rax
    mov     rax, r10
    shl     rax, 4
    push    rcx
    mov     rcx, [rdi + rax + 8]    ; hi_w
    push    rcx
    shr     rcx, 52
    bt      ecx, edx
    pop     rcx
    jc      .ssm_m5p_hit
    ; Stop at unconditional EXIT (0x94d, pred==7)
    mov     rax, [rdi + rax + 0]
    and     eax, 0xFFFF
    cmp     eax, 0x794D
    pop     rcx
    pop     rax
    je      .ssm_m5p_pnxt
    inc     r10d
    jmp     .ssm_m5p_wlp

.ssm_m5p_hit:
    ; Stack: [rsp+0]=saved ecx (end), [rsp+8]=saved rax (p*16)
    ; rcx = hi_w, rax = w*16, edx = b, r11 = hi_p
    mov     r8d, edx
    add     r8d, 52
    btr     rcx, r8                 ; clear (1 << b) from consumer wait_mask
    mov     r8, SSM_HI_CLEAR_TOP2
    and     rcx, r8
    mov     [rdi + rax + 8], rcx
    pop     rcx
    pop     rax                     ; p * 16

    ; Lower producer stall (hi_p[44:41]) to 1 (Law 1 legal with any no_yield!)
    mov     rcx, SSM_HI_STALL_MASK
    not     rcx
    and     r11, rcx
    mov     rcx, 1
    shl     rcx, 41
    or      r11, rcx
    and     r11, r8                 ; SSM_HI_CLEAR_TOP2
    mov     [rdi + rax + 8], r11

    mov     eax, r10d               ; return consumer slot index w
    ret

.ssm_m5p_pnxt:
    inc     r9d
    jmp     .ssm_m5p_plp
.ssm_m5p_none:
    mov     eax, -1
    ret

; ============================================================================
; M5 (OPT-IN ONLY): ssm_inject_fault_m5(rdi=golden_buf, rsi=out_buf,
;                                       edx=n_slots, ecx=loop_start,
;                                       r8d=loop_end) -> eax (consumer slot|-1)
; Deterministic strip_lds_wait fault injector for shadow-judge / rollback tests.
; Priority: LDS in loop -> LDG in loop -> LDS whole kernel -> LDG whole kernel.
; ============================================================================
ssm_inject_fault_m5:
    mov     dword [rel g_ssm_last_op], SSM_OPID_NONE
    mov     dword [rel g_ssm_last_slot], -1
    test    rdi, rdi
    jz      .ssm_m5_err0
    test    rsi, rsi
    jz      .ssm_m5_err0
    cmp     edx, 1
    jl      .ssm_m5_err0
    cmp     edx, SSM_MAX_SLOTS
    jg      .ssm_m5_err0
    cmp     ecx, edx
    jae     .ssm_m5_err0
    test    r8d, r8d
    js      .ssm_m5_err0
    cmp     r8d, edx
    jb      .ssm_m5_le_ok
    lea     r8d, [edx - 1]
.ssm_m5_le_ok:
    cmp     ecx, r8d
    ja      .ssm_m5_err0

    ; Copy golden_buf -> out_buf (skip if aliased)
    cmp     rdi, rsi
    je      .ssm_m5_copied
    push    rsi
    push    rcx
    mov     rax, rdi
    mov     rdi, rsi
    mov     rsi, rax
    mov     ecx, edx
    shl     ecx, 1
    rep     movsq
    pop     rcx
    pop     rsi
.ssm_m5_copied:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rsi                ; out_buf
    mov     r12d, edx               ; n_slots
    mov     r13d, ecx               ; loop_start
    mov     r14d, r8d               ; loop_end

    ; Pass 1: LDS (0x984) in [loop_start..loop_end]
    mov     rdi, rbx
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8d, 0x984
    call    ssm_m5_strip_pass
    test    eax, eax
    jns     .ssm_m5_ok

    ; Pass 2: LDG (0x381) in [loop_start..loop_end]
    mov     rdi, rbx
    mov     esi, r12d
    mov     edx, r13d
    mov     ecx, r14d
    mov     r8d, 0x381
    call    ssm_m5_strip_pass
    test    eax, eax
    jns     .ssm_m5_ok

    ; Pass 3: LDS (0x984) in [0..n_slots-1]
    mov     rdi, rbx
    mov     esi, r12d
    xor     edx, edx
    lea     ecx, [r12d - 1]
    mov     r8d, 0x984
    call    ssm_m5_strip_pass
    test    eax, eax
    jns     .ssm_m5_ok

    ; Pass 4: LDG (0x381) in [0..n_slots-1]
    mov     rdi, rbx
    mov     esi, r12d
    xor     edx, edx
    lea     ecx, [r12d - 1]
    mov     r8d, 0x381
    call    ssm_m5_strip_pass
    test    eax, eax
    js      .ssm_m5_ret

.ssm_m5_ok:
    mov     dword [rel g_ssm_last_op], SSM_OPID_M5
    mov     [rel g_ssm_last_slot], eax
.ssm_m5_ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.ssm_m5_err0:
    mov     eax, -1
    ret

%endif ; SPEC_SASS_MUTATE_INC
