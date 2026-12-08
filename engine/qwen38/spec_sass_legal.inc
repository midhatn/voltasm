; SPDX-License-Identifier: MIT
; ============================================================================
; spec_sass_legal.inc - Pure x86-64 NASM Volta SM70 (GV100) Static Legality
;                       Verifier for Native 128-Bit SASS Kernel Streams
;
; Zero libc. Zero CUDA. Zero libcuda.so. Self-contained include module.
;
; Exported globals (System V AMD64 ABI, preserves rbx/rbp/r12-r15):
;   ssv_decode_slot(rdi=lo, rsi=hi, rdx=SsvSlot*) -> eax (0 or SSV_ERR_*)
;   ssv_verify_kernel(rdi=buf, esi=n_slots) -> eax (0 or SSV_ERR_*)
;   ssv_verify_pair(rdi=golden, rsi=cand, edx=n_slots, ecx=mode_flags) -> eax
;   g_ssv_err_slot (u32) - failing slot index (0 on SSV_OK / SSV_ERR_LEN)
;   g_ssv_err_code (u32) - last SSV_OK / SSV_ERR_* result code
;
; Hardware laws verified fail-closed (63 SM70 12-bit opcodes, 169 exact forms):
;   Pass 0: Control word hi[63:62]==0, Law 1 stall>=12 && no_yield==1 forbidden,
;           reserved barrier 6 forbidden, wr==rd (<6) barrier alias forbidden,
;           exact SM70 opcode/modifier/guard/special-reg form decode, multi-reg
;           bundle alignment (R%w==0 && R+w<=255 for HMMA/WIDE/.64/.128/FP64/
;           CS2R/global-addr), variable-latency wr<6 tracking (XU/SFU/LSU/SHFL/
;           S2R/FP64/ATOMG), 50-bit signed BRA alignment & bounds, self-BRA stop.
;   Pass 1: Exact CFG-aware fixed-latency RAW check (4/5/6/9c GPR, 6/12c pred)
;           using compact 11-bit per-producer live masks + sparse epoch memo.
;   Pass 1b: Direct-CFG scoreboard barrier arm-window check (stall >= 2 before
;           immediate successor waiting on 1 << bar).
;   Pass 2: Full-CFG monotonic fixpoint scoreboard analysis:
;           SB_RAW, MIO_WAR (LDG/LDS/STG/STS/ATOMG addr & store-payload WAR),
;           XU_REUSE (XU/SFU/FP64 write-barrier non-reuse across branches/loops),
;           SB_WAW, and SB_WAR (GPR read-barrier WAR; ignores issue-time guard
;           predicates and HMMA synchronous accumulator bypass operand C).
;
; Mutation pair modes (ssv_verify_pair):
;   SSV_MODE_IDENTICAL (0): bit-exact match with golden + ssv_verify_kernel
;   SSV_MODE_CTRL_ONLY (1): only hi[61:41] control word may differ
;   SSV_MODE_REORDER   (2): straight-line BB multiset match modulo hi[61:41]
;                           (BRA/EXIT/BAR/sync/ATOMG/VOTE/SHFL & branch targets
;                           pinned) + control-word edits
;   SSV_MODE_RECOLOR   (4): non-mem-base D/A/B/C register edits modulo exact
;                           opcode/modifier/guard/imm/pred/mem-base preservation
;                           + control-word edits (clears/updates reuse hints)
;   SSV_MODE_ALL       (7): CTRL_ONLY | REORDER | RECOLOR (BB multiset modulo
;                           ctrl + non-mem-base D/A/B/C + full verify)
;   SSV_MODE_FREE      (8): standalone cand verify (length-preserving)
;   SSV_MODE_SWAP_CAP (16): OR-able flag capping n_slots <= 4096 (64 KiB bank)
;
; Note on SSV_MAX_SLOTS:
;   Set to 8192 so all 204 shipped SM70 kernels (including the largest 4544-slot
;   kernel, 72,704 B) verify cleanly without length rejection. Hot-swap callers
;   targeting 64 KiB ping-pong banks may OR SSV_MODE_SWAP_CAP (4096 slots).
; ============================================================================
%ifndef SPEC_SASS_LEGAL_INC
%define SPEC_SASS_LEGAL_INC

%define SSV_MAX_SLOTS           8192
%define SSV_SWAP_MAX_SLOTS      4096
%define SSV_CTRL_MASK           0x3FFFFE0000000000
%define SSV_HI41_MASK           0x000001FFFFFFFFFF

; Mutation pair mode flags
%define SSV_MODE_IDENTICAL      0
%define SSV_MODE_CTRL_ONLY      1
%define SSV_MODE_REORDER        2
%define SSV_MODE_RECOLOR        4
%define SSV_MODE_ALL            7
%define SSV_MODE_FREE           8
%define SSV_MODE_SWAP_CAP       16
%define SSV_MODE_VALID_MASK     31

; Error codes
%define SSV_OK                  0
%define SSV_ERR_LEN             1
%define SSV_ERR_HI_UNUSED       2
%define SSV_ERR_STALL_YIELD     3
%define SSV_ERR_BAR_RESERVED    4
%define SSV_ERR_BAR_ALIAS       5
%define SSV_ERR_UNKNOWN_OP      6
%define SSV_ERR_REG_BUNDLE      7
%define SSV_ERR_BRA_TARGET      8
%define SSV_ERR_UNTRACKED_VAR   9
%define SSV_ERR_RAW_LAT         10
%define SSV_ERR_PRED_LAT        11
%define SSV_ERR_ARM_WINDOW      12
%define SSV_ERR_SB_RAW          13
%define SSV_ERR_SB_WAW          14
%define SSV_ERR_SB_WAR          15
%define SSV_ERR_XU_REUSE        16
%define SSV_ERR_MIO_WAR         17
%define SSV_ERR_MUT_FORBIDDEN   18

; Pipeline enum
%define SSV_PIPE_OTHER          0
%define SSV_PIPE_INT_IADD       1
%define SSV_PIPE_INT            2
%define SSV_PIPE_SEL            3
%define SSV_PIPE_PRED_WR        4
%define SSV_PIPE_IMAD           5
%define SSV_PIPE_FALU           6
%define SSV_PIPE_FP             7
%define SSV_PIPE_FP16X2         8
%define SSV_PIPE_FP64           9
%define SSV_PIPE_HMMA           10
%define SSV_PIPE_LDG            11
%define SSV_PIPE_LDS            12
%define SSV_PIPE_STG            13
%define SSV_PIPE_STS            14
%define SSV_PIPE_ATOMG          15
%define SSV_PIPE_SHFL           16
%define SSV_PIPE_XU             17
%define SSV_PIPE_SFU            18
%define SSV_PIPE_S2R            19
%define SSV_PIPE_CS2R           20
%define SSV_PIPE_BRA            21
%define SSV_PIPE_EXIT           22
%define SSV_PIPE_BAR            23
%define SSV_PIPE_NOP            24

; Per-slot decode flags (SsvSlot.flags)
%define SSV_SF_PRED             0x01    ; guard != 7 (predicated execution)
%define SSV_SF_PRED_OFF         0x02    ; guard == 15 (@!PT never executes)
%define SSV_SF_XU               0x04    ; XU/SFU/FP64 (write barrier non-reuse)
%define SSV_SF_VAR_LAT          0x08    ; requires wr < 6 when writing reg/pred
%define SSV_SF_IADDX            0x10    ; IADD3.X carry-in Q (6c from IADD3 P)
%define SSV_SF_FSETP            0x20    ; FSETP (5c floor from IADD3)
%define SSV_SF_MEM_BASE_A       0x40    ; A is memory base addr (immutable on recolor)
%define SSV_SF_NOT_INT          0x80    ; PRED_WR not in INT group (R2P)

; Secondary flags (SsvSlot.flags2)
%define SSV_SF2_PINNED          0x01    ; BB reorder barrier (BRA/EXIT/BAR/sync/SHFL/VOTE/ATOMG)
%define SSV_SF2_BRA_SELF        0x02    ; unconditional BRA to self (pc + 16 - 16)

; Operand presence mask (SsvSlot.op_mask) for RECOLOR
%define SSV_OPM_D               0x01    ; lo[23:16]
%define SSV_OPM_A               0x02    ; lo[31:24]
%define SSV_OPM_B               0x04    ; lo[39:32]
%define SSV_OPM_C               0x08    ; hi[7:0]

; SsvSlot layout (96 bytes = 3 * 32)
%define SSVS_SIZE               96
%define SSVS_W_REGS             0       ; u64[4] (32 B)
%define SSVS_R_REGS             32      ; u64[4] (32 B)
%define SSVS_PIPE               64      ; u8
%define SSVS_FLAGS              65      ; u8
%define SSVS_OP_MASK            66      ; u8
%define SSVS_GUARD              67      ; u8
%define SSVS_STALL              68      ; u8
%define SSVS_NO_YIELD           69      ; u8
%define SSVS_WR_BAR             70      ; u8
%define SSVS_RD_BAR             71      ; u8
%define SSVS_WAIT_MASK          72      ; u8
%define SSVS_W_PREDS            73      ; u8 (bits 0..6 = P0..P6)
%define SSVS_R_PREDS            74      ; u8 (bits 0..6 = P0..P6, incl guard)
%define SSVS_N_SUCC             75      ; u8 (0..2)
%define SSVS_MIO_ADDR_REG       76      ; u8 (255 = none)
%define SSVS_MIO_ADDR_W         77      ; u8 (0, 1, 2)
%define SSVS_MIO_DATA_REG       78      ; u8 (255 = none)
%define SSVS_MIO_DATA_W         79      ; u8 (0, 1, 2, 4)
%define SSVS_SUCC0              80      ; i32
%define SSVS_SUCC1              84      ; i32
%define SSVS_REG_A              88      ; u8
%define SSVS_REG_B              89      ; u8
%define SSVS_OP12               90      ; u16
%define SSVS_W_BASE             92      ; u8 (255 = none)
%define SSVS_W_WIDTH            93      ; u8 (0, 1, 2, 4)
%define SSVS_FLAGS2             94      ; u8
%define SSVS_PRED_Q             95      ; u8 (0..6 or 7=PT)

; Pass 2 dataflow state stride (640 B = 5 * 128 B; active = 73 qwords = 584 B)
%define SSV_P2_STRIDE           640
%define SSV_P2_QWORDS           73
%define SSV_P2_WR_OFF           0       ; 6 * 32 = 192 B
%define SSV_P2_RD_OFF           192     ; 6 * 32 = 192 B
%define SSV_P2_MIO_OFF          384     ; 6 * 32 = 192 B
%define SSV_P2_WPRED_OFF        576     ; 6 * 1 = 6 B
%define SSV_P2_XULIVE_OFF       582     ; u8 (bits 0..5)

; Pass 1 DFS stack capacity (depth <= 11, binary branch -> <= 23 live max)
%define SSV_P1_STK_CAP          512

global g_ssv_err_slot, g_ssv_err_code
global ssv_decode_slot, ssv_verify_kernel, ssv_verify_pair

section .bss
alignb 64
g_ssv_err_slot:         resd 1
g_ssv_err_code:         resd 1
g_ssv_p1_cur_epoch:     resd 1
g_ssv_pad0:             resd 1

alignb 64
g_ssv_slots:            resb (SSV_MAX_SLOTS * SSVS_SIZE)

alignb 64
g_ssv_p1_epoch:         resd SSV_MAX_SLOTS
alignb 64
g_ssv_p1_seen:          resw (SSV_MAX_SLOTS * 12)
alignb 64
g_ssv_p1_stk:           resq SSV_P1_STK_CAP

alignb 64
g_ssv_p2_state:         resb (SSV_MAX_SLOTS * SSV_P2_STRIDE)
alignb 64
g_ssv_p2_cur:           resb SSV_P2_STRIDE
alignb 64
g_ssv_p2_wl:            resd SSV_MAX_SLOTS
alignb 64
g_ssv_p2_vis:           resb SSV_MAX_SLOTS
alignb 64
g_ssv_p2_inq:           resb SSV_MAX_SLOTS

; Scratch buffers for ssv_verify_pair (BB boundary marks + 128-bit sort arrays)
alignb 64
g_ssv_bb_leader:        resb SSV_MAX_SLOTS
alignb 64
g_ssv_bb_a:             resb (SSV_MAX_SLOTS * 16)
alignb 64
g_ssv_bb_b:             resb (SSV_MAX_SLOTS * 16)
alignb 64
g_ssv_tmp_slot:         resb SSVS_SIZE

section .rodata
align 4
; Valid hi[40:0] values for SM70 LDG.E.* (opcode 0x0381, 19 forms)
ssv_ldg_hi_tbl:
    dd 0x001ee100   ; LDG.E.U8.SYS
    dd 0x001ee300   ; LDG.E.S8.SYS
    dd 0x001ee500   ; LDG.E.U16.SYS
    dd 0x001ee900   ; LDG.E.SYS
    dd 0x001eeb00   ; LDG.E.64.SYS
    dd 0x001eed00   ; LDG.E.128.SYS
    dd 0x001f6900   ; LDG.E.STRONG.SYS
    dd 0x001f6d00   ; LDG.E.128.STRONG.SYS
    dd 0x000ee900   ; LDG.E.EF.SYS
    dd 0x000eeb00   ; LDG.E.EF.64.SYS
    dd 0x000eed00   ; LDG.E.EF.128.SYS
    dd 0x000ee300   ; LDG.E.EF.S8.SYS
    dd 0x000ee500   ; LDG.E.EF.U16.SYS
    dd 0x001e6900   ; LDG.E.CONSTANT.SYS
    dd 0x001e6b00   ; LDG.E.64.CONSTANT.SYS
    dd 0x001e6d00   ; LDG.E.128.CONSTANT.SYS
    dd 0x001e4d00   ; LDG.E.128.CONSTANT.GPU
    dd 0x001f4d00   ; LDG.E.128.STRONG.GPU
    dd 0x001f4900   ; LDG.E.STRONG.GPU
%define SSV_LDG_TBL_LEN 19

align 4
; Valid hi[40:0] values for SM70 STG.E.* (opcode 0x0386, 10 forms)
ssv_stg_hi_tbl:
    dd 0x0010e100   ; STG.E.U8.SYS
    dd 0x0010e500   ; STG.E.U16.SYS
    dd 0x0010e900   ; STG.E.SYS
    dd 0x0010eb00   ; STG.E.64.SYS
    dd 0x0010ed00   ; STG.E.128.SYS
    dd 0x00116900   ; STG.E.STRONG.SYS
    dd 0x0000eb00   ; STG.E.EF.64.SYS
    dd 0x0000ed00   ; STG.E.EF.128.SYS
    dd 0x00114900   ; STG.E.STRONG.GPU
    dd 0x00116d00   ; STG.E.128.STRONG.SYS
%define SSV_STG_TBL_LEN 10

align 4
; Shellsort Ciura gap sequence (descending, terminated by 0)
ssv_shell_gaps:
    dd 3937, 1750, 701, 301, 132, 57, 23, 10, 4, 1, 0

align 2
; Sorted table of all 63 supported SM70 12-bit opcodes (62 from isa.py + 0x306 I2F)
ssv_op12_keys:
    dw 0x207, 0x208, 0x209, 0x20b, 0x20c, 0x210, 0x212, 0x216
    dw 0x219, 0x220, 0x221, 0x223, 0x224, 0x225, 0x226, 0x228
    dw 0x229, 0x22b, 0x230, 0x231, 0x232, 0x236, 0x304, 0x305
    dw 0x306, 0x308, 0x309, 0x310, 0x312, 0x313, 0x381, 0x386
    dw 0x388, 0x3a8, 0x421, 0x424, 0x589, 0x624, 0x803, 0x804
    dw 0x805, 0x806, 0x807, 0x80c, 0x810, 0x812, 0x816, 0x819
    dw 0x820, 0x823, 0x824, 0x825, 0x918, 0x919, 0x947, 0x948
    dw 0x94d, 0x984, 0x98f, 0x992, 0x9ab, 0xb1d, 0xf89
%define SSV_OP12_COUNT 63

align 8
; Parallel jump table (RIP-relative offsets from ssv_op12_jbase)
ssv_op12_jbase:
ssv_op12_jt:
    dd ssv_dec_0207 - ssv_op12_jbase
    dd ssv_dec_0208 - ssv_op12_jbase
    dd ssv_dec_0209 - ssv_op12_jbase
    dd ssv_dec_020b - ssv_op12_jbase
    dd ssv_dec_020c - ssv_op12_jbase
    dd ssv_dec_0210 - ssv_op12_jbase
    dd ssv_dec_0212 - ssv_op12_jbase
    dd ssv_dec_0216 - ssv_op12_jbase
    dd ssv_dec_0219 - ssv_op12_jbase
    dd ssv_dec_0220 - ssv_op12_jbase
    dd ssv_dec_0221 - ssv_op12_jbase
    dd ssv_dec_0223 - ssv_op12_jbase
    dd ssv_dec_0224 - ssv_op12_jbase
    dd ssv_dec_0225 - ssv_op12_jbase
    dd ssv_dec_0226 - ssv_op12_jbase
    dd ssv_dec_0228 - ssv_op12_jbase
    dd ssv_dec_0229 - ssv_op12_jbase
    dd ssv_dec_022b - ssv_op12_jbase
    dd ssv_dec_0230 - ssv_op12_jbase
    dd ssv_dec_0231 - ssv_op12_jbase
    dd ssv_dec_0232 - ssv_op12_jbase
    dd ssv_dec_0236 - ssv_op12_jbase
    dd ssv_dec_0304 - ssv_op12_jbase
    dd ssv_dec_0305 - ssv_op12_jbase
    dd ssv_dec_0306 - ssv_op12_jbase
    dd ssv_dec_0308 - ssv_op12_jbase
    dd ssv_dec_0309 - ssv_op12_jbase
    dd ssv_dec_0310 - ssv_op12_jbase
    dd ssv_dec_0312 - ssv_op12_jbase
    dd ssv_dec_0313 - ssv_op12_jbase
    dd ssv_dec_0381 - ssv_op12_jbase
    dd ssv_dec_0386 - ssv_op12_jbase
    dd ssv_dec_0388 - ssv_op12_jbase
    dd ssv_dec_03a8 - ssv_op12_jbase
    dd ssv_dec_0421 - ssv_op12_jbase
    dd ssv_dec_0424 - ssv_op12_jbase
    dd ssv_dec_0589 - ssv_op12_jbase
    dd ssv_dec_0624 - ssv_op12_jbase
    dd ssv_dec_0803 - ssv_op12_jbase
    dd ssv_dec_0804 - ssv_op12_jbase
    dd ssv_dec_0805 - ssv_op12_jbase
    dd ssv_dec_0806 - ssv_op12_jbase
    dd ssv_dec_0807 - ssv_op12_jbase
    dd ssv_dec_080c - ssv_op12_jbase
    dd ssv_dec_0810 - ssv_op12_jbase
    dd ssv_dec_0812 - ssv_op12_jbase
    dd ssv_dec_0816 - ssv_op12_jbase
    dd ssv_dec_0819 - ssv_op12_jbase
    dd ssv_dec_0820 - ssv_op12_jbase
    dd ssv_dec_0823 - ssv_op12_jbase
    dd ssv_dec_0824 - ssv_op12_jbase
    dd ssv_dec_0825 - ssv_op12_jbase
    dd ssv_dec_0918 - ssv_op12_jbase
    dd ssv_dec_0919 - ssv_op12_jbase
    dd ssv_dec_0947 - ssv_op12_jbase
    dd ssv_dec_0948 - ssv_op12_jbase
    dd ssv_dec_094d - ssv_op12_jbase
    dd ssv_dec_0984 - ssv_op12_jbase
    dd ssv_dec_098f - ssv_op12_jbase
    dd ssv_dec_0992 - ssv_op12_jbase
    dd ssv_dec_09ab - ssv_op12_jbase
    dd ssv_dec_0b1d - ssv_op12_jbase
    dd ssv_dec_0f89 - ssv_op12_jbase

section .text

; ----------------------------------------------------------------------------
; Internal: ssv_set_err(eax=code, edx=slot) -> eax=code
; ----------------------------------------------------------------------------
ssv_set_err:
    mov     [rel g_ssv_err_code], eax
    mov     [rel g_ssv_err_slot], edx
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_add_reg_bundle(rdi=u64[4]* bitset, esi=reg(0..255), edx=width(1,2,4))
;   -> eax = 0 OK, 1 misaligned/overflowing bundle.
; Clobbers rax, rcx, r8, r9. Preserves rdi, rsi, rdx.
; ----------------------------------------------------------------------------
ssv_add_reg_bundle:
    cmp     esi, 255
    je      .arb_ok
    cmp     edx, 1
    je      .arb_fill
    lea     eax, [edx - 1]
    test    esi, eax
    jnz     .arb_bad
    lea     eax, [esi + edx]
    cmp     eax, 255
    ja      .arb_bad
.arb_fill:
    xor     r8d, r8d
.arb_lp:
    cmp     r8d, edx
    jae     .arb_ok
    lea     ecx, [esi + r8d]
    mov     r9d, ecx
    shr     r9d, 6
    and     ecx, 63
    mov     eax, 1
    shl     rax, cl
    or      [rdi + r9*8], rax
    inc     r8d
    jmp     .arb_lp
.arb_ok:
    xor     eax, eax
    ret
.arb_bad:
    mov     eax, 1
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_add_d(rbx=SsvSlot*, r12=lo, edx=width) -> eax=0 OK, 1 bad bundle
; Adds D = lo[23:16] to w_regs, sets op_mask |= D, records w_base/w_width.
; ----------------------------------------------------------------------------
ssv_add_d:
    or      byte [rbx + SSVS_OP_MASK], SSV_OPM_D
    mov     rax, r12
    shr     rax, 16
    movzx   esi, al
    cmp     esi, 255
    je      .ad_rz
    mov     [rbx + SSVS_W_BASE], sil
    mov     [rbx + SSVS_W_WIDTH], dl
    lea     rdi, [rbx + SSVS_W_REGS]
    jmp     ssv_add_reg_bundle
.ad_rz:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_add_a(rbx=SsvSlot*, r12=lo, edx=width) -> eax=0 OK, 1 bad bundle
; ----------------------------------------------------------------------------
ssv_add_a:
    or      byte [rbx + SSVS_OP_MASK], SSV_OPM_A
    mov     rax, r12
    shr     rax, 24
    movzx   esi, al
    mov     [rbx + SSVS_REG_A], sil
    lea     rdi, [rbx + SSVS_R_REGS]
    jmp     ssv_add_reg_bundle

; ----------------------------------------------------------------------------
; Internal: ssv_add_b(rbx=SsvSlot*, r12=lo, edx=width) -> eax=0 OK, 1 bad bundle
; ----------------------------------------------------------------------------
ssv_add_b:
    or      byte [rbx + SSVS_OP_MASK], SSV_OPM_B
    mov     rax, r12
    shr     rax, 32
    movzx   esi, al
    mov     [rbx + SSVS_REG_B], sil
    lea     rdi, [rbx + SSVS_R_REGS]
    jmp     ssv_add_reg_bundle

; ----------------------------------------------------------------------------
; Internal: ssv_add_c(rbx=SsvSlot*, r13=hi41, edx=width) -> eax=0 OK, 1 bad bundle
; ----------------------------------------------------------------------------
ssv_add_c:
    or      byte [rbx + SSVS_OP_MASK], SSV_OPM_C
    movzx   esi, r13b
    lea     rdi, [rbx + SSVS_R_REGS]
    jmp     ssv_add_reg_bundle

; ----------------------------------------------------------------------------
; Internal: ssv_add_p(rbx=SsvSlot*, r13=hi41) - adds predicate write P=hi[19:17]
; ----------------------------------------------------------------------------
ssv_add_p:
    mov     rax, r13
    shr     rax, 17
    and     eax, 7
    cmp     eax, 7
    je      .ap_done
    mov     ecx, eax
    mov     eax, 1
    shl     eax, cl
    or      [rbx + SSVS_W_PREDS], al
.ap_done:
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_add_q(rbx=SsvSlot*, r13=hi41) - adds predicate read Q=hi[25:23]
; ----------------------------------------------------------------------------
ssv_add_q:
    mov     rax, r13
    shr     rax, 23
    and     eax, 7
    mov     [rbx + SSVS_PRED_Q], al
    cmp     eax, 7
    je      .aq_done
    mov     ecx, eax
    mov     eax, 1
    shl     eax, cl
    or      [rbx + SSVS_R_PREDS], al
.aq_done:
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_lsu_width(r13=hi41) -> edx = 1, 2 (.64), or 4 (.128)
; ----------------------------------------------------------------------------
ssv_lsu_width:
    mov     rax, r13
    shr     rax, 9
    and     eax, 7
    mov     edx, 4
    cmp     eax, 6
    je      .lw_ret
    mov     edx, 2
    cmp     eax, 5
    je      .lw_ret
    mov     edx, 1
.lw_ret:
    ret

; ----------------------------------------------------------------------------
; ssv_decode_slot(rdi=lo, rsi=hi, rdx=SsvSlot*) -> eax (0, SSV_ERR_UNKNOWN_OP,
;                 or SSV_ERR_REG_BUNDLE)
; Decodes raw 128-bit Volta SM70 instruction (lo, hi) into SsvSlot.
; Does NOT validate control-word Law 1 fields (Pass 0 checks those first).
; ----------------------------------------------------------------------------
ssv_decode_slot:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8

    mov     r12, rdi                            ; lo
    mov     r14, rsi                            ; raw hi
    mov     rax, SSV_HI41_MASK
    mov     r13, rsi
    and     r13, rax                            ; hi[40:0]
    mov     rbx, rdx                            ; SsvSlot*

    ; Zero the 96-byte SsvSlot (12 qwords)
    xor     eax, eax
    mov     [rbx + 0], rax
    mov     [rbx + 8], rax
    mov     [rbx + 16], rax
    mov     [rbx + 24], rax
    mov     [rbx + 32], rax
    mov     [rbx + 40], rax
    mov     [rbx + 48], rax
    mov     [rbx + 56], rax
    mov     [rbx + 64], rax
    mov     [rbx + 72], rax
    mov     [rbx + 80], rax
    mov     [rbx + 88], rax

    ; Initialize sentinel bytes
    mov     byte [rbx + SSVS_MIO_ADDR_REG], 255
    mov     byte [rbx + SSVS_MIO_DATA_REG], 255
    mov     byte [rbx + SSVS_REG_A], 255
    mov     byte [rbx + SSVS_REG_B], 255
    mov     byte [rbx + SSVS_W_BASE], 255
    mov     byte [rbx + SSVS_PRED_Q], 7
    mov     dword [rbx + SSVS_SUCC0], -1
    mov     dword [rbx + SSVS_SUCC1], -1

    ; Extract scheduling control fields from raw hi (r14)
    mov     rax, r14
    shr     rax, 41
    mov     ecx, eax
    and     ecx, 15
    mov     [rbx + SSVS_STALL], cl
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 1
    mov     [rbx + SSVS_NO_YIELD], cl
    mov     ecx, eax
    shr     ecx, 5
    and     ecx, 7
    mov     [rbx + SSVS_WR_BAR], cl
    mov     ecx, eax
    shr     ecx, 8
    and     ecx, 7
    mov     [rbx + SSVS_RD_BAR], cl
    mov     ecx, eax
    shr     ecx, 11
    and     ecx, 63
    mov     [rbx + SSVS_WAIT_MASK], cl

    ; Extract predicate guard lo[15:12]
    mov     eax, r12d
    shr     eax, 12
    and     eax, 15
    mov     [rbx + SSVS_GUARD], al
    cmp     eax, 7
    je      .ds_guard_pt
    or      byte [rbx + SSVS_FLAGS], SSV_SF_PRED
    cmp     eax, 15
    je      .ds_guard_off
    mov     ecx, eax
    and     ecx, 7
    mov     eax, 1
    shl     eax, cl
    mov     [rbx + SSVS_R_PREDS], al
    jmp     .ds_guard_pt
.ds_guard_off:
    or      byte [rbx + SSVS_FLAGS], SSV_SF_PRED_OFF
.ds_guard_pt:

    ; Extract 12-bit opcode lo[11:0] and binary-search ssv_op12_keys[63]
    mov     eax, r12d
    and     eax, 0xfff
    mov     [rbx + SSVS_OP12], ax

    lea     r8, [rel ssv_op12_keys]
    xor     ecx, ecx                            ; low = 0
    mov     edx, SSV_OP12_COUNT - 1             ; high = 62
.ds_bsearch:
    cmp     ecx, edx
    jg      ssv_dec_unk
    lea     r9d, [ecx + edx]
    shr     r9d, 1                              ; mid
    movzx   r10d, word [r8 + r9*2]
    cmp     eax, r10d
    je      .ds_found
    jb      .ds_lo
    lea     ecx, [r9d + 1]
    jmp     .ds_bsearch
.ds_lo:
    lea     edx, [r9d - 1]
    jmp     .ds_bsearch

.ds_found:
    lea     r8, [rel ssv_op12_jbase]
    movsxd  rax, dword [r8 + r9*4]
    add     rax, r8
    jmp     rax

; --- Per-opcode exact SM70 form decoders ---
; Entry contract: rbx=SsvSlot*, r12=lo, r13=hi[40:0], r14=raw hi.

; 0x207: SEL Rd, Ra, Rb, Pq
ssv_dec_0207:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x207
    jne     ssv_dec_unk
    mov     rcx, 0x000001fffc7fffff
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_SEL
    call    ssv_add_q
    jmp     ssv_dec_dab1

; 0x208: FSEL Rd, Ra, Rb, Pq
ssv_dec_0208:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x208
    jne     ssv_dec_unk
    mov     rcx, 0x000001fffc7fffff
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FALU
    call    ssv_add_q
    jmp     ssv_dec_dab1

; 0x209: FMNMX Rd, Ra, [|]Rb, [!]PT
ssv_dec_0209:
    mov     rcx, 0xbfffff0000000fff             ; bit 62 = |B| allowed
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x209
    jne     ssv_dec_unk
    mov     rcx, 0x000001fffbffffff             ; bit 26 = !PT allowed
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00003800000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FALU
    jmp     ssv_dec_dab1

; 0x20b: FSETP.{LT..GE}.AND Pp, PT, Ra, Rb, PT
ssv_dec_020b:
    mov     rcx, 0xffffff0000ff0fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x20b
    jne     ssv_dec_unk
    mov     rcx, 0x000001fffff18fff
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00003f00000
    jne     ssv_dec_unk
    mov     rax, r13
    shr     rax, 12
    and     eax, 7
    sub     eax, 1
    cmp     eax, 5
    ja      ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_PRED_WR
    or      byte [rbx + SSVS_FLAGS], SSV_SF_FSETP
    call    ssv_add_p
    mov     edx, 1
    call    ssv_add_a
    mov     edx, 1
    call    ssv_add_b
    jmp     ssv_dec_ok

; 0x20c: ISETP.{LT..GE}[.U32].AND Pp, PT, Ra, Rb, PT | ISETP.LT.U32.AND ..., Pq
ssv_dec_020c:
    mov     rcx, 0xffffff0000ff0fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x20c
    jne     ssv_dec_unk
    mov     rcx, 0x000001fffc71ffff
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00000701070
    je      .d020c_q
    mov     rcx, 0x000001fffff18dff
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00003f00070
    jne     ssv_dec_unk
    mov     rax, r13
    shr     rax, 12
    and     eax, 7
    sub     eax, 1
    cmp     eax, 5
    ja      ssv_dec_unk
    jmp     .d020c_emit
.d020c_q:
    call    ssv_add_q
.d020c_emit:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_PRED_WR
    call    ssv_add_p
    mov     edx, 1
    call    ssv_add_a
    mov     edx, 1
    call    ssv_add_b
    jmp     ssv_dec_ok

; 0x210: IADD3 / IADD3(carry) / IADD3.X (reg B)
ssv_dec_0210:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x210
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00007ffe000
    je      .d0210_plain
    cmp     rax, 0x00007ffe800
    je      .d0210_plain
    mov     rcx, 0x000001fffff1ff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00007f1e000
    je      .d0210_cout
    mov     rcx, 0x000001fffc7fff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x000007fe400
    jne     ssv_dec_unk
    or      byte [rbx + SSVS_FLAGS], SSV_SF_IADDX
    call    ssv_add_q
    jmp     .d0210_plain
.d0210_cout:
    call    ssv_add_p
.d0210_plain:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_INT_IADD
    jmp     ssv_dec_dabc1

; 0x212: LOP3.LUT Rd, Ra, Rb, Rc, lut, !PT
ssv_dec_0212:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x212
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffff0000
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x000078e0000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_INT
    jmp     ssv_dec_dabc1

; 0x216: PRMT Rd, Ra, Rb, Rc
ssv_dec_0216:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x216
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_INT
    jmp     ssv_dec_dabc1

; 0x219: SHF.L.U32 Rd, Ra, Rb, Rc
ssv_dec_0219:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x219
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x600
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_INT
    jmp     ssv_dec_dabc1

; 0x220: FMUL Rd, Ra, Rb
ssv_dec_0220:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x220
    jne     ssv_dec_unk
    cmp     r13, 0x00000400000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP
    jmp     ssv_dec_dab1

; 0x221: FADD Rd, Ra, [-]Rb
ssv_dec_0221:
    mov     rcx, 0x7fffff0000000fff             ; bit 63 = -B allowed
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x221
    jne     ssv_dec_unk
    test    r13, r13
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP
    jmp     ssv_dec_dab1

; 0x223: FFMA Rd, [-]Ra, Rb, [-]Rc (0, 0x100, 0x800)
ssv_dec_0223:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x223
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    test    rax, rax
    jz      .d0223_ok
    cmp     rax, 0x100
    je      .d0223_ok
    cmp     rax, 0x800
    jne     ssv_dec_unk
.d0223_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP
    jmp     ssv_dec_dabc1

; 0x224: IMAD.U32 Rd, Ra, Rb, Rc
ssv_dec_0224:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x224
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x000078e0000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_IMAD
    jmp     ssv_dec_dabc1

; 0x225: IMAD.WIDE.U32 Rd2, Ra, Rb, Rc2
ssv_dec_0225:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x225
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x000078e0000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_IMAD
    mov     edx, 2
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 1
    call    ssv_add_a
    mov     edx, 1
    call    ssv_add_b
    mov     edx, 2
    call    ssv_add_c
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    jmp     ssv_dec_ok

; 0x226: IDP.4A.S8.S8 Rd, Ra, Rb, Rc
ssv_dec_0226:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x226
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x600
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_OTHER
    jmp     ssv_dec_dabc1

; 0x228: DMUL Rd2, Ra2, Rb2 (FP64 + XU variable-latency)
ssv_dec_0228:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x228
    jne     ssv_dec_unk
    test    r13, r13
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP64
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    mov     edx, 2
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_a
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_b
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    jmp     ssv_dec_ok

; 0x229: DADD Rd2, Ra2, -Rc2 (FP64 + XU variable-latency)
ssv_dec_0229:
    mov     rcx, 0xffffffff00000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x229
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x800
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP64
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    mov     edx, 2
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_a
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_c
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    jmp     ssv_dec_ok

; 0x22b: DFMA Rd2, Ra2, Rb2, Rc2 (FP64 + XU variable-latency)
ssv_dec_022b:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x22b
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP64
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    jmp     ssv_dec_dabc2

; 0x230: HADD2 Rd, Ra, Rb | HADD2.F32 Rd, Ra.H{0,1}_H{0,1}, -RZ.H0_H0
ssv_dec_0230:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP16X2
    test    r13, r13
    jnz     .d0230_f32
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x230
    jne     ssv_dec_unk
    jmp     ssv_dec_dab1
.d0230_f32:
    cmp     r13, 0x4800
    je      .d0230_f32_lo
    cmp     r13, 0x4c00
    jne     ssv_dec_unk
.d0230_f32_lo:
    mov     rcx, 0xffffffff00000fff
    mov     rax, r12
    and     rax, rcx
    mov     rcx, 0xa00000ff00000230
    cmp     rax, rcx
    jne     ssv_dec_unk
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    jmp     ssv_dec_ok

; 0x231: HFMA2 Rd, Ra, Rb, [-]Rc
ssv_dec_0231:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x231
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    test    rax, rax
    jz      .d0231_ok
    cmp     rax, 0x100000
    jne     ssv_dec_unk
.d0231_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP16X2
    jmp     ssv_dec_dabc1

; 0x232: HMUL2 Rd, Ra, Rb
ssv_dec_0232:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x232
    jne     ssv_dec_unk
    test    r13, r13
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP16X2
    jmp     ssv_dec_dab1

; 0x236: HMMA.884.{F32.F32.STEP0..3, F16.F16.STEP0..1} {RR, CR, RC}
ssv_dec_0236:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x236
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    ; Layout bits [10:9] must be 0x000 (RR), 0x200 (CR), or 0x400 (RC); 0x600 invalid
    mov     rcx, rax
    and     ecx, 0x600
    cmp     ecx, 0x600
    je      ssv_dec_unk
    ; Check F32.F32 (STEP0..3 in bits [16:15], base 0x5000)
    mov     rcx, rax
    and     rcx, ~0x18600
    cmp     rcx, 0x5000
    je      .d0236_ok
    ; Check F16.F16 (STEP0..1 in bit 15, base 0x0000)
    mov     rcx, rax
    and     rcx, ~0x08600
    test    rcx, rcx
    jnz     ssv_dec_unk
.d0236_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_HMMA
    jmp     ssv_dec_dabc2

; 0x304: F2F.F16.F32 Rd, Rb (XU)
ssv_dec_0304:
    mov     rcx, 0xffffff00ff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x304
    jne     ssv_dec_unk
    cmp     r13, 0x00200800
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_XU
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    jmp     ssv_dec_db1

; 0x305: F2I.NTZ / F2I.TRUNC.NTZ Rd, Rb (XU)
ssv_dec_0305:
    mov     rcx, 0xffffff00ff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x305
    jne     ssv_dec_unk
    cmp     r13, 0x00203100
    je      .d0305_ok
    cmp     r13, 0x0020f100
    jne     ssv_dec_unk
.d0305_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_XU
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    jmp     ssv_dec_db1

; 0x306: I2F.F32.S32 Rd, Rb (XU, defined in sass_sm70.inc)
ssv_dec_0306:
    mov     rcx, 0xffffff00ff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x306
    jne     ssv_dec_unk
    cmp     r13, 0x00201400
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_XU
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    jmp     ssv_dec_db1

; 0x308: MUFU.{COS,SIN,EX2,LG2,RCP,RSQ} Rd, Rb (SFU)
ssv_dec_0308:
    mov     rcx, 0xffffff00ff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x308
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffc3ff
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     rax, r13
    shr     rax, 10
    and     eax, 15
    cmp     eax, 5
    ja      ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_SFU
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    jmp     ssv_dec_db1

; 0x309: POPC Rd, Rb (XU)
ssv_dec_0309:
    mov     rcx, 0xffffff00ff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x309
    jne     ssv_dec_unk
    test    r13, r13
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_XU
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    jmp     ssv_dec_db1

; 0x310: F2F.F32.F64 Rd, Rb2 (XU)
ssv_dec_0310:
    mov     rcx, 0xffffff00ff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x310
    jne     ssv_dec_unk
    cmp     r13, 0x00301000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_XU
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 2
    call    ssv_add_b
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    jmp     ssv_dec_ok

; 0x312: I2F.F64.U32 Rd2, Rb (XU)
ssv_dec_0312:
    mov     rcx, 0xffffff00ff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x312
    jne     ssv_dec_unk
    cmp     r13, 0x00201800
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_XU
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    mov     edx, 2
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 1
    call    ssv_add_b
    jmp     ssv_dec_ok

; 0x313: FRND.F64 Rd2, Rb2 (XU)
ssv_dec_0313:
    mov     rcx, 0xffffff00ff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x313
    jne     ssv_dec_unk
    cmp     r13, 0x00301800
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_XU
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_XU | SSV_SF_VAR_LAT)
    mov     edx, 2
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_b
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    jmp     ssv_dec_ok

; 0x381: LDG.E.* Rd{1,2,4}, [Ra2 + imm24]
ssv_dec_0381:
    mov     rcx, 0x000000ff00000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x381
    jne     ssv_dec_unk
    lea     r8, [rel ssv_ldg_hi_tbl]
    xor     ecx, ecx
.d0381_lp:
    mov     eax, [r8 + rcx*4]                   ; zero-extended to 64-bit
    cmp     r13, rax
    je      .d0381_hit
    inc     ecx
    cmp     ecx, SSV_LDG_TBL_LEN
    jb      .d0381_lp
    jmp     ssv_dec_unk
.d0381_hit:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_LDG
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_VAR_LAT | SSV_SF_MEM_BASE_A)
    call    ssv_lsu_width
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_a
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    movzx   eax, byte [rbx + SSVS_REG_A]
    cmp     eax, 255
    je      ssv_dec_ok
    mov     [rbx + SSVS_MIO_ADDR_REG], al
    mov     byte [rbx + SSVS_MIO_ADDR_W], 2
    jmp     ssv_dec_ok

; 0x386: STG.E.* [Ra2 + imm24], Rb{1,2,4}
ssv_dec_0386:
    mov     rcx, 0x0000000000ff0fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x386
    jne     ssv_dec_unk
    lea     r8, [rel ssv_stg_hi_tbl]
    xor     ecx, ecx
.d0386_lp:
    mov     eax, [r8 + rcx*4]
    cmp     r13, rax
    je      .d0386_hit
    inc     ecx
    cmp     ecx, SSV_STG_TBL_LEN
    jb      .d0386_lp
    jmp     ssv_dec_unk
.d0386_hit:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_STG
    or      byte [rbx + SSVS_FLAGS], SSV_SF_MEM_BASE_A
    mov     edx, 2
    call    ssv_add_a
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    movzx   eax, byte [rbx + SSVS_REG_A]
    cmp     eax, 255
    je      .d0386_b
    mov     [rbx + SSVS_MIO_ADDR_REG], al
    mov     byte [rbx + SSVS_MIO_ADDR_W], 2
.d0386_b:
    call    ssv_lsu_width
    push    rdx
    call    ssv_add_b
    pop     rdx
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    movzx   eax, byte [rbx + SSVS_REG_B]
    cmp     eax, 255
    je      ssv_dec_ok
    mov     [rbx + SSVS_MIO_DATA_REG], al
    mov     [rbx + SSVS_MIO_DATA_W], dl
    jmp     ssv_dec_ok

; 0x388: STS.{U16,32,64,128} [Ra + imm24], Rb{1,2,4}
ssv_dec_0388:
    mov     rcx, 0x0000000000ff0fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x388
    jne     ssv_dec_unk
    cmp     r13, 0x400
    je      .d0388_ok
    cmp     r13, 0x800
    je      .d0388_ok
    cmp     r13, 0xa00
    je      .d0388_ok
    cmp     r13, 0xc00
    jne     ssv_dec_unk
.d0388_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_STS
    or      byte [rbx + SSVS_FLAGS], SSV_SF_MEM_BASE_A
    mov     edx, 1
    call    ssv_add_a
    movzx   eax, byte [rbx + SSVS_REG_A]
    cmp     eax, 255
    je      .d0388_b
    mov     [rbx + SSVS_MIO_ADDR_REG], al
    mov     byte [rbx + SSVS_MIO_ADDR_W], 1
.d0388_b:
    call    ssv_lsu_width
    push    rdx
    call    ssv_add_b
    pop     rdx
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    movzx   eax, byte [rbx + SSVS_REG_B]
    cmp     eax, 255
    je      ssv_dec_ok
    mov     [rbx + SSVS_MIO_DATA_REG], al
    mov     [rbx + SSVS_MIO_DATA_W], dl
    jmp     ssv_dec_ok

; 0x3a8: ATOMG.E.ADD.STRONG.GPU PT, Rd, [Ra2], Rb
ssv_dec_03a8:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x3a8
    jne     ssv_dec_unk
    cmp     r13, 0x001f41ff
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_ATOMG
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_VAR_LAT | SSV_SF_MEM_BASE_A)
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 2
    call    ssv_add_a
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    movzx   eax, byte [rbx + SSVS_REG_A]
    cmp     eax, 255
    je      .d03a8_b
    mov     [rbx + SSVS_MIO_ADDR_REG], al
    mov     byte [rbx + SSVS_MIO_ADDR_W], 2
.d03a8_b:
    mov     edx, 1
    call    ssv_add_b
    movzx   eax, byte [rbx + SSVS_REG_B]
    cmp     eax, 255
    je      ssv_dec_ok
    mov     [rbx + SSVS_MIO_DATA_REG], al
    mov     byte [rbx + SSVS_MIO_DATA_W], 1
    jmp     ssv_dec_ok

; 0x421: FADD Rd, Ra, imm32
ssv_dec_0421:
    test    r13, r13
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    jmp     ssv_dec_ok

; 0x424: IMAD.MOV.U32 Rd, RZ, RZ, imm32
ssv_dec_0424:
    mov     eax, r12d
    and     eax, 0xff000fff
    cmp     eax, 0xff000424
    jne     ssv_dec_unk
    cmp     r13, 0x000078e00ff
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_IMAD
    mov     edx, 1
    call    ssv_add_d
    jmp     ssv_dec_ok

; 0x589: SHFL.IDX PT, Rd, Ra, Rb, 0x1f
ssv_dec_0589:
    mov     rcx, 0xffffff0000000fff
    mov     rax, r12
    and     rax, rcx
    mov     rcx, 0x00001f0000000589
    cmp     rax, rcx
    jne     ssv_dec_unk
    cmp     r13, 0x000e0000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_SHFL
    or      byte [rbx + SSVS_FLAGS], SSV_SF_VAR_LAT
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jmp     ssv_dec_dab1

; 0x624: IMAD.MOV.U32 Rd, RZ, RZ, c[0x0][K]
ssv_dec_0624:
    mov     rcx, 0xffc000ffff000fff
    mov     rax, r12
    and     rax, rcx
    mov     rcx, 0x00000000ff000624
    cmp     rax, rcx
    jne     ssv_dec_unk
    cmp     r13, 0x000078e00ff
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_IMAD
    mov     edx, 1
    call    ssv_add_d
    jmp     ssv_dec_ok

; 0x803: P2R[.B1] Rd, PR, Ra, imm32
ssv_dec_0803:
    test    r13, r13
    jz      .d0803_ok
    cmp     r13, 0x1000
    jne     ssv_dec_unk
.d0803_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_OTHER
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    jmp     ssv_dec_ok

; 0x804: R2P PR, Ra[.B1], imm32
ssv_dec_0804:
    mov     eax, r12d
    and     eax, 0x00ff0fff
    cmp     eax, 0x00000804
    jne     ssv_dec_unk
    test    r13, r13
    jz      .d0804_ok
    cmp     r13, 0x1000
    jne     ssv_dec_unk
.d0804_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_PRED_WR
    or      byte [rbx + SSVS_FLAGS], SSV_SF_NOT_INT
    mov     rax, r12
    shr     rax, 32
    and     eax, 0x7f
    mov     [rbx + SSVS_W_PREDS], al
    mov     edx, 1
    call    ssv_add_a
    jmp     ssv_dec_ok

; 0x805: CS2R Rd2, {SRZ, SR_GLOBALTIMERLO}
ssv_dec_0805:
    mov     rcx, 0xffffffffff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x805
    jne     ssv_dec_unk
    cmp     r13, 0x0001ff00
    je      .d0805_ok
    cmp     r13, 0x00015200
    jne     ssv_dec_unk
.d0805_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_CS2R
    mov     edx, 2
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    jmp     ssv_dec_ok

; 0x806: VOTE.ANY Rd, Pp, Pq
ssv_dec_0806:
    mov     rcx, 0xffffffffff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x806
    jne     ssv_dec_unk
    mov     rcx, 0x000001fffc71ffff
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x100
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_OTHER
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    call    ssv_add_p
    call    ssv_add_q
    mov     edx, 1
    call    ssv_add_d
    jmp     ssv_dec_ok

; 0x807: SEL Rd, Ra, imm32, Pq
ssv_dec_0807:
    mov     rcx, 0x000001fffc7fffff
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_SEL
    call    ssv_add_q
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    jmp     ssv_dec_ok

; 0x80c: ISETP.{LT..GE}[.U32].AND Pp, PT, Ra, imm32, PT
ssv_dec_080c:
    mov     eax, r12d
    and     eax, 0x00ff0fff
    cmp     eax, 0x0000080c
    jne     ssv_dec_unk
    mov     rcx, 0x000001fffff18dff
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00003f00070
    jne     ssv_dec_unk
    mov     rax, r13
    shr     rax, 12
    and     eax, 7
    sub     eax, 1
    cmp     eax, 5
    ja      ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_PRED_WR
    call    ssv_add_p
    mov     edx, 1
    call    ssv_add_a
    jmp     ssv_dec_ok

; 0x810: IADD3 / IADD3(carry) / IADD3.X (imm32)
ssv_dec_0810:
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00007ffe000
    je      .d0810_plain
    cmp     rax, 0x00007ffe800
    je      .d0810_plain
    mov     rcx, 0x000001fffff1ff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00007f1e000
    je      .d0810_cout
    mov     rcx, 0x000001fffc7fff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x000007fe400
    jne     ssv_dec_unk
    or      byte [rbx + SSVS_FLAGS], SSV_SF_IADDX
    call    ssv_add_q
    jmp     .d0810_plain
.d0810_cout:
    call    ssv_add_p
.d0810_plain:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_INT_IADD
    jmp     ssv_dec_dac1

; 0x812: LOP3.LUT Rd, Ra, imm32, Rc, lut, !PT
ssv_dec_0812:
    mov     rcx, 0x000001ffffff0000
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x000078e0000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_INT
    jmp     ssv_dec_dac1

; 0x816: PRMT Rd, Ra, imm16, Rc
ssv_dec_0816:
    mov     rcx, 0xffff000000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x816
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_INT
    jmp     ssv_dec_dac1

; 0x819: SHF.R.U32[.HI] Rd, Ra, imm5, Rc
ssv_dec_0819:
    mov     rcx, 0xffffffe000000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x819
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x1600
    je      .d0819_ok
    cmp     rax, 0x11600
    jne     ssv_dec_unk
.d0819_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_INT
    jmp     ssv_dec_dac1

; 0x820: FMUL Rd, Ra, imm32
ssv_dec_0820:
    cmp     r13, 0x00000400000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    jmp     ssv_dec_ok

; 0x823: FFMA Rd, Ra, imm32, Rc
ssv_dec_0823:
    mov     rcx, 0x000001ffffffff00
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_FP
    jmp     ssv_dec_dac1

; 0x824: IMAD.U32 Rd, Ra, imm32, Rc
ssv_dec_0824:
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x000078e0000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_IMAD
    jmp     ssv_dec_dac1

; 0x825: IMAD.WIDE.U32 Rd2, Ra, imm32, Rc2
ssv_dec_0825:
    mov     rcx, 0x000001ffffffff00
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x000078e0000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_IMAD
    mov     edx, 2
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 1
    call    ssv_add_a
    mov     edx, 2
    call    ssv_add_c
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    jmp     ssv_dec_ok

; 0x918: NOP (unguarded: guard MUST be 7)
ssv_dec_0918:
    cmp     r12, 0x7918
    jne     ssv_dec_unk
    test    r13, r13
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_NOP
    jmp     ssv_dec_ok

; 0x919: S2R Rd, SR_* (valid S in {0, 33, 34, 35, 37, 38, 39})
ssv_dec_0919:
    mov     rcx, 0xffffffffff000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x919
    jne     ssv_dec_unk
    mov     rcx, 0x000001ffffff00ff
    test    r13, rcx
    jnz     ssv_dec_unk
    mov     rax, r13
    shr     rax, 8
    and     eax, 255
    test    eax, eax
    jz      .d0919_ok
    cmp     eax, 33
    jb      ssv_dec_unk
    cmp     eax, 39
    ja      ssv_dec_unk
    cmp     eax, 36
    je      ssv_dec_unk
.d0919_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_S2R
    or      byte [rbx + SSVS_FLAGS], SSV_SF_VAR_LAT
    mov     edx, 1
    call    ssv_add_d
    jmp     ssv_dec_ok

; 0x947: BRA target50
ssv_dec_0947:
    mov     eax, r12d
    and     eax, 0xffff0fff
    cmp     eax, 0x00000947
    jne     ssv_dec_unk
    mov     rcx, 0x000001fffffc0000
    mov     rax, r13
    and     rax, rcx
    cmp     rax, 0x00003800000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_BRA
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jmp     ssv_dec_ok

; 0x948: WARPSYNC 0xffffffff (unguarded: guard MUST be 7)
ssv_dec_0948:
    mov     rcx, 0xffffffff00007948
    cmp     r12, rcx
    jne     ssv_dec_unk
    cmp     r13, 0x00003800000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_OTHER
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jmp     ssv_dec_ok

; 0x94d: EXIT
ssv_dec_094d:
    mov     rcx, 0xffffffffffff0fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x94d
    jne     ssv_dec_unk
    cmp     r13, 0x00003800000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_EXIT
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jmp     ssv_dec_ok

; 0x984: LDS.{U16,32,64,128} Rd{1,2,4}, [Ra + imm24]
ssv_dec_0984:
    mov     rcx, 0x000000ff00000fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x984
    jne     ssv_dec_unk
    cmp     r13, 0x400
    je      .d0984_ok
    cmp     r13, 0x800
    je      .d0984_ok
    cmp     r13, 0xa00
    je      .d0984_ok
    cmp     r13, 0xc00
    jne     ssv_dec_unk
.d0984_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_LDS
    or      byte [rbx + SSVS_FLAGS], (SSV_SF_VAR_LAT | SSV_SF_MEM_BASE_A)
    call    ssv_lsu_width
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 1
    call    ssv_add_a
    movzx   eax, byte [rbx + SSVS_REG_A]
    cmp     eax, 255
    je      ssv_dec_ok
    mov     [rbx + SSVS_MIO_ADDR_REG], al
    mov     byte [rbx + SSVS_MIO_ADDR_W], 1
    jmp     ssv_dec_ok

; 0x98f: CCTL.IVALL
ssv_dec_098f:
    mov     rcx, 0xffffffffffff0fff
    mov     rax, r12
    and     rax, rcx
    mov     rcx, 0x00000000ff00098f
    cmp     rax, rcx
    jne     ssv_dec_unk
    cmp     r13, 0x00002000000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_OTHER
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jmp     ssv_dec_ok

; 0x992: MEMBAR.ALL.{GPU,SYS}
ssv_dec_0992:
    mov     rcx, 0xffffffffffff0fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x992
    jne     ssv_dec_unk
    cmp     r13, 0xa000
    je      .d0992_ok
    cmp     r13, 0xb000
    jne     ssv_dec_unk
.d0992_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_OTHER
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jmp     ssv_dec_ok

; 0x9ab: ERRBAR
ssv_dec_09ab:
    mov     rcx, 0xffffffffffff0fff
    mov     rax, r12
    and     rax, rcx
    cmp     rax, 0x9ab
    jne     ssv_dec_unk
    test    r13, r13
    jnz     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_OTHER
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jmp     ssv_dec_ok

; 0xb1d: BAR.SYNC / BAR.SYNC.DEFER_BLOCKING (unguarded: guard MUST be 7)
ssv_dec_0b1d:
    cmp     r12, 0x7b1d
    jne     ssv_dec_unk
    test    r13, r13
    jz      .d0b1d_ok
    cmp     r13, 0x10000
    jne     ssv_dec_unk
.d0b1d_ok:
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_BAR
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jmp     ssv_dec_ok

; 0xf89: SHFL.{BFLY,IDX} PT, Rd, Ra, imm5, 0x1f
ssv_dec_0f89:
    mov     rcx, 0xf01fffff00000fff
    mov     rax, r12
    and     rax, rcx
    mov     rcx, 0x00001f0000000f89
    cmp     rax, rcx
    jne     ssv_dec_unk
    mov     rax, r12
    shr     rax, 58
    and     eax, 3
    test    eax, eax
    jz      .d0f89_mode_ok
    cmp     eax, 3
    jne     ssv_dec_unk
.d0f89_mode_ok:
    cmp     r13, 0x000e0000
    jne     ssv_dec_unk
    mov     byte [rbx + SSVS_PIPE], SSV_PIPE_SHFL
    or      byte [rbx + SSVS_FLAGS], SSV_SF_VAR_LAT
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    jmp     ssv_dec_ok

; --- Shared operand epilogues ---
ssv_dec_db1:
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_b
    jmp     ssv_dec_ok

ssv_dec_dab1:
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    mov     edx, 1
    call    ssv_add_b
    jmp     ssv_dec_ok

ssv_dec_dac1:
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    mov     edx, 1
    call    ssv_add_c
    jmp     ssv_dec_ok

ssv_dec_dabc1:
    mov     edx, 1
    call    ssv_add_d
    mov     edx, 1
    call    ssv_add_a
    mov     edx, 1
    call    ssv_add_b
    mov     edx, 1
    call    ssv_add_c
    jmp     ssv_dec_ok

ssv_dec_dabc2:
    mov     edx, 2
    call    ssv_add_d
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_a
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_b
    test    eax, eax
    jnz     ssv_dec_bad_bnd
    mov     edx, 2
    call    ssv_add_c
    test    eax, eax
    jnz     ssv_dec_bad_bnd

ssv_dec_ok:
    xor     eax, eax
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

ssv_dec_unk:
    mov     eax, SSV_ERR_UNKNOWN_OP
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

ssv_dec_bad_bnd:
    mov     eax, SSV_ERR_REG_BUNDLE
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_is_int_pipe(al=pipe, dl=flags) -> cl = 1 if INT group else 0
; Matches check_raw_sm70.py pipe_of() == "INT" (IADD/LOP/SHF/SEL/PRMT/ISETP/FSETP).
; ----------------------------------------------------------------------------
ssv_is_int_pipe:
    xor     ecx, ecx
    cmp     al, SSV_PIPE_INT_IADD
    jb      .iip_ret
    cmp     al, SSV_PIPE_SEL
    jbe     .iip_yes
    cmp     al, SSV_PIPE_PRED_WR
    jne     .iip_ret
    test    dl, SSV_SF_NOT_INT                  ; exclude R2P
    jnz     .iip_ret
.iip_yes:
    mov     ecx, 1
.iip_ret:
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_req_reg_lat(rdi=prod SsvSlot*, rsi=cons SsvSlot*,
;                           edx=is_mio_addr, ecx=is_mio_data) -> eax (4,5,6,9)
; Exact Law 2 Volta SM70 fixed-latency table matching check_raw_sm70.py +
; audit_sass_sm70.py (IADD3 -> FSETP >= 5c).
; ----------------------------------------------------------------------------
ssv_req_reg_lat:
    movzx   r8d, byte [rdi + SSVS_PIPE]         ; pp
    movzx   r9d, byte [rsi + SSVS_PIPE]         ; cp
    ; FP16x2 / FP64 -> any consumer = 9c
    cmp     r8d, SSV_PIPE_FP16X2
    je      .rrl_9
    cmp     r8d, SSV_PIPE_FP64
    je      .rrl_9

    ; Save is_mio_addr (r10d) and is_mio_data (r11d)
    mov     r10d, edx
    mov     r11d, ecx

    ; Compute p_int in eax (saved to esi? use edx)
    mov     al, r8b
    movzx   edx, byte [rdi + SSVS_FLAGS]
    call    ssv_is_int_pipe
    push    rcx                                 ; [rsp] = p_int (0 or 1)

    ; Compute p_alu4 = p_int || pp in {IMAD, FALU, FP}
    mov     eax, ecx
    cmp     r8d, SSV_PIPE_IMAD
    je      .rrl_pa1
    cmp     r8d, SSV_PIPE_FALU
    je      .rrl_pa1
    cmp     r8d, SSV_PIPE_FP
    jne     .rrl_pa_done
.rrl_pa1:
    mov     eax, 1
.rrl_pa_done:
    mov     edx, eax                            ; edx = p_alu4

    ; is_mio_data && p_alu4 -> 6c
    test    r11d, r11d
    jz      .rrl_not_mdata
    test    edx, edx
    jnz     .rrl_pop_6
.rrl_not_mdata:

    ; Compute c_int in ecx
    push    rdx                                 ; save p_alu4
    mov     al, r9b
    movzx   edx, byte [rsi + SSVS_FLAGS]
    call    ssv_is_int_pipe                     ; ecx = c_int
    pop     rdx                                 ; edx = p_alu4
    pop     rax                                 ; eax = p_int

    ; INT <-> IMAD = 6c
    test    eax, eax
    jz      .rrl_chk_imad_int
    cmp     r9d, SSV_PIPE_IMAD
    je      .rrl_6
.rrl_chk_imad_int:
    cmp     r8d, SSV_PIPE_IMAD
    jne     .rrl_chk_falu_imad
    test    ecx, ecx
    jnz     .rrl_6
.rrl_chk_falu_imad:
    ; FALU <-> IMAD = 6c
    cmp     r8d, SSV_PIPE_FALU
    jne     .rrl_chk_imad_falu
    cmp     r9d, SSV_PIPE_IMAD
    je      .rrl_6
.rrl_chk_imad_falu:
    cmp     r8d, SSV_PIPE_IMAD
    jne     .rrl_chk_falu_fp
    cmp     r9d, SSV_PIPE_FALU
    je      .rrl_6
.rrl_chk_falu_fp:
    ; FALU <-> FP = 6c
    cmp     r8d, SSV_PIPE_FALU
    jne     .rrl_chk_fp_falu
    cmp     r9d, SSV_PIPE_FP
    je      .rrl_6
.rrl_chk_fp_falu:
    cmp     r8d, SSV_PIPE_FP
    jne     .rrl_chk_int_fp
    cmp     r9d, SSV_PIPE_FALU
    je      .rrl_6
.rrl_chk_int_fp:
    ; INT -> FP or FALU: 5c if IADD3 else 6c
    test    eax, eax
    jz      .rrl_chk_falu_out
    cmp     r9d, SSV_PIPE_FP
    je      .rrl_int_fp_hit
    cmp     r9d, SSV_PIPE_FALU
    je      .rrl_int_fp_hit
    ; IADD3 -> FSETP = 5c (audit_sass_sm70.py)
    cmp     r8d, SSV_PIPE_INT_IADD
    jne     .rrl_chk_int_h2
    test    byte [rsi + SSVS_FLAGS], SSV_SF_FSETP
    jnz     .rrl_5
    jmp     .rrl_chk_int_h2
.rrl_int_fp_hit:
    cmp     r8d, SSV_PIPE_INT_IADD
    je      .rrl_5
    jmp     .rrl_6
.rrl_chk_falu_out:
    ; FALU -> FALU / XU / SFU / SHFL / LDG / LDS / STG / STS / ATOMG = 6c
    cmp     r8d, SSV_PIPE_FALU
    jne     .rrl_chk_int_h2
    cmp     r9d, SSV_PIPE_FALU
    je      .rrl_6
    cmp     r9d, SSV_PIPE_LDG
    jb      .rrl_chk_int_h2
    cmp     r9d, SSV_PIPE_SFU
    jbe     .rrl_6
.rrl_chk_int_h2:
    ; (INT or FALU) -> FP16x2 = 6c
    cmp     r9d, SSV_PIPE_FP16X2
    jne     .rrl_chk_mio_addr
    test    eax, eax
    jnz     .rrl_6
    cmp     r8d, SSV_PIPE_FALU
    je      .rrl_6
.rrl_chk_mio_addr:
    ; (is_mio_addr or SHFL) && p_alu4 -> 6c
    test    edx, edx
    jz      .rrl_4
    test    r10d, r10d
    jnz     .rrl_6
    cmp     r9d, SSV_PIPE_SHFL
    je      .rrl_6
.rrl_4:
    mov     eax, 4
    ret
.rrl_5:
    mov     eax, 5
    ret
.rrl_pop_6:
    pop     rax
.rrl_6:
    mov     eax, 6
    ret
.rrl_9:
    mov     eax, 9
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_bra_target_slot(r12=lo, r13=hi41, rdx=idx) -> rax = target_slot
;           (or -1 if misaligned or negative).
; 50-bit signed target delta T = lo[63:32] | (hi[17:0] << 32), relative to pc+16.
; ----------------------------------------------------------------------------
ssv_bra_target_slot:
    mov     rax, r12
    shr     rax, 32
    mov     rcx, r13
    and     rcx, 0x3ffff
    shl     rcx, 32
    or      rax, rcx
    shl     rax, 14
    sar     rax, 14                             ; sign-extend 50-bit signed delta
    test    rax, 15
    jnz     .bts_bad
    sar     rax, 4                              ; delta in slots
    lea     rcx, [rdx + 1]
    add     rax, rcx                            ; target_slot = idx + 1 + (T >> 4)
    test    rax, rax
    js      .bts_bad
    ret
.bts_bad:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_slot_ptr(eax=idx) -> rax = &g_ssv_slots[idx] (stride 96 B)
; ----------------------------------------------------------------------------
ssv_slot_ptr:
    mov     eax, eax
    lea     rax, [rax + rax*2]
    shl     rax, 5                              ; * 96
    lea     rcx, [rel g_ssv_slots]
    add     rax, rcx
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_p2_ptr(eax=idx) -> rax = &g_ssv_p2_state[idx] (stride 640 B)
; ----------------------------------------------------------------------------
ssv_p2_ptr:
    mov     eax, eax
    lea     rax, [rax + rax*4]
    shl     rax, 7                              ; * 640
    lea     rcx, [rel g_ssv_p2_state]
    add     rax, rcx
    ret

; ----------------------------------------------------------------------------
; ssv_verify_kernel(rdi=buf, esi=n_slots) -> eax (0 = SSV_OK, or SSV_ERR_*)
; Stores failing slot index in [rel g_ssv_err_slot] and code in [rel g_ssv_err_code].
; ----------------------------------------------------------------------------
ssv_verify_kernel:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; Stack locals:
    ;   [rsp+0]  = u64 buf
    ;   [rsp+8]  = u32 n_slots
    ;   [rsp+12] = u32 end_idx (first unconditional self-BRA, else n_slots)
    ;   [rsp+16] = u32 p1_base_reg
    ;   [rsp+20] = u32 p1_sp
    ;   [rsp+24] = u64 p1_prod_ptr
    ;   [rsp+32] = u32 p1_idx

    mov     dword [rel g_ssv_err_code], SSV_OK
    mov     dword [rel g_ssv_err_slot], 0

    test    rdi, rdi
    jz      .vk_err_len
    test    esi, esi
    jz      .vk_err_len
    cmp     esi, SSV_MAX_SLOTS
    ja      .vk_err_len

    mov     [rsp + 0], rdi
    mov     [rsp + 8], esi
    mov     [rsp + 12], esi                     ; end_idx = n_slots initially

    ; ========================================================================
    ; PASS 0: Decode all slots 0..n_slots-1, check Law 1 + forms + bundles +
    ;         untracked variable-latency producers + BRA bounds & self-BRA.
    ; ========================================================================
    xor     ebp, ebp                            ; idx = 0
    mov     r15d, esi                           ; n_slots
.vk_p0_lp:
    cmp     ebp, r15d
    jae     .vk_p0_done

    mov     rax, [rsp + 0]
    mov     rcx, rbp
    shl     rcx, 4
    mov     r12, [rax + rcx + 0]                ; lo
    mov     r14, [rax + rcx + 8]                ; hi

    ; Law 1a: hi[63:62] must be 0
    mov     rax, r14
    shr     rax, 62
    test    eax, eax
    jnz     .vk_err_hi_unused

    ; Law 1b: !(stall >= 12 && no_yield == 1)
    mov     rax, r14
    shr     rax, 41
    mov     ecx, eax
    and     ecx, 15                             ; stall
    cmp     ecx, 12
    jb      .vk_p0_sy_ok
    test    eax, 16                             ; bit 4 = hi[45] = no_yield
    jnz     .vk_err_stall_yield
.vk_p0_sy_ok:

    ; Law 1c: wr != 6 && rd != 6
    mov     ecx, eax
    shr     ecx, 5
    and     ecx, 7                              ; wr
    cmp     ecx, 6
    je      .vk_err_bar_res
    mov     edx, eax
    shr     edx, 8
    and     edx, 7                              ; rd
    cmp     edx, 6
    je      .vk_err_bar_res

    ; Law 1d: !(wr < 6 && wr == rd)
    cmp     ecx, 6
    jae     .vk_p0_bar_ok
    cmp     ecx, edx
    je      .vk_err_bar_alias
.vk_p0_bar_ok:

    ; Decode exact SM70 form + check register bundle alignment
    mov     eax, ebp
    call    ssv_slot_ptr
    mov     rbx, rax                            ; SsvSlot*
    mov     rdi, r12
    mov     rsi, r14
    mov     rdx, rbx
    call    ssv_decode_slot
    test    eax, eax
    jnz     .vk_err_eax_ebp

    ; Untracked variable-latency result check (XU/SFU/LSU/SHFL/S2R/FP64/ATOMG)
    test    byte [rbx + SSVS_FLAGS], SSV_SF_VAR_LAT
    jz      .vk_p0_var_ok
    cmp     byte [rbx + SSVS_WR_BAR], 7
    jne     .vk_p0_var_ok
    ; Check if instruction actually writes any non-RZ reg or non-PT pred
    mov     rax, [rbx + SSVS_W_REGS + 0]
    or      rax, [rbx + SSVS_W_REGS + 8]
    or      rax, [rbx + SSVS_W_REGS + 16]
    or      rax, [rbx + SSVS_W_REGS + 24]
    movzx   ecx, byte [rbx + SSVS_W_PREDS]
    or      rax, rcx
    jnz     .vk_err_untracked
.vk_p0_var_ok:

    ; Check BRA target alignment & bounds [0, n_slots)
    cmp     byte [rbx + SSVS_PIPE], SSV_PIPE_BRA
    jne     .vk_p0_nxt
    mov     r13, r14
    mov     rax, SSV_HI41_MASK
    and     r13, rax
    mov     edx, ebp
    call    ssv_bra_target_slot                 ; rax = target_slot or -1
    test    rax, rax
    js      .vk_err_bra
    cmp     rax, r15
    jae     .vk_err_bra
    mov     [rbx + SSVS_SUCC0], eax             ; stash target slot temporarily
    ; Detect first unconditional self-BRA (BRA pc with guard == 7)
    cmp     eax, ebp
    jne     .vk_p0_nxt
    cmp     byte [rbx + SSVS_GUARD], 7
    jne     .vk_p0_nxt
    or      byte [rbx + SSVS_FLAGS2], SSV_SF2_BRA_SELF
    cmp     [rsp + 12], r15d
    jne     .vk_p0_nxt
    mov     [rsp + 12], ebp                     ; end_idx = first self-BRA

.vk_p0_nxt:
    inc     ebp
    jmp     .vk_p0_lp

.vk_p0_done:
    ; Finalize CFG successor edges for slots 0..end_idx-1
    mov     r15d, [rsp + 12]                    ; end_idx
    test    r15d, r15d
    jz      .vk_ok                              ; empty body (starts with self-BRA)
    xor     ebp, ebp
.vk_cfg_lp:
    cmp     ebp, r15d
    jae     .vk_cfg_done
    mov     eax, ebp
    call    ssv_slot_ptr
    mov     rbx, rax
    movzx   eax, byte [rbx + SSVS_PIPE]
    movzx   edx, byte [rbx + SSVS_GUARD]
    xor     ecx, ecx                            ; n_succ = 0
    cmp     eax, SSV_PIPE_EXIT
    je      .vk_cfg_exit
    cmp     eax, SSV_PIPE_BRA
    je      .vk_cfg_bra
    ; Ordinary instruction -> fallthrough to idx + 1 if < end_idx
    lea     esi, [ebp + 1]
    cmp     esi, r15d
    jae     .vk_cfg_store
    mov     [rbx + SSVS_SUCC0], esi
    mov     ecx, 1
    jmp     .vk_cfg_store
.vk_cfg_exit:
    mov     dword [rbx + SSVS_SUCC0], -1
    cmp     edx, 7
    je      .vk_cfg_store
    lea     esi, [ebp + 1]
    cmp     esi, r15d
    jae     .vk_cfg_store
    mov     [rbx + SSVS_SUCC0], esi
    mov     ecx, 1
    jmp     .vk_cfg_store
.vk_cfg_bra:
    mov     edi, [rbx + SSVS_SUCC0]             ; stashed target_slot
    mov     dword [rbx + SSVS_SUCC0], -1
    ; Reject live branch jumping to/past self-BRA end_idx (or into NOP padding)
    cmp     edi, r15d
    jae     .vk_err_bra
    ; Include taken target if guard != 15 and target < end_idx
    cmp     edx, 15
    je      .vk_cfg_bra_ft
    cmp     edi, r15d
    jae     .vk_cfg_bra_ft
    mov     [rbx + SSVS_SUCC0], edi
    mov     ecx, 1
.vk_cfg_bra_ft:
    cmp     edx, 7
    je      .vk_cfg_store
    lea     esi, [ebp + 1]
    cmp     esi, r15d
    jae     .vk_cfg_store
    test    ecx, ecx
    jz      .vk_cfg_bra_s0
    mov     [rbx + SSVS_SUCC1], esi
    mov     ecx, 2
    jmp     .vk_cfg_store
.vk_cfg_bra_s0:
    mov     [rbx + SSVS_SUCC0], esi
    mov     ecx, 1
.vk_cfg_store:
    mov     [rbx + SSVS_N_SUCC], cl
    inc     ebp
    jmp     .vk_cfg_lp
.vk_cfg_done:

    ; ========================================================================
    ; PASS 1: Exact CFG-aware fixed-latency RAW (4/5/6/9c GPR, 6/12c pred)
    ;         Sparse epoch memoization on (ci, cyc) with 11-bit live masks.
    ; ========================================================================
    xor     ebp, ebp
.vk_p1_lp:
    cmp     ebp, r15d
    jae     .vk_p1_done
    mov     eax, ebp
    call    ssv_slot_ptr
    mov     rbx, rax                            ; prod SsvSlot*

    cmp     byte [rbx + SSVS_WR_BAR], 7
    jne     .vk_p1_nxt
    cmp     byte [rbx + SSVS_PIPE], SSV_PIPE_HMMA
    je      .vk_p1_nxt

    ; Build initial 11-bit live_mask: bits[3:0] = w_regs range, bits[10:4] = w_preds
    movzx   ecx, byte [rbx + SSVS_W_WIDTH]
    mov     eax, 1
    shl     eax, cl
    dec     eax                                 ; (1 << w_width) - 1
    movzx   edx, byte [rbx + SSVS_W_PREDS]
    shl     edx, 4
    or      eax, edx
    test    eax, eax
    jz      .vk_p1_nxt

    ; init_cyc = max(stall, 1); if >= 12 no fixed-latency violation possible
    movzx   edx, byte [rbx + SSVS_STALL]
    test    edx, edx
    jnz     .vk_p1_st_nz
    mov     edx, 1
.vk_p1_st_nz:
    cmp     edx, 12
    jae     .vk_p1_nxt

    movzx   ecx, byte [rbx + SSVS_N_SUCC]
    test    ecx, ecx
    jz      .vk_p1_nxt

    ; Bump sparse epoch (wrap-safe reset at 0xFFFFFF00)
    mov     r8d, [rel g_ssv_p1_cur_epoch]
    inc     r8d
    cmp     r8d, 0xffffff00
    jb      .vk_p1_ep_ok
    push    rax
    push    rdx
    push    rcx
    lea     rdi, [rel g_ssv_p1_epoch]
    xor     eax, eax
    mov     ecx, SSV_MAX_SLOTS / 2
    rep     stosq
    pop     rcx
    pop     rdx
    pop     rax
    mov     r8d, 1
.vk_p1_ep_ok:
    mov     [rel g_ssv_p1_cur_epoch], r8d

    mov     [rsp + 24], rbx                     ; p1_prod_ptr
    mov     [rsp + 32], ebp                     ; p1_idx
    movzx   esi, byte [rbx + SSVS_W_BASE]
    mov     [rsp + 16], esi                     ; p1_base_reg

    ; Pack frame = ci | (cyc << 32) | (lm << 48)
    shl     rdx, 32
    shl     rax, 48
    or      rdx, rax                            ; upper 32 bits = (cyc | lm<<16)
    lea     r9, [rel g_ssv_p1_stk]
    xor     r10d, r10d                          ; sp = 0
    mov     eax, [rbx + SSVS_SUCC0]
    or      rax, rdx
    mov     [r9 + r10*8], rax
    inc     r10d
    cmp     ecx, 2
    jb      .vk_p1_dfs
    mov     eax, [rbx + SSVS_SUCC1]
    or      rax, rdx
    mov     [r9 + r10*8], rax
    inc     r10d

.vk_p1_dfs:
    test    r10d, r10d
    jz      .vk_p1_nxt
    dec     r10d
    lea     r9, [rel g_ssv_p1_stk]
    mov     rax, [r9 + r10*8]
    mov     [rsp + 20], r10d                    ; save sp
    mov     r12d, eax                           ; ci (zero-extended)
    shr     rax, 32
    movzx   r13d, ax                            ; cyc (1..11)
    shr     eax, 16
    mov     r14d, eax                           ; lm (11-bit live mask)

    cmp     r13d, 12
    jae     .vk_p1_dfs_cont
    test    r14d, r14d
    jz      .vk_p1_dfs_cont

    ; Sparse epoch check/init for node ci
    lea     r8, [rel g_ssv_p1_epoch]
    mov     eax, [rel g_ssv_p1_cur_epoch]
    cmp     [r8 + r12*4], eax
    je      .vk_p1_ep_hit
    mov     [r8 + r12*4], eax
    ; Zero 12 words (24 bytes = 3 qwords) at g_ssv_p1_seen[ci * 12]
    lea     rcx, [r12 + r12*2]
    shl     rcx, 3                              ; ci * 24
    lea     r8, [rel g_ssv_p1_seen]
    xor     edx, edx
    mov     [r8 + rcx + 0], rdx
    mov     [r8 + rcx + 8], rdx
    mov     [r8 + rcx + 16], rdx
.vk_p1_ep_hit:
    lea     rcx, [r12 + r12*2]
    shl     rcx, 2                              ; ci * 12 (word index)
    add     rcx, r13                            ; ci * 12 + cyc
    lea     r8, [rel g_ssv_p1_seen]
    movzx   eax, word [r8 + rcx*2]              ; old_seen
    mov     edx, eax
    not     edx
    and     r14d, edx                           ; lm_new = lm & ~old_seen
    jz      .vk_p1_dfs_cont
    ; Monotonic cycle subsumption: mark lm_new seen for all k in cyc..11
    mov     edx, r13d
.vk_p1_mark_lp:
    or      [r8 + rcx*2], r14w
    inc     rcx
    inc     edx
    cmp     edx, 12
    jb      .vk_p1_mark_lp

    mov     eax, r12d
    call    ssv_slot_ptr
    mov     rbx, rax                            ; cons SsvSlot*

    ; Check GPR live bits 0..3
    mov     eax, r14d
    and     eax, 0x0f
    jz      .vk_p1_chk_pred
    xor     r8d, r8d                            ; lane k = 0..3
.vk_p1_reg_lp:
    bt      r14d, r8d
    jnc     .vk_p1_reg_nxt
    mov     eax, [rsp + 16]                     ; base_reg
    add     eax, r8d                            ; r = base_reg + k
    mov     ecx, eax
    shr     ecx, 6
    mov     rdx, [rbx + SSVS_R_REGS + rcx*8]
    mov     ecx, eax
    and     ecx, 63
    bt      rdx, rcx
    jnc     .vk_p1_reg_nxt
    ; Overlap on GPR r: compute is_mio_addr and is_mio_data
    xor     edx, edx
    movzx   ecx, byte [rbx + SSVS_MIO_ADDR_W]
    test    ecx, ecx
    jz      .vk_p1_ma_done
    movzx   esi, byte [rbx + SSVS_MIO_ADDR_REG]
    mov     edi, eax
    sub     edi, esi
    cmp     edi, ecx
    jae     .vk_p1_ma_done
    mov     edx, 1
.vk_p1_ma_done:
    xor     ecx, ecx
    movzx   esi, byte [rbx + SSVS_MIO_DATA_W]
    test    esi, esi
    jz      .vk_p1_md_done
    movzx   edi, byte [rbx + SSVS_MIO_DATA_REG]
    sub     eax, edi
    cmp     eax, esi
    jae     .vk_p1_md_done
    mov     ecx, 1
.vk_p1_md_done:
    push    r8
    mov     rdi, [rsp + 32]                     ; p1_prod_ptr (+8 for push r8)
    mov     rsi, rbx                            ; cons
    call    ssv_req_reg_lat                     ; eax = required latency
    pop     r8
    cmp     r13d, eax
    jb      .vk_err_raw_lat
.vk_p1_reg_nxt:
    inc     r8d
    cmp     r8d, 4
    jb      .vk_p1_reg_lp

.vk_p1_chk_pred:
    mov     eax, r14d
    shr     eax, 4
    and     eax, 0x7f
    movzx   edx, byte [rbx + SSVS_R_PREDS]
    and     eax, edx
    jz      .vk_p1_kill
    ; Default predicate RAW floor = 12c; 6c for SEL or IADD3 -> IADD3.X carry-in Q
    mov     ecx, 12
    cmp     byte [rbx + SSVS_PIPE], SSV_PIPE_SEL
    jne     .vk_p1_pred_iaddx
    ; If SEL's guard pred itself overlaps, still require 12c; only Q gets 6c
    movzx   esi, byte [rbx + SSVS_GUARD]
    and     esi, 7
    cmp     esi, 7
    je      .vk_p1_pred_6
    bt      eax, esi
    jc      .vk_p1_pred_chk
.vk_p1_pred_6:
    mov     ecx, 6
    jmp     .vk_p1_pred_chk
.vk_p1_pred_iaddx:
    mov     rdi, [rsp + 24]                     ; prod
    cmp     byte [rdi + SSVS_PIPE], SSV_PIPE_INT_IADD
    jne     .vk_p1_pred_chk
    test    byte [rbx + SSVS_FLAGS], SSV_SF_IADDX
    jz      .vk_p1_pred_chk
    ; If guard pred overlaps, keep 12c; pure carry-in Q gets 6c
    movzx   esi, byte [rbx + SSVS_GUARD]
    and     esi, 7
    cmp     esi, 7
    je      .vk_p1_pred_6
    bt      eax, esi
    jnc     .vk_p1_pred_6
.vk_p1_pred_chk:
    cmp     r13d, ecx
    jb      .vk_err_pred_lat

.vk_p1_kill:
    ; Kill unconditionally overwritten regs/preds
    test    byte [rbx + SSVS_FLAGS], SSV_SF_PRED
    jnz     .vk_p1_after_kill
    mov     eax, r14d
    and     eax, 0x0f
    jz      .vk_p1_kill_p
    xor     r8d, r8d
.vk_p1_kr_lp:
    bt      r14d, r8d
    jnc     .vk_p1_kr_nxt
    mov     eax, [rsp + 16]
    add     eax, r8d
    mov     ecx, eax
    shr     ecx, 6
    mov     rdx, [rbx + SSVS_W_REGS + rcx*8]
    mov     ecx, eax
    and     ecx, 63
    bt      rdx, rcx
    jnc     .vk_p1_kr_nxt
    btr     r14d, r8d
.vk_p1_kr_nxt:
    inc     r8d
    cmp     r8d, 4
    jb      .vk_p1_kr_lp
.vk_p1_kill_p:
    movzx   eax, byte [rbx + SSVS_W_PREDS]
    shl     eax, 4
    not     eax
    and     r14d, eax
.vk_p1_after_kill:
    ; Stop fixed-latency propagation at BAR.SYNC (matches check_raw_sm70.py)
    cmp     byte [rbx + SSVS_PIPE], SSV_PIPE_BAR
    je      .vk_p1_dfs_cont
    test    r14d, r14d
    jz      .vk_p1_dfs_cont
    movzx   eax, byte [rbx + SSVS_STALL]
    test    eax, eax
    jnz     .vk_p1_cst_nz
    mov     eax, 1
.vk_p1_cst_nz:
    add     r13d, eax
    cmp     r13d, 12
    jae     .vk_p1_dfs_cont

    movzx   ecx, byte [rbx + SSVS_N_SUCC]
    test    ecx, ecx
    jz      .vk_p1_dfs_cont
    mov     r10d, [rsp + 20]
    lea     r9, [rel g_ssv_p1_stk]
    mov     rdx, r13
    shl     rdx, 32
    mov     rax, r14
    shl     rax, 48
    or      rdx, rax
    cmp     r10d, SSV_P1_STK_CAP - 2
    jae     .vk_err_raw_lat                     ; fail-closed unreachable guard
    mov     eax, [rbx + SSVS_SUCC0]
    or      rax, rdx
    mov     [r9 + r10*8], rax
    inc     r10d
    cmp     ecx, 2
    jb      .vk_p1_dfs
    mov     eax, [rbx + SSVS_SUCC1]
    or      rax, rdx
    mov     [r9 + r10*8], rax
    inc     r10d
    jmp     .vk_p1_dfs

.vk_p1_dfs_cont:
    mov     r10d, [rsp + 20]
    jmp     .vk_p1_dfs

.vk_p1_nxt:
    inc     ebp
    jmp     .vk_p1_lp
.vk_p1_done:

    ; ========================================================================
    ; PASS 1b: Scoreboard barrier arm-window check (stall >= 2 before direct
    ;          CFG successor whose wait_mask waits on 1 << bar).
    ; ========================================================================
    xor     ebp, ebp
.vk_p1b_lp:
    cmp     ebp, r15d
    jae     .vk_p1b_done
    mov     eax, ebp
    call    ssv_slot_ptr
    mov     rbx, rax
    cmp     byte [rbx + SSVS_STALL], 2
    jae     .vk_p1b_nxt
    ; Build bar mask of set wr_bar / rd_bar in 0..5
    xor     r8d, r8d
    movzx   ecx, byte [rbx + SSVS_WR_BAR]
    cmp     ecx, 6
    jae     .vk_p1b_chk_rd
    bts     r8d, ecx
.vk_p1b_chk_rd:
    movzx   ecx, byte [rbx + SSVS_RD_BAR]
    cmp     ecx, 6
    jae     .vk_p1b_chk_mask
    bts     r8d, ecx
.vk_p1b_chk_mask:
    test    r8d, r8d
    jz      .vk_p1b_nxt
    movzx   r9d, byte [rbx + SSVS_N_SUCC]
    test    r9d, r9d
    jz      .vk_p1b_nxt
    mov     r12d, [rbx + SSVS_SUCC0]
    mov     eax, r12d
    call    ssv_slot_ptr
    movzx   edx, byte [rax + SSVS_WAIT_MASK]
    test    edx, r8d
    jnz     .vk_err_arm_win
    cmp     r9d, 2
    jb      .vk_p1b_nxt
    mov     r12d, [rbx + SSVS_SUCC1]
    mov     eax, r12d
    call    ssv_slot_ptr
    movzx   edx, byte [rax + SSVS_WAIT_MASK]
    test    edx, r8d
    jnz     .vk_err_arm_win
.vk_p1b_nxt:
    inc     ebp
    jmp     .vk_p1b_lp
.vk_p1b_done:

    ; ========================================================================
    ; PASS 2: Full-CFG monotonic fixpoint scoreboard analysis
    ;         (SB_RAW, MIO_WAR, XU_REUSE, SB_WAW, SB_WAR)
    ; ========================================================================
    ; Zero visited & in-queue arrays for 0..end_idx-1 (1 B / slot)
    lea     rdi, [rel g_ssv_p2_vis]
    xor     eax, eax
    mov     ecx, r15d
    rep     stosb
    lea     rdi, [rel g_ssv_p2_inq]
    xor     eax, eax
    mov     ecx, r15d
    rep     stosb

    ; Zero initial incoming state for entry slot 0
    lea     rdi, [rel g_ssv_p2_state]
    xor     eax, eax
    mov     ecx, SSV_P2_QWORDS
    rep     stosq
    mov     byte [rel g_ssv_p2_vis], 1
    mov     byte [rel g_ssv_p2_inq], 1
    mov     dword [rel g_ssv_p2_wl], 0
    xor     r12d, r12d                          ; wl head = 0
    mov     r13d, 1                             ; wl tail = 1

.vk_p2_wl:
    cmp     r12d, r13d
    je      .vk_ok

    lea     rax, [rel g_ssv_p2_wl]
    mov     ebp, [rax + r12*4]                  ; idx
    inc     r12d
    and     r12d, (SSV_MAX_SLOTS - 1)
    lea     rax, [rel g_ssv_p2_inq]
    mov     byte [rax + rbp], 0

    ; Copy in_state[idx] -> g_ssv_p2_cur (73 qwords)
    mov     eax, ebp
    call    ssv_p2_ptr
    mov     rsi, rax
    lea     rdi, [rel g_ssv_p2_cur]
    mov     ecx, SSV_P2_QWORDS
    rep     movsq

    mov     eax, ebp
    call    ssv_slot_ptr
    mov     rbx, rax                            ; SsvSlot*
    lea     r14, [rel g_ssv_p2_cur]

    ; 2a. Drain barriers listed in wait_mask
    movzx   edx, byte [rbx + SSVS_WAIT_MASK]
    test    edx, edx
    jz      .vk_p2_after_wait
    mov     eax, edx
    not     eax
    and     [r14 + SSV_P2_XULIVE_OFF], al
    xor     ecx, ecx                            ; b = 0..5
    xor     eax, eax
.vk_p2_wt_lp:
    bt      edx, ecx
    jnc     .vk_p2_wt_nxt
    mov     r8, rcx
    shl     r8, 5                               ; b * 32
    mov     [r14 + SSV_P2_WR_OFF + r8 + 0], rax
    mov     [r14 + SSV_P2_WR_OFF + r8 + 8], rax
    mov     [r14 + SSV_P2_WR_OFF + r8 + 16], rax
    mov     [r14 + SSV_P2_WR_OFF + r8 + 24], rax
    mov     [r14 + SSV_P2_RD_OFF + r8 + 0], rax
    mov     [r14 + SSV_P2_RD_OFF + r8 + 8], rax
    mov     [r14 + SSV_P2_RD_OFF + r8 + 16], rax
    mov     [r14 + SSV_P2_RD_OFF + r8 + 24], rax
    mov     [r14 + SSV_P2_MIO_OFF + r8 + 0], rax
    mov     [r14 + SSV_P2_MIO_OFF + r8 + 8], rax
    mov     [r14 + SSV_P2_MIO_OFF + r8 + 16], rax
    mov     [r14 + SSV_P2_MIO_OFF + r8 + 24], rax
    mov     byte [r14 + SSV_P2_WPRED_OFF + rcx], 0
.vk_p2_wt_nxt:
    inc     ecx
    cmp     ecx, 6
    jb      .vk_p2_wt_lp
.vk_p2_after_wait:

    ; Skip side effects for predicated-off @!PT (guard == 15)
    test    byte [rbx + SSVS_FLAGS], SSV_SF_PRED_OFF
    jnz     .vk_p2_prop

    ; 2b. Check SB_RAW across barriers 0..5
    xor     ecx, ecx
.vk_p2_raw_lp:
    mov     r8, rcx
    shl     r8, 5
    mov     rax, [r14 + SSV_P2_WR_OFF + r8 + 0]
    and     rax, [rbx + SSVS_R_REGS + 0]
    mov     rdx, [r14 + SSV_P2_WR_OFF + r8 + 8]
    and     rdx, [rbx + SSVS_R_REGS + 8]
    or      rax, rdx
    mov     rdx, [r14 + SSV_P2_WR_OFF + r8 + 16]
    and     rdx, [rbx + SSVS_R_REGS + 16]
    or      rax, rdx
    mov     rdx, [r14 + SSV_P2_WR_OFF + r8 + 24]
    and     rdx, [rbx + SSVS_R_REGS + 24]
    or      rax, rdx
    jnz     .vk_err_sb_raw
    movzx   eax, byte [r14 + SSV_P2_WPRED_OFF + rcx]
    test    al, [rbx + SSVS_R_PREDS]
    jnz     .vk_err_sb_raw
    inc     ecx
    cmp     ecx, 6
    jb      .vk_p2_raw_lp

    ; 2c. Check MIO_WAR (priority over general SB_WAW / SB_WAR)
    xor     ecx, ecx
.vk_p2_mwar_lp:
    mov     r8, rcx
    shl     r8, 5
    mov     rax, [r14 + SSV_P2_MIO_OFF + r8 + 0]
    and     rax, [rbx + SSVS_W_REGS + 0]
    mov     rdx, [r14 + SSV_P2_MIO_OFF + r8 + 8]
    and     rdx, [rbx + SSVS_W_REGS + 8]
    or      rax, rdx
    mov     rdx, [r14 + SSV_P2_MIO_OFF + r8 + 16]
    and     rdx, [rbx + SSVS_W_REGS + 16]
    or      rax, rdx
    mov     rdx, [r14 + SSV_P2_MIO_OFF + r8 + 24]
    and     rdx, [rbx + SSVS_W_REGS + 24]
    or      rax, rdx
    jnz     .vk_err_mio_war
    inc     ecx
    cmp     ecx, 6
    jb      .vk_p2_mwar_lp

    ; 2d. Check XU/SFU/FP64 write-barrier non-reuse (Law 3)
    movzx   ecx, byte [rbx + SSVS_WR_BAR]
    cmp     ecx, 6
    jae     .vk_p2_chk_waw
    movzx   eax, byte [r14 + SSV_P2_XULIVE_OFF]
    bt      eax, ecx
    jc      .vk_err_xu_reuse

.vk_p2_chk_waw:
    ; 2e. Check SB_WAW across barriers 0..5
    xor     ecx, ecx
.vk_p2_waw_lp:
    mov     r8, rcx
    shl     r8, 5
    mov     rax, [r14 + SSV_P2_WR_OFF + r8 + 0]
    and     rax, [rbx + SSVS_W_REGS + 0]
    mov     rdx, [r14 + SSV_P2_WR_OFF + r8 + 8]
    and     rdx, [rbx + SSVS_W_REGS + 8]
    or      rax, rdx
    mov     rdx, [r14 + SSV_P2_WR_OFF + r8 + 16]
    and     rdx, [rbx + SSVS_W_REGS + 16]
    or      rax, rdx
    mov     rdx, [r14 + SSV_P2_WR_OFF + r8 + 24]
    and     rdx, [rbx + SSVS_W_REGS + 24]
    or      rax, rdx
    jnz     .vk_err_sb_waw
    movzx   eax, byte [r14 + SSV_P2_WPRED_OFF + rcx]
    test    al, [rbx + SSVS_W_PREDS]
    jnz     .vk_err_sb_waw
    inc     ecx
    cmp     ecx, 6
    jb      .vk_p2_waw_lp

    ; 2f. Check general GPR SB_WAR across barriers 0..5
    xor     ecx, ecx
.vk_p2_war_lp:
    mov     r8, rcx
    shl     r8, 5
    mov     rax, [r14 + SSV_P2_RD_OFF + r8 + 0]
    and     rax, [rbx + SSVS_W_REGS + 0]
    mov     rdx, [r14 + SSV_P2_RD_OFF + r8 + 8]
    and     rdx, [rbx + SSVS_W_REGS + 8]
    or      rax, rdx
    mov     rdx, [r14 + SSV_P2_RD_OFF + r8 + 16]
    and     rdx, [rbx + SSVS_W_REGS + 16]
    or      rax, rdx
    mov     rdx, [r14 + SSV_P2_RD_OFF + r8 + 24]
    and     rdx, [rbx + SSVS_W_REGS + 24]
    or      rax, rdx
    jnz     .vk_err_sb_war
    inc     ecx
    cmp     ecx, 6
    jb      .vk_p2_war_lp

    ; 2g. Arm wr_bar (< 6)
    movzx   ecx, byte [rbx + SSVS_WR_BAR]
    cmp     ecx, 6
    jae     .vk_p2_arm_rd
    mov     r8, rcx
    shl     r8, 5
    mov     rax, [rbx + SSVS_W_REGS + 0]
    or      [r14 + SSV_P2_WR_OFF + r8 + 0], rax
    mov     rax, [rbx + SSVS_W_REGS + 8]
    or      [r14 + SSV_P2_WR_OFF + r8 + 8], rax
    mov     rax, [rbx + SSVS_W_REGS + 16]
    or      [r14 + SSV_P2_WR_OFF + r8 + 16], rax
    mov     rax, [rbx + SSVS_W_REGS + 24]
    or      [r14 + SSV_P2_WR_OFF + r8 + 24], rax
    movzx   eax, byte [rbx + SSVS_W_PREDS]
    or      [r14 + SSV_P2_WPRED_OFF + rcx], al
    test    byte [rbx + SSVS_FLAGS], SSV_SF_XU
    jz      .vk_p2_arm_rd
    mov     eax, 1
    shl     eax, cl
    or      [r14 + SSV_P2_XULIVE_OFF], al

.vk_p2_arm_rd:
    ; 2h. Arm rd_bar (< 6): GPR reads only (predicate guards sampled at issue);
    ;     for HMMA.884 track A(2) and B(2) only (accumulator C uses bypass).
    movzx   ecx, byte [rbx + SSVS_RD_BAR]
    cmp     ecx, 6
    jae     .vk_p2_arm_mio
    mov     r8, rcx
    shl     r8, 5
    cmp     byte [rbx + SSVS_PIPE], SSV_PIPE_HMMA
    je      .vk_p2_rd_hmma
    mov     rax, [rbx + SSVS_R_REGS + 0]
    or      [r14 + SSV_P2_RD_OFF + r8 + 0], rax
    mov     rax, [rbx + SSVS_R_REGS + 8]
    or      [r14 + SSV_P2_RD_OFF + r8 + 8], rax
    mov     rax, [rbx + SSVS_R_REGS + 16]
    or      [r14 + SSV_P2_RD_OFF + r8 + 16], rax
    mov     rax, [rbx + SSVS_R_REGS + 24]
    or      [r14 + SSV_P2_RD_OFF + r8 + 24], rax
    jmp     .vk_p2_arm_mio
.vk_p2_rd_hmma:
    lea     rdi, [r14 + SSV_P2_RD_OFF + r8]
    movzx   esi, byte [rbx + SSVS_REG_A]
    mov     edx, 2
    call    ssv_add_reg_bundle
    movzx   esi, byte [rbx + SSVS_REG_B]
    mov     edx, 2
    call    ssv_add_reg_bundle

.vk_p2_arm_mio:
    ; 2i. Arm MIO addr/src WAR barrier (Law 4)
    movzx   eax, byte [rbx + SSVS_PIPE]
    cmp     eax, SSV_PIPE_LDG
    je      .vk_p2_mio_ld
    cmp     eax, SSV_PIPE_LDS
    je      .vk_p2_mio_ld
    cmp     eax, SSV_PIPE_STG
    je      .vk_p2_mio_st
    cmp     eax, SSV_PIPE_STS
    je      .vk_p2_mio_st
    cmp     eax, SSV_PIPE_ATOMG
    jne     .vk_p2_prop
    ; ATOMG: rd_bar if < 6 else wr_bar if < 6; protects addr + data
    movzx   ecx, byte [rbx + SSVS_RD_BAR]
    cmp     ecx, 6
    jb      .vk_p2_mio_both
    movzx   ecx, byte [rbx + SSVS_WR_BAR]
    cmp     ecx, 6
    jae     .vk_p2_prop
    jmp     .vk_p2_mio_both
.vk_p2_mio_ld:
    ; LDG/LDS: rd_bar if < 6 else wr_bar if < 6; protects addr regs
    movzx   ecx, byte [rbx + SSVS_RD_BAR]
    cmp     ecx, 6
    jb      .vk_p2_mio_addr_only
    movzx   ecx, byte [rbx + SSVS_WR_BAR]
    cmp     ecx, 6
    jae     .vk_p2_prop
.vk_p2_mio_addr_only:
    shl     rcx, 5
    lea     rdi, [r14 + SSV_P2_MIO_OFF + rcx]
    movzx   edx, byte [rbx + SSVS_MIO_ADDR_W]
    test    edx, edx
    jz      .vk_p2_prop
    movzx   esi, byte [rbx + SSVS_MIO_ADDR_REG]
    call    ssv_add_reg_bundle
    jmp     .vk_p2_prop
.vk_p2_mio_st:
    ; STG/STS: rd_bar < 6 protects addr + payload data bundle
    movzx   ecx, byte [rbx + SSVS_RD_BAR]
    cmp     ecx, 6
    jae     .vk_p2_prop
.vk_p2_mio_both:
    shl     rcx, 5
    lea     rdi, [r14 + SSV_P2_MIO_OFF + rcx]
    movzx   edx, byte [rbx + SSVS_MIO_ADDR_W]
    test    edx, edx
    jz      .vk_p2_mio_b2
    movzx   esi, byte [rbx + SSVS_MIO_ADDR_REG]
    call    ssv_add_reg_bundle
.vk_p2_mio_b2:
    movzx   edx, byte [rbx + SSVS_MIO_DATA_W]
    test    edx, edx
    jz      .vk_p2_prop
    movzx   esi, byte [rbx + SSVS_MIO_DATA_REG]
    call    ssv_add_reg_bundle

.vk_p2_prop:
    ; Propagate out-state g_ssv_p2_cur to 0..2 CFG successors
    movzx   r9d, byte [rbx + SSVS_N_SUCC]
    xor     r11d, r11d
.vk_p2_succ_lp:
    cmp     r11d, r9d
    jae     .vk_p2_wl
    mov     r8d, [rbx + SSVS_SUCC0 + r11*4]     ; succ slot index
    mov     eax, r8d
    call    ssv_p2_ptr
    mov     rdi, rax                            ; &in_state[succ]
    mov     rsi, r14                            ; &g_ssv_p2_cur
    lea     rax, [rel g_ssv_p2_vis]
    cmp     byte [rax + r8], 0
    jne     .vk_p2_merge
    mov     byte [rax + r8], 1
    mov     ecx, SSV_P2_QWORDS
    rep     movsq
    jmp     .vk_p2_enq
.vk_p2_merge:
    xor     r10, r10
    xor     ecx, ecx
.vk_p2_m_lp:
    mov     rax, [rsi + rcx*8]
    mov     rdx, [rdi + rcx*8]
    or      rax, rdx
    mov     [rdi + rcx*8], rax
    xor     rax, rdx
    or      r10, rax
    inc     ecx
    cmp     ecx, SSV_P2_QWORDS
    jb      .vk_p2_m_lp
    test    r10, r10
    jz      .vk_p2_succ_nxt
.vk_p2_enq:
    lea     rax, [rel g_ssv_p2_inq]
    cmp     byte [rax + r8], 0
    jne     .vk_p2_succ_nxt
    mov     byte [rax + r8], 1
    lea     rax, [rel g_ssv_p2_wl]
    mov     [rax + r13*4], r8d
    inc     r13d
    and     r13d, (SSV_MAX_SLOTS - 1)
.vk_p2_succ_nxt:
    inc     r11d
    jmp     .vk_p2_succ_lp

; --- Exit paths ---
.vk_ok:
    xor     eax, eax
    xor     edx, edx
    jmp     .vk_ret
.vk_err_len:
    mov     eax, SSV_ERR_LEN
    xor     edx, edx
    jmp     .vk_ret
.vk_err_hi_unused:
    mov     eax, SSV_ERR_HI_UNUSED
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_stall_yield:
    mov     eax, SSV_ERR_STALL_YIELD
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_bar_res:
    mov     eax, SSV_ERR_BAR_RESERVED
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_bar_alias:
    mov     eax, SSV_ERR_BAR_ALIAS
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_eax_ebp:
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_untracked:
    mov     eax, SSV_ERR_UNTRACKED_VAR
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_bra:
    mov     eax, SSV_ERR_BRA_TARGET
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_raw_lat:
    mov     eax, SSV_ERR_RAW_LAT
    mov     edx, r12d
    jmp     .vk_ret
.vk_err_pred_lat:
    mov     eax, SSV_ERR_PRED_LAT
    mov     edx, r12d
    jmp     .vk_ret
.vk_err_arm_win:
    mov     eax, SSV_ERR_ARM_WINDOW
    mov     edx, r12d
    jmp     .vk_ret
.vk_err_sb_raw:
    mov     eax, SSV_ERR_SB_RAW
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_sb_waw:
    mov     eax, SSV_ERR_SB_WAW
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_sb_war:
    mov     eax, SSV_ERR_SB_WAR
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_xu_reuse:
    mov     eax, SSV_ERR_XU_REUSE
    mov     edx, ebp
    jmp     .vk_ret
.vk_err_mio_war:
    mov     eax, SSV_ERR_MIO_WAR
    mov     edx, ebp
.vk_ret:
    call    ssv_set_err
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_recolor_masks(rdi=SsvSlot*) -> rax=mut_lo, rdx=mut_hi
; Computes allowed mutable register bits (non-mem-base D/A/B/C) + hi[61:41].
; Clobbers rax, rcx, rdx, r10; preserves r8, r9.
; ----------------------------------------------------------------------------
ssv_recolor_masks:
    xor     eax, eax
    mov     rdx, SSV_CTRL_MASK
    movzx   ecx, byte [rdi + SSVS_OP_MASK]
    test    ecx, SSV_OPM_D
    jz      .rm_a
    mov     r10, 0x0000000000ff0000
    or      rax, r10
.rm_a:
    test    ecx, SSV_OPM_A
    jz      .rm_b
    test    byte [rdi + SSVS_FLAGS], SSV_SF_MEM_BASE_A
    jnz     .rm_b                               ; LDG/STG/LDS/STS/ATOMG base A immutable
    mov     r10, 0x00000000ff000000
    or      rax, r10
.rm_b:
    test    ecx, SSV_OPM_B
    jz      .rm_c
    mov     r10, 0x000000ff00000000
    or      rax, r10
.rm_c:
    test    ecx, SSV_OPM_C
    jz      .rm_done
    or      rdx, 0xff
.rm_done:
    ret

; ----------------------------------------------------------------------------
; Internal: ssv_sort_u128(rdi=pair_buf, esi=count)
; Deterministic non-recursive Ciura shellsort over (u64 lo, u64 hi) pairs,
; ascending unsigned lexicographic order on (hi, lo). Zero stack recursion.
; ----------------------------------------------------------------------------
ssv_sort_u128:
    cmp     esi, 1
    jbe     .s128_ret
    push    rbx
    push    rbp
    push    r12
    push    r13
    lea     r12, [rel ssv_shell_gaps]
.s128_gap_lp:
    mov     eax, [r12]
    add     r12, 4
    test    eax, eax
    jz      .s128_done
    cmp     eax, esi
    jae     .s128_gap_lp
    mov     r13d, eax                           ; gap
    mov     ecx, r13d                           ; i = gap
.s128_i_lp:
    cmp     ecx, esi
    jae     .s128_gap_lp
    mov     rax, rcx
    shl     rax, 4
    mov     r8, [rdi + rax + 0]                 ; tmp_lo
    mov     r9, [rdi + rax + 8]                 ; tmp_hi
    mov     edx, ecx                            ; j = i
.s128_j_lp:
    cmp     edx, r13d
    jb      .s128_j_put
    mov     ebx, edx
    sub     ebx, r13d                           ; j - gap
    mov     rbp, rbx
    shl     rbp, 4
    mov     r10, [rdi + rbp + 0]                ; prev_lo
    mov     r11, [rdi + rbp + 8]                ; prev_hi
    cmp     r11, r9
    jb      .s128_j_put
    ja      .s128_j_shift
    cmp     r10, r8
    jbe     .s128_j_put
.s128_j_shift:
    mov     rax, rdx
    shl     rax, 4
    mov     [rdi + rax + 0], r10
    mov     [rdi + rax + 8], r11
    mov     edx, ebx
    jmp     .s128_j_lp
.s128_j_put:
    mov     rax, rdx
    shl     rax, 4
    mov     [rdi + rax + 0], r8
    mov     [rdi + rax + 8], r9
    inc     ecx
    jmp     .s128_i_lp
.s128_done:
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.s128_ret:
    ret

; ----------------------------------------------------------------------------
; ssv_verify_pair(rdi=golden_buf, rsi=cand_buf, edx=n_slots, ecx=mode_flags)
;   -> eax (0 = SSV_OK, or SSV_ERR_*)
; Verifies that cand_buf is both a permitted mutation of golden_buf under
; mode_flags AND passes full ssv_verify_kernel(cand_buf, n_slots).
; ----------------------------------------------------------------------------
ssv_verify_pair:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; [rsp+0]  = golden_buf
    ; [rsp+8]  = cand_buf
    ; [rsp+16] = n_slots
    ; [rsp+20] = mode_flags
    ; [rsp+24] = end_idx (for REORDER)
    ; [rsp+28] = strip_regs (0 or 1)

    mov     dword [rel g_ssv_err_code], SSV_OK
    mov     dword [rel g_ssv_err_slot], 0

    ; Validate mode_flags reserved bits
    test    ecx, ~SSV_MODE_VALID_MASK
    jnz     .vp_err_mut0

    ; Validate pointers and n_slots length cap
    test    rsi, rsi
    jz      .vp_err_len
    test    edx, edx
    jz      .vp_err_len
    mov     eax, SSV_MAX_SLOTS
    test    ecx, SSV_MODE_SWAP_CAP
    jz      .vp_cap_ok
    mov     eax, SSV_SWAP_MAX_SLOTS
.vp_cap_ok:
    cmp     edx, eax
    ja      .vp_err_len

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx
    mov     [rsp + 20], ecx

    ; SSV_MODE_FREE (bit 3): standalone cand verify only
    test    ecx, SSV_MODE_FREE
    jnz     .vp_verify_cand

    ; All structural modes require non-NULL golden_buf
    test    rdi, rdi
    jz      .vp_err_len

    mov     r12, rdi                            ; golden
    mov     r13, rsi                            ; cand
    mov     r15d, edx                           ; n_slots
    mov     r14d, ecx
    and     r14d, 7                             ; base mode in 0..7

    ; Mode 0: IDENTICAL (all 128 bits must match)
    test    r14d, r14d
    jnz     .vp_chk_ctrl
    xor     ebp, ebp
.vp_id_lp:
    cmp     ebp, r15d
    jae     .vp_verify_cand
    mov     rcx, rbp
    shl     rcx, 4
    mov     rax, [r12 + rcx + 0]
    cmp     rax, [r13 + rcx + 0]
    jne     .vp_err_mut_ebp
    mov     rax, [r12 + rcx + 8]
    cmp     rax, [r13 + rcx + 8]
    jne     .vp_err_mut_ebp
    inc     ebp
    jmp     .vp_id_lp

.vp_chk_ctrl:
    ; Mode 1: CTRL_ONLY (only hi[61:41] may differ)
    cmp     r14d, SSV_MODE_CTRL_ONLY
    jne     .vp_chk_recolor_only
    mov     r8, ~SSV_CTRL_MASK
    xor     ebp, ebp
.vp_ctrl_lp:
    cmp     ebp, r15d
    jae     .vp_verify_cand
    mov     rcx, rbp
    shl     rcx, 4
    mov     rax, [r12 + rcx + 0]
    cmp     rax, [r13 + rcx + 0]
    jne     .vp_err_mut_ebp
    mov     rax, [r12 + rcx + 8]
    xor     rax, [r13 + rcx + 8]
    test    rax, r8
    jnz     .vp_err_mut_ebp
    inc     ebp
    jmp     .vp_ctrl_lp

.vp_chk_recolor_only:
    ; Modes 4, 5: RECOLOR without REORDER (in-place per-slot non-mem-base reg + ctrl edits)
    test    r14d, SSV_MODE_REORDER
    jnz     .vp_reorder
    xor     ebp, ebp
.vp_rc_lp:
    cmp     ebp, r15d
    jae     .vp_verify_cand
    mov     rcx, rbp
    shl     rcx, 4
    mov     rdi, [r12 + rcx + 0]
    mov     rsi, [r12 + rcx + 8]
    lea     rdx, [rel g_ssv_tmp_slot]
    call    ssv_decode_slot
    test    eax, eax
    jnz     .vp_err_mut_ebp
    lea     rdi, [rel g_ssv_tmp_slot]
    call    ssv_recolor_masks                   ; rax=mut_lo, rdx=mut_hi
    not     rax
    not     rdx
    mov     rcx, rbp
    shl     rcx, 4
    mov     r8, [r12 + rcx + 0]
    xor     r8, [r13 + rcx + 0]
    test    r8, rax
    jnz     .vp_err_mut_ebp
    mov     r8, [r12 + rcx + 8]
    xor     r8, [r13 + rcx + 8]
    test    r8, rdx
    jnz     .vp_err_mut_ebp
    inc     ebp
    jmp     .vp_rc_lp

.vp_reorder:
    ; Modes 2, 3 (REORDER modulo ctrl) and 6, 7 (REORDER + RECOLOR modulo ctrl + non-mem-base regs)
    xor     eax, eax
    test    r14d, SSV_MODE_RECOLOR
    setnz   al
    mov     [rsp + 28], eax                     ; strip_regs

    ; Zero g_ssv_bb_leader[0..n_slots-1]
    ; Values: bit 0 = starts new BB (branch target), bit 1 = pinned slot
    lea     rdi, [rel g_ssv_bb_leader]
    xor     eax, eax
    mov     ecx, r15d
    rep     stosb

    mov     [rsp + 24], r15d                    ; end_idx = n_slots
    xor     ebp, ebp
.vp_mark_lp:
    cmp     ebp, r15d
    jae     .vp_mark_done
    mov     rcx, rbp
    shl     rcx, 4
    mov     rdi, [r12 + rcx + 0]
    mov     rsi, [r12 + rcx + 8]
    lea     rdx, [rel g_ssv_tmp_slot]
    call    ssv_decode_slot
    test    eax, eax
    jnz     .vp_err_mut_ebp

    ; Canonicalize golden[i] -> g_ssv_bb_a[i]
    mov     rcx, rbp
    shl     rcx, 4
    mov     r8, [r12 + rcx + 0]
    mov     r9, [r12 + rcx + 8]
    ; Preserve hi[63:62] so nonzero unused bits cannot hide under REORDER
    mov     rax, ~SSV_CTRL_MASK
    and     r9, rax
    cmp     dword [rsp + 28], 0
    je      .vp_canon_g_st
    lea     rdi, [rel g_ssv_tmp_slot]
    call    ssv_recolor_masks
    not     rax
    not     rdx
    and     r8, rax
    and     r9, rdx
.vp_canon_g_st:
    lea     rdi, [rel g_ssv_bb_a]
    mov     rcx, rbp
    shl     rcx, 4
    mov     [rdi + rcx + 0], r8
    mov     [rdi + rcx + 8], r9

    ; Pin anything at/after self-BRA end_idx or with SSV_SF2_PINNED
    cmp     ebp, [rsp + 24]
    jae     .vp_pin_slot
    lea     rbx, [rel g_ssv_tmp_slot]
    test    byte [rbx + SSVS_FLAGS2], SSV_SF2_PINNED
    jz      .vp_mark_cand
    ; If BRA, mark target as BB leader and detect first unconditional self-BRA
    cmp     byte [rbx + SSVS_PIPE], SSV_PIPE_BRA
    jne     .vp_pin_slot
    mov     rcx, rbp
    shl     rcx, 4
    push    r12
    push    r13
    mov     r12, [r12 + rcx + 0]
    mov     rax, [rsp + 16]                     ; golden_buf (+16 for 2 pushes)
    mov     r13, [rax + rcx + 8]
    mov     rax, SSV_HI41_MASK
    and     r13, rax
    mov     edx, ebp
    call    ssv_bra_target_slot
    pop     r13
    pop     r12
    test    rax, rax
    js      .vp_err_mut_ebp
    cmp     rax, r15
    jae     .vp_err_mut_ebp
    lea     rdi, [rel g_ssv_bb_leader]
    or      byte [rdi + rax], 1                 ; target begins a new BB
    cmp     eax, ebp
    jne     .vp_pin_slot
    cmp     byte [rbx + SSVS_GUARD], 7
    jne     .vp_pin_slot
    cmp     [rsp + 24], r15d
    jne     .vp_pin_slot
    mov     [rsp + 24], ebp
.vp_pin_slot:
    lea     rdi, [rel g_ssv_bb_leader]
    or      byte [rdi + rbp], 2                 ; pinned slot

.vp_mark_cand:
    ; Decode & canonicalize cand[i] -> g_ssv_bb_b[i]
    mov     rcx, rbp
    shl     rcx, 4
    mov     rdi, [r13 + rcx + 0]
    mov     rsi, [r13 + rcx + 8]
    lea     rdx, [rel g_ssv_tmp_slot]
    call    ssv_decode_slot
    test    eax, eax
    jnz     .vp_err_eax_ebp
    mov     rcx, rbp
    shl     rcx, 4
    mov     r8, [r13 + rcx + 0]
    mov     r9, [r13 + rcx + 8]
    mov     rax, ~SSV_CTRL_MASK
    and     r9, rax
    cmp     dword [rsp + 28], 0
    je      .vp_canon_c_st
    lea     rdi, [rel g_ssv_tmp_slot]
    call    ssv_recolor_masks
    not     rax
    not     rdx
    and     r8, rax
    and     r9, rdx
.vp_canon_c_st:
    lea     rdi, [rel g_ssv_bb_b]
    mov     rcx, rbp
    shl     rcx, 4
    mov     [rdi + rcx + 0], r8
    mov     [rdi + rcx + 8], r9

    inc     ebp
    jmp     .vp_mark_lp

.vp_mark_done:
    ; Verify every pinned slot in-place and every straight-line BB as exact multiset
    xor     ebp, ebp
.vp_bb_scan:
    cmp     ebp, r15d
    jae     .vp_verify_cand
    lea     rdi, [rel g_ssv_bb_leader]
    test    byte [rdi + rbp], 2                 ; pinned?
    jz      .vp_bb_span
    mov     rcx, rbp
    shl     rcx, 4
    lea     r8, [rel g_ssv_bb_a]
    lea     r9, [rel g_ssv_bb_b]
    mov     rax, [r8 + rcx + 0]
    cmp     rax, [r9 + rcx + 0]
    jne     .vp_err_mut_ebp
    mov     rax, [r8 + rcx + 8]
    cmp     rax, [r9 + rcx + 8]
    jne     .vp_err_mut_ebp
    inc     ebp
    jmp     .vp_bb_scan

.vp_bb_span:
    mov     ebx, ebp                            ; bb_start
    inc     ebp
.vp_bb_ext:
    cmp     ebp, r15d
    jae     .vp_bb_cmp
    lea     rdi, [rel g_ssv_bb_leader]
    cmp     byte [rdi + rbp], 0                 ; either target (1) or pinned (2) splits BB
    jne     .vp_bb_cmp
    inc     ebp
    jmp     .vp_bb_ext

.vp_bb_cmp:
    mov     r14d, ebp
    sub     r14d, ebx                           ; count = bb_end - bb_start
    mov     rcx, rbx
    shl     rcx, 4
    cmp     r14d, 1
    ja      .vp_bb_sort
    ; Fast path for 1-slot BB
    lea     r8, [rel g_ssv_bb_a]
    lea     r9, [rel g_ssv_bb_b]
    mov     rax, [r8 + rcx + 0]
    cmp     rax, [r9 + rcx + 0]
    jne     .vp_err_mut_ebx
    mov     rax, [r8 + rcx + 8]
    cmp     rax, [r9 + rcx + 8]
    jne     .vp_err_mut_ebx
    jmp     .vp_bb_scan

.vp_bb_sort:
    lea     rdi, [rel g_ssv_bb_a]
    add     rdi, rcx
    mov     esi, r14d
    push    rcx
    call    ssv_sort_u128
    pop     rcx
    lea     rdi, [rel g_ssv_bb_b]
    add     rdi, rcx
    mov     esi, r14d
    push    rcx
    call    ssv_sort_u128
    pop     rcx

    lea     r8, [rel g_ssv_bb_a]
    add     r8, rcx
    lea     r9, [rel g_ssv_bb_b]
    add     r9, rcx
    xor     edx, edx
.vp_bb_eq:
    cmp     edx, r14d
    jae     .vp_bb_scan
    mov     rax, rdx
    shl     rax, 4
    mov     rsi, [r8 + rax + 0]
    cmp     rsi, [r9 + rax + 0]
    jne     .vp_err_mut_ebx
    mov     rsi, [r8 + rax + 8]
    cmp     rsi, [r9 + rax + 8]
    jne     .vp_err_mut_ebx
    inc     edx
    jmp     .vp_bb_eq

.vp_verify_cand:
    mov     rdi, [rsp + 8]                      ; cand_buf
    mov     esi, [rsp + 16]                     ; n_slots
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    jmp     ssv_verify_kernel

.vp_err_len:
    mov     eax, SSV_ERR_LEN
    xor     edx, edx
    jmp     .vp_ret
.vp_err_mut0:
    mov     eax, SSV_ERR_MUT_FORBIDDEN
    xor     edx, edx
    jmp     .vp_ret
.vp_err_mut_ebp:
    mov     eax, SSV_ERR_MUT_FORBIDDEN
    mov     edx, ebp
    jmp     .vp_ret
.vp_err_mut_ebx:
    mov     eax, SSV_ERR_MUT_FORBIDDEN
    mov     edx, ebx
    jmp     .vp_ret
.vp_err_eax_ebp:
    mov     edx, ebp
.vp_ret:
    call    ssv_set_err
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; SPEC_SASS_LEGAL_INC
